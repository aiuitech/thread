//! The write path of a thread index, ported from the TypeScript SDK (`write.ts`, `create.ts`, `chunk.ts`) against
//! `docs/update-path.md`. Its objects and manifests have the bytes the TypeScript writer gives for the same inputs
//! (keyword-only generations byte for byte; see `docs/rust-sdk.md` for the dense side).
//!
//! A write never replaces an object. It puts every new object with a create-only put first (a segment, a delta
//! segment, a tombstone set; a taken key gets a unique sibling), and then commits in one last step: the create-only
//! put of `manifest.{rev+1}.json` and the compare-and-swap of `idx/current.json`. That step is a [`Committer`], so a
//! caller can route it to another party. A commit that loses the race is built again on the new head.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use thread_core::delta::{DeltaEncoder, DeltaView};
use thread_core::lex::{Lengths, LexParams};
use thread_core::pq::Codebook;
use thread_core::segment::{self, MergeInput, Segment, SegmentBuilder, SegmentOptions};
use thread_core::slab::{SlabView, SlabWriter};
use thread_core::tokenize::{Tokenizer, TokenizerConfig};
use thread_core::tomb::Tombstones;

use crate::attrs::{define_attrs, pack_attrs, schema_extends, AttrSchema};
use crate::chunk::{chunk_index_of, chunk_key, chunk_text, ChunkOptions};
use crate::edges::{Edge, MAX_EDGES, MAX_EDGE_KIND_BYTES, MAX_EDGE_META_BYTES, MAX_UPSERT_EDGES};
use crate::error::{Error, ErrorKind, Result};
use crate::index::{Index, ListKeysOptions};
use crate::json::JsonValue;
use crate::lex::MAX_LIST_KEYS;
use crate::revision::get_required;
use crate::store::{BlobStore, BoxFuture, PutOptions};
use crate::wire::{self, keys, Manifest, TombScope, TombSet, TombState};

/// Documents per upsert.
pub const MAX_UPSERT: usize = 4096;
/// The longest key, in UTF-8 bytes.
pub const MAX_KEY_BYTES: usize = 4096;
/// Attempts of a commit that loses the manifest race.
pub const COMMIT_ATTEMPTS: u32 = 12;
/// Attempts of the compare-and-swap of `idx/current.json`.
pub const CAS_ATTEMPTS: u32 = 10;
/// `idx/current.json` carries a copy of a manifest up to this size (UTF-8 bytes).
pub const INLINE_MANIFEST_MAX: usize = 16 * 1024;
/// The `writer` of every change record (the TypeScript SDK writes the same name).
pub(crate) const WRITER: &str = "thread-sdk";
const SCOPED_TOMBSTONES: &str = "scoped-tombstones";
const EDGES: &str = "edges";
const CURRENT_KEY: &str = "idx/current.json";

fn key_tombstones(gen: &str, rev: u64) -> String {
    format!("idx/{gen}/tombstones.{rev}.u32")
}
fn key_delta(gen: &str, seq: u64) -> String {
    format!("idx/{gen}/delta/{seq}.vibd")
}
fn key_segment(gen: &str, seq: u64) -> String {
    format!("idx/{gen}/seg/{seq}.thread")
}
fn key_segment_base(gen: &str, rev: u64) -> String {
    format!("idx/{gen}/seg/base.{rev}.thread")
}

// ---- clock, nonce, options ----

/// An ISO-8601 time with milliseconds, as JavaScript's `Date.toISOString` writes it.
pub fn iso_time(unix_ms: i64) -> String {
    let days = unix_ms.div_euclid(86_400_000);
    let ms = unix_ms.rem_euclid(86_400_000);
    // Civil date from days since 1970-01-01 (H. Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}.{:03}Z",
        ms / 3_600_000,
        ms / 60_000 % 60,
        ms / 1000 % 60,
        ms % 1000
    )
}

fn system_time() -> String {
    let d = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    iso_time(d.as_millis() as i64)
}

fn system_nonce() -> String {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as u64;
    let mut x =
        t ^ NEXT.fetch_add(1, Ordering::Relaxed).rotate_left(32) ^ u64::from(std::process::id());
    // splitmix64
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    format!("{:08x}", (x ^ (x >> 31)) as u32)
}

/// A clock: the time to record in a manifest (`createdAt`, `updatedAt`), ISO-8601 with milliseconds.
pub type Clock = Arc<dyn Fn() -> String + Send + Sync>;
/// A source of short random strings for the unique sibling of a taken key (8 hex characters by default).
pub type Nonce = Arc<dyn Fn() -> String + Send + Sync>;
/// Waits after attempt `n` (from 1) of a commit that lost the race, before the next one. Not called after the last attempt.
/// No wait by default (no runtime is assumed).
pub type Backoff = Arc<dyn Fn(u32) -> BoxFuture<'static, ()> + Send + Sync>;
/// Produces one vector per text, for a chunked upsert. The SDK runs no model: this is where an embedding call goes.
pub type Embedder = Arc<dyn Fn(&[String]) -> Result<Vec<Vec<f32>>> + Send + Sync>;

/// What a writer uses besides the store. Every field has a default.
#[derive(Clone, Default)]
pub struct WriterOptions {
    /// Default: the system time.
    pub clock: Option<Clock>,
    /// Default: random.
    pub nonce: Option<Nonce>,
    /// Default: [`StoreCommitter`] (the two conditional puts on the writer's store).
    pub committer: Option<Arc<dyn Committer>>,
    pub backoff: Option<Backoff>,
}

impl WriterOptions {
    pub(crate) fn now(&self) -> String {
        self.clock.as_ref().map_or_else(system_time, |c| c())
    }
    pub(crate) fn nonce(&self) -> String {
        self.nonce.as_ref().map_or_else(system_nonce, |n| n())
    }
    pub(crate) fn committer(&self) -> Arc<dyn Committer> {
        self.committer
            .clone()
            .unwrap_or_else(|| Arc::new(StoreCommitter))
    }
    pub(crate) async fn backoff(&self, attempt: u32) {
        if let Some(b) = &self.backoff {
            b(attempt).await;
        }
    }
}

// ---- the commit seam ----

/// `idx/current.json` as a writer read it: its etag, and the revision it names.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeenCurrent {
    pub etag: String,
    pub gen: String,
    pub rev: u64,
}

/// The last step of a write. Every object the new manifest names is in the store already.
#[derive(Clone, Debug)]
pub struct Commit {
    pub gen: String,
    /// The new revision.
    pub rev: u64,
    /// The revision it was built on (`None` for the first revision of a generation).
    pub parent_rev: Option<u64>,
    /// `manifest.json` or `manifest.{rev}.json` of the generation: to put only if absent.
    pub manifest_key: String,
    pub manifest: Vec<u8>,
    /// The new `idx/current.json`, `None` to leave the pointer alone.
    pub current: Option<Vec<u8>>,
    /// The pointer the writer read before it built this revision (`None`: there was none). A committer can use its
    /// etag for the first compare-and-swap.
    pub seen_current: Option<SeenCurrent>,
    /// Point `idx/current.json` at this generation even when it names another one (a new generation). Otherwise the
    /// pointer only moves forward within the generation.
    pub switch_generation: bool,
    /// The generation that this one takes the place of ([`derive_generation`](crate::derive_generation)). The commit
    /// is good only while `idx/current.json` is still `seen_current`: a later revision of that generation holds
    /// documents that this one does not.
    pub replaces: Option<String>,
    /// The keys that resolve after this revision, when the writer tracks the count (see [`Writer::track_live_count`]).
    pub live_count: Option<u64>,
}

/// What a commit did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CommitOutcome {
    /// The manifest was put. False: the key exists (another writer took the revision); the writer builds again.
    pub committed: bool,
    pub current_updated: bool,
    /// Failed compare-and-swaps of `idx/current.json`.
    pub cas_conflicts: u32,
}

/// The last step of every write: the create-only put of the manifest and the compare-and-swap of
/// `idx/current.json`. Implement it to route the commit to another party (a service that holds the only right to
/// write those two keys); [`StoreCommitter`] does it on the writer's store.
pub trait Committer: Send + Sync {
    fn commit<'a>(
        &'a self,
        store: &'a dyn BlobStore,
        commit: &'a Commit,
    ) -> BoxFuture<'a, Result<CommitOutcome>>;
}

/// The default committer: `put(manifest, if_absent)`, then the compare-and-swap loop of the TypeScript writer on
/// `idx/current.json` (it leaves a pointer that names another generation or a newer revision alone). A commit that
/// `replaces` a generation is one compare-and-swap on the pointer that the writer read.
#[derive(Clone, Copy, Debug, Default)]
pub struct StoreCommitter;

impl Committer for StoreCommitter {
    fn commit<'a>(
        &'a self,
        store: &'a dyn BlobStore,
        c: &'a Commit,
    ) -> BoxFuture<'a, Result<CommitOutcome>> {
        Box::pin(async move {
            let json = |o: PutOptions| o.with_content_type("application/json");
            let opts = json(PutOptions::if_absent());
            if c.replaces.is_some() && read_current(store).await? != c.seen_current {
                return Ok(CommitOutcome::default());
            }
            if store
                .put(&c.manifest_key, &c.manifest, opts)
                .await?
                .is_none()
            {
                return Ok(CommitOutcome::default());
            }
            let Some(body) = &c.current else {
                return Ok(CommitOutcome {
                    committed: true,
                    ..CommitOutcome::default()
                });
            };
            if c.replaces.is_some() {
                let seen = c.seen_current.as_ref().map(|s| s.etag.clone());
                let o = json(seen.map_or_else(PutOptions::if_absent, PutOptions::if_match));
                let moved = store.put(CURRENT_KEY, body, o).await?.is_some();
                return Ok(CommitOutcome {
                    committed: moved,
                    current_updated: moved,
                    cas_conflicts: u32::from(!moved),
                });
            }
            let (current_updated, cas_conflicts) =
                advance_current(store, &c.gen, c.rev, body, c.switch_generation).await?;
            Ok(CommitOutcome {
                committed: true,
                current_updated,
                cas_conflicts,
            })
        })
    }
}

/// Reads `idx/current.json` (head first: if it changes between the two reads, the compare-and-swap fails).
pub async fn read_current(store: &dyn BlobStore) -> Result<Option<SeenCurrent>> {
    Ok(read_pointer(store).await?.map(|(seen, _)| seen))
}

/// `idx/current.json` with the copy of the manifest that it carries, when it has a valid one.
async fn read_pointer(
    store: &dyn BlobStore,
) -> Result<Option<(SeenCurrent, Option<(Manifest, JsonValue)>)>> {
    let Some(h) = store.head(CURRENT_KEY).await? else {
        return Ok(None);
    };
    let Some(b) = store.get(CURRENT_KEY, None).await? else {
        return Ok(None);
    };
    let p = wire::parse_current(&b)?;
    let inline = match p.manifest {
        Some(m) => utf8_json(&b, CURRENT_KEY)?
            .get("manifest")
            .cloned()
            .map(|json| (m, json)),
        None => None,
    };
    let seen = SeenCurrent {
        etag: h.etag,
        gen: p.gen,
        rev: p.rev,
    };
    Ok(Some((seen, inline)))
}

async fn advance_current(
    store: &dyn BlobStore,
    gen: &str,
    rev: u64,
    body: &[u8],
    switch: bool,
) -> Result<(bool, u32)> {
    let mut conflicts = 0;
    let json = || PutOptions::default().with_content_type("application/json");
    for _ in 0..CAS_ATTEMPTS {
        match read_current(store).await? {
            None => {
                let o = PutOptions::if_absent().with_content_type("application/json");
                if store.put(CURRENT_KEY, body, o).await?.is_some() {
                    return Ok((true, conflicts));
                }
            }
            Some(cur) => {
                // The pointer only moves forward within a generation; another generation is left alone unless this
                // commit publishes a new one.
                if (cur.gen == gen && cur.rev >= rev) || (!switch && cur.gen != gen) {
                    return Ok((false, conflicts));
                }
                let o = PutOptions {
                    if_match: Some(cur.etag),
                    ..json()
                };
                if store.put(CURRENT_KEY, body, o).await?.is_some() {
                    return Ok((true, conflicts));
                }
            }
        }
        conflicts += 1;
    }
    Err(Error::conflict(format!(
        "idx/current.json: gave up after {conflicts} CAS conflicts"
    )))
}

/// The body of `idx/current.json`: the pointer, with a copy of the manifest when it is small.
pub fn current_body(gen: &str, rev: u64, manifest: Option<&str>) -> String {
    let g = JsonValue::string(gen).to_json();
    match manifest {
        Some(m) if m.len() <= INLINE_MANIFEST_MAX => {
            format!("{{\"gen\":{g},\"rev\":{rev},\"manifest\":{m}}}")
        }
        _ => format!("{{\"gen\":{g},\"rev\":{rev}}}"),
    }
}

/// The newest manifest revision in the store (a crashed writer's manifest beyond `idx/current.json` counts).
pub async fn latest_rev(store: &dyn BlobStore, gen: &str) -> Result<u64> {
    let prefix = format!("idx/{gen}/manifest.");
    let list = store.list(&prefix).ok_or_else(|| {
        Error::invalid("this store cannot list objects, which the writer needs after a lost race")
    })?;
    let mut head: Option<u64> = None;
    for key in list.await? {
        let tail = &key[prefix.len().min(key.len())..];
        let rev = if tail == "json" {
            Some(0)
        } else {
            tail.strip_suffix(".json")
                .filter(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
                .and_then(|d| d.parse::<u64>().ok())
        };
        if let Some(r) = rev {
            head = Some(head.map_or(r, |h| h.max(r)));
        }
    }
    head.ok_or_else(|| Error::not_found(format!("no manifest for generation {gen}")))
}

// ---- manifests ----

fn check_gen_name(gen: &str) -> Result<()> {
    let ok = !gen.is_empty()
        && gen
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.' || b == b'-');
    if !ok {
        return Err(Error::invalid(format!(
            "bad generation name {}",
            JsonValue::string(gen).to_json()
        )));
    }
    Ok(())
}

/// The files of a manifest (`files`, else the default keys of its generation).
fn manifest_files(m: &JsonValue) -> JsonValue {
    if let Some(f) = m.get("files").filter(|f| truthy(f)) {
        return f.clone();
    }
    let g = m.get("gen").and_then(JsonValue::as_str).unwrap_or("");
    let format = m.get("format").and_then(JsonValue::as_f64).unwrap_or(1.0);
    JsonValue::object([
        ("coarse", JsonValue::string(format!("idx/{g}/coarse.f32"))),
        ("fine", JsonValue::string(format!("idx/{g}/fine.f32"))),
        (
            "pq",
            if format == 3.0 {
                JsonValue::string(format!("idx/{g}/pq.bin"))
            } else {
                JsonValue::Null
            },
        ),
        ("slabs", JsonValue::string(format!("idx/{g}/slabs.json"))),
    ])
}

fn truthy(v: &JsonValue) -> bool {
    match v {
        JsonValue::Null => false,
        JsonValue::Bool(b) => *b,
        JsonValue::Number(n) => *n != 0.0 && !n.is_nan(),
        JsonValue::String(s) => !s.is_empty(),
        _ => true,
    }
}

/// The fields a new revision inherits: the build notes and the previous change stay with their revision.
pub(crate) fn inherit(m: &JsonValue) -> JsonValue {
    let mut n = m.clone();
    for k in ["notes", "change", "rev", "parentRev", "updatedAt"] {
        n.remove(k);
    }
    n.set("files", manifest_files(m));
    for k in ["deltas", "tombstones", "segments"] {
        let v = m
            .get(k)
            .filter(|v| !matches!(v, JsonValue::Null))
            .cloned()
            .unwrap_or(JsonValue::Array(Vec::new()));
        n.set(k, v);
    }
    let seq = m
        .get("nextSeq")
        .filter(|v| !matches!(v, JsonValue::Null))
        .cloned()
        .unwrap_or(JsonValue::Number(1.0));
    n.set("nextSeq", seq);
    n
}

fn push(m: &mut JsonValue, key: &str, v: JsonValue) {
    let mut arr = match m.get(key) {
        Some(JsonValue::Array(a)) => a.clone(),
        _ => Vec::new(),
    };
    arr.push(v);
    m.set(key, JsonValue::Array(arr));
}

pub(crate) fn num(v: impl Into<f64>) -> JsonValue {
    JsonValue::Number(v.into())
}

/// `manifest.lex` with its defaults (the TypeScript `resolveLexConfig`).
#[derive(Clone, Debug)]
struct LexCfg {
    tokenizer: JsonValue,
    k1: f64,
    b: f64,
    lengths: String,
    bucket_terms: u32,
    docs: bool,
    text: bool,
    bucket_docs: u32,
    bucket_keys: u32,
}

fn lex_cfg(m: &JsonValue) -> Option<LexCfg> {
    let c = m.get("lex").filter(|c| truthy(c))?;
    let f = |k: &str, d: f64| {
        c.get(k)
            .filter(|v| !matches!(v, JsonValue::Null))
            .and_then(JsonValue::as_f64)
            .unwrap_or(d)
    };
    let b = |k: &str, d: bool| {
        c.get(k)
            .filter(|v| !matches!(v, JsonValue::Null))
            .and_then(JsonValue::as_bool)
            .unwrap_or(d)
    };
    Some(LexCfg {
        tokenizer: c.get("tokenizer").cloned().unwrap_or(JsonValue::Null),
        k1: f("k1", 1.2),
        b: f("b", 0.75),
        lengths: c
            .get("lengths")
            .and_then(JsonValue::as_str)
            .unwrap_or("exact")
            .to_string(),
        bucket_terms: f("bucketTerms", 256.0) as u32,
        docs: b("docs", true),
        text: b("text", false),
        bucket_docs: f("bucketDocs", 128.0) as u32,
        bucket_keys: f("bucketKeys", 128.0) as u32,
    })
}

impl LexCfg {
    /// The segment options of this configuration (the wasm `SegmentJob` / `merge_segments` arguments).
    fn options(&self, keys: bool) -> Result<SegmentOptions> {
        // `{}` is the default tokenizer; the writer never builds a docs-only segment.
        let tj = match &self.tokenizer {
            JsonValue::Null => "{}".to_string(),
            t => t.to_json(),
        };
        let tokenizer =
            TokenizerConfig::from_json(&tj).map_err(|e| Error::invalid(e.to_string()))?;
        let lengths = Lengths::from_name(&self.lengths).ok_or_else(|| {
            Error::invalid(format!(
                "lengths must be \"exact\" or \"byte\", got {:?}",
                self.lengths
            ))
        })?;
        if !(self.k1.is_finite()
            && self.k1 >= 0.0
            && self.b.is_finite()
            && (0.0..=1.0).contains(&self.b))
        {
            return Err(Error::invalid(format!(
                "k1 must be >= 0 and b in [0, 1], got k1 {} b {}",
                self.k1, self.b
            )));
        }
        let d = SegmentOptions::default();
        let or = |v: u32, d: u32| if v == 0 { d } else { v };
        Ok(SegmentOptions {
            tokenizer: Some(tokenizer),
            lex: LexParams {
                k1: self.k1,
                b: self.b,
                lengths,
                bucket_terms: or(self.bucket_terms, LexParams::default().bucket_terms),
            },
            docs: self.docs,
            text: self.text,
            bucket_docs: or(self.bucket_docs, d.bucket_docs),
            keys,
            bucket_keys: or(self.bucket_keys, d.bucket_keys),
        })
    }
}

fn schema_of(m: &JsonValue) -> Result<Option<AttrSchema>> {
    match m.get("attrs").filter(|a| truthy(a)) {
        None => Ok(None),
        Some(a) => Ok(Some(AttrSchema::from_json(&json_to_serde(a))?)),
    }
}

pub(crate) fn json_to_serde(v: &JsonValue) -> serde_json::Value {
    serde_json::from_str(&v.to_json()).unwrap_or(serde_json::Value::Null)
}

fn tomb_bytes(ids: &[u32]) -> Vec<u8> {
    Tombstones::from_ids(ids).to_bytes()
}

pub(crate) fn utf8_json(b: &[u8], what: &str) -> Result<JsonValue> {
    let text = std::str::from_utf8(b).map_err(|e| Error::corrupt(format!("{what}: {e}")))?;
    Ok(JsonValue::parse(text)
        .map_err(|e| Error::corrupt(format!("{what}: {e}")))?
        .normalized())
}

// ---- the live count ----

/// The number of keys that resolve in a revision (live keys: their newest copy is not hidden).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveCount {
    pub gen: String,
    pub rev: u64,
    pub count: u64,
}

#[derive(Clone, Copy, Debug)]
enum Live {
    Off,
    Unknown,
    Known { rev: u64, count: u64 },
}

/// Every live key with its id in `ix`, in key order.
async fn all_keys(ix: &Index, prefix: &str) -> Result<Vec<(String, u32)>> {
    let mut out = Vec::new();
    let mut after: Option<String> = None;
    loop {
        let page = ix
            .list_keys(&ListKeysOptions {
                prefix: Some(prefix.to_string()),
                after: after.clone(),
                limit: Some(MAX_LIST_KEYS),
            })
            .await?;
        out.extend(page.entries);
        if !page.more {
            return Ok(out);
        }
        after = page.next;
        if after.is_none() {
            return Ok(out);
        }
    }
}

/// Live keys after a write that hides `hidden` ids on the lexical side and writes `added` keys in a new segment.
async fn live_after(ix: &Index, hidden: &HashSet<u32>, added: &[String]) -> Result<u64> {
    let mut live: HashSet<String> = all_keys(ix, "")
        .await?
        .into_iter()
        .filter(|(_, id)| !hidden.contains(id))
        .map(|(k, _)| k)
        .collect();
    live.extend(added.iter().cloned());
    Ok(live.len() as u64)
}

// ---- the head of a generation ----

pub(crate) struct Head {
    pub(crate) rev: u64,
    json: JsonValue,
    /// A format-1 generation of the first layout: no `files` and no slabs table. Its revisions keep `files` absent,
    /// since readers allow the missing table only then.
    legacy_files: bool,
    pub(crate) manifest: Manifest,
    seen: Option<SeenCurrent>,
    index: Option<Arc<Index>>,
}

impl Head {
    pub(crate) fn inherit(&self) -> JsonValue {
        let mut n = inherit(&self.json);
        if self.legacy_files {
            n.remove("files");
        }
        n
    }

    fn dim(&self) -> u32 {
        if self.manifest.has_dense() {
            self.manifest.dim
        } else {
            0
        }
    }
}

/// What a commit wrote.
pub(crate) struct Committed {
    pub(crate) rev: u64,
    pub(crate) parent_rev: u64,
    manifest_key: String,
    pub(crate) current_updated: bool,
    cas_conflicts: u32,
}

// ---- inputs and results ----

/// `UpsertInput::scope`: the side of the documents an upsert replaces.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum UpsertScope {
    /// The whole document, its edges too.
    #[default]
    Both,
    /// The vectors only (keys must exist; no segment is written).
    Dense,
    /// The text side only (keys, docs, postings); the vectors and the edges stay.
    Lexical,
    /// The edges only (keys must exist; only `keys` and `edges` are given).
    Edges,
}

impl UpsertScope {
    fn name(self) -> &'static str {
        match self {
            UpsertScope::Both => "both",
            UpsertScope::Dense => "dense",
            UpsertScope::Lexical => "lexical",
            UpsertScope::Edges => "edges",
        }
    }
}

/// One upsert: up to [`MAX_UPSERT`] documents, as the TypeScript `UpsertInput`.
#[derive(Clone, Default)]
pub struct UpsertInput {
    /// The documents' ids. Optional with `keys`: a known key keeps its id, a new key gets the next one.
    pub ids: Option<Vec<u32>>,
    /// One unique key per document (needs `manifest.lex`).
    pub keys: Option<Vec<String>>,
    /// One vector per document (any norm), `None` for a document without one.
    pub vectors: Option<Vec<Option<Vec<f32>>>>,
    /// One attribute word per document: a u32 (number) or an object of field values.
    pub attrs: Option<Vec<JsonValue>>,
    /// One payload per document with a vector (empty for a document without one).
    pub payloads: Option<Vec<Vec<u8>>>,
    pub texts: Option<Vec<Option<String>>>,
    pub metas: Option<Vec<Option<String>>>,
    /// The edges of each document: they replace all that it had (empty: none). Needs `keys`, and not with `chunk`.
    pub edges: Option<Vec<Vec<Edge>>>,
    /// Write a tombstone set for the ids so older copies stop resolving (default true).
    pub replace: Option<bool>,
    /// Split each text into windows of words and write one document per chunk (`key#i`). Needs `keys` and `texts`.
    pub chunk: Option<ChunkOptions>,
    /// Produces the vectors from the texts (the chunks with `chunk`). Not with `vectors`.
    pub embed: Option<Embedder>,
    pub scope: UpsertScope,
}

/// The objects a write put, and the manifest it committed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WrittenKeys {
    pub delta: Option<String>,
    pub segment: Option<String>,
    pub tombstones: Option<String>,
    pub manifest: String,
}

/// With `chunk`: the input documents, the chunks written and the stale chunk keys tombstoned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkStats {
    pub documents: usize,
    pub count: usize,
    pub stale: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct UpsertResult {
    pub gen: String,
    pub rev: u64,
    pub parent_rev: u64,
    pub seq: u64,
    pub count: usize,
    /// The ids written, in input order.
    pub ids: Vec<u32>,
    /// Ids allocated to new keys.
    pub allocated: u64,
    pub chunks: Option<ChunkStats>,
    /// The primary cell of each vector.
    pub cells: Vec<u32>,
    pub distinct_cells: usize,
    pub keys: WrittenKeys,
    /// Lost manifest races, and failed compare-and-swaps of `idx/current.json`.
    pub conflicts: u32,
    pub cas_conflicts: u32,
    pub current_updated: bool,
    /// The live keys after the write, when the writer tracks them.
    pub live_count: Option<u64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DeleteResult {
    pub gen: String,
    pub rev: u64,
    pub count: usize,
    /// The tombstone set (empty when nothing was written).
    pub key: String,
    /// `delete_keys`: the keys that had no live document.
    pub missing: Vec<String>,
    pub conflicts: u32,
    pub cas_conflicts: u32,
    pub current_updated: bool,
    pub live_count: Option<u64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CompactSegmentsResult {
    pub gen: String,
    pub rev: u64,
    /// Segments merged (0: nothing to do; no revision was written and `rev` is the head).
    pub merged: usize,
    pub key: Option<String>,
    pub count: u64,
    pub bytes: u64,
    pub read_bytes: u64,
    pub conflicts: u32,
    pub current_updated: bool,
    pub live_count: Option<u64>,
}

/// The result of a revision that changes only the manifest (`configure_attrs`, `configure_lexical`).
#[derive(Clone, Debug, PartialEq)]
pub struct ConfigureResult {
    pub gen: String,
    pub rev: u64,
    /// The new `attrs` or `lex` value.
    pub config: JsonValue,
    pub conflicts: u32,
    pub current_updated: bool,
}

/// A new generation.
#[derive(Clone, Debug, PartialEq)]
pub struct CreateResult {
    pub gen: String,
    pub rev: u64,
    pub manifest: JsonValue,
    /// The objects written, the manifest first.
    pub keys: Vec<String>,
    pub current_updated: bool,
}

/// `create_lexical_generation`: a keyword-only generation.
#[derive(Clone, Debug, Default)]
pub struct CreateLexicalOptions {
    pub gen: String,
    /// `manifest.lex` (an object; `Null`, the default, is `{}`).
    pub lex: JsonValue,
    /// Point `idx/current.json` at the new generation (default true).
    pub set_current: Option<bool>,
    pub notes: Option<JsonValue>,
}

/// `create_generation`: a dense generation (format 2, the 4-bit scan tier) with one empty cell, or one per mean.
#[derive(Clone, Debug, Default)]
pub struct CreateGenerationOptions {
    pub gen: String,
    /// The vector size (or `embedding.dim`).
    pub dim: Option<u32>,
    /// `manifest.embedding`, the embedding configuration: an object with `provider` (`workers-ai`, `openai` or
    /// `custom`), `model` and `dim`, and optionally `queryPrefix`, `docPrefix`, `baseUrl`, `options` and `maxBatch`.
    /// It is checked, and other fields are dropped. Common credential names in `options` are rejected. Keep all secrets out of it.
    pub embedding: Option<JsonValue>,
    /// `manifest.lex`: absent = `{}`; `Some(Null)` = no lexical configuration.
    pub lex: Option<JsonValue>,
    /// An attribute schema (`{fields: [...]}`) or a field spec map (`{tag: {bits: 4}}`).
    pub attrs: Option<JsonValue>,
    /// `k x dim` cell means; default one cell with a unit mean.
    pub means: Option<Vec<f32>>,
    /// `edge` (default) or `local`.
    pub profile: Option<String>,
    /// Overrides of the query defaults `{nprobe: 32, rerank: 150, pc: 0}`.
    pub defaults: Option<JsonValue>,
    /// Overrides of the profile's compaction policy; `Some(Null)` for none.
    pub compaction: Option<JsonValue>,
    pub set_current: Option<bool>,
    pub notes: Option<JsonValue>,
}

/// The runs `(start, end)` a bounded segment compaction can merge, in the order it tries them: from each start the
/// longest that fits `budget`, then shorter ones.
fn bounded_runs(sizes: &[f64], budget: f64) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    for start in 0..sizes.len() {
        let mut bytes = 0.0;
        let mut end = start;
        while end < sizes.len() && bytes + sizes[end] <= budget {
            bytes += sizes[end];
            end += 1;
        }
        runs.extend((start + 2..=end).rev().map(|end| (start, end)));
    }
    runs
}

fn segment_key(s: &JsonValue) -> &str {
    s.get("key").and_then(JsonValue::as_str).unwrap_or("")
}

/// Holds the bytes of exactly the segments of a run in `held`, and returns how many bytes it read for that.
async fn read_run(
    store: &dyn BlobStore,
    segs: &[JsonValue],
    held: &mut HashMap<String, Vec<u8>>,
) -> Result<u64> {
    held.retain(|k, _| segs.iter().any(|s| segment_key(s) == k));
    let mut read = 0;
    for s in segs {
        let k = segment_key(s);
        if held.contains_key(k) {
            continue;
        }
        let b = store
            .get(k, None)
            .await?
            .ok_or_else(|| Error::not_found(format!("missing segment {k}")))?;
        read += b.len() as u64;
        held.insert(k.to_string(), b);
    }
    Ok(read)
}

/// Names a format extension that the next revision needs its readers to know.
fn add_feature(next: &mut JsonValue, feature: &str) {
    let has = matches!(next.get("features"), Some(JsonValue::Array(f)) if f.iter().any(|x| x.as_str() == Some(feature)));
    if !has {
        push(next, "features", JsonValue::string(feature));
    }
}

/// The inputs of `segment::merge` for a run whose bytes are held.
fn merge_inputs<'a>(
    segs: &[JsonValue],
    held: &'a HashMap<String, Vec<u8>>,
    skips: &'a [Option<Arc<Tombstones>>],
) -> Vec<(&'a [u8], Option<&'a Tombstones>)> {
    segs.iter()
        .zip(skips)
        .map(|(s, skip)| (held[segment_key(s)].as_slice(), skip.as_deref()))
        .collect()
}

/// The compaction policy of a profile (`COMPACTION_PROFILES` of the TypeScript SDK).
fn compaction_profile(profile: &str) -> JsonValue {
    JsonValue::object([
        ("maxDeltas", num(16)),
        ("maxDeltaBytes", num(33_554_432)),
        ("maxTombstones", num(50_000)),
        (
            "maxCellEntries",
            num(if profile == "local" { 1000 } else { 3000 }),
        ),
        ("cellsPerRun", num(256)),
        ("deadlineMs", num(27_000)),
    ])
}

/// Creates a generation from its rev-0 manifest: the objects first (create-only), then the commit. A generation with
/// any revision is a conflict: a copy of one revision has no manifest of rev 0, so the commit alone does not see it.
async fn publish_generation(
    store: &dyn BlobStore,
    opts: &WriterOptions,
    gen: &str,
    manifest: JsonValue,
    objects: Vec<(String, Vec<u8>, Option<&str>)>,
    set_current: bool,
) -> Result<CreateResult> {
    if store.list("").is_some() {
        match latest_rev(store, gen).await {
            Ok(_) => return Err(Error::conflict(format!("generation {gen} already exists"))),
            Err(e) if e.kind == ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
    }
    let mut written = vec![keys::manifest(gen, 0)];
    for (key, data, ct) in &objects {
        let mut o = PutOptions::if_absent();
        o.content_type = ct.map(str::to_string);
        if store.put(key, data, o).await?.is_none() {
            return Err(Error::conflict(format!(
                "generation {gen} already exists ({key})"
            )));
        }
        written.push(key.clone());
    }
    let body = manifest.to_json();
    let commit = Commit {
        gen: gen.to_string(),
        rev: 0,
        parent_rev: None,
        manifest_key: keys::manifest(gen, 0),
        current: set_current.then(|| current_body(gen, 0, Some(&body)).into_bytes()),
        manifest: body.into_bytes(),
        seen_current: read_current(store).await?,
        switch_generation: true,
        replaces: None,
        live_count: Some(0),
    };
    let out = opts.committer().commit(store, &commit).await?;
    if !out.committed {
        return Err(Error::conflict(format!("generation {gen} already exists")));
    }
    Ok(CreateResult {
        gen: gen.to_string(),
        rev: 0,
        manifest,
        keys: written,
        current_updated: out.current_updated,
    })
}

/// Publishes a keyword-only generation (no dense index: `k2 0, dim 0, vectors 0`) as rev 0.
pub async fn create_lexical_generation(
    store: &dyn BlobStore,
    c: &CreateLexicalOptions,
    opts: &WriterOptions,
) -> Result<CreateResult> {
    check_gen_name(&c.gen)?;
    let lex = match &c.lex {
        JsonValue::Null => JsonValue::Object(Vec::new()),
        l @ JsonValue::Object(_) => l.clone().normalized(),
        _ => return Err(Error::invalid("lex must be an object")),
    };
    let mut m = JsonValue::object([
        ("gen", JsonValue::string(&c.gen)),
        ("k1", num(1)),
        ("k2", num(0)),
        ("dim", num(0)),
        ("m", num(0)),
        ("vectors", num(0)),
        ("format", num(1)),
        ("profile", JsonValue::string("lexical")),
        ("createdAt", JsonValue::string(opts.now())),
        ("lex", lex),
        ("segments", JsonValue::Array(Vec::new())),
        ("deltas", JsonValue::Array(Vec::new())),
        ("tombstones", JsonValue::Array(Vec::new())),
        ("nextSeq", num(1)),
    ]);
    if let Some(n) = &c.notes {
        m.set("notes", n.clone().normalized());
    }
    publish_generation(
        store,
        opts,
        &c.gen,
        m,
        Vec::new(),
        c.set_current != Some(false),
    )
    .await
}

/// An attribute schema from a schema (`{fields}`) or a field spec map, as `createGeneration` and `configureAttrs`
/// take it.
fn schema_from(spec: &JsonValue, prev: Option<&JsonValue>) -> Result<(JsonValue, bool)> {
    let is_schema = matches!(spec.get("fields"), Some(JsonValue::Array(_)));
    let schema = if is_schema {
        spec.clone().normalized()
    } else {
        define_attrs(spec, prev)?
    };
    AttrSchema::from_json(&json_to_serde(&schema))?;
    Ok((schema, is_schema))
}

/// Whether a field of `embedding.options` has a common credential name, without its hyphens and underscores and in
/// Unicode lower case (the TypeScript and Python SDKs fold the same way).
fn has_credential_option(value: &JsonValue) -> bool {
    match value {
        JsonValue::Object(fields) => fields.iter().any(|(key, value)| {
            matches!(
                key.replace(['-', '_'], "").to_lowercase().as_str(),
                "apikey"
                    | "xapikey"
                    | "authorization"
                    | "token"
                    | "accesstoken"
                    | "authtoken"
                    | "bearertoken"
                    | "password"
                    | "secret"
                    | "clientsecret"
            ) || has_credential_option(value)
        }),
        JsonValue::Array(items) => items.iter().any(has_credential_option),
        _ => false,
    }
}

/// Checks an `embedding` block and returns it with unknown fields dropped (an `apiKey` beside them does not reach the
/// index; `options` is checked for common credential names), as the TypeScript `validateEmbeddingConfig` does.
fn embedding_config(c: &JsonValue, dim: Option<u32>) -> Result<JsonValue> {
    if !matches!(c, JsonValue::Object(_)) {
        return Err(Error::invalid(
            "embedding must be an object {provider, model, dim, ...}",
        ));
    }
    let c = c.clone().normalized();
    let provider = c.get("provider").and_then(JsonValue::as_str).unwrap_or("");
    if !["workers-ai", "openai", "custom"].contains(&provider) {
        return Err(Error::invalid(
            "embedding.provider must be one of workers-ai, openai, custom",
        ));
    }
    let model = c.get("model").and_then(JsonValue::as_str).unwrap_or("");
    if model.is_empty() {
        return Err(Error::invalid("embedding.model must be a non-empty string"));
    }
    let d = c
        .get("dim")
        .and_then(JsonValue::as_f64)
        .filter(|d| d.fract() == 0.0 && *d >= 1.0);
    let Some(d) = d else {
        return Err(Error::invalid("embedding.dim must be an integer >= 1"));
    };
    if dim.is_some_and(|x| f64::from(x) != d) {
        return Err(Error::invalid(format!(
            "embedding.dim {d} does not match the generation's dim {}",
            dim.unwrap_or(0)
        )));
    }
    let mut out = JsonValue::object([
        ("provider", JsonValue::string(provider)),
        ("model", JsonValue::string(model)),
        ("dim", num(d)),
    ]);
    for f in ["queryPrefix", "docPrefix", "baseUrl"] {
        match c.get(f) {
            None => {}
            Some(JsonValue::String(v)) => {
                if !v.is_empty() {
                    out.set(f, JsonValue::string(v.as_str()));
                }
            }
            Some(_) => return Err(Error::invalid(format!("embedding.{f} must be a string"))),
        }
    }
    match c.get("options") {
        None => {}
        Some(options) if has_credential_option(options) => {
            return Err(Error::invalid(
                "embedding.options must not contain credentials",
            ));
        }
        Some(JsonValue::Object(o)) => {
            if !o.is_empty() {
                out.set("options", JsonValue::Object(o.clone()));
            }
        }
        Some(_) => return Err(Error::invalid("embedding.options must be an object")),
    }
    if let Some(m) = c.get("maxBatch") {
        if !m.as_f64().is_some_and(|x| x.fract() == 0.0 && x >= 1.0) {
            return Err(Error::invalid("embedding.maxBatch must be an integer >= 1"));
        }
        out.set("maxBatch", m.clone());
    }
    Ok(out)
}

/// The parts of an empty dense generation ([`dense_parts`]).
pub(crate) struct DenseParts {
    pub manifest: JsonValue,
    pub coarse: Vec<u8>,
    pub fine: Vec<u8>,
    /// One empty slab for each cell.
    pub slabs: Vec<Vec<u8>>,
    /// The rows of the slab table, `[scanLen, rerankOff, count, bytes]`: of slab revision 0.
    pub rows: Vec<Vec<f64>>,
}

/// Publishes a dense generation from nothing: rev 0 with one empty format-2 cell (or one per given mean), the
/// lexical configuration and the compaction policy of the profile, as the TypeScript `createGeneration`.
pub async fn create_generation(
    store: &dyn BlobStore,
    c: &CreateGenerationOptions,
    opts: &WriterOptions,
) -> Result<CreateResult> {
    let gen = c.gen.as_str();
    let p = dense_parts(c, opts.now())?;
    let mut objects: Vec<(String, Vec<u8>, Option<&str>)> = vec![
        (format!("idx/{gen}/coarse.f32"), p.coarse, None),
        (format!("idx/{gen}/fine.f32"), p.fine, None),
    ];
    for (cell, slab) in p.slabs.into_iter().enumerate() {
        objects.push((keys::slab(gen, cell, 0), slab, None));
    }
    objects.push((
        keys::slabs_table(gen, 0),
        slab_table(&p.rows),
        Some("application/json"),
    ));
    let set_current = c.set_current != Some(false);
    publish_generation(store, opts, gen, p.manifest, objects, set_current).await
}

/// The bytes of a slab table.
pub(crate) fn slab_table(rows: &[Vec<f64>]) -> Vec<u8> {
    let row = |r: &Vec<f64>| JsonValue::Array(r.iter().map(|&x| num(x)).collect());
    JsonValue::Array(rows.iter().map(row).collect())
        .to_json()
        .into_bytes()
}

/// The manifest and the objects of an empty dense generation of `c`, made at `now`.
pub(crate) fn dense_parts(c: &CreateGenerationOptions, now: String) -> Result<DenseParts> {
    check_gen_name(&c.gen)?;
    let gen = c.gen.as_str();
    let embedding = c
        .embedding
        .as_ref()
        .map(|e| embedding_config(e, c.dim))
        .transpose()?;
    let emb_dim = embedding
        .as_ref()
        .and_then(|e| e.get("dim"))
        .and_then(JsonValue::as_f64)
        .map(|d| d as u32);
    let dim = emb_dim.or(c.dim).ok_or_else(|| {
        Error::invalid(
            "createGeneration needs an embedding model (embedding) or a vector size (dim)",
        )
    })?;
    if !(1..=65_536).contains(&dim) {
        return Err(Error::invalid("dim must be an integer in [1, 65536]"));
    }
    let profile = c.profile.clone().unwrap_or_else(|| "edge".into());
    if profile != "edge" && profile != "local" {
        return Err(Error::invalid("profile must be \"edge\" or \"local\""));
    }
    let mut defaults =
        JsonValue::object([("nprobe", num(32)), ("rerank", num(150)), ("pc", num(0))]);
    if let Some(d) = &c.defaults {
        for (k, v) in d.entries().unwrap_or_default() {
            defaults.set(k, v.clone());
        }
        // As `{ ...CREATE_DEFAULTS, ...defaults }` orders the keys.
        defaults = defaults.normalized();
    }
    for (name, min) in [("nprobe", 1.0), ("rerank", 0.0), ("pc", 0.0)] {
        let ok = defaults
            .get(name)
            .and_then(JsonValue::as_f64)
            .is_some_and(|v| v.fract() == 0.0 && v >= min);
        if !ok {
            return Err(Error::invalid(format!(
                "defaults.{name} must be an integer >= {min}"
            )));
        }
    }
    let compaction = match &c.compaction {
        Some(JsonValue::Null) => None,
        other => {
            let mut p = compaction_profile(&profile);
            if let Some(o) = other {
                for (k, v) in o.entries().unwrap_or_default() {
                    p.set(k, v.clone());
                }
            }
            Some(p.normalized())
        }
    };
    let lex = match &c.lex {
        None => Some(JsonValue::Object(Vec::new())),
        Some(JsonValue::Null) => None,
        Some(l) => Some(l.clone().normalized()),
    };
    let attrs = c
        .attrs
        .as_ref()
        .map(|a| schema_from(a, None))
        .transpose()?
        .map(|s| s.0);
    let mean = vec![(1.0f64 / (dim as f64).sqrt()) as f32; dim as usize];
    let means = c.means.clone().unwrap_or_else(|| mean.clone());
    if means.is_empty() || !means.len().is_multiple_of(dim as usize) {
        return Err(Error::invalid(format!("means must be k x {dim} floats")));
    }
    if !means.iter().all(|x| x.is_finite()) {
        return Err(Error::invalid("means must be finite"));
    }
    let k = means.len() / dim as usize;
    let mut slabs = Vec::with_capacity(k);
    let mut rows = Vec::with_capacity(k);
    for cell in 0..k {
        let w = SlabWriter::new(
            2,
            dim as usize,
            cell as u32,
            &means[cell * dim as usize..(cell + 1) * dim as usize],
        )
        .map_err(|e| Error::invalid(e.to_string()))?;
        let slab = w.finish();
        let h = SlabView::parse(&slab)?.header;
        rows.push(vec![
            h.scan_len as f64,
            h.rerank_off as f64,
            0.0,
            slab.len() as f64,
        ]);
        slabs.push(slab);
    }
    let mut m = JsonValue::object([
        ("gen", JsonValue::string(gen)),
        ("k1", num(1)),
        ("k2", num(k as f64)),
        ("dim", num(dim)),
        ("m", num(1)),
        ("probeCoarse", num(1)),
        ("vectors", num(0)),
        ("format", num(2)),
        ("tiers", JsonValue::string("sq4+sq8")),
        ("profile", JsonValue::string(&profile)),
        ("defaults", defaults),
        ("createdAt", JsonValue::string(now)),
    ]);
    if let Some(n) = &c.notes {
        m.set("notes", n.clone().normalized());
    }
    if let Some(l) = lex {
        m.set("lex", l);
    }
    if let Some(a) = attrs {
        m.set("attrs", a);
    }
    if let Some(e) = embedding {
        m.set("embedding", e);
    }
    if let Some(cp) = compaction {
        m.set("compaction", cp);
    }
    for k in ["deltas", "tombstones", "segments"] {
        m.set(k, JsonValue::Array(Vec::new()));
    }
    m.set("nextSeq", num(1));
    m.set("nextId", num(0));
    let f32s = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    Ok(DenseParts {
        manifest: m,
        coarse: f32s(&mean),
        fine: f32s(&means),
        slabs,
        rows,
    })
}

// ---- the batch ----

struct Batch {
    ids: Vec<u32>,
    given_ids: bool,
    keys: Option<Vec<String>>,
    /// Unit vectors of the documents with one, flat.
    vectors: Option<Vec<f32>>,
    /// The positions of the documents with a vector, when not every document has one.
    vec_at: Option<Vec<usize>>,
    attrs: Option<Vec<u32>>,
    /// The payloads of the documents with a vector.
    payloads: Option<Vec<Vec<u8>>>,
    texts: Option<Vec<Option<String>>>,
    metas: Option<Vec<Option<String>>>,
    edges: Option<Vec<Vec<Edge>>>,
}

impl Batch {
    /// The documents that have edges.
    fn linked(&self) -> usize {
        (self.edges.iter().flatten())
            .filter(|l| !l.is_empty())
            .count()
    }
}

fn check_edges(input: &UpsertInput, n: usize) -> Result<()> {
    let Some(edges) = &input.edges else {
        return Ok(());
    };
    if input.keys.is_none() {
        return Err(Error::invalid(
            "edges need keys: an edge starts at the key of its document",
        ));
    }
    if edges.len() != n {
        return Err(Error::invalid(format!(
            "{} lists of edges for {n} documents",
            edges.len()
        )));
    }
    if edges.iter().map(Vec::len).sum::<usize>() > MAX_UPSERT_EDGES {
        return Err(Error::invalid(format!(
            "at most {MAX_UPSERT_EDGES} edges per upsert"
        )));
    }
    for (i, list) in edges.iter().enumerate() {
        if list.len() > MAX_EDGES {
            return Err(Error::invalid(format!(
                "edges[{i}]: {} edges, at most {MAX_EDGES} for a document",
                list.len()
            )));
        }
        let mut seen = HashSet::new();
        for (j, e) in list.iter().enumerate() {
            for (what, s, max) in [
                ("type", e.kind.as_str(), MAX_EDGE_KIND_BYTES),
                ("target", &e.target, MAX_KEY_BYTES),
                ("meta", e.meta.as_deref().unwrap_or(""), MAX_EDGE_META_BYTES),
            ] {
                if s.is_empty() && what != "meta" {
                    return Err(Error::invalid(format!(
                        "edges[{i}][{j}].{what} is not a non-empty string"
                    )));
                }
                if s.len() > max {
                    return Err(Error::invalid(format!(
                        "edges[{i}][{j}].{what} is longer than {max} bytes"
                    )));
                }
            }
            if !seen.insert((e.kind.as_str(), e.target.as_str())) {
                return Err(Error::invalid(format!(
                    "edges[{i}][{j}]: the document has the edge {:?} to {:?} twice",
                    e.kind, e.target
                )));
            }
        }
    }
    Ok(())
}

fn prepare_batch(
    input: &UpsertInput,
    dim: u32,
    lex: Option<&LexCfg>,
    schema: Option<&AttrSchema>,
) -> Result<Batch> {
    let keys = input.keys.clone();
    if let Some(ks) = &keys {
        if lex.is_none() {
            return Err(Error::invalid(
                "keys need a lexical configuration (index.configureLexical)",
            ));
        }
        if ks.len() > MAX_UPSERT {
            return Err(Error::invalid(format!(
                "at most {MAX_UPSERT} documents per upsert"
            )));
        }
        if ks.iter().collect::<HashSet<_>>().len() != ks.len() {
            return Err(Error::invalid("duplicate keys in the batch"));
        }
        for (i, k) in ks.iter().enumerate() {
            if k.is_empty() {
                return Err(Error::invalid(format!(
                    "keys[{i}] is not a non-empty string"
                )));
            }
            if k.len() > MAX_KEY_BYTES {
                return Err(Error::invalid(format!(
                    "keys[{i}] is longer than {MAX_KEY_BYTES} bytes"
                )));
            }
        }
    }
    if input.ids.is_none() && keys.is_none() {
        return Err(Error::invalid("an upsert needs ids or keys"));
    }
    let given_ids = input.ids.is_some();
    let ids = input
        .ids
        .clone()
        .unwrap_or_else(|| vec![0; keys.as_ref().map_or(0, Vec::len)]);
    let n = ids.len();
    if n == 0 {
        return Err(Error::invalid("empty batch"));
    }
    check_edges(input, n)?;
    if n > MAX_UPSERT {
        return Err(Error::invalid(format!(
            "at most {MAX_UPSERT} documents per upsert"
        )));
    }
    if given_ids && ids.iter().collect::<HashSet<_>>().len() != n {
        return Err(Error::invalid("duplicate ids in the batch"));
    }
    if ids.contains(&u32::MAX) {
        return Err(Error::invalid("id 4294967295 is reserved"));
    }
    if let Some(ks) = &keys {
        if ks.len() != n {
            return Err(Error::invalid(format!("{} keys for {n} ids", ks.len())));
        }
    }
    let texts = input.texts.clone();
    let metas = input.metas.clone();
    if let Some(t) = &texts {
        if t.len() != n {
            return Err(Error::invalid(format!("{} texts for {n} ids", t.len())));
        }
    }
    if let Some(m) = &metas {
        if m.len() != n {
            return Err(Error::invalid(format!("{} metas for {n} ids", m.len())));
        }
    }
    if (texts.is_some() || metas.is_some()) && lex.is_none() {
        return Err(Error::invalid(
            "texts/metas need a lexical configuration (index.configureLexical)",
        ));
    }
    let attrs = match &input.attrs {
        None => None,
        Some(a) => {
            if a.len() != n {
                return Err(Error::invalid(format!("{} attrs for {n} ids", a.len())));
            }
            Some(
                a.iter()
                    .map(|v| pack_attrs(schema, v))
                    .collect::<Result<Vec<u32>>>()?,
            )
        }
    };
    let text_only = |attrs| Batch {
        ids: ids.clone(),
        given_ids,
        keys: keys.clone(),
        vectors: None,
        vec_at: None,
        attrs,
        payloads: None,
        texts: texts.clone(),
        metas: metas.clone(),
        edges: input.edges.clone(),
    };
    let Some(rows) = &input.vectors else {
        if texts.is_none() && metas.is_none() && keys.is_none() {
            return Err(Error::invalid(
                "an upsert needs vectors, texts, metas or keys",
            ));
        }
        if input.payloads.is_some() {
            return Err(Error::invalid("payloads belong to vectors"));
        }
        return Ok(text_only(attrs));
    };
    if dim == 0 {
        return Err(Error::invalid(
            "this generation has no dense index: upsert texts/metas only",
        ));
    }
    if rows.len() != n {
        return Err(Error::invalid(format!(
            "{} vectors for {n} ids",
            rows.len()
        )));
    }
    let mut at = Vec::new();
    for (i, r) in rows.iter().enumerate() {
        if let Some(r) = r {
            if r.len() != dim as usize {
                return Err(Error::invalid(format!(
                    "vector {i} has {} dims, index dim is {dim}",
                    r.len()
                )));
            }
            at.push(i);
        }
    }
    let mut vec_at = None;
    if at.len() < n {
        if lex.is_none() {
            return Err(Error::invalid(
                "a document without a vector needs a lexical configuration (index.configureLexical)",
            ));
        }
        if texts.is_none() && metas.is_none() && keys.is_none() {
            let first = rows.iter().position(Option::is_none).unwrap_or(0);
            return Err(Error::invalid(format!(
                "vector {first} is null: a document without a vector needs texts, metas or keys"
            )));
        }
        if let Some(p) = &input.payloads {
            for i in 0..n.min(p.len()) {
                if rows[i].is_none() && !p[i].is_empty() {
                    return Err(Error::invalid(format!(
                        "payloads[{i}] belongs to no vector (vector {i} is null)"
                    )));
                }
            }
        }
        if at.is_empty() {
            if let Some(p) = &input.payloads {
                if p.len() != n {
                    return Err(Error::invalid(format!(
                        "{} payloads for {n} documents",
                        p.len()
                    )));
                }
            }
            return Ok(text_only(attrs));
        }
        vec_at = Some(at.clone());
    }
    let d = dim as usize;
    let mut vectors = Vec::with_capacity(at.len() * d);
    for &i in &at {
        let r = rows[i].as_ref().expect("a row with a vector");
        // Normalized as the TypeScript SDK does it: the sum of squares in f64, each product rounded to f32.
        let ss: f64 = r.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
        if ss.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) || !ss.is_finite() {
            return Err(Error::invalid(format!(
                "vector {i} (id {}) has zero or non-finite norm",
                ids[i]
            )));
        }
        let inv = 1.0 / ss.sqrt();
        vectors.extend(r.iter().map(|&x| (f64::from(x) * inv) as f32));
    }
    let payloads = match &input.payloads {
        None => None,
        Some(p) => {
            if p.len() != n {
                return Err(Error::invalid(format!(
                    "{} payloads for {n} {}",
                    p.len(),
                    if vec_at.is_some() {
                        "documents"
                    } else {
                        "vectors"
                    }
                )));
            }
            Some(at.iter().map(|&i| p[i].clone()).collect())
        }
    };
    Ok(Batch {
        ids,
        given_ids,
        keys,
        vectors: Some(vectors),
        vec_at,
        attrs,
        payloads,
        texts,
        metas,
        edges: input.edges.clone(),
    })
}

/// A chunked upsert's expansion: the parent keys and the chunking.
struct Chunked {
    parents: Vec<String>,
    opts: ChunkOptions,
}

fn check_scope(input: &UpsertInput) -> Result<()> {
    let scope = input.scope;
    if scope == UpsertScope::Both {
        return Ok(());
    }
    if scope == UpsertScope::Edges {
        if input.ids.is_some()
            || input.vectors.is_some()
            || input.payloads.is_some()
            || input.texts.is_some()
            || input.metas.is_some()
            || input.attrs.is_some()
            || input.embed.is_some()
            || input.chunk.is_some()
        {
            return Err(Error::invalid(
                "scope \"edges\" changes only the edges: pass keys and edges",
            ));
        }
        if input.keys.is_none() || input.edges.is_none() {
            return Err(Error::invalid("scope \"edges\" needs keys and edges"));
        }
        return Ok(());
    }
    if input.edges.is_some() {
        return Err(Error::invalid(format!(
            "scope \"{}\" leaves the edges alone: no edges",
            scope.name()
        )));
    }
    if input.chunk.is_some() {
        return Err(Error::invalid(
            "chunk needs scope \"both\" (stale chunks are hidden on both sides)",
        ));
    }
    if scope == UpsertScope::Lexical {
        if input.vectors.is_some() || input.payloads.is_some() || input.embed.is_some() {
            return Err(Error::invalid(
                "scope \"lexical\" leaves the vectors alone: no vectors, payloads or embed",
            ));
        }
    } else {
        if input.metas.is_some() {
            return Err(Error::invalid(
                "scope \"dense\" leaves the docs alone: no metas",
            ));
        }
        if input.texts.is_some() && input.vectors.is_some() {
            return Err(Error::invalid(
                "scope \"dense\" stores no texts: pass vectors, or texts to embed",
            ));
        }
        if input
            .vectors
            .as_ref()
            .is_some_and(|v| v.iter().any(Option::is_none))
        {
            return Err(Error::invalid(
                "scope \"dense\" needs a vector for every document (a null row would hide the vector, not keep it)",
            ));
        }
    }
    Ok(())
}

/// Applies `chunk` and `embed`: one document per chunk, and the vectors of the texts to index.
fn expand_input(input: &UpsertInput) -> Result<(UpsertInput, Option<Chunked>)> {
    if input.embed.is_some() && input.vectors.is_some() {
        return Err(Error::invalid(
            "vectors and embed together: pass one or the other",
        ));
    }
    let mut out = input.clone();
    let mut chunked = None;
    if let Some(copts) = input.chunk {
        let copts = copts.check()?;
        if out.edges.is_some() {
            return Err(Error::invalid(
                "edges belong to a document with a key, and chunk splits it into others: write them on a document of their own",
            ));
        }
        if out.ids.is_some() || out.keys.is_none() {
            return Err(Error::invalid(
                "chunked upserts name documents by key: pass keys, not ids",
            ));
        }
        let Some(texts) = out.texts.clone() else {
            return Err(Error::invalid("chunk needs texts (one per key)"));
        };
        if out.vectors.is_some() || out.payloads.is_some() {
            return Err(Error::invalid(
                "with chunk, vectors come from embed (one per chunk)",
            ));
        }
        let parents = out.keys.clone().unwrap_or_default();
        let n = parents.len();
        if texts.len() != n {
            return Err(Error::invalid(format!(
                "{} texts for {n} keys",
                texts.len()
            )));
        }
        if let Some(m) = &out.metas {
            if m.len() != n {
                return Err(Error::invalid(format!("{} metas for {n} keys", m.len())));
            }
        }
        if let Some(a) = &out.attrs {
            if a.len() != n {
                return Err(Error::invalid(format!("{} attrs for {n} keys", a.len())));
            }
        }
        let (mut keys, mut ctexts, mut metas, mut attrs) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (i, parent) in parents.iter().enumerate() {
            for c in chunk_text(texts[i].as_deref().unwrap_or(""), copts)? {
                keys.push(chunk_key(parent, c.index));
                ctexts.push(Some(c.text));
                if let Some(m) = &out.metas {
                    metas.push(m[i].clone());
                }
                if let Some(a) = &out.attrs {
                    attrs.push(a[i].clone());
                }
            }
        }
        if keys.len() > MAX_UPSERT {
            return Err(Error::invalid(format!(
                "chunk produced {} documents, at most {MAX_UPSERT} per upsert: pass fewer texts",
                keys.len()
            )));
        }
        out.keys = Some(keys);
        out.texts = Some(ctexts);
        if out.metas.is_some() {
            out.metas = Some(metas);
        }
        if out.attrs.is_some() {
            out.attrs = Some(attrs);
        }
        out.chunk = None;
        out.ids = None;
        chunked = Some(Chunked {
            parents,
            opts: copts,
        });
    }
    if let Some(embed) = out.embed.take() {
        let texts: Vec<String> = out
            .texts
            .as_ref()
            .map(|t| t.iter().map(|x| x.clone().unwrap_or_default()).collect())
            .unwrap_or_default();
        if texts.is_empty() {
            return Err(Error::invalid("embed needs texts"));
        }
        let vectors = embed(&texts)?;
        if vectors.len() != texts.len() {
            return Err(Error::invalid(format!(
                "embed returned {} vectors for {} texts",
                vectors.len(),
                texts.len()
            )));
        }
        out.vectors = Some(vectors.into_iter().map(Some).collect());
    }
    Ok((out, chunked))
}

/// An encoded delta segment, in the store.
#[derive(Clone)]
struct EncodedDelta {
    seq: u64,
    key: String,
    bytes: u64,
    count: usize,
    cells: Vec<u32>,
    n_cells: usize,
    files_key: String,
}

#[derive(Clone)]
struct EncodedSegment {
    key: String,
    reference: JsonValue,
    /// The lexical configuration it was built under (`manifest.lex` as JSON).
    lex_key: String,
}

/// The segment of a batch. Without a lexical configuration: of its edges alone.
fn encode_segment(lex: Option<&LexCfg>, b: &Batch) -> Result<Vec<u8>> {
    let mut job = match lex {
        Some(lex) => SegmentBuilder::new(&lex.options(b.keys.is_some())?)
            .map_err(|e| Error::invalid(e.to_string()))?,
        None => SegmentBuilder::edges_only(),
    };
    for (i, list) in b.edges.iter().flatten().enumerate() {
        if list.is_empty() {
            continue;
        }
        let key = &b.keys.as_ref().expect("edges have keys")[i];
        let list: Vec<thread_core::edges::Edge> = (list.iter())
            .map(|e| thread_core::edges::Edge {
                kind: &e.kind,
                target: &e.target,
                meta: e.meta.as_deref().unwrap_or(""),
            })
            .collect();
        job.add_edges(b.ids[i], key, &list)
            .map_err(|e| Error::invalid(e.to_string()))?;
    }
    if lex.is_none() {
        return job.finish().map_err(|e| Error::invalid(e.to_string()));
    }
    for (i, &id) in b.ids.iter().enumerate() {
        job.add_keyed(
            id,
            b.keys.as_ref().map(|k| k[i].as_str()),
            b.texts.as_ref().and_then(|t| t[i].as_deref()),
            b.metas.as_ref().and_then(|m| m[i].as_deref()),
            b.attrs.as_ref().map_or(0, |a| a[i]),
        )
        .map_err(|e| Error::invalid(e.to_string()))?;
    }
    job.finish().map_err(|e| Error::invalid(e.to_string()))
}

/// The manifest's entry of a segment of `encode_segment`.
fn segment_ref(lex: Option<&LexCfg>, b: &Batch, seq: u64, key: &str, bytes: usize) -> JsonValue {
    let linked = b.linked();
    let count = if lex.is_some() { b.ids.len() } else { linked };
    let docs = lex.is_some_and(|l| l.docs);
    let mut r = JsonValue::object([
        ("seq", num(seq as f64)),
        ("key", JsonValue::string(key)),
        ("count", num(count as f64)),
        ("bytes", num(bytes as f64)),
        ("lex", JsonValue::Bool(lex.is_some())),
        ("docs", JsonValue::Bool(docs)),
        ("text", JsonValue::Bool(docs && lex.is_some_and(|l| l.text))),
    ]);
    if lex.is_some() && b.keys.is_some() {
        r.set("keys", JsonValue::Bool(true));
    }
    if linked > 0 {
        r.set("edges", JsonValue::Bool(true));
    }
    r
}

/// The routing means of the cells, and the PQ codebook of a format-3 generation.
type Routing = (Vec<f32>, Option<Codebook>);

// ---- the writer ----

/// Writes one generation of an index. Each call commits one revision (or none, when there is nothing to do).
pub struct Writer {
    pub(crate) store: Arc<dyn BlobStore>,
    pub(crate) gen: String,
    pub(crate) opts: WriterOptions,
    live: Mutex<Live>,
    /// A dense compaction of this writer is running (`compact.rs`).
    pub(crate) compacting: AtomicBool,
    /// The last head that was open for reading ([`Writer::read_through`]).
    kept: Mutex<Option<Arc<Index>>>,
}

impl Writer {
    pub fn new(store: Arc<dyn BlobStore>, gen: &str, opts: WriterOptions) -> Writer {
        Writer {
            store,
            gen: gen.to_string(),
            opts,
            live: Mutex::new(Live::Off),
            compacting: AtomicBool::new(false),
            kept: Mutex::default(),
        }
    }

    pub fn gen(&self) -> &str {
        &self.gen
    }

    /// Tracks the number of live keys from now on: each commit then carries it ([`Commit::live_count`]) and each
    /// result reports it. `seed` is a count the caller kept (for example the one its committer recorded with the
    /// last commit); without one, or when it names another revision than the head, the writer counts the keys of the
    /// head once (it lists them all).
    pub fn track_live_count(&self, seed: Option<LiveCount>) {
        *self.live.lock().unwrap() = match seed {
            Some(s) if s.gen == self.gen => Live::Known {
                rev: s.rev,
                count: s.count,
            },
            _ => Live::Unknown,
        };
    }

    fn tracking(&self) -> bool {
        !matches!(*self.live.lock().unwrap(), Live::Off)
    }

    /// The live keys of the head revision: the tracked count when it is the head's, else an exact count (it lists
    /// every key).
    pub async fn live_count(&self) -> Result<LiveCount> {
        let mut head = self.read_head(false).await?;
        let count = self.live_base(&mut head).await?;
        if self.tracking() {
            *self.live.lock().unwrap() = Live::Known {
                rev: head.rev,
                count,
            };
        }
        Ok(LiveCount {
            gen: self.gen.clone(),
            rev: head.rev,
            count,
        })
    }

    async fn live_base(&self, head: &mut Head) -> Result<u64> {
        if let Live::Known { rev, count } = *self.live.lock().unwrap() {
            if rev == head.rev {
                return Ok(count);
            }
        }
        let ix = self.index(head).await?;
        Ok(all_keys(ix, "").await?.len() as u64)
    }

    /// The count of a revision that changes no document: the head's, when the writer tracks it.
    pub(crate) async fn live_unchanged(&self, head: &mut Head) -> Result<Option<u64>> {
        if !self.tracking() {
            return Ok(None);
        }
        Ok(Some(self.live_base(head).await?))
    }

    fn record_live(&self, rev: u64, count: Option<u64>) {
        let mut l = self.live.lock().unwrap();
        if !matches!(*l, Live::Off) {
            *l = match count {
                Some(count) => Live::Known { rev, count },
                None => Live::Unknown,
            };
        }
    }

    pub(crate) async fn read_head(&self, use_list: bool) -> Result<Head> {
        let store = self.store.as_ref();
        let gen = self.gen.as_str();
        let (seen, inline) = match read_pointer(store).await? {
            Some((seen, inline)) => (Some(seen), inline),
            None => (None, None),
        };
        let rev = match &seen {
            Some(c) if !use_list && c.gen == gen => c.rev,
            _ => latest_rev(store, gen).await?,
        };
        let (manifest, json) = match inline.filter(|(m, _)| m.gen == gen && m.rev == rev) {
            Some(both) => both,
            None => {
                let key = keys::manifest(gen, rev);
                let b = store
                    .get(&key, None)
                    .await?
                    .ok_or_else(|| Error::not_found(format!("no manifest {key}")))?;
                (wire::parse_manifest(&b, gen, rev)?, utf8_json(&b, &key)?)
            }
        };
        let legacy_files = json.get("files").is_none()
            && manifest.has_dense()
            && manifest.format == 1
            && store.head(&keys::slabs_table(gen, 0)).await?.is_none();
        Ok(Head {
            rev,
            json,
            legacy_files,
            manifest,
            seen,
            index: None,
        })
    }

    /// The head revision open for reading (keys, docs), opened once per head. The writer keeps it: the next head
    /// reads only what it does not share with this one.
    async fn index<'h>(&self, head: &'h mut Head) -> Result<&'h Index> {
        if head.index.is_none() {
            let kept = self.kept();
            let index = match kept {
                Some(k) if k.manifest().same(&head.manifest) => k,
                k => Arc::new(
                    Index::open_manifest(self.store.clone(), head.manifest.clone(), k.as_deref())
                        .await?,
                ),
            };
            *self.kept.lock().unwrap() = Some(index.clone());
            head.index = Some(index);
        }
        Ok(head.index.as_ref().expect("opened"))
    }

    fn kept(&self) -> Option<Arc<Index>> {
        self.kept.lock().unwrap().clone()
    }

    /// Gives the writer a revision that the caller has open: the writer reads keys and documents through it, and the
    /// two hold one copy of what they read. Call it after [`Index::refresh`], when the caller reads and writes one
    /// index. Without it the writer keeps the last head that it opened itself.
    pub fn read_through(&self, index: &Index) {
        if index.gen() == self.gen {
            *self.kept.lock().unwrap() = Some(Arc::new(index.share()));
        }
    }

    /// Commits `next` as revision `head.rev + 1`. `None`: another writer took the revision.
    pub(crate) async fn try_commit(
        &self,
        head: &Head,
        mut next: JsonValue,
        live_count: Option<u64>,
    ) -> Result<Option<Committed>> {
        let gen = self.gen.as_str();
        let rev = head.rev + 1;
        next.set("gen", JsonValue::string(gen));
        next.set("rev", num(rev as f64));
        next.set("parentRev", num(head.rev as f64));
        next.set("updatedAt", JsonValue::string(self.opts.now()));
        let body = next.to_json();
        let manifest_key = keys::manifest(gen, rev);
        let commit = Commit {
            gen: gen.to_string(),
            rev,
            parent_rev: Some(head.rev),
            manifest_key: manifest_key.clone(),
            current: Some(current_body(gen, rev, Some(&body)).into_bytes()),
            manifest: body.into_bytes(),
            seen_current: head.seen.clone(),
            switch_generation: false,
            replaces: None,
            live_count,
        };
        let out = self
            .opts
            .committer()
            .commit(self.store.as_ref(), &commit)
            .await?;
        if !out.committed {
            return Ok(None);
        }
        self.record_live(rev, live_count);
        Ok(Some(Committed {
            rev,
            parent_rev: head.rev,
            manifest_key,
            current_updated: out.current_updated,
            cas_conflicts: out.cas_conflicts,
        }))
    }

    /// A commit lost the race: counts it, and waits before the caller builds the revision again on the new head. The
    /// last attempt gives the error at once, as nothing comes after it to wait for.
    pub(crate) async fn lost_race(&self, conflicts: &mut u32) -> Result<()> {
        *conflicts += 1;
        if *conflicts >= COMMIT_ATTEMPTS {
            return Err(Error::conflict(format!(
                "{}: lost the manifest race {conflicts} times",
                self.gen
            )));
        }
        self.opts.backoff(*conflicts).await;
        Ok(())
    }

    /// Writes an immutable object at `key`, or at a unique sibling `{stem}.{nonce}{ext}` if the key is taken.
    /// A create-only put; false when the name is taken.
    async fn put_new(&self, key: &str, data: &[u8]) -> Result<bool> {
        let put = self.store.put(key, data, PutOptions::if_absent()).await?;
        Ok(put.is_some())
    }

    pub(crate) async fn put_unique(&self, key: &str, data: &[u8]) -> Result<String> {
        if self.put_new(key, data).await? {
            return Ok(key.to_string());
        }
        let dot = key.rfind('.').unwrap_or(key.len());
        for _ in 0..4 {
            let alt = format!("{}.{}{}", &key[..dot], self.opts.nonce(), &key[dot..]);
            if self
                .store
                .put(&alt, data, PutOptions::if_absent())
                .await?
                .is_some()
            {
                return Ok(alt);
            }
        }
        Err(Error::conflict(format!(
            "could not write a unique key for {key}"
        )))
    }

    /// The first free seq >= `from` for both the delta and the segment key (a crashed writer's objects are skipped).
    async fn alloc_seq(&self, from: u64) -> Result<u64> {
        let mut seq = from.max(1);
        for _ in 0..64 {
            let taken = self.store.head(&key_delta(&self.gen, seq)).await?.is_some()
                || self
                    .store
                    .head(&key_segment(&self.gen, seq))
                    .await?
                    .is_some();
            if !taken {
                break;
            }
            seq += 1;
        }
        Ok(seq)
    }

    /// What routes and packs the vectors of `m`: from the head that is open, or read.
    async fn routing(&self, m: &Manifest) -> Result<Routing> {
        if let Some(base) = self.kept().and_then(|k| k.base_of(m)) {
            return Ok((base.router.fine_mean_all().to_vec(), base.pq.clone()));
        }
        let store = self.store.as_ref();
        let files = &m.files;
        let mb = get_required(store, &files.fine).await?;
        let (k, dim) = (m.cells(), m.dim as usize);
        if mb.len() % 4 != 0 || mb.len() / 4 != k * dim {
            return Err(Error::corrupt(format!(
                "{} has {} means, expected {k}",
                files.fine,
                mb.len() / 4 / dim.max(1)
            )));
        }
        let means = mb
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let pq = match &files.pq {
            Some(key) if m.format == 3 => {
                Some(Codebook::from_bytes(&get_required(store, key).await?)?)
            }
            _ => None,
        };
        Ok((means, pq))
    }

    /// The delta of a batch and its bytes, not stored yet. Its key is the plain name of `seq`.
    fn encode_delta(
        &self,
        m: &Manifest,
        (means, pq): &Routing,
        b: &Batch,
        seq: u64,
    ) -> Result<(EncodedDelta, Vec<u8>)> {
        let files = &m.files;
        let vectors = b.vectors.as_ref().expect("a batch with vectors");
        let rows: Vec<usize> = match &b.vec_at {
            Some(at) => at.clone(),
            None => (0..b.ids.len()).collect(),
        };
        let files_key = format!(
            "{}|{}|{}|{}",
            self.gen,
            files.coarse,
            files.fine,
            files.pq.as_deref().unwrap_or("-")
        );
        let (k, dim) = (m.cells(), m.dim as usize);
        let mut enc = DeltaEncoder::new(dim, k, means.clone(), seq as u32)
            .map_err(|e| Error::corrupt(e.to_string()))?;
        if m.format == 3 {
            let cb = pq.clone().ok_or_else(|| {
                Error::corrupt(format!(
                    "format 3 generation {} has no PQ codebook",
                    self.gen
                ))
            })?;
            enc.set_codebook(cb)
                .map_err(|e| Error::corrupt(e.to_string()))?;
        }
        let mut cells = Vec::with_capacity(rows.len());
        for (r, &i) in rows.iter().enumerate() {
            let attrs = b.attrs.as_ref().map_or(0, |a| a[i]);
            let payload: &[u8] = b.payloads.as_ref().map_or(&[], |p| &p[r]);
            cells.push(enc.add(&vectors[r * dim..(r + 1) * dim], b.ids[i], attrs, payload) as u32);
        }
        let bytes = enc.finish();
        let n_cells = DeltaView::parse(&bytes)?.cell_counts().len();
        let delta = EncodedDelta {
            seq,
            key: key_delta(&self.gen, seq),
            bytes: bytes.len() as u64,
            count: rows.len(),
            cells,
            n_cells,
            files_key,
        };
        Ok((delta, bytes))
    }

    /// The ids of the parents' chunk keys the batch no longer writes.
    async fn stale_chunks(
        &self,
        head: &mut Head,
        chunked: &Chunked,
        written: &[String],
    ) -> Result<(usize, Vec<u32>)> {
        let have: HashSet<&str> = written.iter().map(String::as_str).collect();
        let ix = self.index(head).await?;
        let mut stale = Vec::new();
        for p in &chunked.parents {
            for (k, _) in all_keys(ix, &format!("{p}#")).await? {
                if !have.contains(k.as_str()) && chunk_index_of(&k, p).is_some() {
                    stale.push(k);
                }
            }
        }
        if stale.is_empty() {
            return Ok((0, Vec::new()));
        }
        let found = ix.resolve_keys(&stale).await?;
        let mut ids: Vec<u32> = found.values().copied().collect();
        ids.sort_unstable();
        ids.dedup();
        Ok((found.len(), ids))
    }

    /// Upserts a batch of documents: one delta segment (vectors), one segment (texts, metas, keys) and one tombstone
    /// set, committed as one revision.
    pub async fn upsert(&self, input_in: UpsertInput) -> Result<UpsertResult> {
        let replace = input_in.replace.unwrap_or(true);
        let scope = input_in.scope;
        check_scope(&input_in)?;
        let (mut input, chunked) = expand_input(&input_in)?;
        if scope == UpsertScope::Dense {
            if input.vectors.is_none() {
                return Err(Error::invalid(
                    "scope \"dense\" needs vectors (or texts and an embedder)",
                ));
            }
            input.texts = None;
        }
        let gen = self.gen.clone();
        let mut batch: Option<Batch> = None;
        let mut delta: Option<EncodedDelta> = None;
        let mut seg: Option<EncodedSegment> = None;
        let mut seq = 0u64;
        let mut ids_key = String::new();
        let mut ids_rev: Option<u64> = None;
        let mut allocated = 0u64;
        let mut stale: (usize, Vec<u32>) = (0, Vec::new());
        let mut stale_rev: Option<u64> = None;
        let mut attrs_rev: Option<u64> = None;
        let mut conflicts = 0;
        loop {
            let mut head = self.read_head(conflicts > 0).await?;
            let rev = head.rev;
            let lex = lex_cfg(&head.json);
            if batch.is_none() {
                let schema = schema_of(&head.json)?;
                batch = Some(prepare_batch(
                    &input,
                    head.dim(),
                    lex.as_ref(),
                    schema.as_ref(),
                )?);
            }
            let b = batch.as_mut().expect("prepared");
            let edges_only = scope == UpsertScope::Edges;
            let linked = b.linked();
            let want_seg = match scope {
                UpsertScope::Dense => false,
                UpsertScope::Edges => linked > 0,
                _ => lex.is_some() && (b.texts.is_some() || b.metas.is_some() || b.keys.is_some()),
            };
            if scope == UpsertScope::Lexical && lex.is_none() {
                return Err(Error::invalid(
                    "scope \"lexical\" needs a lexical configuration",
                ));
            }
            let mut next = head.inherit();
            let new_rev = rev + 1;
            let files = &head.manifest.files;
            let files_key = format!(
                "{gen}|{}|{}|{}",
                files.coarse,
                files.fine,
                files.pq.as_deref().unwrap_or("-")
            );
            if seq == 0 {
                let from = head
                    .json
                    .get("nextSeq")
                    .and_then(JsonValue::as_f64)
                    .unwrap_or(1.0) as u64;
                seq = from.max(1);
            }
            if let Some(ch) = &chunked {
                if stale_rev != Some(rev) {
                    let written = b.keys.clone().unwrap_or_default();
                    stale = self.stale_chunks(&mut head, ch, &written).await?;
                    stale_rev = Some(rev);
                }
            }
            let next_id_of = |m: &JsonValue| {
                m.get("nextId")
                    .filter(|v| !matches!(v, JsonValue::Null))
                    .or_else(|| m.get("vectors"))
                    .and_then(JsonValue::as_f64)
                    .unwrap_or(0.0) as u64
            };
            let base_next = next_id_of(&head.json);
            let mut next_id = base_next;
            if !b.given_ids {
                if ids_rev != Some(rev) {
                    let ks = b.keys.clone().expect("keys");
                    let found = self.index(&mut head).await?.resolve_keys(&ks).await?;
                    if scope == UpsertScope::Dense || edges_only {
                        let missing: Vec<String> = ks
                            .iter()
                            .filter(|k| !found.contains_key(*k))
                            .map(|k| JsonValue::string(k.as_str()).to_json())
                            .collect();
                        if !missing.is_empty() {
                            return Err(Error::not_found(format!(
                                "scope \"{}\" {} existing documents: unknown keys {}{}",
                                scope.name(),
                                if edges_only {
                                    "changes the edges of"
                                } else {
                                    "attaches vectors to"
                                },
                                missing[..missing.len().min(5)].join(", "),
                                if missing.len() > 5 { ", ..." } else { "" }
                            )));
                        }
                        b.ids = ks.iter().map(|k| found[k]).collect();
                        allocated = 0;
                    } else {
                        let mut nid = base_next;
                        allocated = 0;
                        for (i, k) in ks.iter().enumerate() {
                            b.ids[i] = match found.get(k) {
                                Some(&id) => id,
                                None => {
                                    if nid >= u64::from(u32::MAX) {
                                        return Err(Error::invalid("the id space is exhausted"));
                                    }
                                    nid += 1;
                                    allocated += 1;
                                    (nid - 1) as u32
                                }
                            };
                        }
                    }
                    ids_rev = Some(rev);
                }
                next_id = base_next + allocated;
            } else {
                for &id in &b.ids {
                    if u64::from(id) >= next_id {
                        next_id = u64::from(id) + 1;
                    }
                }
                let features = head.json.get("features").and_then(JsonValue::as_array);
                let has_edges =
                    features.is_some_and(|f| f.iter().any(|f| f.as_str() == Some(EDGES)));
                if let Some(ks) = b
                    .keys
                    .clone()
                    .filter(|_| has_edges && scope != UpsertScope::Dense && ids_rev != Some(rev))
                {
                    // An edge starts at a key and is hidden by the id it was written with. A key that moves to another
                    // id would keep the edges of the old one, and nothing could hide them any more.
                    let found = self.index(&mut head).await?.resolve_keys(&ks).await?;
                    for (k, id) in ks.iter().zip(&b.ids) {
                        let names = match found.get(k) {
                            Some(was) if was != id => format!("names id {was}"),
                            None if scope == UpsertScope::Lexical => {
                                "names no document (write it whole first)".into()
                            }
                            _ => continue,
                        };
                        return Err(Error::invalid(format!(
                            "the index has edges, and a key with edges keeps its id: {} {names}; give keys without ids, or delete the document first",
                            JsonValue::string(k.as_str()).to_json()
                        )));
                    }
                    ids_rev = Some(rev);
                }
            }
            if scope == UpsertScope::Lexical && attrs_rev != Some(rev) {
                let has_dense = head.manifest.has_dense();
                let ids = b.ids.clone();
                let docs = self.index(&mut head).await?.docs(&ids, false).await?;
                let live: HashMap<u32, u32> =
                    docs.into_iter().map(|(id, d)| (id, d.attrs)).collect();
                if input.attrs.is_some() {
                    if has_dense {
                        for (i, id) in ids.iter().enumerate() {
                            let now = b.attrs.as_ref().expect("attrs")[i];
                            if let Some(&was) = live.get(id) {
                                if was != now {
                                    return Err(Error::invalid(format!(
                                        "id {id}: scope \"lexical\" cannot change the attrs word of a document with a dense entry ({was} -> {now}); upsert it with its vector (scope \"both\")"
                                    )));
                                }
                            }
                        }
                    }
                } else {
                    b.attrs = Some(
                        ids.iter()
                            .map(|id| live.get(id).copied().unwrap_or(0))
                            .collect(),
                    );
                }
                attrs_rev = Some(rev);
                seg = None;
            }
            if next_id != base_next || head.json.get("nextId").is_some() {
                next.set("nextId", num(next_id as f64));
            }
            let key_of_ids = b
                .ids
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(",");
            if key_of_ids != ids_key {
                ids_key = key_of_ids;
                delta = None;
                seg = None;
            }
            let mut tomb_ids: Vec<u32> = if replace {
                b.ids.iter().chain(stale.1.iter()).copied().collect()
            } else {
                stale.1.clone()
            };
            tomb_ids.sort_unstable();
            tomb_ids.dedup();
            let tomb_scope = match scope {
                UpsertScope::Both => None,
                s => Some(s.name()),
            };
            if b.vectors.is_some() && delta.as_ref().is_none_or(|d| d.files_key != files_key) {
                let routing = self.routing(&head.manifest).await?;
                let (mut e, mut bytes) = self.encode_delta(&head.manifest, &routing, b, seq)?;
                if conflicts == 0 && !self.put_new(&e.key, &bytes).await? {
                    // A crashed writer's object has the name: a free seq, which the delta holds.
                    seq = self.alloc_seq(seq).await?;
                    (e, bytes) = self.encode_delta(&head.manifest, &routing, b, seq)?;
                    e.key = self.put_unique(&e.key, &bytes).await?;
                } else if conflicts > 0 {
                    e.key = self.put_unique(&e.key, &bytes).await?;
                }
                delta = Some(e);
            }
            // A segment is reused across attempts unless the ids or the lexical configuration changed (another
            // writer may configure the tokenizer before the first segment commits).
            let lex_key = head
                .json
                .get("lex")
                .map(JsonValue::to_json)
                .unwrap_or_default();
            if want_seg && seg.as_ref().is_none_or(|s| s.lex_key != lex_key) {
                let of = lex.as_ref().filter(|_| !edges_only);
                let bytes = encode_segment(of, b)?;
                let mut key = key_segment(&gen, seq);
                if conflicts > 0 || delta.is_some() {
                    key = self.put_unique(&key, &bytes).await?;
                } else if !self.put_new(&key, &bytes).await? {
                    seq = self.alloc_seq(seq).await?;
                    key = self.put_unique(&key_segment(&gen, seq), &bytes).await?;
                }
                seg = Some(EncodedSegment {
                    reference: segment_ref(of, b, seq, &key, bytes.len()),
                    key,
                    lex_key,
                });
            }
            let mut tomb_key = None;
            if !tomb_ids.is_empty() {
                let tb = tomb_bytes(&tomb_ids);
                let k = self.put_unique(&key_tombstones(&gen, new_rev), &tb).await?;
                let mut t = JsonValue::object([
                    ("rev", num(new_rev as f64)),
                    ("key", JsonValue::string(&k)),
                    ("count", num((tb.len() / 4) as f64)),
                ]);
                if let Some(s) = tomb_scope {
                    t.set("scope", JsonValue::string(s));
                }
                push(&mut next, "tombstones", t);
                if tomb_scope.is_some() {
                    add_feature(&mut next, SCOPED_TOMBSTONES);
                }
                tomb_key = Some(k);
            }
            if linked > 0 || edges_only {
                add_feature(&mut next, EDGES);
            }
            if let Some(d) = &delta {
                push(
                    &mut next,
                    "deltas",
                    JsonValue::object([
                        ("seq", num(d.seq as f64)),
                        ("key", JsonValue::string(&d.key)),
                        ("count", num(d.count as f64)),
                        ("bytes", num(d.bytes as f64)),
                        ("addedRev", num(new_rev as f64)),
                        ("cells", num(d.n_cells as f64)),
                    ]),
                );
            }
            if let Some(s) = &seg {
                let mut r = s.reference.clone();
                r.set("addedRev", num(new_rev as f64));
                if replace && !edges_only {
                    r.set("replaces", JsonValue::Bool(true));
                }
                push(&mut next, "segments", r);
            }
            let ns = next
                .get("nextSeq")
                .and_then(JsonValue::as_f64)
                .unwrap_or(1.0);
            next.set("nextSeq", num(ns.max((seq + 1) as f64)));
            let mut change = JsonValue::object([
                ("op", JsonValue::string("upsert")),
                ("seq", num(seq as f64)),
                ("count", num(b.ids.len() as f64)),
                ("replace", JsonValue::Bool(replace)),
            ]);
            if let Some(s) = tomb_scope {
                change.set("scope", JsonValue::string(s));
            }
            change.set("dense", JsonValue::Bool(delta.is_some()));
            change.set("lexical", JsonValue::Bool(seg.is_some() && !edges_only));
            if let Some(edges) = &b.edges {
                let n: usize = edges.iter().map(Vec::len).sum();
                change.set("edges", num(n as f64));
            }
            if let Some(ks) = &b.keys {
                change.set("keys", num(ks.len() as f64));
                change.set("allocated", num(allocated as f64));
            }
            if let Some(ch) = &chunked {
                change.set(
                    "chunk",
                    JsonValue::object([
                        ("words", num(ch.opts.words as f64)),
                        ("overlap", num(ch.opts.overlap as f64)),
                        ("documents", num(ch.parents.len() as f64)),
                        ("stale", num(stale.1.len() as f64)),
                    ]),
                );
            }
            change.set("writer", JsonValue::string(WRITER));
            next.set("change", change);
            // The live keys after this revision.
            let live = if !self.tracking() {
                None
            } else if matches!(scope, UpsertScope::Dense | UpsertScope::Edges) {
                Some(self.live_base(&mut head).await?)
            } else if !b.given_ids {
                // A keyed batch: its known keys stay, its new keys add, its stale chunk keys go.
                let base = self.live_base(&mut head).await?;
                Some((base + allocated).saturating_sub(stale.0 as u64))
            } else {
                let hidden: HashSet<u32> = tomb_ids.iter().copied().collect();
                let added = if seg.is_some() {
                    b.keys.clone().unwrap_or_default()
                } else {
                    Vec::new()
                };
                let ix = self.index(&mut head).await?;
                Some(live_after(ix, &hidden, &added).await?)
            };
            if let Some(c) = self.try_commit(&head, next, live).await? {
                let b = batch.as_ref().expect("prepared");
                return Ok(UpsertResult {
                    gen: gen.clone(),
                    rev: c.rev,
                    parent_rev: c.parent_rev,
                    seq,
                    count: b.ids.len(),
                    ids: b.ids.clone(),
                    allocated,
                    chunks: chunked.as_ref().map(|ch| ChunkStats {
                        documents: ch.parents.len(),
                        count: b.ids.len(),
                        stale: stale.1.len(),
                    }),
                    cells: delta.as_ref().map(|d| d.cells.clone()).unwrap_or_default(),
                    distinct_cells: delta.as_ref().map_or(0, |d| d.n_cells),
                    keys: WrittenKeys {
                        delta: delta.as_ref().map(|d| d.key.clone()),
                        segment: seg.as_ref().map(|s| s.key.clone()),
                        tombstones: tomb_key,
                        manifest: c.manifest_key,
                    },
                    conflicts,
                    cas_conflicts: c.cas_conflicts,
                    current_updated: c.current_updated,
                    live_count: live,
                });
            }
            self.lost_race(&mut conflicts).await?;
        }
    }

    /// Deletes documents by key: the keys that resolve in the head are tombstoned (one set). Nothing is written when
    /// no key has a live document.
    pub async fn delete_keys(&self, keys_in: &[String]) -> Result<DeleteResult> {
        let mut wanted: Vec<String> = Vec::new();
        for k in keys_in {
            if !wanted.contains(k) {
                wanted.push(k.clone());
            }
        }
        if wanted.is_empty() {
            return Err(Error::invalid("no keys"));
        }
        let mut conflicts = 0;
        loop {
            let mut head = self.read_head(conflicts > 0).await?;
            if lex_cfg(&head.json).is_none() {
                return Err(Error::invalid(
                    "this generation has no lexical configuration (no keys)",
                ));
            }
            let found = self.index(&mut head).await?.resolve_keys(&wanted).await?;
            let missing: Vec<String> = wanted
                .iter()
                .filter(|k| !found.contains_key(*k))
                .cloned()
                .collect();
            let mut ids: Vec<u32> = found.values().copied().collect();
            ids.sort_unstable();
            ids.dedup();
            if ids.is_empty() {
                return Ok(DeleteResult {
                    gen: self.gen.clone(),
                    rev: head.rev,
                    count: 0,
                    key: String::new(),
                    missing,
                    conflicts,
                    cas_conflicts: 0,
                    current_updated: false,
                    live_count: None,
                });
            }
            let live = if self.tracking() {
                Some(
                    self.live_base(&mut head)
                        .await?
                        .saturating_sub(found.len() as u64),
                )
            } else {
                None
            };
            let tb = tomb_bytes(&ids);
            let mut next = head.inherit();
            let key = self
                .put_unique(&key_tombstones(&self.gen, head.rev + 1), &tb)
                .await?;
            push(
                &mut next,
                "tombstones",
                JsonValue::object([
                    ("rev", num((head.rev + 1) as f64)),
                    ("key", JsonValue::string(&key)),
                    ("count", num(ids.len() as f64)),
                ]),
            );
            next.set(
                "change",
                JsonValue::object([
                    ("op", JsonValue::string("delete")),
                    ("count", num(ids.len() as f64)),
                    ("keys", num(wanted.len() as f64)),
                    ("writer", JsonValue::string(WRITER)),
                ]),
            );
            if let Some(c) = self.try_commit(&head, next, live).await? {
                return Ok(DeleteResult {
                    gen: self.gen.clone(),
                    rev: c.rev,
                    count: ids.len(),
                    key,
                    missing,
                    conflicts,
                    cas_conflicts: c.cas_conflicts,
                    current_updated: c.current_updated,
                    live_count: live,
                });
            }
            self.lost_race(&mut conflicts).await?;
        }
    }

    /// Deletes documents by id: one tombstone set.
    pub async fn delete_ids(&self, ids: &[u32]) -> Result<DeleteResult> {
        if ids.is_empty() {
            return Err(Error::invalid("no ids"));
        }
        let tb = tomb_bytes(ids);
        let count = tb.len() / 4;
        let mut conflicts = 0;
        loop {
            let mut head = self.read_head(conflicts > 0).await?;
            let live = if self.tracking() {
                let hidden: HashSet<u32> = ids.iter().copied().collect();
                let ix = self.index(&mut head).await?;
                Some(live_after(ix, &hidden, &[]).await?)
            } else {
                None
            };
            let mut next = head.inherit();
            let key = self
                .put_unique(&key_tombstones(&self.gen, head.rev + 1), &tb)
                .await?;
            push(
                &mut next,
                "tombstones",
                JsonValue::object([
                    ("rev", num((head.rev + 1) as f64)),
                    ("key", JsonValue::string(&key)),
                    ("count", num(count as f64)),
                ]),
            );
            next.set(
                "change",
                JsonValue::object([
                    ("op", JsonValue::string("delete")),
                    ("count", num(count as f64)),
                    ("writer", JsonValue::string(WRITER)),
                ]),
            );
            if let Some(c) = self.try_commit(&head, next, live).await? {
                return Ok(DeleteResult {
                    gen: self.gen.clone(),
                    rev: c.rev,
                    count,
                    key,
                    missing: Vec::new(),
                    conflicts,
                    cas_conflicts: c.cas_conflicts,
                    current_updated: c.current_updated,
                    live_count: live,
                });
            }
            self.lost_race(&mut conflicts).await?;
        }
    }

    /// Merges the segments of the head into one base segment (`seg/base.{rev}.thread`) and commits a revision that
    /// lists it in their place. With `max_input_bytes`, merges the first contiguous run of at least two segments that
    /// fits the budget (minus 4 bytes per tombstoned id). It passes over a run whose merge would leave out a key (a
    /// set hides its newest copy) that has an older live copy before the run, because that copy would resolve again.
    /// Nothing is written when there is nothing to merge.
    pub async fn compact_segments(
        &self,
        max_input_bytes: Option<u64>,
    ) -> Result<CompactSegmentsResult> {
        if max_input_bytes == Some(0) {
            return Err(Error::invalid("maxInputBytes must be positive and finite"));
        }
        let gen = self.gen.clone();
        // forKeys, key, bytes, count, keys, edges
        let mut built: Option<(String, String, u64, u64, bool, bool)> = None;
        // The keys each run tried leaves out (kept for a retry), and the segment bytes held: those of the run in hand.
        let mut hidden_of: HashMap<String, Vec<String>> = HashMap::new();
        let mut held: HashMap<String, Vec<u8>> = HashMap::new();
        let mut read = 0u64;
        let mut conflicts = 0;
        loop {
            let mut head = self.read_head(conflicts > 0).await?;
            let rev = head.rev;
            let lex = lex_cfg(&head.json)
                .ok_or_else(|| Error::invalid("this generation has no lexical configuration"))?;
            let all: Vec<JsonValue> = head
                .json
                .get("segments")
                .and_then(JsonValue::as_array)
                .map(<[JsonValue]>::to_vec)
                .unwrap_or_default();
            let sets: Vec<JsonValue> = head
                .json
                .get("tombstones")
                .and_then(JsonValue::as_array)
                .map(<[JsonValue]>::to_vec)
                .unwrap_or_default();
            let f = |v: &JsonValue, k: &str| v.get(k).and_then(JsonValue::as_f64).unwrap_or(0.0);
            let no_op = |rev| CompactSegmentsResult {
                gen: gen.clone(),
                rev,
                merged: 0,
                key: None,
                count: 0,
                bytes: 0,
                read_bytes: 0,
                conflicts,
                current_updated: false,
                live_count: None,
            };
            let newest = sets.iter().map(|t| f(t, "rev")).fold(0.0, f64::max);
            // A contiguous run, so unmerged newer copies keep their precedence.
            let runs = match max_input_bytes {
                None if all.len() > 1 || (all.len() == 1 && newest > f(&all[0], "addedRev")) => {
                    vec![(0, all.len())]
                }
                None => Vec::new(),
                Some(max) => {
                    let sizes: Vec<f64> = all.iter().map(|s| f(s, "bytes")).collect();
                    let tombs = sets.iter().map(|t| f(t, "count") * 4.0).sum::<f64>();
                    bounded_runs(&sizes, max as f64 - tombs)
                }
            };
            if runs.is_empty() {
                return Ok(no_op(rev));
            }
            let seg_key = |s: &JsonValue| {
                s.get("key")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_string()
            };
            let store = self.store.as_ref();
            // Every set is read and checked (the new revision lists them all), also those the merge does not apply.
            let mut tsets = Vec::with_capacity(sets.len());
            for t in &sets {
                let k = seg_key(t);
                let b = store
                    .get(&k, None)
                    .await?
                    .ok_or_else(|| Error::not_found(format!("missing {k}")))?;
                if b.len() % 4 != 0 {
                    return Err(Error::corrupt(format!(
                        "{k}: {} bytes is not a list of u32 ids",
                        b.len()
                    )));
                }
                if (b.len() / 4) as f64 != f(t, "count") {
                    return Err(Error::corrupt(format!("{k}: wrong number of u32 ids")));
                }
                let scope = TombScope::parse(t.get("scope").and_then(JsonValue::as_str));
                tsets.push(TombSet {
                    rev: f(t, "rev") as u64,
                    ids: b
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect(),
                    scope,
                });
            }
            let mut chosen = None;
            for (start, end) in runs {
                let segs = &all[start..end];
                let added_rev = if max_input_bytes.is_none() {
                    (rev + 1) as f64
                } else {
                    segs.iter()
                        .map(|s| f(s, "addedRev"))
                        .fold(f64::MIN, f64::max)
                };
                // The merge applies the sets that its addedRev passes; readers apply the newer ones to it. A full merge
                // gets addedRev = the new rev, so it applies every set, including one a lost race added. A bounded
                // merge keeps the newest addedRev of its run, so it applies only the sets up to that rev. A newer set
                // applied in it would drop the newest copy of a key in the run, and an older copy of the key before the
                // run would resolve again. The merge is kept for a retry while the run, applied sets and lexical
                // configuration match.
                let for_keys = head
                    .json
                    .get("lex")
                    .into_iter()
                    .chain(segs.iter())
                    .chain(sets.iter().filter(|t| f(t, "rev") <= added_rev))
                    .map(JsonValue::to_json)
                    .collect::<Vec<_>>()
                    .join("|");
                let applied = tsets.iter().filter(|t| t.rev as f64 <= added_rev);
                let tomb = TombState::new(applied.cloned().collect());
                let skips: Vec<Option<Arc<Tombstones>>> = segs
                    .iter()
                    .map(|s| tomb.for_segment(f(s, "addedRev") as u64))
                    .collect();
                let edge_skips: Vec<Option<Arc<Tombstones>>> = segs
                    .iter()
                    .map(|s| match s.get("edges").and_then(JsonValue::as_bool) {
                        Some(true) => tomb.for_edges(f(s, "addedRev") as u64),
                        _ => None,
                    })
                    .collect();
                // A set up to addedRev can hide the newest copy of a key too. The merge then leaves the key out, and
                // nothing says any more that it is absent: do not merge the run when an older copy before it is live. A
                // run from the oldest segment has nothing before it. The answer can change with the head, so a retry
                // asks again.
                if start > 0 && skips.iter().any(Option::is_some) {
                    if !hidden_of.contains_key(&for_keys) {
                        read += read_run(store, segs, &mut held).await?;
                        let keys = segment::hidden_keys(&merge_inputs(segs, &held, &skips))
                            .map_err(|e| Error::corrupt(e.to_string()))?;
                        hidden_of.insert(for_keys.clone(), keys);
                    }
                    let hidden = &hidden_of[&for_keys];
                    if !hidden.is_empty() {
                        let ix = self.index(&mut head).await?;
                        if !ix.resolve_keys_before(hidden, start).await?.is_empty() {
                            continue;
                        }
                    }
                }
                chosen = Some((start, segs, added_rev, for_keys, skips, edge_skips));
                break;
            }
            let Some((start, segs, added_rev, for_keys, skips, edge_skips)) = chosen else {
                return Ok(CompactSegmentsResult {
                    read_bytes: read,
                    ..no_op(rev)
                });
            };
            if built.as_ref().is_none_or(|b| b.0 != for_keys) {
                read += read_run(store, segs, &mut held).await?;
                let inputs: Vec<MergeInput> = merge_inputs(segs, &held, &skips)
                    .into_iter()
                    .zip(&edge_skips)
                    .map(|((bytes, hidden), e)| MergeInput {
                        bytes,
                        hidden,
                        hidden_edges: e.as_deref(),
                    })
                    .collect();
                let out = segment::merge_sides(&inputs, &lex.options(false)?)
                    .map_err(|e| Error::corrupt(e.to_string()))?;
                let opened = Segment::open(&out).map_err(|e| Error::corrupt(e.to_string()))?;
                let meta =
                    JsonValue::parse(opened.meta()).map_err(|e| Error::corrupt(e.to_string()))?;
                let count = meta
                    .get("docs")
                    .and_then(|d| d.get("n"))
                    .or_else(|| meta.get("lex").and_then(|l| l.get("num_docs")))
                    .and_then(JsonValue::as_f64)
                    .unwrap_or(0.0) as u64;
                let edges = meta.get("edges");
                let sources = edges
                    .and_then(|e| e.get("sources"))
                    .and_then(JsonValue::as_f64)
                    .unwrap_or(0.0) as u64;
                let count = count.max(sources);
                let has_keys = meta.get("keys").is_some();
                let key = self
                    .put_unique(&key_segment_base(&gen, rev + 1), &out)
                    .await?;
                held.clear();
                built = Some((
                    for_keys,
                    key,
                    out.len() as u64,
                    count,
                    has_keys,
                    edges.is_some(),
                ));
            }
            let (_, key, bytes, count, has_keys, has_edges) = built.clone().expect("built");
            let mut reference = JsonValue::object([
                ("seq", num(0)),
                ("key", JsonValue::string(&key)),
                ("addedRev", num(added_rev)),
                ("count", num(count as f64)),
                ("bytes", num(bytes as f64)),
                ("lex", JsonValue::Bool(true)),
                ("docs", JsonValue::Bool(lex.docs)),
                ("text", JsonValue::Bool(lex.docs && lex.text)),
            ]);
            if has_keys {
                reference.set("keys", JsonValue::Bool(true));
            }
            if has_edges {
                reference.set("edges", JsonValue::Bool(true));
            }
            reference.set("base", JsonValue::Bool(true));
            let mut segments: Vec<JsonValue> = all[..start].to_vec();
            segments.push(reference);
            segments.extend_from_slice(&all[start + segs.len()..]);
            // Sets only the lexical side held go once no segment predates them; the dense compaction drops the others.
            let lexical_only_gen = !head.manifest.has_dense()
                && head.manifest.deltas.is_empty()
                && head.json.get("vectors").and_then(JsonValue::as_f64) == Some(0.0);
            let lex_only = |t: &JsonValue| match t.get("scope").and_then(JsonValue::as_str) {
                Some("lexical" | "edges") => true,
                None => lexical_only_gen,
                _ => false,
            };
            let kept: Vec<JsonValue> = sets
                .iter()
                .filter(|t| {
                    !(lex_only(t) && !segments.iter().any(|x| f(x, "addedRev") < f(t, "rev")))
                })
                .cloned()
                .collect();
            let dropped = sets.len() - kept.len();
            let mut next = head.inherit();
            next.set("segments", JsonValue::Array(segments));
            next.set("tombstones", JsonValue::Array(kept));
            let mut change = JsonValue::object([
                ("op", JsonValue::string("compact-segments")),
                ("merged", num(segs.len() as f64)),
                ("count", num(count as f64)),
            ]);
            if dropped > 0 {
                change.set("droppedTombstoneSets", num(dropped as f64));
            }
            change.set("writer", JsonValue::string(WRITER));
            next.set("change", change);
            let live = self.live_unchanged(&mut head).await?;
            if let Some(c) = self.try_commit(&head, next, live).await? {
                return Ok(CompactSegmentsResult {
                    gen: gen.clone(),
                    rev: c.rev,
                    merged: segs.len(),
                    key: Some(key),
                    count,
                    bytes,
                    read_bytes: read,
                    conflicts,
                    current_updated: c.current_updated,
                    live_count: live,
                });
            }
            self.lost_race(&mut conflicts).await?;
        }
    }

    /// Commits a revision whose only change is one manifest field.
    async fn configure(
        &self,
        op: &str,
        field: &str,
        mut make: impl FnMut(&Head) -> Result<JsonValue>,
    ) -> Result<ConfigureResult> {
        let mut conflicts = 0;
        loop {
            let mut head = self.read_head(conflicts > 0).await?;
            let config = make(&head)?;
            let mut next = head.inherit();
            next.set(field, config.clone());
            next.set(
                "change",
                JsonValue::object([
                    ("op", JsonValue::string(op)),
                    ("writer", JsonValue::string(WRITER)),
                ]),
            );
            let live = self.live_unchanged(&mut head).await?;
            if let Some(c) = self.try_commit(&head, next, live).await? {
                return Ok(ConfigureResult {
                    gen: self.gen.clone(),
                    rev: c.rev,
                    config,
                    conflicts,
                    current_updated: c.current_updated,
                });
            }
            self.lost_race(&mut conflicts).await?;
        }
    }

    /// Commits the attribute schema (`manifest.attrs`) from a schema or a field spec map. A schema only grows.
    pub async fn configure_attrs(&self, spec: &JsonValue) -> Result<ConfigureResult> {
        let (first, is_schema) = schema_from(spec, None)?;
        self.configure("configure-attrs", "attrs", |head| {
            let prev = head.json.get("attrs").filter(|a| truthy(a));
            let schema = match prev {
                Some(p) if !is_schema => schema_from(spec, Some(p))?.0,
                _ => first.clone(),
            };
            if let Some(p) = prev {
                if !schema_extends(p, &schema) {
                    return Err(Error::invalid(
                        "the attribute schema can only add fields or enum values (existing fields keep their layout)",
                    ));
                }
            }
            Ok(schema)
        })
        .await
    }

    /// Commits a (new or changed) lexical configuration (`manifest.lex`). The tokenizer of a generation with
    /// segments cannot change.
    pub async fn configure_lexical(&self, config: &JsonValue) -> Result<ConfigureResult> {
        let config = config.clone().normalized();
        let tj = match config.get("tokenizer") {
            None | Some(JsonValue::Null) => "{}".to_string(),
            Some(t) => t.to_json(),
        };
        let cfg = TokenizerConfig::from_json(&tj).map_err(|e| Error::invalid(e.to_string()))?;
        Tokenizer::new(&cfg).map_err(|e| Error::invalid(e.to_string()))?;
        if let Some(l) = config.get("lengths") {
            if l.as_str() != Some("exact") && l.as_str() != Some("byte") {
                return Err(Error::invalid("lengths must be \"exact\" or \"byte\""));
            }
        }
        if config
            .get("k1")
            .and_then(JsonValue::as_f64)
            .is_some_and(|k| k.is_nan() || k < 0.0)
        {
            return Err(Error::invalid("k1 must be >= 0"));
        }
        if config
            .get("b")
            .and_then(JsonValue::as_f64)
            .is_some_and(|b| !(0.0..=1.0).contains(&b))
        {
            return Err(Error::invalid("b must be in [0, 1]"));
        }
        self.configure("configure-lex", "lex", |head| {
            let has_segments = !head.manifest.segments.is_empty();
            if let (Some(old), true) = (head.json.get("lex").filter(|l| truthy(l)), has_segments) {
                let t = |v: Option<&JsonValue>| v.cloned().unwrap_or(JsonValue::Null).to_json();
                if t(old.get("tokenizer")) != t(config.get("tokenizer")) {
                    return Err(Error::invalid(
                        "the tokenizer of a generation with segments cannot change (build a new generation)",
                    ));
                }
            }
            Ok(config.clone())
        })
        .await
    }
}
