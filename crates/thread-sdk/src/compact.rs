//! Dense compaction, ported from the TypeScript SDK (`compact.ts`, `docs/update-path.md` "Compaction"). One call
//! folds a bounded slice of delta segments into new slab revisions, splits the rewritten cells that pass
//! `maxCellEntries` (2-means), drops the tombstone sets that nothing references any more, and merges the runs of sets
//! that no data object tells apart. It writes the objects and the manifest fields of the TypeScript SDK, and it takes
//! the same `compact.lock`, so the two can compact one index.
//!
//! The slice is bounded by cells, by time and by memory: whole deltas, oldest first. A call that plans always folds
//! at least the oldest delta, or splits the cell that keeps it out.
//!
//! One rule is stricter than in TypeScript: an object is never replaced here. A slab's key comes from its cell and the
//! base revision, so a call that stopped can leave one. The next call on that base takes it when the bytes are equal.
//! Else the call ends with a conflict, and the first call after the next revision writes other keys.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};
use thread_core::delta::{DeltaView, DELTA_ENTRY_BYTES, DELTA_HEADER};
use thread_core::kmeans::split_cell;
use thread_core::part;
use thread_core::pq::Codebook;
use thread_core::quant::decode_residual_sq8;
use thread_core::route::CentroidTree;
use thread_core::routing::{encode_grouped, encode_rows, Elem, GroupedTable};
use thread_core::slab::{split_records, SlabView, SlabWriter};
use thread_core::tomb::Tombstones;

use crate::error::{Error, ErrorKind, Result};
use crate::join::{join2, try_join_all};
use crate::json::JsonValue;
use crate::revision::get_required;
use crate::store::{BlobStore, BoxFuture, ByteRange, PutOptions};
use crate::wire::{keys, parse_slabs_table, IndexFiles, Manifest, SlabRow};
use crate::write::{json_to_serde, num, Head, Writer};

// ---- policy and pressure ----

/// The update pressure of a revision: what the thresholds of `manifest.compaction` are compared with.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CompactionPressure {
    pub deltas: usize,
    pub delta_bytes: u64,
    pub delta_entries: u64,
    /// Tombstone ids over all sets (with repeats).
    pub tombstones: u64,
    pub tomb_sets: usize,
}

/// Whether a revision is due for a dense compaction ([`compaction_status`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CompactionStatus {
    /// A threshold is exceeded. False when the generation has no policy.
    pub due: bool,
    pub reasons: Vec<String>,
    pub pressure: CompactionPressure,
}

/// The update pressure of a revision and the thresholds it exceeds (no reads, only the manifest).
pub fn compaction_status(m: &Manifest) -> CompactionStatus {
    let r = Refs::of(m);
    let pressure = CompactionPressure {
        deltas: r.deltas.len(),
        delta_bytes: r.deltas.iter().map(|d| d.bytes).sum(),
        delta_entries: r.deltas.iter().map(|d| d.count).sum(),
        tombstones: r.sets.iter().map(|t| t.count).sum(),
        tomb_sets: r.sets.len(),
    };
    let mut reasons = Vec::new();
    if let Some(p) = m.json.get("compaction").filter(|p| p.is_object()) {
        let mut over = |name: &str, have: u64, max: &str| {
            if let Some(max) = uint(p.get(max)).filter(|max| have > *max) {
                reasons.push(format!("{name} {have} > {max}"));
            }
        };
        over("deltas", pressure.deltas as u64, "maxDeltas");
        over("deltaBytes", pressure.delta_bytes, "maxDeltaBytes");
        over("tombstones", pressure.tombstones, "maxTombstones");
    }
    CompactionStatus {
        due: !reasons.is_empty(),
        reasons,
        pressure,
    }
}

// ---- options and result ----

/// Options of [`Writer::compact`]. The defaults come from `manifest.compaction`, else they are the ones given here.
#[derive(Clone, Debug, Default)]
pub struct CompactOptions {
    /// Run also when no threshold of `manifest.compaction` is exceeded, and split oversized cells.
    pub force: bool,
    /// The estimated peak memory of the call (default 48 MiB). It also sizes the cells: with a small budget they are
    /// split before `maxCellEntries`, so that a call with the same budget can always split them again. Use one budget
    /// for a generation.
    pub max_bytes: Option<u64>,
    /// Cells one call may rewrite (default 256).
    pub cells_per_run: Option<usize>,
    /// The time of the call in milliseconds (default 27,000). No cell starts after it, less the time kept for the
    /// commit; the cells that the oldest delta needs run whatever the time.
    pub deadline_ms: Option<u64>,
    /// Cells in flight at most (default 4; fewer when `max_bytes` does not hold more).
    pub concurrency: Option<usize>,
    /// The entries past which a cell is split (0: no splits).
    pub max_cell_entries: Option<u64>,
    /// A slice of more cells than this waits with its splits (default 160).
    pub split_cells_per_run: Option<usize>,
    /// Also rewrite the cells that keep tombstone sets alive. Default: when the tombstone threshold is exceeded, or
    /// with `force`.
    pub purge: Option<bool>,
    /// Take `idx/{gen}/compact.lock` (default true).
    pub lock: Option<bool>,
    /// The lock's owner (default random). A stable owner takes over the lock that its own stopped run left at once,
    /// not after 10 minutes. Two calls with one owner must not run at the same time.
    pub owner: Option<String>,
    /// Add the run to `idx/{gen}/compact.last.json` (default true).
    pub record: Option<bool>,
    /// Merge the runs of 8 or more tombstone sets that no data object tells apart (default true).
    pub merge_tombstone_sets: Option<bool>,
}

/// How a compaction ended.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CompactOutcome {
    /// The slice is in a new revision.
    Committed,
    /// The deadline cut the slice; the finished part is in a new revision.
    Partial,
    /// Nothing to do.
    #[default]
    Noop,
    /// Deltas wait, and this call could do nothing for them (its splits were deferred).
    Blocked,
    /// Another run holds `compact.lock`.
    Locked,
    /// The deadline passed before anything could be committed.
    Deadline,
    /// Another writer changed what the slice depends on, or an earlier call left a slab with other bytes.
    Conflict,
}

impl CompactOutcome {
    pub fn as_str(self) -> &'static str {
        match self {
            CompactOutcome::Committed => "committed",
            CompactOutcome::Partial => "partial",
            CompactOutcome::Noop => "noop",
            CompactOutcome::Blocked => "blocked",
            CompactOutcome::Locked => "locked",
            CompactOutcome::Deadline => "deadline",
            CompactOutcome::Conflict => "conflict",
        }
    }
}

/// One split: the entries before, and in the two halves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitDone {
    pub cell: u32,
    pub new_cell: u32,
    pub entries: u64,
    pub a: u64,
    pub b: u64,
}

/// What a compaction did.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CompactResult {
    pub gen: String,
    pub outcome: CompactOutcome,
    /// The head after the call.
    pub rev: u64,
    /// The revision the slice was planned on.
    pub base_rev: Option<u64>,
    /// The revision that the committed one was built on (a writer may have added revisions after `base_rev`).
    pub parent_rev: Option<u64>,
    /// Cells rewritten in the new revision (the new cells of splits too).
    pub cells: usize,
    /// Delta segments folded into slabs.
    pub folded: usize,
    pub remaining_deltas: usize,
    /// Deltas that were read and did not fit in the slice.
    pub skipped_deltas: usize,
    /// Deltas whose cells were read, and tombstone sets whose ids were read.
    pub read_deltas: usize,
    pub read_tomb_sets: usize,
    /// Cells rewritten only to let tombstone sets go.
    pub purge_cells: usize,
    pub splits: Vec<SplitDone>,
    /// Cells over the cap whose split waits for a later call.
    pub splits_deferred: Vec<u32>,
    /// Cells split on their own because they kept a delta from folding.
    pub presplit: Vec<u32>,
    /// Cells of the head after the call.
    pub k: usize,
    /// The revs of the tombstone sets that left the manifest.
    pub dropped_tombstone_sets: Vec<u64>,
    /// Tombstone sets replaced by merged ones.
    pub merged_tombstone_sets: usize,
    /// Tombstone sets of the head after the call.
    pub tomb_sets: usize,
    pub read_bytes: u64,
    pub written_bytes: u64,
    /// The planner's estimate of the peak memory.
    pub estimated_peak_bytes: u64,
    /// The thresholds exceeded when the call started.
    pub reasons: Vec<String>,
    /// Whether another call has work.
    pub more: bool,
    /// Lost manifest races.
    pub conflicts: u32,
    pub current_updated: bool,
    /// The lock was one that a stopped run left.
    pub stale_lock_taken: bool,
    pub note: Option<String>,
}

pub const COMPACT_DEFAULT_MAX_BYTES: u64 = 48 * 1024 * 1024;
/// A `compact.lock` older than this is abandoned.
pub const COMPACT_LOCK_STALE_MS: u64 = 10 * 60 * 1000;
const DEFAULT_CELLS_PER_RUN: usize = 256;
const DEFAULT_DEADLINE_MS: u64 = 27_000;
const DEFAULT_SPLIT_CELLS_PER_RUN: usize = 160;
const DEFAULT_CONCURRENCY: usize = 4;
/// Time kept for the commit when deciding whether to start another cell (more with splits: fine means and tree).
const COMMIT_RESERVE_MS: u64 = 2_500;
const SPLIT_EXTRA_RESERVE_MS: f64 = 4_500.0;
const SPLIT_RESERVE_FINE_BYTES: f64 = 25.0 * 1024.0 * 1024.0;
/// Deltas whose cells are read at once, oldest first. The first window is always read.
const DELTA_READ_WINDOW: usize = 8;
/// The slice is full once this many deltas in a row could not join it.
const SLICE_FULL_SKIPS: usize = 16;
/// Deltas up to this size are read whole (one get) instead of by two range gets.
const DELTA_WHOLE_BYTES: u64 = 64 * 1024;
const TOMB_READ_CONCURRENCY: usize = 8;
/// Peak memory of a fold: `3 x old + 6 x new` slab bytes; of a split `8 x` the merged slab and its decoded vectors.
const FOLD_OLD_FACTOR: f64 = 3.0;
const FOLD_NEW_FACTOR: f64 = 6.0;
const SPLIT_FACTOR: f64 = 8.0;
const CALL_OVERHEAD: f64 = 1024.0 * 1024.0;
const LIMIT_TOMBSTONES: u64 = 50_000;
/// A run of sets merges once it has this many members.
const MERGE_MIN_SETS: usize = 8;
/// Sets a call reads only to merge them.
const MERGE_READS: usize = 256;
/// Merge reads stop this long before the deadline.
const MERGE_RESERVE_MS: u64 = 1_000;

// ---- the refs of a manifest ----

fn uint(v: Option<&Value>) -> Option<u64> {
    let v = v?;
    v.as_u64().or_else(|| {
        v.as_f64()
            .filter(|f| *f >= 0.0 && f.fract() == 0.0)
            .map(|f| f as u64)
    })
}

#[derive(Clone, Debug)]
struct Delta {
    seq: u64,
    key: String,
    count: u64,
    bytes: u64,
    added_rev: u64,
}

/// A tombstone set. A scope this SDK does not know hides every side, and such a set is never merged.
#[derive(Clone, Debug)]
struct Set {
    rev: u64,
    key: String,
    count: u64,
    scope: Option<String>,
}

impl Set {
    fn hides_dense(&self) -> bool {
        hides_dense(self.scope.as_deref())
    }
    /// Whether it hides the lexical side or the edges: both are in the segments.
    fn hides_in_segments(&self) -> bool {
        self.scope.as_deref() != Some("dense")
    }
    fn to_json(&self) -> JsonValue {
        let mut t = JsonValue::object([
            ("rev", num(self.rev as f64)),
            ("key", JsonValue::string(&self.key)),
            ("count", num(self.count as f64)),
        ]);
        if let Some(s) = &self.scope {
            t.set("scope", JsonValue::string(s));
        }
        t
    }
}

fn hides_dense(scope: Option<&str>) -> bool {
    !matches!(scope, Some("lexical" | "edges"))
}

struct Refs {
    deltas: Vec<Delta>,
    sets: Vec<Set>,
    /// `addedRev` of each lexical segment.
    segments: Vec<u64>,
}

impl Refs {
    fn of(m: &Manifest) -> Refs {
        let list = |f: &str| {
            (m.json.get(f).and_then(Value::as_array))
                .map(Vec::as_slice)
                .unwrap_or_default()
        };
        let n = |v: &Value, f: &str| uint(v.get(f)).unwrap_or(0);
        let s = |v: &Value, f: &str| v.get(f).and_then(Value::as_str).map(str::to_string);
        Refs {
            deltas: (list("deltas").iter())
                .map(|d| Delta {
                    seq: n(d, "seq"),
                    key: s(d, "key").unwrap_or_default(),
                    count: n(d, "count"),
                    bytes: n(d, "bytes"),
                    added_rev: n(d, "addedRev"),
                })
                .collect(),
            sets: (list("tombstones").iter())
                .map(|t| Set {
                    rev: n(t, "rev"),
                    key: s(t, "key").unwrap_or_default(),
                    count: n(t, "count"),
                    scope: s(t, "scope"),
                })
                .collect(),
            segments: list("segments").iter().map(|x| n(x, "addedRev")).collect(),
        }
    }
}

// ---- the lock ----

pub fn compact_lock_key(gen: &str) -> String {
    format!("idx/{gen}/compact.lock")
}
pub fn compact_last_key(gen: &str) -> String {
    format!("idx/{gen}/compact.last.json")
}

struct Lock {
    owner: String,
    ms: u64,
    at: String,
    released: bool,
    etag: String,
}

fn unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

fn json_put(o: PutOptions) -> PutOptions {
    o.with_content_type("application/json")
}

async fn read_lock(store: &dyn BlobStore, gen: &str) -> Result<Option<Lock>> {
    let key = compact_lock_key(gen);
    let Some(h) = store.head(&key).await? else {
        return Ok(None);
    };
    let Some(b) = store.get(&key, None).await? else {
        return Ok(None);
    };
    let v: Value = serde_json::from_slice(&b).unwrap_or(Value::Null);
    let s = |f: &str| v.get(f).and_then(Value::as_str).unwrap_or("?").to_string();
    Ok(Some(Lock {
        owner: s("owner"),
        ms: uint(v.get("ms")).unwrap_or(0),
        at: s("at"),
        released: v.get("released").and_then(Value::as_bool) == Some(true),
        etag: h.etag,
    }))
}

/// `Ok(stale)`: the lock is held now (`stale`: it was one that a stopped run left). `Err(who)`: another run has it.
async fn acquire_lock(
    store: &dyn BlobStore,
    gen: &str,
    owner: &str,
    at: &str,
    trigger: &Value,
) -> Result<std::result::Result<bool, String>> {
    let now = unix_ms();
    let body = json!({"owner": owner, "ms": now, "at": at, "trigger": trigger}).to_string();
    let key = compact_lock_key(gen);
    for _ in 0..2 {
        let o = json_put(PutOptions::if_absent());
        if store.put(&key, body.as_bytes(), o).await?.is_some() {
            return Ok(Ok(false));
        }
        let Some(cur) = read_lock(store, gen).await? else {
            continue;
        };
        let stale = now.saturating_sub(cur.ms) >= COMPACT_LOCK_STALE_MS;
        if !(cur.released || cur.owner == owner || stale) {
            return Ok(Err(format!("{} since {}", cur.owner, cur.at)));
        }
        let o = json_put(PutOptions::if_match(cur.etag));
        return Ok(match store.put(&key, body.as_bytes(), o).await? {
            Some(_) => Ok(true),
            None => Err("a run that took it over just now".into()),
        });
    }
    Ok(Err("a run that ended just now".into()))
}

/// Deletes the lock when it is still ours. A store without deletes gets it marked as released.
async fn release_lock(store: &dyn BlobStore, gen: &str, owner: &str, at: &str) -> Result<()> {
    let Some(cur) = read_lock(store, gen).await? else {
        return Ok(());
    };
    if cur.owner != owner || cur.released {
        return Ok(());
    }
    let key = compact_lock_key(gen);
    if store.delete(&key).await.is_err() {
        let body = json!({"owner": owner, "ms": 0, "at": at, "released": true}).to_string();
        let o = json_put(PutOptions::if_match(cur.etag));
        store.put(&key, body.as_bytes(), o).await?;
    }
    Ok(())
}

async fn record_run(store: &dyn BlobStore, gen: &str, run: Value) -> Result<()> {
    let key = compact_last_key(gen);
    let head = store.head(&key).await?;
    let prev = match &head {
        Some(_) => store.get(&key, None).await?,
        None => None,
    };
    let mut recent = vec![run.clone()];
    let prev: Option<Value> = prev.and_then(|b| serde_json::from_slice(&b).ok());
    if let Some(old) = prev
        .as_ref()
        .and_then(|p| p.get("recent"))
        .and_then(Value::as_array)
    {
        recent.extend(old.iter().take(20).cloned());
    }
    let body = json!({"last": run, "recent": recent}).to_string();
    let o = json_put(match head {
        Some(h) => PutOptions::if_match(h.etag),
        None => PutOptions::if_absent(),
    });
    store.put(&key, body.as_bytes(), o).await?;
    Ok(())
}

// ---- reads ----

/// A delta and its entries per cell, in the order of the first entry of each cell.
#[derive(Clone)]
struct DeltaCells {
    delta: Delta,
    counts: Vec<(u32, u64)>,
}

/// The entries per cell of a delta: two range reads, or one read of the whole segment when it is small (then its bytes
/// are returned too, for the fold).
async fn read_delta_cells(
    store: &dyn BlobStore,
    d: &Delta,
) -> Result<(DeltaCells, Option<Vec<u8>>)> {
    let missing = || Error::not_found(format!("missing {}", d.key));
    let whole = d.bytes <= DELTA_WHOLE_BYTES;
    let range = |offset: usize, length: usize| {
        Some(ByteRange {
            offset: offset as u64,
            length: length as u64,
        })
    };
    let u32_at = |b: &[u8], at: usize| {
        b.get(at..at + 4)
            .map(|x| u32::from_le_bytes([x[0], x[1], x[2], x[3]]))
            .ok_or_else(|| Error::corrupt(format!("{} is cut", d.key)))
    };
    let head = store
        .get(&d.key, if whole { None } else { range(0, DELTA_HEADER) })
        .await?
        .ok_or_else(missing)?;
    if head.get(..4) != Some(thread_core::delta::DELTA_MAGIC.as_slice()) {
        return Err(Error::corrupt(format!("{} is not a delta segment", d.key)));
    }
    let (n, off) = (u32_at(&head, 12)? as usize, u32_at(&head, 24)? as usize);
    let table = if whole || n == 0 {
        None
    } else {
        Some(
            store
                .get(&d.key, range(off, n * DELTA_ENTRY_BYTES))
                .await?
                .ok_or_else(missing)?,
        )
    };
    let (b, off) = match &table {
        Some(t) => (t, 0),
        None => (&head, off),
    };
    let mut at: HashMap<u32, usize> = HashMap::new();
    let mut counts: Vec<(u32, u64)> = Vec::new();
    for i in 0..n {
        let cell = u32_at(b, off + i * DELTA_ENTRY_BYTES + 4)?;
        let j = *at.entry(cell).or_insert_with(|| {
            counts.push((cell, 0));
            counts.len() - 1
        });
        counts[j].1 += 1;
    }
    let cells = DeltaCells {
        delta: d.clone(),
        counts,
    };
    Ok((cells, whole.then_some(head)))
}

/// The ids of tombstone sets, read when first needed and kept for the call.
#[derive(Default)]
struct TombIds {
    ids: HashMap<String, Arc<Vec<u32>>>,
    read: usize,
}

impl TombIds {
    fn has(&self, s: &Set) -> bool {
        self.ids.contains_key(&s.key)
    }

    async fn load<'s>(
        &mut self,
        store: &dyn BlobStore,
        sets: impl IntoIterator<Item = &'s Set>,
    ) -> Result<()> {
        let mut want: Vec<String> = Vec::new();
        for s in sets {
            if !self.has(s) && !want.contains(&s.key) {
                want.push(s.key.clone());
            }
        }
        for some in want.chunks(TOMB_READ_CONCURRENCY) {
            let got = try_join_all(
                some.iter()
                    .map(|k| Box::pin(get_required(store, k)) as BoxFuture<'_, Result<Vec<u8>>>)
                    .collect(),
            )
            .await?;
            for (k, b) in some.iter().zip(got) {
                let ids = Tombstones::from_bytes(&b)
                    .map_err(|e| Error::corrupt(format!("{k}: {e}")))?
                    .ids()
                    .to_vec();
                self.ids.insert(k.clone(), Arc::new(ids));
                self.read += 1;
            }
        }
        Ok(())
    }

    /// The ids of a set that is loaded.
    fn of(&self, s: &Set) -> &[u32] {
        self.ids.get(&s.key).map_or(&[], |v| v.as_slice())
    }

    fn union<'s>(&self, sets: impl IntoIterator<Item = &'s Set>) -> Vec<u32> {
        let mut out: Vec<u32> = Vec::new();
        for s in sets {
            out.extend_from_slice(self.of(s));
        }
        out.sort_unstable();
        out.dedup();
        out
    }
}

// ---- dropping and merging tombstone sets ----

/// Whether each set can leave the manifest. The dense side holds a set while a remaining delta predates it, a slab
/// written at a rev in (0, its rev] remains, or one of its ids is a build id; the lexical side while a segment
/// predates it. `None`: only the test of the ids is left.
fn droppable_by_refs(
    sets: &[Set],
    deltas: &[&Delta],
    slabs: &[SlabRow],
    base_ids: u64,
    segments: &[u64],
) -> Vec<Option<bool>> {
    let delta = deltas.iter().map(|d| d.added_rev).min();
    let segment = segments.iter().copied().min();
    let slab = slabs.iter().map(|r| r.slab_rev).filter(|r| *r > 0).min();
    sets.iter()
        .map(|t| {
            if t.hides_in_segments() && segment.is_some_and(|s| s < t.rev) {
                return Some(false);
            }
            if !t.hides_dense() {
                return Some(true);
            }
            if delta.is_some_and(|d| d < t.rev) || slab.is_some_and(|s| s <= t.rev) {
                return Some(false);
            }
            (base_ids == 0).then_some(true)
        })
        .collect()
}

async fn droppable_sets(
    store: &dyn BlobStore,
    sets: &[Set],
    deltas: &[&Delta],
    slabs: &[SlabRow],
    base_ids: u64,
    segments: &[u64],
    ids: &mut TombIds,
) -> Result<Vec<bool>> {
    let pre = droppable_by_refs(sets, deltas, slabs, base_ids, segments);
    let need = sets.iter().zip(&pre).filter(|(_, p)| p.is_none());
    ids.load(store, need.map(|(s, _)| s)).await?;
    Ok(sets
        .iter()
        .zip(pre)
        .map(|(s, p)| p.unwrap_or_else(|| !has_build_ids(ids.of(s), base_ids)))
        .collect())
}

fn has_build_ids(ids: &[u32], base_ids: u64) -> bool {
    ids.iter().any(|&id| u64::from(id) < base_ids)
}

/// The runs of two or more sets that no data object tells apart, as indexes into `sets`: each can be replaced by one
/// set at the rev of its newest member (`tombMergeRuns` of the TypeScript SDK has the proof).
fn tomb_merge_runs(
    sets: &[Set],
    deltas: &[&Delta],
    slabs: &[SlabRow],
    segments: &[u64],
) -> Vec<Vec<usize>> {
    let d: BTreeSet<u64> = deltas.iter().map(|x| x.added_rev).collect();
    let s: BTreeSet<u64> = slabs
        .iter()
        .map(|r| r.slab_rev)
        .filter(|r| *r > 0)
        .collect();
    let g: BTreeSet<u64> = segments.iter().copied().collect();
    // Whether a value lies in [lo, hi).
    let any = |b: &BTreeSet<u64>, lo: u64, hi: u64| lo < hi && b.range(lo..hi).next().is_some();
    let mut out = Vec::new();
    for scope in [None, Some("dense"), Some("lexical"), Some("edges")] {
        let mut members: Vec<usize> = (0..sets.len())
            .filter(|&i| sets[i].scope.as_deref() == scope)
            .collect();
        members.sort_by_key(|&i| sets[i].rev);
        let mut run: Vec<usize> = Vec::new();
        for i in members {
            if let Some(&p) = run.last() {
                let (p, t) = (sets[p].rev, sets[i].rev);
                let apart = (hides_dense(scope) && (any(&d, p, t) || any(&s, p + 1, t + 1)))
                    || (scope != Some("dense") && any(&g, p, t));
                if apart {
                    if run.len() >= 2 {
                        out.push(std::mem::take(&mut run));
                    }
                    run.clear();
                }
            }
            run.push(i);
        }
        if run.len() >= 2 {
            out.push(run);
        }
    }
    out
}

fn mergeable_runs(
    sets: &[Set],
    deltas: &[&Delta],
    slabs: &[SlabRow],
    segments: &[u64],
) -> Vec<Vec<usize>> {
    let mut runs = tomb_merge_runs(sets, deltas, slabs, segments);
    runs.retain(|r| r.len() >= MERGE_MIN_SETS);
    runs
}

/// The reads for merges that a call has left, and the merged objects it wrote (a retry of the commit takes them again).
struct MergeBudget {
    reads: usize,
    until: Instant,
    written: HashMap<String, String>,
}

struct Merged {
    sets: Vec<Set>,
    merged: usize,
    into: usize,
}

/// Replaces runs of `sets` by merged sets, the longest runs first, with the ids the call has read and as many others as
/// the budget allows. Sets with build ids are never dropped, so they merge only with each other.
async fn merge_tomb_sets(
    w: &Writer,
    sets: Vec<Set>,
    mut runs: Vec<Vec<usize>>,
    base_ids: u64,
    ids: &mut TombIds,
    budget: &mut MergeBudget,
) -> Result<Merged> {
    runs.sort_by(|x, y| (y.len().cmp(&x.len())).then(sets[x[0]].rev.cmp(&sets[y[0]].rev)));
    for run in &runs {
        let unread: Vec<usize> = run
            .iter()
            .copied()
            .filter(|&i| !ids.has(&sets[i]))
            .collect();
        let mut at = 0;
        while at < unread.len() && budget.reads > 0 && Instant::now() < budget.until {
            let n = TOMB_READ_CONCURRENCY
                .min(budget.reads)
                .min(unread.len() - at);
            budget.reads -= n;
            let some = unread[at..at + n].iter().map(|&i| &sets[i]);
            ids.load(w.store.as_ref(), some).await?;
            at += n;
        }
    }
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for run in &runs {
        let known: Vec<usize> = run.iter().copied().filter(|&i| ids.has(&sets[i])).collect();
        if !sets[run[0]].hides_dense() || base_ids == 0 {
            groups.push(known);
        } else {
            let (build, rest) =
                (known.into_iter()).partition(|&i| has_build_ids(ids.of(&sets[i]), base_ids));
            groups.extend([build, rest]);
        }
    }
    groups.retain(|g| g.len() >= 2);
    // The merged set stands at its newest member's place; the other members leave the list.
    let mut replaced: HashMap<usize, Option<Set>> = HashMap::new();
    for g in &groups {
        let (first, last) = (&sets[g[0]], &sets[g[g.len() - 1]]);
        let memo = g
            .iter()
            .map(|&i| sets[i].key.as_str())
            .collect::<Vec<_>>()
            .join("|");
        let union = ids.union(g.iter().map(|&i| &sets[i]));
        let key = match budget.written.get(&memo) {
            Some(k) => k.clone(),
            None => {
                let name = format!("idx/{}/tombstones.{}.m{}.u32", w.gen, last.rev, first.rev);
                let k = w.put_unique(&name, &crate::wire::id_bytes(&union)).await?;
                budget.written.insert(memo, k.clone());
                k
            }
        };
        let one = Set {
            rev: last.rev,
            key,
            count: union.len() as u64,
            scope: last.scope.clone(),
        };
        replaced.extend(g[..g.len() - 1].iter().map(|&i| (i, None)));
        replaced.insert(g[g.len() - 1], Some(one));
    }
    Ok(Merged {
        merged: groups.iter().map(Vec::len).sum(),
        into: groups.len(),
        sets: (sets.into_iter().enumerate())
            .filter_map(|(i, s)| replaced.remove(&i).unwrap_or(Some(s)))
            .collect(),
    })
}

// ---- the plan ----

fn fold_peak(old: f64, new: f64) -> f64 {
    FOLD_OLD_FACTOR * old + FOLD_NEW_FACTOR * new
}

/// Taken as if the whole cell were in its slab already: a cell taken at this cost can always be split again by a call
/// with the same budget.
fn split_peak(dim: f64, bytes: f64, entries: u64) -> f64 {
    fold_peak(bytes, bytes).max(SPLIT_FACTOR * bytes + entries as f64 * dim * 4.0)
}

/// Bytes of one entry in a slab of the format (no payload).
fn entry_bytes(m: &Manifest) -> f64 {
    let dim = f64::from(m.dim);
    match m.format {
        1 => 16.0 + dim + 4.0,
        3 => 16.0 + (dim / 8.0).floor().max(1.0) + 4.0 + dim,
        _ => 16.0 + dim / 2.0 + 4.0 + 4.0 + dim,
    }
}

/// What one call with a budget can process in a generation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompactionLimits {
    /// The largest cell (entries) a call can split. No compaction lets a cell grow past it. 0: the generation cannot
    /// split.
    pub split_entries: u64,
    /// The largest cell a call can rewrite without splitting it.
    pub fold_entries: u64,
    /// Cells are split past this many entries (0: no splits).
    pub cell_entries: u64,
    /// Vectors that one upsert may carry and always be foldable.
    pub upsert_vectors: u64,
    /// The most cells whose fine means a split commit can hold.
    pub split_commit_cells: u64,
}

/// The largest n with `fixed + cost(n) <= max` (0 when even one does not fit).
fn largest(max: f64, fixed: f64, cost: impl Fn(u64) -> f64) -> u64 {
    if fixed + cost(1) > max {
        return 0;
    }
    let (mut lo, mut hi) = (1u64, 2u64);
    while fixed + cost(hi) <= max && hi < 1 << 30 {
        hi *= 2;
    }
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if fixed + cost(mid) <= max {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

fn limits_for(m: &Manifest, max: f64, cap: u64, per: f64) -> CompactionLimits {
    let dim = f64::from(m.dim);
    let policy = m.json.get("compaction");
    let tombs = uint(policy.and_then(|p| p.get("maxTombstones"))).unwrap_or(LIMIT_TOMBSTONES);
    // What every call holds besides its cells, at the policy's tombstone threshold.
    let fixed = CALL_OVERHEAD + 12.0 * tombs as f64 + 2.0 * 64.0 * (m.cells() as f64 + 1.0);
    let can_split = cap > 0 && m.k1 == 1;
    let bytes = |n: u64| n as f64 * per;
    let split = |n: u64| split_peak(dim, bytes(n), n);
    let split_entries = if can_split {
        largest(max, fixed, split)
    } else {
        0
    };
    let cell_entries = if can_split {
        cap.min(split_entries / 2).max(2)
    } else {
        0
    };
    CompactionLimits {
        split_entries,
        fold_entries: largest(max, fixed, |n| fold_peak(bytes(n), bytes(n))),
        cell_entries,
        upsert_vectors: largest(max, fixed, |n| {
            2.0 * bytes(n)
                + if can_split {
                    split(cell_entries + n)
                } else {
                    fold_peak(bytes(n), bytes(n))
                }
        }),
        split_commit_cells: ((max - fixed) / (dim * 12.0)).floor().max(0.0) as u64,
    }
}

/// What a compaction with `max_bytes` (default 48 MiB) can process in this generation (no reads).
pub fn compaction_limits(m: &Manifest, max_bytes: Option<u64>) -> CompactionLimits {
    let cap = uint(
        m.json
            .get("compaction")
            .and_then(|p| p.get("maxCellEntries")),
    )
    .unwrap_or(0);
    let per = (Refs::of(m).deltas.iter())
        .filter(|d| d.count > 0)
        .map(|d| (d.bytes as f64 / d.count as f64).ceil())
        .fold(entry_bytes(m), f64::max);
    let max = max_bytes.unwrap_or(COMPACT_DEFAULT_MAX_BYTES) as f64;
    limits_for(m, max, cap, per)
}

struct PlanOptions {
    cells_per_run: usize,
    max_bytes: f64,
    concurrency: usize,
    cap: u64,
    split_cells_per_run: usize,
    force: bool,
}

struct Base<'a> {
    m: &'a Manifest,
    refs: &'a Refs,
    slabs: &'a [SlabRow],
    slabs_bytes: f64,
    /// The deltas whose cells were read, in the plan's order (`addedRev`, then `seq`).
    dcells: &'a [DeltaCells],
    /// Deltas not read: they wait, and may have entries in any cell.
    unread: usize,
    /// Rewrite the slabs up to this rev, so that the sets up to it can go; 0: none.
    purge_max_rev: u64,
}

struct Plan {
    cells: Vec<u32>,
    /// Indexes into `dcells`.
    folded: Vec<usize>,
    skipped: Vec<usize>,
    purge_cells: usize,
    /// (cell, new cell), the new ones numbered k, k + 1, ... in cell order.
    splits: Vec<(u32, u32)>,
    splits_deferred: Vec<u32>,
    /// Split cells that keep their mean, because an unfolded delta has entries in them.
    pinned: HashSet<u32>,
    presplit: Vec<u32>,
    concurrency: usize,
    peak: f64,
    limits: CompactionLimits,
    /// Input that these budgets can never process: why.
    impossible: Vec<String>,
}

/// A cell of the slice: the bytes of its current slab, and the bytes and entries it will have.
#[derive(Clone, Copy)]
struct Est {
    old: f64,
    bytes: f64,
    entries: u64,
    was: u64,
}

fn mib(b: f64) -> String {
    format!("{:.1} MiB", b / 1_048_576.0)
}

/// The slice (see `planSlice` of the TypeScript SDK): whole deltas, oldest first, while cells and memory allow; then
/// the cells that keep a delta from folding, split on their own; then the cells that keep tombstone sets alive and,
/// with `force`, the oversized ones; then the splits of the rewritten cells over the cap. A fold is taken only when the
/// cell it makes could still be split by a call with the same budget, so no cell grows past what a later call can do.
fn plan_slice(b: &Base<'_>, o: &PlanOptions) -> Plan {
    let m = b.m;
    let dim = f64::from(m.dim);
    let k = m.cells() as u32;
    let max = o.max_bytes;
    let can_split = o.cap > 0 && m.k1 == 1;
    let tomb_ids: u64 = b.refs.sets.iter().map(|t| t.count).sum();
    // Held for the whole run. The fine means of a split commit are held only once the cells are done.
    let fixed = CALL_OVERHEAD + tomb_ids as f64 * 12.0 + b.slabs_bytes * 2.0;
    let commit_peak = |splits: usize| {
        fixed
            + if splits > 0 {
                (f64::from(k) + splits as f64) * dim * 12.0
            } else {
                0.0
            }
    };
    let per_entry = (b.slabs.iter().filter(|r| r.count > 0))
        .map(|r| (r.bytes as f64 / r.count as f64).ceil())
        .chain(
            (b.refs.deltas.iter().filter(|d| d.count > 0))
                .map(|d| (d.bytes as f64 / d.count as f64).ceil()),
        )
        .fold(entry_bytes(m), f64::max);
    let limits = limits_for(m, max, o.cap, per_entry);
    let cap = limits.cell_entries;
    let mut est: BTreeMap<u32, Est> = BTreeMap::new();
    let base_of = |c: u32| {
        let r = b.slabs.get(c as usize);
        let (bytes, n) = r.map_or((0.0, 0), |r| (r.bytes as f64, r.count));
        Est {
            old: bytes,
            bytes,
            entries: n,
            was: n,
        }
    };
    // Past what a call with this budget can always process: not taken, whatever this call could hold.
    let past = |e: &Est| {
        let most = if can_split {
            limits.split_entries
        } else {
            limits.fold_entries
        };
        e.entries > e.was && e.entries > most
    };
    let peak = |e: &Est| {
        if past(e) {
            f64::INFINITY
        } else if can_split && e.entries > cap {
            split_peak(dim, e.bytes, e.entries)
        } else {
            fold_peak(e.old, e.bytes)
        }
    };
    let own_split = |e: &Est| split_peak(dim, e.bytes, e.entries);
    let (mut held, mut max_delta, mut max_peak) = (0.0f64, 0.0f64, 0.0f64);
    let need = |held: f64, delta: f64, peak: f64| fixed + held + delta + peak;
    let mut folded = Vec::new();
    let mut skipped = Vec::new();
    let mut impossible = Vec::new();
    // Cells that alone keep a skipped delta from folding, and the most entries one would add.
    let mut blockers: BTreeMap<u32, u64> = BTreeMap::new();
    for (i, d) in b.dcells.iter().enumerate() {
        let bytes = d.delta.bytes as f64;
        let per = bytes / d.delta.count.max(1) as f64;
        if d.counts.len() > o.cells_per_run {
            impossible.push(format!(
                "delta {} has entries in {} cells, more than cellsPerRun {}: raise it",
                d.delta.key,
                d.counts.len(),
                o.cells_per_run
            ));
            skipped.push(i);
            continue;
        }
        // Can it ever fold with this budget? Only if each of its cells could take it starting from nothing.
        let alone = d.counts.iter().find(|(_, n)| {
            let e = Est {
                old: 0.0,
                bytes: *n as f64 * per,
                entries: *n,
                was: 0,
            };
            need(bytes, bytes, peak(&e)) > max
        });
        if let Some((cell, n)) = alone {
            impossible.push(format!(
                "delta {} puts {n} entries ({}) into cell {cell}, more than one call with maxBytes {} can fold: raise maxBytes",
                d.delta.key,
                mib(*n as f64 * per),
                mib(max)
            ));
            skipped.push(i);
            continue;
        }
        let new = d
            .counts
            .iter()
            .filter(|(c, _)| !est.contains_key(c))
            .count();
        if est.len() + new > o.cells_per_run {
            skipped.push(i);
            continue;
        }
        let mut next = Vec::with_capacity(d.counts.len());
        let mut mp = max_peak;
        for &(c, n) in &d.counts {
            let e = est.get(&c).copied().unwrap_or_else(|| base_of(c));
            let e = Est {
                bytes: e.bytes + n as f64 * per,
                entries: e.entries + n,
                ..e
            };
            mp = mp.max(peak(&e));
            next.push((c, n, e));
        }
        if need(held + bytes, max_delta.max(bytes), mp) > max {
            skipped.push(i);
            // A cell that cannot take this delta even in a slice of its own must shrink first.
            for (c, n, e) in &next {
                if need(bytes, bytes, peak(e)) > max {
                    let most = blockers.entry(*c).or_default();
                    *most = (*most).max(*n);
                }
            }
            continue;
        }
        est.extend(next.into_iter().map(|(c, _, e)| (c, e)));
        held += bytes;
        max_delta = max_delta.max(bytes);
        max_peak = mp;
        folded.push(i);
    }
    // A cell without deltas joins while the budgets allow.
    let mut extra = |est: &mut BTreeMap<u32, Est>, c: u32, cost: &dyn Fn(&Est) -> f64| -> bool {
        if est.contains_key(&c) || est.len() >= o.cells_per_run {
            return false;
        }
        let e = base_of(c);
        let mp = max_peak.max(cost(&e));
        if need(held, max_delta, mp) > max {
            return false;
        }
        est.insert(c, e);
        max_peak = mp;
        true
    };
    // The cells that keep a delta out are split on their own (their mean pinned: the delta was encoded against it),
    // the largest first.
    let mut presplit = Vec::new();
    let mut cand: Vec<(u32, u64)> = (blockers.into_iter())
        .filter(|(c, _)| !est.contains_key(c))
        .collect();
    cand.sort_by_key(|(c, _)| (std::cmp::Reverse(base_of(*c).entries), *c));
    for (c, more) in cand {
        let e = base_of(c);
        if !can_split {
            impossible.push(format!(
                "cell {c} holds {} entries ({}): folding {more} more needs more than maxBytes {} allows without splits: raise maxBytes or set maxCellEntries",
                e.entries,
                mib(e.bytes),
                mib(max)
            ));
        } else if e.entries >= 2 && fixed + own_split(&e) > max {
            impossible.push(format!(
                "cell {c} holds {} entries ({}), more than maxBytes {} can split ({} entries): run one compaction with a larger maxBytes",
                e.entries,
                mib(e.bytes),
                mib(max),
                limits.split_entries
            ));
        } else if e.entries >= 2 && extra(&mut est, c, &own_split) {
            presplit.push(c);
        }
    }
    let mut purge_cells = 0;
    if b.purge_max_rev > 0 {
        let mut blocking: Vec<(u64, u32)> = (b.slabs.iter().enumerate())
            .map(|(c, r)| (r.slab_rev, c as u32))
            .filter(|(r, _)| *r > 0 && *r <= b.purge_max_rev)
            .collect();
        blocking.sort_unstable();
        for (_, c) in blocking {
            purge_cells += usize::from(extra(&mut est, c, &peak));
        }
    }
    // Not while deltas are unread: any of them may have entries in an oversized cell.
    if o.force && can_split && b.unread == 0 {
        let waiting: HashSet<u32> = (skipped.iter())
            .flat_map(|&i: &usize| b.dcells[i].counts.iter().map(|(c, _)| *c))
            .collect();
        let mut over: Vec<(std::cmp::Reverse<u64>, u32)> = (b.slabs.iter().enumerate())
            .map(|(c, r)| (std::cmp::Reverse(r.count), c as u32))
            .filter(|(n, c)| n.0 > cap && !waiting.contains(c))
            .collect();
        over.sort_unstable();
        for (_, c) in over {
            extra(&mut est, c, &peak);
        }
    }
    // The splits. A cell that an unfolded delta has entries in keeps its mean, and the new cell takes the entries
    // nearer to the other centre. No splits in a two-level generation.
    let mut splits: Vec<(u32, u32)> = Vec::new();
    let mut pinned = HashSet::new();
    if can_split {
        for (&cell, e) in &est {
            if e.entries <= cap && !(presplit.contains(&cell) && e.entries >= 2) {
                continue;
            }
            let waits =
                (skipped.iter()).any(|&i| b.dcells[i].counts.iter().any(|(c, _)| *c == cell));
            if b.unread > 0 || waits {
                pinned.insert(cell);
            }
            splits.push((cell, k + splits.len() as u32));
        }
    }
    let mut deferred = !splits.is_empty() && est.len() > o.split_cells_per_run;
    if !splits.is_empty() && !deferred && commit_peak(splits.len()) > max {
        impossible.push(format!(
            "a split commit at {k} cells holds about {} of fine means, more than maxBytes {} ({} cells at most): raise maxBytes",
            mib(commit_peak(splits.len())),
            mib(max),
            limits.split_commit_cells
        ));
        deferred = true;
    }
    let mut splits_deferred = Vec::new();
    if deferred {
        splits_deferred = splits.drain(..).map(|(c, _)| c).collect();
        pinned.clear();
        // Without the splits, the cells taken only to be split would be rewritten unchanged.
        for c in presplit.drain(..) {
            est.remove(&c);
        }
    }
    let cells: Vec<u32> = est.keys().copied().collect();
    let free = max - need(held, max_delta, 0.0);
    let concurrency = if cells.is_empty() {
        0
    } else {
        let fit = if max_peak > 0.0 {
            (free / max_peak).floor().max(0.0) as usize
        } else {
            o.concurrency
        };
        o.concurrency.min(cells.len()).min(fit).max(1)
    };
    Plan {
        peak: if cells.is_empty() {
            fixed
        } else {
            need(held, max_delta, concurrency as f64 * max_peak).max(commit_peak(splits.len()))
        },
        cells,
        folded,
        skipped,
        purge_cells,
        splits,
        splits_deferred,
        pinned,
        presplit,
        concurrency,
        limits,
        impossible,
    }
}

// ---- the call ----

/// A cell written: its new row, and its mean when it is one of the two cells of a split.
struct Built {
    key: String,
    bytes: Vec<u8>,
    cell: u32,
    row: SlabRow,
    mean: Option<Vec<f32>>,
}

fn write_slab(
    m: &Manifest,
    cell: u32,
    slab_rev: u64,
    mean: &[f32],
    records: &[Vec<u8>],
) -> Result<(Vec<u8>, SlabRow)> {
    let dim = m.dim as usize;
    let mut w = SlabWriter::new(m.format as u8, dim, cell, mean)?;
    for r in records {
        w.add_part_records(r, dim)?;
    }
    let count = w.len() as u64;
    let bytes = w.finish();
    let h = SlabView::parse(&bytes)?.header;
    let row = SlabRow {
        scan_len: h.scan_len as u64,
        rerank_off: h.rerank_off as u64,
        count,
        bytes: bytes.len() as u64,
        slab_rev,
    };
    Ok((bytes, row))
}

/// Cuts a run of part records into its first half and the rest.
fn halve_records(mut records: Vec<u8>, dim: usize) -> Result<(Vec<u8>, Vec<u8>)> {
    let mut ends = Vec::new();
    let mut pos = 0;
    let u32_at = |b: &[u8], at: usize| {
        b.get(at..at + 4)
            .map(|x| u32::from_le_bytes([x[0], x[1], x[2], x[3]]))
            .ok_or_else(|| Error::corrupt("truncated part record"))
    };
    while pos < records.len() {
        let pq = u32_at(&records, pos + 20)? as u16 as usize;
        pos += part::RECORD_HEADER + dim / 2 + dim + pq + u32_at(&records, pos + 16)? as usize;
        ends.push(pos);
    }
    if pos != records.len() {
        return Err(Error::corrupt("part records overrun their buffer"));
    }
    let cut = if ends.len() >= 2 {
        ends[ends.len().div_ceil(2) - 1]
    } else {
        records.len()
    };
    let rest = records.split_off(cut);
    Ok((records, rest))
}

/// Folds `inputs` (records of the cell) into new slabs: one, or with `split` the two halves of the cell.
#[allow(clippy::too_many_arguments)]
fn build_cell(
    m: &Manifest,
    gen: &str,
    cell: u32,
    slab_rev: u64,
    mean: Vec<f32>,
    records: Vec<Vec<u8>>,
    split: Option<(u32, bool)>,
    codebook: Option<&Codebook>,
) -> Result<(Vec<Built>, Option<SplitDone>)> {
    let dim = m.dim as usize;
    let done = |cell: u32, mean: Option<Vec<f32>>, (bytes, row): (Vec<u8>, SlabRow)| Built {
        key: keys::slab(gen, cell as usize, slab_rev),
        bytes,
        cell,
        row,
        mean,
    };
    let (merged, row) = write_slab(m, cell, slab_rev, &mean, &records)?;
    drop(records);
    let Some((new_cell, pinned)) = split else {
        return Ok((vec![done(cell, None, (merged, row))], None));
    };
    // The merged cell, 2-means over its decoded entries, and every entry encoded again against the nearer mean.
    let n = row.count;
    let mut means2 = if n >= 2 {
        let v = SlabView::parse(&merged)?;
        let mut xs = vec![0f32; v.count * dim];
        for (i, x) in xs.chunks_exact_mut(dim).enumerate() {
            decode_residual_sq8(v.code8(i), v.scale8(i), &mean, x);
        }
        split_cell(&xs, dim, u64::from(cell + 1)).0
    } else {
        [mean.as_slice(), mean.as_slice()].concat()
    };
    if pinned {
        // The cell keeps its mean; the new cell takes the centre farther from it.
        let dot = |c: &[f32]| -> f64 {
            c.iter()
                .zip(&mean)
                .map(|(a, b)| f64::from(*a) * f64::from(*b))
                .sum()
        };
        let (x, y) = means2.split_at(dim);
        let far = if dot(x) < dot(y) { x } else { y };
        means2 = [mean.as_slice(), far].concat();
    }
    let (mut a, mut b) = split_records(&merged, None, &means2, codebook)?;
    drop(merged);
    let (mut mean_a, mut mean_b) = (means2[..dim].to_vec(), means2[dim..].to_vec());
    // 2-means found no two groups (equal vectors): the entries are halved under one mean, so the cell still shrinks.
    // Not when a pinned cell gave everything away: it is empty then, and its deltas fold.
    if n >= 2 && (b.is_empty() || (a.is_empty() && !pinned)) {
        let (all, one) = if b.is_empty() {
            (a, mean_a)
        } else {
            (b, mean_b)
        };
        (a, b) = halve_records(all, dim)?;
        mean_a = one.clone();
        mean_b = one;
    }
    let first = write_slab(m, cell, slab_rev, &mean_a, &[a])?;
    let second = write_slab(m, new_cell, slab_rev, &mean_b, &[b])?;
    let s = SplitDone {
        cell,
        new_cell,
        entries: n,
        a: first.1.count,
        b: second.1.count,
    };
    let built = vec![
        done(cell, Some(mean_a), first),
        done(new_cell, Some(mean_b), second),
    ];
    Ok((built, Some(s)))
}

/// What one commit of a slice needs.
struct Slice {
    base_rev: u64,
    files: IndexFiles,
    slabs: Vec<SlabRow>,
    k: usize,
    slab_rev: u64,
    rows: Vec<(u32, SlabRow)>,
    /// The keys of the folded deltas.
    folded: HashSet<String>,
    splits: Vec<(u32, u32)>,
    means: HashMap<u32, Vec<f32>>,
    /// The deltas whose cells the plan read.
    known: HashMap<String, DeltaCells>,
    /// The split cap (counts the cells still over it).
    cap: u64,
    pinned: HashSet<u32>,
}

impl Slice {
    /// A slice that rewrites no cell: its commit only drops and merges tombstone sets.
    fn empty(base_rev: u64, m: &Manifest, slabs: Vec<SlabRow>) -> Slice {
        Slice {
            base_rev,
            files: m.files.clone(),
            slabs,
            k: m.cells(),
            slab_rev: base_rev + 1,
            rows: Vec::new(),
            folded: HashSet::new(),
            splits: Vec::new(),
            means: HashMap::new(),
            known: HashMap::new(),
            cap: 0,
            pinned: HashSet::new(),
        }
    }
}

/// The routing objects of a revision with splits.
struct Routing {
    for_fine: String,
    fine: String,
    tree: Option<JsonValue>,
    tables: Option<JsonValue>,
}

struct CommitDone {
    /// A revision was written.
    wrote: bool,
    /// Runs of sets are left to merge, after a call that merged some.
    merge_more: bool,
    oversized: usize,
    status: CompactionStatus,
}

struct Running<'a>(&'a AtomicBool);

impl Drop for Running<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

impl Writer {
    /// One bounded dense compaction of the head: folds the oldest deltas into the slabs, splits the cells that grew
    /// past the cap, and drops or merges tombstone sets. Below every threshold of `manifest.compaction` it does
    /// nothing, unless `force` is set. Call it again while `more` is true. A call that stopped left at most objects
    /// that no revision names, and the lock (see [`CompactOptions::owner`]).
    ///
    /// The encoding runs on the calling task, one cell at a time: up to some tenths of a second for a large cell.
    pub async fn compact(&self, opts: &CompactOptions) -> Result<CompactResult> {
        let t0 = Instant::now();
        let started = self.opts.now();
        let store = self.store.as_ref();
        let gen = self.gen.as_str();
        let mut r = CompactResult {
            gen: gen.to_string(),
            ..CompactResult::default()
        };
        if self.compacting.swap(true, Ordering::SeqCst) {
            r.outcome = CompactOutcome::Locked;
            r.more = true;
            r.note = Some("this writer has a compaction in progress".into());
            r.rev = self.read_head(false).await?.rev;
            return Ok(r);
        }
        let _running = Running(&self.compacting);
        let head = self.compaction_head().await?;
        let status = compaction_status(&head.manifest);
        r.rev = head.rev;
        r.k = head.manifest.cells();
        r.tomb_sets = status.pressure.tomb_sets;
        r.remaining_deltas = status.pressure.deltas;
        r.reasons = status.reasons.clone();
        if !opts.force && !status.due {
            r.note = Some(format!("head rev {} is below every threshold", head.rev));
            return Ok(r);
        }
        let owner = opts
            .owner
            .clone()
            .unwrap_or_else(|| format!("{}{}", self.opts.nonce(), self.opts.nonce()));
        let trigger = json!({"rev": head.rev, "op": "sdk-compact", "reasons": status.reasons});
        let locked = opts.lock != Some(false);
        if locked {
            match acquire_lock(store, gen, &owner, &started, &trigger).await? {
                Ok(stale) => r.stale_lock_taken = stale,
                Err(who) => {
                    r.outcome = CompactOutcome::Locked;
                    r.more = true;
                    r.note = Some(format!("compact.lock held by {who}"));
                    return Ok(r);
                }
            }
        }
        // The head again when the lock may have waited for nobody: another run can have ended since the first read.
        let out = self.run_compaction(opts, &mut r, t0).await;
        let out = match out {
            Err(e) if e.kind == ErrorKind::Conflict => {
                r.outcome = CompactOutcome::Conflict;
                r.more = true;
                r.note = Some(e.message);
                Ok(())
            }
            other => other,
        };
        if opts.record != Some(false) {
            let mut run = run_record(&r, t0);
            run["owner"] = json!(owner);
            run["writer"] = json!(crate::write::WRITER);
            run["startedAt"] = json!(started);
            run["finishedAt"] = json!(self.opts.now());
            run["trigger"] = trigger;
            if let Err(e) = &out {
                run["outcome"] = json!("error");
                run["error"] = json!(e.message);
            }
            // The record is for a person who looks at the index: a compaction does not fail for it.
            let _ = record_run(store, gen, run).await;
        }
        if locked {
            // A lock that stays is taken over: at once by the same owner, else after 10 minutes.
            let _ = release_lock(store, gen, &owner, &self.opts.now()).await;
        }
        out.map(|()| r)
    }

    /// Drops the tombstone sets that no delta, slab or segment needs any more, and merges the runs of 8 or more sets
    /// that no such object tells apart. It rewrites no cell and takes no lock, and it works on a generation without
    /// vectors too: each write adds a set, and the manifest lists them all until something drops or merges them.
    /// `Noop` when there is none to drop or merge.
    pub async fn compact_tombstone_sets(&self) -> Result<CompactResult> {
        let head = self.compaction_head().await?;
        let m = &head.manifest;
        let slabs = match m.files.slabs.as_ref().filter(|_| m.has_dense()) {
            Some(key) => match self.store.get(key, None).await? {
                Some(table) => parse_slabs_table(&table, m.cells(), key)?,
                // A format-1 generation of the first layout has no table: each slab is of rev 0.
                None if m.format < 2 && !m.has_files => Vec::new(),
                None => return Err(Error::not_found(format!("missing {key}"))),
            },
            None => Vec::new(),
        };
        let mut r = CompactResult {
            gen: self.gen.clone(),
            base_rev: Some(head.rev),
            k: m.cells(),
            remaining_deltas: Refs::of(m).deltas.len(),
            ..CompactResult::default()
        };
        let mut merge = Some(MergeBudget {
            reads: MERGE_READS,
            until: Instant::now() + Duration::from_millis(DEFAULT_DEADLINE_MS),
            written: HashMap::new(),
        });
        let mut ids = TombIds::default();
        let slice = Slice::empty(head.rev, m, slabs);
        let c = (self.commit_slice(&slice, &mut ids, &mut merge, &mut r)).await?;
        if c.wrote {
            r.outcome = CompactOutcome::Committed;
            r.more = c.merge_more;
        }
        r.read_tomb_sets = ids.read;
        Ok(r)
    }

    /// The head to plan on. The pointer can be behind the newest manifest when a writer stopped between the two; a
    /// compaction planned on it would lose every race.
    async fn compaction_head(&self) -> Result<Head> {
        let head = self.read_head(false).await?;
        let next = keys::manifest(&self.gen, head.rev + 1);
        if self.store.head(&next).await?.is_some() {
            return self.read_head(true).await;
        }
        Ok(head)
    }

    async fn run_compaction(
        &self,
        opts: &CompactOptions,
        r: &mut CompactResult,
        t0: Instant,
    ) -> Result<()> {
        let store = self.store.as_ref();
        let gen = self.gen.as_str();
        let head = self.compaction_head().await?;
        let m = &head.manifest;
        let refs = Refs::of(m);
        let status = compaction_status(m);
        r.base_rev = Some(head.rev);
        r.rev = head.rev;
        r.k = m.cells();
        r.reasons = status.reasons.clone();
        r.remaining_deltas = refs.deltas.len();
        r.tomb_sets = refs.sets.len();
        if !opts.force && !status.due {
            r.note = Some(format!("head rev {} is below every threshold", head.rev));
            return Ok(());
        }
        if !m.has_dense() {
            r.note = Some("this generation has no dense index".into());
            return Ok(());
        }
        let Some(slabs_key) = m.files.slabs.clone() else {
            return Err(Error::invalid(format!("{gen} has no slabs table")));
        };
        if m.format < 2 {
            return Err(Error::invalid(
                "compaction needs a format 2 or 3 generation",
            ));
        }
        let policy = m.json.get("compaction");
        let set_by = |f: &str| uint(policy.and_then(|p| p.get(f)));
        let max_bytes = opts.max_bytes.unwrap_or(COMPACT_DEFAULT_MAX_BYTES);
        let cap = opts
            .max_cell_entries
            .or_else(|| set_by("maxCellEntries"))
            .unwrap_or(0);
        if max_bytes == 0 || cap == 1 {
            return Err(Error::invalid(
                "maxBytes must be positive, and maxCellEntries 0 (no splits) or at least 2",
            ));
        }
        let deadline_ms = opts
            .deadline_ms
            .or_else(|| set_by("deadlineMs"))
            .unwrap_or(DEFAULT_DEADLINE_MS);
        let deadline = t0 + Duration::from_millis(deadline_ms);
        let read_until =
            t0 + Duration::from_millis(deadline_ms.saturating_sub(COMMIT_RESERVE_MS) / 3);
        let mut merge = (opts.merge_tombstone_sets != Some(false)).then(|| MergeBudget {
            reads: MERGE_READS,
            until: before(deadline, MERGE_RESERVE_MS, t0),
            written: HashMap::new(),
        });
        let table = get_required(store, &slabs_key).await?;
        let slabs = parse_slabs_table(&table, m.cells(), &slabs_key)?;
        let plan_opts = PlanOptions {
            cells_per_run: opts
                .cells_per_run
                .or_else(|| set_by("cellsPerRun").map(|n| n as usize))
                .unwrap_or(DEFAULT_CELLS_PER_RUN),
            max_bytes: max_bytes as f64,
            concurrency: opts.concurrency.unwrap_or(DEFAULT_CONCURRENCY).max(1),
            cap,
            split_cells_per_run: opts
                .split_cells_per_run
                .or_else(|| set_by("splitCellsPerRun").map(|n| n as usize))
                .unwrap_or(DEFAULT_SPLIT_CELLS_PER_RUN),
            force: opts.force,
        };

        // ---- the read phase: the deltas' cells, oldest first, until the slice is full or the time is used ----
        let mut order: Vec<&Delta> = refs.deltas.iter().collect();
        order.sort_by_key(|d| (d.added_rev, d.seq));
        let mut dcells: Vec<DeltaCells> = Vec::new();
        let mut delta_bytes: HashMap<String, Vec<u8>> = HashMap::new();
        let plan = |dcells: &[DeltaCells], purge_max_rev: u64| {
            plan_slice(
                &Base {
                    m,
                    refs: &refs,
                    slabs: &slabs,
                    slabs_bytes: table.len() as f64,
                    dcells,
                    unread: order.len() - dcells.len(),
                    purge_max_rev,
                },
                &plan_opts,
            )
        };
        loop {
            let win = order.iter().skip(dcells.len()).take(DELTA_READ_WINDOW);
            let got: Vec<(DeltaCells, Option<Vec<u8>>)> = try_join_all(
                win.map(|d| Box::pin(read_delta_cells(store, d)) as BoxFuture<'_, Result<_>>)
                    .collect(),
            )
            .await?;
            for (d, bytes) in got {
                if let Some(b) = bytes {
                    r.read_bytes += b.len() as u64;
                    delta_bytes.insert(d.delta.key.clone(), b);
                }
                dcells.push(d);
            }
            if dcells.len() == order.len() || Instant::now() >= read_until {
                break;
            }
            let skipped = plan(&dcells, 0).skipped;
            for &i in &skipped {
                delta_bytes.remove(&dcells[i].delta.key);
            }
            let run = (0..dcells.len())
                .rev()
                .take_while(|i| skipped.binary_search(i).is_ok())
                .count();
            if run >= SLICE_FULL_SKIPS {
                break;
            }
        }
        r.read_deltas = dcells.len();
        // Purge rewrites the slabs up to the newest dense-side set without build ids (one with build ids never goes).
        let mut ids = TombIds::default();
        let mut purge_max_rev = 0;
        let tombs_due = status.reasons.iter().any(|x| x.starts_with("tombstones"));
        if opts.purge.unwrap_or(tombs_due || opts.force) {
            let mut dense: Vec<&Set> = refs.sets.iter().filter(|t| t.hides_dense()).collect();
            dense.sort_by_key(|t| std::cmp::Reverse(t.rev));
            if m.vectors == 0 {
                purge_max_rev = dense.first().map_or(0, |t| t.rev);
            }
            for some in dense
                .chunks(TOMB_READ_CONCURRENCY)
                .filter(|_| m.vectors > 0)
            {
                if purge_max_rev > 0 || Instant::now() >= read_until {
                    break;
                }
                ids.load(store, some.iter().copied()).await?;
                let free = some.iter().find(|t| !has_build_ids(ids.of(t), m.vectors));
                purge_max_rev = free.map_or(0, |t| t.rev);
            }
        }
        let slice = plan(&dcells, purge_max_rev);
        let folded: HashSet<&str> = slice
            .folded
            .iter()
            .map(|&i| dcells[i].delta.key.as_str())
            .collect();
        delta_bytes.retain(|k, _| folded.contains(k.as_str()));
        let waiting = slice.skipped.len() + order.len() - dcells.len();
        r.skipped_deltas = slice.skipped.len();
        r.purge_cells = slice.purge_cells;
        r.splits_deferred = slice.splits_deferred.clone();
        r.presplit = slice.presplit.clone();
        r.estimated_peak_bytes = slice.peak as u64;
        r.read_tomb_sets = ids.read;
        let slab_rev = head.rev + 1;
        let mut out = Slice::empty(head.rev, m, slabs.clone());
        if slice.cells.is_empty() {
            if let Some(why) = slice.impossible.first() {
                return Err(Error::invalid(format!(
                    "compaction of {gen} rev {} cannot proceed with these budgets: {why}",
                    head.rev
                )));
            }
            if waiting > 0 {
                r.outcome = CompactOutcome::Blocked;
                r.more = true;
                r.note = Some(format!(
                    "{waiting} deltas wait: the slice has more cells than splitCellsPerRun"
                ));
                return Ok(());
            }
            r.note = Some("nothing to rewrite".into());
            // Sets may still go (after a segment compaction), or merge: a commit of the manifest alone.
            let deltas: Vec<&Delta> = refs.deltas.iter().collect();
            let droppable = droppable_sets(
                store,
                &refs.sets,
                &deltas,
                &slabs,
                m.vectors,
                &refs.segments,
                &mut ids,
            )
            .await?;
            let runs = mergeable_runs(&refs.sets, &deltas, &slabs, &refs.segments);
            if droppable.contains(&true) || (merge.is_some() && !runs.is_empty()) {
                let c = self.commit_slice(&out, &mut ids, &mut merge, r).await?;
                if c.wrote {
                    r.outcome = CompactOutcome::Committed;
                    r.note = None;
                    r.more = c.merge_more && (opts.force || c.status.due);
                }
            }
            r.read_tomb_sets = ids.read;
            return Ok(());
        }

        // ---- the cells ----
        let reserve = if slice.splits.is_empty() {
            COMMIT_RESERVE_MS
        } else {
            split_reserve_ms(m)
        };
        let cell_deadline = before(deadline, reserve, t0);
        let split_of: HashMap<u32, u32> = slice.splits.iter().copied().collect();
        // The folded deltas in manifest order: the order in which their records join a cell.
        let cells_of: HashMap<&str, Vec<u32>> = (slice.folded.iter())
            .map(|&i| {
                let d = &dcells[i];
                let cells = d.counts.iter().map(|(c, _)| *c).collect();
                (d.delta.key.as_str(), cells)
            })
            .collect();
        let folded_refs: Vec<&Delta> = refs
            .deltas
            .iter()
            .filter(|d| cells_of.contains_key(d.key.as_str()))
            .collect();
        let mut cell_deltas: HashMap<u32, Vec<&Delta>> = HashMap::new();
        for d in &folded_refs {
            for c in &cells_of[d.key.as_str()] {
                cell_deltas.entry(*c).or_default().push(d);
            }
        }
        let must = must_run(&slice, &dcells, &cells_of, &cell_deltas);
        if Instant::now() > cell_deadline && must.is_empty() {
            r.outcome = CompactOutcome::Deadline;
            r.more = true;
            r.note = Some("the read phase passed the deadline; no cell started".into());
            return Ok(());
        }
        // The cells the oldest delta needs first, then the split cells in the order of their new cells, then the cells
        // of each delta, oldest first, then the others: a cut completes as much as it can.
        let mut ordered: Vec<u32> = Vec::with_capacity(slice.cells.len());
        let mut oldest = folded_refs.clone();
        oldest.sort_by_key(|d| (d.added_rev, d.seq));
        let ranked = (slice.splits.iter().map(|(c, _)| *c))
            .chain(
                oldest
                    .iter()
                    .flat_map(|d| cells_of[d.key.as_str()].iter().copied()),
            )
            .chain(slice.cells.iter().copied());
        let mut seen = HashSet::new();
        ordered.extend(ranked.filter(|c| seen.insert(*c)));
        ordered.sort_by_key(|c| !must.contains(c));
        let codebook = match m
            .files
            .pq
            .as_ref()
            .filter(|_| m.format == 3 && !slice.splits.is_empty())
        {
            Some(k) => Some(Codebook::from_bytes(&get_required(store, k).await?)?),
            None => None,
        };
        let mut unions: HashMap<(bool, u64), Arc<Tombstones>> = HashMap::new();
        let mut rows: HashMap<u32, SlabRow> = HashMap::new();
        let mut done: HashSet<u32> = HashSet::new();
        let mut splits_done: Vec<SplitDone> = Vec::new();
        let mut at = 0;
        while at < ordered.len() {
            let late = Instant::now() > cell_deadline;
            let n = if at < must.len() {
                slice.concurrency.min(must.len() - at)
            } else if late {
                break;
            } else {
                slice.concurrency.min(ordered.len() - at)
            };
            let batch = &ordered[at..at + n];
            at += n;
            // The batch's inputs: the old slabs, the deltas and the sets that hide something in them.
            let old_keys: Vec<String> = batch
                .iter()
                .map(|&c| keys::slab(gen, c as usize, slabs[c as usize].slab_rev))
                .collect();
            let mut want: Vec<&str> = Vec::new();
            let mut filters: Vec<(bool, u64)> = Vec::new();
            for c in batch {
                let row = &slabs[*c as usize];
                if row.count > 0 {
                    filters.push((true, row.slab_rev));
                }
                for d in cell_deltas.get(c).into_iter().flatten() {
                    filters.push((false, d.added_rev));
                    if !delta_bytes.contains_key(&d.key) && !want.contains(&d.key.as_str()) {
                        want.push(&d.key);
                    }
                }
            }
            let get = |k: &str| {
                let k = k.to_string();
                Box::pin(async move { get_required(store, &k).await })
                    as BoxFuture<'_, Result<Vec<u8>>>
            };
            let olds = try_join_all(old_keys.iter().map(|k| get(k)).collect());
            let news = try_join_all(want.iter().map(|k| get(k)).collect());
            let (olds, news) = join2(Box::pin(olds), Box::pin(news)).await;
            let (olds, news) = (olds?, news?);
            r.read_bytes += olds
                .iter()
                .chain(&news)
                .map(|b| b.len() as u64)
                .sum::<u64>();
            delta_bytes.extend(want.iter().map(|k| k.to_string()).zip(news));
            for f in filters {
                if unions.contains_key(&f) {
                    continue;
                }
                let (slab, rev) = f;
                let applied: Vec<&Set> = (refs.sets.iter())
                    .filter(|t| t.hides_dense() && if slab { t.rev >= rev } else { t.rev > rev })
                    .collect();
                ids.load(store, applied.iter().copied()).await?;
                unions.insert(f, Arc::new(Tombstones::from_ids(&ids.union(applied))));
            }
            let mut built: Vec<Built> = Vec::new();
            for ((&cell, key), old) in batch.iter().zip(&old_keys).zip(olds) {
                let row = &slabs[cell as usize];
                if row.slab_rev >= slab_rev {
                    return Err(Error::conflict(format!(
                        "cell {cell} already has slabRev {} >= {slab_rev}",
                        row.slab_rev
                    )));
                }
                let v = SlabView::parse(&old)?;
                if v.header.cell != cell {
                    return Err(Error::corrupt(format!(
                        "slab {key} is for cell {}",
                        v.header.cell
                    )));
                }
                let mut records = vec![Vec::new()];
                v.to_part_records(
                    &mut records[0],
                    unions.get(&(true, row.slab_rev)).map(Arc::as_ref),
                )?;
                let mean = v.centroid();
                drop(old);
                for d in cell_deltas.get(&cell).into_iter().flatten() {
                    let mut out = Vec::new();
                    DeltaView::parse(&delta_bytes[&d.key])?.records_for_cell(
                        cell,
                        Some(&unions[&(false, d.added_rev)]),
                        &mut out,
                    );
                    records.push(out);
                }
                let split = split_of
                    .get(&cell)
                    .map(|n| (*n, slice.pinned.contains(&cell)));
                let (b, s) = build_cell(
                    m,
                    gen,
                    cell,
                    slab_rev,
                    mean,
                    records,
                    split,
                    codebook.as_ref(),
                )?;
                built.extend(b);
                splits_done.extend(s);
            }
            try_join_all(
                built
                    .iter()
                    .map(|b| Box::pin(put_slab(store, b)) as BoxFuture<'_, _>)
                    .collect(),
            )
            .await?;
            for b in built {
                r.written_bytes += b.bytes.len() as u64;
                rows.insert(b.cell, b.row);
                if let Some(mean) = b.mean {
                    out.means.insert(b.cell, mean);
                }
            }
            done.extend(batch);
        }
        drop(delta_bytes);

        // ---- what can be committed ----
        let stopped = done.len() < ordered.len();
        let mut cells = done.clone();
        let mut prefix = slice.splits.len();
        let mut commit_folded = folded_refs.clone();
        if stopped {
            // A split counts only with every split before it, a delta only when every cell it has entries in is
            // committed, and a cell only when every folded delta in it is.
            prefix = slice
                .splits
                .iter()
                .take_while(|(c, _)| done.contains(c))
                .count();
            for (c, _) in &slice.splits[prefix..] {
                cells.remove(c);
            }
            loop {
                commit_folded = (folded_refs.iter().copied())
                    .filter(|d| cells_of[d.key.as_str()].iter().all(|c| cells.contains(c)))
                    .collect();
                let fk: HashSet<&str> = commit_folded.iter().map(|d| d.key.as_str()).collect();
                let mut cc: HashSet<u32> = (cells.iter().copied())
                    .filter(|c| {
                        cell_deltas
                            .get(c)
                            .into_iter()
                            .flatten()
                            .all(|d| fk.contains(d.key.as_str()))
                    })
                    .collect();
                let p = slice.splits[..prefix]
                    .iter()
                    .take_while(|(c, _)| cc.contains(c))
                    .count();
                for (c, _) in &slice.splits[p..prefix] {
                    cc.remove(c);
                }
                prefix = p;
                let same = cc.len() == cells.len();
                cells = cc;
                if same {
                    break;
                }
            }
            if cells.is_empty() {
                r.outcome = CompactOutcome::Deadline;
                r.more = true;
                r.note = Some(format!(
                    "deadline: {} of {} cells done, none committable",
                    done.len(),
                    ordered.len()
                ));
                return Ok(());
            }
        }
        out.splits = slice.splits[..prefix].to_vec();
        for c in &cells {
            out.rows.push((*c, rows[c]));
            if let Some((_, n)) = out.splits.iter().find(|(x, _)| x == c) {
                out.rows.push((*n, rows[n]));
            }
        }
        out.rows.sort_by_key(|(c, _)| *c);
        out.folded = commit_folded.iter().map(|d| d.key.clone()).collect();
        out.known = dcells
            .into_iter()
            .map(|d| (d.delta.key.clone(), d))
            .collect();
        out.cap = slice.limits.cell_entries;
        out.pinned = slice.pinned;
        let c = self.commit_slice(&out, &mut ids, &mut merge, r).await?;
        r.splits = splits_done;
        r.splits
            .retain(|s| out.splits.iter().any(|(c, _)| *c == s.cell));
        r.splits.sort_by_key(|s| s.cell);
        r.outcome = if stopped {
            CompactOutcome::Partial
        } else {
            CompactOutcome::Committed
        };
        r.read_tomb_sets = ids.read;
        // More splitting only helps while splits move entries (one with an empty half would repeat for ever).
        let moved = r.splits.iter().any(|x| x.a > 0 && x.b > 0);
        r.more = stopped
            || !r.splits_deferred.is_empty()
            || if opts.force {
                r.remaining_deltas > 0 || (moved && c.oversized > 0) || c.merge_more
            } else {
                c.status.due
            };
        Ok(())
    }

    /// Commits the slice on the head, which can be newer than the base: the new rows, without the folded deltas, with
    /// the splits, and without the tombstone sets that nothing needs any more.
    async fn commit_slice(
        &self,
        s: &Slice,
        ids: &mut TombIds,
        merge: &mut Option<MergeBudget>,
        r: &mut CompactResult,
    ) -> Result<CommitDone> {
        let store = self.store.as_ref();
        let gen = self.gen.as_str();
        // Cells whose mean changes: no delta that stays may have entries in them.
        let moved_cells: HashSet<u32> = (s.splits.iter().map(|(c, _)| *c))
            .filter(|c| !s.pinned.contains(c))
            .collect();
        let kk = s.k + s.splits.len();
        let mut table = s.slabs.clone();
        table.resize(
            kk,
            SlabRow {
                scan_len: 0,
                rerank_off: 0,
                count: 0,
                bytes: 0,
                slab_rev: 0,
            },
        );
        for (cell, row) in &s.rows {
            table[*cell as usize] = *row;
        }
        let oversized = if s.cap > 0 {
            table.iter().filter(|x| x.count > s.cap).count()
        } else {
            0
        };
        let mut known: HashMap<String, Vec<u32>> = (s.known.iter())
            .map(|(k, d)| (k.clone(), d.counts.iter().map(|(c, _)| *c).collect()))
            .collect();
        let mut routing: Option<Routing> = None;
        let mut use_list = false;
        // Of this commit: a compaction can make several, and `r.conflicts` is of all of them.
        let mut conflicts = 0;
        loop {
            let mut head = self.read_head(use_list).await?;
            if head.rev < s.base_rev {
                // The pointer is behind the manifest that the slice was planned on: its writer stopped between the two.
                use_list = true;
                head = self.read_head(use_list).await?;
            }
            let refs = Refs::of(&head.manifest);
            let files = head.manifest.files.clone();
            if files.slabs != s.files.slabs {
                return Err(Error::conflict(format!(
                    "the slabs table changed since rev {} (another compaction committed)",
                    s.base_rev
                )));
            }
            if head.manifest.cells() != s.k || files.fine != s.files.fine {
                return Err(Error::conflict(format!(
                    "the routing table changed since rev {}",
                    s.base_rev
                )));
            }
            if s.folded
                .iter()
                .any(|k| !refs.deltas.iter().any(|d| d.key == *k))
            {
                return Err(Error::conflict(format!(
                    "a folded delta is no longer in rev {}",
                    head.rev
                )));
            }
            let remaining: Vec<&Delta> = refs
                .deltas
                .iter()
                .filter(|d| !s.folded.contains(&d.key))
                .collect();
            if !moved_cells.is_empty() {
                for d in &remaining {
                    if !known.contains_key(&d.key) {
                        let (c, _) = read_delta_cells(store, d).await?;
                        known.insert(d.key.clone(), c.counts.iter().map(|(c, _)| *c).collect());
                    }
                    if let Some(c) = known[&d.key].iter().find(|c| moved_cells.contains(c)) {
                        return Err(Error::conflict(format!(
                            "delta {} (not folded) has entries in split cell {c}",
                            d.key
                        )));
                    }
                }
            }
            let base_ids = head.manifest.vectors;
            let drop = droppable_sets(
                store,
                &refs.sets,
                &remaining,
                &table,
                base_ids,
                &refs.segments,
                ids,
            )
            .await?;
            let dropped: Vec<u64> = (refs.sets.iter().zip(&drop))
                .filter(|(_, d)| **d)
                .map(|(t, _)| t.rev)
                .collect();
            let keep: Vec<Set> = (refs.sets.iter().zip(&drop))
                .filter(|(_, d)| !**d)
                .map(|(t, _)| t.clone())
                .collect();
            // On the state that this revision commits: the deltas that remain, the new table, the head's segments.
            let kept = match merge {
                Some(budget) => {
                    let runs = mergeable_runs(&keep, &remaining, &table, &refs.segments);
                    merge_tomb_sets(self, keep, runs, base_ids, ids, budget).await?
                }
                None => Merged {
                    sets: keep,
                    merged: 0,
                    into: 0,
                },
            };
            if s.rows.is_empty() && dropped.is_empty() && kept.merged == 0 {
                r.rev = head.rev;
                r.remaining_deltas = refs.deltas.len();
                r.tomb_sets = refs.sets.len();
                return Ok(CommitDone {
                    wrote: false,
                    merge_more: false,
                    oversized,
                    status: compaction_status(&head.manifest),
                });
            }
            let rev = head.rev + 1;
            let mut next = head.inherit();
            let deltas = match next.get("deltas") {
                Some(JsonValue::Array(a)) => a.clone(),
                _ => Vec::new(),
            };
            let stays = |d: &JsonValue| {
                !d.get("key")
                    .and_then(JsonValue::as_str)
                    .is_some_and(|k| s.folded.contains(k))
            };
            next.set(
                "deltas",
                JsonValue::Array(deltas.into_iter().filter(stays).collect()),
            );
            next.set(
                "tombstones",
                JsonValue::Array(kept.sets.iter().map(Set::to_json).collect()),
            );
            if !s.rows.is_empty() {
                let body = JsonValue::Array(table.iter().map(row_json).collect()).to_json();
                let key = self
                    .put_table(&keys::slabs_table(gen, rev), body.as_bytes())
                    .await?;
                if let Some(f) = next.get_mut("files") {
                    f.set("slabs", JsonValue::string(key));
                }
            }
            if !s.splits.is_empty() {
                if routing.as_ref().is_none_or(|x| x.for_fine != files.fine) {
                    routing = Some(self.split_routing(rev, &head, s, kk).await?);
                }
                let x = routing.as_ref().expect("made");
                next.set("k2", num(kk as f64));
                if let Some(f) = next.get_mut("files") {
                    f.set("fine", JsonValue::string(&x.fine));
                }
                if let Some(t) = &x.tree {
                    next.set("tree", t.clone());
                }
                match &x.tables {
                    Some(t) => next.set("routing", t.clone()),
                    None => {
                        next.remove("routing");
                    }
                }
            }
            let mut change = JsonValue::object([
                ("op", JsonValue::string("compact")),
                ("baseRev", num(s.base_rev as f64)),
                ("slabRev", num(s.slab_rev as f64)),
                ("cells", num(s.rows.len() as f64)),
                ("foldedDeltas", num(s.folded.len() as f64)),
                ("droppedTombstoneSets", num(dropped.len() as f64)),
            ]);
            if kept.merged > 0 {
                change.set("mergedTombstoneSets", num(kept.merged as f64));
                change.set("mergedInto", num(kept.into as f64));
            }
            if !s.splits.is_empty() {
                let one = |(c, n): &(u32, u32)| {
                    let count = |x: u32| num(table[x as usize].count as f64);
                    JsonValue::Array(vec![num(*c), num(*n), count(*c), count(*n)])
                };
                change.set(
                    "splits",
                    JsonValue::Array(s.splits.iter().map(one).collect()),
                );
                change.set(
                    "k",
                    JsonValue::object([("from", num(s.k as f64)), ("to", num(kk as f64))]),
                );
            }
            change.set("writer", JsonValue::string(crate::write::WRITER));
            next.set("change", change);
            let live = self.live_unchanged(&mut head).await?;
            let after = json_to_serde(&next);
            if let Some(c) = self.try_commit(&head, next, live).await? {
                r.rev = c.rev;
                r.parent_rev = Some(c.parent_rev);
                r.cells = s.rows.len();
                r.folded = s.folded.len();
                r.remaining_deltas = remaining.len();
                r.dropped_tombstone_sets = dropped;
                r.merged_tombstone_sets = kept.merged;
                r.tomb_sets = kept.sets.len();
                r.k = kk;
                r.current_updated = c.current_updated;
                let merge_more = kept.merged > 0
                    && !mergeable_runs(&kept.sets, &remaining, &table, &refs.segments).is_empty();
                return Ok(CommitDone {
                    wrote: true,
                    merge_more,
                    oversized,
                    status: compaction_status(&Manifest {
                        json: after,
                        ..head.manifest.clone()
                    }),
                });
            }
            r.conflicts += 1;
            use_list = true;
            self.lost_race(&mut conflicts).await?;
        }
    }

    /// Writes the slab table. A call that stopped before its commit can have left the same one: then it is taken.
    async fn put_table(&self, key: &str, body: &[u8]) -> Result<String> {
        let o = json_put(PutOptions::if_absent());
        if self.store.put(key, body, o).await?.is_some()
            || self.store.get(key, None).await?.as_deref() == Some(body)
        {
            return Ok(key.to_string());
        }
        self.put_unique(key, body).await
    }

    /// The routing objects of a revision with splits: the fine means (a split cell keeps its row with mean A, each new
    /// cell is a new row with mean B), and, when the head has them, a tree over the new means and the compact tables.
    async fn split_routing(&self, rev: u64, head: &Head, s: &Slice, kk: usize) -> Result<Routing> {
        let store = self.store.as_ref();
        let gen = self.gen.as_str();
        let m = &head.manifest;
        let dim = m.dim as usize;
        let old = get_required(store, &m.files.fine).await?;
        if old.len() != s.k * dim * 4 {
            return Err(Error::corrupt(format!(
                "{} has {} means, expected {}",
                m.files.fine,
                old.len() / 4 / dim,
                s.k
            )));
        }
        let mut means: Vec<f32> = (old.chunks_exact(4))
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        means.resize(kk * dim, 0.0);
        for cell in s.splits.iter().flat_map(|(a, b)| [*a, *b]) {
            let at = cell as usize * dim;
            means[at..at + dim].copy_from_slice(&s.means[&cell]);
        }
        let bytes: Vec<u8> = means.iter().flat_map(|x| x.to_le_bytes()).collect();
        let fine = self
            .put_unique(&format!("idx/{gen}/fine.{rev}.f32"), &bytes)
            .await?;
        let mut tree = None;
        let mut built = None;
        if let Some(t) = m.json.get("tree").filter(|t| t.is_object()) {
            let n = |f: &str| uint(t.get(f));
            let groups = (n("groups").unwrap_or(1) as usize).min(kk).max(1);
            let (iters, seed) = (n("iters").unwrap_or(10), n("seed").unwrap_or(7));
            let ct = CentroidTree::build(&means, dim, kk, groups, iters as usize, seed);
            let b = ct.to_bytes();
            let key = self
                .put_unique(&format!("idx/{gen}/tree.{rev}.bin"), &b)
                .await?;
            let beam = n("beam").unwrap_or(1).min(ct.groups() as u64);
            tree = Some(JsonValue::object([
                ("key", JsonValue::string(&key)),
                ("groups", num(ct.groups() as f64)),
                ("beam", num(beam as f64)),
                ("iters", num(iters as f64)),
                ("seed", num(seed as f64)),
                ("bytes", num(b.len() as f64)),
            ]));
            built = Some((key, ct));
        }
        let had = (m.json.get("routing"))
            .filter(|x| x.get("fine").and_then(Value::as_str) == Some(m.files.fine.as_str()));
        let mut tables = None;
        if let Some(had) = had {
            let stem = fine.strip_suffix(".f32").unwrap_or(&fine);
            let mut t = JsonValue::object([("fine", JsonValue::string(&fine))]);
            let mut any = false;
            for (name, elem) in [("f16", Elem::F16), ("i8", Elem::I8)] {
                if had.get(name).is_some_and(Value::is_object) {
                    let b = encode_rows(&means, dim, elem);
                    let key = self.put_unique(&format!("{stem}.{name}"), &b).await?;
                    t.set(
                        name,
                        JsonValue::object([
                            ("key", JsonValue::string(key)),
                            ("bytes", num(b.len() as f64)),
                        ]),
                    );
                    any = true;
                }
            }
            let elem = (had
                .get("grouped")
                .and_then(|g| g.get("elem"))
                .and_then(Value::as_str))
            .and_then(Elem::parse);
            if let (Some(elem), Some((tree_key, ct))) = (elem, &built) {
                let b = encode_grouped(&means, dim, ct, elem);
                let g = GroupedTable::parse(&b)?;
                let key = self
                    .put_unique(&format!("idx/{gen}/fine.grouped.{rev}.{}", elem.name()), &b)
                    .await?;
                t.set(
                    "grouped",
                    JsonValue::object([
                        ("key", JsonValue::string(key)),
                        ("tree", JsonValue::string(tree_key)),
                        ("elem", JsonValue::string(elem.name())),
                        ("groups", num(g.groups as f64)),
                        ("rows", num(g.n_rows as f64)),
                        ("dataOff", num(g.data_off as f64)),
                        ("rowBytes", num(g.row_bytes() as f64)),
                        ("bytes", num(b.len() as f64)),
                    ]),
                );
                any = true;
            }
            tables = any.then_some(t);
        }
        Ok(Routing {
            for_fine: m.files.fine.clone(),
            fine,
            tree,
            tables,
        })
    }
}

/// `at` less `ms`, not before `t0`.
fn before(at: Instant, ms: u64, t0: Instant) -> Instant {
    at.checked_sub(Duration::from_millis(ms))
        .map_or(t0, |x| x.max(t0))
}

/// Up to 4.5 s more for a commit with splits, by the size of the fine means it writes.
fn split_reserve_ms(m: &Manifest) -> u64 {
    let fine = m.cells() as f64 * f64::from(m.dim) * 4.0;
    let share = if m.json.get("tree").is_some_and(Value::is_object) {
        1.0
    } else {
        (fine / SPLIT_RESERVE_FINE_BYTES).min(1.0)
    };
    COMMIT_RESERVE_MS + (SPLIT_EXTRA_RESERVE_MS * share).ceil() as u64
}

fn row_json(r: &SlabRow) -> JsonValue {
    let mut row: Vec<JsonValue> = [r.scan_len, r.rerank_off, r.count, r.bytes]
        .map(|n| num(n as f64))
        .to_vec();
    if r.slab_rev > 0 {
        row.push(num(r.slab_rev as f64));
    }
    JsonValue::Array(row)
}

/// The progress guarantee: the cells the oldest delta needs to commit. They are its own (or the split of the cell that
/// keeps it out), with every folded delta in them and that delta's cells, and every split numbered before one of them.
fn must_run(
    slice: &Plan,
    dcells: &[DeltaCells],
    cells_of: &HashMap<&str, Vec<u32>>,
    cell_deltas: &HashMap<u32, Vec<&Delta>>,
) -> HashSet<u32> {
    let mut must = HashSet::new();
    let Some(first) = dcells.first() else {
        return must;
    };
    let mut queue: Vec<u32> = match cells_of.get(first.delta.key.as_str()) {
        Some(cells) => cells.clone(),
        None => (slice.presplit.iter().copied())
            .filter(|c| first.counts.iter().any(|(x, _)| x == c))
            .collect(),
    };
    while let Some(c) = queue.pop() {
        if slice.cells.binary_search(&c).is_err() || !must.insert(c) {
            continue;
        }
        for d in cell_deltas.get(&c).into_iter().flatten() {
            queue.extend(&cells_of[d.key.as_str()]);
        }
        if let Some(i) = slice.splits.iter().position(|(x, _)| *x == c) {
            queue.extend(slice.splits[..i].iter().map(|(x, _)| *x));
        }
    }
    must
}

/// Writes a slab at its key, which its cell and the base revision give. A stopped call on the same base can have left
/// it: the same bytes are taken as written, and other bytes are a conflict (an object is never replaced).
async fn put_slab(store: &dyn BlobStore, b: &Built) -> Result<()> {
    if store
        .put(&b.key, &b.bytes, PutOptions::if_absent())
        .await?
        .is_some()
    {
        return Ok(());
    }
    if store.get(&b.key, None).await?.as_deref() == Some(b.bytes.as_slice()) {
        return Ok(());
    }
    Err(Error::conflict(format!(
        "{} exists with other bytes: compact again after the next revision",
        b.key
    )))
}

/// What `compact.last.json` keeps of a run (the fields of the TypeScript SDK).
fn run_record(r: &CompactResult, t0: Instant) -> Value {
    let mb = |b: u64| (b as f64 / 1e5).round() / 10.0;
    let mut v = json!({
        "outcome": r.outcome.as_str(),
        "ms": t0.elapsed().as_millis() as u64,
        "baseRev": r.base_rev,
        "rev": r.rev,
        "cells": r.cells,
        "folded": r.folded,
        "purgeCells": r.purge_cells,
        "skippedDeltas": r.skipped_deltas,
        "splits": r.splits.iter().map(|s| json!({"cell": s.cell, "newCell": s.new_cell, "entries": s.entries, "a": s.a, "b": s.b})).collect::<Vec<_>>(),
        "splitsDeferred": r.splits_deferred,
        "k": r.k,
        "remainingDeltas": r.remaining_deltas,
        "droppedTombstoneSets": r.dropped_tombstone_sets.len(),
        "mergedTombstoneSets": r.merged_tombstone_sets,
        "tombSets": r.tomb_sets,
        "readMB": mb(r.read_bytes),
        "writtenMB": mb(r.written_bytes),
        "slots": 1,
        "estimatedPeakMB": mb(r.estimated_peak_bytes),
    });
    if let Some(n) = &r.note {
        v["note"] = json!(n);
    }
    v
}
