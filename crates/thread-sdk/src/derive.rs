//! A dense generation made from a keyword-only one, without a second write of the documents.
//!
//! Segments and tombstone sets never change, and nothing in them names their generation. So the new generation takes
//! those of the head as they are, under its own names, with an empty dense part beside them. Every document keeps its
//! id, and a search by keywords answers as before. The vectors come later: `Writer::upsert` with
//! [`UpsertScope::Dense`](crate::UpsertScope) adds them to the documents that are there.
//!
//! The one step that readers see is the commit, which moves `idx/current.json` from the old generation to the new one.
//! A call that stops before it leaves the old generation as it was, and the next call goes on with the objects that
//! are there: a listing names them. Their sizes are read once, in the call that has nothing left to copy and comes to
//! the commit. So N objects are at most N such reads, however many calls copied them. When another generation became
//! the current one meanwhile, its copies have other names, and what was copied before stays unused. The old generation
//! is not deleted: a reader can still have it open.

use std::collections::HashSet;
use std::time::Instant;

use crate::error::{Error, Result};
use crate::join::try_join_all;
use crate::json::JsonValue;
use crate::revision::get_required;
use crate::store::{BlobStore, BoxFuture, PutOptions};
use crate::wire::{self, keys};
use crate::write::{
    current_body, dense_parts, inherit, latest_rev, num, read_current, slab_table, utf8_json,
    Commit, CreateGenerationOptions, WriterOptions, COMMIT_ATTEMPTS, WRITER,
};
use crate::ErrorKind;

/// Objects that are copied at the same time, and the bytes of them that are in memory (one larger object goes alone).
const COPY_AT_ONCE: usize = 8;
const COPY_BYTES: u64 = 32 << 20;
/// Copies of an earlier call that are looked at at the same time.
const CHECK_AT_ONCE: usize = 32;

/// Options of [`derive_generation`].
#[derive(Clone, Debug, Default)]
pub struct DeriveOptions {
    /// The new generation: its name, and the model or the size of its vectors. `lex` is that of the generation it is
    /// made from, and so is `attrs` when that one has it. `set_current` is not read.
    pub generation: CreateGenerationOptions,
    /// Copies no more objects after this time. The next call goes on. At least one group is copied in each call.
    pub deadline: Option<Instant>,
}

/// What one call of [`derive_generation`] did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeriveResult {
    /// The new generation is the current one. False: there are objects to copy, or another writer moved the head too
    /// often; call again.
    pub committed: bool,
    /// The generation and the revision it was made from.
    pub from: (String, u64),
    pub gen: String,
    /// The first revision of the new generation, when `committed`. It is after `from`'s, so revisions grow over both.
    pub rev: u64,
    /// The segments and tombstone sets of the head.
    pub objects: usize,
    /// How many of them the new generation has.
    pub done: usize,
    /// What this call copied.
    pub copied_bytes: u64,
}

/// One object to copy.
struct Item {
    from: String,
    to: String,
    /// Its size; 0 when the manifest does not say.
    bytes: u64,
}

/// The generation that a call copies from.
struct Source {
    gen: String,
    /// Tells it from another generation of the same name, made after the first was deleted.
    created: String,
}

impl Source {
    /// The name of the copy of `key` in generation `to`: `seg/3.thread` becomes `seg/3.1f0c22ab.thread`. The eight
    /// digits are a hash of the source and `key`, in the place where a writer puts a suffix when a name is taken. The
    /// names of two sources are the same (`seg/1.thread`), so without it a call would take the copies that another
    /// call left of another source.
    fn copy_of(&self, key: &str, to: &str) -> Result<String> {
        let rest = key
            .strip_prefix(&format!("idx/{}/", self.gen))
            .ok_or_else(|| {
                Error::invalid(format!("{key} is not an object of generation {}", self.gen))
            })?;
        let (stem, ext) = rest.rsplit_once('.').unwrap_or((rest, ""));
        // The suffix of a writer goes: a name has one at most.
        let is_suffix = |s: &str| s.len() == 8 && s.bytes().all(|b| b.is_ascii_hexdigit());
        let stem = match stem.rsplit_once('.') {
            Some((s, u)) if is_suffix(u) => s,
            _ => stem,
        };
        let dot = if ext.is_empty() { "" } else { "." };
        let of = [&self.created, "\n", key].concat();
        Ok(format!("idx/{to}/{stem}.{:08x}{dot}{ext}", hash(&of)))
    }
}

/// FNV-1a, folded to 32 bits.
fn hash(s: &str) -> u32 {
    let h = s.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    });
    (h >> 32) as u32 ^ h as u32
}

/// Puts `data` at `key`, or takes the object there when it holds the same bytes.
async fn put_same(store: &dyn BlobStore, key: &str, data: &[u8], json: bool) -> Result<()> {
    let mut o = PutOptions::if_absent();
    if json {
        o = o.with_content_type("application/json");
    }
    if store.put(key, data, o).await?.is_none() && get_required(store, key).await? != data {
        return Err(Error::conflict(format!("{key} is stored with other bytes")));
    }
    Ok(())
}

/// Copies one object. One that is there is not copied again: its name is that of one object of one source
/// ([`Source::copy_of`]), and nothing else writes to the new generation before it is current.
async fn copy(store: &dyn BlobStore, i: &Item) -> Result<u64> {
    let data = get_required(store, &i.from).await?;
    put_same(store, &i.to, &data, false).await?;
    Ok(data.len() as u64)
}

/// Makes the dense generation `o.generation` from the current keyword-only generation, and makes it the current one.
/// See the module's text. The commit goes to `opts.committer` with [`Commit::replaces`].
pub async fn derive_generation(
    store: &dyn BlobStore,
    o: &DeriveOptions,
    opts: &WriterOptions,
) -> Result<DeriveResult> {
    let gen = o.generation.gen.as_str();
    let p = dense_parts(&o.generation, opts.now())?;
    let mut copied_bytes = 0;
    let mut attempt = 0;
    // The copies that this call made, or whose size it read.
    let mut whole: HashSet<String> = HashSet::new();
    loop {
        attempt += 1;
        let seen = read_current(store)
            .await?
            .ok_or_else(|| Error::not_found("there is no current generation"))?;
        let (from, base) = (seen.gen.clone(), seen.rev);
        if from == gen {
            return Err(Error::conflict(format!(
                "generation {gen} is the current one"
            )));
        }
        let key = keys::manifest(&from, base);
        let body = get_required(store, &key).await?;
        let m = wire::parse_manifest(&body, &from, base)?;
        if m.has_dense() || m.lex.is_none() {
            return Err(Error::invalid(format!(
                "generation {from} is not a keyword-only one"
            )));
        }
        let head = utf8_json(&body, &key)?;
        let created = head.get("createdAt").and_then(JsonValue::as_str);
        let source = Source {
            gen: from.clone(),
            created: created.unwrap_or("").to_string(),
        };
        let segments = m.segments.iter().map(|s| (&s.key, s.bytes));
        let sets = m.tombstones.iter().map(|t| (&t.key, 0));
        let items = segments
            .chain(sets)
            .map(|(k, bytes)| {
                Ok(Item {
                    from: k.clone(),
                    to: source.copy_of(k, gen)?,
                    bytes,
                })
            })
            .collect::<Result<Vec<Item>>>()?;
        // One listing says what the calls before this one copied.
        let prefix = format!("idx/{gen}/");
        let list = store.list(&prefix).ok_or_else(|| {
            Error::invalid("this store cannot list objects, which a derivation needs")
        })?;
        let listed: HashSet<String> = list.await?.into_iter().collect();
        let objects = items.len();
        let (there, missing): (Vec<Item>, Vec<Item>) =
            items.into_iter().partition(|i| listed.contains(&i.to));
        let result = |committed: bool, rev: u64, left: usize, copied_bytes: u64| DeriveResult {
            committed,
            from: (from.clone(), base),
            gen: gen.to_string(),
            rev,
            objects,
            done: objects - left,
            copied_bytes,
        };
        let mut left: &[Item] = &missing;
        while !left.is_empty() {
            let mut n = 1;
            let mut bytes = left[0].bytes;
            while n < left.len().min(COPY_AT_ONCE) && bytes + left[n].bytes <= COPY_BYTES {
                bytes += left[n].bytes;
                n += 1;
            }
            let group = left[..n]
                .iter()
                .map(|i| Box::pin(copy(store, i)) as BoxFuture<'_, _>)
                .collect();
            copied_bytes += try_join_all(group).await?.iter().sum::<u64>();
            whole.extend(left[..n].iter().map(|i| i.to.clone()));
            left = &left[n..];
            if !left.is_empty() && o.deadline.is_some_and(|d| Instant::now() >= d) {
                return Ok(result(false, 0, left.len(), copied_bytes));
            }
        }
        // Nothing is left to copy, so this call comes to the commit: only now, and once for each, the size of what the
        // calls before it copied. A size that every call reads is a number of requests that grows with the square.
        let unread: Vec<&Item> = there
            .iter()
            .filter(|i| i.bytes > 0 && !whole.contains(&i.to))
            .collect();
        for some in unread.chunks(CHECK_AT_ONCE) {
            let heads: Vec<BoxFuture<'_, Result<bool>>> = some
                .iter()
                .map(|i| {
                    Box::pin(async move {
                        let h = store.head(&i.to).await?;
                        Ok(h.is_some_and(|h| h.size == i.bytes))
                    }) as BoxFuture<'_, _>
                })
                .collect();
            for (i, same) in some.iter().zip(try_join_all(heads).await?) {
                if !same {
                    copied_bytes += copy(store, i).await?;
                }
                whole.insert(i.to.clone());
            }
        }

        // A commit of the new generation that stopped before the pointer moved left a manifest.
        let last = match latest_rev(store, gen).await {
            Ok(r) => r,
            Err(e) if e.kind == ErrorKind::NotFound => 0,
            Err(e) => return Err(e),
        };
        let rev = base.max(last) + 1;
        // The first cells are of this revision: they hold no document that an older tombstone set could name.
        let with_rev = |r: &Vec<f64>| [r.as_slice(), &[rev as f64]].concat();
        let rows: Vec<Vec<f64>> = p.rows.iter().map(with_rev).collect();
        let (coarse, fine) = (
            format!("idx/{gen}/coarse.f32"),
            format!("idx/{gen}/fine.f32"),
        );
        let table = keys::slabs_table(gen, rev);
        put_same(store, &coarse, &p.coarse, false).await?;
        put_same(store, &fine, &p.fine, false).await?;
        for (cell, slab) in p.slabs.iter().enumerate() {
            put_same(store, &keys::slab(gen, cell, rev), slab, false).await?;
        }
        put_same(store, &table, &slab_table(&rows), true).await?;

        // The old manifest with the dense fields of the new one: the fields of the documents stay.
        let old = inherit(&head);
        let mut next = old.clone();
        const OF_DOCUMENTS: [&str; 7] = [
            "lex",
            "attrs",
            "deltas",
            "tombstones",
            "segments",
            "nextSeq",
            "nextId",
        ];
        for (k, v) in p.manifest.entries().unwrap_or_default() {
            if !OF_DOCUMENTS.contains(&k) || old.get(k).is_none() {
                next.set(k, v.clone());
            }
        }
        for list in ["segments", "tombstones"] {
            let Some(JsonValue::Array(refs)) = old.get(list) else {
                continue;
            };
            let mut out = Vec::with_capacity(refs.len());
            for r in refs {
                let mut r = r.clone();
                let k = r.get("key").and_then(JsonValue::as_str).unwrap_or("");
                let k = source.copy_of(k, gen)?;
                r.set("key", JsonValue::string(k));
                out.push(r);
            }
            next.set(list, JsonValue::Array(out));
        }
        next.set(
            "files",
            JsonValue::object([
                ("coarse", JsonValue::string(coarse)),
                ("fine", JsonValue::string(fine)),
                ("pq", JsonValue::Null),
                ("slabs", JsonValue::string(table)),
            ]),
        );
        next.set(
            "change",
            JsonValue::object([
                ("op", JsonValue::string("derive")),
                ("from", JsonValue::string(&from)),
                ("fromRev", num(base as f64)),
                ("writer", JsonValue::string(WRITER)),
            ]),
        );
        next.set("rev", num(rev as f64));
        next.set("updatedAt", JsonValue::string(opts.now()));
        let body = next.to_json();
        let commit = Commit {
            gen: gen.to_string(),
            rev,
            parent_rev: None,
            manifest_key: keys::manifest(gen, rev),
            current: Some(current_body(gen, rev, Some(&body)).into_bytes()),
            manifest: body.into_bytes(),
            seen_current: Some(seen),
            switch_generation: true,
            replaces: Some(from.clone()),
            live_count: None,
        };
        if opts.committer().commit(store, &commit).await?.committed {
            return Ok(result(true, rev, 0, copied_bytes));
        }
        // The head moved, or the revision was taken: its new objects are copied, and the commit is built again.
        let late = o.deadline.is_some_and(|d| Instant::now() >= d);
        if attempt >= COMMIT_ATTEMPTS || late {
            return Ok(result(false, 0, 0, copied_bytes));
        }
        opts.backoff(attempt).await;
    }
}
