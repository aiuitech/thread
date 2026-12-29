//! The write path under the conditions of a store that only creates: races, the live count, and indexes that one
//! SDK starts and the other continues.
//!
//! Every write here goes through [`Strict`], a store that fails any put to an existing key except the two
//! conditional control puts (the create-only put of a manifest and the compare-and-swap of `idx/current.json`).
//!
//! The Rust-written fixtures (`sdk/ts/test/fixtures/rust/<name>/` and `<name>.json`) are indexes this crate wrote,
//! some on top of an index the TypeScript SDK wrote, with the answers this crate gives. `sdk/ts/test/
//! rust-fixtures.test.ts` opens them with the TypeScript SDK and compares. This test checks that the writer still
//! writes the same objects and that the answers hold. To write them again: `THREAD_WRITE_FIXTURES=1 cargo test -p
//! thread-sdk --test write_proofs`.

mod common;

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use common::*;
use serde_json::Value;
use thread_sdk::{
    block_on, create_generation, create_lexical_generation, derive_generation, BlobStore,
    BoxFuture, ByteRange, ChunkOptions, Commit, CommitOutcome, Committer, CompactOptions,
    CreateGenerationOptions, CreateLexicalOptions, DeriveOptions, Index, JsonValue,
    LexSearchOptions, MemoryBlobStore, ObjectHead, OpenOptions, PutOptions, StoreCommitter,
    StoreError, StoreResult, UpsertInput, UpsertScope, Writer, WriterOptions, COMMIT_ATTEMPTS,
};

// ---- a store that only creates ----

/// Fails every put to an existing key, except a create-only put of anything (which the store refuses with
/// `Ok(None)`) and a compare-and-swap of `idx/current.json`. Deletes fail.
#[derive(Clone)]
struct Strict(MemoryBlobStore);

impl BlobStore for Strict {
    fn get<'a>(
        &'a self,
        key: &'a str,
        range: Option<ByteRange>,
    ) -> BoxFuture<'a, StoreResult<Option<Vec<u8>>>> {
        self.0.get(key, range)
    }
    fn head<'a>(&'a self, key: &'a str) -> BoxFuture<'a, StoreResult<Option<ObjectHead>>> {
        self.0.head(key)
    }
    fn list<'a>(&'a self, prefix: &'a str) -> Option<BoxFuture<'a, StoreResult<Vec<String>>>> {
        self.0.list(prefix)
    }
    fn put<'a>(
        &'a self,
        key: &'a str,
        data: &'a [u8],
        opts: PutOptions,
    ) -> BoxFuture<'a, StoreResult<Option<ObjectHead>>> {
        let exists = self.0.keys().iter().any(|k| k == key);
        let control = opts.if_match.is_some() && key == "idx/current.json";
        if opts.if_match.is_some() && !control {
            return Box::pin(
                async move { Err(StoreError::Io(format!("compare-and-swap of {key}"))) },
            );
        }
        if exists && !opts.if_absent && !control {
            return Box::pin(async move { Err(StoreError::Io(format!("overwrite of {key}"))) });
        }
        self.0.put(key, data, opts)
    }
    fn delete<'a>(&'a self, key: &'a str) -> BoxFuture<'a, StoreResult<()>> {
        Box::pin(async move { Err(StoreError::Io(format!("delete of {key}"))) })
    }
}

fn strict() -> (MemoryBlobStore, Arc<Strict>) {
    let mem = MemoryBlobStore::new();
    (mem.clone(), Arc::new(Strict(mem)))
}

/// A fixed clock and a counting nonce: the same calls write the same bytes.
fn fixed_options() -> WriterOptions {
    let n = Arc::new(AtomicU64::new(0));
    WriterOptions {
        clock: Some(Arc::new(|| "2026-01-01T00:00:00.000Z".to_string())),
        nonce: Some(Arc::new(move || {
            format!("{:08x}", n.fetch_add(1, Ordering::Relaxed))
        })),
        ..WriterOptions::default()
    }
}

/// Runs `before` once, just before the first commit it sees, then commits on the store.
struct Racing {
    before: Mutex<Option<Box<dyn FnOnce() + Send>>>,
}

impl Racing {
    fn new(f: impl FnOnce() + Send + 'static) -> Arc<Racing> {
        Arc::new(Racing {
            before: Mutex::new(Some(Box::new(f))),
        })
    }
}

impl Committer for Racing {
    fn commit<'a>(
        &'a self,
        store: &'a dyn BlobStore,
        commit: &'a Commit,
    ) -> BoxFuture<'a, thread_sdk::Result<CommitOutcome>> {
        let f = self.before.lock().unwrap().take();
        if let Some(f) = f {
            f();
        }
        StoreCommitter.commit(store, commit)
    }
}

fn json(s: &str) -> JsonValue {
    JsonValue::parse(s).unwrap()
}

fn lexical_gen(store: &Strict, gen: &str) {
    block_on(create_lexical_generation(
        store,
        &CreateLexicalOptions {
            gen: gen.into(),
            lex: json(r#"{"text":true}"#),
            ..CreateLexicalOptions::default()
        },
        &fixed_options(),
    ))
    .unwrap();
}

fn keyed(keys: &[&str], texts: &[&str]) -> UpsertInput {
    UpsertInput {
        keys: Some(keys.iter().map(|k| k.to_string()).collect()),
        texts: Some(texts.iter().map(|t| Some(t.to_string())).collect()),
        ..UpsertInput::default()
    }
}

fn open(store: Arc<Strict>) -> Index {
    block_on(Index::open(store, OpenOptions::default())).unwrap()
}

fn resolves(ix: &Index, keys: &[&str]) -> Vec<Option<u32>> {
    let ks: Vec<String> = keys.iter().map(|k| k.to_string()).collect();
    let found = block_on(ix.resolve_keys(&ks)).unwrap();
    ks.iter().map(|k| found.get(k).copied()).collect()
}

fn exact_count(store: Arc<Strict>, gen: &str) -> u64 {
    // A writer that does not track counts the keys of the head.
    block_on(Writer::new(store, gen, WriterOptions::default()).live_count())
        .unwrap()
        .count
}

// ---- races ----

/// Writer A builds a revision; writer B commits first. A's create-only manifest put fails, A builds again on B's
/// revision (its new keys get new ids) and commits. Nothing of either write is lost.
#[test]
fn a_commit_that_loses_the_race_is_built_again_and_loses_nothing() {
    let (_, store) = strict();
    lexical_gen(&store, "g");
    let b_store = store.clone();
    let racing = Racing::new(move || {
        let b = Writer::new(b_store, "g", fixed_options());
        let r = block_on(b.upsert(keyed(&["b/1", "b/2"], &["bravo one", "bravo two"]))).unwrap();
        assert_eq!(r.rev, 1);
    });
    let a = Writer::new(
        store.clone(),
        "g",
        WriterOptions {
            committer: Some(racing),
            ..fixed_options()
        },
    );
    a.track_live_count(None);
    let r = block_on(a.upsert(keyed(
        &["a/1", "a/2", "a/3"],
        &["alpha one", "alpha two", "alpha three"],
    )))
    .unwrap();
    assert_eq!((r.conflicts, r.parent_rev, r.rev), (1, 1, 2), "{r:?}");
    assert_eq!(r.live_count, Some(5));
    let ix = open(store.clone());
    let ids = resolves(&ix, &["a/1", "a/2", "a/3", "b/1", "b/2"]);
    assert!(ids.iter().all(Option::is_some), "{ids:?}");
    let distinct: HashSet<_> = ids.iter().collect();
    assert_eq!(distinct.len(), 5, "every key keeps its own id: {ids:?}");
    let hits =
        block_on(ix.lexical_search("alpha bravo", 10, &LexSearchOptions::default())).unwrap();
    assert_eq!(hits.hits.len(), 5);
    assert_eq!(exact_count(store, "g"), 5);
}

/// A committer that loses every race before it takes the commits.
struct Losing(AtomicU64);

impl Committer for Losing {
    fn commit<'a>(
        &'a self,
        store: &'a dyn BlobStore,
        commit: &'a Commit,
    ) -> BoxFuture<'a, thread_sdk::Result<CommitOutcome>> {
        let left = self.0.load(Ordering::SeqCst);
        if left > 0 {
            self.0.store(left - 1, Ordering::SeqCst);
            return Box::pin(async { Ok(CommitOutcome::default()) });
        }
        StoreCommitter.commit(store, commit)
    }
}

/// Every kind of write has the same rule for a lost race: it builds again after a wait, which gets the number of the
/// attempt, and it gives up after [`COMMIT_ATTEMPTS`] without a last wait that nothing comes after.
#[test]
fn every_write_waits_between_its_attempts_and_not_after_the_last() {
    type Write = fn(&Writer) -> thread_sdk::Result<u32>;
    let writes: [(&str, Write); 6] = [
        ("upsert", |w| {
            block_on(w.upsert(keyed(&["n/9"], &["note nine"]))).map(|r| r.conflicts)
        }),
        ("delete_keys", |w| {
            block_on(w.delete_keys(&["n/1".into()])).map(|r| r.conflicts)
        }),
        ("delete_ids", |w| {
            block_on(w.delete_ids(&[0])).map(|r| r.conflicts)
        }),
        ("compact_segments", |w| {
            block_on(w.compact_segments(None)).map(|r| r.conflicts)
        }),
        ("configure_attrs", |w| {
            block_on(w.configure_attrs(&json(r#"{"year":{"type":"int","bits":16}}"#)))
                .map(|r| r.conflicts)
        }),
        ("configure_lexical", |w| {
            block_on(w.configure_lexical(&json(r#"{"text":true,"k1":1.5}"#))).map(|r| r.conflicts)
        }),
    ];
    let last = u64::from(COMMIT_ATTEMPTS) - 1;
    for (name, write) in writes {
        for lost in [0, 1, last, last + 1] {
            let (_, store) = strict();
            lexical_gen(&store, "g");
            let w = Writer::new(store.clone(), "g", fixed_options());
            for i in 0..3 {
                let k = format!("n/{i}");
                block_on(w.upsert(keyed(&[k.as_str()], &["a note"]))).unwrap();
            }
            let waits: Arc<Mutex<Vec<u32>>> = Arc::default();
            let seen = waits.clone();
            let w = Writer::new(
                store,
                "g",
                WriterOptions {
                    committer: Some(Arc::new(Losing(AtomicU64::new(lost)))),
                    backoff: Some(Arc::new(move |n| {
                        seen.lock().unwrap().push(n);
                        Box::pin(async {})
                    })),
                    ..fixed_options()
                },
            );
            let done = write(&w);
            if lost <= last {
                assert_eq!(done.unwrap(), lost as u32, "{name}");
            } else {
                let e = done.unwrap_err().to_string();
                assert!(e.contains("lost the manifest race 12 times"), "{name}: {e}");
            }
            let expected: Vec<u32> = (1..=lost.min(last) as u32).collect();
            assert_eq!(*waits.lock().unwrap(), expected, "{name}, {lost} lost");
        }
    }
}

/// A segment compaction builds its merged segment at the head; a delete commits before the compaction does. The
/// compaction loses the race and builds again: the merged segment must leave out the deleted document, which the
/// delete's tombstone set no longer hides once the merged segment is newer than it.
#[test]
fn a_compaction_that_races_a_delete_keeps_the_delete() {
    let (_, store) = strict();
    lexical_gen(&store, "g");
    let w = Writer::new(store.clone(), "g", fixed_options());
    for i in 0..3 {
        let k = format!("n/{i}");
        block_on(w.upsert(keyed(
            &[k.as_str()],
            &[format!("note number {i} galaxy").as_str()],
        )))
        .unwrap();
    }
    let d_store = store.clone();
    let racing = Racing::new(move || {
        let d = Writer::new(d_store, "g", fixed_options());
        let r = block_on(d.delete_keys(&["n/1".into()])).unwrap();
        assert_eq!(r.count, 1);
    });
    let c = Writer::new(
        store.clone(),
        "g",
        WriterOptions {
            committer: Some(racing),
            ..fixed_options()
        },
    );
    let r = block_on(c.compact_segments(None)).unwrap();
    assert_eq!((r.merged, r.conflicts), (3, 1), "{r:?}");
    let ix = open(store.clone());
    assert_eq!(ix.manifest().segments.len(), 1);
    assert_eq!(
        resolves(&ix, &["n/0", "n/1", "n/2"]),
        [Some(0), None, Some(2)]
    );
    let hits = block_on(ix.lexical_search("galaxy", 10, &LexSearchOptions::default())).unwrap();
    let ids: Vec<u32> = hits.hits.iter().map(|h| h.id).collect();
    assert!(!ids.contains(&1), "the deleted document is back: {ids:?}");
    assert_eq!(ids.len(), 2);
}

/// A bounded segment compaction keeps the newest `addedRev` of its run, so the sets newer than that stay outside
/// the merge: readers apply them to the merged segment. Here S1 (k -> 1) is too large for the budget, and the run is
/// S2 (k -> 2) and S3 (x -> 3). Before the compaction commits, B gives id 2 the key j. If the retry applied B's set
/// in the merge, the merged segment would lose k -> 2, and k would resolve to id 1 of S1 again.
#[test]
fn a_bounded_compaction_that_races_an_upsert_keeps_the_newest_copy_of_a_key() {
    let (_, store) = strict();
    lexical_gen(&store, "g");
    let w = Writer::new(store.clone(), "g", fixed_options());
    let by_id = |id: u32, key: &str, text: &str| UpsertInput {
        ids: Some(vec![id]),
        keys: Some(vec![key.to_string()]),
        texts: Some(vec![Some(text.to_string())]),
        ..UpsertInput::default()
    };
    let long = (0..400)
        .map(|i| format!("word{i}"))
        .collect::<Vec<_>>()
        .join(" ");
    block_on(w.upsert(by_id(1, "k", &long))).unwrap();
    block_on(w.upsert(by_id(2, "k", "second copy of k"))).unwrap();
    block_on(w.upsert(by_id(3, "x", "the document x"))).unwrap();
    let segs = open(store.clone()).manifest().segments.clone();
    assert_eq!(segs.len(), 3);
    // Room for S2 and S3 and the 4 bytes of each id of the sets (3 now, 4 after B), with less slack than S1 or B's
    // segment takes.
    let max = segs[1].bytes + segs[2].bytes + 4 * 4 + 64;
    assert!(segs[0].bytes > max, "S1 must not fit");
    let b_store = store.clone();
    let racing = Racing::new(move || {
        let b = Writer::new(b_store, "g", fixed_options());
        let r = block_on(b.upsert(by_id(2, "j", &long))).unwrap();
        assert_eq!(r.rev, 4);
    });
    let a = Writer::new(
        store.clone(),
        "g",
        WriterOptions {
            committer: Some(racing),
            ..fixed_options()
        },
    );
    let before = resolves(&open(store.clone()), &["k", "x"]);
    assert_eq!(before, [Some(2), Some(3)]);
    let r = block_on(a.compact_segments(Some(max))).unwrap();
    assert_eq!((r.merged, r.conflicts), (2, 1), "{r:?}");
    let ix = open(store.clone());
    assert_eq!(
        ix.manifest().segments.len(),
        3,
        "S1, the merged run, B's segment"
    );
    assert_eq!(
        resolves(&ix, &["k", "x", "j"]),
        [None, Some(3), Some(2)],
        "the newest copy of k (id 2, now j) decides"
    );
    let hits = block_on(ix.lexical_search("second", 10, &LexSearchOptions::default())).unwrap();
    assert!(
        hits.hits.is_empty(),
        "B's set still hides the old text of id 2: {:?}",
        hits.hits
    );
}

/// The same as above without a race: B gives id 2 the key j before the bounded compaction starts. The merge of S2 and
/// S3 must leave B's set to the readers, so k -> 2 stays and still hides k -> 1 of S1.
#[test]
fn a_bounded_compaction_leaves_newer_sets_to_the_readers() {
    let (_, store) = strict();
    lexical_gen(&store, "g");
    let w = Writer::new(store.clone(), "g", fixed_options());
    let by_id = |id: u32, key: &str, text: &str| UpsertInput {
        ids: Some(vec![id]),
        keys: Some(vec![key.to_string()]),
        texts: Some(vec![Some(text.to_string())]),
        ..UpsertInput::default()
    };
    let long = (0..400)
        .map(|i| format!("word{i}"))
        .collect::<Vec<_>>()
        .join(" ");
    block_on(w.upsert(by_id(1, "k", &long))).unwrap();
    block_on(w.upsert(by_id(2, "k", "second copy of k"))).unwrap();
    block_on(w.upsert(by_id(3, "x", "the document x"))).unwrap();
    let segs = open(store.clone()).manifest().segments.clone();
    let max = segs[1].bytes + segs[2].bytes + 4 * 4 + 64;
    block_on(w.upsert(by_id(2, "j", &long))).unwrap();
    assert_eq!(
        resolves(&open(store.clone()), &["k", "x", "j"]),
        [None, Some(3), Some(2)]
    );
    let r = block_on(w.compact_segments(Some(max))).unwrap();
    assert_eq!(r.merged, 2, "{r:?}");
    let ix = open(store.clone());
    assert_eq!(resolves(&ix, &["k", "x", "j"]), [None, Some(3), Some(2)]);
    let hits = block_on(ix.lexical_search("second", 10, &LexSearchOptions::default())).unwrap();
    assert!(hits.hits.is_empty(), "{:?}", hits.hits);
}

/// The run S2 (k -> 2) and S3 (id 2 gets the key j) holds the set that hides k -> 2, at the addedRev of the run, so the
/// merge applies it and leaves k out. While S1 (k -> 1) stays before the run, k would resolve to id 1. That run is not
/// merged; the next one that fits is.
#[test]
fn a_bounded_compaction_does_not_expose_an_older_copy_of_a_key_before_its_run() {
    let (_, store) = strict();
    lexical_gen(&store, "g");
    let w = Writer::new(store.clone(), "g", fixed_options());
    let by_id = |id: u32, key: &str, text: &str| UpsertInput {
        ids: Some(vec![id]),
        keys: Some(vec![key.to_string()]),
        texts: Some(vec![Some(text.to_string())]),
        ..UpsertInput::default()
    };
    let long = (0..400)
        .map(|i| format!("word{i}"))
        .collect::<Vec<_>>()
        .join(" ");
    block_on(w.upsert(by_id(1, "k", &long))).unwrap();
    block_on(w.upsert(by_id(2, "k", "second"))).unwrap();
    block_on(w.upsert(by_id(2, "j", "moved"))).unwrap();
    let segs = open(store.clone()).manifest().segments.clone();
    let max = segs[1].bytes + segs[2].bytes + 4 * 3;
    assert!(segs[0].bytes > max, "S1 must not fit");
    let want = [None, Some(2), None];
    assert_eq!(resolves(&open(store.clone()), &["k", "j", "x"]), want);
    let r = block_on(w.compact_segments(Some(max))).unwrap();
    assert_eq!((r.merged, r.rev), (0, 3), "{r:?}");
    assert_eq!(resolves(&open(store.clone()), &["k", "j", "x"]), want);
    // An ordinary write by key after them: S3 and S4 are safe to merge, so the compaction goes on.
    block_on(w.upsert(by_id(3, "x", "other"))).unwrap();
    let segs = open(store.clone()).manifest().segments.clone();
    let max = segs[2].bytes + segs[3].bytes + 4 * 4;
    let r = block_on(w.compact_segments(Some(max))).unwrap();
    assert_eq!(r.merged, 2, "{r:?}");
    let ix = open(store.clone());
    assert_eq!(ix.manifest().segments.len(), 3);
    let want = [None, Some(2), Some(3)];
    assert_eq!(resolves(&ix, &["k", "j", "x"]), want);
    // From the oldest segment nothing is before the run: a full merge keeps k absent.
    block_on(w.compact_segments(None)).unwrap();
    assert_eq!(resolves(&open(store.clone()), &["k", "j", "x"]), want);
}

/// Keys deleted and written again keep their one id: the set that hides a key in the run hides its older copies too,
/// so such a run is merged.
#[test]
fn a_bounded_compaction_merges_a_run_with_a_deleted_key() {
    let (_, store) = strict();
    lexical_gen(&store, "g");
    let w = Writer::new(store.clone(), "g", fixed_options());
    let by_key = |key: &str, text: &str| UpsertInput {
        keys: Some(vec![key.to_string()]),
        texts: Some(vec![Some(text.to_string())]),
        ..UpsertInput::default()
    };
    let long = (0..400)
        .map(|i| format!("word{i}"))
        .collect::<Vec<_>>()
        .join(" ");
    block_on(w.upsert(by_key("k", &long))).unwrap();
    block_on(w.upsert(by_key("k", "again"))).unwrap();
    block_on(w.delete_keys(&["k".to_string()])).unwrap();
    block_on(w.upsert(by_key("x", "other"))).unwrap();
    let segs = open(store.clone()).manifest().segments.clone();
    // Room for S2 and S3 and the 4 bytes of each id of the 4 sets.
    let max = segs[1].bytes + segs[2].bytes + 4 * 4;
    assert!(segs[0].bytes > max, "S1 must not fit");
    let r = block_on(w.compact_segments(Some(max))).unwrap();
    assert_eq!(r.merged, 2, "{r:?}");
    let got = resolves(&open(store.clone()), &["k", "x"]);
    assert_eq!(got[0], None);
    assert!(got[1].is_some());
}

/// A rollback (a new head with the content of an older revision, as the reference Worker's `/build/rollback`) can
/// commit while a bounded compaction runs. The run keeps its segment keys, but the head no longer lists the delete
/// that the merge applied: the retry must build the merge again, or the restored document is lost.
#[test]
fn a_bounded_compaction_that_races_a_rollback_keeps_the_restored_document() {
    let (_, store) = strict();
    lexical_gen(&store, "g");
    let w = Writer::new(store.clone(), "g", fixed_options());
    block_on(w.upsert(keyed(&["a"], &["alpha galaxy"]))).unwrap();
    block_on(w.upsert(keyed(&["b"], &["bravo galaxy"]))).unwrap();
    block_on(w.delete_keys(&["a".into()])).unwrap();
    let r_store = store.clone();
    let racing = Racing::new(move || {
        let s: &dyn BlobStore = r_store.as_ref();
        let old = block_on(s.get("idx/g/manifest.2.json", None))
            .unwrap()
            .unwrap();
        let mut m = JsonValue::parse(std::str::from_utf8(&old).unwrap()).unwrap();
        m.set("rev", JsonValue::Number(4.0));
        m.set("parentRev", JsonValue::Number(3.0));
        m.set("change", json(r#"{"op":"rollback","toRev":2,"fromRev":3}"#));
        let body = m.to_json();
        let etag = block_on(s.head("idx/current.json")).unwrap().unwrap().etag;
        let c = Commit {
            gen: "g".into(),
            rev: 4,
            parent_rev: Some(3),
            manifest_key: "idx/g/manifest.4.json".into(),
            manifest: body.clone().into_bytes(),
            current: Some(thread_sdk::current_body("g", 4, Some(&body)).into_bytes()),
            seen_current: Some(thread_sdk::SeenCurrent {
                etag,
                gen: "g".into(),
                rev: 3,
            }),
            switch_generation: false,
            replaces: None,
            live_count: None,
        };
        let out = block_on(StoreCommitter.commit(s, &c)).unwrap();
        assert!(out.committed && out.current_updated, "{out:?}");
    });
    let c = Writer::new(
        store.clone(),
        "g",
        WriterOptions {
            committer: Some(racing),
            ..fixed_options()
        },
    );
    let r = block_on(c.compact_segments(Some(1 << 20))).unwrap();
    assert_eq!((r.merged, r.conflicts, r.rev), (2, 1, 5), "{r:?}");
    let ix = open(store.clone());
    assert_eq!(resolves(&ix, &["a", "b"]), [Some(0), Some(1)]);
    let hits = block_on(ix.lexical_search("galaxy", 10, &LexSearchOptions::default())).unwrap();
    assert_eq!(hits.hits.len(), 2, "{:?}", hits.hits);
}

// ---- the live count ----

/// The tracked count equals an exact count after every kind of write.
#[test]
fn the_tracked_live_count_stays_exact() {
    let (_, store) = strict();
    lexical_gen(&store, "g");
    let w = Writer::new(store.clone(), "g", fixed_options());
    w.track_live_count(None);
    let check = |what: &str, got: Option<u64>| {
        let want = exact_count(store.clone(), "g");
        assert_eq!(got, Some(want), "{what}");
    };
    let r = block_on(w.upsert(keyed(&["a", "b", "c"], &["one", "two", "three"]))).unwrap();
    check("new keys", r.live_count);
    let r = block_on(w.upsert(keyed(&["b", "d"], &["two again", "four"]))).unwrap();
    check("a known key and a new one", r.live_count);
    let long = "w1 w2 w3 w4 w5 w6 w7 w8 w9 w10";
    let chunked = |text: &str| UpsertInput {
        chunk: Some(ChunkOptions {
            words: 3,
            overlap: 0,
        }),
        ..keyed(&["doc"], &[text])
    };
    let r = block_on(w.upsert(chunked(long))).unwrap();
    check("four chunks", r.live_count);
    let r = block_on(w.upsert(chunked("w1 w2 w3 w4"))).unwrap();
    assert_eq!(r.chunks.unwrap().stale, 2);
    check("two chunks, two stale", r.live_count);
    let r = block_on(w.delete_keys(&["a".into(), "nope".into()])).unwrap();
    check("delete by key", r.live_count);
    let ix = open(store.clone());
    let id_c = resolves(&ix, &["c"])[0].unwrap();
    let r = block_on(w.delete_ids(&[id_c, 9999])).unwrap();
    check("delete by id", r.live_count);
    let id_b = resolves(&ix, &["b"])[0].unwrap();
    let r = block_on(w.upsert(UpsertInput {
        ids: Some(vec![id_b, 500]),
        keys: Some(vec!["b2".into(), "e".into()]),
        texts: Some(vec![Some("b renamed".into()), Some("five".into())]),
        ..UpsertInput::default()
    }))
    .unwrap();
    check("ids with new keys (the old key of b goes)", r.live_count);
    let r = block_on(w.upsert(UpsertInput {
        scope: UpsertScope::Lexical,
        ..keyed(&["d"], &["four, lexical only"])
    }))
    .unwrap();
    check("a lexical-scoped upsert", r.live_count);
    let r = block_on(w.compact_segments(None)).unwrap();
    check("a compaction", r.live_count);
    // A writer seeded with a stale count recounts; one seeded with the head's count trusts it.
    let head = block_on(w.live_count()).unwrap();
    let w2 = Writer::new(store.clone(), "g", fixed_options());
    w2.track_live_count(Some(thread_sdk::LiveCount {
        rev: head.rev - 1,
        ..head.clone()
    }));
    let r = block_on(w2.upsert(keyed(&["f"], &["six"]))).unwrap();
    check("a stale seed", r.live_count);
}

/// A committer receives the count with the commit.
#[test]
fn the_committer_receives_the_live_count() {
    struct Recording(Mutex<Vec<(u64, Option<u64>)>>);
    impl Committer for Recording {
        fn commit<'a>(
            &'a self,
            store: &'a dyn BlobStore,
            c: &'a Commit,
        ) -> BoxFuture<'a, thread_sdk::Result<CommitOutcome>> {
            self.0.lock().unwrap().push((c.rev, c.live_count));
            StoreCommitter.commit(store, c)
        }
    }
    let (_, store) = strict();
    lexical_gen(&store, "g");
    let rec = Arc::new(Recording(Mutex::new(Vec::new())));
    let w = Writer::new(
        store.clone(),
        "g",
        WriterOptions {
            committer: Some(rec.clone()),
            ..fixed_options()
        },
    );
    w.track_live_count(Some(thread_sdk::LiveCount {
        gen: "g".into(),
        rev: 0,
        count: 0,
    }));
    block_on(w.upsert(keyed(&["a", "b"], &["one", "two"]))).unwrap();
    block_on(w.delete_keys(&["a".into()])).unwrap();
    assert_eq!(*rec.0.lock().unwrap(), [(1, Some(2)), (2, Some(1))]);
}

// ---- fixtures for the TypeScript SDK ----

fn rust_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../sdk/ts/test/fixtures/rust")
}

fn write_mode() -> bool {
    std::env::var("THREAD_WRITE_FIXTURES").as_deref() == Ok("1")
}

const WORDS: [&str; 8] = [
    "orbit", "comet", "galaxy", "budget", "review", "deploy", "nebula", "quasar",
];

fn text(i: usize) -> String {
    format!(
        "{} {} {} item{}",
        WORDS[i % 8],
        WORDS[(i * 3 + 1) % 8],
        WORDS[(i * 5 + 2) % 8],
        i % 7
    )
}

/// Copies a fixture directory of the TypeScript SDK into a strict memory store.
fn from_dir(dir: &Path) -> (MemoryBlobStore, Arc<Strict>) {
    let mem = to_memory(dir, "");
    (mem.clone(), Arc::new(Strict(mem)))
}

/// A deterministic unit vector.
fn vector(i: usize, dim: usize) -> Vec<f32> {
    (0..dim)
        .map(|d| {
            (((i * 31 + d * 17) % 23) as f32 - 11.0) / 7.0 + if d == i % dim { 2.0 } else { 0.0 }
        })
        .collect()
}

/// `lexical-continued`: the TypeScript `lexical` fixture, then Rust writes: new notes, a re-put, a chunked document,
/// deletes by key and by id, and a segment compaction of everything.
fn continue_lexical() -> (MemoryBlobStore, Vec<Value>) {
    let (mem, store) = from_dir(&root().join("lexical"));
    let w = Writer::new(store.clone(), "lx", fixed_options());
    let langs = ["en", "fr", "de"];
    let put = |ns: Vec<usize>| {
        block_on(
            w.upsert(UpsertInput {
                keys: Some(ns.iter().map(|i| format!("notes/{i:03}.md")).collect()),
                texts: Some(ns.iter().map(|&i| Some(text(i))).collect()),
                metas: Some(
                    ns.iter()
                        .map(|i| Some(format!("{{\"title\":\"Rust note {i}\"}}")))
                        .collect(),
                ),
                attrs: Some(
                    ns.iter()
                        .map(|i| {
                            json(&format!(
                                "{{\"lang\":\"{}\",\"year\":{}}}",
                                langs[i % 3],
                                2010 + i % 9
                            ))
                        })
                        .collect(),
                ),
                ..UpsertInput::default()
            }),
        )
        .unwrap();
    };
    put((70..90).collect());
    put(vec![0, 1, 75]);
    block_on(w.upsert(UpsertInput {
        keys: Some(vec!["guide.md".into()]),
        texts: Some(vec![Some((0..40).map(text).collect::<Vec<_>>().join(". "))]),
        metas: Some(vec![Some("Guide".into())]),
        chunk: Some(ChunkOptions {
            words: 25,
            overlap: 5,
        }),
        ..UpsertInput::default()
    }))
    .unwrap();
    block_on(w.delete_keys(&[
        "notes/002.md".into(),
        "notes/080.md".into(),
        "handbook.md#1".into(),
    ]))
    .unwrap();
    let ix = open(store.clone());
    let id = resolves(&ix, &["notes/071.md"])[0].unwrap();
    block_on(w.delete_ids(&[id])).unwrap();
    let c = block_on(w.compact_segments(None)).unwrap();
    assert!(c.merged > 1);
    put(vec![90, 91]);
    // Two ids with the key shared.md, then a bounded compaction of the newer one and x.md that loses its commit to
    // an upsert that gives the newer id the key moved.md (see a_bounded_compaction_that_races_an_upsert...).
    let by_id = |id: u32, key: &str, text: String| UpsertInput {
        ids: Some(vec![id]),
        keys: Some(vec![key.to_string()]),
        texts: Some(vec![Some(text)]),
        ..UpsertInput::default()
    };
    let long = || (0..60).map(text).collect::<Vec<_>>().join(". ");
    block_on(w.upsert(by_id(5000, "shared.md", long()))).unwrap();
    block_on(w.upsert(by_id(5001, "shared.md", text(1)))).unwrap();
    block_on(w.upsert(by_id(5002, "x.md", text(2)))).unwrap();
    let m = open(store.clone()).manifest().clone();
    let n = m.segments.len();
    let ids: f64 = m.json["tombstones"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["count"].as_f64().unwrap())
        .sum();
    let max = m.segments[n - 2].bytes + m.segments[n - 1].bytes + (ids as u64 + 1) * 4 + 64;
    assert!(m.segments[n - 4].bytes + m.segments[n - 3].bytes > max);
    let b_store = store.clone();
    let racing = Racing::new(move || {
        let b = Writer::new(b_store, "lx", fixed_options());
        block_on(b.upsert(by_id(5001, "moved.md", long()))).unwrap();
    });
    let a = Writer::new(
        store.clone(),
        "lx",
        WriterOptions {
            committer: Some(racing),
            ..fixed_options()
        },
    );
    let c = block_on(a.compact_segments(Some(max))).unwrap();
    assert_eq!((c.merged, c.conflicts), (2, 1), "{c:?}");
    let mut reqs = reqs_json(&root().join("lexical.json"));
    for t in [
        "galaxy budget",
        "nebula quasar",
        "orbit",
        "comet review item3",
        "deploy",
    ] {
        reqs.push(serde_json::json!({"kind": "lexical", "text": t, "topK": 10}));
        reqs.push(serde_json::json!({"kind": "search", "text": t, "topK": 5, "docs": "text"}));
    }
    reqs.push(serde_json::json!({"kind": "get", "keys": ["notes/000.md", "notes/001.md", "notes/002.md", "notes/071.md", "notes/075.md", "notes/080.md", "notes/091.md", "guide.md#0", "guide.md#3", "handbook.md#1"], "text": true}));
    reqs.push(
        serde_json::json!({"kind": "get", "keys": ["shared.md", "moved.md", "x.md"], "text": true}),
    );
    for prefix in ["shared", "moved", "x."] {
        reqs.push(serde_json::json!({"kind": "listKeys", "prefix": prefix, "limit": 10}));
    }
    reqs.push(serde_json::json!({"kind": "listKeys", "prefix": "notes/0", "limit": 40, "after": "notes/060.md"}));
    reqs.push(serde_json::json!({"kind": "listKeys", "prefix": "guide.md#", "limit": 100}));
    reqs.push(serde_json::json!({"kind": "lexical", "text": "budget", "topK": 8, "filter": {"lang": "fr", "year": {"$gte": 2012}}}));
    (mem, reqs)
}

/// `sq4-continued`: the TypeScript `sq4` fixture (dense, compacted and split by the TypeScript SDK), then Rust
/// writes: keyed upserts with vectors and payloads (delta segments), a document without a vector, a dense-scoped
/// and a lexical-scoped upsert, deletes, and a segment compaction.
fn continue_sq4() -> (MemoryBlobStore, Vec<Value>) {
    const DIM: usize = 8;
    let (mem, store) = from_dir(&root().join("sq4"));
    let w = Writer::new(store.clone(), "sq", fixed_options());
    let put = |a: usize, b: usize| {
        block_on(
            w.upsert(UpsertInput {
                keys: Some((a..b).map(|i| format!("r/{i}")).collect()),
                vectors: Some(
                    (a..b)
                        .map(|i| {
                            if i % 9 == 4 {
                                None
                            } else {
                                Some(vector(i, DIM))
                            }
                        })
                        .collect(),
                ),
                texts: Some((a..b).map(|i| Some(text(i))).collect()),
                metas: Some((a..b).map(|i| Some(format!("rust {i}"))).collect()),
                attrs: Some(
                    (a..b)
                        .map(|i| json(&format!("{{\"tag\":{}}}", i % 16)))
                        .collect(),
                ),
                payloads: Some(
                    (a..b)
                        .map(|i| {
                            if i % 9 == 4 {
                                Vec::new()
                            } else {
                                format!("rp{i}").into_bytes()
                            }
                        })
                        .collect(),
                ),
                ..UpsertInput::default()
            }),
        )
        .unwrap();
    };
    put(0, 25);
    put(25, 40);
    block_on(w.upsert(UpsertInput {
        keys: Some(vec!["r/3".into(), "v/10".into()]),
        vectors: Some(vec![Some(vector(100, DIM)), Some(vector(101, DIM))]),
        scope: UpsertScope::Dense,
        ..UpsertInput::default()
    }))
    .unwrap();
    block_on(w.upsert(UpsertInput {
        keys: Some(vec!["r/5".into(), "v/11".into()]),
        texts: Some(vec![
            Some("renamed by rust nebula".into()),
            Some("renamed eleven nebula".into()),
        ]),
        metas: Some(vec![Some("r5b".into()), Some("v11b".into())]),
        scope: UpsertScope::Lexical,
        ..UpsertInput::default()
    }))
    .unwrap();
    block_on(w.delete_keys(&["r/7".into(), "v/12".into()])).unwrap();
    block_on(w.compact_segments(Some(6000))).unwrap();
    put(40, 46);
    let mut reqs = reqs_json(&root().join("sq4.json"));
    for i in [0usize, 3, 4, 5, 7, 13, 30, 45, 100] {
        reqs.push(serde_json::json!({"kind": "query", "vector": vector(i, DIM), "topK": 5, "nprobe": 3, "payload": true}));
    }
    reqs.push(serde_json::json!({"kind": "search", "text": "nebula", "vector": vector(5, DIM), "topK": 6, "docs": "text"}));
    reqs.push(serde_json::json!({"kind": "lexical", "text": "renamed nebula", "topK": 6}));
    reqs.push(serde_json::json!({"kind": "get", "keys": ["r/3", "r/4", "r/5", "r/7", "r/45", "v/10", "v/11", "v/12"], "text": false}));
    reqs.push(serde_json::json!({"kind": "listKeys", "prefix": "r/", "limit": 50}));
    (mem, reqs)
}

/// `sq4-routed`: `sq4` with a centroid tree and the compact routing tables, then a Rust backlog and the Rust
/// compactions of it: the cells split, so the means, the tree and each table are written again.
fn compact_routed() -> (MemoryBlobStore, Vec<Value>) {
    use thread_core::route::CentroidTree;
    use thread_core::routing::{encode_grouped, encode_rows, Elem, GroupedTable};
    const DIM: usize = 8;
    let (mem, store) = from_dir(&root().join("sq4"));
    let get = |k: &str| block_on(mem.get(k, None)).unwrap().unwrap();
    let mut m: Value = serde_json::from_slice(&get("idx/sq/manifest.12.json")).unwrap();
    let means: Vec<f32> = (get("idx/sq/fine.5.f32").chunks_exact(4))
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let k = means.len() / DIM;
    let tree = CentroidTree::build(&means, DIM, k, 2, 10, 7);
    let grouped = encode_grouped(&means, DIM, &tree, Elem::I8);
    let g = GroupedTable::parse(&grouped).unwrap();
    let tables = [
        ("idx/sq/tree.13.bin", tree.to_bytes()),
        ("idx/sq/fine.5.f16", encode_rows(&means, DIM, Elem::F16)),
        ("idx/sq/fine.5.i8", encode_rows(&means, DIM, Elem::I8)),
        ("idx/sq/fine.grouped.13.i8", grouped),
    ];
    let of = |i: usize| serde_json::json!({"key": tables[i].0, "bytes": tables[i].1.len()});
    m["rev"] = 13.into();
    m["parentRev"] = 12.into();
    m["change"] = serde_json::json!({"op": "publish"});
    m["tree"] = serde_json::json!({"key": tables[0].0, "groups": 2, "beam": 2, "iters": 10, "seed": 7, "bytes": tables[0].1.len()});
    m["routing"] = serde_json::json!({
        "fine": "idx/sq/fine.5.f32", "f16": of(1), "i8": of(2),
        "grouped": {"key": tables[3].0, "tree": tables[0].0, "elem": "i8", "groups": g.groups, "rows": g.n_rows,
            "dataOff": g.data_off, "rowBytes": g.row_bytes(), "bytes": tables[3].1.len()},
    });
    for (k, b) in &tables {
        mem.insert(*k, b.clone());
    }
    mem.insert("idx/sq/manifest.13.json", m.to_string().into_bytes());
    mem.insert("idx/current.json", br#"{"gen":"sq","rev":13}"#.to_vec());
    let w = Writer::new(store, "sq", fixed_options());
    for a in [0usize, 30, 60] {
        block_on(w.upsert(UpsertInput {
            keys: Some((a..a + 30).map(|i| format!("r/{i}")).collect()),
            vectors: Some((a..a + 30).map(|i| Some(vector(i, DIM))).collect()),
            texts: Some((a..a + 30).map(|i| Some(text(i))).collect()),
            payloads: Some((a..a + 30).map(|i| format!("rp{i}").into_bytes()).collect()),
            ..UpsertInput::default()
        }))
        .unwrap();
    }
    // This store has no compare-and-swap and no delete for a lock or a record.
    let force = CompactOptions {
        force: true,
        lock: Some(false),
        record: Some(false),
        ..CompactOptions::default()
    };
    while block_on(w.compact(&force)).unwrap().more {}
    let mut reqs = reqs_json(&root().join("sq4.json"));
    for i in [0usize, 7, 31, 59, 88] {
        reqs.push(serde_json::json!({"kind": "query", "vector": vector(i, DIM), "topK": 5, "nprobe": 3, "payload": true}));
    }
    (mem, reqs)
}

/// `lexical-derived`: a dense generation made from the TypeScript `lexical` fixture, which then gets vectors for the
/// documents that are there, new documents, a delete and a dense compaction.
fn derive_lexical() -> (MemoryBlobStore, Vec<Value>) {
    const DIM: usize = 8;
    let (mem, store) = from_dir(&root().join("lexical"));
    let o = DeriveOptions {
        generation: CreateGenerationOptions {
            gen: "dv".into(),
            dim: Some(DIM as u32),
            ..CreateGenerationOptions::default()
        },
        ..DeriveOptions::default()
    };
    let d = block_on(derive_generation(store.as_ref(), &o, &fixed_options())).unwrap();
    assert!(d.committed && d.objects > 2, "{d:?}");
    let w = Writer::new(store.clone(), "dv", fixed_options());
    let ix = open(store.clone());
    let have: Vec<usize> = (0..60)
        .filter(|i| resolves(&ix, &[&format!("notes/{i:03}.md")])[0].is_some())
        .collect();
    assert!(have.len() > 20);
    block_on(w.upsert(UpsertInput {
        keys: Some(have.iter().map(|i| format!("notes/{i:03}.md")).collect()),
        vectors: Some(have.iter().map(|&i| Some(vector(i, DIM))).collect()),
        scope: UpsertScope::Dense,
        ..UpsertInput::default()
    }))
    .unwrap();
    block_on(w.upsert(UpsertInput {
        keys: Some((60..75).map(|i| format!("notes/{i:03}.md")).collect()),
        vectors: Some((60..75).map(|i| Some(vector(i, DIM))).collect()),
        texts: Some((60..75).map(|i| Some(text(i))).collect()),
        ..UpsertInput::default()
    }))
    .unwrap();
    block_on(w.delete_keys(&[format!("notes/{:03}.md", have[3]), "notes/061.md".into()])).unwrap();
    let force = CompactOptions {
        force: true,
        lock: Some(false),
        record: Some(false),
        ..CompactOptions::default()
    };
    while block_on(w.compact(&force)).unwrap().more {}
    let mut reqs = reqs_json(&root().join("lexical.json"));
    for i in [have[0], have[3], have[7], 61, 70] {
        reqs.push(
            serde_json::json!({"kind": "query", "vector": vector(i, DIM), "topK": 5, "nprobe": 3}),
        );
        reqs.push(serde_json::json!({"kind": "search", "text": text(i), "vector": vector(i, DIM), "topK": 6, "docs": "text"}));
    }
    (mem, reqs)
}

/// `dense-rust`: a dense generation the Rust writer creates, with three cells from given means, an attribute schema
/// and a payload per vector, grown by upserts (deltas), a delete and a segment compaction.
fn dense_rust() -> (MemoryBlobStore, Vec<Value>) {
    const DIM: usize = 6;
    let (mem, store) = strict();
    let means: Vec<f32> = (0..3).flat_map(|c| unit(&vector(c * 2, DIM))).collect();
    block_on(create_generation(
        store.as_ref(),
        &CreateGenerationOptions {
            gen: "dr".into(),
            dim: Some(DIM as u32),
            means: Some(means),
            attrs: Some(json(
                r#"{"kind":{"values":["note","mail"]},"prio":{"bits":3}}"#,
            )),
            lex: Some(json(r#"{"text":true}"#)),
            defaults: Some(json(r#"{"nprobe":2}"#)),
            ..CreateGenerationOptions::default()
        },
        &fixed_options(),
    ))
    .unwrap();
    let w = Writer::new(store.clone(), "dr", fixed_options());
    let put = |a: usize, b: usize| {
        block_on(
            w.upsert(UpsertInput {
                keys: Some((a..b).map(|i| format!("d/{i:02}")).collect()),
                vectors: Some((a..b).map(|i| Some(vector(i, DIM))).collect()),
                texts: Some((a..b).map(|i| Some(text(i))).collect()),
                attrs: Some(
                    (a..b)
                        .map(|i| {
                            json(&format!(
                                "{{\"kind\":\"{}\",\"prio\":{}}}",
                                ["note", "mail"][i % 2],
                                i % 8
                            ))
                        })
                        .collect(),
                ),
                payloads: Some(
                    (a..b)
                        .map(|i| format!("payload {i}").into_bytes())
                        .collect(),
                ),
                ..UpsertInput::default()
            }),
        )
        .unwrap();
    };
    put(0, 20);
    put(20, 30);
    put(5, 8);
    block_on(w.delete_keys(&["d/09".into(), "d/21".into()])).unwrap();
    block_on(w.compact_segments(None)).unwrap();
    put(30, 34);
    let mut reqs = Vec::new();
    for i in [0usize, 5, 9, 12, 21, 33] {
        reqs.push(serde_json::json!({"kind": "query", "vector": vector(i, DIM), "topK": 6, "nprobe": 3, "payload": true}));
        reqs.push(serde_json::json!({"kind": "query", "vector": vector(i, DIM), "topK": 4, "nprobe": 1, "filter": {"kind": "mail"}}));
    }
    for t in ["galaxy", "budget review", "orbit item2"] {
        reqs.push(serde_json::json!({"kind": "lexical", "text": t, "topK": 6}));
        reqs.push(serde_json::json!({"kind": "search", "text": t, "vector": vector(3, DIM), "topK": 5, "docs": true}));
    }
    reqs.push(serde_json::json!({"kind": "search", "text": "comet", "vector": vector(14, DIM), "topK": 5, "filter": {"prio": {"$gte": 4}}, "docs": "text"}));
    reqs.push(serde_json::json!({"kind": "get", "keys": ["d/00", "d/05", "d/09", "d/21", "d/33", "d/99"], "text": true}));
    reqs.push(serde_json::json!({"kind": "listKeys", "prefix": "d/", "limit": 40}));
    (mem, reqs)
}

fn unit(v: &[f32]) -> Vec<f32> {
    let n = v
        .iter()
        .map(|x| f64::from(*x) * f64::from(*x))
        .sum::<f64>()
        .sqrt();
    v.iter().map(|x| (f64::from(*x) / n) as f32).collect()
}

fn reqs_json(path: &Path) -> Vec<Value> {
    let fx: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    fx["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["req"].clone())
        .collect()
}

fn objects(mem: &MemoryBlobStore) -> BTreeMap<String, Vec<u8>> {
    mem.keys()
        .into_iter()
        .map(|k| {
            let b = block_on(mem.get(&k, None)).unwrap().unwrap();
            (k, b)
        })
        .collect()
}

fn dir_objects(dir: &Path) -> BTreeMap<String, Vec<u8>> {
    let mem = to_memory(dir, "");
    objects(&mem)
}

type Build = fn() -> (MemoryBlobStore, Vec<Value>);

#[test]
fn rust_written_fixtures_are_what_the_writer_writes() {
    // A continued fixture holds only the objects the Rust writer added (and `idx/current.json`); the TypeScript
    // fixture it continues holds the others.
    let builds: [(&str, Option<&str>, Build); 5] = [
        ("lexical-continued", Some("lexical"), continue_lexical),
        ("sq4-continued", Some("sq4"), continue_sq4),
        ("sq4-routed", Some("sq4"), compact_routed),
        ("lexical-derived", Some("lexical"), derive_lexical),
        ("dense-rust", None, dense_rust),
    ];
    let mut failures = Vec::new();
    let mut total = 0;
    for (name, base, build) in builds {
        let (mem, reqs) = build();
        let base_objects = base
            .map(|b| dir_objects(&root().join(b)))
            .unwrap_or_default();
        let got: BTreeMap<String, Vec<u8>> = objects(&mem)
            .into_iter()
            .filter(|(k, b)| base_objects.get(k) != Some(b))
            .collect();
        let dir = rust_root().join(name);
        let ix = block_on(Index::open(Arc::new(mem.clone()), OpenOptions::default())).unwrap();
        if write_mode() {
            let _ = std::fs::remove_dir_all(&dir);
            for (k, b) in &got {
                let p = dir.join(k);
                std::fs::create_dir_all(p.parent().unwrap()).unwrap();
                std::fs::write(p, b).unwrap();
            }
            let reqs_ordered: Vec<JsonValue> = reqs
                .iter()
                .map(|r| JsonValue::parse(&r.to_string()).unwrap())
                .collect();
            let cases: Vec<Value> = reqs
                .iter()
                .zip(&reqs_ordered)
                .map(|(r, ro)| serde_json::json!({"req": r, "want": answer(&ix, ro)}))
                .collect();
            let fx =
                serde_json::json!({"name": name, "gen": ix.gen(), "rev": ix.rev(), "cases": cases});
            std::fs::write(
                rust_root().join(format!("{name}.json")),
                serde_json::to_string_pretty(&fx).unwrap() + "\n",
            )
            .unwrap();
        }
        // The committed objects are what the writer writes now, and it replaced none of the base but the pointer.
        for k in got.keys() {
            assert!(
                k == "idx/current.json" || !base_objects.contains_key(k),
                "{name}: {k} replaced"
            );
        }
        let want = dir_objects(&dir);
        let differ: Vec<&String> = want
            .keys()
            .chain(got.keys())
            .filter(|k| want.get(*k) != got.get(*k))
            .collect();
        assert!(
            differ.is_empty(),
            "{name}: objects differ from the committed fixture: {differ:?}"
        );
        // And the committed answers are this crate's.
        let text = std::fs::read_to_string(rust_root().join(format!("{name}.json"))).unwrap();
        let fx: Value = serde_json::from_str(&text).unwrap();
        let ordered = JsonValue::parse(&text).unwrap();
        assert_eq!(
            (fx["gen"].as_str().unwrap(), fx["rev"].as_u64().unwrap()),
            (ix.gen(), ix.rev())
        );
        let merged = to_memory(&dir, "");
        for (k, b) in &base_objects {
            if !want.contains_key(k) {
                merged.insert(k.clone(), b.clone());
            }
        }
        let dix = block_on(Index::open(Arc::new(merged), OpenOptions::default())).unwrap();
        total += check_cases(
            name,
            &dix,
            &reqs_of(ordered.get("cases").unwrap()),
            &wants_of(&fx["cases"]),
            &mut failures,
        );
    }
    eprintln!("rust fixtures: {total} requests, {} differ", failures.len());
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

// ---- review cases ----

#[test]
fn embedding_options_reject_nested_credentials_before_writing() {
    let (mem, store) = strict();
    let result = block_on(create_generation(
        store.as_ref(),
        &CreateGenerationOptions {
            gen: "e".into(),
            embedding: Some(json(
                r#"{"provider":"custom","model":"m","dim":4,"options":{"headers":[{"API_Key":"example"}]}}"#,
            )),
            ..CreateGenerationOptions::default()
        },
        &fixed_options(),
    ));
    assert!(matches!(result, Err(e) if e.message.contains("embedding.options")));
    assert!(mem.keys().is_empty());
}

/// The `embedding` blocks that the TypeScript and Python SDKs share: which are refused, and the fields kept.
#[test]
fn embedding_blocks_match_the_shared_fixture() {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../sdk/ts/test/fixtures/embedding.json");
    let fx = json(&std::fs::read_to_string(p).unwrap());
    let cases = fx.get("configs").and_then(JsonValue::as_array).unwrap();
    assert!(cases.len() > 10);
    for c in cases {
        let name = c.get("name").and_then(JsonValue::as_str).unwrap();
        let (_, store) = strict();
        let result = block_on(create_generation(
            store.as_ref(),
            &CreateGenerationOptions {
                gen: "e".into(),
                dim: c.get("dim").and_then(JsonValue::as_f64).map(|d| d as u32),
                embedding: c.get("config").cloned(),
                ..CreateGenerationOptions::default()
            },
            &fixed_options(),
        ));
        match c.get("resolved") {
            Some(want) => assert_eq!(
                result.unwrap().manifest.get("embedding").unwrap().to_json(),
                want.to_json(),
                "{name}"
            ),
            None => assert!(result.is_err(), "{name}"),
        }
    }
}

/// The embedding block keeps only its known top-level fields.
#[test]
fn an_embedding_block_drops_unknown_fields() {
    let (mem, store) = strict();
    let r = block_on(create_generation(
        store.as_ref(),
        &CreateGenerationOptions {
            gen: "e".into(),
            embedding: Some(json(
                r#"{"provider":"openai","model":"m","dim":4,"apiKey":"secret","docPrefix":"d: "}"#,
            )),
            ..CreateGenerationOptions::default()
        },
        &fixed_options(),
    ))
    .unwrap();
    assert_eq!(
        r.manifest.get("embedding").unwrap().to_json(),
        r#"{"provider":"openai","model":"m","dim":4,"docPrefix":"d: "}"#
    );
    for k in mem.keys() {
        let b = block_on(mem.get(&k, None)).unwrap().unwrap();
        assert!(!String::from_utf8_lossy(&b).contains("secret"), "{k}");
    }
}

/// The overrides of the query defaults and of the compaction policy merge as a JavaScript object spread does: a key
/// that is an array index comes first.
#[test]
fn overrides_keep_the_key_order_of_javascript() {
    let (_, store) = strict();
    let r = block_on(create_generation(
        store.as_ref(),
        &CreateGenerationOptions {
            gen: "o".into(),
            dim: Some(4),
            defaults: Some(json(r#"{"rerank":100,"7":{"b":1,"2":2}}"#)),
            compaction: Some(json(r#"{"maxDeltas":4,"10":true}"#)),
            ..CreateGenerationOptions::default()
        },
        &fixed_options(),
    ))
    .unwrap();
    assert_eq!(
        r.manifest.get("defaults").unwrap().to_json(),
        r#"{"7":{"2":2,"b":1},"nprobe":32,"rerank":100,"pc":0}"#
    );
    let compaction = r.manifest.get("compaction").unwrap().to_json();
    assert!(
        compaction.starts_with(r#"{"10":true,"maxDeltas":4,"#),
        "{compaction}"
    );
}

/// A generation's late creation step never moves `idx/current.json` back from a newer revision of it.
#[test]
fn a_late_creation_does_not_move_the_pointer_back() {
    struct LateCreate(Arc<Strict>);
    impl Committer for LateCreate {
        fn commit<'a>(
            &'a self,
            store: &'a dyn BlobStore,
            c: &'a Commit,
        ) -> BoxFuture<'a, thread_sdk::Result<CommitOutcome>> {
            Box::pin(async move {
                // The manifest goes in; another writer commits rev 1 before the pointer moves.
                store
                    .put(&c.manifest_key, &c.manifest, PutOptions::if_absent())
                    .await?;
                let b = Writer::new(self.0.clone(), &c.gen, fixed_options());
                b.upsert(keyed(&["k"], &["text"])).await?;
                let mut rest = c.clone();
                rest.manifest_key = format!("idx/{}/late.json", c.gen);
                StoreCommitter.commit(store, &rest).await
            })
        }
    }
    let (_, store) = strict();
    let r = block_on(create_lexical_generation(
        store.as_ref(),
        &CreateLexicalOptions {
            gen: "g".into(),
            ..CreateLexicalOptions::default()
        },
        &WriterOptions {
            committer: Some(Arc::new(LateCreate(store.clone()))),
            ..fixed_options()
        },
    ))
    .unwrap();
    assert!(!r.current_updated);
    let ix = open(store.clone());
    assert_eq!((ix.gen(), ix.rev()), ("g", 1));
    assert_eq!(resolves(&ix, &["k"]), [Some(0)]);
}

/// A first-layout format-1 generation (no `files`, no slabs table) stays readable after a write.
#[test]
fn a_creation_leaves_a_copy_of_one_later_revision_alone() {
    let (mem, store) = strict();
    lexical_gen(&store, "g");
    let w = Writer::new(store.clone(), "g", fixed_options());
    block_on(w.upsert(keyed(&["a"], &["alpha"]))).unwrap();
    // As a copy of rev 1 with its pointer: rev 0 is not there.
    let (copy, target) = strict();
    for key in mem.keys() {
        if key != "idx/g/manifest.json" {
            let b = block_on(mem.get(&key, None)).unwrap().unwrap();
            block_on(copy.put(&key, &b, PutOptions::default())).unwrap();
        }
    }
    let before = objects(&copy);
    let lexical = CreateLexicalOptions {
        gen: "g".into(),
        ..CreateLexicalOptions::default()
    };
    let dense = CreateGenerationOptions {
        gen: "g".into(),
        dim: Some(4),
        ..CreateGenerationOptions::default()
    };
    let opts = fixed_options();
    for e in [
        block_on(create_lexical_generation(target.as_ref(), &lexical, &opts)).unwrap_err(),
        block_on(create_generation(target.as_ref(), &dense, &opts)).unwrap_err(),
    ] {
        assert_eq!(e.status(), 409, "{e}");
    }
    assert_eq!(objects(&copy), before);
}

#[test]
fn a_write_keeps_the_first_layout_of_a_format_1_generation() {
    use thread_core::slab::SlabWriter;
    let (mem, store) = strict();
    let dim = 4;
    let mean = [0.5f32; 4];
    let f32s = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    mem.insert(
        "idx/old/manifest.json",
        r#"{"gen":"old","k1":1,"k2":1,"dim":4,"m":1,"vectors":0,"format":1}"#,
    );
    mem.insert("idx/old/coarse.f32", f32s(&mean));
    mem.insert("idx/old/fine.f32", f32s(&mean));
    mem.insert(
        "idx/old/slab/00000",
        SlabWriter::new(1, dim, 0, &mean).unwrap().finish(),
    );
    mem.insert("idx/current.json", r#"{"gen":"old"}"#);
    open(store.clone());
    let w = Writer::new(store.clone(), "old", fixed_options());
    block_on(w.delete_ids(&[1])).unwrap();
    let m = block_on(mem.get("idx/old/manifest.1.json", None))
        .unwrap()
        .unwrap();
    assert!(!String::from_utf8_lossy(&m).contains("\"files\""));
    let ix = open(store.clone());
    assert_eq!(ix.rev(), 1);
    // Its tombstone sets go without a slabs table: each slab is of rev 0.
    let c = block_on(w.compact_tombstone_sets()).unwrap();
    assert_eq!((c.rev, c.tomb_sets), (2, 0), "{c:?}");
    assert_eq!(open(store).rev(), 2);
}

/// A segment built under one tokenizer is built again when another writer changes the tokenizer first.
#[test]
fn an_upsert_rebuilds_its_segment_when_the_tokenizer_changed() {
    let (_, store) = strict();
    lexical_gen(&store, "g");
    let c_store = store.clone();
    let racing = Racing::new(move || {
        let c = Writer::new(c_store, "g", fixed_options());
        block_on(c.configure_lexical(&json(r#"{"text":true,"tokenizer":{"stopwords":null}}"#)))
            .unwrap();
    });
    let w = Writer::new(
        store.clone(),
        "g",
        WriterOptions {
            committer: Some(racing),
            ..fixed_options()
        },
    );
    let r = block_on(w.upsert(keyed(&["a"], &["the cat"]))).unwrap();
    assert_eq!(r.conflicts, 1);
    let ix = open(store);
    let hits = block_on(ix.lexical_search("the", 5, &LexSearchOptions::default())).unwrap();
    assert_eq!(
        hits.hits.len(),
        1,
        "\"the\" is a token under the new tokenizer"
    );
}

/// A tombstone object that is not a list of u32 ids stops a compaction.
#[test]
fn a_compaction_refuses_a_truncated_tombstone_set() {
    let (mem, store) = strict();
    lexical_gen(&store, "g");
    let w = Writer::new(store.clone(), "g", fixed_options());
    block_on(w.upsert(keyed(&["a", "b"], &["one", "two"]))).unwrap();
    let d = block_on(w.delete_keys(&["a".into()])).unwrap();
    mem.insert(d.key.clone(), vec![0u8; 3]);
    let e = block_on(w.compact_segments(None)).unwrap_err();
    assert!(e.message.contains("not a list of u32 ids"), "{e}");
    // A bounded merge does not apply a set newer than its run, but the revision lists it: it is checked too.
    let (mem, store) = strict();
    lexical_gen(&store, "g");
    let w = Writer::new(store.clone(), "g", fixed_options());
    block_on(w.upsert(keyed(&["a"], &["one"]))).unwrap();
    block_on(w.upsert(keyed(&["b"], &["two"]))).unwrap();
    let d = block_on(w.delete_keys(&["a".into()])).unwrap();
    mem.insert(d.key.clone(), vec![0u8; 3]);
    let e = block_on(w.compact_segments(Some(1 << 20))).unwrap_err();
    assert!(e.message.contains("not a list of u32 ids"), "{e}");
}

#[test]
fn a_bounded_retry_checks_a_new_set_even_when_it_reuses_the_merge() {
    let (mem, store) = strict();
    lexical_gen(&store, "g");
    let w = Writer::new(store.clone(), "g", fixed_options());
    block_on(w.upsert(keyed(&["a"], &["one"]))).unwrap();
    block_on(w.upsert(keyed(&["b"], &["two"]))).unwrap();
    let other = store.clone();
    let racing = Racing::new(move || {
        let d = Writer::new(other, "g", fixed_options());
        let r = block_on(d.delete_keys(&["a".into()])).unwrap();
        mem.insert(r.key, vec![0; 3]);
    });
    let c = Writer::new(
        store,
        "g",
        WriterOptions {
            committer: Some(racing),
            ..fixed_options()
        },
    );
    let e = block_on(c.compact_segments(Some(1 << 20))).unwrap_err();
    assert!(e.message.contains("not a list of u32 ids"), "{e}");
}

#[test]
fn the_vectors_since_a_revision_are_the_live_ones_of_its_later_deltas() {
    let (_, store) = strict();
    block_on(create_generation(
        store.as_ref(),
        &CreateGenerationOptions {
            gen: "g1".into(),
            dim: Some(8),
            lex: Some(json("{}")),
            ..CreateGenerationOptions::default()
        },
        &fixed_options(),
    ))
    .unwrap();
    let w = Writer::new(store.clone(), "g1", fixed_options());
    let put = |keys: &[&str], from: usize, dense: bool| {
        let texts: Vec<&str> = keys.to_vec();
        block_on(w.upsert(UpsertInput {
            vectors: dense.then(|| (0..keys.len()).map(|i| Some(vector(from + i, 8))).collect()),
            ..keyed(keys, &texts)
        }))
        .unwrap()
        .rev
    };
    let first = put(&["a", "b"], 0, true);
    let second = put(&["b", "c", "d"], 2, true);
    put(&["e"], 0, false);
    put(&["d"], 9, true);
    let ix = open(store);
    let ids = |keys: &[&str]| {
        let mut ids: Vec<u32> = resolves(&ix, keys).into_iter().flatten().collect();
        ids.sort_unstable();
        ids
    };
    let since = |rev: u64| {
        let mut ids = block_on(ix.vectors_since(rev)).unwrap();
        ids.sort_unstable();
        ids
    };
    assert_eq!(since(0), ids(&["a", "b", "c", "d"]), "`e` has no vector");
    assert_eq!(since(first), ids(&["b", "c", "d"]));
    assert_eq!(since(second), ids(&["d"]));
    assert_eq!(since(ix.rev()), [0u32; 0]);
}
