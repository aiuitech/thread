//! A dense generation made from a keyword-only one (`src/derive.rs`): the documents answer as before, whatever wrote
//! them, wherever a call stops, and with other writes between two calls. `lexical-derived` of `tests/write_proofs.rs`
//! is one that the TypeScript SDK reads.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use thread_sdk::{
    block_on, create_lexical_generation, derive_generation, read_current, BlobStore, BoxFuture,
    ByteRange, Commit, CommitOutcome, Committer, CompactOptions, CreateGenerationOptions,
    CreateLexicalOptions, DeriveOptions, DeriveResult, ErrorKind, Index, JsonValue,
    ListKeysOptions, MemoryBlobStore, ObjectHead, OpenOptions, PutOptions, QueryOptions,
    SearchRequest, StoreCommitter, StoreError, StoreResult, UpsertInput, UpsertScope, Writer,
    WriterOptions,
};

const DIM: usize = 8;

/// A store that creates and never replaces, apart from a compare-and-swap of the pointer. After `left` more puts each
/// one fails.
#[derive(Clone)]
struct Shop {
    mem: MemoryBlobStore,
    left: Arc<AtomicU64>,
    /// The requests for the size of an object, without the pointer.
    heads: Arc<AtomicU64>,
}

impl BlobStore for Shop {
    fn get<'a>(
        &'a self,
        key: &'a str,
        range: Option<ByteRange>,
    ) -> BoxFuture<'a, StoreResult<Option<Vec<u8>>>> {
        self.mem.get(key, range)
    }
    fn head<'a>(&'a self, key: &'a str) -> BoxFuture<'a, StoreResult<Option<ObjectHead>>> {
        self.heads
            .fetch_add(u64::from(key != "idx/current.json"), Ordering::SeqCst);
        self.mem.head(key)
    }
    fn list<'a>(&'a self, prefix: &'a str) -> Option<BoxFuture<'a, StoreResult<Vec<String>>>> {
        self.mem.list(prefix)
    }
    fn put<'a>(
        &'a self,
        key: &'a str,
        data: &'a [u8],
        opts: PutOptions,
    ) -> BoxFuture<'a, StoreResult<Option<ObjectHead>>> {
        Box::pin(async move {
            if self.left.load(Ordering::SeqCst) == 0 {
                return Err(StoreError::Io(format!("stopped before {key}")));
            }
            self.left.fetch_sub(1, Ordering::SeqCst);
            if !opts.if_absent && !(key == "idx/current.json" && opts.if_match.is_some()) {
                return Err(StoreError::Io(format!("{key} is replaced")));
            }
            self.mem.put(key, data, opts).await
        })
    }
    fn delete<'a>(&'a self, key: &'a str) -> BoxFuture<'a, StoreResult<()>> {
        Box::pin(async move { Err(StoreError::Io(format!("delete of {key}"))) })
    }
}

fn vector(i: usize) -> Vec<f32> {
    let v: Vec<f32> = (0..DIM)
        .map(|d| (((i * 31 + d * 17) % 23) as f32 - 11.0) / 9.0 + f32::from(d == i % DIM) * 2.0)
        .collect();
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    v.iter().map(|x| x / n).collect()
}

struct Rig {
    shop: Shop,
    /// The text of each live key.
    docs: BTreeMap<String, String>,
}

impl Rig {
    /// A keyword-only generation with replaced, deleted and merged documents.
    fn new() -> Rig {
        let shop = Shop {
            mem: MemoryBlobStore::new(),
            left: Arc::new(AtomicU64::new(u64::MAX)),
            heads: Arc::default(),
        };
        let c = CreateLexicalOptions {
            gen: "g1".into(),
            lex: JsonValue::parse(r#"{"docs":true,"text":true}"#).unwrap(),
            set_current: None,
            notes: None,
        };
        block_on(create_lexical_generation(
            &shop,
            &c,
            &WriterOptions::default(),
        ))
        .unwrap();
        let mut r = Rig {
            shop,
            docs: BTreeMap::new(),
        };
        r.put(0..30, "first");
        r.put(10..20, "second");
        r.delete(&[3, 12]);
        block_on(r.writer("g1").compact_segments(None)).unwrap();
        r.put(18..40, "third");
        r.delete(&[4, 19, 39]);
        r
    }

    fn writer(&self, gen: &str) -> Writer {
        Writer::new(Arc::new(self.shop.clone()), gen, WriterOptions::default())
    }

    fn put(&mut self, n: std::ops::Range<usize>, word: &str) {
        self.put_in("g1", n, word);
    }

    fn put_in(&mut self, gen: &str, n: std::ops::Range<usize>, word: &str) {
        let docs: Vec<(String, String)> = n
            .map(|i| (format!("k/{i:02}"), format!("{word} text number{i}")))
            .collect();
        block_on(self.writer(gen).upsert(UpsertInput {
            keys: Some(docs.iter().map(|d| d.0.clone()).collect()),
            texts: Some(docs.iter().map(|d| Some(d.1.clone())).collect()),
            metas: Some(docs.iter().map(|d| Some(format!("meta {}", d.1))).collect()),
            ..UpsertInput::default()
        }))
        .unwrap();
        self.docs.extend(docs);
    }

    fn delete(&mut self, n: &[usize]) {
        let keys: Vec<String> = n.iter().map(|i| format!("k/{i:02}")).collect();
        block_on(self.writer("g1").delete_keys(&keys)).unwrap();
        self.docs.retain(|k, _| !keys.contains(k));
    }

    fn derive(&self, o: WriterOptions) -> thread_sdk::Result<DeriveResult> {
        block_on(derive_generation(&self.shop, &options(None), &o))
    }

    fn open(&self) -> Index {
        block_on(Index::open(
            Arc::new(self.shop.mem.clone()),
            OpenOptions::default(),
        ))
        .unwrap()
    }

    /// The current generation is `gen` and answers for the live documents.
    fn check(&self, gen: &str, when: &str) {
        let ix = self.open();
        assert_eq!(ix.gen(), gen, "{when}");
        let all = ListKeysOptions {
            limit: Some(1000),
            ..ListKeysOptions::default()
        };
        let keys: Vec<String> = block_on(ix.list_keys(&all))
            .unwrap()
            .entries
            .into_iter()
            .map(|e| e.0)
            .collect();
        assert_eq!(
            keys,
            self.docs.keys().cloned().collect::<Vec<_>>(),
            "{when}"
        );
        for (k, r) in block_on(ix.get(&keys, true)).unwrap() {
            assert_eq!(r.text.as_ref(), Some(&self.docs[&k]), "{when}: {k}");
            assert_eq!(r.meta, format!("meta {}", self.docs[&k]), "{when}: {k}");
        }
        for (word, n) in ["first", "second", "third", "late"].map(|w| {
            let n = self.docs.values().filter(|t| t.starts_with(w)).count();
            (w, n)
        }) {
            let q = SearchRequest {
                text: Some(word.into()),
                top_k: Some(100),
                ..SearchRequest::default()
            };
            assert_eq!(
                block_on(ix.search(&q)).unwrap().hits.len(),
                n,
                "{when}: {word}"
            );
        }
    }
}

fn options(deadline: Option<Instant>) -> DeriveOptions {
    DeriveOptions {
        generation: CreateGenerationOptions {
            gen: "d".into(),
            dim: Some(DIM as u32),
            compaction: Some(JsonValue::parse(r#"{"maxDeltas":2,"maxCellEntries":12}"#).unwrap()),
            ..CreateGenerationOptions::default()
        },
        deadline,
    }
}

#[test]
fn the_documents_stay_and_their_vectors_come_later() {
    let mut r = Rig::new();
    let before = r.open();
    let d = r.derive(WriterOptions::default()).unwrap();
    assert!(
        d.committed && d.done == d.objects && d.copied_bytes > 0,
        "{d:?}"
    );
    assert_eq!(
        (d.from.clone(), d.rev),
        (("g1".into(), before.rev()), before.rev() + 1)
    );
    r.check("d", "after the switch");
    // Every document keeps its id.
    let keys: Vec<String> = r.docs.keys().cloned().collect();
    let ids = block_on(r.open().resolve_keys(&keys)).unwrap();
    assert_eq!(ids, block_on(before.resolve_keys(&keys)).unwrap());
    // A reader of the old generation goes on, and moves to the new one.
    assert_eq!(block_on(before.get(&keys, true)).unwrap().len(), keys.len());
    let moved = block_on(before.refresh())
        .unwrap()
        .expect("the pointer moved");
    assert!(moved.gen() == "d" && moved.has_dense());

    // Vectors for the documents that are there, in deltas that a compaction folds, with other writes between.
    let w = r.writer("d");
    for (i, some) in keys.chunks(9).enumerate() {
        block_on(w.upsert(UpsertInput {
            keys: Some(some.to_vec()),
            vectors: Some(some.iter().map(|k| Some(vector(number(k)))).collect()),
            scope: UpsertScope::Dense,
            ..UpsertInput::default()
        }))
        .unwrap();
        r.put_in("d", 50 + i..51 + i, "late");
        block_on(w.compact(&CompactOptions {
            lock: Some(false),
            record: Some(false),
            ..CompactOptions::default()
        }))
        .unwrap();
    }
    r.check("d", "with vectors");
    let ix = r.open();
    assert!(ix.manifest().k2 > 1, "its cells split");
    let q = QueryOptions {
        top_k: Some(3),
        nprobe: Some(1000),
        ..QueryOptions::default()
    };
    for k in &keys {
        let hits = block_on(ix.query(&vector(number(k)), &q)).unwrap().hits;
        // Two documents can have one vector.
        let same: Vec<u32> = (keys
            .iter()
            .filter(|o| vector(number(o)) == vector(number(k))))
        .map(|o| ids[o])
        .collect();
        assert!(same.contains(&hits[0].id), "{k}");
    }
    // The old sets go once the old segments are merged: no first cell keeps them.
    block_on(w.compact_segments(None)).unwrap();
    let left = block_on(w.compact_tombstone_sets()).unwrap().tomb_sets;
    assert!(left <= 4, "{left}");
}

fn number(key: &str) -> usize {
    key[2..].parse().unwrap()
}

#[test]
fn a_stop_at_any_put_leaves_the_old_generation_and_the_next_call_goes_on() {
    let mut least = u64::MAX;
    for stop in 0.. {
        let mut r = Rig::new();
        r.shop.left.store(stop, Ordering::SeqCst);
        let e = r.derive(WriterOptions::default());
        r.shop.left.store(u64::MAX, Ordering::SeqCst);
        if e.is_ok() {
            assert!(stop >= 10 && least == 0, "{stop}, {least}");
            return;
        }
        r.check("g1", &format!("stopped at {stop}"));
        // Every second time the old generation grows before the next call.
        if stop % 2 == 1 {
            r.put(41..44, "late");
            r.delete(&[41, 20]);
        }
        let d = r.derive(WriterOptions::default()).unwrap();
        assert!(d.committed, "{d:?}");
        r.check("d", &format!("after the stop at {stop}"));
        // What the stopped call copied is not read again.
        if stop % 2 == 0 {
            assert!(d.copied_bytes <= least, "{stop}: {d:?}");
            least = d.copied_bytes;
        }
    }
}

#[test]
fn a_call_with_no_time_copies_a_part_and_a_write_between_two_calls_is_kept() {
    let mut r = Rig::new();
    // More objects than one group takes.
    for i in 0..12 {
        r.put(i..i + 1, "third");
    }
    let o = options(Some(Instant::now()));
    let first = block_on(derive_generation(&r.shop, &o, &WriterOptions::default())).unwrap();
    assert!(
        !first.committed && first.done > 0 && first.done < first.objects,
        "{first:?}"
    );
    r.check("g1", "in the middle");
    r.put(60..62, "late");
    let mut calls = 0;
    loop {
        calls += 1;
        let o = options(Some(Instant::now()));
        let d = block_on(derive_generation(&r.shop, &o, &WriterOptions::default())).unwrap();
        if d.committed {
            assert_eq!(d.from.1, r.open().rev() - 1);
            break;
        }
        assert!(calls < 20, "{d:?}");
    }
    assert!(calls > 1);
    r.check("d", "at the end");
}

/// Each call asked for the size of every object, also of those that it had asked for in the call before: 100 calls for
/// 100 large objects made 4,950 such requests. Now a call that stops before the commit makes none.
#[test]
fn the_sizes_of_the_copies_are_read_once_however_many_calls_made_them() {
    let mut r = Rig::new();
    for i in 0..40 {
        r.put(i..i + 1, "third");
    }
    let heads = || r.shop.heads.load(Ordering::SeqCst);
    let start = heads();
    let mut calls = 0;
    let objects = loop {
        calls += 1;
        let o = options(Some(Instant::now()));
        let d = block_on(derive_generation(&r.shop, &o, &WriterOptions::default())).unwrap();
        if d.committed {
            break d.objects as u64;
        }
        assert_eq!(heads(), start, "call {calls}");
    };
    assert!(calls > 4, "{calls} calls");
    let read = heads() - start;
    assert!(read > 0 && read < objects, "{read} for {objects} objects");
    r.check("d", "at the end");
}

/// A copy of another size is not taken for the object: the call ends before the commit.
#[test]
fn a_copy_that_is_not_whole_stops_the_switch() {
    let mut r = Rig::new();
    for i in 0..12 {
        r.put(i..i + 1, "third");
    }
    let o = options(Some(Instant::now()));
    let first = block_on(derive_generation(&r.shop, &o, &WriterOptions::default())).unwrap();
    assert!(!first.committed);
    let copies = block_on(r.shop.mem.list("idx/d/seg/").unwrap()).unwrap();
    let half = block_on(r.shop.mem.get(&copies[0], None)).unwrap().unwrap();
    r.shop
        .mem
        .insert(copies[0].clone(), half[..half.len() / 2].to_vec());
    let e = r.derive(WriterOptions::default()).unwrap_err();
    assert_eq!(e.kind, ErrorKind::Conflict, "{e}");
    r.check("g1", "after the refusal");
}

/// Runs `before` in the first commit it gets, then commits as usual.
struct Late(Mutex<Option<Box<dyn FnOnce() + Send>>>);

impl Committer for Late {
    fn commit<'a>(
        &'a self,
        store: &'a dyn BlobStore,
        c: &'a Commit,
    ) -> BoxFuture<'a, thread_sdk::Result<CommitOutcome>> {
        Box::pin(async move {
            if let Some(f) = self.0.lock().unwrap().take() {
                f();
            }
            StoreCommitter.commit(store, c).await
        })
    }
}

#[test]
fn a_write_at_the_moment_of_the_switch_is_not_lost() {
    let mut r = Rig::new();
    let w = r.writer("g1");
    let late = Late(Mutex::new(Some(Box::new(move || {
        block_on(w.upsert(UpsertInput {
            keys: Some(vec!["k/70".into()]),
            texts: Some(vec![Some("late text number70".into())]),
            metas: Some(vec![Some("meta late text number70".into())]),
            ..UpsertInput::default()
        }))
        .unwrap();
    }))));
    let d = r
        .derive(WriterOptions {
            committer: Some(Arc::new(late)),
            ..WriterOptions::default()
        })
        .unwrap();
    assert!(d.committed);
    r.docs.insert("k/70".into(), "late text number70".into());
    r.check("d", "after a race");
}

#[test]
fn only_a_keyword_only_generation_is_taken() {
    let r = Rig::new();
    r.derive(WriterOptions::default()).unwrap();
    // It is the current one now.
    assert_eq!(
        r.derive(WriterOptions::default()).unwrap_err().kind,
        ErrorKind::Conflict
    );
    let mut o = options(None);
    o.generation.gen = "e".into();
    let e = block_on(derive_generation(&r.shop, &o, &WriterOptions::default())).unwrap_err();
    assert_eq!(e.kind, ErrorKind::Invalid, "{e}");
    assert_eq!(block_on(read_current(&r.shop)).unwrap().unwrap().gen, "d");
}

/// A call that stopped left copies, and then another keyword generation became the current one. Its objects have the
/// same names, and can have the same sizes. The next call takes none of the copies of the first source.
#[test]
fn a_call_after_the_source_changed_takes_nothing_of_the_first_source() {
    let mut r = Rig::new();
    for i in 0..12 {
        r.put(i..i + 1, "third");
    }
    let mut last = 0;
    loop {
        let o = options(Some(Instant::now()));
        let d = block_on(derive_generation(&r.shop, &o, &WriterOptions::default())).unwrap();
        assert!(!d.committed && d.done > last, "{d:?}");
        last = d.done;
        // One group is left.
        if d.objects - d.done <= 8 {
            break;
        }
    }
    let c = CreateLexicalOptions {
        gen: "g2".into(),
        lex: JsonValue::parse(r#"{"docs":true,"text":true}"#).unwrap(),
        set_current: None,
        notes: None,
    };
    block_on(create_lexical_generation(
        &r.shop,
        &c,
        &WriterOptions::default(),
    ))
    .unwrap();
    r.docs.clear();
    for i in 0..20 {
        r.put_in("g2", i..i + 1, "second");
    }
    for i in 0..5 {
        r.put_in("g2", i..i + 1, "late");
    }
    r.check("g2", "the second source");
    let d = r.derive(WriterOptions::default()).unwrap();
    assert_eq!((d.committed, d.from.0.as_str()), (true, "g2"), "{d:?}");
    r.check("d", "after the source changed");
}
