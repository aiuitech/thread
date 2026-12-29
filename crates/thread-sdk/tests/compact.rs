//! The dense compaction (`src/compact.rs`) against a model of the documents: whatever the budgets, wherever a call
//! stops, and with other writes between, the index answers for the documents that live. `tests/write_parity.rs` holds
//! the same compactions byte for byte against the TypeScript SDK.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use thread_sdk::{
    block_on, compact_lock_key, compaction_limits, compaction_status, create_generation,
    create_lexical_generation, BlobStore, BoxFuture, ByteRange, CompactOptions, CompactOutcome,
    CompactResult, CreateGenerationOptions, CreateLexicalOptions, ErrorKind, Index, JsonValue,
    ListKeysOptions, MemoryBlobStore, ObjectHead, OpenOptions, PutOptions, QueryOptions,
    StoreError, StoreResult, UpsertInput, UpsertScope, Writer, WriterOptions,
};

mod common;
use common::to_memory;

const DIM: usize = 8;

/// A store that never replaces an object, apart from the pointer, the lock and the record of the runs, and deletes
/// only the lock. After `left` more puts and deletes each one fails.
#[derive(Clone)]
struct Shop {
    mem: MemoryBlobStore,
    left: Arc<AtomicU64>,
}

impl Shop {
    fn new() -> Shop {
        Shop::over(MemoryBlobStore::new())
    }
    fn over(mem: MemoryBlobStore) -> Shop {
        Shop {
            mem,
            left: Arc::new(AtomicU64::new(u64::MAX)),
        }
    }
    fn stop_after(&self, n: u64) {
        self.left.store(n, Ordering::SeqCst);
    }
    fn take(&self, what: &str) -> StoreResult<()> {
        let f = |n: u64| {
            if n == u64::MAX {
                Some(n)
            } else {
                n.checked_sub(1)
            }
        };
        self.left
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, f)
            .map(|_| ())
            .map_err(|_| StoreError::Io(format!("stopped before {what}")))
    }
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
            self.take(key)?;
            let control = key == "idx/current.json" || key.contains("/compact.");
            if !opts.if_absent && !control {
                return Err(StoreError::Io(format!("{key} is create-only")));
            }
            self.mem.put(key, data, opts).await
        })
    }
    fn delete<'a>(&'a self, key: &'a str) -> BoxFuture<'a, StoreResult<()>> {
        Box::pin(async move {
            self.take(key)?;
            if !key.ends_with("/compact.lock") {
                return Err(StoreError::Io(format!("delete of {key}")));
            }
            self.mem.delete(key).await
        })
    }
}

fn json(s: &str) -> JsonValue {
    JsonValue::parse(s).unwrap()
}

fn options() -> WriterOptions {
    WriterOptions {
        clock: Some(Arc::new(|| "2026-01-01T00:00:00.000Z".to_string())),
        ..WriterOptions::default()
    }
}

struct Rand(u64);

impl Rand {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    /// A unit vector near one of six directions.
    fn vector(&mut self) -> Vec<f32> {
        let c = self.below(6);
        let v: Vec<f32> = (0..DIM)
            .map(|d| {
                (self.below(2001) as f32 / 1000.0 - 1.0) * 0.6 + if d == c { 1.5 } else { 0.0 }
            })
            .collect();
        let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        v.iter().map(|x| x / n).collect()
    }
}

/// The documents that must be found, and the writer.
struct Model {
    shop: Shop,
    w: Writer,
    docs: BTreeMap<String, Vec<f32>>,
    r: Rand,
}

impl Model {
    fn new(policy: &str, seed: u64) -> Model {
        let shop = Shop::new();
        block_on(create_generation(
            &shop,
            &CreateGenerationOptions {
                gen: "g".into(),
                dim: Some(DIM as u32),
                lex: Some(json("{}")),
                compaction: Some(json(policy)),
                ..CreateGenerationOptions::default()
            },
            &options(),
        ))
        .unwrap();
        Model {
            w: Writer::new(Arc::new(shop.clone()), "g", options()),
            shop,
            docs: BTreeMap::new(),
            r: Rand(seed | 1),
        }
    }

    fn put(&mut self, keys: &[usize]) {
        let keys: Vec<String> = keys.iter().map(|k| format!("k/{k}")).collect();
        let vs: Vec<Vec<f32>> = keys.iter().map(|_| self.r.vector()).collect();
        block_on(self.w.upsert(UpsertInput {
            keys: Some(keys.clone()),
            vectors: Some(vs.iter().cloned().map(Some).collect()),
            texts: Some(keys.iter().map(|k| Some(format!("text of {k}"))).collect()),
            ..UpsertInput::default()
        }))
        .unwrap();
        self.docs.extend(keys.into_iter().zip(vs));
    }

    /// A new vector for a key that lives, and nothing else of it.
    fn put_vector(&mut self) {
        let Some(k) = self.some_key() else { return };
        let v = self.r.vector();
        block_on(self.w.upsert(UpsertInput {
            keys: Some(vec![k.clone()]),
            vectors: Some(vec![Some(v.clone())]),
            scope: UpsertScope::Dense,
            ..UpsertInput::default()
        }))
        .unwrap();
        self.docs.insert(k, v);
    }

    fn some_key(&mut self) -> Option<String> {
        let n = self.docs.len();
        if n == 0 {
            return None;
        }
        let i = self.r.below(n);
        self.docs.keys().nth(i).cloned()
    }

    fn delete(&mut self) {
        let Some(k) = self.some_key() else { return };
        block_on(self.w.delete_keys(std::slice::from_ref(&k))).unwrap();
        self.docs.remove(&k);
    }

    fn compact(&self, o: &CompactOptions) -> CompactResult {
        block_on(self.w.compact(o)).unwrap()
    }

    /// Compactions until none is needed.
    fn compact_all(&self, o: &CompactOptions) -> Vec<CompactResult> {
        let mut all = Vec::new();
        loop {
            all.push(self.compact(o));
            if !all.last().unwrap().more {
                return all;
            }
            assert!(all.len() < 200, "no end: {:?}", all.last());
        }
    }

    fn open(&self) -> Index {
        block_on(Index::open(
            Arc::new(self.shop.mem.clone()),
            OpenOptions::default(),
        ))
        .unwrap()
    }

    /// Every live document has one vector, its own, and nothing else has one.
    fn check(&self, when: &str) {
        let ix = self.open();
        let listed = block_on(ix.list_keys(&ListKeysOptions {
            limit: Some(10_000),
            ..ListKeysOptions::default()
        }))
        .unwrap();
        let ids: HashMap<u32, String> = listed.entries.into_iter().map(|(k, id)| (id, k)).collect();
        let mut keys: Vec<&String> = ids.values().collect();
        keys.sort();
        assert_eq!(keys, self.docs.keys().collect::<Vec<_>>(), "{when}: keys");
        let every = QueryOptions {
            top_k: Some(1000),
            nprobe: Some(1 << 16),
            rerank: Some(1000),
            ..QueryOptions::default()
        };
        let mut found: Vec<&String> = Vec::new();
        let r = block_on(ix.query(&[0.5; DIM], &every)).unwrap();
        for h in &r.hits {
            let k = ids.get(&h.id);
            found.push(k.unwrap_or_else(|| panic!("{when}: hidden id {} has a vector", h.id)));
        }
        found.sort();
        assert_eq!(found, keys, "{when}: vectors");
        for (k, v) in &self.docs {
            // Its score is the best one, up to the error of the int8 codes in 8 dimensions.
            let r = block_on(ix.query(v, &every)).unwrap();
            let own = r.hits.iter().find(|h| ids[&h.id] == *k).unwrap();
            assert!(
                own.score > 0.985 && own.score > r.hits[0].score - 0.015,
                "{when}: {k} has another vector ({} of {})",
                own.score,
                r.hits[0].score
            );
        }
    }
}

const FORCE: CompactOptions = CompactOptions {
    force: true,
    max_bytes: None,
    cells_per_run: None,
    deadline_ms: None,
    concurrency: None,
    max_cell_entries: None,
    split_cells_per_run: None,
    purge: None,
    lock: None,
    owner: None,
    record: None,
    merge_tombstone_sets: None,
};

#[test]
fn a_backlog_folds_and_its_cells_split() {
    let mut m = Model::new(r#"{"maxDeltas":4,"maxCellEntries":40}"#, 5);
    for i in 0..6 {
        m.put(&(i * 50..(i + 1) * 50).collect::<Vec<_>>());
    }
    // Each upsert wrote a set that hides older copies on both sides; without the old segments the sets can go.
    block_on(m.w.compact_segments(None)).unwrap();
    let head = m.open();
    assert_eq!(
        compaction_status(head.manifest()).reasons,
        ["deltas 6 > 4"],
        "the policy asks for a compaction"
    );
    let all = m.compact_all(&FORCE);
    let last = all.last().unwrap();
    assert!(last.k > 6, "{last:?}");
    assert_eq!((last.remaining_deltas, last.tomb_sets), (0, 0));
    assert!(all.iter().all(|c| c.estimated_peak_bytes < 48 << 20));
    m.check("after the backlog");
    // Nothing is left to do.
    assert_eq!(m.compact(&FORCE).outcome, CompactOutcome::Noop);
    let quiet = m.compact(&CompactOptions::default());
    assert_eq!(quiet.outcome, CompactOutcome::Noop);
    assert!(block_on(m.shop.mem.head(&compact_lock_key("g")))
        .unwrap()
        .is_none());
}

/// Puts, puts again, new vectors and deletes in any order, with a bounded call between: with few cells, with little
/// memory, with no time.
#[test]
fn documents_stay_right_through_any_order_of_writes_and_bounded_calls() {
    let policy = r#"{"maxDeltas":3,"maxTombstones":40,"maxCellEntries":12}"#;
    let few_cells = CompactOptions {
        cells_per_run: Some(7),
        ..CompactOptions::default()
    };
    let no_time = CompactOptions {
        deadline_ms: Some(0),
        concurrency: Some(1),
        ..FORCE
    };
    let small = CompactOptions {
        max_bytes: Some((1 << 20) + 20_000),
        ..FORCE
    };
    let budgets = [few_cells, no_time, small, FORCE, CompactOptions::default()];
    let mut outcomes: BTreeMap<&str, usize> = BTreeMap::new();
    for seed in 0..12u64 {
        let mut m = Model::new(policy, seed * 7919 + 3);
        for step in 0..60 {
            match m.r.below(10) {
                0..=4 => {
                    let n = 1 + m.r.below(6);
                    let mut keys: Vec<usize> = (0..n).map(|_| m.r.below(90)).collect();
                    keys.sort_unstable();
                    keys.dedup();
                    m.put(&keys);
                }
                5..=6 => m.delete(),
                7 => m.put_vector(),
                _ => {
                    let o = &budgets[m.r.below(budgets.len())];
                    let c = m.compact(o);
                    *outcomes.entry(c.outcome.as_str()).or_default() += 1;
                    m.check(&format!("seed {seed} step {step} {o:?} {c:?}"));
                }
            }
        }
        m.compact_all(&FORCE);
        m.check(&format!("seed {seed} end"));
        let head = m.open();
        assert_eq!(head.manifest().deltas.len(), 0);
    }
    assert!(
        outcomes["committed"] > 20 && outcomes["partial"] > 5,
        "{outcomes:?}"
    );
}

/// A call that stops before any of its puts leaves a revision that answers, and the next call of the same owner does
/// the work: on the same base (the slabs that are there are taken) or after another write.
#[test]
fn a_call_that_stops_anywhere_is_done_again() {
    let mut m = Model::new(r#"{"maxDeltas":2,"maxCellEntries":20}"#, 11);
    for i in 0..4 {
        m.put(&(i * 15..(i + 1) * 15).collect::<Vec<_>>());
    }
    m.compact(&FORCE);
    m.put(&[3, 4, 70, 71]);
    m.delete();
    let start = m.shop.mem.clone();
    let objects = || -> Vec<(String, Vec<u8>)> {
        let get = |k: String| {
            let b = block_on(start.get(&k, None)).unwrap().unwrap();
            (k, b)
        };
        start.keys().into_iter().map(get).collect()
    };
    let objects = objects();
    let o = CompactOptions {
        owner: Some("this device".into()),
        ..FORCE
    };
    let mut stops = 0;
    for write_between in [false, true] {
        for at in 0.. {
            let mem = MemoryBlobStore::new();
            for (k, b) in &objects {
                mem.insert(k.clone(), b.clone());
            }
            let shop = Shop::over(mem);
            let mut m = Model {
                w: Writer::new(Arc::new(shop.clone()), "g", options()),
                shop,
                docs: m.docs.clone(),
                r: Rand(77),
            };
            m.shop.stop_after(at);
            let stopped = block_on(m.w.compact(&o)).is_err();
            let all_ran = m.shop.left.load(Ordering::SeqCst) > 0;
            let when = format!("stop at {at}, write between: {write_between}");
            m.shop.stop_after(u64::MAX);
            m.check(&when);
            if write_between {
                m.put(&[1, 80]);
            }
            let c = m.compact(&o);
            assert!(
                matches!(c.outcome, CompactOutcome::Committed | CompactOutcome::Noop),
                "{when}: {c:?}"
            );
            m.compact_all(&o);
            // Stopped between the manifest and the pointer, with nothing left to do: the next write moves the pointer.
            m.put(&[1]);
            m.compact_all(&o);
            m.check(&format!("{when}, done"));
            assert_eq!(m.open().manifest().deltas.len(), 0, "{when}");
            stops += u64::from(stopped);
            if all_ran {
                break;
            }
        }
    }
    assert!(stops > 15, "{stops} stops");
}

#[test]
fn a_lock_of_another_run_waits_and_an_old_one_is_taken() {
    let mut m = Model::new(r#"{"maxDeltas":1}"#, 21);
    m.put(&[1, 2]);
    m.put(&[3]);
    let key = compact_lock_key("g");
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64;
    let mem = m.shop.mem.clone();
    let lock = |owner: &str, ms: u64| {
        let body = format!(r#"{{"owner":"{owner}","ms":{ms},"at":"then"}}"#);
        mem.insert(key.clone(), body.into_bytes());
    };
    let mine = CompactOptions {
        owner: Some("me".into()),
        ..FORCE
    };
    lock("another", now);
    let c = m.compact(&mine);
    assert_eq!((c.outcome, c.more), (CompactOutcome::Locked, true));
    assert_eq!(
        c.note.as_deref(),
        Some("compact.lock held by another since then")
    );
    lock("me", now);
    let c = m.compact(&mine);
    assert_eq!(
        (c.outcome, c.stale_lock_taken),
        (CompactOutcome::Committed, true)
    );
    m.put(&[4]);
    lock("another", now - 11 * 60 * 1000);
    let c = m.compact(&mine);
    assert_eq!(
        (c.outcome, c.stale_lock_taken),
        (CompactOutcome::Committed, true)
    );
    assert!(
        block_on(m.shop.mem.head(&key)).unwrap().is_none(),
        "released"
    );
    m.check("after the locks");
}

/// Many small deletes and upserts: the sets that no delta, slab or segment tells apart become one set.
#[test]
fn tombstone_sets_go_or_merge() {
    let mut m = Model::new(r#"{"maxDeltas":1,"maxCellEntries":0}"#, 31);
    m.put(&(0..60).collect::<Vec<_>>());
    for _ in 0..30 {
        m.delete();
    }
    let sets = m.open().manifest().tombstones.len();
    assert!(sets >= 30, "{sets} sets");
    let c = m.compact(&FORCE);
    // The first segment is older than every set, so its side keeps them: as one set.
    assert_eq!(
        (c.outcome, c.tomb_sets),
        (CompactOutcome::Committed, 1),
        "{c:?}"
    );
    assert!(c.merged_tombstone_sets >= 30);
    m.check("merged");
    // With the segments compacted, nothing needs the set.
    block_on(m.w.compact_segments(None)).unwrap();
    m.compact_all(&FORCE);
    assert_eq!(m.open().manifest().tombstones.len(), 0);
    m.check("dropped");
}

/// The store of `Shop`; `then` runs once, before the first read of a slabs table.
struct Racing {
    shop: Shop,
    then: Mutex<Option<Box<dyn FnOnce() + Send>>>,
}

impl BlobStore for Racing {
    fn get<'a>(
        &'a self,
        key: &'a str,
        range: Option<ByteRange>,
    ) -> BoxFuture<'a, StoreResult<Option<Vec<u8>>>> {
        let then = self.then.lock().unwrap().take_if(|_| key.contains("slabs"));
        if let Some(f) = then {
            f();
        }
        self.shop.get(key, range)
    }
    fn head<'a>(&'a self, key: &'a str) -> BoxFuture<'a, StoreResult<Option<ObjectHead>>> {
        self.shop.head(key)
    }
    fn list<'a>(&'a self, prefix: &'a str) -> Option<BoxFuture<'a, StoreResult<Vec<String>>>> {
        self.shop.list(prefix)
    }
    fn put<'a>(
        &'a self,
        key: &'a str,
        data: &'a [u8],
        opts: PutOptions,
    ) -> BoxFuture<'a, StoreResult<Option<ObjectHead>>> {
        self.shop.put(key, data, opts)
    }
    fn delete<'a>(&'a self, key: &'a str) -> BoxFuture<'a, StoreResult<()>> {
        self.shop.delete(key)
    }
}

/// With nothing to do, the result tells of the revision that it names: here one that another writer committed after
/// the call began.
#[test]
fn a_call_with_no_sets_to_merge_counts_the_deltas_of_the_revision_it_names() {
    let m = Model::new("{}", 3);
    let shop = m.shop.clone();
    let racing = Racing {
        shop: m.shop.clone(),
        then: Mutex::new(Some(Box::new(move || {
            let w = Writer::new(Arc::new(shop), "g", options());
            block_on(w.upsert(UpsertInput {
                keys: Some(vec!["k/1".into()]),
                vectors: Some(vec![Some(Rand(9).vector())]),
                texts: Some(vec![Some("text".into())]),
                replace: Some(false),
                ..UpsertInput::default()
            }))
            .unwrap();
        }))),
    };
    let w = Writer::new(Arc::new(racing), "g", options());
    let c = block_on(w.compact_tombstone_sets()).unwrap();
    assert_eq!(
        (c.outcome, c.base_rev, c.rev, c.remaining_deltas),
        (CompactOutcome::Noop, Some(0), 1, 1),
        "{c:?}"
    );
}

/// A writer that stopped after its manifest and before the pointer: both calls work on that manifest, also when the
/// revision that the pointer names has nothing to do.
#[test]
fn a_call_after_a_stop_before_the_pointer_works_on_the_newest_manifest() {
    for tombs_only in [true, false] {
        let mut m = Model::new(r#"{"maxCellEntries":0}"#, 5);
        m.put(&(0..30).collect::<Vec<_>>());
        m.compact_all(&CompactOptions::default());
        m.put(&[40]);
        (0..7).for_each(|_| m.delete());
        let pointer = block_on(m.shop.get("idx/current.json", None)).unwrap();
        m.delete();
        let o = PutOptions::default();
        block_on(m.shop.put("idx/current.json", &pointer.unwrap(), o)).unwrap();
        let c = match tombs_only {
            true => block_on(m.w.compact_tombstone_sets()).unwrap(),
            false => m.compact(&CompactOptions {
                force: true,
                ..CompactOptions::default()
            }),
        };
        assert_eq!(c.conflicts, 0, "{tombs_only}");
        assert_eq!(c.outcome, CompactOutcome::Committed, "{tombs_only} {c:?}");
        assert_eq!(c.rev, c.base_rev.unwrap() + 1, "{tombs_only}");
        m.check("after the stop");
    }
}

/// The sets of a generation without vectors, and of a dense one without a compaction of its cells: they merge where
/// no segment, delta or slab lies between, and every document reads as before.
#[test]
fn tombstone_sets_merge_without_a_compaction_of_cells() {
    let mut m = Model::new(r#"{"maxCellEntries":0}"#, 61);
    m.put(&(0..60).collect::<Vec<_>>());
    for _ in 0..12 {
        m.delete();
    }
    m.put(&[100]);
    for _ in 0..12 {
        m.delete();
    }
    let c = block_on(m.w.compact_tombstone_sets()).unwrap();
    // The set of the first upsert goes with nothing before it; the two runs become two sets.
    assert_eq!(
        (c.outcome, c.merged_tombstone_sets),
        (CompactOutcome::Committed, 25),
        "{c:?}"
    );
    assert_eq!((c.tomb_sets, c.remaining_deltas), (2, 2));
    m.check("merged");
    let again = block_on(m.w.compact_tombstone_sets()).unwrap();
    assert_eq!((again.outcome, again.rev), (CompactOutcome::Noop, c.rev));

    let shop = Shop::new();
    let made = CreateLexicalOptions {
        gen: "lx".into(),
        lex: json("{}"),
        set_current: Some(true),
        notes: None,
    };
    block_on(create_lexical_generation(&shop, &made, &options())).unwrap();
    let w = Writer::new(Arc::new(shop.clone()), "lx", options());
    let put = |k: usize| {
        block_on(w.upsert(UpsertInput {
            keys: Some(vec![format!("k/{k}")]),
            texts: Some(vec![Some(format!("text {k}"))]),
            ..UpsertInput::default()
        }))
        .unwrap()
    };
    (0..12).for_each(|k| {
        put(k);
    });
    for k in 0..10 {
        block_on(w.delete_keys(&[format!("k/{k}")])).unwrap();
    }
    let c = block_on(w.compact_tombstone_sets()).unwrap();
    assert_eq!(c.outcome, CompactOutcome::Committed);
    let ix = block_on(Index::open(Arc::new(shop), OpenOptions::default())).unwrap();
    assert!(
        ix.manifest().tombstones.len() <= 12,
        "{}",
        ix.manifest().tombstones.len()
    );
    let live = block_on(ix.list_keys(&ListKeysOptions::default()))
        .unwrap()
        .entries;
    assert_eq!(
        live.iter().map(|(k, _)| k.as_str()).collect::<Vec<_>>(),
        ["k/10", "k/11"]
    );
}

/// A slab with other bytes at a key that this call would write is never replaced: the call says so, and the next one
/// after a revision writes other keys.
#[test]
fn a_slab_of_a_stopped_call_with_other_bytes_waits_for_the_next_revision() {
    let mut m = Model::new(r#"{"maxDeltas":1}"#, 41);
    m.put(&[1, 2]);
    m.put(&[3]);
    m.shop
        .mem
        .insert("idx/g/slab/00000.3", b"other bytes".to_vec());
    let c = m.compact(&FORCE);
    assert_eq!(
        (c.outcome, c.more),
        (CompactOutcome::Conflict, true),
        "{c:?}"
    );
    m.check("after the conflict");
    m.put(&[4]);
    assert_eq!(m.compact(&FORCE).outcome, CompactOutcome::Committed);
    m.check("after the next revision");
}

#[test]
fn a_budget_that_can_never_do_it_is_an_error() {
    let mut m = Model::new(r#"{"maxDeltas":1,"maxCellEntries":0}"#, 51);
    m.put(&(0..80).collect::<Vec<_>>());
    m.put(&[90]);
    let small = CompactOptions {
        max_bytes: Some((1 << 20) + 3_000),
        ..FORCE
    };
    let e = block_on(m.w.compact(&small)).unwrap_err();
    assert_eq!(e.kind, ErrorKind::Invalid);
    assert!(e.message.contains("raise maxBytes"), "{e}");
    let head = m.open();
    assert_eq!(compaction_limits(head.manifest(), None).split_entries, 0);
    m.check("after the error");
    assert_eq!(m.compact(&FORCE).outcome, CompactOutcome::Committed);
    m.check("after the compaction");
}

/// `hybrid` of the TypeScript fixtures at its revision 11, a format-3 generation with a codebook: the compaction to
/// revision 12 folds five deltas and splits each of the eight cells, with the bytes of the TypeScript SDK.
#[test]
fn a_compaction_of_a_generation_with_a_codebook_has_the_typescript_bytes() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../sdk/ts/test/fixtures/read/hybrid");
    let want = to_memory(&dir, "");
    let shop = Shop::new();
    let later = |k: &str| {
        // `name.{rev}.ext` and `slab/{cell}.{rev}` of a revision after 11.
        let name = k.rsplit('/').next().unwrap();
        let rev = name.split('.').nth(1).and_then(|r| r.parse::<u64>().ok());
        rev.is_some_and(|r| r > 11)
    };
    for k in want.keys().into_iter().filter(|k| !later(k)) {
        let b = block_on(want.get(&k, None)).unwrap().unwrap();
        shop.mem.insert(k, b);
    }
    let pointer = br#"{"gen":"hy","rev":11}"#.to_vec();
    shop.mem.insert("idx/current.json", pointer);
    let w = Writer::new(Arc::new(shop.clone()), "hy", options());
    let c = block_on(w.compact(&CompactOptions {
        max_cell_entries: Some(50),
        record: Some(false),
        ..FORCE
    }))
    .unwrap();
    assert_eq!((c.rev, c.folded, c.splits.len()), (12, 5, 8), "{c:?}");
    let mut same = 0;
    for k in shop.mem.keys().into_iter().filter(|k| later(k)) {
        let got = block_on(shop.mem.get(&k, None)).unwrap();
        assert!(got == block_on(want.get(&k, None)).unwrap(), "{k} differs");
        same += 1;
    }
    // 16 slabs, their table, the means, the manifest.
    assert_eq!(same, 19);
}
