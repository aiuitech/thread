//! What a search of the Rust SDK reads and computes on an index with updates (`cargo bench -p thread-sdk`).
//!
//! The indexes are synthetic and the store is in memory, so the times are CPU time of this crate and the core, and
//! the reads are exact and equal in each run. The lines to compare before and after a change:
//!
//! - `filtered/*`: a keyword search with the filter `{"deleted": false}` over a large base segment and segments of
//!   later upserts, cold (segments open, nothing read) and warm.
//! - `tombstones/*`: dense and keyword queries on a revision with many tombstone sets, on a new snapshot and on one
//!   that answered before.
//!
//! `THREAD_BENCH_DOCS` (default 20000) and `THREAD_BENCH_TOMBS` (default 100000) change the sizes. An argument
//! keeps the lines whose name contains it.

use std::collections::BTreeMap;
use std::hint::black_box;
use std::sync::Arc;
use std::time::{Duration, Instant};

use thread_sdk::{
    block_on, create_generation, create_lexical_generation, CountingBlobStore,
    CreateGenerationOptions, CreateLexicalOptions, DocsOption, Index, JsonValue, LexSearchOptions,
    ListKeysOptions, MemoryBlobStore, OpenOptions, QueryOptions, SearchRequest, UpsertInput,
    Writer, WriterOptions,
};

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn json(s: &str) -> JsonValue {
    JsonValue::parse(s).unwrap()
}

/// A small generator of pseudo-random numbers, the same in each run.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// About 60 words, the common ones often, and one of 500 words that only the documents of this `write` have.
fn text(r: &mut Rng, write: &str) -> String {
    let mut words = vec![format!("{write}{}", r.below(500))];
    words.extend((0..60).map(|_| format!("word{}", (r.unit().powi(3) * 8000.0) as usize)));
    words.join(" ")
}

fn vector(r: &mut Rng, dim: usize) -> Vec<f32> {
    (0..dim).map(|_| r.unit() as f32 - 0.5).collect()
}

/// Documents `ids`; one in `live_every` is live and the others are deleted (1 = all are live).
fn docs(
    r: &mut Rng,
    write: &str,
    ids: impl Iterator<Item = usize>,
    live_every: usize,
) -> UpsertInput {
    let ids: Vec<usize> = ids.collect();
    UpsertInput {
        keys: Some(ids.iter().map(|i| format!("doc/{i:07}")).collect()),
        texts: Some(ids.iter().map(|_| Some(text(r, write))).collect()),
        metas: Some(
            ids.iter()
                .map(|i| Some(format!("{{\"address\":\"/notes/{i}.md\"}}")))
                .collect(),
        ),
        attrs: Some(
            ids.iter()
                .map(|i| json(&format!("{{\"deleted\":{}}}", i % live_every != 0)))
                .collect(),
        ),
        ..UpsertInput::default()
    }
}

const ATTRS: &str = r#"{"deleted":"bool"}"#;

/// A base segment of `base` documents, then upserts of `size` documents, half of them new copies of older ones.
fn lexical_index(
    base: usize,
    upserts: usize,
    size: usize,
    live_every: usize,
    dead_sets: (usize, usize),
) -> MemoryBlobStore {
    let mem = MemoryBlobStore::new();
    let store = Arc::new(mem.clone());
    block_on(create_lexical_generation(
        store.as_ref(),
        &CreateLexicalOptions {
            gen: "g".into(),
            lex: json(r#"{"docs":true,"text":true}"#),
            ..CreateLexicalOptions::default()
        },
        &WriterOptions::default(),
    ))
    .unwrap();
    let w = Writer::new(store, "g", WriterOptions::default());
    block_on(w.configure_attrs(&json(ATTRS))).unwrap();
    let mut r = Rng(42);
    let mut at = 0;
    while at < base {
        let to = base.min(at + 2000);
        block_on(w.upsert(docs(&mut r, "base", at..to, live_every))).unwrap();
        at = to;
    }
    block_on(w.compact_segments(None)).unwrap();
    let mut next = base;
    for u in 0..upserts {
        let old = (0..size / 2).map(|i| (u * 7919 + i * 13) % base);
        let mut ids: Vec<usize> = old.collect();
        ids.sort_unstable();
        ids.dedup();
        ids.extend(next..next + size / 2);
        next += size / 2;
        block_on(w.upsert(docs(
            &mut r,
            &format!("write{u}x"),
            ids.into_iter(),
            live_every,
        )))
        .unwrap();
    }
    tombstones(&w, &mut r, dead_sets);
    mem
}

/// `sets` tombstone sets with `ids` ids in all, far above the ids in use.
fn tombstones(w: &Writer, r: &mut Rng, (sets, ids): (usize, usize)) {
    for _ in 0..sets {
        let dead: Vec<u32> = (0..ids / sets)
            .map(|_| 1_000_000 + r.below(8 * ids) as u32)
            .collect();
        block_on(w.delete_ids(&dead)).unwrap();
    }
}

const DIM: usize = 64;

/// 256 cells, 8 delta segments, tombstone sets between them.
fn dense_index((sets, ids): (usize, usize)) -> MemoryBlobStore {
    let mem = MemoryBlobStore::new();
    let store = Arc::new(mem.clone());
    let mut r = Rng(7);
    let means: Vec<f32> = (0..256)
        .flat_map(|_| {
            let v = vector(&mut r, DIM);
            let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            v.into_iter().map(move |x| x / n)
        })
        .collect();
    block_on(create_generation(
        store.as_ref(),
        &CreateGenerationOptions {
            gen: "g".into(),
            dim: Some(DIM as u32),
            means: Some(means),
            ..CreateGenerationOptions::default()
        },
        &WriterOptions::default(),
    ))
    .unwrap();
    let w = Writer::new(store, "g", WriterOptions::default());
    for d in 0..8u32 {
        block_on(w.upsert(UpsertInput {
            ids: Some((d * 100..(d + 1) * 100).collect()),
            vectors: Some((0..100).map(|_| Some(vector(&mut r, DIM))).collect()),
            ..UpsertInput::default()
        }))
        .unwrap();
        tombstones(&w, &mut r, (sets / 8, ids / 8));
    }
    mem
}

/// The middle and the least of the times of `f` over about a second (at least 5 runs).
fn time<T>(mut f: impl FnMut() -> (Duration, T)) -> (Duration, Duration) {
    let mut times = Vec::new();
    let t0 = Instant::now();
    while times.len() < 5 || (t0.elapsed() < Duration::from_secs(1) && times.len() < 2000) {
        let (d, v) = f();
        black_box(v);
        times.push(d);
    }
    times.sort();
    (times[times.len() / 2], times[0])
}

fn us(d: Duration) -> f64 {
    d.as_secs_f64() * 1e6
}

type Counting = CountingBlobStore<MemoryBlobStore>;

fn open(store: &Counting) -> Index {
    block_on(Index::open(Arc::new(store.clone()), OpenOptions::default())).unwrap()
}

/// One line: the reads of the first `run` on a new snapshot (after `ready`), its CPU time, and the time of a repeat.
fn line<T>(
    only: &str,
    name: &str,
    mem: &MemoryBlobStore,
    ready: impl Fn(&Index),
    run: impl Fn(&Index) -> T,
) {
    if !name.contains(only) {
        return;
    }
    let store = CountingBlobStore::new(mem.clone());
    let ix = open(&store);
    ready(&ix);
    store.reset();
    run(&ix);
    let c = store.counts();
    let first = time(|| {
        let ix = open(&store);
        ready(&ix);
        let t = Instant::now();
        let v = run(&ix);
        (t.elapsed(), v)
    });
    let again = time(|| {
        let t = Instant::now();
        let v = run(&ix);
        (t.elapsed(), v)
    });
    println!(
        "{name:<34} {:>4} requests {:>9} bytes   first {:>9.1} us (least {:>9.1})   again {:>9.1} us (least {:>9.1})",
        c.requests,
        c.bytes,
        us(first.0),
        us(first.1),
        us(again.0),
        us(again.1)
    );
}

fn main() {
    // `cargo bench` gives `--bench`; the first other argument is the filter.
    let only = std::env::args()
        .skip(1)
        .find(|a| !a.starts_with("--"))
        .unwrap_or_default();
    let n = env_usize("THREAD_BENCH_DOCS", 20_000);
    let tombs = env_usize("THREAD_BENCH_TOMBS", 100_000);
    let open_segments = |ix: &Index| {
        block_on(ix.tokenize("x")).unwrap();
    };
    let query = "word12 word345 word1870";
    let filtered = |query: &'static str, k: usize| {
        move |ix: &Index| {
            let filter = ix.compile_filter(&json(r#"{"deleted":false}"#)).unwrap();
            block_on(ix.lexical_search(
                query,
                k,
                &LexSearchOptions {
                    filter,
                    ..LexSearchOptions::default()
                },
            ))
            .unwrap()
        }
    };
    let search = |ix: &Index| {
        block_on(ix.search(&SearchRequest {
            text: Some(query.into()),
            top_k: Some(20),
            filter: Some(json(r#"{"deleted":false}"#)),
            docs: DocsOption::Text,
            ..SearchRequest::default()
        }))
        .unwrap()
    };

    let mut shapes: BTreeMap<&str, MemoryBlobStore> = BTreeMap::new();
    if "filtered".contains(&only) || only.starts_with("filtered") {
        // A large base and small upserts (each is read whole when it opens).
        shapes.insert("small-upserts", lexical_index(n, 8, 200, 1, (0, 0)));
        // Large upserts: their `docs` sections are read by range.
        shapes.insert("large-upserts", lexical_index(n, 4, 4000.min(n), 1, (0, 0)));
        // One document in 50 is live: the list is taken deeper.
        shapes.insert("few-live", lexical_index(n, 4, 4000.min(n), 50, (0, 0)));
    }
    for (shape, mem) in &shapes {
        line(
            &only,
            &format!("filtered/{shape}/top20"),
            mem,
            open_segments,
            filtered(query, 20),
        );
        line(
            &only,
            &format!("filtered/{shape}/top1000"),
            mem,
            open_segments,
            filtered(query, 1000),
        );
        // Words that one segment has: the hits are all in the oldest, or all in a newer one.
        line(
            &only,
            &format!("filtered/{shape}/in-base"),
            mem,
            open_segments,
            filtered("base17", 20),
        );
        line(
            &only,
            &format!("filtered/{shape}/in-update"),
            mem,
            open_segments,
            filtered("write3x17", 20),
        );
        line(
            &only,
            &format!("filtered/{shape}/search-docs"),
            mem,
            open_segments,
            search,
        );
    }

    if "tombstones".contains(&only) || only.starts_with("tombstones") {
        let sets = [(8, tombs / 10), (48, tombs)];
        for (s, ids) in sets {
            let mem = dense_index((s, ids));
            let mut r = Rng(99);
            let q = vector(&mut r, DIM);
            for nprobe in [1, 32] {
                let q = q.clone();
                line(
                    &only,
                    &format!("tombstones/{s}x{}/dense-nprobe{nprobe}", ids / s),
                    &mem,
                    |_| {},
                    move |ix: &Index| {
                        block_on(ix.query(
                            &q,
                            &QueryOptions {
                                nprobe: Some(nprobe),
                                ..QueryOptions::default()
                            },
                        ))
                        .unwrap()
                    },
                );
            }
            let mem = lexical_index(n / 4, 8, 200, 1, (s, ids));
            let name = |what: &str| format!("tombstones/{s}x{}/{what}", ids / s);
            line(
                &only,
                &name("filtered-top20"),
                &mem,
                open_segments,
                filtered(query, 20),
            );
            line(
                &only,
                &name("get-10-keys"),
                &mem,
                open_segments,
                |ix: &Index| {
                    let keys: Vec<String> = (0..10).map(|i| format!("doc/{:07}", i * 97)).collect();
                    block_on(ix.get(&keys, false)).unwrap()
                },
            );
            line(
                &only,
                &name("list-1000-keys"),
                &mem,
                open_segments,
                |ix: &Index| {
                    block_on(ix.list_keys(&ListKeysOptions {
                        limit: Some(1000),
                        ..ListKeysOptions::default()
                    }))
                    .unwrap()
                },
            );
        }
    }
}
