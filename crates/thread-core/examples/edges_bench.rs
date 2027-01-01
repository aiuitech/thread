//! Measures the `edges` section at scale, in this process: size, build, merge, a count of a hub, one step and
//! two steps from 100 documents, and the reads that a host makes for them from an empty cache. The same graph
//! as a sorted list of keys (two keys an edge in a `keys` section) is the comparison.
//!
//!   cargo run --release -p thread-core --example edges_bench -- [records] [edges per record] [hub] [indexes]
//!
//! Defaults: 500000 10 50000 1. With more than one index the records are divided over them, and each step asks
//! every index (an edge can point to a record of any index). Results: docs/edges.md.

use std::time::Instant;

use thread_core::edges::{self, Direction, Edge, Edges, EdgesBuilder, Traversal, TraverseOptions};
use thread_core::keys::{Keys, KeysBuilder};
use thread_core::{Prefetched, SourceError};

const KINDS: [&str; 4] = ["cites", "mentions", "part-of", "same-as"];
const METAS: [&str; 3] = [
    "stated by a person",
    "found by the link reader",
    "found by a model",
];

struct Rng(u64);
impl Rng {
    fn next(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

/// 50 documents a folder, ~60 bytes a name.
fn name(i: usize, indexes: usize) -> String {
    format!(
        "store-{:02}/projects/area-{:03}/folder-{:05}/document-{i:07}.md",
        i % indexes,
        i / 5000,
        i / 50
    )
}

/// The edges of a record: every second one stays near its folder, the others go anywhere.
fn targets(i: usize, n: usize, degree: usize, hub: usize, r: &mut Rng) -> Vec<(usize, usize)> {
    let mut v: Vec<(usize, usize)> = Vec::with_capacity(degree);
    if i > 0 && i <= hub {
        v.push((0, 0));
    }
    while v.len() < degree {
        let t = match v.len() % 2 {
            0 => (i / 50 * 50 + r.next(100)) % n,
            _ => r.next(n),
        };
        let e = (r.next(4), t);
        if !v.contains(&e) {
            v.push(e);
        }
    }
    v
}

/// Gives a call the ranges that it misses, as a host does. Adds the rounds, requests and bytes.
fn paged<T>(
    bytes: &[u8],
    src: &mut Prefetched,
    io: &mut (u32, usize, u64),
    f: impl Fn(&Edges<&Prefetched>) -> Result<T, SourceError>,
) -> T {
    let mut rounds = 0;
    loop {
        let r = Edges::open(&*src)
            .map_err(|e| e.into_source())
            .and_then(|e| f(&e));
        match r {
            Ok(v) => {
                io.0 += rounds;
                return v;
            }
            Err(SourceError::Missing(rs)) => {
                rounds += 1;
                for r in rs {
                    io.1 += 1;
                    io.2 += r.len;
                    src.insert(
                        r.offset,
                        bytes[r.offset as usize..r.end() as usize].to_vec(),
                    )
                    .unwrap();
                }
            }
            Err(e) => panic!("{e}"),
        }
    }
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}
fn mb(n: usize) -> f64 {
    n as f64 / 1e6
}
fn p(v: &mut [f64], q: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * q) as usize]
}

/// A walk over sections behind paged sources, as the SDKs drive it: rounds count once for all indexes.
fn walk(
    parts: &[Vec<u8>],
    held: &mut [Prefetched],
    seeds: &[&str],
    ds: &[Direction],
    steps: u32,
) -> (edges::Traversed, (u32, usize, u64)) {
    let opts = TraverseOptions {
        steps,
        ..TraverseOptions::default()
    };
    let mut t = Traversal::new(seeds, parts.len(), opts);
    let mut total = (0u32, 0usize, 0u64);
    macro_rules! each {
        ($f:expr) => {{
            let mut most = 0;
            let mut out = Vec::new();
            for (i, (b, h)) in parts.iter().zip(held.iter_mut()).enumerate() {
                let mut io = (0, 0, 0);
                #[allow(clippy::redundant_closure_call)]
                out.push(paged(b, h, &mut io, |e| $f(i, e)));
                most = most.max(io.0);
                total.1 += io.1;
                total.2 += io.2;
            }
            total.0 += most;
            out
        }};
    }
    loop {
        let front: Vec<String> = t.frontier().to_vec();
        let names: Vec<&str> = front.iter().map(String::as_str).collect();
        for s in each!(|_, e: &Edges<&Prefetched>| e.starts(&names, ds, None)) {
            t.add_starts(&s);
        }
        let follow = t.follow();
        let names: Vec<&str> = follow.iter().map(String::as_str).collect();
        let hashed = t.hashed();
        for (i, r) in each!(|_, e: &Edges<&Prefetched>| e.reach(&names, ds, None, None, hashed))
            .iter()
            .enumerate()
        {
            t.absorb(i, r);
        }
        t.close_step();
        let wanted: Vec<Vec<u32>> = (0..parts.len()).map(|i| t.wanted(i)).collect();
        for (i, n) in each!(|i: usize, e: &Edges<&Prefetched>| e.names(&wanted[i]))
            .into_iter()
            .enumerate()
        {
            t.set_names(i, n);
        }
        if !t.next_step() {
            return (t.finish(), total);
        }
    }
}

fn main() {
    let a: Vec<usize> = std::env::args()
        .skip(1)
        .map(|x| x.parse().unwrap())
        .collect();
    let get = |i: usize, d: usize| a.get(i).copied().unwrap_or(d);
    let (n, degree, hub, indexes) = (get(0, 500_000), get(1, 10), get(2, 50_000), get(3, 1));
    println!("{n} records, {degree} edges each, a hub of {hub}, {indexes} index(es)");
    let names: Vec<String> = (0..n).map(|i| name(i, indexes)).collect();

    // Each index in its own thread; a build in ten parts, then one merge: what upserts and a compaction do.
    let t = Instant::now();
    let built: Vec<(Vec<u8>, f64, usize)> = std::thread::scope(|s| {
        let all: Vec<_> = (0..indexes)
            .map(|x| {
                let names = &names;
                s.spawn(move || {
                    let parts: Vec<Vec<u8>> = (0..10)
                        .map(|part| {
                            let mut b = EdgesBuilder::new();
                            for i in (x..n).step_by(indexes).filter(|i| i / indexes % 10 == part) {
                                let mut r = Rng(0x9e37_79b9_7f4a_7c15 ^ (i as u64 + 1) << 7);
                                let ts = targets(i, n, degree, hub, &mut r);
                                let es: Vec<Edge<'_>> = ts
                                    .iter()
                                    .map(|&(k, t)| Edge {
                                        kind: KINDS[k],
                                        target: &names[t],
                                        meta: METAS[(i + k) % 3],
                                    })
                                    .collect();
                                b.add((i / indexes) as u32, &names[i], &es).unwrap();
                            }
                            b.finish().unwrap()
                        })
                        .collect();
                    let open: Vec<Edges<&[u8]>> = parts
                        .iter()
                        .map(|p| Edges::open(p.as_slice()).unwrap())
                        .collect();
                    let inputs: Vec<_> = open.iter().map(|e| (e, None)).collect();
                    let t = Instant::now();
                    let out = edges::merge(&inputs).unwrap();
                    (out, ms(t), parts.iter().map(Vec::len).sum())
                })
            })
            .collect();
        all.into_iter().map(|h| h.join().unwrap()).collect()
    });
    println!("build in 10 parts and merge, all indexes: {:.0} ms", ms(t));
    let slowest = built.iter().map(|b| b.1).fold(0.0, f64::max);
    let inputs: usize = built.iter().map(|b| b.2).sum();
    let parts: Vec<Vec<u8>> = built.into_iter().map(|b| b.0).collect();
    let size: usize = parts.iter().map(Vec::len).sum();
    let total: u64 = parts
        .iter()
        .map(|b| Edges::open(b.as_slice()).unwrap().n())
        .sum();
    let head: u64 = parts
        .iter()
        .map(|b| Edges::open(b.as_slice()).unwrap().head_nbytes())
        .sum();
    println!(
        "merge of 10 parts ({:.1} MB in all): {slowest:.0} ms for the slowest index\nsize: {:.1} MB, {:.1} bytes an edge (both directions and the names), resident heads {:.2} MB",
        mb(inputs),
        mb(size),
        size as f64 / total as f64,
        mb(head as usize)
    );

    let empty = || -> Vec<Prefetched> {
        parts
            .iter()
            .map(|b| {
                let mut s = Prefetched::new(b.len() as u64);
                paged(b, &mut s, &mut (0, 0, 0), |e| e.kinds());
                s
            })
            .collect()
    };
    let full: Vec<Edges<&[u8]>> = parts
        .iter()
        .map(|b| Edges::open(b.as_slice()).unwrap())
        .collect();
    let segs: Vec<_> = full.iter().map(|e| (e, None)).collect();

    let t = Instant::now();
    let count: u32 = (full.iter())
        .flat_map(|e| e.counts(&[&names[0]], None, false).unwrap())
        .flatten()
        .flat_map(|c| c.inn)
        .map(|c| c.1)
        .sum();
    let took = ms(t);
    let mut io = (0, 0, 0);
    for (b, h) in parts.iter().zip(&mut empty()) {
        paged(b, h, &mut io, |e| e.counts(&[&names[0]], None, false));
    }
    println!(
        "count of the hub ({count}): {took:.3} ms; from storage 1 round, {} requests, {:.0} KB",
        io.1,
        io.2 as f64 / 1000.0
    );

    println!("\n| From 100 records | CPU p50 | CPU p95 | Edges | Rounds | Requests | Read |\n|---|--:|--:|--:|--:|--:|--:|");
    let mut r = Rng(42);
    for (label, ds, steps) in [
        ("one step out", &[Direction::Out][..], 1),
        ("one step in", &[Direction::In], 1),
        ("two steps out", &[Direction::Out], 2),
        ("two steps, both ways", &[Direction::Out, Direction::In], 2),
    ] {
        let runs = 20;
        let (mut took, mut followed) = (Vec::new(), 0u64);
        let mut seeds: Vec<&str> = Vec::new();
        for _ in 0..runs {
            seeds = (0..100).map(|_| names[r.next(n)].as_str()).collect();
            let t = Instant::now();
            let out = edges::traverse(
                &segs,
                &seeds,
                ds,
                None,
                TraverseOptions {
                    steps,
                    ..TraverseOptions::default()
                },
            )
            .unwrap();
            took.push(ms(t));
            followed += out.steps.iter().map(|s| s.edges).sum::<u64>();
        }
        let (_, io) = walk(&parts, &mut empty(), &seeds, ds, steps);
        println!(
            "| {label} | {:.1} ms | {:.1} ms | {} | {} | {} | {:.1} MB |",
            p(&mut took, 0.5),
            p(&mut took, 0.95),
            followed / runs,
            io.0,
            io.1,
            io.2 as f64 / 1e6
        );
    }

    // The comparison, at a tenth of the size (a sorted map of 10 million keys does not fit in memory well).
    let m = n / 10;
    let t = Instant::now();
    let mut k = KeysBuilder::new();
    let mut b = EdgesBuilder::new();
    let mut of: Vec<Vec<(usize, usize)>> = Vec::with_capacity(m);
    for i in 0..m {
        let mut r = Rng(0x9e37_79b9_7f4a_7c15 ^ (i as u64 + 1) << 7);
        let ts = targets(i, m, degree, hub / 10, &mut r);
        let mut es = Vec::new();
        for &(kind, t) in &ts {
            let (s, t, kd) = (&names[i], &names[t], KINDS[kind]);
            k.add(&format!("o\0{s}\0{kd}\0{t}"), i as u32).unwrap();
            k.add(&format!("i\0{t}\0{kd}\0{s}"), i as u32).unwrap();
            es.push(Edge {
                kind: kd,
                target: t,
                meta: "",
            });
        }
        b.add(i as u32, &names[i], &es).unwrap();
        of.push(ts);
    }
    let (kb, eb) = (k.finish().unwrap(), b.finish().unwrap());
    println!(
        "\nthe same {m} records as a key list (built in {:.0} ms):",
        ms(t)
    );
    println!(
        "size: keys {:.1} MB, edges {:.1} MB ({:.1}x)",
        mb(kb.len()),
        mb(eb.len()),
        kb.len() as f64 / eb.len() as f64
    );
    let (ks, es) = (
        Keys::open(kb.as_slice()).unwrap(),
        Edges::open(eb.as_slice()).unwrap(),
    );
    let seeds: Vec<usize> = (0..100).map(|_| r.next(m)).collect();
    let t = Instant::now();
    let mut front: Vec<String> = seeds.iter().map(|&i| names[i].clone()).collect();
    for _ in 0..2 {
        let mut next = std::collections::HashSet::new();
        for f in front.iter().take(1000) {
            let prefix = format!("o\0{f}\0");
            for (key, _) in ks.list(&prefix, None, 1000).unwrap().entries {
                next.insert(key.rsplit('\0').next().unwrap().to_string());
            }
        }
        front = next.into_iter().collect();
    }
    let by_keys = ms(t);
    let s: Vec<&str> = seeds.iter().map(|&i| names[i].as_str()).collect();
    let t = Instant::now();
    let two = TraverseOptions {
        steps: 2,
        ..TraverseOptions::default()
    };
    edges::traverse(&[(&es, None)], &s, &[Direction::Out], None, two).unwrap();
    println!("two steps out: keys {by_keys:.1} ms, edges {:.1} ms", ms(t));
    let t = Instant::now();
    let c = ks
        .list(&format!("i\0{}\0", names[0]), None, usize::MAX / 2)
        .unwrap()
        .entries
        .len();
    let by_keys = ms(t);
    let t = Instant::now();
    let _ = es.counts(&[&names[0]], None, false).unwrap();
    println!(
        "count of the hub ({c}): keys {by_keys:.2} ms, edges {:.3} ms",
        ms(t)
    );
}
