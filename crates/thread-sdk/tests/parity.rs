//! Parity with the TypeScript SDK: every fixture of `sdk/ts/test/fixtures/read` is an index written by that SDK
//! with the answers it gives to a list of requests (`sdk/ts/test/read-fixtures.test.ts` writes them and checks
//! that the SDK still gives them). This test opens each index with this crate and asks the same requests.
//!
//! Ids, their order, BM25 scores, fused scores, documents, keys and filter words must be equal. Dense scores
//! (cosines) may differ by a relative 1e-5 (absolute 1e-6): the wasm build of the core sums dot products in 16
//! SIMD lanes and a native build in 8 partial sums, so the last bits of an f32 sum can differ (the Python SDK's
//! cross-check against the TypeScript SDK uses the same bound).
//!
//! It also counts the store requests of a cold open and of one cold keyword and one cold dense query, and checks
//! that this crate needs no more than the TypeScript SDK did.

mod common;
use common::*;
use std::path::Path;
use std::sync::{Arc, Mutex};

use thread_sdk::{
    block_on, BlobStore, BoxFuture, ByteRange, CountingBlobStore, DirBlobStore, Index, JsonValue,
    LexSearchOptions, ListKeysOptions, ObjectHead, OpenOptions, PrefixedBlobStore, QueryOptions,
    SearchRequest, StoreResult,
};

#[test]
fn answers_equal_the_typescript_sdk() {
    let names = fixtures();
    assert!(
        names.len() >= 3,
        "expected the read fixtures, found {names:?}"
    );
    let mut failures = Vec::new();
    let mut total = 0;
    for name in &names {
        let fx = load(name);
        let store = Arc::new(DirBlobStore::new(root().join(name)));
        let ix = block_on(Index::open(store.clone(), OpenOptions::default())).unwrap();
        assert_eq!(ix.gen(), fx.json["gen"].as_str().unwrap(), "{name}: gen");
        assert_eq!(ix.rev(), fx.json["rev"].as_u64().unwrap(), "{name}: rev");
        total += check_cases(
            name,
            &ix,
            &reqs_of(fx.ordered.get("cases").unwrap()),
            &wants_of(&fx.json["cases"]),
            &mut failures,
        );
        for (p, po) in fx.json["pinned"]
            .as_array()
            .unwrap()
            .iter()
            .zip(fx.ordered.get("pinned").unwrap().as_array().unwrap())
        {
            let opts = OpenOptions {
                gen: Some(p["gen"].as_str().unwrap().into()),
                rev: p["rev"].as_u64(),
                ..Default::default()
            };
            let px = block_on(Index::open(store.clone(), opts)).unwrap();
            assert_eq!(px.rev(), p["rev"].as_u64().unwrap());
            total += check_cases(
                &format!("{name}@{}", p["rev"]),
                &px,
                &reqs_of(po.get("cases").unwrap()),
                &wants_of(&p["cases"]),
                &mut failures,
            );
        }
    }
    eprintln!(
        "parity: {} indexes, {total} requests, {} differ",
        names.len(),
        failures.len()
    );
    assert!(
        failures.is_empty(),
        "{} of {total} requests differ:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// Store requests of an open, then of one request, on a fresh index.
fn cold_reads(dir: &Path, run: impl FnOnce(&Index)) -> (u64, u64) {
    let store = Arc::new(CountingBlobStore::new(DirBlobStore::new(dir)));
    let ix = block_on(Index::open(store.clone(), OpenOptions::default())).unwrap();
    let open = store.counts().requests;
    run(&ix);
    (open, store.counts().requests - open)
}

#[test]
fn cold_reads_do_not_exceed_the_typescript_sdk() {
    for name in fixtures() {
        let fx = load(&name);
        let dir = root().join(&name);
        let k = &fx.json["reads"]["keyword"];
        // Null for an index with no keyword index.
        if !k.is_null() {
            let text = k["text"].as_str().unwrap().to_string();
            let top = k["topK"].as_u64().unwrap() as usize;
            let (open, query) = cold_reads(&dir, |ix| {
                block_on(ix.lexical_search(&text, top, &LexSearchOptions::default())).unwrap();
            });
            let (ts_open, ts_query) = (k["open"].as_u64().unwrap(), k["query"].as_u64().unwrap());
            eprintln!("{name} keyword: open {open} (TypeScript {ts_open}), query {query} (TypeScript {ts_query})");
            assert!(open <= ts_open && query <= ts_query, "{name} keyword: Rust open {open} query {query}, TypeScript open {ts_open} query {ts_query}");
        }
        let d = &fx.json["reads"]["dense"];
        if d.is_null() {
            continue;
        }
        let v: Vec<f32> = d["vector"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() as f32)
            .collect();
        let o = QueryOptions {
            top_k: d["topK"].as_u64().map(|t| t as u32),
            ..Default::default()
        };
        let (open, query) = cold_reads(&dir, |ix| {
            block_on(ix.query(&v, &o)).unwrap();
        });
        let (ts_open, ts_query, ts_spec) = (
            d["open"].as_u64().unwrap(),
            d["query"].as_u64().unwrap(),
            d["speculative"].as_u64().unwrap(),
        );
        eprintln!("{name} dense: open {open} (TypeScript {ts_open}), query {query} (TypeScript {ts_query}, {ts_spec} with speculation)");
        assert!(open <= ts_open && query <= ts_query, "{name} dense: Rust open {open} query {query}, TypeScript open {ts_open} query {ts_query}");
    }
}

/// A store whose reads wait once, and the reads that waited together.
struct Rounds {
    inner: DirBlobStore,
    rounds: Mutex<(usize, Vec<Vec<String>>)>,
}

impl BlobStore for Rounds {
    fn get<'a>(
        &'a self,
        key: &'a str,
        range: Option<ByteRange>,
    ) -> BoxFuture<'a, StoreResult<Option<Vec<u8>>>> {
        Box::pin(async move {
            {
                let (waiting, rounds) = &mut *self.rounds.lock().unwrap();
                if *waiting == 0 {
                    rounds.push(Vec::new());
                }
                *waiting += 1;
                rounds.last_mut().unwrap().push(key.to_string());
            }
            let mut waited = false;
            std::future::poll_fn(|cx| {
                if std::mem::replace(&mut waited, true) {
                    return std::task::Poll::Ready(());
                }
                cx.waker().wake_by_ref();
                std::task::Poll::Pending
            })
            .await;
            self.rounds.lock().unwrap().0 -= 1;
            self.inner.get(key, range).await
        })
    }
    fn head<'a>(&'a self, key: &'a str) -> BoxFuture<'a, StoreResult<Option<ObjectHead>>> {
        self.inner.head(key)
    }
}

/// An open waits for the pointer, for the manifest when the pointer has no copy of it, and once for all the rest.
#[test]
fn an_open_reads_everything_that_the_manifest_names_together() {
    for (name, first, objects) in [
        ("hybrid", vec!["idx/current.json"], 16),
        ("sq4", vec!["idx/current.json"], 9),
        ("v1", vec!["idx/current.json", "idx/v1/manifest.json"], 3),
    ] {
        let store = Arc::new(Rounds {
            inner: DirBlobStore::new(root().join(name)),
            rounds: Mutex::default(),
        });
        block_on(Index::open(store.clone(), OpenOptions::default())).unwrap();
        let rounds = store.rounds.lock().unwrap().1.clone();
        let (last, before) = rounds.split_last().unwrap();
        assert_eq!(before.concat(), first, "{name}: {rounds:?}");
        assert_eq!(last.len(), objects, "{name}: {rounds:?}");
    }
}

/// A reader opened at an older revision moves to the head with `refresh`, and then answers as a fresh open does.
/// The index lives under a prefix of the store, as several indexes share a bucket.
#[test]
fn refresh_moves_to_the_head_and_answers_as_a_fresh_open() {
    let fx = load("hybrid");
    let p = &fx.json["pinned"][0];
    let (gen, old) = (p["gen"].as_str().unwrap(), p["rev"].as_u64().unwrap());
    let mem = to_memory(&root().join("hybrid"), "tenants/a/");
    let head = mem.keys().len();
    let current = block_on(mem.get("tenants/a/idx/current.json", None))
        .unwrap()
        .unwrap();
    mem.insert(
        "tenants/a/idx/current.json",
        format!("{{\"gen\":\"{gen}\",\"rev\":{old}}}"),
    );
    let store = Arc::new(CountingBlobStore::new(PrefixedBlobStore::new(
        mem.clone(),
        "tenants/a",
    )));
    let ix = block_on(Index::open(store.clone(), OpenOptions::default())).unwrap();
    assert_eq!(ix.rev(), old);
    assert!(
        block_on(ix.refresh()).unwrap().is_none(),
        "the pointer did not move"
    );
    let mut failures = Vec::new();
    check_cases(
        "hybrid@old",
        &ix,
        &reqs_of(
            fx.ordered.get("pinned").unwrap().as_array().unwrap()[0]
                .get("cases")
                .unwrap(),
        ),
        &wants_of(&p["cases"]),
        &mut failures,
    );
    mem.insert("tenants/a/idx/current.json", current);
    let before = store.counts().requests;
    let ix = block_on(ix.refresh()).unwrap().expect("the pointer moved");
    let reads = store.counts().requests - before;
    assert_eq!(ix.rev(), fx.json["rev"].as_u64().unwrap());
    check_cases(
        "hybrid@head",
        &ix,
        &reqs_of(fx.ordered.get("cases").unwrap()),
        &wants_of(&fx.json["cases"]),
        &mut failures,
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert_eq!(head, mem.keys().len());
    // A pinned index never moves.
    let pinned = block_on(Index::open(
        store,
        OpenOptions {
            gen: Some(gen.into()),
            rev: Some(old),
            ..Default::default()
        },
    ))
    .unwrap();
    assert!(block_on(pinned.refresh()).unwrap().is_none());
    eprintln!("refresh: {reads} store requests");
}

/// Paging through the keys one or two at a time gives the keys of one large page, each once, in UTF-8 byte order
/// (the order of the core's key sections and of the `after` cursor). `unikeys` has keys whose UTF-16 order differs.
#[test]
fn key_pages_cover_every_key_once() {
    for name in fixtures() {
        if load(&name).json["reads"]["keyword"].is_null() {
            continue; // no keyword index, so no keys
        }
        let ix = block_on(Index::open(
            Arc::new(DirBlobStore::new(root().join(&name))),
            OpenOptions::default(),
        ))
        .unwrap();
        let all = block_on(ix.list_keys(&ListKeysOptions {
            limit: Some(10_000),
            ..Default::default()
        }))
        .unwrap();
        assert!(!all.more);
        let keys: Vec<&String> = all.entries.iter().map(|e| &e.0).collect();
        assert!(
            keys.windows(2).all(|w| w[0] < w[1]),
            "{name}: not in byte order: {keys:?}"
        );
        for limit in [1, 2] {
            let mut paged = Vec::new();
            let mut after: Option<String> = None;
            loop {
                let p = block_on(ix.list_keys(&ListKeysOptions {
                    after: after.clone(),
                    limit: Some(limit),
                    ..Default::default()
                }))
                .unwrap();
                paged.extend(p.entries);
                if !p.more {
                    break;
                }
                after = p.next;
            }
            assert_eq!(paged, all.entries, "{name}: pages of {limit}");
        }
    }
}

/// `rev` without `gen` opens that revision of the current generation.
#[test]
fn a_revision_without_a_generation_is_one_of_the_current_generation() {
    let fx = load("hybrid");
    let p = &fx.json["pinned"][0];
    let store = Arc::new(DirBlobStore::new(root().join("hybrid")));
    let ix = block_on(Index::open(
        store,
        OpenOptions {
            rev: p["rev"].as_u64(),
            ..Default::default()
        },
    ))
    .unwrap();
    assert_eq!(ix.rev(), p["rev"].as_u64().unwrap());
    let mut failures = Vec::new();
    let cases = fx.ordered.get("pinned").unwrap().as_array().unwrap()[0]
        .get("cases")
        .unwrap();
    check_cases(
        "hybrid@rev",
        &ix,
        &reqs_of(cases),
        &wants_of(&p["cases"]),
        &mut failures,
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A compiled filter in the dense options of a search applies when the search has no filter of its own.
#[test]
fn a_search_keeps_the_filter_of_its_dense_options() {
    let ix = block_on(Index::open(
        Arc::new(DirBlobStore::new(root().join("sq4"))),
        OpenOptions::default(),
    ))
    .unwrap();
    let words = ix
        .compile_filter(&JsonValue::parse(r#"{"tag": 1}"#).unwrap())
        .unwrap();
    let v: Vec<f32> = (0..8).map(|i| ((i * 7 % 5) as f32) - 2.0).collect();
    let dense = QueryOptions {
        nprobe: Some(1),
        filter: words.clone(),
        ..Default::default()
    };
    let s = block_on(ix.search(&SearchRequest {
        vector: Some(v.clone()),
        top_k: Some(5),
        dense: dense.clone(),
        ..Default::default()
    }))
    .unwrap();
    let q = block_on(ix.query(
        &v,
        &QueryOptions {
            top_k: Some(s.params.recall_k),
            ..dense
        },
    ))
    .unwrap();
    assert!(!q.hits.is_empty() && q.hits.iter().all(|h| h.attrs & 0xf == 1));
    let got: Vec<u32> = s.hits.iter().map(|h| h.id).collect();
    let want: Vec<u32> = q.hits.iter().take(5).map(|h| h.id).collect();
    assert_eq!(got, want);
}

/// Payloads come back without the rerank phase too, and they are the payloads the TypeScript SDK returned.
#[test]
fn payloads_without_rerank() {
    let fx = load("sq4");
    let mut known = std::collections::HashMap::new();
    for c in fx.json["cases"].as_array().unwrap() {
        if c["req"]["kind"] == "query" && c["req"]["payload"] == true {
            for h in c["want"]["hits"].as_array().unwrap() {
                known.insert(
                    h[0].as_u64().unwrap() as u32,
                    h[4].as_str().unwrap().to_string(),
                );
            }
        }
    }
    let ix = block_on(Index::open(
        Arc::new(DirBlobStore::new(root().join("sq4"))),
        OpenOptions::default(),
    ))
    .unwrap();
    let mut seen = 0;
    for c in fx.ordered.get("cases").unwrap().as_array().unwrap() {
        let req = c.get("req").unwrap();
        if req.get("kind").and_then(JsonValue::as_str) != Some("query") {
            continue;
        }
        let o = QueryOptions {
            top_k: Some(10),
            nprobe: Some(3),
            rerank: Some(0),
            return_payload: true,
            ..Default::default()
        };
        let r = block_on(ix.query(&floats(req.get("vector").unwrap()), &o)).unwrap();
        for h in r.hits {
            let p = String::from_utf8(h.payload.expect("a payload")).unwrap();
            if let Some(k) = known.get(&h.id) {
                assert_eq!(&p, k, "id {}", h.id);
                seen += 1;
            }
        }
    }
    assert!(seen > 10, "only {seen} hits had a known payload");
}
