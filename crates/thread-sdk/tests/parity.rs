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

use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::{json, Value};
use thread_sdk::{
    block_on, BlobStore, CountingBlobStore, DirBlobStore, DocsOption, Index, JsonValue,
    LexSearchOptions, ListKeysOptions, MemoryBlobStore, OpenOptions, PrefixedBlobStore,
    QueryOptions, SearchRequest,
};

const REL: f64 = 1e-5;
const ABS: f64 = 1e-6;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../sdk/ts/test/fixtures/read")
}

fn fixtures() -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(root())
        .expect("fixtures directory")
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            e.file_name()
                .to_str()
                .and_then(|n| n.strip_suffix(".json"))
                .map(str::to_string)
        })
        .collect();
    names.sort();
    names
}

fn floats(v: &JsonValue) -> Vec<f32> {
    v.as_array()
        .expect("vector")
        .iter()
        .map(|x| x.as_f64().expect("number") as f32)
        .collect()
}

fn u32s(v: Option<&JsonValue>) -> Option<Vec<u32>> {
    v.map(|a| {
        a.as_array()
            .expect("ids")
            .iter()
            .map(|x| x.as_f64().expect("id") as u32)
            .collect()
    })
}

fn num(v: Option<&JsonValue>) -> Option<f64> {
    v.and_then(JsonValue::as_f64)
}

fn strs(v: &JsonValue) -> Vec<String> {
    v.as_array()
        .expect("strings")
        .iter()
        .map(|x| x.as_str().expect("string").to_string())
        .collect()
}

fn utf8(b: &Option<Vec<u8>>) -> Value {
    match b {
        Some(b) => Value::String(String::from_utf8_lossy(b).into_owned()),
        None => Value::Null,
    }
}

/// The answer of this crate in the shape `read-fixtures.test.ts` records.
fn answer(ix: &Index, req: &JsonValue) -> Value {
    let kind = req.get("kind").and_then(JsonValue::as_str).expect("kind");
    let filter = req.get("filter");
    match kind {
        "query" => {
            let o = QueryOptions {
                top_k: num(req.get("topK")).map(|v| v as u32),
                nprobe: num(req.get("nprobe")).map(|v| v as u32),
                rerank: num(req.get("rerank")).map(|v| v as u32),
                max_nprobe: num(req.get("maxNprobe")).map(|v| v as u32),
                return_payload: matches!(req.get("payload"), Some(JsonValue::Bool(true))),
                filter: filter
                    .map(|f| ix.compile_filter(f).unwrap())
                    .unwrap_or_default(),
                ..Default::default()
            };
            let r = block_on(ix.query(&floats(req.get("vector").unwrap()), &o)).unwrap();
            json!({
                "hits": r.hits.iter().map(|h| json!([h.id, h.score as f64, h.attrs, h.source.as_str(), utf8(&h.payload)])).collect::<Vec<_>>(),
                "cells": r.cells,
            })
        }
        "lexical" => {
            let o = LexSearchOptions {
                filter: filter
                    .map(|f| ix.compile_filter(f).unwrap())
                    .unwrap_or_default(),
                ids: u32s(req.get("ids")),
                ..Default::default()
            };
            let text = req.get("text").and_then(JsonValue::as_str).unwrap();
            let r = block_on(ix.lexical_search(text, num(req.get("topK")).unwrap() as usize, &o))
                .unwrap();
            json!({
                "tokens": r.tokens,
                "found": r.found,
                "numDocs": r.num_docs,
                "hits": r.hits.iter().map(|h| json!([h.id, h.score as f64])).collect::<Vec<_>>(),
            })
        }
        "search" => {
            let weights = req.get("weights");
            let s = SearchRequest {
                text: req
                    .get("text")
                    .and_then(JsonValue::as_str)
                    .map(str::to_string),
                vector: req.get("vector").map(floats),
                top_k: num(req.get("topK")).map(|v| v as u32),
                recall_k: num(req.get("recallK")).map(|v| v as u32),
                rrf_k: num(req.get("rrfK")),
                dense_weight: weights.and_then(|w| num(w.get("dense"))),
                lexical_weight: weights.and_then(|w| num(w.get("lexical"))),
                dense: QueryOptions {
                    nprobe: num(req.get("nprobe")).map(|v| v as u32),
                    ..Default::default()
                },
                filter: filter.cloned(),
                ids: u32s(req.get("ids")),
                min_dense_score: num(req.get("minDenseScore")),
                docs: match req.get("docs") {
                    Some(JsonValue::Bool(true)) => DocsOption::Meta,
                    Some(JsonValue::String(s)) if s == "text" => DocsOption::Text,
                    _ => DocsOption::None,
                },
            };
            let r = block_on(ix.search(&s)).unwrap();
            let docs = s.docs != DocsOption::None;
            json!({
                "mode": r.mode,
                "params": { "topK": r.params.top_k, "recallK": r.params.recall_k, "rrfK": r.params.rrf_k,
                    "weights": { "dense": r.params.dense_weight, "lexical": r.params.lexical_weight } },
                "hits": r.hits.iter().map(|h| json!([
                    h.id,
                    h.score,
                    h.dense.map(|d| json!([d.rank, d.score])),
                    h.lexical.map(|l| json!([l.rank, l.score])),
                    match &h.doc {
                        None if !docs => json!("absent"),
                        None => Value::Null,
                        Some(None) => Value::Null,
                        Some(Some(d)) => json!([d.meta, d.text, d.attrs]),
                    },
                ])).collect::<Vec<_>>(),
            })
        }
        "docs" => {
            let ids = u32s(req.get("ids")).unwrap();
            let with_text = matches!(req.get("text"), Some(JsonValue::Bool(true)));
            let r = block_on(ix.docs(&ids, with_text)).unwrap();
            Value::Array(
                ids.iter()
                    .map(|id| {
                        r.get(id)
                            .map_or(Value::Null, |d| json!([d.id, d.meta, d.text, d.attrs]))
                    })
                    .collect(),
            )
        }
        "get" => {
            let keys = strs(req.get("keys").unwrap());
            let with_text = matches!(req.get("text"), Some(JsonValue::Bool(true)));
            let r = block_on(ix.get(&keys, with_text)).unwrap();
            Value::Array(
                keys.iter()
                    .map(|k| {
                        r.get(k).map_or(Value::Null, |d| {
                            json!([d.key, d.id, d.meta, d.text, d.attrs])
                        })
                    })
                    .collect(),
            )
        }
        "listKeys" => {
            let o = ListKeysOptions {
                prefix: req
                    .get("prefix")
                    .and_then(JsonValue::as_str)
                    .map(str::to_string),
                after: req
                    .get("after")
                    .and_then(JsonValue::as_str)
                    .map(str::to_string),
                limit: num(req.get("limit")).map(|v| v as usize),
            };
            let p = block_on(ix.list_keys(&o)).unwrap();
            json!({ "entries": p.entries.iter().map(|(k, id)| json!([k, id])).collect::<Vec<_>>(), "more": p.more, "next": p.next })
        }
        "compile" => json!(ix.compile_filter(filter.unwrap()).unwrap()),
        k => panic!("unknown request kind {k}"),
    }
}

/// Paths whose numbers are dense scores (compared with the tolerance).
fn approx_path(kind: &str, mode: Option<&str>, path: &[String]) -> bool {
    let p: Vec<&str> = path.iter().map(String::as_str).collect();
    match (kind, p.as_slice()) {
        ("query", ["hits", _, "1"]) => true,
        ("search", ["hits", _, "2", "1"]) => true,
        ("search", ["hits", _, "1"]) => mode == Some("dense"),
        _ => false,
    }
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= ABS.max(REL * a.abs().max(b.abs()))
}

fn compare(
    kind: &str,
    mode: Option<&str>,
    want: &Value,
    got: &Value,
    path: &mut Vec<String>,
    diffs: &mut Vec<String>,
) {
    match (want, got) {
        (Value::Number(w), Value::Number(g)) => {
            let (w, g) = (w.as_f64().unwrap(), g.as_f64().unwrap());
            let ok = if approx_path(kind, mode, path) {
                close(w, g)
            } else {
                w == g
            };
            if !ok {
                diffs.push(format!("{}: want {w}, got {g}", path.join(".")));
            }
        }
        (Value::Array(w), Value::Array(g)) => {
            if w.len() != g.len() {
                diffs.push(format!(
                    "{}: want {} items, got {}: want {want}, got {got}",
                    path.join("."),
                    w.len(),
                    g.len()
                ));
                return;
            }
            for (i, (a, b)) in w.iter().zip(g).enumerate() {
                path.push(i.to_string());
                compare(kind, mode, a, b, path, diffs);
                path.pop();
            }
        }
        (Value::Object(w), Value::Object(g)) => {
            for (k, a) in w {
                path.push(k.clone());
                compare(kind, mode, a, g.get(k).unwrap_or(&Value::Null), path, diffs);
                path.pop();
            }
        }
        _ => {
            if want != got {
                diffs.push(format!("{}: want {want}, got {got}", path.join(".")));
            }
        }
    }
}

fn check_cases(
    name: &str,
    ix: &Index,
    reqs: &[JsonValue],
    wants: &[Value],
    failures: &mut Vec<String>,
) -> usize {
    for (req, want) in reqs.iter().zip(wants) {
        let kind = req.get("kind").and_then(JsonValue::as_str).unwrap();
        let got = answer(ix, req);
        let mode = want.get("mode").and_then(Value::as_str);
        let mut diffs = Vec::new();
        compare(kind, mode, want, &got, &mut Vec::new(), &mut diffs);
        if !diffs.is_empty() {
            failures.push(format!(
                "{name} {kind} {}:\n  {}",
                short(req),
                diffs.join("\n  ")
            ));
        }
    }
    reqs.len()
}

fn short(req: &JsonValue) -> String {
    let mut parts = Vec::new();
    if let Some(JsonValue::Object(o)) = Some(req) {
        for (k, v) in o {
            if k == "vector" || k == "kind" {
                continue;
            }
            parts.push(format!("{k}={v:?}"));
        }
    }
    parts.join(" ")
}

struct Fixture {
    json: Value,
    ordered: JsonValue,
}

fn load(name: &str) -> Fixture {
    let text = std::fs::read_to_string(root().join(format!("{name}.json"))).unwrap();
    Fixture {
        json: serde_json::from_str(&text).unwrap(),
        ordered: JsonValue::parse(&text).unwrap(),
    }
}

fn reqs_of(cases: &JsonValue) -> Vec<JsonValue> {
    cases
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c.get("req").unwrap().clone())
        .collect()
}

fn wants_of(cases: &Value) -> Vec<Value> {
    cases
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["want"].clone())
        .collect()
}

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
        let text = k["text"].as_str().unwrap().to_string();
        let top = k["topK"].as_u64().unwrap() as usize;
        let (open, query) = cold_reads(&dir, |ix| {
            block_on(ix.lexical_search(&text, top, &LexSearchOptions::default())).unwrap();
        });
        let (ts_open, ts_query) = (k["open"].as_u64().unwrap(), k["query"].as_u64().unwrap());
        eprintln!("{name} keyword: open {open} (TypeScript {ts_open}), query {query} (TypeScript {ts_query})");
        assert!(open <= ts_open && query <= ts_query, "{name} keyword: Rust open {open} query {query}, TypeScript open {ts_open} query {ts_query}");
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

/// Copies a fixture's objects into memory, under `prefix`.
fn to_memory(dir: &Path, prefix: &str) -> MemoryBlobStore {
    let mem = MemoryBlobStore::new();
    fn walk(root: &Path, dir: &Path, prefix: &str, mem: &MemoryBlobStore) {
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                walk(root, &p, prefix, mem);
            } else {
                let key = p
                    .strip_prefix(root)
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .replace('\\', "/");
                mem.insert(format!("{prefix}{key}"), std::fs::read(&p).unwrap());
            }
        }
    }
    walk(dir, dir, prefix, &mem);
    mem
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
