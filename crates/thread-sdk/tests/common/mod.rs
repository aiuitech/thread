//! Shared by the tests that compare this crate with the TypeScript SDK: the fixtures, the answers to their
//! requests in the shape the TypeScript tests record them, and the comparison.
#![allow(dead_code)]

use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use thread_sdk::{
    block_on, Direction, DocsOption, EdgeDirections, Index, JsonValue, LexSearchOptions,
    ListKeysOptions, MemoryBlobStore, NeighborsOptions, QueryOptions, SearchRequest,
    TraverseOptions,
};

pub const REL: f64 = 1e-5;
pub const ABS: f64 = 1e-6;

pub fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../sdk/ts/test/fixtures/read")
}

pub fn fixtures() -> Vec<String> {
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

pub fn floats(v: &JsonValue) -> Vec<f32> {
    v.as_array()
        .expect("vector")
        .iter()
        .map(|x| x.as_f64().expect("number") as f32)
        .collect()
}

pub fn u32s(v: Option<&JsonValue>) -> Option<Vec<u32>> {
    v.map(|a| {
        a.as_array()
            .expect("ids")
            .iter()
            .map(|x| x.as_f64().expect("id") as u32)
            .collect()
    })
}

pub fn num(v: Option<&JsonValue>) -> Option<f64> {
    v.and_then(JsonValue::as_f64)
}

pub fn strs(v: &JsonValue) -> Vec<String> {
    v.as_array()
        .expect("strings")
        .iter()
        .map(|x| x.as_str().expect("string").to_string())
        .collect()
}

pub fn utf8(b: &Option<Vec<u8>>) -> Value {
    match b {
        Some(b) => Value::String(String::from_utf8_lossy(b).into_owned()),
        None => Value::Null,
    }
}

/// The answer of this crate in the shape `read-fixtures.test.ts` records.
pub fn answer(ix: &Index, req: &JsonValue) -> Value {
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
        "neighbors" => {
            let keys = strs(req.get("keys").unwrap());
            let o = NeighborsOptions {
                direction: match req.get("direction").and_then(JsonValue::as_str) {
                    Some("in") => Direction::In,
                    _ => Direction::Out,
                },
                kinds: req.get("types").map(strs),
                limit: num(req.get("limit")).map_or(100, |v| v as usize),
                after: req.get("after").map(|a| {
                    let s = |k| a.get(k).and_then(JsonValue::as_str).unwrap().to_string();
                    (s("type"), s("key"))
                }),
            };
            let r = block_on(ix.neighbors(&keys, &o)).unwrap();
            Value::Array(
                keys.iter()
                    .map(|k| {
                        let p = &r[k];
                        let edges: Vec<Value> = (p.edges.iter())
                            .map(|e| json!([e.kind, e.key, e.meta]))
                            .collect();
                        json!({ "edges": edges, "more": p.more, "next": p.next })
                    })
                    .collect(),
            )
        }
        "edgeCounts" => {
            let keys = strs(req.get("keys").unwrap());
            let exact = req
                .get("exact")
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            let r = block_on(ix.edge_counts(&keys, exact)).unwrap();
            Value::Array(
                keys.iter()
                    .map(|k| {
                        let c = &r[k];
                        json!({ "out": c.outgoing, "in": c.incoming, "exact": c.exact })
                    })
                    .collect(),
            )
        }
        "traverse" => {
            let d = TraverseOptions::default();
            let n = |k: &str, d: usize| num(req.get(k)).map_or(d, |v| v as usize);
            let o = TraverseOptions {
                direction: match req.get("direction").and_then(JsonValue::as_str) {
                    Some("in") => EdgeDirections::In,
                    Some("both") => EdgeDirections::Both,
                    _ => EdgeDirections::Out,
                },
                kinds: req.get("types").map(strs),
                steps: n("steps", 1) as u32,
                limit: n("limit", d.limit),
                max_frontier: n("maxFrontier", d.max_frontier),
                max_degree: n("maxDegree", 1000) as u32,
            };
            let r = block_on(ix.traverse(&strs(req.get("keys").unwrap()), &o)).unwrap();
            let way = |d| if d == Direction::Out { "out" } else { "in" };
            json!({
                "nodes": r.nodes.iter().map(|n| json!([n.key, n.step, n.paths, n.from, n.kind, way(n.direction)])).collect::<Vec<_>>(),
                "stopped": r.stopped.iter().map(|s| json!([s.key, s.edges])).collect::<Vec<_>>(),
                "steps": r.steps.iter().map(|s| json!([s.frontier, s.stopped, s.edges, s.reached])).collect::<Vec<_>>(),
            })
        }
        "compile" => json!(ix.compile_filter(filter.unwrap()).unwrap()),
        k => panic!("unknown request kind {k}"),
    }
}

/// Paths whose numbers are dense scores (compared with the tolerance).
pub fn approx_path(kind: &str, mode: Option<&str>, path: &[String]) -> bool {
    let p: Vec<&str> = path.iter().map(String::as_str).collect();
    match (kind, p.as_slice()) {
        ("query", ["hits", _, "1"]) => true,
        ("search", ["hits", _, "2", "1"]) => true,
        ("search", ["hits", _, "1"]) => mode == Some("dense"),
        _ => false,
    }
}

pub fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= ABS.max(REL * a.abs().max(b.abs()))
}

pub fn compare(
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

pub fn check_cases(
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

pub fn short(req: &JsonValue) -> String {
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

pub struct Fixture {
    pub json: Value,
    pub ordered: JsonValue,
}

pub fn load(name: &str) -> Fixture {
    let text = std::fs::read_to_string(root().join(format!("{name}.json"))).unwrap();
    Fixture {
        json: serde_json::from_str(&text).unwrap(),
        ordered: JsonValue::parse(&text).unwrap(),
    }
}

pub fn reqs_of(cases: &JsonValue) -> Vec<JsonValue> {
    cases
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c.get("req").unwrap().clone())
        .collect()
}

pub fn wants_of(cases: &Value) -> Vec<Value> {
    cases
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["want"].clone())
        .collect()
}

/// Copies a fixture's objects into memory, under `prefix`.
pub fn to_memory(dir: &Path, prefix: &str) -> MemoryBlobStore {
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
