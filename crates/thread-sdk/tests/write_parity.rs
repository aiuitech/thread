//! The write path against the TypeScript writer: the Rust writer replays the writes that built the keyword-only
//! read fixtures (`sdk/ts/test/read-fixtures.test.ts`: `lexical`, `unikeys`, `edges`) on the same fixed clock, and every
//! object it writes must have the bytes of the object the TypeScript SDK wrote. So the TypeScript SDK reads what this
//! crate writes (those are its own fixtures), and this crate reads them too (`tests/parity.rs`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use thread_sdk::{
    block_on, create_lexical_generation, BlobStore, BoxFuture, ChunkOptions, Commit, CommitOutcome,
    Committer, CreateLexicalOptions, Edge, Index, JsonValue, MemoryBlobStore, OpenOptions,
    StoreCommitter, UpsertInput, UpsertScope, Writer, WriterOptions,
};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../sdk/ts/test/fixtures/read")
}

/// The fixed clock of the fixtures.
fn fixture_options() -> WriterOptions {
    WriterOptions {
        clock: Some(Arc::new(|| "2026-01-01T00:00:00.000Z".to_string())),
        ..WriterOptions::default()
    }
}

fn json(s: &str) -> JsonValue {
    JsonValue::parse(s).unwrap()
}

const WORDS: [&str; 18] = [
    "alpha",
    "bravo",
    "charlie",
    "delta",
    "echo",
    "foxtrot",
    "golf",
    "hotel",
    "india",
    "juliet",
    "kilo",
    "lima",
    "deploy",
    "deployments",
    "failed",
    "budget",
    "review",
    "galaxy",
];

fn text_of(i: usize) -> String {
    format!(
        "{} {} {} item{} {}",
        WORDS[i % 18],
        WORDS[(i * 7) % 18],
        WORDS[(i * 5 + 3) % 18],
        i % 23,
        if !i.is_multiple_of(3) {
            "budget"
        } else {
            "review"
        }
    )
}

const LONG: &str = "The deploy failed because the migration timed out. The team rolled back the release and opened a review. A second deploy ran the migration in batches and passed. The budget review asked why the galaxy service needed three tries. The answer was a lock on the orders table that the old migration held for too long.";

/// Every object of a fixture directory, by key.
fn dir_objects(dir: &Path) -> BTreeMap<String, Vec<u8>> {
    fn walk(root: &Path, dir: &Path, out: &mut BTreeMap<String, Vec<u8>>) {
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                walk(root, &p, out);
            } else {
                let key = p
                    .strip_prefix(root)
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .replace('\\', "/");
                out.insert(key, std::fs::read(&p).unwrap());
            }
        }
    }
    let mut out = BTreeMap::new();
    walk(dir, dir, &mut out);
    out
}

fn mem_objects(mem: &MemoryBlobStore) -> BTreeMap<String, Vec<u8>> {
    mem.keys()
        .into_iter()
        .map(|k| {
            let b = block_on(mem.get(&k, None)).unwrap().unwrap();
            (k, b)
        })
        .collect()
}

/// The objects must be the same keys with the same bytes.
fn assert_same_objects(
    name: &str,
    want: &BTreeMap<String, Vec<u8>>,
    got: &BTreeMap<String, Vec<u8>>,
) {
    let mut diffs = Vec::new();
    for (k, w) in want {
        match got.get(k) {
            None => diffs.push(format!("{k}: missing")),
            Some(g) if g != w => diffs.push(if k.ends_with(".json") {
                format!(
                    "{k}: differs\n  want {}\n  got  {}",
                    String::from_utf8_lossy(w),
                    String::from_utf8_lossy(g)
                )
            } else {
                format!("{k}: differs ({} bytes, want {})", g.len(), w.len())
            }),
            _ => {}
        }
    }
    for k in got.keys() {
        if !want.contains_key(k) {
            diffs.push(format!("{k}: not in the TypeScript fixture"));
        }
    }
    assert!(
        diffs.is_empty(),
        "{name}: {} objects differ:\n{}",
        diffs.len(),
        diffs.join("\n")
    );
}

fn notes(a: usize, b: usize) -> Vec<usize> {
    (a..b).collect()
}

fn put_notes(w: &Writer, ns: &[usize]) {
    let langs = ["en", "fr", "de"];
    block_on(
        w.upsert(UpsertInput {
            keys: Some(ns.iter().map(|i| format!("notes/{i:03}.md")).collect()),
            texts: Some(ns.iter().map(|&i| Some(text_of(i))).collect()),
            metas: Some(
                ns.iter()
                    .map(|i| Some(format!("{{\"title\":\"Note {i}\"}}")))
                    .collect(),
            ),
            attrs: Some(
                ns.iter()
                    .map(|i| {
                        json(&format!(
                            "{{\"lang\":\"{}\",\"year\":{}}}",
                            langs[i % 3],
                            2000 + i % 25
                        ))
                    })
                    .collect(),
            ),
            ..UpsertInput::default()
        }),
    )
    .unwrap();
}

/// `lexical` of `read-fixtures.test.ts`: keys, chunks, deletes by key and by id, a partial segment compaction.
fn build_lexical(store: Arc<MemoryBlobStore>) {
    let opts = fixture_options();
    block_on(create_lexical_generation(
        store.as_ref(),
        &CreateLexicalOptions {
            gen: "lx".into(),
            lex: json(r#"{"text":true,"bucketTerms":4,"bucketDocs":4,"bucketKeys":4,"tokenizer":{"stemmer":"english","stopwords":"en"},"defaults":{"recallK":20}}"#),
            ..CreateLexicalOptions::default()
        },
        &opts,
    ))
    .unwrap();
    let w = Writer::new(store.clone(), "lx", opts);
    block_on(w.configure_attrs(&json(
        r#"{"lang":{"values":["en","fr","de"]},"year":{"bits":7,"min":1970}}"#,
    )))
    .unwrap();
    put_notes(&w, &notes(0, 30));
    put_notes(&w, &notes(30, 45));
    let handbook = |text: &str, meta: &str, year: u32| UpsertInput {
        keys: Some(vec!["handbook.md".into()]),
        texts: Some(vec![Some(text.into())]),
        metas: Some(vec![Some(meta.into())]),
        attrs: Some(vec![json(&format!("{{\"lang\":\"en\",\"year\":{year}}}"))]),
        chunk: Some(ChunkOptions {
            words: 10,
            overlap: 3,
        }),
        ..UpsertInput::default()
    };
    block_on(w.upsert(handbook(LONG, "Handbook", 2024))).unwrap();
    put_notes(&w, &notes(45, 60));
    block_on(w.delete_keys(&["notes/003.md".into(), "notes/031.md".into()])).unwrap();
    put_notes(&w, &[5, 32, 61]);
    let c = block_on(w.compact_segments(Some(9000))).unwrap();
    assert!(c.merged >= 2, "a partial compaction: {c:?}");
    put_notes(&w, &notes(62, 70));
    block_on(w.upsert(handbook(&LONG[..90], "Handbook v2", 2025))).unwrap();
    let ix = block_on(Index::open(store.clone(), OpenOptions::default())).unwrap();
    let id = block_on(ix.resolve_keys(&["notes/010.md".into()])).unwrap()["notes/010.md"];
    block_on(w.delete_ids(&[id])).unwrap();
}

/// `unikeys`: keys whose UTF-8 and UTF-16 orders differ, in two segments.
fn build_unikeys(store: Arc<MemoryBlobStore>) {
    let opts = fixture_options();
    block_on(create_lexical_generation(
        store.as_ref(),
        &CreateLexicalOptions {
            gen: "uk".into(),
            lex: json(r#"{"text":true,"bucketKeys":2}"#),
            ..CreateLexicalOptions::default()
        },
        &opts,
    ))
    .unwrap();
    let w = Writer::new(store.clone(), "uk", opts);
    let put = |keys: [&str; 3], texts: [&str; 3]| {
        block_on(w.upsert(UpsertInput {
            keys: Some(keys.iter().map(|k| k.to_string()).collect()),
            texts: Some(texts.iter().map(|t| Some(t.to_string())).collect()),
            ..UpsertInput::default()
        }))
        .unwrap();
    };
    put(
        ["k/a", "k/\u{FF3A}", "k/b"],
        ["alpha wide", "zulu wide", "bravo"],
    );
    put(
        ["k/\u{1F600}", "k/c", "k/\u{E9}"],
        ["smile wide", "charlie", "accent"],
    );
}

/// `edges`: edges written with their documents and alone, and both compactions.
fn build_edges(store: Arc<MemoryBlobStore>) {
    let opts = fixture_options();
    block_on(create_lexical_generation(
        store.as_ref(),
        &CreateLexicalOptions {
            gen: "ed".into(),
            lex: json(r#"{"text":true,"bucketKeys":4}"#),
            ..CreateLexicalOptions::default()
        },
        &opts,
    ))
    .unwrap();
    let w = Writer::new(store.clone(), "ed", opts);
    let k = |i: usize| match i % 7 {
        3 => format!("n/\u{FF3A}{i}"),
        5 => format!("n/\u{1F600}{i}"),
        _ => format!("n/{i}.md"),
    };
    let keys = |is: &[usize]| Some(is.iter().map(|&i| k(i)).collect::<Vec<_>>());
    let edge = |kind: &str, target: String, meta: Option<String>| Edge {
        kind: kind.into(),
        target,
        meta,
    };
    let of = |i: usize| {
        let meta = (i % 3 != 0).then(|| format!("line {}", i % 4));
        let mut out = vec![
            edge("cites", k((i * 7 + 1) % 60), meta),
            edge("part-of", "hub".into(), None),
        ];
        if i % 2 == 1 {
            out.push(edge("cites", k((i * 3) % 60), None));
            out.push(edge(
                "same-as",
                format!("https://example.com/{}", i % 5),
                None,
            ));
        }
        out
    };
    let up = |input: UpsertInput| block_on(w.upsert(input)).unwrap();
    let put = |is: Vec<usize>| {
        up(UpsertInput {
            keys: keys(&is),
            texts: Some(is.iter().map(|&i| Some(text_of(i))).collect()),
            edges: Some(
                is.iter()
                    .map(|&i| if i % 10 == 9 { Vec::new() } else { of(i) })
                    .collect(),
            ),
            ..UpsertInput::default()
        })
    };
    let relink = |is: &[usize], edges: Vec<Vec<Edge>>| {
        up(UpsertInput {
            keys: keys(is),
            edges: Some(edges),
            scope: UpsertScope::Edges,
            ..UpsertInput::default()
        })
    };
    let text = |is: &[usize], texts: &[&str], scope| {
        up(UpsertInput {
            keys: keys(is),
            texts: Some(texts.iter().map(|t| Some(t.to_string())).collect()),
            scope,
            ..UpsertInput::default()
        })
    };
    put((0..30).collect());
    put((30..60).collect());
    relink(
        &[4, 5, 6],
        vec![
            vec![edge("cites", k(50), Some("new".into()))],
            Vec::new(),
            of(6),
        ],
    );
    text(
        &[7, 8],
        &["seven again", "eight again"],
        UpsertScope::Lexical,
    );
    text(&[11], &["eleven has none"], UpsertScope::Both);
    relink(&[12], vec![Vec::new()]);
    block_on(w.delete_keys(&[k(20), k(33)])).unwrap();
    block_on(w.compact_segments(Some(4000))).unwrap();
    block_on(w.compact_segments(None)).unwrap();
    relink(
        &[0, 1],
        vec![vec![edge("cites", "hub".into(), None)], of(2)],
    );
}

#[test]
fn the_rust_writer_writes_the_bytes_of_the_typescript_writer() {
    for (name, build) in [
        ("lexical", build_lexical as fn(Arc<MemoryBlobStore>)),
        ("unikeys", build_unikeys),
        ("edges", build_edges),
    ] {
        let mem = Arc::new(MemoryBlobStore::new());
        build(mem.clone());
        let want = dir_objects(&root().join(name));
        let got = mem_objects(&mem);
        assert_same_objects(name, &want, &got);
        eprintln!("write parity: {name}: {} objects equal", want.len());
    }
}

/// The `rng` of `sdk/ts/test/helpers.ts` (mulberry32).
fn rng(seed: u32) -> impl FnMut() -> f64 {
    let mut s = seed;
    move || {
        s = s.wrapping_add(0x6d2b_79f5);
        let mut t = s;
        t = (t ^ (t >> 15)).wrapping_mul(t | 1);
        t ^= t.wrapping_add((t ^ (t >> 7)).wrapping_mul(t | 61));
        f64::from(t ^ (t >> 14)) / 4_294_967_296.0
    }
}

fn gaussian(r: &mut impl FnMut() -> f64) -> f64 {
    (-2.0 * (r() + 1e-12).ln()).sqrt() * (2.0 * std::f64::consts::PI * r()).cos()
}

/// `unitRows` of the helpers.
fn unit_rows(
    n: usize,
    dim: usize,
    r: &mut impl FnMut() -> f64,
    centers: Option<&[f32]>,
    spread: f64,
) -> Vec<f32> {
    let mut out = vec![0f32; n * dim];
    for i in 0..n {
        let c = centers.map(|cs| (r() * (cs.len() / dim) as f64).floor() as usize);
        let mut ss = 0.0;
        for d in 0..dim {
            let v = match (c, centers) {
                (Some(c), Some(cs)) => gaussian(r) * spread + f64::from(cs[c * dim + d]),
                _ => gaussian(r),
            };
            out[i * dim + d] = v as f32;
            ss += v * v;
        }
        let inv = 1.0 / ss.sqrt();
        for d in 0..dim {
            out[i * dim + d] = (f64::from(out[i * dim + d]) * inv) as f32;
        }
    }
    out
}

/// The dense side: the whole of `sq4` of `read-fixtures.test.ts`. It starts with `createGeneration` (one cell, format
/// 2) and two keyed upserts with vectors, texts, metas, attrs and payloads; compactions split its one cell; then come
/// more upserts, scoped ones, a delete by key, and a delete that commits while a compaction runs. The Rust writer
/// writes every object of it with the bytes of the TypeScript writer: the manifests, the slabs and their table, the
/// means, the delta segments, the segments and the tombstone sets.
#[test]
fn a_dense_generation_with_its_compactions_has_the_typescript_bytes() {
    use thread_sdk::{create_generation, CompactOptions, CompactOutcome, CreateGenerationOptions};
    const DIM: usize = 8;
    let mem = Arc::new(MemoryBlobStore::new());
    let opts = fixture_options();
    block_on(create_generation(
        mem.as_ref(),
        &CreateGenerationOptions {
            gen: "sq".into(),
            dim: Some(DIM as u32),
            lex: Some(json("{}")),
            attrs: Some(json(r#"{"tag":{"bits":4}}"#)),
            defaults: Some(json(r#"{"nprobe":4,"rerank":30}"#)),
            compaction: Some(json(r#"{"maxCellEntries":40}"#)),
            ..CreateGenerationOptions::default()
        },
        &opts,
    ))
    .unwrap();
    let mut r = rng(77);
    let centers = unit_rows(5, DIM, &mut r, None, 0.5);
    let v = unit_rows(160, DIM, &mut r, Some(&centers), 0.35);
    let vectors = |ids: std::ops::Range<usize>| {
        Some(
            ids.map(|i| Some(v[i * DIM..(i + 1) * DIM].to_vec()))
                .collect::<Vec<_>>(),
        )
    };
    let keys = |ids: &[usize]| Some(ids.iter().map(|i| format!("v/{i}")).collect::<Vec<_>>());
    let tag = |i: usize| json(&format!("{{\"tag\":{}}}", i % 16));
    let w = Writer::new(mem.clone(), "sq", opts.clone());
    let put = |a: usize, b: usize| {
        block_on(w.upsert(UpsertInput {
            keys: keys(&(a..b).collect::<Vec<_>>()),
            vectors: vectors(a..b),
            texts: Some((a..b).map(|i| Some(text_of(i))).collect()),
            metas: Some((a..b).map(|i| Some(format!("meta {i}"))).collect()),
            attrs: Some((a..b).map(tag).collect()),
            payloads: Some((a..b).map(|i| format!("pl{i}").into_bytes()).collect()),
            ..UpsertInput::default()
        }))
        .unwrap()
    };
    put(0, 60);
    put(60, 120);
    let force = CompactOptions {
        force: true,
        ..CompactOptions::default()
    };
    let mut splits = Vec::new();
    loop {
        let c = block_on(w.compact(&force)).unwrap();
        assert_eq!(c.outcome, CompactOutcome::Committed);
        splits.push(c.splits.len());
        if !c.more {
            break;
        }
    }
    assert_eq!(splits, [1, 2, 1], "the one cell became five");
    put(120, 150);
    block_on(w.upsert(UpsertInput {
        keys: keys(&[3, 4]),
        vectors: vectors(150..152),
        attrs: Some(vec![tag(3), tag(4)]),
        scope: UpsertScope::Dense,
        ..UpsertInput::default()
    }))
    .unwrap();
    let some = |t: [&str; 2]| Some(t.iter().map(|t| Some(t.to_string())).collect::<Vec<_>>());
    block_on(w.upsert(UpsertInput {
        keys: keys(&[5, 130]),
        texts: some(["renamed five galaxy", "renamed one thirty galaxy"]),
        metas: some(["m5b", "m130b"]),
        scope: UpsertScope::Lexical,
        ..UpsertInput::default()
    }))
    .unwrap();
    block_on(w.delete_keys(&keys(&[6, 125]).unwrap())).unwrap();
    put(152, 160);
    // A delete that commits while the compaction runs.
    let ids = {
        let ix = block_on(Index::open(mem.clone(), OpenOptions::default())).unwrap();
        let found = block_on(ix.resolve_keys(&keys(&[153, 156, 40]).unwrap())).unwrap();
        found.into_values().collect::<Vec<u32>>()
    };
    let racing = Writer::new(
        mem.clone(),
        "sq",
        WriterOptions {
            committer: Some(Arc::new(DeleteFirst {
                ids: std::sync::Mutex::new(Some(ids)),
                on: Writer::new(mem.clone(), "sq", opts.clone()),
            })),
            ..opts
        },
    );
    let c = block_on(racing.compact(&force)).unwrap();
    assert_eq!((c.base_rev, c.parent_rev, c.rev), (Some(10), Some(11), 12));
    assert_eq!(c.conflicts, 1);

    let mut got = mem_objects(&mem);
    // The record of the runs has their times; the fixture does not have it.
    let last = got
        .remove("idx/sq/compact.last.json")
        .expect("the runs are recorded");
    let last: serde_json::Value = serde_json::from_slice(&last).unwrap();
    assert_eq!(last["recent"].as_array().unwrap().len(), 4);
    assert_eq!(last["last"]["outcome"], "committed");
    // Here the delete commits after the compaction read the head for its commit, so the compaction wrote a table for
    // the revision that it lost. In the fixture's build the delete commits before that read.
    assert!(got.remove("idx/sq/slabs.11.json").is_some());
    assert_same_objects("sq4", &dir_objects(&root().join("sq4")), &got);
    eprintln!("write parity: sq4: {} objects equal", got.len());
}

/// Deletes ids on another writer just before the first commit it sees, then commits on the store.
struct DeleteFirst {
    ids: std::sync::Mutex<Option<Vec<u32>>>,
    on: Writer,
}

impl Committer for DeleteFirst {
    fn commit<'a>(
        &'a self,
        store: &'a dyn BlobStore,
        commit: &'a Commit,
    ) -> BoxFuture<'a, thread_sdk::Result<CommitOutcome>> {
        Box::pin(async move {
            let ids = self.ids.lock().unwrap().take();
            if let Some(ids) = ids {
                self.on.delete_ids(&ids).await?;
            }
            StoreCommitter.commit(store, commit).await
        })
    }
}
