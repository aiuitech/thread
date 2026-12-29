//! The attribute filter of a keyword search on an index with updates: which segments it reads for the attribute
//! words, and that the words are those of the newest live copies.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use thread_sdk::{
    block_on, create_lexical_generation, filter_matches, BlobStore, BoxFuture, ByteRange,
    ChunkOptions, CreateLexicalOptions, Index, JsonValue, LexHit, LexSearchOptions,
    MemoryBlobStore, ObjectHead, OpenOptions, StoreResult, UpsertInput, UpsertScope, Writer,
    WriterOptions,
};

fn json(s: &str) -> JsonValue {
    JsonValue::parse(s).unwrap()
}

fn index(gen: &str) -> (Arc<MemoryBlobStore>, Writer) {
    let store = Arc::new(MemoryBlobStore::new());
    block_on(create_lexical_generation(
        store.as_ref(),
        &CreateLexicalOptions {
            gen: gen.into(),
            lex: json(r#"{"docs":true,"text":true}"#),
            ..CreateLexicalOptions::default()
        },
        &WriterOptions::default(),
    ))
    .unwrap();
    let w = Writer::new(store.clone(), gen, WriterOptions::default());
    block_on(w.configure_attrs(&json(r#"{"deleted":"bool"}"#))).unwrap();
    (store, w)
}

/// Documents `ids` with a word of their own set, a shared word, and `deleted` for the ids in `dead`.
fn docs(word: &str, ids: impl IntoIterator<Item = u32>, dead: &[u32]) -> UpsertInput {
    let ids: Vec<u32> = ids.into_iter().collect();
    UpsertInput {
        texts: Some(
            ids.iter()
                .map(|i| Some(format!("{word} shared common{}", i % 3)))
                .collect(),
        ),
        attrs: Some(
            ids.iter()
                .map(|i| json(&format!("{{\"deleted\":{}}}", dead.contains(i))))
                .collect(),
        ),
        ids: Some(ids),
        ..UpsertInput::default()
    }
}

/// Appends without a tombstone set.
fn append(input: UpsertInput) -> UpsertInput {
    UpsertInput {
        replace: Some(false),
        ..input
    }
}

/// Counts the reads of each object.
struct Spy {
    inner: Arc<MemoryBlobStore>,
    reads: Mutex<BTreeMap<String, usize>>,
}

impl Spy {
    fn count(&self, key: &str) {
        *self.reads.lock().unwrap().entry(key.into()).or_default() += 1;
    }
}

impl BlobStore for Spy {
    fn get<'a>(
        &'a self,
        key: &'a str,
        range: Option<ByteRange>,
    ) -> BoxFuture<'a, StoreResult<Option<Vec<u8>>>> {
        self.count(key);
        self.inner.get(key, range)
    }
    fn head<'a>(&'a self, key: &'a str) -> BoxFuture<'a, StoreResult<Option<ObjectHead>>> {
        self.inner.head(key)
    }
}

fn search(ix: &Index, text: &str, k: usize, filter: &[u32], depth: Option<usize>) -> Vec<LexHit> {
    let opts = LexSearchOptions {
        filter: filter.to_vec(),
        filter_depth: depth,
        ..LexSearchOptions::default()
    };
    block_on(ix.lexical_search(text, k, &opts)).unwrap().hits
}

#[test]
fn a_filter_reads_a_newer_segment_only_when_it_can_hold_another_copy() {
    let (store, w) = index("fr");
    let every_fourth = |from: u32| (from..200).step_by(4);
    for input in [
        docs("oldest", every_fourth(0), &[]),
        docs("middle", every_fourth(1), &[]),
        docs("newest", every_fourth(2), &[]),
        append(docs("appended", every_fourth(3), &[])),
    ] {
        block_on(w.upsert(input)).unwrap();
    }
    // The reads of each segment by one search on a new index that keeps no bytes.
    let reads = |text: &str, filtered: bool| -> Vec<usize> {
        let spy = Arc::new(Spy {
            inner: store.clone(),
            reads: Mutex::default(),
        });
        let opts = OpenOptions {
            lex_transient_bytes: Some(0),
            ..OpenOptions::default()
        };
        let ix = block_on(Index::open(spy.clone(), opts)).unwrap();
        let filter = ix.compile_filter(&json(r#"{"deleted":false}"#)).unwrap();
        let filter = if filtered { filter } else { Vec::new() };
        assert_eq!(search(&ix, text, 100, &filter, None).len(), 50);
        let reads = spy.reads.lock().unwrap();
        let of = |key: &str| reads.get(key).copied().unwrap_or(0);
        ix.manifest().segments.iter().map(|s| of(&s.key)).collect()
    };
    let read_for_filter = |text: &str| -> Vec<bool> {
        let plain = reads(text, false);
        let filtered = reads(text, true);
        filtered.iter().zip(plain).map(|(f, p)| *f > p).collect()
    };
    // The last segment has no tombstone set (`replace: false`), so it can hold a newer copy of any id.
    assert_eq!(read_for_filter("oldest"), [true, false, false, true]);
    assert_eq!(read_for_filter("newest"), [false, false, true, true]);
    assert_eq!(read_for_filter("appended"), [false, false, false, true]);
}

#[test]
fn a_filter_gives_what_the_newest_live_copies_say_after_updates_across_segments() {
    let (store, w) = index("fe");
    let check = |step: usize| {
        let ix = block_on(Index::open(store.clone(), OpenOptions::default())).unwrap();
        let filter = ix.compile_filter(&json(r#"{"deleted":false}"#)).unwrap();
        for text in [
            "w0",
            "w2",
            "w5 shared",
            "shared",
            "common1",
            "w1 w3 w8",
            "none",
        ] {
            let all = search(&ix, text, 1000, &[], None);
            let ids: Vec<u32> = all.iter().map(|h| h.id).collect();
            let newest = block_on(ix.docs(&ids, false)).unwrap();
            let live: Vec<LexHit> = all
                .into_iter()
                .filter(|h| {
                    let attrs = newest.get(&h.id).map_or(0, |d| d.attrs);
                    filter_matches(&filter, attrs).unwrap()
                })
                .collect();
            for (k, depth) in [(5, Some(5)), (20, None), (1000, None)] {
                assert_eq!(
                    search(&ix, text, k, &filter, depth),
                    live[..k.min(live.len())],
                    "{text}, the first {k}, after step {step}"
                );
            }
        }
    };
    let upserts = |from: usize, inputs: Vec<UpsertInput>| {
        for (i, input) in inputs.into_iter().enumerate() {
            block_on(w.upsert(input)).unwrap();
            check(from + i);
        }
    };
    upserts(
        0,
        vec![
            docs("w0", 0..60, &(0..40).collect::<Vec<_>>()),
            docs("w1", 60..90, &[]),
            // New copies, some deleted and some live again.
            docs("w2", 5..25, &[20, 21]),
            append(docs("w3", 90..120, &[95])),
            // Known ids without tombstones: two live copies, and the newest one decides.
            append(docs("w4", [1, 30, 31, 61], &[30, 61])),
        ],
    );
    block_on(w.delete_ids(&[40, 41, 100])).unwrap();
    check(5);
    upserts(
        6,
        vec![UpsertInput {
            attrs: None,
            scope: UpsertScope::Lexical,
            ..docs("w5", [42, 62, 96], &[])
        }],
    );
    let ix = block_on(Index::open(store.clone(), OpenOptions::default())).unwrap();
    let run: u64 = ix.manifest().segments[..3].iter().map(|s| s.bytes).sum();
    let merged = block_on(w.compact_segments(Some(run + 4 * 400))).unwrap();
    assert!(merged.merged >= 2);
    check(7);
    // One live copy of each again.
    upserts(8, vec![docs("w8", [1, 28, 29, 30, 31, 32, 33, 61], &[33])]);
    block_on(w.compact_segments(None)).unwrap();
    check(9);
    upserts(10, vec![docs("w0", [2, 200], &[2])]);
}

#[test]
fn a_filter_gives_what_the_newest_copy_says_after_an_upsert_that_drops_chunks_and_does_not_replace()
{
    let (store, w) = index("fk");
    let write = |word: &str, chunks: usize, deleted: bool, replace: bool| {
        let text: Vec<String> = (0..chunks).map(|i| format!("{word} c{i}")).collect();
        block_on(w.upsert(UpsertInput {
            keys: Some(vec!["p".into()]),
            texts: Some(vec![Some(text.join(" "))]),
            attrs: Some(vec![json(&format!("{{\"deleted\":{deleted}}}"))]),
            chunk: Some(ChunkOptions {
                words: 2,
                overlap: 0,
            }),
            replace: Some(replace),
            ..UpsertInput::default()
        }))
        .unwrap();
    };
    let live_and_same = |text: &str| -> usize {
        let ix = block_on(Index::open(store.clone(), OpenOptions::default())).unwrap();
        let filter = ix.compile_filter(&json(r#"{"deleted":false}"#)).unwrap();
        let mut live = search(&ix, text, 100, &[], None);
        let ids: Vec<u32> = live.iter().map(|h| h.id).collect();
        let newest = block_on(ix.docs(&ids, false)).unwrap();
        live.retain(|h| filter_matches(&filter, newest[&h.id].attrs).unwrap());
        assert_eq!(search(&ix, text, 100, &filter, None), live, "{text}");
        live.len()
    };
    let words = ["w0", "w1", "w2", "c0", "c1"];
    write("w0", 6, true, true);
    // The set of this one has the ids of the dropped chunks: as many as the segment has documents, and none of them.
    write("w1", 3, false, false);
    assert_eq!(words.map(live_and_same), [3, 3, 0, 1, 1]);
    write("w2", 1, true, false);
    for text in words {
        live_and_same(text);
    }
    write("w0", 2, false, true);
    for text in words {
        live_and_same(text);
    }
}
