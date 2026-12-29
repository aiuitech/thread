//! What a small write reads. A writer keeps the head that it opened, so the next write reads only what is new; and it
//! never trusts what it keeps over the head in the store.

use std::sync::Arc;

use thread_sdk::{
    block_on, create_generation, BlobStore, CountingBlobStore, CreateGenerationOptions, Index,
    JsonValue, MemoryBlobStore, OpenOptions, PutOptions, UpsertInput, UpsertResult, Writer,
    WriterOptions,
};

const DIM: usize = 8;

type Counted = CountingBlobStore<MemoryBlobStore>;

fn vector(i: usize) -> Vec<f32> {
    let mut v = vec![0.1; DIM];
    v[i % DIM] = 1.0;
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    v.iter().map(|x| x / n).collect()
}

fn store() -> Arc<Counted> {
    let s = Arc::new(CountingBlobStore::new(MemoryBlobStore::new()));
    let c = CreateGenerationOptions {
        gen: "g1".into(),
        dim: Some(DIM as u32),
        lex: Some(JsonValue::parse(r#"{"docs":true,"text":true}"#).unwrap()),
        ..CreateGenerationOptions::default()
    };
    block_on(create_generation(s.as_ref(), &c, &WriterOptions::default())).unwrap();
    s
}

fn writer(s: &Arc<Counted>) -> Writer {
    Writer::new(s.clone(), "g1", WriterOptions::default())
}

fn put(w: &Writer, n: std::ops::Range<usize>, word: &str) -> UpsertResult {
    let some = |f: &dyn Fn(usize) -> String| n.clone().map(|i| Some(f(i))).collect::<Vec<_>>();
    block_on(w.upsert(UpsertInput {
        keys: Some(n.clone().map(|i| format!("k/{i:02}")).collect()),
        texts: Some(some(&|i| format!("{word} text {i}"))),
        metas: Some(some(&|i| format!("meta {word} {i}"))),
        vectors: Some(n.clone().map(|i| Some(vector(i))).collect()),
        ..UpsertInput::default()
    }))
    .unwrap()
}

/// The requests of `f` that are not writes.
fn reads(s: &Counted, f: impl FnOnce()) -> u64 {
    s.reset();
    f();
    let c = s.counts();
    c.gets + c.multi_range + c.heads + c.lists
}

#[test]
fn a_small_write_reads_only_what_the_last_one_added() {
    let s = store();
    let w = writer(&s);
    put(&w, 0..20, "first");
    let mut each = Vec::new();
    for i in 0..6 {
        each.push(reads(&s, || {
            put(&w, i..i + 1, "edited");
        }));
    }
    // The pointer with its etag, twice: for the head, and before the pointer moves. The new segment and the new
    // tombstone set. Nothing grows with the number of revisions.
    assert!(each[1..].iter().all(|n| *n == 6), "{each:?}");
    // A new writer opens every segment and set, and the routing table.
    let cold = reads(&s, || {
        put(&writer(&s), 7..8, "cold");
    });
    assert!(cold > 12, "{cold}");
}

#[test]
fn a_writer_reads_through_the_index_of_its_caller() {
    let s = store();
    let w = writer(&s);
    put(&w, 0..20, "first");
    let open = OpenOptions {
        gen: Some("g1".into()),
        ..OpenOptions::default()
    };
    let mut ix = block_on(Index::open(s.clone(), open)).unwrap();
    for i in 0..5 {
        w.read_through(&ix);
        let c = reads(&s, || {
            put(&w, i..i + 1, "edited");
            ix = block_on(ix.refresh()).unwrap().expect("a new revision");
        });
        if i > 0 {
            // One read more than without the index: its look at the pointer.
            assert_eq!(c, 7, "{i}");
        }
    }
    // An index of another generation is not taken.
    let other = CreateGenerationOptions {
        gen: "g2".into(),
        dim: Some(DIM as u32),
        lex: Some(JsonValue::parse(r#"{"docs":true}"#).unwrap()),
        ..CreateGenerationOptions::default()
    };
    block_on(create_generation(
        s.as_ref(),
        &other,
        &WriterOptions::default(),
    ))
    .unwrap();
    Writer::new(s.clone(), "g2", WriterOptions::default()).read_through(&ix);
}

#[test]
fn what_a_writer_keeps_never_hides_the_write_of_another() {
    let s = store();
    let (a, b) = (writer(&s), writer(&s));
    put(&a, 0..3, "a");
    let theirs = put(&b, 3..5, "b");
    block_on(b.delete_keys(&["k/00".to_string()])).unwrap();
    // `a` keeps the head from before both.
    let mine = put(&a, 3..5, "a again");
    assert_eq!(
        mine.ids, theirs.ids,
        "the documents of the other writer are replaced, not added"
    );
    assert_eq!(mine.parent_rev, theirs.rev + 1);
    let again = put(&a, 0..1, "back");
    assert_eq!(again.allocated, 1, "a deleted key gets a new id");
    let ix = block_on(Index::open(s.clone(), OpenOptions::default())).unwrap();
    let keys: Vec<String> = (0..5).map(|i| format!("k/{i:02}")).collect();
    assert_eq!(block_on(ix.resolve_keys(&keys)).unwrap().len(), 5);
    assert_eq!(block_on(ix.vectors_since(0)).unwrap().len(), 5);
}

#[test]
fn the_names_of_a_crashed_writer_are_skipped() {
    let s = store();
    let w = writer(&s);
    let first = put(&w, 0..2, "first");
    let junk = |k: String| {
        block_on(s.put(&k, b"junk", PutOptions::if_absent()))
            .unwrap()
            .expect("free");
    };
    // It stopped after its delta, and one more after its segment.
    junk(format!("idx/g1/delta/{}.vibd", first.seq + 1));
    junk(format!("idx/g1/seg/{}.thread", first.seq + 2));
    let r = put(&w, 1..3, "second");
    assert_eq!(r.seq, first.seq + 3);
    assert_eq!(
        r.keys.delta.as_deref(),
        Some(format!("idx/g1/delta/{}.vibd", r.seq).as_str())
    );
    assert_eq!(
        r.keys.segment.as_deref(),
        Some(format!("idx/g1/seg/{}.thread", r.seq).as_str())
    );
    // A segment alone.
    junk(format!("idx/g1/seg/{}.thread", r.seq + 1));
    let r2 = block_on(w.upsert(UpsertInput {
        keys: Some(vec!["k/09".into()]),
        texts: Some(vec![Some("no vector".into())]),
        ..UpsertInput::default()
    }))
    .unwrap();
    assert_eq!(r2.seq, r.seq + 2);
    let ix = block_on(Index::open(s.clone(), OpenOptions::default())).unwrap();
    let keys: Vec<String> = [0, 1, 2, 9].iter().map(|i| format!("k/{i:02}")).collect();
    assert_eq!(block_on(ix.resolve_keys(&keys)).unwrap().len(), 4);
}
