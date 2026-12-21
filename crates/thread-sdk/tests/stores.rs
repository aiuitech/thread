//! The stores of the crate behave the same: whole objects, ranges, sizes, listings, missing objects and bad keys.

use std::sync::Arc;

use thread_sdk::{
    block_on, BlobStore, ByteRange, CountingBlobStore, DirBlobStore, MemoryBlobStore,
    PrefixedBlobStore, StoreError,
};

fn check(store: &dyn BlobStore) {
    let r = |o, l| ByteRange::new(o, l);
    assert_eq!(
        block_on(store.get("a/b.bin", None)).unwrap().unwrap(),
        b"0123456789"
    );
    assert_eq!(
        block_on(store.get("a/b.bin", Some(r(2, 3))))
            .unwrap()
            .unwrap(),
        b"234"
    );
    assert_eq!(
        block_on(store.get("a/b.bin", Some(r(10, 0))))
            .unwrap()
            .unwrap(),
        b""
    );
    assert!(matches!(
        block_on(store.get("a/b.bin", Some(r(8, 3)))),
        Err(StoreError::OutOfRange { size: 10, .. })
    ));
    assert_eq!(block_on(store.get("a/none", None)).unwrap(), None);
    assert_eq!(block_on(store.head("a/b.bin")).unwrap().unwrap().size, 10);
    assert_eq!(block_on(store.head("a/none")).unwrap(), None);
    if let Some(f) = store.get_ranges("a/b.bin", &[r(0, 2), r(5, 1)]) {
        assert_eq!(
            block_on(f).unwrap().unwrap(),
            vec![b"01".to_vec(), b"5".to_vec()]
        );
    }
    let listed = block_on(store.list("a/").expect("lists")).unwrap();
    assert_eq!(
        listed,
        vec!["a/b.bin".to_string(), "a/c/d.json".to_string()]
    );
}

fn fill(mem: &MemoryBlobStore, prefix: &str) {
    mem.insert(format!("{prefix}a/b.bin"), b"0123456789".to_vec());
    mem.insert(format!("{prefix}a/c/d.json"), b"{}".to_vec());
    mem.insert(format!("{prefix}z"), b"z".to_vec());
}

#[test]
fn memory_store() {
    let mem = MemoryBlobStore::new();
    fill(&mem, "");
    check(&mem);
}

#[test]
fn directory_store() {
    let dir = std::env::temp_dir().join(format!("thread-sdk-stores-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("a/c")).unwrap();
    std::fs::write(dir.join("a/b.bin"), b"0123456789").unwrap();
    std::fs::write(dir.join("a/c/d.json"), b"{}").unwrap();
    std::fs::write(dir.join("z"), b"z").unwrap();
    let store = DirBlobStore::new(&dir);
    check(&store);
    // A key never leaves the directory.
    for bad in ["", "/abs", "../escape", "a/../../b", "a//b"] {
        assert!(
            matches!(block_on(store.get(bad, None)), Err(StoreError::BadKey(_))),
            "{bad:?}"
        );
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn prefixed_and_counting_stores() {
    let mem = MemoryBlobStore::new();
    fill(&mem, "t/1/");
    fill(&mem, "t/2/");
    let counted = Arc::new(CountingBlobStore::new(PrefixedBlobStore::new(mem, "t/1")));
    check(counted.as_ref());
    let c = counted.counts();
    assert!(c.requests > 0 && c.gets > 0 && c.heads == 2 && c.lists == 1 && c.multi_range == 1);
}

/// A store that returns ranges that do not start at 0 one byte short.
struct ShortRanges(DirBlobStore);

impl BlobStore for ShortRanges {
    fn get<'a>(
        &'a self,
        key: &'a str,
        range: Option<ByteRange>,
    ) -> thread_sdk::BoxFuture<'a, thread_sdk::StoreResult<Option<Vec<u8>>>> {
        Box::pin(async move {
            let mut b = self.0.get(key, range).await?;
            if let (Some(b), Some(r)) = (b.as_mut(), range) {
                if r.offset > 0 && !b.is_empty() {
                    b.pop();
                }
            }
            Ok(b)
        })
    }
    fn head<'a>(
        &'a self,
        key: &'a str,
    ) -> thread_sdk::BoxFuture<'a, thread_sdk::StoreResult<Option<thread_sdk::ObjectHead>>> {
        self.0.head(key)
    }
}

/// A store that answers a range short makes the rerank phase fail with an error, not a panic.
#[test]
fn a_short_range_is_an_error() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../sdk/ts/test/fixtures/read/sq4");
    let ix = block_on(thread_sdk::Index::open(
        Arc::new(ShortRanges(DirBlobStore::new(dir))),
        thread_sdk::OpenOptions::default(),
    ))
    .unwrap();
    let v = [0.3f32, -0.2, 0.5, 0.1, -0.4, 0.2, 0.6, -0.1];
    let o = thread_sdk::QueryOptions {
        rerank: Some(20),
        ..Default::default()
    };
    let err = block_on(ix.query(&v, &o)).unwrap_err();
    assert_eq!(err.kind, thread_sdk::ErrorKind::Corrupt, "{err:?}");
}

/// Writes: a plain put replaces, a create-only put refuses an existing key, a compare-and-swap needs the etag of
/// the object, and a delete removes (a missing object is not an error).
fn check_writes(store: &dyn BlobStore) {
    use thread_sdk::PutOptions;
    let put =
        |k: &'static str, d: &'static [u8], o: PutOptions| block_on(store.put(k, d, o)).unwrap();
    let h1 = put(
        "w/a.json",
        b"{\"v\":1}",
        PutOptions::if_absent().with_content_type("application/json"),
    )
    .expect("created");
    assert_eq!(h1.size, 7);
    assert_eq!(
        block_on(store.head("w/a.json")).unwrap().unwrap().etag,
        h1.etag
    );
    assert!(
        put("w/a.json", b"{\"v\":2}", PutOptions::if_absent()).is_none(),
        "create-only refuses an existing key"
    );
    assert_eq!(
        block_on(store.get("w/a.json", None)).unwrap().unwrap(),
        b"{\"v\":1}"
    );
    assert!(
        put("w/a.json", b"{\"v\":3}", PutOptions::if_match("nope")).is_none(),
        "a wrong etag"
    );
    assert!(
        put("w/none.json", b"x", PutOptions::if_match(h1.etag.clone())).is_none(),
        "a missing object"
    );
    let h2 = put(
        "w/a.json",
        b"{\"v\":4}",
        PutOptions::if_match(h1.etag.clone()),
    )
    .expect("swapped");
    assert_ne!(h2.etag, h1.etag);
    assert!(
        put(
            "w/a.json",
            b"{\"v\":5}",
            PutOptions::if_match(h1.etag.clone())
        )
        .is_none(),
        "a stale etag"
    );
    assert_eq!(
        block_on(store.get("w/a.json", None)).unwrap().unwrap(),
        b"{\"v\":4}"
    );
    put("w/a.json", b"{\"v\":6}", PutOptions::default()).expect("a plain put replaces");
    assert_eq!(
        block_on(store.get("w/a.json", None)).unwrap().unwrap(),
        b"{\"v\":6}"
    );
    put("w/deep/b.bin", b"bb", PutOptions::default()).expect("a new key");
    let mut listed = block_on(store.list("w/").expect("lists")).unwrap();
    listed.sort();
    assert_eq!(
        listed,
        vec!["w/a.json".to_string(), "w/deep/b.bin".to_string()]
    );
    block_on(store.delete("w/a.json")).unwrap();
    block_on(store.delete("w/a.json")).unwrap();
    assert_eq!(block_on(store.get("w/a.json", None)).unwrap(), None);
}

#[test]
fn writes_to_memory_directory_and_prefixed_stores() {
    check_writes(&MemoryBlobStore::new());
    let dir = std::env::temp_dir().join(format!("thread-sdk-writes-{}", std::process::id()));
    check_writes(&DirBlobStore::new(&dir));
    std::fs::remove_dir_all(&dir).unwrap();
    let mem = MemoryBlobStore::new();
    let counted = CountingBlobStore::new(PrefixedBlobStore::new(mem.clone(), "t/1"));
    check_writes(&counted);
    assert!(
        mem.keys().iter().all(|k| k.starts_with("t/1/")),
        "{:?}",
        mem.keys()
    );
    let c = counted.counts();
    assert_eq!(
        (c.puts, c.conditional_puts, c.refused_puts, c.deletes),
        (8, 6, 4, 2)
    );
    assert_eq!(c.bytes_written, 7 + 7 + 7 + 2);
}

/// The read-only default of the trait refuses writes.
#[test]
fn a_store_without_writes_refuses() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../sdk/ts/test/fixtures/read/sq4");
    let s = ShortRanges(DirBlobStore::new(dir));
    assert_eq!(
        block_on(s.put("x", b"y", Default::default())),
        Err(StoreError::ReadOnly)
    );
    assert_eq!(block_on(s.delete("x")), Err(StoreError::ReadOnly));
}

/// The folder store's staging stays out of the key space, and a refused put leaves no trace.
#[test]
fn directory_store_writes_leave_other_keys_alone() {
    use thread_sdk::PutOptions;
    let dir = std::env::temp_dir().join(format!("thread-sdk-staging-{}", std::process::id()));
    let s = DirBlobStore::new(&dir);
    let put = |k: &'static str, o: PutOptions| block_on(s.put(k, b"data", o));
    // Objects whose names look like temporary files are ordinary objects.
    for k in [".x.0.tmp", "w/.draft.tmp"] {
        assert!(put(k, PutOptions::default()).unwrap().is_some());
    }
    assert!(put("w/x", PutOptions::if_match("missing"))
        .unwrap()
        .is_none());
    assert_eq!(block_on(s.get(".x.0.tmp", None)).unwrap().unwrap(), b"data");
    let mut listed = block_on(s.list("").unwrap()).unwrap();
    listed.sort();
    assert_eq!(
        listed,
        vec![".x.0.tmp".to_string(), "w/.draft.tmp".to_string()]
    );
    // Staging names are not keys (in any letter case); a name merely like them is.
    for bad in ["w/.x.thread-put-1-0", ".X.THREAD-PUT-12-3"] {
        assert!(
            matches!(put(bad, PutOptions::default()), Err(StoreError::BadKey(_))),
            "{bad}"
        );
    }
    assert!(put(".thread-staging", PutOptions::default())
        .unwrap()
        .is_some());
    assert!(put("w/.x.thread-put-1", PutOptions::default())
        .unwrap()
        .is_some());
    // A put never leaves its staging file behind.
    let mut files: Vec<String> = std::fs::read_dir(dir.join("w"))
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    files.sort();
    assert_eq!(files, vec![".draft.tmp", ".x.thread-put-1"]);
    // Both conditions together never hold, and nothing is written.
    let both = PutOptions {
        if_absent: true,
        if_match: Some("e".into()),
        content_type: None,
    };
    assert!(put("both", both).unwrap().is_none());
    assert_eq!(block_on(s.head("both")).unwrap(), None);
    // A refused compare-and-swap makes no directory: a create-only put of that name still works.
    assert!(put("a/b", PutOptions::if_match("missing"))
        .unwrap()
        .is_none());
    assert_eq!(block_on(s.head("a")).unwrap(), None);
    assert!(put("a", PutOptions::if_absent()).unwrap().is_some());
    // After a delete, an emptied directory's name can become an object.
    assert!(put("d/e/f", PutOptions::default()).unwrap().is_some());
    block_on(s.delete("d/e/f")).unwrap();
    assert!(put("d", PutOptions::if_absent()).unwrap().is_some());
    std::fs::remove_dir_all(&dir).unwrap();
}
