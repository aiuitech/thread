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
    // No key is reserved for staging: names like the staging names of earlier versions are ordinary objects.
    for k in ["w/.x.thread-put-1-0", ".thread-staging"] {
        assert!(put(k, PutOptions::default()).unwrap().is_some(), "{k}");
        assert_eq!(block_on(s.get(k, None)).unwrap().unwrap(), b"data");
    }
    // A put never leaves its staging file behind.
    let mut files: Vec<String> = std::fs::read_dir(dir.join("w"))
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    files.sort();
    assert_eq!(files, vec![".draft.tmp", ".x.thread-put-1-0"]);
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

/// A fresh folder for a test's store.
fn temp_dir(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("thread-sdk-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The staging name does not grow with the object's: a name of 255 bytes, the longest a file can have, is put.
#[test]
fn directory_store_puts_the_longest_name() {
    let dir = temp_dir("longest");
    let s = DirBlobStore::new(&dir);
    let key = format!("w/{}", "n".repeat(255));
    assert!(block_on(s.put(&key, b"data", Default::default()))
        .unwrap()
        .is_some());
    assert_eq!(block_on(s.get(&key, None)).unwrap().unwrap(), b"data");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A staging file that a killed put left is not listed, and does not stop a put.
#[cfg(unix)]
#[test]
fn a_staging_file_left_behind_is_not_an_object() {
    let dir = temp_dir("left");
    let s = DirBlobStore::new(&dir);
    for n in 0..8 {
        let name = format!(".thread-put\\{}-{n}", std::process::id());
        std::fs::write(dir.join(name), b"half").unwrap();
    }
    block_on(s.put("x", b"data", Default::default())).unwrap();
    assert_eq!(block_on(s.list("").unwrap()).unwrap(), vec!["x"]);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A delete in another process removes the directories it empties. A put into such a directory still succeeds.
#[test]
fn a_put_survives_the_removal_of_its_empty_directory() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let dir = temp_dir("race");
    let s = DirBlobStore::new(&dir);
    let stop = Arc::new(AtomicBool::new(false));
    // The other process puts and deletes an object of its own in the same directory. It does not take the store's
    // lock, which is of this process only.
    let other = {
        let (stop, d) = (stop.clone(), dir.join("d"));
        std::thread::spawn(move || {
            let mut removed = 0;
            while !stop.load(Ordering::Relaxed) {
                let e = d.join("e");
                let _ = std::fs::create_dir_all(&e);
                let _ = std::fs::write(e.join("g"), b"other");
                let _ = std::fs::remove_file(e.join("g"));
                removed += usize::from(std::fs::remove_dir(&e).is_ok());
                let _ = std::fs::remove_dir(&d);
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
            removed
        })
    };
    let failed: Vec<_> = (0..200)
        .filter_map(|_| {
            let r = block_on(s.put("d/e/f", b"data", Default::default()));
            block_on(s.delete("d/e/f")).unwrap();
            r.err()
        })
        .collect();
    stop.store(true, Ordering::Relaxed);
    let removed = other.join().unwrap();
    assert!(removed > 0, "the other process removed no directory");
    assert!(
        failed.is_empty(),
        "{} puts failed: {:?}",
        failed.len(),
        failed.first()
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A key below an object is a missing object, and a listing below it is empty, as in the memory store. The folder
/// cannot hold both, so a put there is an error.
#[test]
fn a_key_below_an_object_is_missing() {
    let dir = temp_dir("below");
    let folder = DirBlobStore::new(&dir);
    let mem = MemoryBlobStore::new();
    for s in [&folder as &dyn BlobStore, &mem] {
        block_on(s.put("a", b"data", Default::default())).unwrap();
        assert_eq!(block_on(s.get("a/b", None)).unwrap(), None);
        assert_eq!(block_on(s.head("a/b")).unwrap(), None);
        assert_eq!(
            block_on(s.list("a/").unwrap()).unwrap(),
            Vec::<String>::new()
        );
        block_on(s.delete("a/b")).unwrap();
        assert_eq!(block_on(s.get("a", None)).unwrap().unwrap(), b"data");
    }
    let put = block_on(folder.put("a/b/c", b"data", Default::default()));
    assert!(matches!(put, Err(StoreError::Io(_))), "{put:?}");
    assert_eq!(block_on(folder.list("").unwrap()).unwrap(), vec!["a"]);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A store whose multi-range reads answer wrong: a range too few, or each range one byte short.
struct WrongRanges {
    inner: DirBlobStore,
    too_few: bool,
}

impl BlobStore for WrongRanges {
    fn get<'a>(
        &'a self,
        key: &'a str,
        range: Option<ByteRange>,
    ) -> thread_sdk::BoxFuture<'a, thread_sdk::StoreResult<Option<Vec<u8>>>> {
        self.inner.get(key, range)
    }
    fn head<'a>(
        &'a self,
        key: &'a str,
    ) -> thread_sdk::BoxFuture<'a, thread_sdk::StoreResult<Option<thread_sdk::ObjectHead>>> {
        self.inner.head(key)
    }
    fn get_ranges<'a>(
        &'a self,
        key: &'a str,
        ranges: &'a [ByteRange],
    ) -> Option<thread_sdk::BoxFuture<'a, thread_sdk::StoreResult<Option<Vec<Vec<u8>>>>>> {
        let read = self.inner.get_ranges(key, ranges)?;
        Some(Box::pin(async move {
            let mut got = read.await?;
            if let Some(got) = got.as_mut() {
                if self.too_few {
                    got.pop();
                } else {
                    got.iter_mut().for_each(|b| {
                        b.pop();
                    });
                }
            }
            Ok(got)
        }))
    }
}

/// Payload reads check what the store returns: a wrong answer is an error, not a truncated or missing payload.
/// With rerank 0 the payloads are the only multi-range reads.
#[test]
fn wrong_payload_ranges_are_an_error() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../sdk/ts/test/fixtures/read/sq4");
    let v = [0.3f32, -0.2, 0.5, 0.1, -0.4, 0.2, 0.6, -0.1];
    let o = thread_sdk::QueryOptions {
        top_k: Some(20),
        rerank: Some(0),
        return_payload: true,
        ..Default::default()
    };
    for (too_few, says) in [(true, "ranges, expected"), (false, "bytes for the range")] {
        let inner = DirBlobStore::new(&dir);
        let ix = block_on(thread_sdk::Index::open(
            Arc::new(WrongRanges { inner, too_few }),
            thread_sdk::OpenOptions::default(),
        ))
        .unwrap();
        let err = block_on(ix.query(&v, &o)).unwrap_err();
        assert_eq!(err.kind, thread_sdk::ErrorKind::Corrupt, "{err:?}");
        assert!(err.to_string().contains(says), "{err}");
    }
}
