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
