//! Where index objects come from: the [`BlobStore`] trait and the stores of this crate.
//!
//! A store holds objects by key (`idx/current.json`, `idx/g1/manifest.3.json`, ...). The reader asks for whole
//! objects, byte ranges and sizes. It never assumes a runtime: every method returns a boxed future, and a store
//! is free to complete it on any executor (or at once, as the stores here do).

use std::collections::BTreeMap;
use std::fmt;
use std::future::Future;
use std::path::{Component, Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// A future that a store returns: boxed, `Send`, so the trait stays object safe and runtime free.
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// A byte range `[offset, offset + length)` of an object.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ByteRange {
    pub offset: u64,
    pub length: u64,
}

impl ByteRange {
    pub const fn new(offset: u64, length: u64) -> ByteRange {
        ByteRange { offset, length }
    }
    pub const fn end(&self) -> u64 {
        self.offset + self.length
    }
}

/// Size and version of an object.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjectHead {
    pub size: u64,
    /// An opaque version: it changes when the object changes. The write path compares it.
    pub etag: String,
}

/// Why a store request failed. A missing object is not an error: the read methods return `Ok(None)`.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum StoreError {
    /// A range ends past the object.
    OutOfRange {
        key: String,
        range: ByteRange,
        size: u64,
    },
    /// A key the store cannot hold (empty, absolute, `..`).
    BadKey(String),
    /// The store failed (I/O, network).
    Io(String),
    /// The store does not write (no `put` or `delete`).
    ReadOnly,
}

impl fmt::Display for StoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StoreError::OutOfRange { key, range, size } => write!(
                f,
                "{key} [{}, +{}) is outside the object ({size} bytes)",
                range.offset, range.length
            ),
            StoreError::BadKey(k) => write!(f, "bad object key {k:?}"),
            StoreError::Io(e) => write!(f, "store: {e}"),
            StoreError::ReadOnly => write!(f, "this store is read-only"),
        }
    }
}

impl std::error::Error for StoreError {}

/// The result of a store request.
pub type StoreResult<T> = Result<T, StoreError>;

/// Conditions and metadata of a [`BlobStore::put`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PutOptions {
    /// Write only if no object has the key (a create-only put).
    pub if_absent: bool,
    /// Write only if the object exists and has this etag (a compare-and-swap).
    pub if_match: Option<String>,
    /// The MIME type to store with the object, when the store keeps one.
    pub content_type: Option<String>,
}

impl PutOptions {
    /// A create-only put.
    pub fn if_absent() -> PutOptions {
        PutOptions {
            if_absent: true,
            ..PutOptions::default()
        }
    }
    /// A compare-and-swap against `etag`.
    pub fn if_match(etag: impl Into<String>) -> PutOptions {
        PutOptions {
            if_match: Some(etag.into()),
            ..PutOptions::default()
        }
    }
    pub fn with_content_type(mut self, t: &str) -> PutOptions {
        self.content_type = Some(t.to_string());
        self
    }
}

/// Objects by key, read whole or by range.
///
/// Required: [`get`](BlobStore::get) and [`head`](BlobStore::head). Optional capabilities return `None` when
/// the store does not have them, and the reader then does without:
///
/// - [`get_ranges`](BlobStore::get_ranges): several ranges of one object in one request (an HTTP multi-range
///   GET). Without it, the reader issues one `get` per range, concurrently.
/// - [`list`](BlobStore::list): the keys under a prefix. Only an open of a generation without
///   `idx/current.json` needs it.
///
/// Writes are optional too: [`put`](BlobStore::put) and [`delete`](BlobStore::delete) fail with
/// [`StoreError::ReadOnly`] unless the store has them. The writer needs `put` with both conditions
/// ([`PutOptions`]); `delete` only garbage collection needs.
///
/// A range that ends past the object is an error ([`StoreError::OutOfRange`]); a missing object is `Ok(None)`.
/// New methods are added with a default body, so a store written against this version keeps compiling.
pub trait BlobStore: Send + Sync {
    /// The object, or the bytes of `range` of it. `Ok(None)` when the object does not exist.
    fn get<'a>(
        &'a self,
        key: &'a str,
        range: Option<ByteRange>,
    ) -> BoxFuture<'a, StoreResult<Option<Vec<u8>>>>;

    /// Size and etag of the object, `Ok(None)` when it does not exist.
    fn head<'a>(&'a self, key: &'a str) -> BoxFuture<'a, StoreResult<Option<ObjectHead>>>;

    /// The bytes of each range, in order, in one request: `None` when the store cannot (the reader then calls
    /// `get` per range). The future gives `Ok(None)` when the object does not exist.
    fn get_ranges<'a>(
        &'a self,
        key: &'a str,
        ranges: &'a [ByteRange],
    ) -> Option<BoxFuture<'a, StoreResult<Option<Vec<Vec<u8>>>>>> {
        let _ = (key, ranges);
        None
    }

    /// The keys that start with `prefix`, in any order: `None` when the store cannot list.
    fn list<'a>(&'a self, prefix: &'a str) -> Option<BoxFuture<'a, StoreResult<Vec<String>>>> {
        let _ = prefix;
        None
    }

    /// Writes `data` under `key` when the conditions of `opts` hold. `Ok(Some(head))`: written, with the new
    /// object's size and etag. `Ok(None)`: a condition failed (the key exists for `if_absent`; it is missing or has
    /// another etag for `if_match`), and nothing was written. The default refuses ([`StoreError::ReadOnly`]).
    fn put<'a>(
        &'a self,
        key: &'a str,
        data: &'a [u8],
        opts: PutOptions,
    ) -> BoxFuture<'a, StoreResult<Option<ObjectHead>>> {
        let _ = (key, data, opts);
        Box::pin(async { Err(StoreError::ReadOnly) })
    }

    /// Deletes the object under `key`; a missing object is not an error. The default refuses
    /// ([`StoreError::ReadOnly`]).
    fn delete<'a>(&'a self, key: &'a str) -> BoxFuture<'a, StoreResult<()>> {
        let _ = key;
        Box::pin(async { Err(StoreError::ReadOnly) })
    }
}

impl<S: BlobStore + ?Sized> BlobStore for Arc<S> {
    fn get<'a>(
        &'a self,
        key: &'a str,
        range: Option<ByteRange>,
    ) -> BoxFuture<'a, StoreResult<Option<Vec<u8>>>> {
        (**self).get(key, range)
    }
    fn head<'a>(&'a self, key: &'a str) -> BoxFuture<'a, StoreResult<Option<ObjectHead>>> {
        (**self).head(key)
    }
    fn get_ranges<'a>(
        &'a self,
        key: &'a str,
        ranges: &'a [ByteRange],
    ) -> Option<BoxFuture<'a, StoreResult<Option<Vec<Vec<u8>>>>>> {
        (**self).get_ranges(key, ranges)
    }
    fn list<'a>(&'a self, prefix: &'a str) -> Option<BoxFuture<'a, StoreResult<Vec<String>>>> {
        (**self).list(prefix)
    }
    fn put<'a>(
        &'a self,
        key: &'a str,
        data: &'a [u8],
        opts: PutOptions,
    ) -> BoxFuture<'a, StoreResult<Option<ObjectHead>>> {
        (**self).put(key, data, opts)
    }
    fn delete<'a>(&'a self, key: &'a str) -> BoxFuture<'a, StoreResult<()>> {
        (**self).delete(key)
    }
}

fn slice_range(key: &str, data: &[u8], range: Option<ByteRange>) -> StoreResult<Vec<u8>> {
    match range {
        None => Ok(data.to_vec()),
        Some(r) => {
            let size = data.len() as u64;
            if r.offset.checked_add(r.length).is_none_or(|e| e > size) {
                return Err(StoreError::OutOfRange {
                    key: key.to_string(),
                    range: r,
                    size,
                });
            }
            Ok(data[r.offset as usize..r.end() as usize].to_vec())
        }
    }
}

fn etag_of(data: &[u8], version: u64) -> String {
    format!("{version:x}-{:x}", data.len())
}

/// FNV-1a 64 of `data` (the etag of a small file: the same bytes give the same etag).
fn fnv64(data: &[u8]) -> u64 {
    data.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
        (h ^ b as u64).wrapping_mul(0x0100_0000_01b3)
    })
}

/// Files up to this size get an etag from their content; larger ones from their modification time and size.
const DIR_HASH_ETAG_MAX: u64 = 1 << 20;

/// Serializes the conditional writes of the [`DirBlobStore`]s of this process.
static DIR_WRITES: Mutex<()> = Mutex::new(());

// ---- memory ----

/// Objects in memory (tests, and indexes a program builds or downloads itself). Cheap to clone: clones share
/// the objects.
#[derive(Clone, Default)]
pub struct MemoryBlobStore {
    objects: Arc<Mutex<BTreeMap<String, (Arc<Vec<u8>>, u64)>>>,
    version: Arc<AtomicU64>,
}

impl MemoryBlobStore {
    pub fn new() -> MemoryBlobStore {
        MemoryBlobStore::default()
    }

    /// Stores `data` under `key`, replacing any object there.
    pub fn insert(&self, key: impl Into<String>, data: impl Into<Vec<u8>>) {
        let v = self.version.fetch_add(1, Ordering::Relaxed) + 1;
        self.objects
            .lock()
            .unwrap()
            .insert(key.into(), (Arc::new(data.into()), v));
    }

    /// Removes the object under `key`.
    pub fn remove(&self, key: &str) {
        self.objects.lock().unwrap().remove(key);
    }

    /// The keys held, sorted.
    pub fn keys(&self) -> Vec<String> {
        self.objects.lock().unwrap().keys().cloned().collect()
    }

    fn object(&self, key: &str) -> Option<(Arc<Vec<u8>>, u64)> {
        self.objects.lock().unwrap().get(key).cloned()
    }
}

impl BlobStore for MemoryBlobStore {
    fn get<'a>(
        &'a self,
        key: &'a str,
        range: Option<ByteRange>,
    ) -> BoxFuture<'a, StoreResult<Option<Vec<u8>>>> {
        let r = self
            .object(key)
            .map(|(d, _)| slice_range(key, &d, range))
            .transpose();
        Box::pin(async move { r })
    }
    fn head<'a>(&'a self, key: &'a str) -> BoxFuture<'a, StoreResult<Option<ObjectHead>>> {
        let r = self.object(key).map(|(d, v)| ObjectHead {
            size: d.len() as u64,
            etag: etag_of(&d, v),
        });
        Box::pin(async move { Ok(r) })
    }
    fn get_ranges<'a>(
        &'a self,
        key: &'a str,
        ranges: &'a [ByteRange],
    ) -> Option<BoxFuture<'a, StoreResult<Option<Vec<Vec<u8>>>>>> {
        let r = self
            .object(key)
            .map(|(d, _)| {
                ranges
                    .iter()
                    .map(|r| slice_range(key, &d, Some(*r)))
                    .collect::<StoreResult<Vec<_>>>()
            })
            .transpose();
        Some(Box::pin(async move { r }))
    }
    fn list<'a>(&'a self, prefix: &'a str) -> Option<BoxFuture<'a, StoreResult<Vec<String>>>> {
        let keys: Vec<String> = self
            .objects
            .lock()
            .unwrap()
            .keys()
            .filter(|k| k.starts_with(prefix))
            .cloned()
            .collect();
        Some(Box::pin(async move { Ok(keys) }))
    }
    fn put<'a>(
        &'a self,
        key: &'a str,
        data: &'a [u8],
        opts: PutOptions,
    ) -> BoxFuture<'a, StoreResult<Option<ObjectHead>>> {
        let mut objects = self.objects.lock().unwrap();
        let cur = objects.get(key);
        let ok = match (&opts.if_match, cur) {
            _ if opts.if_absent && cur.is_some() => false,
            (Some(etag), Some((d, v))) => etag_of(d, *v) == *etag,
            (Some(_), None) => false,
            (None, _) => true,
        };
        let r = ok.then(|| {
            let v = self.version.fetch_add(1, Ordering::Relaxed) + 1;
            objects.insert(key.to_string(), (Arc::new(data.to_vec()), v));
            ObjectHead {
                size: data.len() as u64,
                etag: etag_of(data, v),
            }
        });
        drop(objects);
        Box::pin(async move { Ok(r) })
    }
    fn delete<'a>(&'a self, key: &'a str) -> BoxFuture<'a, StoreResult<()>> {
        self.remove(key);
        Box::pin(async { Ok(()) })
    }
}

// ---- directory ----

/// Objects as files under a directory: key `idx/g1/manifest.json` is the file `<root>/idx/g1/manifest.json`.
/// Reads are blocking file reads done inside the returned future (no runtime needed); run the reader on a
/// thread that may block, or wrap this store in one that moves the reads to a blocking pool.
#[derive(Clone, Debug)]
pub struct DirBlobStore {
    root: PathBuf,
}

impl DirBlobStore {
    pub fn new(root: impl Into<PathBuf>) -> DirBlobStore {
        DirBlobStore { root: root.into() }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The file of `key`; refuses keys that would leave the root.
    pub fn path(&self, key: &str) -> StoreResult<PathBuf> {
        if key.is_empty()
            || key.starts_with('/')
            || key.contains('\\')
            || key.split('/').any(is_staging_name)
        {
            return Err(StoreError::BadKey(key.to_string()));
        }
        let mut p = self.root.clone();
        for part in key.split('/') {
            let ok = !part.is_empty()
                && part != "."
                && part != ".."
                && matches!(
                    Path::new(part).components().next(),
                    Some(Component::Normal(_))
                );
            if !ok {
                return Err(StoreError::BadKey(key.to_string()));
            }
            p.push(part);
        }
        Ok(p)
    }

    fn head_now(&self, key: &str) -> StoreResult<Option<ObjectHead>> {
        use std::io::Read;
        let path = self.path(key)?;
        let io = |e: std::io::Error| StoreError::Io(format!("{key}: {e}"));
        // One handle for the size and the etag, so both describe the same version of the file.
        let mut f = match std::fs::File::open(&path) {
            Ok(f) => f,
            Err(e) if is_absent(&e) => return Ok(None),
            Err(e) => return Err(io(e)),
        };
        let m = f.metadata().map_err(io)?;
        if !m.is_file() {
            return Ok(None);
        }
        if m.len() <= DIR_HASH_ETAG_MAX {
            let mut b = Vec::with_capacity(m.len() as usize);
            f.read_to_end(&mut b).map_err(io)?;
            return Ok(Some(ObjectHead {
                size: b.len() as u64,
                etag: hash_etag(&b),
            }));
        }
        Ok(Some(ObjectHead {
            size: m.len(),
            etag: time_etag(&m),
        }))
    }

    /// Writes `data` to a new file in the directory of `path`, created exclusively (an existing file is never
    /// opened), and returns its path and the head the object will have. Its name is no key: see [`staging_name`].
    fn stage(path: &Path, data: &[u8]) -> std::io::Result<(PathBuf, ObjectHead)> {
        use std::io::{Error, ErrorKind, Write};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = path.parent().ok_or(ErrorKind::InvalidInput)?;
        for _ in 0..64 {
            let tmp = dir.join(staging_name(NEXT.fetch_add(1, Ordering::Relaxed)));
            let mut f = match std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp)
            {
                Ok(f) => f,
                Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            };
            let r = f
                .write_all(data)
                .and_then(|_| f.sync_all())
                .and_then(|_| f.metadata());
            let m = match r {
                Ok(m) => m,
                Err(e) => {
                    let _ = std::fs::remove_file(&tmp);
                    return Err(e);
                }
            };
            let etag = if m.len() <= DIR_HASH_ETAG_MAX {
                hash_etag(data)
            } else {
                time_etag(&m)
            };
            let size = data.len() as u64;
            return Ok((tmp, ObjectHead { size, etag }));
        }
        Err(Error::other("no free staging name"))
    }

    /// Makes the directory of `path` and stages `data` in it. A delete in another process can remove the directory
    /// between the two steps, because it removes the directories it empties: then both steps run again. Once the
    /// staging file exists, the directory is not empty and stays.
    fn stage_in_dir(path: &Path, data: &[u8]) -> std::io::Result<(PathBuf, ObjectHead)> {
        let mut left = STAGE_TRIES;
        loop {
            left -= 1;
            let made = path.parent().map_or(Ok(()), std::fs::create_dir_all);
            match made.and_then(|_| Self::stage(path, data)) {
                Err(e) if left > 0 && is_dir_gone(&e, path) => {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                r => return r,
            }
        }
    }

    fn put_now(
        &self,
        key: &str,
        data: &[u8],
        opts: &PutOptions,
    ) -> StoreResult<Option<ObjectHead>> {
        let path = self.path(key)?;
        let io = |e: std::io::Error| StoreError::Io(format!("{key}: {e}"));
        if opts.if_absent && opts.if_match.is_some() {
            // Both conditions cannot hold: an object that has an etag exists.
            return Ok(None);
        }
        let _guard = DIR_WRITES.lock().unwrap_or_else(|e| e.into_inner());
        // The conditions are checked before anything is written or any directory is made.
        if let Some(etag) = &opts.if_match {
            if !self.head_now(key)?.is_some_and(|h| h.etag == *etag) {
                return Ok(None);
            }
        }
        if opts.if_absent && std::fs::symlink_metadata(&path).is_ok() {
            return Ok(None);
        }
        let (tmp, head) = Self::stage_in_dir(&path, data).map_err(io)?;
        if opts.if_absent {
            // A hard link fails when the target exists: a create-only put that other processes respect too. The
            // staging file is ours (created exclusively), so it is removed either way.
            let r = std::fs::hard_link(&tmp, &path);
            let _ = std::fs::remove_file(&tmp);
            return match r {
                Ok(()) => Ok(Some(head)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Ok(None),
                Err(e) => Err(io(e)),
            };
        }
        if let Err(e) = std::fs::rename(&tmp, &path) {
            let _ = std::fs::remove_file(&tmp);
            return Err(io(e));
        }
        Ok(Some(head))
    }

    fn read(
        &self,
        key: &str,
        ranges: &[ByteRange],
        whole: bool,
    ) -> StoreResult<Option<Vec<Vec<u8>>>> {
        use std::io::{Read, Seek, SeekFrom};
        let path = self.path(key)?;
        let mut f = match std::fs::File::open(&path) {
            Ok(f) => f,
            Err(e) if is_absent(&e) => return Ok(None),
            Err(e) => return Err(StoreError::Io(format!("{key}: {e}"))),
        };
        let io = |e: std::io::Error| StoreError::Io(format!("{key}: {e}"));
        if whole {
            let mut b = Vec::new();
            f.read_to_end(&mut b).map_err(io)?;
            return Ok(Some(vec![b]));
        }
        let size = f.metadata().map_err(io)?.len();
        let mut out = Vec::with_capacity(ranges.len());
        for r in ranges {
            if r.offset.checked_add(r.length).is_none_or(|e| e > size) {
                return Err(StoreError::OutOfRange {
                    key: key.to_string(),
                    range: *r,
                    size,
                });
            }
            let mut b = vec![0u8; r.length as usize];
            f.seek(SeekFrom::Start(r.offset)).map_err(io)?;
            f.read_exact(&mut b).map_err(io)?;
            out.push(b);
        }
        Ok(Some(out))
    }
}

impl BlobStore for DirBlobStore {
    fn get<'a>(
        &'a self,
        key: &'a str,
        range: Option<ByteRange>,
    ) -> BoxFuture<'a, StoreResult<Option<Vec<u8>>>> {
        Box::pin(async move {
            let ranges: Vec<ByteRange> = range.into_iter().collect();
            Ok(self
                .read(key, &ranges, range.is_none())?
                .map(|mut v| v.pop().unwrap_or_default()))
        })
    }
    fn head<'a>(&'a self, key: &'a str) -> BoxFuture<'a, StoreResult<Option<ObjectHead>>> {
        Box::pin(async move { self.head_now(key) })
    }
    fn get_ranges<'a>(
        &'a self,
        key: &'a str,
        ranges: &'a [ByteRange],
    ) -> Option<BoxFuture<'a, StoreResult<Option<Vec<Vec<u8>>>>>> {
        Some(Box::pin(async move { self.read(key, ranges, false) }))
    }
    fn list<'a>(&'a self, prefix: &'a str) -> Option<BoxFuture<'a, StoreResult<Vec<String>>>> {
        Some(Box::pin(async move {
            // Walk the directory that holds the prefix's last complete path segment.
            let (dir_key, _) = prefix.rsplit_once('/').unwrap_or(("", prefix));
            let mut start = self.root.clone();
            for part in dir_key.split('/').filter(|p| !p.is_empty()) {
                start.push(part);
            }
            let mut out = Vec::new();
            let mut stack = vec![(start, dir_key.to_string())];
            while let Some((dir, key)) = stack.pop() {
                let rd = match std::fs::read_dir(&dir) {
                    Ok(rd) => rd,
                    Err(e) if is_absent(&e) => continue,
                    Err(e) => return Err(StoreError::Io(format!("{}: {e}", dir.display()))),
                };
                for entry in rd {
                    let entry = entry.map_err(|e| StoreError::Io(e.to_string()))?;
                    let Some(name) = entry.file_name().to_str().map(str::to_string) else {
                        continue;
                    };
                    let staging = is_staging_name(&name);
                    let k = if key.is_empty() {
                        name
                    } else {
                        format!("{key}/{name}")
                    };
                    let ft = entry
                        .file_type()
                        .map_err(|e| StoreError::Io(e.to_string()))?;
                    if ft.is_dir() {
                        if prefix.starts_with(&format!("{k}/")) || k.starts_with(prefix) {
                            stack.push((entry.path(), k));
                        }
                    } else if k.starts_with(prefix) && !staging {
                        out.push(k);
                    }
                }
            }
            Ok(out)
        }))
    }
    fn put<'a>(
        &'a self,
        key: &'a str,
        data: &'a [u8],
        opts: PutOptions,
    ) -> BoxFuture<'a, StoreResult<Option<ObjectHead>>> {
        Box::pin(async move { self.put_now(key, data, &opts) })
    }
    fn delete<'a>(&'a self, key: &'a str) -> BoxFuture<'a, StoreResult<()>> {
        Box::pin(async move {
            let path = self.path(key)?;
            let _guard = DIR_WRITES.lock().unwrap_or_else(|e| e.into_inner());
            match std::fs::remove_file(&path) {
                Ok(()) => {
                    // Empty parent directories go too, so their names can become objects again.
                    let mut dir = path.parent();
                    while let Some(d) = dir.filter(|d| *d != self.root.as_path()) {
                        if std::fs::remove_dir(d).is_err() {
                            break;
                        }
                        dir = d.parent();
                    }
                    Ok(())
                }
                Err(e) if is_absent(&e) => Ok(()),
                Err(e) => Err(StoreError::Io(format!("{key}: {e}"))),
            }
        })
    }
}

/// How often a put makes its directory and stages again when another process removes the directory in between: one
/// millisecond apart.
const STAGE_TRIES: u32 = 50;

/// The start of the name of a put's staging file. On Unix it has a backslash, which no key has ([`DirBlobStore::path`]
/// refuses it), so the name cannot be the name of an object, and no key is reserved for it.
#[cfg(unix)]
const STAGING_START: &str = ".thread-put\\";
/// Elsewhere a backslash can separate directories: names that start like this are reserved, in any letter case.
#[cfg(not(unix))]
const STAGING_START: &str = ".thread-put-";

/// The name of staging file `n` of this process: short, whatever the length of the object's name.
fn staging_name(n: u64) -> String {
    format!("{STAGING_START}{}-{n}", std::process::id())
}

/// Whether a file name is a staging file's. Listings leave these out: a put that was killed can leave one.
fn is_staging_name(name: &str) -> bool {
    name.get(..STAGING_START.len())
        .is_some_and(|s| s.eq_ignore_ascii_case(STAGING_START))
}

/// Whether making the directory of `path`, or a write into it, failed because the directory was removed. macOS answers
/// EINVAL (`InvalidInput`) while the removal is under way. `create_dir_all` answers `AlreadyExists` when the directory
/// goes between its `mkdir` and its look at what is there, and also when a parent is a file: that one stays.
fn is_dir_gone(e: &std::io::Error, path: &Path) -> bool {
    use std::io::ErrorKind::{AlreadyExists, InvalidInput, NotFound};
    match e.kind() {
        NotFound | InvalidInput => true,
        AlreadyExists => path
            .ancestors()
            .skip(1)
            .find_map(|d| std::fs::metadata(d).ok())
            .is_some_and(|m| m.is_dir()),
        _ => false,
    }
}

/// Whether an error says that there is no such object: no such file, or a parent in its path is a file (an object).
fn is_absent(e: &std::io::Error) -> bool {
    use std::io::ErrorKind::{NotADirectory, NotFound};
    matches!(e.kind(), NotFound | NotADirectory)
}

fn hash_etag(data: &[u8]) -> String {
    format!("h{:016x}-{:x}", fnv64(data), data.len())
}

fn time_etag(m: &std::fs::Metadata) -> String {
    let mtime = m
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos());
    format!("t{mtime:x}-{:x}", m.len())
}

// ---- prefix ----

/// Another store with every key under `prefix` (an index that is not at the root of its bucket).
#[derive(Clone)]
pub struct PrefixedBlobStore<S> {
    inner: S,
    prefix: String,
}

impl<S: BlobStore> PrefixedBlobStore<S> {
    /// `prefix` gets a trailing `/` when it has none (`"tenants/a"` reads `tenants/a/idx/current.json`).
    pub fn new(inner: S, prefix: &str) -> PrefixedBlobStore<S> {
        let p = prefix.trim_start_matches('/');
        let prefix = if p.is_empty() || p.ends_with('/') {
            p.to_string()
        } else {
            format!("{p}/")
        };
        PrefixedBlobStore { inner, prefix }
    }
    pub fn prefix(&self) -> &str {
        &self.prefix
    }
    pub fn inner(&self) -> &S {
        &self.inner
    }
}

impl<S: BlobStore> BlobStore for PrefixedBlobStore<S> {
    fn get<'a>(
        &'a self,
        key: &'a str,
        range: Option<ByteRange>,
    ) -> BoxFuture<'a, StoreResult<Option<Vec<u8>>>> {
        Box::pin(async move {
            let k = format!("{}{key}", self.prefix);
            self.inner.get(&k, range).await
        })
    }
    fn head<'a>(&'a self, key: &'a str) -> BoxFuture<'a, StoreResult<Option<ObjectHead>>> {
        Box::pin(async move {
            let k = format!("{}{key}", self.prefix);
            self.inner.head(&k).await
        })
    }
    fn get_ranges<'a>(
        &'a self,
        key: &'a str,
        ranges: &'a [ByteRange],
    ) -> Option<BoxFuture<'a, StoreResult<Option<Vec<Vec<u8>>>>>> {
        // Offered when the inner store offers it. The capability does not depend on the key: ask the inner store
        // with an empty request, and drop its unpolled future.
        drop(self.inner.get_ranges("", &[])?);
        Some(Box::pin(async move {
            let k = format!("{}{key}", self.prefix);
            let f = self.inner.get_ranges(&k, ranges);
            match f {
                Some(f) => f.await,
                None => Err(StoreError::Io(
                    "the inner store stopped offering multi-range reads".into(),
                )),
            }
        }))
    }
    fn list<'a>(&'a self, prefix: &'a str) -> Option<BoxFuture<'a, StoreResult<Vec<String>>>> {
        // The capability does not depend on the prefix: ask the inner store, and drop its unpolled future.
        drop(self.inner.list("")?);
        Some(Box::pin(async move {
            let p = format!("{}{prefix}", self.prefix);
            let f = self.inner.list(&p);
            let keys = match f {
                Some(f) => f.await?,
                None => {
                    return Err(StoreError::Io(
                        "the inner store stopped offering listings".into(),
                    ))
                }
            };
            Ok(keys
                .into_iter()
                .filter_map(|k| k.strip_prefix(&self.prefix).map(str::to_string))
                .collect())
        }))
    }
    fn put<'a>(
        &'a self,
        key: &'a str,
        data: &'a [u8],
        opts: PutOptions,
    ) -> BoxFuture<'a, StoreResult<Option<ObjectHead>>> {
        Box::pin(async move {
            let k = format!("{}{key}", self.prefix);
            self.inner.put(&k, data, opts).await
        })
    }
    fn delete<'a>(&'a self, key: &'a str) -> BoxFuture<'a, StoreResult<()>> {
        Box::pin(async move {
            let k = format!("{}{key}", self.prefix);
            self.inner.delete(&k).await
        })
    }
}

// ---- counting ----

/// Counts of the requests a [`CountingBlobStore`] passed on (reads and writes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReadCounts {
    /// Every request: `get`, `get_ranges`, `head` and `list` (a miss counts too).
    pub requests: u64,
    pub gets: u64,
    pub multi_range: u64,
    pub heads: u64,
    pub lists: u64,
    /// Bytes returned.
    pub bytes: u64,
    /// Writes: every `put`, those with a condition (`if_absent` or `if_match`), those refused by their
    /// condition, the bytes written, and `delete`s.
    pub puts: u64,
    pub conditional_puts: u64,
    pub refused_puts: u64,
    pub bytes_written: u64,
    pub deletes: u64,
}

/// Another store that counts the requests it passes on (how many reads a cold query costs).
#[derive(Clone)]
pub struct CountingBlobStore<S> {
    inner: S,
    counts: Arc<Mutex<ReadCounts>>,
}

impl<S: BlobStore> CountingBlobStore<S> {
    pub fn new(inner: S) -> CountingBlobStore<S> {
        CountingBlobStore {
            inner,
            counts: Arc::default(),
        }
    }
    pub fn counts(&self) -> ReadCounts {
        *self.counts.lock().unwrap()
    }
    pub fn reset(&self) {
        *self.counts.lock().unwrap() = ReadCounts::default();
    }
    pub fn inner(&self) -> &S {
        &self.inner
    }
    fn add(&self, f: impl FnOnce(&mut ReadCounts)) {
        let mut c = self.counts.lock().unwrap();
        c.requests += 1;
        f(&mut c);
    }
}

impl<S: BlobStore> BlobStore for CountingBlobStore<S> {
    fn get<'a>(
        &'a self,
        key: &'a str,
        range: Option<ByteRange>,
    ) -> BoxFuture<'a, StoreResult<Option<Vec<u8>>>> {
        Box::pin(async move {
            let r = self.inner.get(key, range).await;
            let n = r
                .as_ref()
                .ok()
                .and_then(|b| b.as_ref())
                .map_or(0, |b| b.len() as u64);
            self.add(|c| {
                c.gets += 1;
                c.bytes += n;
            });
            r
        })
    }
    fn head<'a>(&'a self, key: &'a str) -> BoxFuture<'a, StoreResult<Option<ObjectHead>>> {
        Box::pin(async move {
            let r = self.inner.head(key).await;
            self.add(|c| c.heads += 1);
            r
        })
    }
    fn get_ranges<'a>(
        &'a self,
        key: &'a str,
        ranges: &'a [ByteRange],
    ) -> Option<BoxFuture<'a, StoreResult<Option<Vec<Vec<u8>>>>>> {
        let f = self.inner.get_ranges(key, ranges)?;
        Some(Box::pin(async move {
            let r = f.await;
            let n = r
                .as_ref()
                .ok()
                .and_then(|b| b.as_ref())
                .map_or(0, |v| v.iter().map(|b| b.len() as u64).sum());
            self.add(|c| {
                c.multi_range += 1;
                c.bytes += n;
            });
            r
        }))
    }
    fn list<'a>(&'a self, prefix: &'a str) -> Option<BoxFuture<'a, StoreResult<Vec<String>>>> {
        let f = self.inner.list(prefix)?;
        Some(Box::pin(async move {
            let r = f.await;
            self.add(|c| c.lists += 1);
            r
        }))
    }
    fn put<'a>(
        &'a self,
        key: &'a str,
        data: &'a [u8],
        opts: PutOptions,
    ) -> BoxFuture<'a, StoreResult<Option<ObjectHead>>> {
        Box::pin(async move {
            let conditional = opts.if_absent || opts.if_match.is_some();
            let r = self.inner.put(key, data, opts).await;
            let refused = matches!(r, Ok(None));
            let written = matches!(r, Ok(Some(_)));
            self.add(|c| {
                c.puts += 1;
                c.conditional_puts += conditional as u64;
                c.refused_puts += refused as u64;
                if written {
                    c.bytes_written += data.len() as u64;
                }
            });
            r
        })
    }
    fn delete<'a>(&'a self, key: &'a str) -> BoxFuture<'a, StoreResult<()>> {
        Box::pin(async move {
            let r = self.inner.delete(key).await;
            self.add(|c| c.deletes += 1);
            r
        })
    }
}
