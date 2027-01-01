# Rust SDK

The crate `thread-sdk` (`crates/thread-sdk`) reads and writes a thread index from Rust. It opens an index over a
blob store and gives keyword, vector and hybrid search, documents by id, records by key and key listings. It gives
the same hits, in the same order, as the TypeScript SDK on the same index.

It writes too: it creates generations, upserts, deletes, and compacts the segments and the dense side, with the bytes
the TypeScript writer gives for the same inputs. It does not yet collect garbage (see [Not yet](#not-yet-in-the-rust-sdk)).

## Add it

The crate is in this repository and is not yet on crates.io. Use a path or git dependency:

```toml
[dependencies]
thread-sdk = { git = "https://github.com/aiuitech/thread" }
```

It has three dependencies: `thread-core`, `serde` and `serde_json`. It does not need an async runtime, so it runs
on macOS, iOS, Linux and Windows, in a runtime or without one.

## Open an index and search

```rust
use std::sync::Arc;
use thread_sdk::{block_on, DirBlobStore, Index, LexSearchOptions, OpenOptions, QueryOptions, SearchRequest};

let store = Arc::new(DirBlobStore::new("/data/my-index"));
let index = block_on(Index::open(store, OpenOptions::default()))?;

// Keyword search (BM25).
let r = block_on(index.lexical_search("deploy failed", 10, &LexSearchOptions::default()))?;

// Vector search: you give the query vector. The crate does not call an embedding model.
let r = block_on(index.query(&vector, &QueryOptions { top_k: Some(10), ..Default::default() }))?;

// Hybrid search: both lists, fused by rank.
let r = block_on(index.search(&SearchRequest {
    text: Some("deploy failed".into()),
    vector: Some(vector),
    ..Default::default()
}))?;
```

Every call returns a future. `block_on` runs one on the current thread. In an async program, `.await` the
calls instead: they work on any executor.

## The calls

| Call | What it does | TypeScript equivalent |
|---|---|---|
| `Index::open(store, OpenOptions)` | Opens the revision `idx/current.json` names, or the `gen` and `rev` you give | `thread.open` |
| `index.refresh()` | Reads the pointer again. Returns a new `Index` when it names another revision, else `None`. | `refresh()` |
| `index.lexical_search(text, k, opts)` | BM25 top `k`, with a filter or an id list | `lexicalSearch` |
| `index.query(vector, opts)` | Nearest vectors, with a filter and payloads | `query` |
| `index.search(req)` | Keyword, vector or hybrid search, with documents | `search` |
| `index.docs(ids, with_text)` | The `docs` entry of each id (metadata, attribute word, text) | `docs` |
| `index.get(keys, with_text)` | Records by key | `get` |
| `index.resolve_keys(keys)` | The id of each key | `resolveKeys` |
| `index.list_keys(opts)` | Keys in key order, by prefix, paged | `listKeys` |
| `index.neighbors(keys, opts)` | The edges out of or into each key, paged ([Edges](edges.md)) | `neighbors` |
| `index.edge_counts(keys, exact)` | The number of edges of each key by type | `edgeCounts` |
| `index.traverse(keys, opts)`, `index.traverse_with(others, keys, opts)` | The nodes within some steps of the keys, over one index or several | `traverse` |
| `index.vectors_since(rev)` | The ids that got a vector after revision `rev`, from the delta segments | |
| `index.compile_filter(expr)` | A filter expression (JSON) to the words a query takes | `compileFilter` |
| `index.tokenize(text)` | The tokens of a text under the index's tokenizer | `tokenize` |

Filters use the same expressions as the other SDKs ([Filter](filtering.md)). Give them as a `JsonValue`
(`JsonValue::parse(r#"{"lang": "fr"}"#)`). It keeps the key order, because the order of the clauses changes the
compiled words.

The options and the defaults are the same as in the TypeScript SDK: `nprobe`, `rerank` and `pc` come from the
manifest when you do not give them, and `topK` is 10. A hybrid search takes `recall_k`, `rrf_k` and the two
weights from the request, else from the manifest, else the defaults ([Search](search.md)).

## Stores

A store is anything that implements the `BlobStore` trait:

```rust
pub trait BlobStore: Send + Sync {
    /// The object, or the bytes of `range`. Ok(None): the object does not exist.
    fn get<'a>(&'a self, key: &'a str, range: Option<ByteRange>) -> BoxFuture<'a, StoreResult<Option<Vec<u8>>>>;
    /// Size and version. Ok(None): the object does not exist.
    fn head<'a>(&'a self, key: &'a str) -> BoxFuture<'a, StoreResult<Option<ObjectHead>>>;
    /// Several ranges of one object in one request. None: the store cannot (the default).
    fn get_ranges<'a>(&'a self, key: &'a str, ranges: &'a [ByteRange]) -> Option<BoxFuture<'a, StoreResult<Option<Vec<Vec<u8>>>>>> { None }
    /// The keys with a prefix. None: the store cannot list (the default).
    fn list<'a>(&'a self, prefix: &'a str) -> Option<BoxFuture<'a, StoreResult<Vec<String>>>> { None }
    /// Writes when the conditions hold. Ok(None): a condition failed and nothing was written.
    /// The default refuses (StoreError::ReadOnly).
    fn put<'a>(&'a self, key: &'a str, data: &'a [u8], opts: PutOptions) -> BoxFuture<'a, StoreResult<Option<ObjectHead>>>;
    /// Deletes; a missing object is not an error. The default refuses (StoreError::ReadOnly).
    fn delete<'a>(&'a self, key: &'a str) -> BoxFuture<'a, StoreResult<()>>;
}

pub struct PutOptions {
    pub if_absent: bool,              // a create-only put
    pub if_match: Option<String>,     // a compare-and-swap against this etag
    pub content_type: Option<String>,
}
```

A range that ends past the object is an error. A missing object is not an error. A reader needs only `get` and
`head`. A writer needs `put` with both conditions, and `list` after it loses a race. Only garbage collection
needs `delete`.

| Store | Use |
|---|---|
| `DirBlobStore::new(dir)` | An index in a folder (the layout `FileBlobStore` of the TypeScript SDK writes) |
| `MemoryBlobStore::new()` | Tests |
| `PrefixedBlobStore::new(store, "tenants/a")` | One index of several in one bucket |
| `CountingBlobStore::new(store)` | Counts the reads, the writes and their bytes (`counts()`) |

`MemoryBlobStore` and `DirBlobStore` write too. `DirBlobStore` writes each object to a new file in the same folder
first, so a reader never sees half an object. On Unix the name of that file is `.thread-put\{pid}-{n}`. No key can
have a backslash, so the file is never an object, and no key is reserved. On Windows the name is
`.thread-put-{pid}-{n}`, and a key with a part that starts with `.thread-put-`, in any letter case, is refused.
Listings leave these files out: a process that was killed can leave one. A delete removes the folders that it
empties, and a put whose folder goes away makes it again. A key below an object (`a/b` when `a` is an object) reads
as missing, and a put there is an error. Its create-only put is a hard link, which fails when the file exists, also
for another process. It checks a compare-and-swap before it writes anything, and it is safe within one process
only. A put with both conditions never writes. The etag of a file up to 1 MiB is a hash of its bytes, and of a
larger file its modification time and size.

The crate has no HTTP client. To read from R2 or S3, implement `BlobStore` over the client your program already
has. Give `get_ranges` if the store can read several ranges in one request: a cold vector query then needs fewer
requests. Give `list` if you open a generation without `idx/current.json`.

## Reads

A cold open reads `idx/current.json`, then the manifest (unless the pointer carries a copy), then all the rest
together: the slabs table, the tombstone sets and, for a vector index, the routing table and the PQ codebook. So it
waits for the store two times, or three when the pointer has no manifest. Text segments open on the first
call that needs them, and delta segments on the first vector query. After that, the index keeps what it read:
segment headers and directories, delta segments up to 40 MB, the routing table.

The parity test counts the requests of a cold open and of the first query on the test indexes. The crate makes the
same number of requests as the TypeScript SDK, or fewer:

| Index | Open | First keyword query | First vector query |
|---|---|---|---|
| `hybrid` (PQ, text, deltas, keys) | 17 | 4 | 9 |
| `lexical` (text only) | 8 | 6 | — |
| `sq4` (4-bit scan, scoped deletes) | 10 | 5 | 6 |
| `unikeys` (keys beyond U+FFFF) | 3 | 2 | — |
| `v1` (format 1, payloads, no text) | 5 | — | 2 |
| `v1-no-table` (the same, without a slabs table) | 5 | — | 2 |

## Write

A `Writer` writes one generation. Each call commits one manifest revision, or none when there is nothing to do.

```rust
use std::sync::Arc;
use thread_sdk::{block_on, create_lexical_generation, CreateLexicalOptions, JsonValue, MemoryBlobStore,
    UpsertInput, Writer, WriterOptions};

let store = Arc::new(MemoryBlobStore::new());
let opts = WriterOptions::default();
let lex = JsonValue::parse(r#"{"text": true}"#).unwrap();
block_on(create_lexical_generation(store.as_ref(),
    &CreateLexicalOptions { gen: "g1".into(), lex, ..Default::default() }, &opts)).unwrap();
let w = Writer::new(store.clone(), "g1", opts);
block_on(w.upsert(UpsertInput {
    keys: Some(vec!["notes/a.md".into()]),
    texts: Some(vec![Some("the deploy failed".into())]),
    ..Default::default()
})).unwrap();
```

| Call | What it does |
|---|---|
| `create_lexical_generation` | A keyword-only generation (rev 0) |
| `create_generation` | A dense generation: format 2 (4-bit scan tier), one empty cell or one per given mean, a lexical configuration (default `{}`), an attribute schema, the compaction policy of a profile |
| `derive_generation` | A dense generation from the current keyword-only one, with its documents (see below) |
| `Writer::upsert` | Documents by id or by key: vectors (a `None` row for a document without one), texts, metas, attribute words, payloads, edges; `replace`, `scope` (`Both`, `Dense`, `Lexical`, `Edges`), `chunk` with an `embed` callback |
| `Writer::delete_keys`, `delete_ids` | One tombstone set |
| `Writer::compact_segments` | Merges the segments into one base segment, or with `max_input_bytes` the first run that fits |
| `Writer::compact` | One bounded dense compaction (see below) |
| `Writer::compact_tombstone_sets` | Drops and merges tombstone sets, of any generation, without a compaction of the cells |
| `Writer::configure_attrs`, `configure_lexical` | A revision that changes `manifest.attrs` or `manifest.lex` |
| `Writer::live_count` | The keys that resolve in the head revision |
| `Writer::read_through` | Reads keys and documents through an index that the caller has open (see below) |

The crate does not embed texts. Give the vectors, or an `embed` callback for chunked upserts.

### What a write reads

Keep one `Writer` for successive writes. It keeps the head that it opened, so the next write reads only what is new: the
pointer with its etag, and the segment and the tombstone set of the write before. The manifest comes with the pointer
when it is at most 16 KiB. `StoreCommitter` reads the pointer again before it moves it. So a keyed upsert after another
one is 6 reads, whatever the number of revisions. A new `Writer` opens every segment, every tombstone set and the
routing table first.

The writer always reads the pointer first, and uses what it keeps only for the revision that it came from: a write of
another writer is seen. The memory is that of an open `Index`. If your program has the same index open, call
`Writer::read_through(&index)` after each `Index::refresh`: the two then hold one copy.

### Objects are never replaced

A write puts every new object first, each with a create-only put (`PutOptions::if_absent`). A segment, a delta
segment or a tombstone set whose key is taken goes to a unique sibling (`{stem}.{nonce}{ext}`). Then one commit step
makes the revision visible: the create-only put of `manifest.{rev}.json` and the compare-and-swap of
`idx/current.json`. A store that refuses every other write to an existing key is enough. When another writer took
the revision, the writer builds the revision again on the new head (up to 12 attempts) and lists the manifests to
find it, so it needs `list` then.

### The commit step

The commit step is a `Committer`:

```rust
pub trait Committer: Send + Sync {
    fn commit<'a>(&'a self, store: &'a dyn BlobStore, commit: &'a Commit) -> BoxFuture<'a, Result<CommitOutcome>>;
}

pub struct Commit {
    pub gen: String,
    pub rev: u64,                         // the new revision
    pub parent_rev: Option<u64>,          // None for rev 0 of a new generation
    pub manifest_key: String,             // put only if absent
    pub manifest: Vec<u8>,
    pub current: Option<Vec<u8>>,         // the new idx/current.json (None: leave it)
    pub seen_current: Option<SeenCurrent>, // the etag and revision the writer read before it built the revision
    pub switch_generation: bool,          // true for a new generation
    pub replaces: Option<String>,         // the generation it takes the place of: commit only on `seen_current`
    pub live_count: Option<u64>,          // the live keys after this revision, when tracked
}

pub struct CommitOutcome { pub committed: bool, pub current_updated: bool, pub cas_conflicts: u32 }
```

`StoreCommitter`, the default, does the two conditional puts on the writer's store. It moves `idx/current.json`
only forward within the generation and leaves a pointer that names another generation alone. Give another
committer in `WriterOptions::committer` to send the commit to a party that alone may write those two keys.
`committed: false` means that the manifest key exists: the writer then builds the revision again.

### The live count

The live count is the number of keys that resolve: keys whose newest copy no tombstone set hides. A manifest does
not hold it. `Writer::track_live_count(seed)` makes the writer keep it: every commit carries it in
`Commit::live_count`, and the result of every upsert, delete and compaction that commits reports it
(`live_count`). `Writer::live_count()` gives it at any time. The count lives beside the index, with the party that keeps
it, for example the committer that records it with each commit. Give that record as `seed`
(`LiveCount { gen, rev, count }`). When it is for the head, the writer starts from it. Otherwise it lists every key
of the head once.

| Write | The new count |
|---|---|
| Keyed upsert (`keys` without `ids`) | + new keys − stale chunk keys |
| Upsert with `scope: Dense`, compaction, configure | unchanged |
| `delete_keys` | − the keys found |
| Upsert with `ids`, `delete_ids` | counted again: the live keys of the head minus those of the hidden ids, plus the keys written |

The first rows assume one key per id, which keyed writes keep.

### Determinism

`WriterOptions::clock` gives the time of `createdAt` and `updatedAt`, and `WriterOptions::nonce` the suffix of a
unique sibling key. With a fixed clock, the writer writes the bytes of the TypeScript writer for the same calls.
`crates/thread-sdk/tests/write_parity.rs` checks it on the keyword-only fixtures (every object, with chunks,
deletes, a partial compaction and an attribute schema) and on every object of the dense fixture: the generation,
upserts with vectors, attributes and payloads, scoped upserts, deletes, and four compactions that split one cell into
five (one of them races a delete). `tests/compact.rs` does the same for a compaction of a generation with a codebook.
The delta segment picks each
vector's cell by the largest dot product. The wasm build adds dot products in another order than a native build, so
a vector that is almost as near to two cells can go to another cell. The test vectors do not have such a tie.

## Dense compaction

`Writer::compact` is `index.compact` of the TypeScript SDK: it folds the oldest delta segments into new slabs, splits
the cells that grew past `maxCellEntries`, and drops or merges tombstone sets
([update-path.md](update-path.md), "Compaction"). It takes the same lock (`idx/{gen}/compact.lock`) and writes the
same objects, so both SDKs can compact one index.

```rust,ignore
let due = compaction_status(index.manifest()).due; // the policy of the manifest, no reads
while block_on(w.compact(&CompactOptions::default())).unwrap().cells > 0 {}
```

- Below every threshold of `manifest.compaction` a call does nothing. `force: true` compacts always.
- A call is bounded: `max_bytes` (default 48 MiB of memory), `cells_per_run` (256), `deadline_ms` (27,000). `more` says
  that another call has work. A call folds at least the oldest delta, or splits the cell that keeps it out.
- The deadline uses the clock of the process. `WriterOptions::clock` gives only the times that are written.
- `owner` names the holder of the lock. Give a stable one when the process can stop: its next call takes its own lock
  at once. The lock of another owner is taken after 10 minutes. On a store without deletes, a call marks its lock as
  released.
- A call runs its encoding on the calling task.

**A difference:** this SDK never replaces a slab. A call that stopped can leave slabs that no revision names. The next
call on the same revision takes the ones with the same bytes. If one has other bytes, the call ends with `Conflict`,
and a call after the next revision writes other keys. The TypeScript SDK replaces such a slab when no revision can
name it. The lock and `compact.last.json` are the two objects of a compaction that a put replaces (compare-and-swap).

## A dense generation from a keyword-only one

An index that has only keywords can get vectors without a second write of its documents:

```rust,ignore
let o = DeriveOptions {
    generation: CreateGenerationOptions { gen: "g2".into(), dim: Some(768), ..Default::default() },
    deadline: Some(Instant::now() + Duration::from_secs(15)),
};
while !block_on(derive_generation(&store, &o, &WriterOptions::default())).unwrap().committed {}
// then, in batches: Writer::upsert with `keys`, `vectors` and `scope: UpsertScope::Dense`
```

Segments and tombstone sets never change, and nothing in them names their generation. So the new generation holds
copies of those of the head, and an empty dense part. The documents keep their ids, their `lex` configuration and their
attribute words, and a keyword search answers as before. Its first revision is the one after the old generation's, so
that `addedRev` and the revisions of the sets stay right.

- One commit makes the new generation current: `Commit::replaces` names the old one, and the commit is good only while
  `idx/current.json` is still the one that the call read. When another writer moved it, the call copies the new objects
  and builds the commit again.
- A call that stops, at any point, leaves the old generation current. The next call copies what is missing. It also
  does that when `deadline` passed: `committed` is then false, and `done` of `objects` says how far it is.
  Each call lists the new generation once, so the store must be able to list. The sizes of the copies are read once, in
  the call that comes to the commit: for N objects that is at most N requests, 32 at a time, however many calls copied
  them. A call that stops before asks for none. (A commit that another writer beat, with no time left, makes the next call
  read them again.)
- A copy has the name of the object and a hash of its source (`seg/3.1f0c22ab.thread`). When another generation became
  the current one between two calls, the copies of the first one are not taken.
- The old generation stays in the store, for readers that have it open. Delete it when they are gone. A writer that
  still has it open must stop: its commits do not move the pointer.
- This is not in the TypeScript and Python SDKs. Each SDK reads the result.

## How the results are checked

`sdk/ts/test/read-fixtures.test.ts` builds six small indexes with the TypeScript SDK and records its answers to
163 requests: keyword, vector and hybrid searches with and without filters, document and key lookups, key
listings, compiled filters, and the same requests on an older revision. `crates/thread-sdk/tests/parity.rs` asks
the same requests and compares.

- Ids, their order, keyword scores, fused scores, documents, keys and filter words must be equal.
- Cosine scores must agree to a relative 1e-5 (absolute 1e-6). The TypeScript SDK runs the core as wasm, which adds
  dot products in SIMD lanes. A native build adds them in another order, so the last bits of a score can differ.

To write the fixtures again after a change to the format or the SDK:

```sh
cd sdk/ts && THREAD_WRITE_FIXTURES=1 npx vitest run test/read-fixtures.test.ts
```

### Compactions against a model

`crates/thread-sdk/tests/compact.rs` keeps the documents that must be found next to the index. After upserts, new
vectors, deletes and compactions in random order, with few cells, little memory or no time, each live document has its
own vector and nothing else has one. Another test stops a compaction before each of its puts in turn: the index
answers the same, and the next call finishes the work.

### Indexes that both SDKs write

`crates/thread-sdk/tests/write_proofs.rs` runs every write through a store that fails any put to an existing key,
except the create-only put of a manifest and the compare-and-swap of `idx/current.json`. It checks a commit that
loses the race, a segment compaction that loses the race to a delete, and a bounded segment compaction that loses
the race to an upsert or to a rollback. It checks the tracked live count against an exact count on a keyword-only
generation, after keyed and chunked upserts, a lexical-scoped upsert, an upsert with `ids`, deletes by key and by
id, and a full segment compaction. It does not run a dense-scoped upsert or a configure there: the table above gives their counts.
It also writes the fixtures of `sdk/ts/test/fixtures/rust`: indexes the Rust writer wrote, four of them on top of a
TypeScript fixture (the keyword-only one, a dense generation derived from it, the dense one after the TypeScript SDK compacted and split it, and the dense
one with a centroid tree and routing tables, which the Rust compaction writes again), with the answers of this crate. `sdk/ts/test/rust-fixtures.test.ts` opens them with the TypeScript SDK and compares. To
write them again:

```sh
THREAD_WRITE_FIXTURES=1 cargo test -p thread-sdk --test write_proofs
```

## Differences from the TypeScript SDK

- `create_lexical_generation` with a `Null` lexical configuration writes `{}`.

## Not yet in the Rust SDK

- The build of a generation from a corpus (`bulkBuild`, k-means).
- A pool of workers for a compaction (`pool`): the cells are encoded one after another.
- Garbage collection, `setCurrent`, `dropGeneration` and the rebuild of vectors into a new generation.
- `commitMergedSegment` (a segment merged by another process).
- The embedder of `manifest.embedding`: give vectors, or an `embed` callback. A text-only `search` runs the keyword
  list only.

## Read-path parts of the TypeScript SDK that are not here

Most of them are for a Worker, with its cache, its connection limit and its memory. Open an issue if your program needs
one.

| Part | What to do in Rust |
|---|---|
| Packs (`PackedBlobStore`), base packs, warm packs, and the reads across slabs of a pack | Copy the objects out of the pack |
| The block cache and the Cache API layer | An open index keeps the segments, the deltas and the routing table that it read. For more, put a cache in your `BlobStore` |
| The limit of reads in flight (`inflight`) | The crate starts the reads of a step together. A store that must limit or batch them does it itself |
| Speculative rerank reads | The rerank is one more wait after the scan |
| Routing tables in f16 or i8 (`routing`), cold tree routing (`tree.bin`), `coldPolicy` | The crate reads the f32 table: `4 * dim` bytes for each cell |
| A background refresh | Call `refresh()` when you want a newer revision |
| `metadataPage` | `list_keys`, then `get` of its keys: the key blocks are not read again |
| `warm` | Run a search |
| Traces and timings | `CountingBlobStore`, and your own clock |
| `unpackAttrs` | `AttrSchema::from_json` gives the offset and the bits of each field |
