# Rust SDK (read path)

The crate `thread-sdk` (`crates/thread-sdk`) reads a thread index from Rust. It opens an index over a blob store
and gives keyword, vector and hybrid search, documents by id, records by key and key listings. It gives the same
hits, in the same order, as the TypeScript SDK on the same index.

It reads only. Write, compact and build with the TypeScript SDK (or the Python SDK for what it supports).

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

`MemoryBlobStore` and `DirBlobStore` write too. `DirBlobStore` writes each object to a new file next to it first
(`.{name}.thread-put-{pid}-{n}`, created exclusively), so a reader never sees half an object. Names of that form,
in any letter case, are not keys, and listings leave them out. Its create-only put is a
hard link, which fails when the file exists, also for another process. It checks a compare-and-swap before it
writes anything, and it is safe within one process only. A put with both conditions never writes. The etag of a file up to 1 MiB is a hash of
its bytes, and of a larger file its modification time and size.

The crate has no HTTP client. To read from R2 or S3, implement `BlobStore` over the client your program already
has. Give `get_ranges` if the store can read several ranges in one request: a cold vector query then needs fewer
requests. Give `list` if you open a generation without `idx/current.json`.

## Reads

A cold open reads `idx/current.json`, the manifest (unless the pointer carries a copy), the slabs table, the
tombstone sets and, for a vector index, the routing table and the PQ codebook. Text segments open on the first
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

## How the results are checked

`sdk/ts/test/read-fixtures.test.ts` builds four small indexes with the TypeScript SDK and records its answers to
147 requests: keyword, vector and hybrid searches with and without filters, document and key lookups, key
listings, compiled filters, and the same requests on an older revision. `crates/thread-sdk/tests/parity.rs` asks
the same requests and compares.

- Ids, their order, keyword scores, fused scores, documents, keys and filter words must be equal.
- Cosine scores must agree to a relative 1e-5 (absolute 1e-6). The TypeScript SDK runs the core as wasm, which adds
  dot products in SIMD lanes. A native build adds them in another order, so the last bits of a score can differ.

To write the fixtures again after a change to the format or the SDK:

```sh
cd sdk/ts && THREAD_WRITE_FIXTURES=1 npx vitest run test/read-fixtures.test.ts
```

## Differences from the TypeScript SDK

- `list_keys` sorts keys in UTF-8 byte order, the order of the key sections in the segments and of the `after`
  cursor. The TypeScript SDK sorts a page in UTF-16 order. The two orders differ only when keys hold characters
  beyond U+FFFF, and there the TypeScript SDK can skip keys between pages.
- `query` with `return_payload` and `rerank: Some(0)` returns the payloads. The TypeScript SDK fails on that query
  when a slab hit has a payload that is not empty (it reads a slab's payload layout only for the rerank phase).

## Not yet in the Rust SDK

- Writes of every kind: upsert, delete, compaction, building, garbage collection.
- Embedding: give the vector. A text-only `search` runs the keyword list only.
- A background refresh. Call `refresh()` when you want a newer revision.
- Packs (`PackedBlobStore`), warm packs, the block cache and the Cache API layer, and speculative reads.
- Routing tables in f16 or i8 (`routing: "f16"`) and two-level routing trees that the reader loads cold
  (`tree.bin`). The crate reads the f32 routing table.
- `metadataPage` and `warm`.
- Traces and timings in the results.
