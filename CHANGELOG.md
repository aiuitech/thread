# Changelog

Versions are shared by the npm package `@aiuitech/thread-sdk`, the PyPI package `thread-sdk` and the Rust crates
(`Cargo.toml` workspace version). A release is a `v<version>` tag; `.github/workflows/release.yml` builds the wasm
from source, runs every check and publishes.

## 0.2.18 (2027-01-01)

- **Edges: typed links between documents, readable from both ends** (TypeScript, Python, Rust and the CLI).
  `upsert({ keys, edges })` links a document to other keys or to any string, and `scope: "edges"` changes the links
  alone. `neighbors` gives the edges out of or into a key, `edgeCounts` their number by type with one small read,
  also for a node with a million of them, and `traverse` walks up to 8 steps from many keys,
  over one index or several (`others`). They are in a new `edges` section of the segments, about 11 bytes for each edge with both directions. Two steps from 100 keys
  take 14 ms on an open index of 5 million edges, and 80 ms with the same edges over 11 indexes. A search reads none of it
  ([docs/edges.md](docs/edges.md)).
- **An index with edges needs this version everywhere.** The first write of edges adds the feature `"edges"` to
  the manifest, and older SDKs refuse that index. An index without edges does not change: every SDK reads
  and writes it as before, with the same bytes.
- **For a program that merges segments itself** (`merge_segments` of the wasm module, `thread seg merge`): a segment with
  edges needs the hidden ids of its edges too, and a merge without them is refused.
- **In an index with edges, a key keeps its id.** An upsert that gives `ids` and `keys` is refused when a key already
  names another id. An upsert with keys alone does not change.
- The wasm module grows from 865 KB to 1,134 KB.

## 0.2.17 (2026-12-29)

- **The Rust SDK compacts the dense side.** `Writer::compact` folds delta segments into slabs, splits cells that grew
  past `maxCellEntries`, and drops or merges tombstone sets, with the lock, the bounds and the bytes of
  `index.compact` of the TypeScript SDK. `compaction_status` and `compaction_limits` say when it is due and what a
  budget can do. It never replaces a slab: one with other bytes that a stopped call left makes the call end with a
  conflict until the next revision ([docs/rust-sdk.md](docs/rust-sdk.md)). `Writer::compact_tombstone_sets` does only
  the last part, and works on a keyword-only generation too: each write adds a set, and the manifest lists them all.
  Both work after a writer that stopped between its manifest and `idx/current.json`.
- **A dense generation from a keyword-only one, without a second write of the documents** (Rust).
  `derive_generation` copies the segments and the tombstone sets of the current generation under the names of a new
  one, with an empty dense part, and moves `idx/current.json` to it in one commit. Ids stay. The vectors come later, with
  upserts of `scope` `Dense`. A call can have a deadline, and a call that stopped goes on: many short calls make as
  many requests for the copies as one long call, and a listing each
  ([docs/rust-sdk.md](docs/rust-sdk.md)). Every SDK reads the result. **For a custom `Committer`**: `Commit` has the new
  field `replaces`, the generation that the commit takes the place of.
- **A small write reads less** (Rust). A `Writer` keeps the head that it opened: the next write does not read the
  segments, the tombstone sets, the slabs table and the routing table again. It takes the manifest from the pointer, and
  looks for a crashed writer's objects only when a name is taken. A keyed upsert after another one is 6 reads,
  whatever the number of revisions. `Index::refresh` keeps the tombstone sets and the slabs table that did not change.
  `Writer::read_through(&index)` shares the memory of an index that the program has open
  ([docs/rust-sdk.md](docs/rust-sdk.md)).
- **`Index::vectors_since(rev)`** (Rust) gives the live ids whose vector is in a delta segment added after `rev`. A
  program that keeps its own list of documents to embed can see, after a stop, which of them the last commit covered.
- **A creation that stopped before its end is finished by the next one** (TypeScript and Python). `createGeneration`
  and `createLexicalGeneration` write the manifest first, as the lock on the name. When the process died before the
  other objects or `idx/current.json` were there, each later try failed with a 409 and an open with a 404. Now the same
  call with the same options writes what is missing, also for a generation that an older version left like this. With
  other options or other `means` it is a 409, as is a generation that is complete. `bulkBuild` resumes at its create
  phase in the same way.
- **A creation never replaces an object** (TypeScript, Python and Rust). A copy of one later revision
  (`copyObjects` with `snapshotKeys`) holds no manifest of revision 0, so a creation with its name passed the lock and
  put new centroids and cells over those of the copy. Now a creation gives a 409 when the name has any revision after 0,
  and it writes each object only if it is absent. An object that is there must hold the same bytes, so two creations
  with different `means` at the same moment do not mix. In Rust, `create_lexical_generation` moved `idx/current.json`
  to revision 0 of such a copy.
- **A revision switch does not prefetch when no cache keeps the reads** (TypeScript and Python). With `cache: false`
  on a remote store, or with the `"range"` miss policy, each switch read up to `prefetchBytes` (64 MB) of new objects
  and dropped them. Now it reads only what the switch needs, and `index.warm()` reads nothing there. A cache under a
  wrapper is found through the wrapper's `inner`. **A custom store that keeps reads itself, or that hides a cache, must
  set the new optional `keepsReads` (TypeScript) / `keeps_reads` (Python)**, or it is not warmed.
- **A prefetch stays within its budget and reads only what a cache keeps** (TypeScript and Python). An object takes its
  part of `prefetchBytes` before its read, so the four workers together do not pass it, and one that does not fit is
  skipped. A `"whole"` cache under a wrapper counts whole slabs, not prefixes. An object that every cache would drop for
  its size (over a quarter of a `MemoryCache`) is not read. A custom cache gives that limit with the new optional
  `maxObjectBytes` / `max_object_bytes`.
- **A filtered keyword search reads fewer segments** (TypeScript, Python and Rust). For the attribute words of its
  candidates it reads the segment that each was scored in, and a newer one only when that can hold another live copy.
  Before, it asked every segment. The results are the same. An upsert that replaces says so in the manifest with the
  new optional field `segments[].replaces` ([docs/lexical.md](docs/lexical.md)); a segment without it (a
  `replace: false` upsert, a merged segment, one of an older SDK) is always read. Older SDKs ignore the field. On a
  base of 20,000 documents with four upserts of 4,000, a search whose hits are all in the base makes 3 requests
  (before: 7), and a warm search for 1,000 hits takes about half the time.
- **Tombstone unions are kept in a snapshot** (Rust). Before, each probed slab, delta segment and text segment sorted
  all the matching sets again. With 100,000 tombstones in 48 sets, a query with `nprobe` 32 takes 3.8 ms on a new
  snapshot and 0.13 ms after that (before: 47 ms each time). A snapshot keeps at most 16 MiB of unions for each side,
  or as many ids as its sets have; the others are made again for each use, in one pass. The Rust SDK also parses the
  filter of a keyword search once, not per candidate.
- **Rust API**: `wire::TombState::for_slab`, `for_delta` and `for_segment` return `Option<Arc<Tombstones>>`, its
  sets are read with `sets()`, it is not `Clone`, and `RevState::tomb` is an `Option<Arc<TombState>>`. A keyword
  search with filter words that do not parse is an error also when nothing matches the text.
- **Python: a cold query refuses a multi-range answer with a range missing.** With `cold_routing="tree"`, a store whose
  `get_ranges` gave fewer ranges than asked left cells out of the routing without an error. The type errors that mypy
  found are fixed, and CI runs mypy.
- **A cold open of a vector index waits one time less** (Rust). It reads the routing table and the PQ codebook together
  with the slabs table and the tombstone sets, as the TypeScript SDK does. The number of reads is the same.
- **A store can give Node `Buffer`s** (TypeScript). `slice` of a `Buffer` is not a copy, so the reader took all
  the bytes under it. A vector query through a `"whole"` cache over a folder (`FileBlobStore`), or of a format-1
  generation without a slabs table in a folder, failed with a `RangeError`. With a store of your own that gives
  `Buffer`s, the ids of a tombstone set could be wrong. A Worker, and an index in a folder without such a cache, were
  not affected.
- **`MemoryCache` keeps only the bytes that it counts** (TypeScript). A view of a Node `Buffer` was kept as a view, so
  the cache counted the view and held the whole buffer: 100 views of 4 KiB could hold 800 MiB. It keeps a copy now, as
  it does for every other view. `MemoryBlobStore.put` and the payloads of a hit are copies too.
- **A query refuses a multi-range answer that is not what it asked for** (TypeScript and Python, as the Rust SDK does). A
  store that gave one range less left the last hit of a Python query without its payload, and one that gave a shorter
  range cut a payload in both. Rerank records, keyword segments and the cold routing have the same check.
- **A write that lost its last race fails at once** (Rust). Every write of `Writer` tries a commit 12 times, and calls
  `WriterOptions::backoff` between two tries. It also waited after the last one, before it gave the conflict.

## 0.2.16 (2026-12-23)

- **`listKeys` pages in UTF-8 byte order** (TypeScript), the order of the key sections and of `after`. Before, it
  sorted in UTF-16 order, and paging could skip a key when keys hold characters beyond U+FFFF.
- **A query for payloads without a rerank phase returns them** (TypeScript and Python): `rerank: 0`, or a format-1
  index. Before, it threw when a slab hit had a payload.
- **A format-1 index with a slabs table and payloads reads** (all SDKs). The core takes the scan prefix of a format-1
  slab without its payloads. Before, a query failed.
- **The Rust SDK checks every range that a store returns.** A wrong number of ranges or a range of another length is
  an error, for payloads too.
- **The folder store of the Rust SDK stages a put under a short name that no key can have.** An object name of 255
  bytes can be put, and on Unix no key is reserved. A put succeeds when another process removes its empty folder at the
  same time. A key below an object reads as missing, and `list` below it is empty.
- **A bounded segment compaction does not bring an older copy of a key back** (TypeScript, Python and Rust).
  `compactSegments({ maxInputBytes })` passes over a run when a tombstone set hides the newest copy of a key in it and a
  segment before the run maps the key to another live id. Before, the merge left the key out and the older id resolved
  again. This needs two ids with the same key (upserts with `ids`). `commitMergedSegment` makes the same check when it
  gets `hiddenKeys`; the wasm and the Python extension have `merge_hidden_keys` to compute them.
- **`bulkBuild` checks its `embedding` block when it starts** (TypeScript), not after it embedded and clustered the
  documents. It stores only the known fields of the block in the state of the build.
- **An index whose stored `options` use a reserved credential name still reads** (TypeScript and Python).
  `readEmbeddingConfig` / `read_embedding_config` check the block of an existing manifest and leave those fields out,
  and the example Worker uses it. The embedders do not send those fields to the provider: give the credential to `open`.
- **The credential name check folds case the same way in the three SDKs**: Unicode lower case. Before, the Rust SDK
  folded ASCII only, and accepted a name with a Kelvin sign.

## 0.2.15 (2026-12-21)

- **A write that meets a competing revision is built again** (TypeScript, Python and Rust). When the commit finds a
  newer revision, the writer checks what the write was built from, and builds it again when those inputs changed.
- **Embedding options refuse common credential names** (TypeScript, Python and Rust), so a key does not get into a
  public manifest.
- **Bounded segment compaction.** `compactSegments({ maxInputBytes })` (TypeScript, Python and Rust) applies in its
  merge only the tombstone sets up to the newest `addedRev` of its run, and leaves the newer ones to the readers.
  Before, a newer set that hid the newest copy of a key in the run dropped that copy, and an older copy of the key
  in a segment before the run resolved again. This needs two ids with the same key (upserts with `ids`).
- **Rust SDK, read path** (`crates/thread-sdk`). Opens an index over a `BlobStore` trait (folder, memory, prefix
  and counting stores; no HTTP client, no async runtime) and gives keyword, vector and hybrid search, documents, get
  by key and key listings. Shared fixtures that the TypeScript SDK writes (`sdk/ts/test/fixtures/read`) check that
  both SDKs return the same hits and that a cold Rust query makes no more store requests. See
  [docs/rust-sdk.md](docs/rust-sdk.md).
- **Rust SDK, store writes.** `BlobStore` gets `put` (create-only and compare-and-swap through `PutOptions`) and
  `delete`, with default bodies that refuse, so a read-only store keeps compiling. The folder and memory stores
  write, and the counting store counts writes.
- **Rust SDK, write path.** `create_lexical_generation`, `create_generation` (dense, format 2), and a `Writer` with
  `upsert` (ids or keys, vectors, texts, metas, attributes, payloads, scopes, chunks), `delete_keys`, `delete_ids`,
  `compact_segments`, `configure_attrs` and `configure_lexical`. Every object is put create-only; the commit (the
  manifest and the compare-and-swap of `idx/current.json`) is a `Committer` a caller can replace. A writer can
  track the number of live keys. With a fixed clock it writes the bytes of the TypeScript writer. Shared fixtures
  in `sdk/ts/test/fixtures/rust` are indexes the Rust writer wrote (two continue TypeScript fixtures), which the
  TypeScript SDK reads in `test/rust-fixtures.test.ts`.

## 0.2.14 (2026-12-14)

- The TypeScript SDK uses the segment that resolved each key for document reads. On a dedicated pinned handle,
  `metadataPage` reads one segment at a time and stops at the UTF-8 metadata budget, with at most one record of slack.
- `upsert` reports `parentRev` so a writer can detect intervening commits, including a manifest ahead of `current.json`.
- Search can start the keyword list while a promised vector resolves and return that list if the promise fails.
  It waits for both lists and speculative document reads before releasing the readers.

## 0.2.13 (2026-12-11)

- **Cache API lookup safety and 206 length validation** (TypeScript SDK).
  - Restore standard range handling on full-segment reads so `missPolicy: "range"` never shares un-cancellable whole-object fills, cached blocks are checked under `fillBytes: 0`, and response lengths are verified strictly.
  - Treat Cache API `match()` rejections as transient misses without evicting healthy cache entries; on body-read failures, await cache deletion and clear `known` before falling back to origin.
  - Validate single-part `206` response body lengths against `Content-Range` before slicing.

## 0.2.12 (2026-12-11)

- **Cache API resilience and whole-object GETs** (TypeScript SDK).
  - `CachedBlobStore` catches Cache API `match()` / body-read errors, evicts the broken cache entry, and falls through to the origin store as a cache miss instead of failing the query.
  - Full-object `[0, size)` reads (`LexSegment.fetch` and `CachedBlobStore.get`) issue a plain whole-object GET rather than `Range: bytes=0-(size-1)` so caches serve the full entry without 206 framing or block splitting.

## 0.2.11 (2026-12-11)

- **Search performance across Wasm and R2** (Rust core, wasm, TypeScript SDK).
  - Hybrid `search()` starts `embed()` concurrently with lexical segment opening and BM25 scoring, and speculatively resolves top lexical hit `docs` while `embed()` / dense scanning are still in flight, pinned to one revision snapshot.
  - `LexSegment.open({ lazy: true })` opens segments in one round (container header, section table, `meta`, `terms` header and `terms` directory, reading lexical counts directly from the `terms` header), bundles the `postings` header into `search()`, and defers `docs` and `keys` until needed (prefetching initial `docs` buckets in one read).
  - `LexIndex.docs()` and `resolveKeys()` query candidate segments concurrently with newest-first early exit and direct `segHint` targeting for live lexical hits; `CachedBlobStore.readBlocks()` caches whole-object misses to avoid repeated serial Cache API lookups on block misses.
  - Dense scans pass a running cross-slab `TopK::with_floor` minimum score floor, `buildTombState()` defers `maxRev` map allocation behind sorted binary search, and SQ4 / PQ table / BM25 inner loops use wasm32 SIMD128 (`PreparedQueryI4`, `QueryTable::new`) and precomputed length-norm constants with exact upper-bound pruning.

## 0.2.10 (2026-11-18)

No change to the code, the format or the SDKs' behaviour.

- **Releases publish to npm through trusted publishing.** The release workflow has no npm token: npm's trusted
  publisher for `@aiuitech/thread-sdk` issues one through OIDC, and the publish passes `--provenance`.
- **This repository is public**, as a mirror of thread's folder in the repository where it is developed
  (README, `docs/operations.md`).

## 0.2.9 (2026-11-16)

- **A must-clause: `ids` on `search` and `lexicalSearch`** (TypeScript). Only the given document ids may be
  returned. The BM25 list keeps to them inside each segment's scan (`LexPostings::search_in` in the core; the wasm
  `search` takes the set as its last argument, `u32` LE sorted unique, empty for none), so the top k is exactly the
  top k of the set, however many other documents score higher. The dense list keeps them after its scan, at
  `recallK` depth. An empty list returns nothing. For inseam's guest search (a person shown only the messages they
  were party to), which ranked the whole host and kept the set, and missed set members below the depth.

## 0.2.8 (2026-11-14)

- **Optional vectors per document in an upsert** (TypeScript and Python). In the one-row-per-document form of
  `vectors`, a row may be `null` / `None`: that document is written without a vector (text, meta, attrs and key in
  the segment; an older vector of it is hidden, as by any whole-document put) and the others with theirs, in one
  revision. Before, a batch was all vectors or none, so a caller with some documents to embed and some not wrote
  two revisions. The delta holds only the rows given, with their ids, attrs and payloads, and its manifest `count`
  is the number of rows; `UpsertResult.cells` lists one cell per row given. Every row `null` is a text-only batch
  (no delta). Refused, with nothing written: a `null` row without a lexical configuration, or in a batch with no
  texts, metas or keys (the document would be only a tombstone); a non-empty payload at a `null` row; any `null`
  row under `scope: "dense"`. Given vectors are never embedded over, so in a generation that names its model a
  `null` row is text-only. The flat `n * dim` form is unchanged.
- **`BulkBuild` loads each stage with one upsert** (TypeScript): a stage that mixed documents with and without a
  vector was replayed as two upserts, two revisions; it is now one, with `null` rows.

## 0.2.7 (2026-11-14)

- **Dense compaction reads what its slice needs, not the whole backlog, and the oldest delta always folds**
  (TypeScript, `compact()` / `compactDeltas`). Before it planned, a call read every tombstone set (one get each)
  and every delta's entry table (two range gets each), and the deadline counted from the start of the call. When
  that read phase took longer than the deadline, no cell started, the run ended `deadline` with 0 cells, and the
  backlog only grew (inseam, 2026-11-14, SDK 0.2.5: 767 deltas of about 3 KB and 2,531 tombstone sets, about 4,000
  gets taking 20 to 30 s against a 10 s deadline; every run ended `deadline` with 0 cells, and one Durable Object
  alarm passed its limit of 10,000 R2 reads). Now:
  - The deltas' cells are read oldest first in windows of 8, and the call plans after each window. Reading stops
    when the slice is full (16 deltas in a row could not join it), or when reading has used a third of
    `deadline - 2.5 s`; the first window is always read. A delta up to 64 KiB is read whole, one get that is also
    the fold's input (before: two range gets, then the whole delta again). While some deltas are unread, a split
    cell keeps its mean and `force` takes no oversized cell on its own.
  - A tombstone set's ids are read once, when a cell being rewritten or a delta being folded is filtered by it (a
    slab of slabRev r by the dense-view sets with rev >= r, an empty slab by none, a delta added at rev a by those
    with rev > a), or when its drop depends on the build-id test alone. Lexical-scoped sets are not read for this
    (only, within the deadline, to merge them: see the next entry). The planner's memory estimate uses the counts in
    the manifest.
  - The oldest delta folds in every call that plans: the cells it needs to commit run first, whatever the deadline,
    and are committed. Only the lock, a conflict or a 413 stops it. Such a call can take longer than `deadlineMs`
    when the oldest delta alone needs more; its note then starts `read phase passed the deadline:` with what was
    read. A purge- or `force`-only call whose read phase passed the deadline ends `deadline` with that note.
  - `CompactResult.reads` (also in `compact.last.json`): deltas and tombstone sets read, of those the base lists,
    and the ms to the plan.
  - The objects a compaction writes are unchanged (`test/compact-worker.test.ts` still matches the Worker byte for
    byte). `test/compact-backlog.test.ts` builds 300 deltas and 1,240 tombstone sets from small upserts,
    dense-scoped and lexical-scoped re-puts and deletes, then calls `compact({ deadlineMs: 1 })` until nothing is
    due: on 0.2.6 each call made 2,145 gets and ended `deadline` with 0 cells; now 56 calls take the backlog from
    300 deltas to 3, each folds at least one, reads 8 deltas, never reads a lexical-scoped set, and makes at most
    1,157 gets (613 on average with the next entry, 615 without). Every live document, deleted id and replaced vector
    answers as before. The tombstone sets are most of those gets: a delta being folded needs every set newer than
    it, and a cell whose slab predates a set needs it (the next entry merges what it can).
- **Dense compaction merges tombstone sets no reader can tell apart** (TypeScript, `compact()`, `tombMergeRuns`).
  Every upsert or delete writes a set, so small writers leave thousands (inseam: 2,531 at rev 2,803), and every cold
  open and every purge reads them one get each; before, a set left the manifest only when droppable. Now the commit
  replaces each run of sets of one scope that no delta (addedRev in [s1, sn)), slab (slabRev in (s1, sn]) or segment
  (addedRev in [s1, sn)) of the committed revision tells apart by one set `tombstones.{sn}.m{s1}.u32` holding the
  union, at rev sn: every filter a reader builds stays the same, and the merged set drops exactly when all its
  members would. Sets with build ids merge only with each other (they never drop). A run merges once it has 8 sets,
  longest first; the sets the call read anyway are free, at most 256 others are read for it, none within 1 s of the
  deadline. A call with nothing else to do still commits a merge; with `force`, `more` stays true while runs are left
  after a call that merged. `CompactResult.mergedTombstoneSets` and `tombSets`, `change.mergedTombstoneSets` and
  `mergedInto`, and `compact.last.json` record it; `mergeTombstoneSets: false` turns it off. `count` is the union's
  size, so the `maxTombstones` pressure counts the ids a filter holds, without repeats. No format change: readers of
  every version take sets by `TombRef.key` (TS, Python, the Worker), packs and GC list them by key, and the old sets
  stay for the revisions that list them (`/build/rollback` across a merge needs `force`).
  `test/compact-merge.test.ts` (78 cells, 805 sets from small writes, deletes and re-inserts, compacted with and
  without merging, every answer compared with an uncompacted copy): 500 sets left instead of 805 after the short
  calls, 2 instead of 730 after a segment compaction, 94 instead of 998 after more writes; the purge read 69 sets
  instead of 973. What it cannot change: a call folding the oldest delta of a backlog still needs every set newer
  than that delta, and the deltas between them keep them apart (89,430 against 95,852 set reads over 218 short
  calls). `test/tomb-merge.test.ts` checks the rule on 3,000 random histories (every filter and every drop, now
  and after deltas fold and slabs are rewritten; every cut needed).
- **Small writes: no delta coalescing, a batch size instead.** Folding is the coalescing: one call folds many tiny
  deltas (83 deltas of one vector into 60 cells in one call of the test above). docs/update-path.md "Small writes"
  lists what each write costs (a revision whose manifest lists the whole backlog, about ten requests, a delta, a
  segment, a set) and recommends at least 64 documents per write, or what arrived in the last second.
- Python: no change; `tests/test_interop.py` reads a generation whose sets the TS SDK merged, and the revision before
  the merges, and answers as TS does. The Worker's own compaction is unchanged (it reads, filters and drops merged
  sets like any other; `test/compact-worker.test.ts` compacts and rolls back such a generation with it).

## 0.2.6 (2026-11-09, not published: it ships in 0.2.7)

- **The block cache keeps alive only the bytes a read asked for** (TypeScript, `CachedBlobStore` over the Workers
  Cache API). 0.2.5's block reads returned `subarray` views of the blocks they filled, so every range a caller kept
  held its whole block after the block's `blockBuffers` slot was released, and `blockBuffers` bounded nothing: 160
  ranges of 16 bytes across a large segment, read cold, kept 160 MiB alive with `blockBuffers: 2` (inseam's review,
  2026-11-09; 0.2.4 kept 2,560 bytes). In a Worker (128 MB isolate) a cold search over sparse ranges of large
  segments could run out of memory. Now each range is copied out of its block (or out of the cache response it came
  in) before the block's slot is given back, on every path of `get` and `getRanges`: a block filled from the origin,
  a block being filled by another reader, a cached block (206 or 200), and an object cached whole read for a range
  without `fill`. The memory block reads keep alive is the bytes returned plus at most `blockBuffers` blocks in
  flight. `test/blocks.test.ts` counts the block buffers alive after a forced GC: 160 cold reads of 16 bytes over
  64 KiB blocks kept 160 blocks (10 MiB) on 0.2.5 and keep none (2,560 bytes) now, and a block read starts with at
  most one other block alive at `blockBuffers: 2` (159 before). The 0.2.5 workaround `open({ blockBytes: 64 * 1024 })`
  can go back to the default.
- Unchanged, on purpose: a `fill` read (a slab's scan prefix) still returns a view into the whole object, so the
  query takes the slab's rerank records from the buffer (`stats.wholeSlabs`); hits of an in-process cache
  (`MemoryCache`) are still views into the object it holds (bounded by its per-object cap, a quarter of `maxBytes`;
  a copy would hold the bytes twice while it is cached); packs and warm packs in memory still serve views into
  themselves.
- `S3BlobStore`: a range answered with the whole object (200, Range ignored) returns the range copied out, not a
  view that holds the whole object.
- Python: no change. Its `CachedBlobStore` has no block cache (`fills` is always 0); its `memoryview`s are into
  whole objects held by its in-process caches or read for a `fill`, as in TypeScript.

## 0.2.5 (2026-11-09)

- **Large lexical segments are cached in blocks** (TypeScript, `CachedBlobStore` over the Workers Cache API).
  A segment over 2 MiB (`LexSegmentOptions.fillBytes`) was read by range and never cached: a range read without
  `fill` that missed went to R2 and was not stored, so every search read every large segment from R2 again, and
  merging segments made search slower (inseam, 2026-11-09: 39 segments of 4 MiB, 293 R2 reads and 4.2 s in the
  lexical list on a warm cache). Now such reads pass the segment's size (`GetOptions.size`) and the store serves
  them from aligned blocks of `blockBytes` (default 1 MiB), each cached under its own key in the store's scope; a
  block that misses is read from R2 (that block only, never the whole object), serves the read and is put in the
  cache through `waitUntil`. Concurrent readers of a block share one R2 read, at most `blockBuffers` blocks (16 MiB
  worth) are held from their read until their put settles, and block reads in flight stay within `inflight`. An
  object already cached whole is still served from that entry; slabs, deltas, manifests and segments up to 2 MiB
  keep whole-object caching. Measured against R2 (`bench/blocks/`, docs/lexical.md "Block cache"): a warm hybrid
  search over 8 segments of 4.1 MB went from 4.3 s and 125 R2 reads to 0.2 s and none; over 2 segments of 46 MB,
  from 1.3 s and 54 reads to 0.1 s and none. Dense-only searches are unchanged.
- `open({ blockBytes, blockBuffers })` and `CachedBlobStoreOptions.blockBytes` / `blockBuffers`; `blockBytes: 0`
  turns blocks off. `CachedBlobStore.blockStats` counts fills; `drain()` also waits for block fills.
- **`fills` in the trace envelope's `io`** (`TraceIo.fills`, `BlobTrace.fills`, `PhaseStat.fills`): the blocks a
  span read from R2 into the cache. Each fill is also a `read` and a `miss`, and its whole block is in `bytes`; a
  block lookup is one `hit` or `miss`. Python's envelopes carry `fills: 0`, so both SDKs keep one schema.

## 0.2.4 (2026-11-08)

- **A bulk build step ends by progress, not only by the clock** (TypeScript `BulkBuild.step`). A `load` pass
  starts no replay within 4 s of the deadline; when opening the build's index left less than that, `step()` called
  the phase again and again, and in Workers `Date.now()` does not move without I/O, so the deadline never came and
  the invocation ran until its CPU limit (inseam, 2026-11-08: a rebuild alarm killed at 32 s of CPU in the load of
  a 23,594-document, 40-cell build). Now `step()` returns as soon as a pass over its phase commits nothing (no
  piece done, no state written), with `done: false` and the phase it stopped in; every pass it repeats has
  written something. The same holds in the other phases: a `sample` pass with no time left writes nothing (it
  used to write the state unchanged), and a held `compact.lock` in `load` or `compact` ends the step instead of
  being retried until the deadline.
- `BulkStepResult.progressed`: false when the call committed nothing (call again; keep the handle, so that the
  next call does not open the index again). `worked` now lists only the phases the call made progress in.
- The `load` reserve is at most 40% of `deadlineMs`: with a deadline of 4 s or less, `load` could never start a
  replay.
- A `compact` phase with no delta left (the last compaction of `load` folded them all) finishes the build: the
  forced compaction is a `noop`, and the build used to stay in `compact`. A `noop` of a due compaction in `load`
  drops the handle's index, so the next pass opens the head.
- **`BulkBuild.close()`**: releases the index the handle opened for `load` and `compact`, and writes or deletes
  nothing; `thread.bulkBuild` on the same `gen` resumes the build, and a later `step` on the handle opens the
  index again. For a handle dropped before `done`, e.g. after a failed step whose state ETag may be stale.

## 0.2.3 (2026-11-08)

- **Dense compaction keeps every cell processable by its budget** (TypeScript `index.compact` / `compactDeltas`).
  Before, at dim 1024 a 32 MiB call folded a one-cell generation up to just under `maxCellEntries` (3000, profile
  `edge`) and then could never split it (a split of 3000 entries needs about 46 MiB), so every later call was
  `blocked` and the deltas piled up (inseam's `e1`, 2026-11-04). Now `maxBytes` also sizes the cells: they split at
  `min(maxCellEntries, splitEntries / 2)`, where `splitEntries` is the largest cell the budget can split on its
  own; no fold takes a cell past `splitEntries`, and a cell that keeps a delta out is split first (`r.presplit`).
  `compactionLimits(manifest, { maxBytes })` / `index.compactionLimits(maxBytes)` give `cellEntries`,
  `splitEntries`, `foldEntries`, `upsertVectors` (an upsert of that many vectors always folds) and
  `splitCommitCells` without I/O; `r.limits` has them too.
- **Input a budget cannot process is an error, not `blocked`**: a delta with more entries in one cell than one call
  can fold, a cell an older writer let grow past `splitEntries`, a delta over `cellsPerRun` cells, or a split commit
  whose fine means pass the budget throw a `ThreadError` with status 413 that names it and what it needs. `blocked`
  is left only for a slice whose splits were deferred (`more` is true).
- **`estimatedPeakBytes` is an upper bound again**: measured with the wasm memory growth counted
  (`bench/compact_memory.mjs`), a fold holds about 3x the old slab plus 6x the new one (the model said 4x the new
  one: inseam's 16:57 fold was planned at 18.2 MB and measured 38.9 MB), a split 8x plus the decoded vectors, and
  1 MiB is fixed; the fine means of a split commit are a phase of their own after the cells. Details in
  docs/update-path.md "Memory of a call".
- A split whose 2-means leaves one half empty (identical vectors) halves the entries under the one mean, so such a
  cell still shrinks.
- With splits, a compaction keeps up to 4.5 s more than the 2.5 s commit reserve, scaled by the fine means' bytes
  (all of it with a tree): before, it always kept 7 s, so under a deadline under about 8 s a call with splits
  started no cell.
- **Bulk build** (TypeScript, `@experimental`): `thread.bulkBuild({ store, gen, embedding | dim, lex, attrs,
  maxBytes })` stages documents with vectors (`add`) under `build/{gen}/`, then `seal()` and `step({ deadlineMs })`
  run sample, k-means (wasm), create, load (each stage replayed as an upsert into `k` cells, compacting when due)
  and compaction, in steps bounded by `maxBytes` and resumable from `build/{gen}/state.json`; `cleanup()` removes
  the staging objects. `bulkBuildPlan(n, dim, { maxBytes })` gives `k`, the cell and sample sizes and `maxCells`
  (about 1000 cells at dim 1024 and 32 MiB; larger builds belong in the Worker's build slots). See
  docs/embedding.md "A bulk build in bounded steps".
- `createGeneration({ means })` (TypeScript): rev 0 with `k` empty cells with those means.
- `upsert` (TypeScript) refuses `metas` and `texts` that are not strings or null with a 400 naming the entry, before
  the chunker, the embedder or the wasm: an object passed as a meta used to trap the wasm instance and reset it
  for every index in the isolate. `bulkBuild.add` checks the same when staging.
- **Trace envelopes** ([docs/observability.md](docs/observability.md)): every SDK operation (query, search,
  lexical search, open, get, listKeys, upsert, delete) builds one JSON envelope, the same schema in TypeScript,
  Python and the reference Worker: spans with their start, wall time and store work, counters, the CPU of each
  kernel (wasm calls timed in Node, the native `QueryRun` timing its scans, merge and rerank with the GIL released)
  and, opt-in, one event per store read (`traceEvents` / `trace_events`). `stats.trace` / `stats["trace"]`,
  `r.trace`, `index.openTrace` / `index.open_trace`; `open({ onTrace, traceSample })` /
  `open_index(on_trace=, trace_sample=)` hand a sampled share to a function. The interop test compares both SDKs'
  envelopes. Python's `KeyPage`, `UpsertResult` and `DeleteResult` gain a `trace` field (excluded from equality).
- **`pushed`**: the scan kernels count entries pushed into the top-T heap (`ScanStats.pushed`, the wasm scans'
  fourth stats slot, `stats.pushed`). Callers passing a three-slot stats array keep working.
- **Reference Worker**: `/query` returns its envelope (`trace`, `sdk: "worker"`); `TRACE_SAMPLE` (default `"0"`) logs
  a share of them as JSON lines and writes them to the `QUERY_METRICS` Analytics Engine dataset (`thread_queries`).
- **Profiling**: Criterion benches of the query kernels at g4's shape (`cargo bench -p thread-core`, real slab and
  codebook fixtures via `THREAD_BENCH_SLAB` / `THREAD_BENCH_PQ`), a `profiling` cargo profile (release with line
  tables) for flamegraphs, `bench/scenarios.mjs` (workload scenarios over the SDK), and `bench/query_bench.mjs`
  prints the Worker's per-span breakdown.

## 0.2.2 (2026-11-04)

- **Committing a segment merged elsewhere**: `index.commitMergedSegment({ run, readRev, key, bytes, count, keys })` /
  `commitMergedSegment(ctx, input)`. A process with the memory to read a large run whole (thread-core
  `segment::merge`, which the wasm `merge_segments` wraps) writes the merged object under `idx/{gen}/seg/`, and the
  index's writer commits it in place of the run. The object is opened first (container, section headers,
  directories) and its size checked, so a truncated or foreign object is refused before a revision names it.
  `merged` 0 and no revision when the head no longer lists the run contiguously. The segment gets
  `addedRev = readRev`: sets newer than the plan still hide its ids, and the lexical-only sets the merge applied
  drop once no segment predates them. For writers with little memory (a Durable Object) whose bounded
  `compactSegments({ maxInputBytes })` cannot keep a large index in shape. TypeScript only.

## 0.2.1 (2026-11-03)

- **Bounded lexical compaction**: `compactSegments({ maxInputBytes })` / `compact_segments(max_input_bytes=)`
  merges one contiguous run of segments whose bytes (plus 4 bytes per tombstoned id) fit the budget, for writers
  with little memory (a Durable Object). The run keeps its place and its newest `addedRev`; `merged` 0 when no two
  adjacent segments fit.
- **Cache keys**: the in-process cache (`MemoryCache`, any `BlobCache`) is scoped by the index's key prefix, as
  the Cache API was in 0.2.0, and so is a `store` passed as a `PrefixedBlobStore` without `prefix`.
- **Dense compaction in the TypeScript SDK**: `index.compact(opts)` / `compactDeltas(ctx, opts)` folds delta
  segments into slab revisions, splits cells over `maxCellEntries` and drops unreferenced tombstone sets in one
  isolate, bounded by `maxBytes` (estimated peak memory, default 48 MiB), `cellsPerRun` and `deadlineMs` (a cut slice
  commits its finished part); `r.more` tells whether to call again. Same objects as the Worker's compaction, byte for
  byte, and the same `compact.lock`. `index.compactionDue()` / `compactionStatus(manifest)` check the thresholds
  without I/O. Not in the Python SDK.
- **Switching generations from the SDK**: `setCurrent(store, { gen, rev?, expect? })` / `index.setCurrent` moves
  `idx/current.json` to another generation with a compare-and-swap (409 unless the pointer is `expect`);
  `gcGeneration` / `index.gc` is the Worker's `/build/gc` (keep, graceSec, dry run); `dropGeneration` deletes a
  generation the pointer left once the grace period has passed with no write to it. TypeScript only.
- **Scoped tombstones**: `upsert({ scope: "dense" | "lexical" })` (Python `scope=`) replaces one side of the
  documents: a vector for existing keys without touching their docs, texts and keys, or new texts and metas without
  the vector (attrs cannot drift between the sides). `TombRef.scope`; dense reads and the dense compaction use the
  dense view, segments, docs and keys the lexical view; sets drop per side, and segment compaction now drops the
  lexical-only ones. Manifests with scoped sets carry `features: ["scoped-tombstones"]`; readers refuse features
  they do not know (readers before 0.2.1 ignore `features` and would over-hide). The Worker reads the dense view,
  compacts per scope and takes `scope: "dense"` on `/upsert`.
- `BlobStore.delete` and `BlobStore.listObjects` (key, size, upload time), optional; implemented by the R2, S3,
  memory, file, prefixed and cached stores.
- `sdk/ts/package-lock.json` names the package `@aiuitech/thread-sdk`.

## 0.2.0 (2026-11-03)

First published version.

- **Embedding models** ([docs/embedding.md](docs/embedding.md)): `manifest.embedding` names the model a dense
  generation is for; `open({ embed })` / `open_index(embed=...)` takes the Workers AI binding, Workers AI REST
  credentials, an OpenAI-compatible key or a function; `search({ text })` embeds the query (and still fuses with
  BM25), `upsert({ texts })` embeds documents; `index.embed(texts, kind)`, `index.canEmbed`, `index.embedding`.
- **A dense generation from nothing**: `createGeneration` / `create_generation` / the Worker's `POST /create`
  publish one empty cell for a model (or a bare `dim`); it grows through upserts, the Worker's automatic compaction
  and cell splits. Readers clamp a manifest default `nprobe` to the cell count.
- **Worker**: `AI` and `EMBED_API_KEY` bindings; JSON `/query {text}` and `/upsert {texts}` are embedded in the
  orchestrator before forwarding; `POST /embed`.
- The TypeScript package is now `@aiuitech/thread-sdk` (was the unpublished `thread-sdk`); the import paths
  `@aiuitech/thread-sdk`, `@aiuitech/thread-sdk/node` and `@aiuitech/thread-sdk/wasm/thread_bg.wasm`.

Before 0.2.0 (unreleased, see the git history): blob-native dense index in R2/S3 (two-tier slabs, PQ scan tier,
centroid tree routing), BM25 segments and fusion in thread-core, keys and the docs store, attribute filters,
chunking, incremental updates with compaction and cell splitting, packs, cold-start work, the Python SDK.
