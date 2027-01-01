//! A thread index in Rust: open an index over a [`BlobStore`], then keyword (BM25), dense and hybrid search,
//! documents by id, records by key, and key listings. It gives the hits of the TypeScript SDK on the same index
//! (`tests/parity.rs` checks it against fixtures that SDK writes). A [`Writer`] creates generations, upserts,
//! deletes and compacts segments, with the bytes of the TypeScript writer (`tests/write_parity.rs`).
//!
//! ```no_run
//! use std::sync::Arc;
//! use thread_sdk::{block_on, DirBlobStore, Index, LexSearchOptions, OpenOptions};
//!
//! let store = Arc::new(DirBlobStore::new("/data/my-index"));
//! let index = block_on(Index::open(store, OpenOptions::default())).unwrap();
//! let r = block_on(index.lexical_search("deploy failed", 10, &LexSearchOptions::default())).unwrap();
//! for h in r.hits {
//!     println!("{} {}", h.id, h.score);
//! }
//! ```
//!
//! No async runtime is assumed: every call is a future that completes on any executor, and [`block_on`] drives
//! one on the current thread. The crate does not embed texts and has no HTTP client: a store
//! over a network is a [`BlobStore`] implementation of the caller's.

// Boxed futures of tuples are this crate's way to stay free of an async runtime.
#![allow(clippy::type_complexity)]

mod attrs;
mod chunk;
mod compact;
mod dense;
mod derive;
mod edges;
mod error;
mod index;
mod join;
mod json;
mod lex;
mod revision;
mod store;
pub mod wire;
mod write;

pub use attrs::{
    compile_filter, define_attrs, filter_matches, pack_attrs, schema_extends, AttrField,
    AttrSchema, FieldType,
};
pub use chunk::{chunk_index_of, chunk_key, chunk_text, Chunk, ChunkOptions};
pub use compact::{
    compact_last_key, compact_lock_key, compaction_limits, compaction_status, CompactOptions,
    CompactOutcome, CompactResult, CompactionLimits, CompactionPressure, CompactionStatus,
    SplitDone, COMPACT_DEFAULT_MAX_BYTES, COMPACT_LOCK_STALE_MS,
};
pub use dense::{Hit, HitSource, QueryOptions, QueryParams, QueryResult};
pub use derive::{derive_generation, DeriveOptions, DeriveResult};
pub use edges::{
    Edge, EdgeCounts, EdgeDirections, Neighbor, NeighborPage, NeighborsOptions, StoppedNode,
    TraverseOptions, TraverseResult, TraversedNode, MAX_EDGES, MAX_EDGE_KEYS, MAX_EDGE_KIND_BYTES,
    MAX_EDGE_META_BYTES, MAX_TRAVERSE_STEPS, MAX_UPSERT_EDGES,
};
pub use error::{Error, ErrorKind, Result};
pub use index::{
    DocsOption, Index, KeyRecord, ListKeysOptions, ListRank, OpenOptions, SearchHit, SearchParams,
    SearchRequest, SearchResult,
};
pub use join::{block_on, join_all};
pub use json::JsonValue;
pub use lex::{
    DocRecord, KeyPage, LexHit, LexIo, LexSearchOptions, LexSearchResult, MAX_LIST_KEYS,
};
pub use revision::{head_revision, load_rev_state, resolve_target, RevState};
pub use store::{
    BlobStore, BoxFuture, ByteRange, CountingBlobStore, DirBlobStore, MemoryBlobStore, ObjectHead,
    PrefixedBlobStore, PutOptions, ReadCounts, StoreError, StoreResult,
};
pub use thread_core::edges::{Direction, StepStats};
pub use write::{
    create_generation, create_lexical_generation, current_body, iso_time, latest_rev, read_current,
    Backoff, ChunkStats, Clock, Commit, CommitOutcome, Committer, CompactSegmentsResult,
    ConfigureResult, CreateGenerationOptions, CreateLexicalOptions, CreateResult, DeleteResult,
    Embedder, LiveCount, Nonce, SeenCurrent, StoreCommitter, UpsertInput, UpsertResult,
    UpsertScope, Writer, WriterOptions, WrittenKeys, COMMIT_ATTEMPTS, MAX_KEY_BYTES, MAX_UPSERT,
};
