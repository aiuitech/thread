import { join } from "./join.js";
/**
 * thread-sdk: query and update a thread blob-native search index (dense vectors, BM25 text, or both fused) from a
 * Cloudflare Worker.
 *
 *   import wasmModule from "@aiuitech/thread-sdk/wasm/thread_bg.wasm";
 *   import { Thread } from "@aiuitech/thread-sdk";
 *   const thread = await Thread.init({ wasmModule });                 // once per isolate
 *   const index = await thread.open({ bucket: env.BUCKET, waitUntil: ctx.waitUntil.bind(ctx) });
 *   const { hits } = await index.search({ text: "deploy failed", vector: embedding, topK: 10, docs: true });
 *   const { hits } = await index.query(vector, { topK: 10 });        // dense only
 *
 * An index for an embedding model (the index calls the model, it never runs one; docs/embedding.md):
 *   await thread.createGeneration({ store, gen: "docs", embedding: { provider: "workers-ai", model: "@cf/baai/bge-base-en-v1.5", dim: 768, options: { pooling: "cls" } } });
 *   const index = await thread.open({ bucket: env.BUCKET, embed: { ai: env.AI } });   // or { apiKey }, { accountId, apiToken }, (texts, kind) => ...
 *   await index.upsert({ keys: ["docs/a.md"], texts: [text], chunk: true });           // texts without vectors: embedded as documents
 *   const { hits } = await index.search({ text: "deploy failed", topK: 10, docs: true }); // embedded as a query, fused with BM25
 */
import init, * as W from "./wasm/thread.js";
import { CachedBlobStore, inWorkers, keepingCaches, keepsReads, MemoryCache, newTrace, nowMs, phaseStat, PrefixedBlobStore, R2BlobStore, roundMs, type BlobCache, type BlobStore, type BlobTrace, type CacheLike, type MissPolicy, type PhaseStat, type R2BucketLike } from "./store.js";
import { executeQuery, safeFree, type Base, type BaseStat, type ColdPolicy, type QueryOptions, type QueryResult, type RevState } from "./query.js";
import { dropGeneration, gcGeneration, setCurrent, type DropGenerationOptions, type DropGenerationResult, type GcOptions, type GcResult, type SetCurrentOptions, type SetCurrentResult } from "./generations.js";
import { openBulkBuild, type BulkBuild, type BulkBuildOptions } from "./build.js";
import { compactDeltas, compactionLimits, compactionStatus, type CompactionLimits, type CompactionStatus, type CompactOptions, type CompactResult } from "./compact.js";
import { commitMergedSegment, compactSegments, configureAttrs, configureLexical, createGeneration, createLexicalGeneration, deleteIds, deleteKeys, upsert, type CompactSegmentsResult, type ConfigureAttrsResult, type ConfigureLexicalResult, type CreateGenerationOptions, type CreateGenerationResult, type CreateLexicalOptions, type DeleteResult, type MergedSegmentInput, type UpsertInput, type UpsertResult, type WriterContext } from "./write.js";
import { normalizeRows, resolveEmbedder, splitRows, type EmbedKind, type EmbedOptions, type EmbeddingConfig, type TextEmbedder } from "./embed.js";
import { compileFilter, packAttrs, unpackAttrs, validateSchema, type AttrFieldSpec, type AttrFilterExpr, type AttrSchema, type AttrValues } from "./attrs.js";
import { chooseRouting, groupedTableOf, hasDense, keys, manifestFiles, parseManifest, resolveLexConfig, slabRevOf, ThreadError, type DeltaRef, type LexConfig, type Manifest, type QueryDefaults, type ResolvedLexConfig, type RoutingOption, type SegmentRef } from "./wire.js";
import { asF32, baseKeysOf, getRequired, loadRevState, resolveTarget, snapshotKeys, type RevTimeline } from "./revision.js";
import { LexIndex, LexSegment, MAX_LIST_KEYS, segHintOf, type DocRecord, type KeyPage, type LexIo, type LexSearchOptions, type LexSearchResult, type ListKeysOptions } from "./lex.js";
import { edgeCounts, neighbors, traverse, type EdgeCounts, type EdgeCountsOptions, type NeighborPage, type NeighborsOptions, type TraverseOptions, type TraverseResult } from "./edges.js";
import { ColdRouting } from "./cold.js";
import { isPackHeader, PackedBlobStore, PrefetchStore } from "./pack.js";
import { fetchWarmPack, revisionSlabKeys, seedWarmPack, WarmPrefixStore, type PrefixSeed, type WarmPackStats } from "./warm.js";
import { addIo, emitTrace, envelope, ioOf, mergeKernels, numericFields, phaseSpan, prefixCounters, shiftSpans, zeroIo, type TraceEnvelope, type TraceSink, type TraceSpan } from "./trace.js";

export * from "./wire.js";
export * from "./attrs.js";
export * from "./store.js";
export * from "./s3.js";
export * from "./lex.js";
export * from "./trace.js";
export * from "./routing.js";
export * from "./chunk.js";
export * from "./embed.js";
export { MAX_EDGES, MAX_EDGE_KEYS, MAX_EDGE_META_BYTES, MAX_EDGE_TYPE_BYTES, MAX_TRAVERSE_STEPS, MAX_UPSERT_EDGES, type Edge, type EdgeCounts, type EdgeCountsOptions, type EdgeDirection, type Neighbor, type NeighborPage, type NeighborsOptions, type TraversedNode, type TraverseOptions, type TraverseResult } from "./edges.js";
export type { ColdStat } from "./cold.js";
export * from "./pack.js";
export * from "./warm.js";
export type { Base, BaseStat, ColdPolicy, Hit, ParamSource, QueryOptions, QueryParams, QueryResult, QueryStats, QueryTimeline, RevState } from "./query.js";
export type { RevTimeline } from "./revision.js";
export { CROSS_SLAB_GAP, FILTER_WIDEN, Limiter, MULTI_COALESCE, QUERY_INFLIGHT, coalesceRuns, executeQuery, planCrossSlab, slabResident } from "./query.js";
export { dropGeneration, gcGeneration, setCurrent, supersededKey, type DropGenerationOptions, type DropGenerationResult, type GcOptions, type GcResult, type SetCurrentOptions, type SetCurrentResult } from "./generations.js";
export { COMPACT_DEFAULT_MAX_BYTES, COMPACT_LOCK_STALE_MS, compactDeltas, compactionExceeded, compactionLimits, compactionPressure, compactionStatus, tombDroppable, tombMergeRuns, type CompactionLimits, type CompactionPressure, type CompactionStatus, type CompactOptions, type CompactResult, type CompactWasm, type SplitDone } from "./compact.js";
export type { UpsertScope, CompactSegmentsResult, ConfigureAttrsResult, ConfigureLexicalResult, CreateGenerationOptions, CreateGenerationResult, CreateLexicalOptions, DeleteResult, Embedder, MergedSegmentInput, SlabWasm, UpsertInput, UpsertResult } from "./write.js";
export { CREATE_DEFAULTS, commitMergedSegment, createGeneration, createLexicalGeneration } from "./write.js";
export { BulkBuild, bulkBuildPlan, openBulkBuild, type BulkBuildOptions, type BulkBuildState, type BulkDocs, type BulkPhase, type BulkStepResult } from "./build.js";

/** A document fetched by key: its id and `docs` entry. */
export interface KeyRecord extends DocRecord {
	key: string;
}

/** A unified search: text, vector or both. */
export interface SearchRequest {
	/**
	 * The query text: BM25 over the lexical segments and, when the generation names its embedding model and the
	 * index can call it (`open({ embed })`), also embedded for the dense list unless `vector` is given or `embed` is
	 * false.
	 */
	text?: string;
	/** A promised embedding overlaps lexical search. Null or rejection falls back to that list when available. */
	vector?: Float32Array | number[] | Promise<Float32Array | number[] | null>;
	/** Drop dense-only hits below this score after fusion, before reading documents. */
	minDenseScore?: number;
	/**
	 * Whether to embed `text` for the dense list (default: when the index can embed and no `vector` is given).
	 * `true` fails when the index cannot embed; `false` keeps the text lexical-only.
	 */
	embed?: boolean;
	/** Results to return (default 10). */
	topK?: number;
	/** Depth of each list before fusion (default `manifest.lex.defaults.recallK`, else max(topK, 50)). */
	recallK?: number;
	/** RRF constant (default `manifest.lex.defaults.rrfK`, else 60). */
	rrfK?: number;
	/** RRF list weights (default from the manifest, else 1 / 1). */
	weights?: { dense?: number; lexical?: number };
	/** Dense query options (nprobe, rerank, ...). */
	dense?: QueryOptions;
	/** Resolve each hit through the `docs` store: `true` for the metadata, `"text"` for the stored text too. */
	docs?: boolean | "text";
	/**
	 * Attribute filter on both lists: field conditions under the generation's schema (`{tenant: 5, lang: {$in:
	 * ["en", "fr"]}}`; `{attrs: {$any: 1}}` on the raw word without one). The dense scan applies it before top-k
	 * insertion (widening its probes up to `dense.maxNprobe`); the BM25 list is taken deeper and resolved through
	 * the `docs` store (see `LexSearchOptions`).
	 */
	filter?: AttrFilterExpr;
	/**
	 * Only these document ids may be returned, a must-clause on both lists. The BM25 list keeps to them inside its scan,
	 * so it is exact for the set. The dense list keeps them after its scan (at `recallK` depth), so a dense-only match
	 * of the set that ranks below that depth in the whole index is not found. An empty list returns nothing.
	 */
	ids?: readonly number[];
}

export interface SearchHit {
	id: number;
	/** The fused RRF score (hybrid), the cosine (dense only) or the BM25 score (lexical only). */
	score: number;
	/** Position in each list this hit appeared in (1-based) and its list score. */
	dense?: { rank: number; score: number };
	lexical?: { rank: number; score: number };
	/** With `docs`: the document's metadata (and text); `null` when the id has no docs entry. */
	doc?: DocRecord | null;
}

export interface SearchResult {
	hits: SearchHit[];
	mode: "dense" | "lexical" | "hybrid";
	params: { topK: number; recallK: number; rrfK: number; weights: { dense: number; lexical: number } };
	/** The dense query's result (when a vector was given). */
	dense?: QueryResult;
	/** The lexical query's result (when a text was given). */
	lexical?: LexSearchResult;
	stats: {
		docsIo?: LexIo;
		timing: { total: number; vector?: number; dense: number; lexical: number; docs: number };
		/** The search's trace envelope: `embed`, `dense` (the query's phases), `lexical`, `fuse`, `docs` spans. */
		trace: TraceEnvelope;
	};
}
/** The raw wasm-bindgen bindings (advanced use: build jobs, slab tools). */
export type WasmBindings = typeof W;

/**
 * The cold-start timeline of `thread.open` (`index.openStats`): each step's wall time (ms) and store work (origin
 * reads, cache hits/misses, bytes). Python's `index.open_stats` has the same fields, without `wasmInit`.
 */
export interface OpenStats {
	/** Wall time of `open` (ms): current + manifest + slabs + base, plus parsing. */
	total: number;
	/** How long `Thread.init` took (wasm instantiation + panic hook; once per isolate, not part of `total`). */
	wasmInit: number;
	/** `idx/current.json` (or listing the generation's manifests); zero work for a pinned (gen, rev). */
	current: PhaseStat;
	/** The manifest revision (no read when `current.json` carries an inline copy, or a pack / base pack served it). */
	manifest: PhaseStat;
	/** The slabs table and the tombstone sets (read concurrently). */
	slabs: PhaseStat;
	/**
	 * The routing table and PQ codebook (`coarse.f32`, the `routing` table, `pq.bin`) read and loaded into wasm; with
	 * `coldRouting: "tree"` the cold base instead (centroid tree as `files.fine`, codebook). Null without a dense index.
	 */
	base: BaseStat | null;
	/**
	 * How the open's objects were fetched up front (`basePack`): from the revision's base pack (`"base-pack"`), from
	 * a `PackedBlobStore`'s base range (`"index-pack"`), started all at once after the manifest (`"files"`), or not
	 * at all (`"none"`, `basePack: false`); the wall time until then and the work of the pack read (objects served
	 * from a pack count here only; reads started early count in the step that uses them), and the pack key tried.
	 */
	prefetch: PhaseStat & { source: "base-pack" | "index-pack" | "files" | "none"; key: string | null };
	/**
	 * When the store is a `PackedBlobStore`: its own open (one suffix read of footer + directory, `getTail`; a HEAD and
	 * a directory read on stores without it; `PackedBlobStore.openStats`). It happened before `open` (when the pack
	 * store was created), so it is not part of `total`.
	 */
	pack?: PhaseStat;
}

export interface ThreadInitOptions {
	/** The compiled `thread_bg.wasm` (`import wasmModule from "@aiuitech/thread-sdk/wasm"` with the Cloudflare Vite plugin or Wrangler). */
	wasmModule: WebAssembly.Module;
}

/** `onTrace` / `traceSample` (from `TraceSink`) receive one trace envelope per operation (docs/observability.md). */
export interface OpenOptions extends TraceSink {
	/** R2 binding (sugar for `store: new R2BlobStore(bucket)`). */
	bucket?: R2BucketLike;
	/** Any BlobStore (`R2BlobStore`, `S3BlobStore`, `MemoryBlobStore`, your own). One of `bucket`/`store` is required. */
	store?: BlobStore;
	/** Key prefix in front of `idx/` when the bucket holds several indexes (e.g. `"tenants/a/"`). */
	prefix?: string;
	/** Read this generation (default: the one `idx/current.json` names). */
	gen?: string;
	/** Read this manifest revision (default: current.json's rev, or the generation's head). With `gen`, pins the index. */
	rev?: number;
	/**
	 * A cache in front of the store: the Workers Cache API (`caches.default` by default when available), or an
	 * in-process `BlobCache` (`MemoryCache`, `DiskCache` from `thread-sdk/node`). Outside Workers a remote store
	 * (S3) gets a 256 MB `MemoryCache` by default. `false` disables caching.
	 */
	cache?: CacheLike | BlobCache | false;
	/** Synthetic origin of the cache keys (default `https://vib-sdk.cache/`); the index's key prefix follows it. */
	cacheOrigin?: string;
	/** What a slab-prefix cache miss reads (see `MissPolicy`): default `"whole"` for the Cache API, `"range+warm"` for an in-process cache. */
	missPolicy?: MissPolicy;
	/** `"range+warm"`: background whole-object fetches at once (default 2). */
	warmConcurrency?: number;
	/**
	 * Cache API only: the block size of the block cache that serves range reads of lexical segments over 2 MiB
	 * (`CachedBlobStoreOptions.blockBytes`; default 1 MiB, 0 = off: those reads go to the store uncached).
	 */
	blockBytes?: number;
	/** Blocks the block cache holds in memory at once (`CachedBlobStoreOptions.blockBuffers`; default 16 MiB worth). */
	blockBuffers?: number;
	/** `ctx.waitUntil`, so background cache fills outlive the response. */
	waitUntil?: (p: Promise<unknown>) => void;
	/**
	 * Opens connections to a remote store while `open` loads the index, so the first query does not pay the TLS
	 * handshakes: `true` = as many as the store's `inflight` (32 against S3 from Node), a number = that many, `false`
	 * = none. Default on for remote stores that support it (`S3BlobStore`) outside Workers.
	 */
	warmup?: boolean | number;
	/** Cold-path policy applied to every query (see `ColdPolicy`); off by default. */
	coldPolicy?: ColdPolicy;
	/**
	 * How the index embeds texts when the generation names its model (`manifest.embedding`): the Workers AI binding
	 * (`{ ai: env.AI }`), Workers AI REST credentials (`{ accountId, apiToken }`), an OpenAI-compatible key
	 * (`{ apiKey }`), or a function `(texts, kind) => vectors` (used for any provider). Without it, `search` needs a
	 * `vector` and `upsert` needs `vectors` or `embed`.
	 */
	embed?: TextEmbedder | EmbedOptions;
	/**
	 * How often a query checks `current.json` for a new revision (ms; default 30 000; 0 = only `refresh()`). The check
	 * runs in the background: the query that triggers it reads the current revision, and the switch happens once the
	 * new revision's manifest, slabs table, tombstones, new delta segments and (if they changed) base files are loaded.
	 */
	refreshInterval?: number;
	/** Bytes of slab prefixes / delta and lexical segments a revision switch prefetches into the cache (default 64 MB; 0 = none, as without a cache). */
	prefetchBytes?: number;
	/** Delta segments kept in memory across queries (bytes; default 40 MB). */
	deltaCacheBytes?: number;
	/** Transient lexical bytes (buckets, posting lists, texts) each segment reader may hold (default 8 MB). */
	lexTransientBytes?: number;
	/**
	 * Routing table to load (default `"f32"`, the 25 MB `fine.f32` at 4096 x 1536): `"f16"` (half the bytes) or
	 * `"i8"` (a quarter), decoded to f32 on load, or `"auto"` for the smallest the revision has. A revision without
	 * the table falls back to f32. The table only picks which cells to probe; slabs are scored with their own f32
	 * means. See docs/query-path.md for the measured probe overlap and recall.
	 */
	routing?: RoutingOption;
	/**
	 * `"tree"`: a cold open does not wait for the routing table. It loads the centroid tree (0.8 MB at 4096 cells) and
	 * the PQ codebook, and the first queries rank the cells of the tree's best `coldBeam` groups, range-reading just
	 * those groups' means from the tree-grouped table; the full table (`routing`) loads in the background and takes
	 * over once it is in. Needs a revision with `manifest.routing.grouped` for its tree, else the open waits for the
	 * full table as usual. Default `"off"`.
	 */
	coldRouting?: "tree" | "off";
	/** Groups ranked per cold-routed query (default: `manifest.defaults.beam`, else 16). See docs/query-path.md. */
	coldBeam?: number;
	/**
	 * Base packs (default true): a cold open first GETs the revision's base pack
	 * (`idx/{gen}/base.{rev}.threadpack`, `base.cold.{rev}` with `coldRouting: "tree"`), every object the open reads in
	 * one object, in parallel with the manifest; from a `PackedBlobStore` it reads the pack's recorded base range. Without
	 * a pack, the open starts every read as soon as the manifest is in. `false`: the reads one after another, as before.
	 */
	basePack?: boolean;
	/**
	 * Key of a warm pack (`meta.kind: "warm"`, see warm.ts): the scan prefixes of the most-probed slabs in one object.
	 * `open` starts ONE GET of it right away and does not wait for it; once it is in, its prefixes (those of slabs the
	 * open revision reads) are served from memory, so a query probing those cells skips their prefix reads. They go
	 * into the in-process cache when it holds prefixes (`MemoryCache`: a prefix hit that asked for `fill` then warms
	 * the whole slab in the background under the cache's miss policy, and counts as resident for `coldPolicy`), else
	 * into a prefix layer in front of the store (`index.warmLayer`). Phase-2 reads of those slabs still go to the
	 * store. The key is read from `store`/`bucket` (with `prefix`, around an in-process cache), or from the inner store
	 * of a `PackedBlobStore`. `index.warmReady` resolves when it is seeded; `index.warmStats` says how it went.
	 * Measured: no gain on the dbpedia workload (docs/cold-start.md, "Warm packs"); opt-in.
	 */
	warmPack?: string;
}

/** One wasm instance per isolate. `Thread.init` once, then `open` indexes (or `createGeneration` a new one). */
export class Thread {
	/** Bumped on every reset; wasm objects created under an older epoch are invalid and must not be freed. */
	epoch = 0;
	resets = 0;
	/** How long `Thread.init` took (ms): wasm instantiation and the panic hook. */
	initMs = 0;
	private raw: W.InitOutput | null = null;
	private readonly resetListeners = new Set<() => void>();
	private constructor(readonly module: WebAssembly.Module) {}

	static async init(opts: ThreadInitOptions): Promise<Thread> {
		const t0 = nowMs();
		const v = new Thread(opts.wasmModule);
		// wasm-bindgen keeps one instance per module scope: a second init() with another module is a no-op.
		v.raw = await init({ module_or_path: opts.wasmModule });
		W.init_panic_hook();
		v.initMs = roundMs(nowMs() - t0);
		return v;
	}

	/** The raw bindings (every wasm export). */
	get wasm(): WasmBindings {
		return W;
	}

	/** Current size of the wasm linear memory (never shrinks). */
	memoryBytes(): number {
		return this.raw?.memory.buffer.byteLength ?? 0;
	}

	/** Called after a reset; indexes drop their wasm objects (Searcher, PqCodebook) without freeing them. */
	onReset(fn: () => void): () => void {
		this.resetListeners.add(fn);
		return () => this.resetListeners.delete(fn);
	}

	/**
	 * After a trap (`WebAssembly.RuntimeError`) the instance is poisoned: re-instantiate it, reinstall the panic
	 * hook and invalidate every wasm object created before.
	 */
	reset(reason: unknown): void {
		this.resets++;
		this.epoch++;
		console.error(`thread-sdk: wasm trap, resetting instance (reset #${this.resets}): ${reason instanceof Error ? `${reason.message}\n${reason.stack ?? ""}` : String(reason)}`);
		W.__wbg_reset_state();
		W.init_panic_hook();
		for (const fn of this.resetListeners) fn();
	}

	/** Runs wasm-using work; on a trap resets the instance and retries once (also when another request reset it mid-flight). */
	async withRecovery<T>(label: string, fn: (attempt: number) => Promise<T>): Promise<T> {
		const epoch = this.epoch;
		try {
			return await fn(1);
		} catch (e) {
			const trap = e instanceof WebAssembly.RuntimeError;
			if (!trap && epoch === this.epoch) throw e;
			if (trap && epoch === this.epoch) this.reset(e);
			else console.error(`thread-sdk: ${label}: retrying after a concurrent wasm reset: ${e instanceof Error ? e.message : String(e)}`);
			return await fn(2);
		}
	}

	open(opts: OpenOptions): Promise<ThreadIndex> {
		return ThreadIndex.open(this, opts);
	}

	/** Publishes a dense generation from nothing, for an embedding model or a vector size (see `createGeneration`). */
	createGeneration(opts: CreateGenerationOptions): Promise<CreateGenerationResult> {
		return createGeneration(W, opts);
	}

	/**
	 * @experimental Starts or resumes a bulk build of a dense generation (`build/{gen}/state.json`): `add` stages
	 * documents with vectors, `seal` fixes the layout, `step` advances sample, k-means, create, load and compaction in
	 * bounded calls until `done` (see `BulkBuild`).
	 */
	bulkBuild(opts: BulkBuildOptions): Promise<BulkBuild> {
		return openBulkBuild(this, opts);
	}
}

/** Bytes a revision switch prefetches by default (`OpenOptions.prefetchBytes`). */
export const DEFAULT_PREFETCH_BYTES = 64 * 1024 * 1024;

interface BaseSlot extends Base {
	users: number;
	dropped: boolean;
}

interface SegSlot {
	seg: LexSegment;
	epoch: number;
	users: number;
	dropped: boolean;
}

interface LexSlot {
	rev: number;
	gen: string;
	index: LexIndex;
	segs: SegSlot[];
	epoch: number;
	users: number;
	dropped: boolean;
}

/** An opened index: one (gen, rev) snapshot plus the generation's routing table in wasm memory. */
export class ThreadIndex {
	private readonly hitSources = new WeakMap<SearchHit, { rev: RevState; id: number; segment?: number }>();
	readonly store: BlobStore;
	/** Where `open` spent its time and reads (see `OpenStats`). */
	openStats!: OpenStats;
	/** The open's trace envelope (the `openStats` steps as spans). */
	openTrace!: TraceEnvelope;
	private revState: RevState;
	private base: BaseSlot | null = null;
	private basePromise: Promise<BaseSlot> | null = null;
	/** The prefetching view the open reads through (null after the open). */
	private openStore: BlobStore | null = null;
	/** Cold routing (`coldRouting: "tree"`) while the full routing table loads. */
	private cold: BaseSlot | null = null;
	private coldPromise: Promise<BaseSlot> | null = null;
	private readonly pinned: boolean;
	private readonly refreshInterval: number;
	private lastCheck = 0;
	private refreshing: Promise<boolean> | null = null;
	private refreshStarted = 0;
	private closed = false;
	private readonly deltaCache = new Map<string, Promise<Uint8Array>>();
	private readonly deltaBudget: number;
	private readonly unsubscribe: () => void;
	/** Lexical segment readers by key (wasm objects of `epoch`), shared across revisions with refcount protection. */
	private segCache = new Map<string, SegSlot>();
	private lex: LexSlot | null = null;
	/** Handle-wide semaphore bounding concurrent cold segment opens across all callers (with 30 s stale reclamation). */
	private readonly openHolders = new Set<{ since: number }>();
	private readonly openWaiters: (() => void)[] = [];
	/**
	 * The warm-pack prefix layer in front of the store (`OpenOptions.warmPack` without an in-process cache that holds
	 * the prefixes itself), else null.
	 */
	readonly warmLayer: WarmPrefixStore | null = null;
	/** Where the warm pack's prefixes went (the cache store or `warmLayer`). */
	private warmTarget: (PrefixSeed & { retain(keep: (key: string) => boolean): void }) | null = null;
	/** How loading the warm pack went (null without one); updated in place as it loads. */
	warmStats: WarmPackStats | null = null;
	/** Resolves once the warm pack is seeded (or failed: see `warmStats.error`); null without one. Never rejects. */
	warmReady: Promise<WarmPackStats | null> = Promise.resolve(null);
	/** The embedder resolved for the current `manifest.embedding` (keyed by its JSON); null = cannot embed. */
	private embedderFor: { key: string; fn: ((texts: readonly string[], kind: EmbedKind) => Promise<Float32Array[]>) | null } | null = null;

	private constructor(
		readonly thread: Thread,
		store: BlobStore,
		rev: RevState,
		private readonly opts: OpenOptions,
	) {
		this.store = store;
		this.revState = rev;
		this.pinned = opts.gen !== undefined && opts.rev !== undefined;
		this.refreshInterval = opts.refreshInterval ?? 30_000;
		this.deltaBudget = opts.deltaCacheBytes ?? 40 * 1024 * 1024;
		this.lastCheck = Date.now();
		this.unsubscribe = thread.onReset(() => {
			// The Searcher/PqCodebook (and the lexical readers) belong to the dead instance: drop them without free().
			if (this.base) this.base.dropped = true;
			this.base = null;
			this.basePromise = null;
			if (this.cold) this.cold.dropped = true;
			this.cold = null;
			this.coldPromise = null;
			for (const v of this.segCache.values()) v.dropped = true;
			this.segCache.clear();
			if (this.lex) this.lex.dropped = true;
			this.lex = null;
		});
	}

	static async open(thread: Thread, opts: OpenOptions): Promise<ThreadIndex> {
		let store: BlobStore | undefined = opts.store ?? (opts.bucket ? new R2BlobStore(opts.bucket) : undefined);
		if (!store) throw new ThreadError("open: pass a `bucket` (R2 binding) or a `store`", 400);
		if (opts.prefix) store = new PrefixedBlobStore(store, opts.prefix);
		let cache: CacheLike | BlobCache | null = opts.cache === false ? null : (opts.cache ?? ((globalThis as { caches?: { default?: CacheLike } }).caches?.default ?? null));
		// Outside Workers there is no Cache API: a remote store gets an in-process cache, like the Python SDK.
		if (!cache && opts.cache === undefined && store.remote && !inWorkers()) cache = new MemoryCache();
		// The cache sits in front of the prefixed store, so it sees keys without the prefix: every index in a bucket
		// has an `idx/g1/seg/1.thread`. The prefix scopes every cache key (Cache API URL and in-process cache), or
		// indexes that share a cache would read each other's `current.json`, manifests and segments.
		const scope = keyPrefix(store).replace(/^\/+/, "");
		if (cache) store = new CachedBlobStore(store, cache, { origin: opts.cacheOrigin, scope, waitUntil: opts.waitUntil, missPolicy: opts.missPolicy, warmConcurrency: opts.warmConcurrency, blockBytes: opts.blockBytes, blockBuffers: opts.blockBuffers });
		const t0 = nowMs();
		const at = Date.now();
		// The warm pack's one GET starts first and runs alongside the whole open; nothing waits for it. Its prefixes
		// go into the in-process cache when it can hold prefixes (`MemoryCache`), else into a prefix layer in front of
		// the store.
		let warm: { target: PrefixSeed & { retain(keep: (key: string) => boolean): void }; layer: WarmPrefixStore | null; got: Promise<{ bytes: Uint8Array; stat: PhaseStat }> } | null = null;
		if (opts.warmPack) {
			// Read around an in-process cache (the pack is not an index object), through the Cache API (shared, worth it).
			const source = opts.store instanceof PackedBlobStore ? opts.store.inner : store instanceof CachedBlobStore && store.blobCache ? store.inner : store;
			const got = fetchWarmPack(source, opts.warmPack, t0);
			got.catch(() => {});
			if (store instanceof CachedBlobStore && store.seedsPrefixes) warm = { target: store, layer: null, got };
			else {
				const layer = new WarmPrefixStore(store);
				warm = { target: layer, layer, got };
				store = layer;
			}
		}
		// Connection warm-up overlaps the open's own sequential reads (current.json, manifest, base files).
		const warmN = opts.warmup ?? (store.remote && !inWorkers());
		const n = typeof warmN === "number" ? warmN : warmN ? (store.inflight ?? 12) : 0;
		if (n > 0 && store.warmup) {
			const p = store.warmup(n).catch(() => {});
			opts.waitUntil?.(p);
		}
		const tl: RevTimeline = {};
		// The open's reads go through a prefetching view: a pack's base range, the base pack, or the files started
		// together. A PackedBlobStore's base range (it starts with idx/current.json) is read before anything else.
		// A manifest inlined in current.json saves its GET (and the base files start right after current.json).
		const pre = new PrefetchStore(store);
		const fromPack = await prefetchIndexPack(pre, opts);
		const tCurrent = nowMs() - t0;
		const target = await resolveTarget(fromPack ? pre : store, opts.gen, opts.rev, tl);
		const tPrefetch = nowMs() - t0;
		const prefetch = fromPack && (target.manifest || pre.has(keys.manifest(target.gen, target.rev))) ? fromPack : await prefetchOpen(store, pre, target.gen, target.rev, opts, target.manifest);
		const tRev = nowMs() - t0;
		const rev = await loadRevState(pre, target.gen, target.rev, tl, target.manifest);
		const tBase = nowMs() - t0;
		const ix = new ThreadIndex(thread, store, rev, opts);
		ix.openStore = pre;
		if (warm) ix.startWarm(warm.target, warm.layer, warm.got, opts.warmPack!, t0);
		const loaded: { stat?: BaseStat } = {};
		if (hasDense(rev.manifest)) {
			if (ix.coldWanted(rev)) {
				// Cold routing: wait for the tree and the codebook only; the full table loads in the background.
				await ix.acquireCold(loaded).then((s) => ix.releaseBase(s));
				ix.loadFullInBackground();
			} else await ix.acquireBase(loaded).then((s) => ix.releaseBase(s));
		}
		ix.openStore = null; // the prefetched bytes are not kept
		const none = phaseStat(0, newTrace());
		ix.openStats = { total: roundMs(nowMs() - t0), wasmInit: thread.initMs, current: tl.current ?? none, prefetch, manifest: tl.manifest ?? none, slabs: tl.slabs ?? none, base: loaded.stat ?? null };
		if (opts.store instanceof PackedBlobStore) ix.openStats.pack = opts.store.openStats;
		ix.openTrace = openEnvelope(ix.openStats, at, { current: tCurrent, prefetch: fromPack ? 0 : tPrefetch, revision: tRev, base: tBase }, rev);
		emitTrace(opts, ix.openTrace);
		return ix;
	}

	get manifest(): Manifest {
		return this.revState.manifest;
	}
	get gen(): string {
		return this.revState.gen;
	}
	get rev(): number {
		return this.revState.rev;
	}
	get dim(): number {
		return this.revState.manifest.dim;
	}
	/** Fine cells (`k1 * k2`). */
	get cells(): number {
		return this.revState.manifest.k1 * this.revState.manifest.k2;
	}
	/** Slab format: 1 int8 only, 2 sq4 + sq8, 3 pq + sq8. */
	get format(): number {
		return this.revState.format;
	}
	/** The query defaults a query without explicit parameters uses. */
	get defaults(): QueryDefaults {
		return this.revState.manifest.defaults ?? { nprobe: 1, rerank: 32, pc: 0 };
	}
	/** The revision state (manifest, slabs table, deltas, tombstones, segments) queries read. */
	get revision(): RevState {
		return this.revState;
	}
	/** Whether the generation has a dense (vector) index. A lexical-only generation has none. */
	/** The embedding model the generation is for (`manifest.embedding`), or null. */
	get embedding(): EmbeddingConfig | null {
		return this.revState.manifest.embedding ?? null;
	}

	/** Whether `embed` works: the generation names a model and `open({ embed })` gave a way to call it. */
	get canEmbed(): boolean {
		return this.embedder() !== null;
	}

	/**
	 * Embeds texts through the generation's model (`manifest.embedding`): one unit-normalized row per text, as a
	 * `"query"` (search) or a `"document"` (upsert), with the config's prefix. Throws when the index cannot embed.
	 */
	async embed(texts: readonly string[], kind: EmbedKind): Promise<Float32Array[]> {
		const fn = this.embedder();
		if (!fn) throw new ThreadError(this.embedding ? `this index cannot embed: open({ embed }) with credentials or a function for ${this.embedding.provider} ${this.embedding.model}` : "this generation names no embedding model (createGeneration({ embedding }))", 400);
		if (!texts.length) return [];
		return fn(texts, kind);
	}

	private embedder(): ((texts: readonly string[], kind: EmbedKind) => Promise<Float32Array[]>) | null {
		const cfg = this.revState.manifest.embedding;
		if (!cfg) return null;
		const key = JSON.stringify(cfg);
		if (this.embedderFor?.key === key) return this.embedderFor.fn;
		let fn: ((texts: readonly string[], kind: EmbedKind) => Promise<Float32Array[]>) | null = null;
		const e = this.opts.embed;
		try {
			const inner = e === undefined ? (cfg.provider === "custom" ? null : resolveEmbedder(cfg)) : resolveEmbedder(cfg, typeof e === "function" ? { embedder: e } : e);
			if (inner) fn = async (texts, kind) => normalizeRows(await inner(texts, kind), `${cfg.provider} ${cfg.model}`);
		} catch (err) {
			// No credentials for the provider: the index reads and takes vectors, but cannot embed.
			if (!(err instanceof ThreadError && err.status === 400)) throw err;
		}
		this.embedderFor = { key, fn };
		return fn;
	}

	get hasDense(): boolean {
		return hasDense(this.revState.manifest);
	}
	/** The lexical / docs configuration (`manifest.lex`, defaults filled in), or null. */
	get lexConfig(): ResolvedLexConfig | null {
		return resolveLexConfig(this.revState.manifest);
	}
	/** The lexical / docs segments of the revision, oldest first. */
	get segments(): SegmentRef[] {
		return this.revState.segments;
	}
	/** The attribute schema (`manifest.attrs`), or null: the raw 32-bit word is then the one field, `attrs`. */
	get attrSchema(): AttrSchema | null {
		return this.revState.manifest.attrs ? validateSchema(this.revState.manifest.attrs) : null;
	}
	/** Packs field values into a document's attrs word under the schema (`{tenant: 5, lang: "en"}`). */
	packAttrs(values: AttrValues): number {
		return packAttrs(this.attrSchema, values);
	}
	/** The field values of a hit's `attrs` word under the schema. */
	unpackAttrs(word: number): Record<string, number | string | boolean> {
		return unpackAttrs(this.attrSchema, word);
	}
	/** Compiles a filter expression against the schema into the words `query({filter})` and `search({filter})` take. */
	compileFilter(filter: AttrFilterExpr | null | undefined): Uint32Array {
		return compileFilter(this.attrSchema, filter);
	}

	/**
	 * Re-reads `idx/current.json` (or the generation's head) and switches to the new revision if it changed.
	 * Returns true when the revision changed. A pinned index (`gen` and `rev` given) never changes.
	 */
	refresh(): Promise<boolean> {
		if (this.closed) throw new ThreadError("index is closed", 400);
		if (this.pinned) return Promise.resolve(false);
		// A refresh started by a request that ended may never settle (Workers): start over after a minute.
		if (this.refreshing && Date.now() - this.refreshStarted < 60_000) return this.refreshing;
		this.refreshStarted = Date.now();
		const p = (async () => {
			const t = await resolveTarget(this.store, this.opts.gen, undefined);
			this.lastCheck = Date.now();
			if (t.gen === this.revState.gen && t.rev === this.revState.rev) return false;
			await this.useRevision(t.gen, t.rev, t.manifest);
			return true;
		})();
		this.refreshing = p;
		p.finally(() => {
			if (this.refreshing === p) this.refreshing = null;
		}).catch(() => {});
		return p;
	}

	/** Seeds the warm-pack target once the warm pack's GET lands (only prefixes of slabs the current revision reads). */
	private startWarm(target: PrefixSeed & { retain(keep: (key: string) => boolean): void }, layer: WarmPrefixStore | null, got: Promise<{ bytes: Uint8Array; stat: PhaseStat }>, key: string, t0: number): void {
		(this as { warmLayer: WarmPrefixStore | null }).warmLayer = layer;
		this.warmTarget = target;
		const st: WarmPackStats = { key, state: "loading", target: layer ? "layer" : "cache", fetch: null, entries: 0, seeded: 0, skipped: 0, seededBytes: 0, readyMs: null };
		this.warmStats = st;
		this.warmReady = got
			.then(({ bytes, stat }) => {
				st.fetch = stat;
				if (this.closed) throw new ThreadError("index closed while the warm pack loaded");
				const current = revisionSlabKeys(this.revState);
				const r = seedWarmPack(bytes, target, (k) => current.has(k));
				Object.assign(st, { entries: r.entries, seeded: r.seeded, skipped: r.skipped, seededBytes: r.seededBytes, state: "ready", readyMs: roundMs(nowMs() - t0) });
				return st;
			})
			.catch((e: unknown) => {
				st.state = "failed";
				st.error = e instanceof Error ? e.message : String(e);
				console.error(`thread-sdk: warm pack ${key} not used: ${st.error}`);
				return st;
			});
		this.opts.waitUntil?.(this.warmReady);
	}

	/** Starts a background refresh when `refreshInterval` has elapsed (queries never wait for it). */
	private maybeRefresh(): void {
		if (this.refreshInterval <= 0 || this.pinned || Date.now() - this.lastCheck <= this.refreshInterval) return;
		this.lastCheck = Date.now();
		const p = this.refresh().catch((e: unknown) => console.error(`thread-sdk: refresh failed: ${e instanceof Error ? e.message : String(e)}`));
		this.opts.waitUntil?.(p);
	}

	/**
	 * Switches to (gen, rev); drops delta and lexical segments the new revision no longer lists. Before switching it
	 * loads what the first query on the new revision would otherwise wait for: the manifest, slabs table and
	 * tombstones, the base files when they changed (routing table, PQ codebook) and the new delta segments; then it
	 * warms the rest of the difference (`warm`) in the background. `manifest`: its manifest when already known (an
	 * inline copy in `idx/current.json`), saving the GET.
	 */
	async useRevision(gen: string, rev: number, manifest?: Manifest): Promise<void> {
		const prev = this.revState;
		const next = await loadRevState(this.store, gen, rev, undefined, manifest);
		const epoch = this.thread.epoch;
		let pre: BaseSlot | null = null;
		const haveBase = (this.base && this.base.key === next.baseKey && !this.base.dropped) || (this.basePromise && !this.base && prev.baseKey === next.baseKey);
		if (hasDense(next.manifest) && !haveBase) {
			const b = await loadBase(this.store, next, epoch, undefined, this.opts.routing);
			pre = { ...b, users: 0, dropped: false };
		}
		const total = next.deltas.reduce((a, d) => a + d.bytes, 0);
		if (total <= this.deltaBudget) await Promise.all(next.deltas.filter((d) => !this.deltaCache.has(d.key)).map((d) => this.getDelta(d, newTrace(), next, true).catch(() => {})));
		if (this.closed) {
			if (pre && pre.epoch === this.thread.epoch) freeBase(pre);
			return;
		}
		this.revState = next;
		if (this.warmTarget) {
			const current = revisionSlabKeys(next);
			this.warmTarget.retain((k) => current.has(k));
		}
		const listed = new Set(next.deltas.map((d) => d.key));
		for (const k of this.deltaCache.keys()) if (!listed.has(k)) this.deltaCache.delete(k);
		const segs = new Set(next.segments.map((s) => s.key));
		for (const [k, v] of this.segCache) {
			if (segs.has(k)) continue;
			this.segCache.delete(k);
			this.dropSeg(v);
		}
		this.dropLex();
		if (this.base && this.base.key !== next.baseKey) this.dropBase();
		if (this.cold && this.cold.key !== coldKeyOf(next)) this.dropCold();
		if (pre) {
			if (pre.epoch !== this.thread.epoch) pre.dropped = true; // a reset happened while loading: rebuilt on demand
			else if (this.base && this.base.key === pre.key && !this.base.dropped) freeBase(pre); // loaded concurrently by a query
			else {
				this.dropBase();
				this.base = pre;
				this.basePromise = Promise.resolve(pre);
				this.dropCold(); // the full table takes over from cold routing
			}
		}
		const before = new Set(snapshotKeys(prev));
		const fresh = snapshotKeys(next).filter((k) => !before.has(k));
		if (fresh.length && (this.opts.prefetchBytes ?? DEFAULT_PREFETCH_BYTES) > 0) {
			const p = this.warm(fresh).catch((e: unknown) => console.error(`thread-sdk: prefetch failed: ${e instanceof Error ? e.message : String(e)}`));
			this.opts.waitUntil?.(p);
		}
	}

	/**
	 * Reads `keys` (default: every object of the current revision, `snapshotKeys(index.revision)`) through the
	 * store so its cache holds them: slabs as a `fill` read of their scan prefix (the cache's miss policy decides
	 * whether the whole slab is cached now or in the background), every other object whole. Keys already cached are
	 * skipped; slab prefixes and delta / lexical segments take at most `budget` bytes (default `prefetchBytes`, 64 MB):
	 * one that does not fit in the rest of it is skipped, and so is one that no cache would keep for its size.
	 * Without a cache to fill (`keepsReads`: `cache: false`, the `"range"` miss policy, a local directory) nothing is
	 * read. A revision switch runs this on the keys the new revision adds. Returns what was read.
	 */
	async warm(want?: readonly string[], opts: { budget?: number; concurrency?: number } = {}): Promise<{ objects: number; bytes: number; skipped: number }> {
		const rev = this.revState;
		const out = { objects: 0, bytes: 0, skipped: 0 };
		if (!keepsReads(this.store)) return out;
		let budget = opts.budget ?? this.opts.prefetchBytes ?? DEFAULT_PREFETCH_BYTES;
		const caches = keepingCaches(this.store);
		const kept = (size: number) => !caches.length || caches.some((c) => size <= (c.blobCache?.maxObjectBytes ?? Infinity));
		// A slab costs its scan prefix, or the whole slab when a miss reads it whole (the "whole" policy) or may do so
		// (a store that hides its cache).
		const whole = !caches.length || caches[0].missPolicy === "whole";
		/** What the manifest says of an object: its size, a slab's prefix, and what a read costs if the budget holds for it. */
		const sized = new Map<string, { size: number; cost?: number; prefix?: number }>();
		const { k1, k2, dim, tombstones = [] } = rev.manifest;
		sized.set(rev.files.coarse, { size: k1 * dim * 4 }).set(rev.files.fine, { size: k1 * k2 * dim * 4 });
		for (const t of tombstones) sized.set(t.key, { size: t.count * 4 });
		if (rev.slabs) rev.slabs.forEach((row, cell) => row && sized.set(keys.slab(rev.gen, cell, slabRevOf(row)), { size: row[3], cost: whole ? row[3] : row[0], prefix: row[0] }));
		for (const { key, bytes = 0 } of [...rev.deltas, ...rev.segments]) sized.set(key, { size: bytes, cost: bytes });
		const todo = [...(want ?? snapshotKeys(rev))];
		const trace = newTrace();
		const worker = async () => {
			for (let k = todo.shift(); k !== undefined; k = todo.shift()) {
				const known = sized.get(k);
				const cost = known?.cost;
				if (this.store.contains?.(k) || (known && !kept(known.size)) || (cost !== undefined && (budget <= 0 || cost > budget))) {
					out.skipped++;
					continue;
				}
				// Taken before the read: the other workers see it.
				if (cost) budget -= cost;
				const b = known?.prefix !== undefined ? await this.store.get(k, { offset: 0, length: known.prefix }, { trace, fill: true }) : await this.store.get(k, undefined, { trace });
				if (!b) {
					if (cost) budget += cost;
					continue;
				}
				if (cost === 0) budget -= b.byteLength; // a manifest that does not give the size
				out.objects++;
				out.bytes += b.byteLength;
			}
		};
		await Promise.all(Array.from({ length: Math.max(1, opts.concurrency ?? 4) }, worker));
		return out;
	}

	// ---- unified search ----

	/**
	 * Searches by text, by vector, or by both: the dense list (`query`) and the lexical list (BM25 over the
	 * segments) are run concurrently at depth `recallK` and fused with Reciprocal Rank Fusion; a single list is
	 * returned as is. With `docs`, hits are resolved through the `docs` store.
	 */
	async search(req: SearchRequest): Promise<SearchResult> {
		// Observe rejection even if validation fails before the lists start.
		const pending = req.vector instanceof Promise ? req.vector : undefined;
		pending?.catch(() => {});
		if (this.closed) throw new ThreadError("index is closed", 400);
		const t0 = Date.now();
		const tt0 = nowMs();
		const spans: TraceSpan[] = [];
		const hasText = typeof req.text === "string" && req.text.trim().length > 0;
		this.maybeRefresh();
		// Pin one revision snapshot across embedding, dense scoring, lexical scoring, segment hints and docs reads
		// so a concurrent write, compaction or refresh cannot mix hits or invalidate segment indices mid-search.
		const rev = this.revState;
		const revHasDense = hasDense(rev.manifest);
		// The query text is embedded for the dense list when the index can (and no vector was given).
		// Run the embedding call concurrently with the lexical search so the network round trip to the
		// embedding model overlaps segment opening, term lookup and BM25 scoring.
		const willEmbed = hasText && req.vector === undefined && req.embed !== false && revHasDense && (req.embed || this.canEmbed);
		if (willEmbed && !this.canEmbed) await this.embed([req.text!], "query");
		const hasVector = req.vector !== undefined || willEmbed;
		// Mode, list depth, RRF constant and weights are resolved by the core against `manifest.lex.defaults`.
		const lexCfg = rev.manifest.lex;
		// A text the index embedded is a dense query; it is also a BM25 query when the generation has a lexical index.
		const lexText = hasText && (lexCfg != null || !hasVector);
		if (lexText && !lexCfg) throw new ThreadError("this generation has no lexical index (index.configureLexical first)", 400);
		const md = lexCfg?.defaults;
		let plan: W.SearchPlan;
		try {
			plan = W.plan_search(req.topK, lexText, hasVector, lexCfg != null, revHasDense, req.rrfK, req.recallK, req.weights?.dense, req.weights?.lexical, md?.rrfK, md?.recallK, md?.weights?.dense, md?.weights?.lexical);
		} catch (e) {
			if (e instanceof RangeError) throw new ThreadError(e.message, 400);
			throw e;
		}
		let mode = plan.mode as SearchResult["mode"];
		const topK = plan.top_k;
		const depth = plan.depth;
		const params = { topK, recallK: depth, rrfK: plan.rrf_k, weights: { dense: plan.dense_weight, lexical: plan.lexical_weight } };
		// The filter is compiled once and applied to both lists.
		const filter = req.filter ? compileFilter(rev.manifest.attrs ? validateSchema(rev.manifest.attrs) : null, req.filter) : undefined;
		let tVector = 0;
		let tDense = 0;
		let tLex = 0;
		let dense: QueryResult | undefined;
		let lexical: LexSearchResult | undefined;
		let fused: W.SearchHits;
		let tFuse = 0;
		let denseDone = false;
		const specDocs: {
			p: Promise<{ docs: Map<number, DocRecord>; io: LexIo } | null> | null;
			warm: Promise<LexIo | null> | null;
			start: number | null;
			end: number | null;
		} = { p: null, warm: null, start: null, end: null };
		const docsTrace = newTrace();
		if (req.docs && willEmbed && !lexText && lexCfg != null) {
			// Vector-only text search with `docs`: open lexical segments and prefetch `docs` headers/directories/buckets
			// during the embedding RPC (no contention with dense slab reads), so post-dense resolution only fetches hit texts.
			specDocs.start = nowMs();
			specDocs.warm = (async () => {
				try {
					return await this.withLex(rev, async (lex) => {
						const warmIo: LexIo = { rounds: 0, ranges: 0, bytes: 0 };
						await join(lex.segments.map(({ seg }) => (seg.hasDocs ? seg.ensureDocs(warmIo, docsTrace) : null)));
						return warmIo;
					});
				} catch {
					return null;
				} finally {
					specDocs.end = nowMs();
				}
			})();
		}
		try {
			const lists = await Promise.allSettled([
				hasVector
					? (async () => {
							try {
								let vector = req.vector instanceof Promise ? undefined : req.vector;
								if (pending) {
									const start = nowMs();
									const at = Date.now();
									try {
										vector = (await pending) ?? undefined;
										if (!vector) throw new ThreadError("query vector unavailable", 400);
									} catch (error) {
										if (!lexText) throw error;
										return undefined;
									} finally {
										tVector = Date.now() - at;
										spans.push({ name: "vector", start: roundMs(start - tt0), ms: roundMs(nowMs() - start) });
									}
								}
								if (willEmbed) {
									const tE = nowMs();
									vector = (await this.embed([req.text!], "query"))[0];
									spans.push({ name: "embed", start: roundMs(tE - tt0), ms: roundMs(nowMs() - tE) });
								}
								const t = Date.now();
								const s0 = nowMs() - tt0;
								const q = await this.queryInner(vector!, { ...req.dense, topK: depth, ...(filter ? { filter } : {}) }, rev);
								const allowed = req.ids ? new Set(req.ids) : null;
								const r = allowed ? { ...q, hits: q.hits.filter((h) => allowed.has(h.id)) } : q;
								tDense = Date.now() - t;
								const e = r.stats.trace;
								spans.push({ name: "dense", start: roundMs(s0), ms: e.ms, io: e.io, children: shiftSpans(e.spans, s0) });
								return r;
							} finally {
								denseDone = true;
							}
						})()
					: Promise.resolve(undefined),
				lexText
					? (async () => {
							const t = Date.now();
							const s0 = nowMs() - tt0;
							const r = await this.lexicalInner(req.text!, depth, { ...(filter ? { filter } : {}), ...(req.ids ? { ids: req.ids } : {}) }, rev);
							tLex = Date.now() - t;
							const e = r.stats.trace;
							spans.push({ name: "lexical", start: roundMs(s0), ms: e.ms, io: e.io, children: shiftSpans(e.spans, s0) });
							if (req.docs && hasVector && !denseDone && r.hits.length) {
								// Overlap docs directory/bucket loading and highest-probability lexical hits with in-flight embed/dense.
								const prefetchK = Math.max(1, Math.min(topK, Math.ceil(topK / 2)));
								const prefetchIds = r.hits.slice(0, prefetchK).map((h) => h.id);
								specDocs.start = nowMs();
								specDocs.p = this.docsInner(prefetchIds, { text: req.docs === "text", trace: docsTrace, segHint: segHintOf(r), drain: true }, rev)
									.catch(() => null)
									.finally(() => {
										specDocs.end = nowMs();
									});
							}
							return r;
						})()
					: Promise.resolve(undefined),
			]);
			if (lists[0].status === "rejected") throw lists[0].reason;
			if (lists[1].status === "rejected") throw lists[1].reason;
			dense = lists[0].value;
			lexical = lists[1].value;
			if (pending && !dense) {
				const fallback = W.plan_search(topK, true, false, true, revHasDense, params.rrfK, depth, undefined, undefined, undefined, undefined, undefined, undefined);
				safeFree(plan);
				plan = fallback;
				mode = "lexical";
			}
			tFuse = nowMs();
			fused = W.fuse_search(
				plan,
				dense && Uint32Array.from(dense.hits, (h) => h.id),
				dense && Float64Array.from(dense.hits, (h) => h.score),
				lexical && Uint32Array.from(lexical.hits, (h) => h.id),
				lexical && Float64Array.from(lexical.hits, (h) => h.score),
			);
		} catch (error) {
			await Promise.all([specDocs.p, specDocs.warm]);
			throw error;
		} finally {
			safeFree(plan);
		}
		const [ids, scores, dRank, dScore, lRank, lScore] = [fused.ids, fused.scores, fused.dense_rank, fused.dense_score, fused.lexical_rank, fused.lexical_score];
		safeFree(fused);
		spans.push({ name: "fuse", start: roundMs(tFuse - tt0), ms: roundMs(nowMs() - tFuse) });
		const segHint = segHintOf(lexical);
		const hits: SearchHit[] = [];
		ids.forEach((id, i) => {
			if (!lRank[i] && dRank[i] && req.minDenseScore !== undefined && dScore[i] < req.minDenseScore) return;
			const h: SearchHit = { id, score: scores[i] };
			if (dRank[i]) h.dense = { rank: dRank[i], score: dScore[i] };
			if (lRank[i]) h.lexical = { rank: lRank[i], score: lScore[i] };
			this.hitSources.set(h, { rev, id, segment: segHint?.get(id) });
			hits.push(h);
		});
		let docsIo: LexIo | undefined;
		let tDocs = 0;
		if (req.docs && hits.length) {
			const t = Date.now();
			const s0 = nowMs();
			const warmIo = specDocs.warm ? await specDocs.warm : null;
			const spec = specDocs.p ? await specDocs.p : null;
			const docsMap = spec ? new Map(spec.docs) : new Map<number, DocRecord>();
			const io: LexIo = {
				rounds: (warmIo?.rounds ?? 0) + (spec?.io.rounds ?? 0),
				ranges: (warmIo?.ranges ?? 0) + (spec?.io.ranges ?? 0),
				bytes: (warmIo?.bytes ?? 0) + (spec?.io.bytes ?? 0),
			};
			const missing = hits.filter((h) => !docsMap.has(h.id)).map((h) => h.id);
			let restMs = 0;
			if (missing.length) {
				const r0 = nowMs();
				const rest = await this.readHits(missing, { text: req.docs === "text", trace: docsTrace, segHint }, rev);
				restMs = nowMs() - r0;
				for (const [id, d] of rest.docs) docsMap.set(id, d);
				io.rounds += rest.io.rounds;
				io.ranges += rest.io.ranges;
				io.bytes += rest.io.bytes;
			}
			docsIo = io;
			for (const h of hits) h.doc = docsMap.get(h.id) ?? null;
			tDocs = Date.now() - t;
			const specMs = specDocs.start !== null && specDocs.end !== null ? Math.max(0, specDocs.end - specDocs.start) : 0;
			const startAt = specDocs.start ?? s0;
			const totalDocsMs = specDocs.start !== null ? specMs + restMs : nowMs() - s0;
			spans.push({ name: "docs", start: roundMs(startAt - tt0), ms: roundMs(totalDocsMs), io: ioOf(docsTrace) });
		}
		if (!hits.length) await Promise.all([specDocs.p, specDocs.warm]);
		spans.sort((a, b) => (a.start ?? 0) - (b.start ?? 0));
		const trace = envelope({
			op: "search",
			t0: tt0,
			at: t0,
			attrs: { mode, gen: rev.gen, rev: rev.rev, topK, recallK: depth, rrfK: params.rrfK, filtered: filter !== undefined, docs: req.docs ? String(req.docs) : "none" },
			counters: {
				hits: hits.length,
				...prefixCounters("dense", dense?.stats.trace.counters),
				...prefixCounters("lexical", lexical?.stats.trace.counters),
				...(docsIo ? { "docs.rounds": docsIo.rounds, "docs.ranges": docsIo.ranges } : {}),
			},
			kernels: mergeKernels(dense?.stats.trace.kernels, lexical?.stats.trace.kernels),
			spans,
			...(dense?.stats.trace.events ? { events: dense.stats.trace.events.map((e) => ({ ...e, start: roundMs(e.start + (spans.find((s) => s.name === "dense")?.start ?? 0)) })) } : {}),
		});
		emitTrace(this.opts, trace);
		return {
			hits,
			mode,
			params,
			...(dense ? { dense } : {}),
			...(lexical ? { lexical } : {}),
			stats: { ...(docsIo ? { docsIo } : {}), timing: { total: Date.now() - t0, vector: tVector, dense: tDense, lexical: tLex, docs: tDocs }, trace },
		};
	}

	/** BM25 top `k` for `text` over the revision's lexical segments (see `LexIndex.search`); `opts.filter` takes compiled words. */
	async lexicalSearch(text: string, k: number, opts: LexSearchOptions = {}): Promise<LexSearchResult> {
		const rev = this.revState;
		const r = await this.lexicalInner(text, k, opts, rev);
		r.stats.trace.attrs.gen = rev.gen;
		r.stats.trace.attrs.rev = rev.rev;
		emitTrace(this.opts, r.stats.trace);
		return r;
	}

	/** `lexicalSearch` without handing the envelope to the sink (a search's lexical list). */
	private async lexicalInner(text: string, k: number, opts: LexSearchOptions = {}, rev: RevState = this.revState): Promise<LexSearchResult> {
		if (this.closed) throw new ThreadError("index is closed", 400);
		return this.thread.withRecovery("lexicalSearch", () => this.withLex(rev, (lex) => lex.search(text, k, opts)));
	}

	/** The query's tokens under the index's tokenizer. */
	async tokenize(text: string): Promise<string[]> {
		return this.withLex(this.revState, async (lex) => lex.tokenize(text));
	}

	/** Resolves ids through the `docs` store (newest live copy of each id); ids without an entry are absent. */
	async docs(ids: readonly number[] | readonly SearchHit[], opts: { text?: boolean } = {}): Promise<{ docs: Map<number, DocRecord>; io: LexIo }> {
		if (!ids.length || typeof ids[0] === "number") return this.docsInner(ids as readonly number[], opts);
		let rev: RevState | undefined;
		const segHint = new Map<number, number>();
		const keys = (ids as readonly SearchHit[]).map((hit) => {
			const source = this.hitSources.get(hit);
			if (!source || source.id !== hit.id || (rev && rev !== source.rev)) throw new ThreadError("expected search hits from one revision of this index", 400);
			rev = source.rev;
			if (source.segment !== undefined) segHint.set(hit.id, source.segment);
			return hit.id;
		});
		return this.readHits(keys, { ...opts, segHint }, rev!);
	}

	private async readHits(ids: number[], opts: { text?: boolean; trace?: BlobTrace; segHint?: ReadonlyMap<number, number> }, rev: RevState) {
		const read = () => this.docsInner(ids, { ...opts, drain: true }, rev);
		return read().catch(read);
	}

	private async docsInner(ids: readonly number[], opts: { text?: boolean; trace?: BlobTrace; segHint?: ReadonlyMap<number, number>; drain?: boolean } = {}, rev: RevState = this.revState): Promise<{ docs: Map<number, DocRecord>; io: LexIo }> {
		if (this.closed) throw new ThreadError("index is closed", 400);
		if (!resolveLexConfig(rev.manifest)) return { docs: new Map(), io: { rounds: 0, ranges: 0, bytes: 0 } };
		return this.thread.withRecovery("docs", () => this.withLex(rev, (lex) => lex.docs(ids, opts)));
	}

	// ---- keys ----

	/**
	 * Resolves string keys (`upsert({keys})`) to ids through the `keys` sections, newest segment first; keys with
	 * no live document are absent.
	 */
	async resolveKeys(keys: readonly string[]): Promise<{ ids: Map<string, number>; io: LexIo }> {
		if (this.closed) throw new ThreadError("index is closed", 400);
		const rev = this.revState;
		if (!resolveLexConfig(rev.manifest)) return { ids: new Map(), io: { rounds: 0, ranges: 0, bytes: 0 } };
		return this.thread.withRecovery("resolveKeys", () => this.withLex(rev, (lex) => lex.resolveKeys(keys)));
	}

	/**
	 * Fetches documents by key: each key's id (`resolveKeys`) and its `docs` entry (`docs`), two rounds against
	 * cached objects. Keys with no live document are absent; with `text`, the stored text comes along.
	 */
	async get(keys: readonly string[], opts: { text?: boolean } = {}): Promise<{ records: Map<string, KeyRecord>; io: LexIo; trace: TraceEnvelope }> {
		if (this.closed) throw new ThreadError("index is closed", 400);
		const rev = this.revState;
		const t0 = nowMs();
		const at = Date.now();
		const io: LexIo = { rounds: 0, ranges: 0, bytes: 0 };
		const records = new Map<string, KeyRecord>();
		const spans: TraceSpan[] = [];
		const finish = () => {
			const trace = envelope({ op: "get", t0, at, attrs: { gen: rev.gen, rev: rev.rev }, spans, counters: { keys: keys.length, found: records.size, rounds: io.rounds, ranges: io.ranges } });
			emitTrace(this.opts, trace);
			return { records, io, trace };
		};
		if (!resolveLexConfig(rev.manifest)) return finish();
		return this.thread.withRecovery("get", () =>
			this.withLex(rev, async (lex) => {
				spans.length = 0;
				const add = (x: LexIo) => {
					io.rounds += x.rounds;
					io.ranges += x.ranges;
					io.bytes += x.bytes;
				};
				const tK = nowMs();
				const kt = newTrace();
				const hints = new Map<number, number>();
				const r = await lex.resolveKeys(keys, { trace: kt, hints });
				spans.push({ name: "keys", start: roundMs(tK - t0), ms: roundMs(nowMs() - tK), io: ioOf(kt) });
				add(r.io);
				if (!r.ids.size) return finish();
				const tD = nowMs();
				const dt = newTrace();
				const d = await lex.docs([...r.ids.values()], { ...opts, segHint: hints, trace: dt });
				spans.push({ name: "docs", start: roundMs(tD - t0), ms: roundMs(nowMs() - tD), io: ioOf(dt) });
				add(d.io);
				for (const [key, id] of r.ids) {
					const doc = d.docs.get(id);
					records.set(key, doc ? { ...doc, key } : { key, id, meta: "", attrs: 0 });
				}
				return finish();
			}),
		);
	}

	/**
	 * Scan metadata in key order. Stop after crossing maxBytes of UTF-8 metadata (one record of slack).
	 * Read one segment and one docs bucket at a time. Use a dedicated handle with a small lexTransientBytes.
	 */
	async metadataPage(opts: ListKeysOptions & { maxBytes: number }): Promise<{ records: KeyRecord[]; next?: string }> {
		if (this.closed || !(opts.maxBytes > 0)) throw new ThreadError("expected an open index and a positive byte budget", 400);
		const rev = this.revState;
		if (!resolveLexConfig(rev.manifest)) return { records: [] };
		return this.thread.withRecovery("metadataPage", () => this.withLex(rev, async (lex) => {
			const hints = new Map<number, number>();
			const page = await lex.listKeys({ ...opts, hints });
			const records: KeyRecord[] = [];
			const encoder = new TextEncoder();
			let bytes = 0;
			let active: LexSegment | undefined;
			try {
				for (const { key, id } of page.entries) {
					const seg = lex.segments[hints.get(id)!].seg;
					if (active !== seg) active?.trim(0);
					active = seg;
					const io = { rounds: 0, ranges: 0, bytes: 0 };
					let doc: DocRecord | undefined;
					if (seg.hasDocs) {
						await seg.ensureDocs(io);
						// Reuse this bucket across adjacent ids even when the idle transient budget is zero.
						[doc] = await seg.run(() => seg.reader.docs_get(Uint32Array.of(id), false), io, undefined, false, true) as DocRecord[];
						seg.trim(opts.maxBytes);
					}
					const meta = doc?.meta ?? "";
					records.push({ key, id, meta, attrs: doc?.attrs ?? 0 });
					bytes += encoder.encode(meta).length;
					if (bytes >= opts.maxBytes && records.length < page.entries.length) return { records, next: key };
				}
				return { records, ...(page.more ? { next: page.next } : {}) };
			} finally {
				active?.trim(0);
			}
		}));
	}

	/** Lists keys with a prefix in key order, paged: continue with `after: page.next` while `page.more`. */
	async listKeys(opts: ListKeysOptions = {}): Promise<KeyPage & { io: LexIo; trace: TraceEnvelope }> {
		if (this.closed) throw new ThreadError("index is closed", 400);
		const rev = this.revState;
		const t0 = nowMs();
		const at = Date.now();
		const kt = newTrace();
		const page: KeyPage & { io: LexIo } = !resolveLexConfig(rev.manifest) ? { entries: [], more: false, io: { rounds: 0, ranges: 0, bytes: 0 } } : await this.thread.withRecovery("listKeys", () => this.withLex(rev, (lex) => lex.listKeys({ ...opts, trace: kt })));
		const trace = envelope({
			op: "listKeys",
			t0,
			at,
			attrs: { gen: rev.gen, rev: rev.rev, limit: opts.limit ?? 100 },
			spans: [{ name: "keys", start: 0, ms: roundMs(nowMs() - t0), io: ioOf(kt) }],
			counters: { entries: page.entries.length, more: page.more ? 1 : 0, rounds: page.io.rounds, ranges: page.io.ranges },
		});
		emitTrace(this.opts, trace);
		return { ...page, trace };
	}

	// ---- edges ----

	/** Runs a read of the edges with its io and its trace. */
	private async edgeRead<T>(op: "neighbors" | "edgeCounts" | "traverse", empty: T, count: (r: T) => Record<string, number>, fn: (lex: LexIndex[], io: LexIo, trace: BlobTrace, alive: () => boolean) => Promise<T>, others: readonly ThreadIndex[] = []): Promise<{ result: T; io: LexIo; trace: TraceEnvelope }> {
		const all = [...new Set([this, ...others])];
		if (all.some((ix) => ix.closed)) throw new ThreadError("index is closed", 400);
		if (all.some((ix) => ix.thread !== this.thread)) throw new ThreadError("the indexes of one walk must be open in the same Thread", 400);
		const rev = this.revState;
		const revs = all.map((ix) => ix.revState);
		const withText = all.flatMap((ix, i) => (resolveLexConfig(revs[i].manifest) ? [{ ix, rev: revs[i] }] : []));
		const t0 = nowMs();
		const at = Date.now();
		const bt = newTrace();
		const io: LexIo = { rounds: 0, ranges: 0, bytes: 0 };
		const result = !withText.length
			? empty
			: await this.thread.withRecovery(op, async () => {
					// Opened side by side; those that opened are released also when another one fails.
					const slots = await Promise.allSettled(withText.map((o) => o.ix.acquireLex(o.rev)));
					try {
						const failed = slots.find((s) => s.status === "rejected");
						if (failed) throw failed.reason;
						const epoch = this.thread.epoch;
						const lex = slots.flatMap((s) => (s.status === "fulfilled" ? [s.value] : []));
						if (lex.some((s) => s.epoch !== epoch)) throw new ThreadError("the wasm instance was reset while the indexes opened");
						return await fn(
							lex.map((s) => s.index),
							io,
							bt,
							() => epoch === this.thread.epoch,
						);
					} finally {
						slots.forEach((s, i) => s.status === "fulfilled" && withText[i].ix.releaseLex(s.value));
					}
				});
		const trace = envelope({
			op,
			t0,
			at,
			attrs: { gen: rev.gen, rev: rev.rev },
			spans: [{ name: "edges", start: 0, ms: roundMs(nowMs() - t0), io: ioOf(bt) }],
			counters: { ...count(result), rounds: io.rounds, ranges: io.ranges },
		});
		emitTrace(this.opts, trace);
		return { result, io, trace };
	}

	/**
	 * The edges of each key (`upsert({ edges })`): those that start at it, or with `direction: "in"` those that point
	 * to it, by type and then by key. Paged: with one key, continue with `after: page.next` while `page.more`. A key
	 * needs no document: the edges that point to any string are found by it.
	 */
	async neighbors(keys: readonly string[], opts: NeighborsOptions = {}): Promise<{ nodes: Map<string, NeighborPage>; io: LexIo; trace: TraceEnvelope }> {
		const { result, io, trace } = await this.edgeRead(
			"neighbors",
			new Map(keys.map((k) => [k, { edges: [], more: false }])) as Map<string, NeighborPage>,
			(r) => ({ keys: r.size, edges: [...r.values()].reduce((n, p) => n + p.edges.length, 0) }),
			([lex], io, bt) => neighbors(lex, keys, opts, io, bt),
		);
		return { nodes: result, io, trace };
	}

	/** How many edges each key has, by type and direction: one small read a key, also for a node with a million edges. */
	async edgeCounts(keys: readonly string[], opts: EdgeCountsOptions = {}): Promise<{ counts: Map<string, EdgeCounts>; io: LexIo; trace: TraceEnvelope }> {
		const { result, io, trace } = await this.edgeRead(
			"edgeCounts",
			new Map(keys.map((k) => [k, { out: {}, in: {}, exact: true }])) as Map<string, EdgeCounts>,
			(r) => ({ keys: r.size }),
			([lex], io, bt) => edgeCounts(lex, keys, opts, io, bt),
		);
		return { counts: result, io, trace };
	}

	/**
	 * Follows edges from the keys, step by step: the nodes that each step reaches for the first time, those that most
	 * edges lead to first. `limit`, `maxFrontier` and `maxDegree` bound the work of a step; `others` walks several
	 * indexes as one graph.
	 */
	async traverse(keys: readonly string[], opts: TraverseOptions = {}): Promise<TraverseResult> {
		const { result, io, trace } = await this.edgeRead(
			"traverse",
			{ nodes: [], stopped: [], steps: [] } as Omit<TraverseResult, "io" | "trace">,
			(r) => ({ keys: keys.length, nodes: r.nodes.length, stopped: r.stopped.length, steps: r.steps.length, edges: r.steps.reduce((n, s) => n + s.edges, 0) }),
			(lex, io, bt, alive) => traverse(lex, keys, opts, io, alive, bt),
			opts.others,
		);
		return { ...result, io, trace };
	}

	/** @experimental Deletes documents by key (their vectors, texts, docs entries and keys): one tombstone set. */
	async deleteKeys(keys: readonly string[]): Promise<DeleteResult> {
		const r = await deleteKeys(this.writer(), keys);
		if (r.key) await this.useRevision(r.gen, r.rev);
		return r;
	}

	/** Runs `fn` against another revision's lexical index (the head a writer reads), sharing the segment cache. */
	private async withLexFor<T>(manifest: Manifest, fn: (lex: LexIndex) => Promise<T>): Promise<T> {
		const rev = this.revState;
		if (manifest.gen === rev.gen && (manifest.rev ?? 0) === rev.rev) return this.withLex(rev, fn);
		const state = await loadRevState(this.store, manifest.gen, manifest.rev ?? 0, undefined, manifest);
		return this.withLex(state, fn);
	}

	/**
	 * @experimental Gives the generation a lexical index / docs store (or changes its configuration for future
	 * segments): a manifest revision with `lex`. Existing documents are not indexed retroactively: upsert them
	 * again with their texts.
	 */
	async configureLexical(config: LexConfig): Promise<ConfigureLexicalResult> {
		const r = await configureLexical(this.writer(), config);
		await this.useRevision(r.gen, r.rev);
		return r;
	}

	/**
	 * @experimental Declares (or extends) the attribute schema: named fields packed into each document's 32-bit
	 * attrs word, in declaration order (`{tenant: {bits: 12}, lang: {values: ["en", "fr"]}, public: "bool"}`), as a
	 * manifest revision. Existing fields keep their layout (an enum may append values); documents written before
	 * keep their words.
	 */
	async configureAttrs(spec: Record<string, AttrFieldSpec> | AttrSchema): Promise<ConfigureAttrsResult> {
		const r = await configureAttrs(this.writer(), spec);
		await this.useRevision(r.gen, r.rev);
		return r;
	}

	/**
	 * @experimental Merges every lexical/docs segment of the head revision into one base segment (tombstoned
	 * documents dropped, replaced ids resolved to their newest copy) and commits a revision listing only it.
	 * By default reads every segment whole. maxInputBytes limits source segment and tombstone bytes
	 * to a contiguous run; it can return merged: 0 when no pair fits. Allow extra memory for copies and Wasm.
	 */
	async compactSegments(opts: { maxInputBytes?: number } = {}): Promise<CompactSegmentsResult> {
		const r = await compactSegments(this.writer(), opts);
		await this.useRevision(r.gen, r.rev);
		return r;
	}

	/**
	 * @experimental Commits a segment merged elsewhere (`commitMergedSegment`): a process with the memory to read a
	 * large run whole (thread-core `segment::merge`) writes the merged object, and the index's writer commits it in
	 * place of the run. The object is opened first (container, section headers and directories, by range reads), so
	 * a truncated or foreign object is refused before any revision names it. `merged` 0 when the run changed.
	 */
	async commitMergedSegment(input: MergedSegmentInput): Promise<CompactSegmentsResult> {
		const ctx = this.writer();
		const head = await this.store.head(input.key);
		if (!head) throw new ThreadError(`missing merged segment ${input.key}`, 404);
		if (head.size !== input.bytes) throw new ThreadError(`merged segment ${input.key} has ${head.size} bytes, not ${input.bytes}`, 400);
		const io: LexIo = { rounds: 0, ranges: 0, bytes: 0 };
		const probe: SegmentRef = { seq: 0, key: input.key, addedRev: input.readRev, count: input.count, bytes: input.bytes, lex: true, docs: true, text: true, base: true };
		const seg = await LexSegment.open(W, this.store, probe, this.thread.epoch, io);
		try {
			const lex = this.lexConfig;
			if (!seg.hasLex) throw new ThreadError(`merged segment ${input.key} has no lexical index`, 400);
			if (lex?.docs && !seg.hasDocs) throw new ThreadError(`merged segment ${input.key} has no docs section`, 400);
			if (input.keys !== seg.hasKeys) throw new ThreadError(`merged segment ${input.key} ${seg.hasKeys ? "has" : "has no"} keys section`, 400);
			if ((input.edges ?? false) !== seg.hasEdges) throw new ThreadError(`merged segment ${input.key} ${seg.hasEdges ? "has" : "has no"} edges section`, 400);
		} finally {
			seg.free();
		}
		const r = await commitMergedSegment(ctx, input);
		await this.useRevision(r.gen, r.rev);
		return r;
	}

	/**
	 * @experimental One bounded dense compaction of the head (`compactDeltas`): folds delta segments into slab
	 * revisions, splits cells over `maxCellEntries`, drops tombstone sets nothing references and merges runs of sets
	 * no data object tells apart (`mergeTombstoneSets`). Bounded by
	 * `maxBytes` (estimated peak memory, default 48 MiB), `cellsPerRun` and `deadlineMs`; takes
	 * `idx/{gen}/compact.lock` like the Worker. `r.more` says whether another call has work. Without `force` a head
	 * below every threshold of `manifest.compaction` is a `noop` (see `compactionDue`).
	 */
	async compact(opts: CompactOptions = {}): Promise<CompactResult> {
		const r = await compactDeltas(this.writer(), opts);
		if ((r.outcome === "committed" || r.outcome === "partial") && r.rev !== this.revState.rev) await this.useRevision(r.gen, r.rev);
		return r;
	}

	/**
	 * Whether the open revision exceeds a threshold of `manifest.compaction` (no I/O): the cheap check before
	 * `compact()`. The writes of this index move it to their revision, so after an upsert it describes the head.
	 */
	compactionDue(): CompactionStatus {
		return compactionStatus(this.revState.manifest);
	}

	/**
	 * What `compact({ maxBytes })` can process in this generation (no I/O): cells split at `cellEntries`, no cell grows
	 * past `splitEntries`, and an upsert of up to `upsertVectors` vectors always folds. A writer with a fixed budget
	 * sizes its upserts with it; see `CompactionLimits`.
	 */
	compactionLimits(maxBytes?: number): CompactionLimits {
		return compactionLimits(this.revState.manifest, maxBytes === undefined ? {} : { maxBytes });
	}

	/**
	 * Points `idx/current.json` of this index's store at (gen, rev) of any generation, with a compare-and-swap
	 * (`setCurrent`): `expect` must match the pointer or nothing is written (409). This index keeps reading what it
	 * reads; indexes opened without `gen` follow the pointer within their refresh interval.
	 */
	async setCurrent(opts: SetCurrentOptions): Promise<SetCurrentResult> {
		if (this.closed) throw new ThreadError("index is closed", 400);
		return setCurrent(this.store, opts);
	}

	/** Deletes a generation's objects no kept revision references (`gcGeneration`, the Worker's `/build/gc`); dry run by default. */
	async gc(opts: Partial<GcOptions> = {}): Promise<GcResult> {
		if (this.closed) throw new ThreadError("index is closed", 400);
		return gcGeneration(this.store, { ...opts, gen: opts.gen ?? this.revState.gen });
	}

	/** Deletes a generation `current.json` left (`dropGeneration`); dry run by default. Never this index's own. */
	async dropGeneration(opts: DropGenerationOptions): Promise<DropGenerationResult> {
		if (this.closed) throw new ThreadError("index is closed", 400);
		if (opts.gen === this.revState.gen) throw new ThreadError(`this index reads ${opts.gen}: open another one to drop it`, 409);
		return dropGeneration(this.store, opts);
	}

	private releaseSeg(slot: SegSlot): void {
		slot.users--;
		if (slot.dropped && slot.users === 0 && slot.epoch === this.thread.epoch) slot.seg.free();
	}

	private dropSeg(slot: SegSlot): void {
		if (slot.dropped) return;
		slot.dropped = true;
		if (slot.users === 0 && slot.epoch === this.thread.epoch) slot.seg.free();
	}

	private releaseLex(slot: LexSlot): void {
		slot.users--;
		if (slot.dropped && slot.users === 0 && slot.epoch === this.thread.epoch) slot.index.free();
		for (const s of slot.segs) this.releaseSeg(s);
	}

	private dropLex(): void {
		const cur = this.lex;
		this.lex = null;
		if (!cur || cur.dropped) return;
		cur.dropped = true;
		if (cur.users === 0 && cur.epoch === this.thread.epoch) cur.index.free();
	}

	private async withLex<T>(rev: RevState, fn: (lex: LexIndex) => Promise<T>): Promise<T> {
		const slot = await this.acquireLex(rev);
		try {
			return await fn(slot.index);
		} finally {
			this.releaseLex(slot);
		}
	}

	private async takeOpenSlot(): Promise<() => void> {
		const MAX = 16;
		const STALE_MS = 30_000;
		for (;;) {
			if (this.openHolders.size >= MAX) {
				const now = Date.now();
				for (const h of this.openHolders) if (now - h.since > STALE_MS) this.openHolders.delete(h);
			}
			if (this.openHolders.size < MAX) {
				const h = { since: Date.now() };
				this.openHolders.add(h);
				return () => {
					if (this.openHolders.delete(h)) this.openWaiters.shift()?.();
				};
			}
			await new Promise<void>((resolve) => {
				const t = setTimeout(resolve, STALE_MS);
				(t as { unref?: () => void }).unref?.();
				this.openWaiters.push(() => {
					clearTimeout(t);
					resolve();
				});
			});
		}
	}

	/** Acquires a refcounted `LexSlot` for `rev` (segments opened on first use with handle-wide bounded concurrency and cached by key). */
	private async acquireLex(rev: RevState = this.revState): Promise<LexSlot> {
		const cfg = resolveLexConfig(rev.manifest);
		if (!cfg) throw new ThreadError("this generation has no lexical index (index.configureLexical first)", 400);
		const epoch = this.thread.epoch;
		if (this.lex && !this.lex.dropped && this.lex.rev === rev.rev && this.lex.gen === rev.gen && this.lex.epoch === epoch) {
			this.lex.users++;
			for (const s of this.lex.segs) s.users++;
			return this.lex;
		}
		const io: LexIo = { rounds: 0, ranges: 0, bytes: 0 };
		const out: ({ ref: SegmentRef; slot: SegSlot } | null)[] = new Array(rev.segments.length).fill(null);
		const toOpen: number[] = [];
		const held: SegSlot[] = [];
		for (let i = 0; i < rev.segments.length; i++) {
			const ref = rev.segments[i];
			const cached = this.segCache.get(ref.key);
			if (cached && cached.epoch === epoch && !cached.dropped) {
				cached.users++;
				held.push(cached);
				out[i] = { ref, slot: cached };
			} else {
				toOpen.push(i);
			}
		}
		// Bound concurrent cold segment opens across ALL callers on this handle so concurrent cold searches cannot
		// spike Wasm memory above the Worker limit; keep pending opens request-scoped so abandoned requests never hang others.
		let aborted = false;
		let cursor = 0;
		const openOne = async (idx: number) => {
			const ref = rev.segments[idx];
			const releaseSlot = await this.takeOpenSlot();
			let seg: LexSegment;
			try {
				if (aborted) return;
				// Re-check `segCache` right before opening: another caller may have cached it while we waited for a slot.
				const cachedNow = this.segCache.get(ref.key);
				if (cachedNow && cachedNow.epoch === epoch && !cachedNow.dropped) {
					cachedNow.users++;
					held.push(cachedNow);
					out[idx] = { ref, slot: cachedNow };
					return;
				}
				seg = await LexSegment.open(W, this.store, ref, epoch, io, undefined, { transientBudget: this.opts.lexTransientBytes, lazy: true });
			} finally {
				releaseSlot();
			}
			if (aborted) {
				if (epoch === this.thread.epoch) seg.free();
				return;
			}
			const existing = this.segCache.get(ref.key);
			if (existing && existing.epoch === epoch && !existing.dropped) {
				if (epoch === this.thread.epoch) seg.free();
				existing.users++;
				held.push(existing);
				out[idx] = { ref, slot: existing };
				return;
			}
			// Acquire the caller's reference (`users: 1`) BEFORE publishing so a concurrent `useRevision` / `close`
			// cannot free the segment before this caller finishes using it.
			const slot: SegSlot = { seg, epoch, users: 1, dropped: false };
			const currentKeys = new Set(this.revState.segments.map((s) => s.key));
			if (epoch === this.thread.epoch && !this.closed && currentKeys.has(ref.key)) this.segCache.set(ref.key, slot);
			else slot.dropped = true;
			held.push(slot);
			out[idx] = { ref, slot };
		};
		try {
			const workers = Math.min(16, toOpen.length);
			await join(
				Array.from({ length: workers }, async () => {
					while (!aborted) {
						const pos = cursor++;
						if (pos >= toOpen.length) break;
						try { await openOne(toOpen[pos]); } catch (error) { aborted = true; throw error; }
					}
				}),
			);
		} catch (e) {
			aborted = true;
			for (const s of held) this.releaseSeg(s);
			held.length = 0;
			throw e;
		}
		const pairs = out as { ref: SegmentRef; slot: SegSlot }[];
		const segSlots = pairs.map((o) => o.slot);
		let index: LexIndex;
		try {
			index = new LexIndex(
				W,
				cfg,
				pairs.map((o) => ({ ref: o.ref, seg: o.slot.seg })),
				rev.tomb,
			);
		} catch (e) {
			for (const s of segSlots) this.releaseSeg(s);
			throw e;
		}
		// Acquire the caller's reference (`users: 1`) BEFORE publishing to `this.lex`.
		const lexSlot: LexSlot = { rev: rev.rev, gen: rev.gen, index, segs: segSlots, epoch, users: 1, dropped: false };
		if (epoch === this.thread.epoch && !this.closed && this.revState === rev) {
			this.dropLex();
			this.lex = lexSlot;
		} else {
			lexSlot.dropped = true;
		}
		return lexSlot;
	}

	/** Searches for the nearest neighbours of `vector` (any norm; it is normalized). */
	async query(vector: Float32Array | number[], opts: QueryOptions = {}): Promise<QueryResult> {
		const r = await this.queryInner(vector, opts);
		emitTrace(this.opts, r.stats.trace);
		return r;
	}

	/** `query` without handing the envelope to the sink (a search's dense list). */
	private async queryInner(vector: Float32Array | number[], opts: QueryOptions = {}, pinnedRev?: RevState): Promise<QueryResult> {
		if (this.closed) throw new ThreadError("index is closed", 400);
		const target = pinnedRev ?? this.revState;
		if (!hasDense(target.manifest)) throw new ThreadError("this generation has no dense index (lexical only): use search({text})", 400);
		const q = vector instanceof Float32Array ? vector : Float32Array.from(vector);
		if (!pinnedRev) this.maybeRefresh();
		return this.thread.withRecovery("query", async (attempt) => {
			const rev = pinnedRev ?? this.revState;
			const loaded: { stat?: BaseStat } = {};
			const base = await this.acquireQueryBase(loaded, rev);
			try {
				const r = await executeQuery(
					{
						w: W,
						store: this.store,
						rev,
						base,
						epoch: () => this.thread.epoch,
						wasmResets: this.thread.resets,
						wasmMemBytes: () => this.thread.memoryBytes(),
						getDelta: (ref, trace) => this.getDelta(ref, trace, rev),
						coldPolicy: this.opts.coldPolicy,
					},
					q,
					opts,
					attempt,
				);
				// This query (re)loaded the routing table (after a reset or a switch to another generation).
				if (loaded.stat) {
					r.stats.timeline.base = loaded.stat;
					r.stats.trace = withBaseSpan(r.stats.trace, loaded.stat);
				}
				return r;
			} finally {
				this.releaseBase(base);
			}
		});
	}

	/** Several queries against the same snapshot and routing table, concurrently. */
	queryMany(vectors: (Float32Array | number[])[], opts: QueryOptions = {}): Promise<QueryResult[]> {
		return Promise.all(vectors.map((v) => this.query(v, opts)));
	}

	/**
	 * @experimental Adds or replaces documents: one delta segment for the vectors, one lexical/docs/keys segment
	 * for texts, metas and keys, plus (with `replace`, the default) a tombstone set for the ids, committed as a
	 * new manifest revision; the index then reads that revision. With `keys` and no `ids`, known keys keep their
	 * ids and new ones are allocated (`manifest.nextId`); the result lists the ids. Needs a store with `put`/`head`
	 * (R2 binding or S3). See README "Write path".
	 */
	async upsert(input: UpsertInput): Promise<UpsertResult & { trace: TraceEnvelope }> {
		const t0 = nowMs();
		const at = Date.now();
		const r = await upsert(this.writer(), input);
		const tUse = nowMs();
		await this.useRevision(r.gen, r.rev);
		return { ...r, trace: this.writeEnvelope("upsert", r, t0, at, tUse) };
	}

	/** @experimental Deletes ids: one tombstone set in a new manifest revision; the index then reads that revision. */
	async delete(ids: ArrayLike<number>): Promise<DeleteResult & { trace: TraceEnvelope }> {
		const t0 = nowMs();
		const at = Date.now();
		const r = await deleteIds(this.writer(), ids);
		const tUse = nowMs();
		await this.useRevision(r.gen, r.rev);
		return { ...r, trace: this.writeEnvelope("delete", r, t0, at, tUse) };
	}

	/** A write's envelope: the commit (writing objects + the manifest CAS) and switching the index to the new revision. */
	private writeEnvelope(op: "upsert" | "delete", r: UpsertResult | DeleteResult, t0: number, at: number, tUse: number): TraceEnvelope {
		const trace = envelope({
			op,
			t0,
			at,
			attrs: { gen: r.gen, rev: r.rev },
			spans: [
				{ name: "commit", start: 0, ms: roundMs(tUse - t0) },
				{ name: "useRevision", start: roundMs(tUse - t0), ms: roundMs(nowMs() - tUse) },
			],
			counters: numericFields(r, ["rev", "ms"]),
		});
		emitTrace(this.opts, trace);
		return trace;
	}

	/** Frees the wasm objects (routing table, PQ codebook, lexical readers). The index cannot be used afterwards. */
	close(): void {
		if (this.closed) return;
		this.closed = true;
		this.unsubscribe();
		this.dropBase();
		this.dropCold();
		this.deltaCache.clear();
		for (const v of this.segCache.values()) this.dropSeg(v);
		this.segCache.clear();
		this.dropLex();
	}

	// ---- internals ----

	private writer(): WriterContext {
		if (this.closed) throw new ThreadError("index is closed", 400);
		return {
			thread: this.thread,
			w: W,
			store: this.store,
			gen: this.revState.gen,
			borrowPq: (key) => (this.base && !this.base.dropped && this.base.key === key && this.base.epoch === this.thread.epoch ? this.base.pq : null),
			embedder: this.embedder(),
			resolveKeys: async (manifest, keys, before) => this.withLexFor(manifest, async (lex) => (await lex.resolveKeys(keys, { before })).ids),
			docAttrs: async (manifest, ids) => this.withLexFor(manifest, (lex) => lex.attrs(ids)),
			listKeys: async (manifest, prefix) =>
				this.withLexFor(manifest, async (lex) => {
					const out: string[] = [];
					for (let after: string | undefined; ; ) {
						const page = await lex.listKeys({ prefix, after, limit: MAX_LIST_KEYS });
						for (const e of page.entries) out.push(e.key);
						if (!page.more) return out;
						after = page.next;
					}
				}),
		};
	}

	private async getDelta(ref: DeltaRef, trace: BlobTrace, rev: RevState = this.revState, forceCache = false): Promise<Uint8Array> {
		const hit = this.deltaCache.get(ref.key);
		if (hit) return hit;
		const p = this.store.get(ref.key, undefined, { trace }).then((b) => {
			if (!b) throw new ThreadError(`missing delta segment ${ref.key}`, 404);
			return b;
		});
		// Only cache deltas referenced by the active revision (or an incoming revision being pre-warmed by useRevision)
		// within that revision's budget, so a pinned query on a superseded revision never pollutes the live cache.
		const target = forceCache ? rev : this.revState;
		const listed = forceCache || (rev === this.revState && target.deltas.some((d) => d.key === ref.key));
		const total = target.deltas.reduce((a, d) => a + d.bytes, 0);
		if (listed && total <= this.deltaBudget) {
			this.deltaCache.set(ref.key, p);
			p.catch(() => this.deltaCache.get(ref.key) === p && this.deltaCache.delete(ref.key));
		}
		return p;
	}

	/** The routing table of the current revision; `loaded.stat` is set when this call started the load. */
	private acquireBase(loaded?: { stat?: BaseStat }): Promise<BaseSlot> {
		if (this.base && this.base.epoch === this.thread.epoch && !this.base.dropped) {
			this.base.users++;
			return Promise.resolve(this.base);
		}
		if (!this.basePromise) {
			const rev = this.revState;
			const p = loadBase(this.openStore ?? this.store, rev, this.thread.epoch, loaded, this.opts.routing).then((b) => {
				const slot: BaseSlot = { ...b, users: 0, dropped: false };
				if (this.basePromise === p && !this.closed) {
					this.base = slot;
					this.dropCold(); // the full table takes over from cold routing
				} else slot.dropped = true; // superseded while loading
				return slot;
			});
			this.basePromise = p;
			p.catch(() => this.basePromise === p && (this.basePromise = null));
		}
		return this.basePromise.then((slot) => {
			slot.users++;
			return slot;
		});
	}

	private releaseBase(slot: BaseSlot): void {
		slot.users--;
		if (slot.dropped && slot.users === 0 && slot.epoch === this.thread.epoch) freeBase(slot);
	}

	private dropBase(): void {
		const b = this.base;
		this.base = null;
		this.basePromise = null;
		if (!b || b.dropped) return;
		b.dropped = true;
		if (b.users === 0 && b.epoch === this.thread.epoch) freeBase(b);
	}

	// ---- cold routing ----

	/** Whether queries of `rev` may route cold (the option is on and the revision has a usable grouped table). */
	private coldWanted(rev: RevState): boolean {
		return this.opts.coldRouting === "tree" && hasDense(rev.manifest) && groupedTableOf(rev.manifest, rev.files) !== null;
	}

	/**
	 * The base a query uses: the full routing table once it is loaded; before that, with cold routing, the cold base
	 * (and the full table keeps loading in the background).
	 */
	private async acquireQueryBase(loaded?: { stat?: BaseStat }, rev: RevState = this.revState): Promise<BaseSlot> {
		if (this.base && this.base.epoch === this.thread.epoch && !this.base.dropped && this.base.key === rev.baseKey) return this.acquireBase(loaded);
		if (rev !== this.revState) {
			const b = await loadBase(this.store, rev, this.thread.epoch, loaded, this.opts.routing);
			return { ...b, users: 1, dropped: true };
		}
		if (!this.coldWanted(rev)) return this.acquireBase(loaded);
		this.loadFullInBackground();
		return this.acquireCold(loaded);
	}

	/** Starts loading the full routing table (once) without waiting for it. */
	private loadFullInBackground(): void {
		if (this.basePromise || (this.base && !this.base.dropped && this.base.epoch === this.thread.epoch)) return;
		const p = this.acquireBase()
			.then((s) => this.releaseBase(s))
			.catch((e: unknown) => console.error(`thread-sdk: loading the routing table failed (cold routing continues): ${e instanceof Error ? e.message : String(e)}`));
		this.opts.waitUntil?.(p);
	}

	private acquireCold(loaded?: { stat?: BaseStat }): Promise<BaseSlot> {
		const rev = this.revState;
		const key = coldKeyOf(rev);
		if (this.cold && this.cold.epoch === this.thread.epoch && !this.cold.dropped && this.cold.key === key) {
			this.cold.users++;
			return Promise.resolve(this.cold);
		}
		if (!this.coldPromise) {
			const p = loadColdBase(this.openStore ?? this.store, rev, this.thread.epoch, this.opts.coldBeam, loaded).then((b) => {
				const slot: BaseSlot = { ...b, users: 0, dropped: false };
				if (this.coldPromise === p && !this.closed && !this.base) this.cold = slot;
				else slot.dropped = true; // superseded while loading (or the full table won the race)
				return slot;
			});
			this.coldPromise = p;
			p.catch(() => this.coldPromise === p && (this.coldPromise = null));
		}
		return this.coldPromise.then((slot) => {
			slot.users++;
			return slot;
		});
	}

	private dropCold(): void {
		const b = this.cold;
		this.cold = null;
		this.coldPromise = null;
		if (!b || b.dropped) return;
		b.dropped = true;
		if (b.users === 0 && b.epoch === this.thread.epoch) freeBase(b);
	}

	/** `"full"` once the routing table is loaded, `"cold"` while queries route cold, `"none"` before either. */
	get routingState(): "full" | "cold" | "none" {
		if (this.base && !this.base.dropped) return "full";
		return this.cold && !this.cold.dropped ? "cold" : "none";
	}

	/** Waits until the full routing table is loaded (starting the load if needed). */
	async whenFullRouting(): Promise<void> {
		if (!this.hasDense) return;
		await this.acquireBase().then((s) => this.releaseBase(s));
	}
}

// ---------- loading ----------

/** A `PackedBlobStore`'s recorded base range, read with one range read into `pre` (null when there is none). */
async function prefetchIndexPack(pre: PrefetchStore, opts: OpenOptions): Promise<OpenStats["prefetch"] | null> {
	if (opts.basePack === false || !(opts.store instanceof PackedBlobStore) || opts.prefix) return null;
	const t0 = nowMs();
	const trace = newTrace();
	// The range ends with the smallest routing table (`fine{.r}.{elem}`): an open that loads another one stops before it.
	const routing = opts.routing ?? "f32";
	const rk = opts.store.directory.meta.baseRouting;
	const inRange = typeof rk !== "string" ? null : rk.endsWith(".i8") ? "i8" : rk.endsWith(".f16") ? "f16" : "f32";
	const got = await opts.store.readBase(trace, opts.coldRouting === "tree" || routing === "auto" || routing === inRange);
	if (!got) return null;
	for (const [k, b] of got) pre.set(k, b);
	return { ...phaseStat(nowMs() - t0, trace), source: "index-pack", key: opts.store.key };
}

/**
 * Starts the reads of an open before the loaders ask for them: the revision's base pack (one GET, in parallel with
 * the manifest in case there is none), a `PackedBlobStore`'s base range, or, without a pack, every base object as
 * soon as the manifest is in (slabs table, tombstone sets, coarse, codebook, routing table or, for cold routing, the
 * tree). The loaders then read `pre`, which serves those objects from memory.
 */
async function prefetchOpen(store: BlobStore, pre: PrefetchStore, gen: string, rev: number, opts: OpenOptions, inline?: Manifest): Promise<OpenStats["prefetch"]> {
	const t0 = nowMs();
	const trace = newTrace();
	const done = (source: OpenStats["prefetch"]["source"], key: string | null) => ({ ...phaseStat(nowMs() - t0, trace), source, key });
	if (opts.basePack === false) return done("none", null);
	const cold = opts.coldRouting === "tree";
	const routing = opts.routing ?? "f32";
	const mkey = keys.manifest(gen, rev);
	// A manifest inlined in current.json: nothing waits for the manifest GET (and none is issued).
	const m0 = inline && inline.gen === gen && (inline.rev ?? 0) === rev ? inline : null;
	const manifestOf = async (): Promise<Manifest | null> => {
		if (m0) return m0;
		const mb = await pre.peek(mkey).catch(() => null);
		try {
			return mb ? parseManifest(mb, gen, rev) : null;
		} catch {
			return null; // loadRevState reports it
		}
	};
	// A base pack holds the smallest routing table (publish's default): worth its GET for cold routing and for
	// routing "auto" / "i8"; an f32 / f16 open would download that table for nothing and reads the files instead.
	// (A pack is looked up by its conventional key whatever `files.base` says: it may have been written after the
	// manifest.)
	const packKey = cold ? keys.baseColdPack(gen, rev) : keys.basePack(gen, rev);
	if (!(opts.store instanceof PackedBlobStore) && (cold || routing === "auto" || routing === "i8")) {
		if (!m0) pre.prefetch(mkey); // in case there is no pack
		if (!cold) {
			// Should the pack hold another table than the one asked for (a generation without fine.i8), start that one
			// as soon as the manifest is in rather than after the pack.
			manifestOf()
				.then((m) => {
					if (!m || !hasDense(m)) return;
					const files = manifestFiles(m);
					const want = chooseRouting(m, files, routing).key;
					if (want !== chooseRouting(m, files, "auto").key) pre.prefetch(want);
				})
				.catch(() => {});
		}
		const b = await store.get(packKey, undefined, { trace }).catch(() => null);
		if (b && isPackHeader(b)) {
			try {
				const meta = pre.addPack(b);
				if (meta.gen === gen && meta.rev === rev) return done("base-pack", packKey);
			} catch (e) {
				console.error(`thread-sdk: ignoring the base pack ${packKey}: ${e instanceof Error ? e.message : String(e)}`);
			}
		}
	}
	// No pack (or not worth one): every base object as soon as the manifest is in (each read is accounted where its
	// bytes are used).
	if (!m0) pre.prefetch(mkey);
	const m = await manifestOf();
	if (m) for (const k of baseKeysOf(m, gen, rev, cold ? "cold" : "base", routing)) if (!(m0 && k === mkey)) pre.prefetch(k);
	return done("files", null);
}

/** The whole key prefix of a store built from `PrefixedBlobStore`s ("" for none). */
function keyPrefix(store: BlobStore): string {
	return store instanceof PrefixedBlobStore ? keyPrefix(store.inner) + store.prefix : "";
}

function freeBase(b: Base): void {
	if (b.searcher) safeFree(b.searcher);
	if (b.cold) safeFree(b.cold.router);
	if (b.pq) safeFree(b.pq);
}

/** Key of a cold base: the base files plus the grouped table (a revision with another tree or means has another). */
const coldKeyOf = (rev: RevState): string => `${rev.baseKey}|${groupedTableOf(rev.manifest, rev.files)?.key ?? "-"}`;

function checkedCodebook(rev: RevState, p: Uint8Array): W.PqCodebook {
	const { manifest, files } = rev;
	const pq = new W.PqCodebook(p);
	if (pq.dim() !== manifest.dim || (manifest.pq && pq.m() !== manifest.pq.m)) {
		const msg = `${files.pq} is dim ${pq.dim()} m ${pq.m()}, manifest dim ${manifest.dim} pq ${JSON.stringify(manifest.pq)}`;
		safeFree(pq);
		throw new ThreadError(msg);
	}
	return pq;
}

/**
 * Loads a cold base (`coldRouting: "tree"`): the centroid tree and the PQ codebook, plus an empty cold router over the
 * tree-grouped table that queries fill group by group. `beam` defaults to `manifest.defaults.beam`, else 16.
 */
export async function loadColdBase(store: BlobStore, rev: RevState, epoch: number, beam?: number, loaded?: { stat?: BaseStat }): Promise<Base> {
	const { manifest, files } = rev;
	const g = groupedTableOf(manifest, files);
	if (!g) throw new ThreadError(`${rev.gen} rev ${rev.rev} has no tree-grouped routing table for its tree`);
	const b = beam ?? (manifest.defaults as { beam?: number } | undefined)?.beam ?? 16;
	if (!Number.isInteger(b) || b < 1) throw new ThreadError("coldBeam must be an integer >= 1", 400);
	const t0 = nowMs();
	const trace = newTrace();
	// (i8 rows are residuals from a centre in the grouped table's head: the first group read fetches it too.)
	const [t, p] = await Promise.all([getRequired(store, g.tree, trace), files.pq ? getRequired(store, files.pq, trace) : Promise.resolve(null)]);
	const t1 = nowMs();
	if (rev.format === 3 && !p) throw new ThreadError(`format 3 generation ${rev.gen} has no PQ codebook`);
	const pq = p ? checkedCodebook(rev, p) : null;
	let router: W.ColdRouter | null = null;
	try {
		router = new W.ColdRouter(t, g.elem, new Uint8Array(0));
		const k = manifest.k1 * manifest.k2;
		if (router.k() !== k || router.dim() !== manifest.dim || router.groups() !== g.groups || router.row_bytes() !== g.rowBytes) throw new ThreadError(`${g.tree} (k ${router.k()}, dim ${router.dim()}, ${router.groups()} groups) does not match ${g.key} / the manifest (k ${k}, dim ${manifest.dim}, ${g.groups} groups)`);
		const cold = new ColdRouting(W, store, router, g, b);
		const t2 = nowMs();
		if (loaded) loaded.stat = { ...phaseStat(t2 - t0, trace), fetch: roundMs(t1 - t0), build: roundMs(t2 - t1), files: { coarse: 0, fine: t.byteLength, pq: p?.byteLength ?? 0 } };
		return { key: coldKeyOf(rev), searcher: null, cold, pq, epoch, routing: g.elem };
	} catch (e) {
		if (router) safeFree(router);
		if (pq) safeFree(pq);
		throw e;
	}
}

export { asF32, baseKeys, baseKeysOf, headRevision, loadRevState, resolveTarget, snapshotKeys } from "./revision.js";

/**
 * Loads the routing table (and PQ codebook) of a revision's generation into wasm memory. `routing` picks the table:
 * `fine.f32` (default), the compact `fine.f16` / `fine.i8` copies (decoded to f32 on load) or `"auto"` (the smallest
 * the revision has); a revision without the requested table falls back to `fine.f32`. With `loaded`, records the
 * load's wall time, reads and bytes in `loaded.stat` (`fetch`: reading the files, `build`: the wasm objects).
 */
export async function loadBase(store: BlobStore, rev: RevState, epoch: number, loaded?: { stat?: BaseStat }, routing: RoutingOption = "f32"): Promise<Base> {
	const { manifest, files } = rev;
	const table = chooseRouting(manifest, files, routing);
	const t0 = nowMs();
	const trace = newTrace();
	const [c, f, p] = await Promise.all([getRequired(store, files.coarse, trace), getRequired(store, table.key, trace), files.pq ? getRequired(store, files.pq, trace) : Promise.resolve(null)]);
	const t1 = nowMs();
	if (rev.format === 3 && !p) throw new ThreadError(`format 3 generation ${rev.gen} has no PQ codebook`);
	const pq = p ? checkedCodebook(rev, p) : null;
	try {
		const searcher = table.elem === "f32" ? new W.Searcher(manifest.dim, manifest.k1, manifest.k2, asF32(c, files.coarse), asF32(f, files.fine)) : W.Searcher.from_table(manifest.dim, manifest.k1, manifest.k2, asF32(c, files.coarse), f, table.elem);
		const t2 = nowMs();
		if (loaded) loaded.stat = { ...phaseStat(t2 - t0, trace), fetch: roundMs(t1 - t0), build: roundMs(t2 - t1), files: { coarse: c.byteLength, fine: f.byteLength, pq: p?.byteLength ?? 0 } };
		return { key: rev.baseKey, searcher, pq, epoch, routing: table.elem };
	} catch (e) {
		if (pq) safeFree(pq);
		throw e;
	}
}

/** A query envelope with the routing-table load that preceded it (`timeline.base`) as its first span. */
function withBaseSpan(t: TraceEnvelope, base: BaseStat): TraceEnvelope {
	const children: TraceSpan[] = [
		{ name: "fetch", start: 0, ms: base.fetch },
		{ name: "build", start: base.fetch, ms: base.build },
	];
	return {
		...t,
		at: t.at - base.ms,
		ms: roundMs(t.ms + base.ms),
		io: addIo(t.io, ioOf(base)),
		spans: [phaseSpan("base", 0, base, children), ...shiftSpans(t.spans, base.ms)],
		counters: { ...t.counters, baseBytes: base.files.coarse + base.files.fine + base.files.pq },
	};
}

/** The open's envelope: its `openStats` steps as spans, started at the given offsets (ms from the open's start). */
function openEnvelope(st: OpenStats, at: number, starts: { current: number; prefetch: number; revision: number; base: number }, rev: RevState): TraceEnvelope {
	const spans: TraceSpan[] = [
		phaseSpan("current", starts.current, st.current),
		phaseSpan("prefetch", starts.prefetch, st.prefetch),
		phaseSpan("manifest", starts.revision, st.manifest),
		phaseSpan("slabs", roundMs(starts.revision + st.manifest.ms), st.slabs),
	];
	if (st.base) spans.push(phaseSpan("base", starts.base, st.base, [{ name: "fetch", start: starts.base, ms: st.base.fetch }, { name: "build", start: roundMs(starts.base + st.base.fetch), ms: st.base.build }]));
	const io = spans.reduce((a, sp) => addIo(a, sp.io), zeroIo());
	// A PackedBlobStore was opened before `open` (its footer and directory): a span without a start, not in `ms`.
	if (st.pack) spans.unshift(phaseSpan("pack", undefined, st.pack));
	return envelope({
		op: "open",
		t0: 0,
		at,
		ms: st.total,
		attrs: { gen: rev.gen, rev: rev.rev, format: rev.format, prefetch: st.prefetch.source, base: st.base !== null },
		io,
		spans,
		counters: { wasmInitMs: st.wasmInit, slabs: rev.slabs?.length ?? 0, deltas: rev.deltas.length, segments: rev.segments.length },
	});
}
