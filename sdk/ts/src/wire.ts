/**
 * Wire formats shared with the thread Worker: packed hits, slab and delta-segment headers, the manifest
 * (revisions, deltas, tombstone sets), the slabs table and the R2 key layout. Everything here is plain
 * JS over `Uint8Array`s (no wasm), so headers can be parsed without copying a slab into wasm memory.
 */

import type { AttrSchema } from "./attrs.js";
import { copyBytes } from "./bytes.js";
import type { EmbeddingConfig } from "./embed.js";

export class ThreadError extends Error {
	constructor(
		message: string,
		/** HTTP-like status: 400 bad input, 404 missing object, 409 write conflict, 500 corrupt index. */
		public readonly status = 500,
	) {
		super(message);
		this.name = "ThreadError";
	}
}

// ---------- packed hits ----------

/** One hit of `scan`/`scan_pq`/`scan_delta`/`merge`: `idx` is the entry index in its slab or delta segment. */
export interface PackedHit {
	id: number;
	score: number;
	idx: number;
}

/** Parses packed hits `[count u32][id u32, score f32, idx u32]*` (little-endian). */
export function parseHits(packed: Uint8Array): PackedHit[] {
	if (packed.byteLength < 4) return [];
	const dv = new DataView(packed.buffer, packed.byteOffset, packed.byteLength);
	const n = dv.getUint32(0, true);
	if (packed.byteLength < 4 + n * 12) throw new ThreadError(`packed hits: ${n} hits need ${4 + n * 12} bytes, have ${packed.byteLength}`);
	const out: PackedHit[] = new Array(n);
	for (let i = 0; i < n; i++) {
		const o = 4 + i * 12;
		out[i] = { id: dv.getUint32(o, true), score: dv.getFloat32(o + 4, true), idx: dv.getUint32(o + 8, true) };
	}
	return out;
}

/** Number of hits in a packed hit buffer. */
export const packedCount = (b: Uint8Array): number => (b.byteLength < 4 ? 0 : new DataView(b.buffer, b.byteOffset, 4).getUint32(0, true));

export function concatBytes(parts: Uint8Array[]): Uint8Array {
	const out = new Uint8Array(parts.reduce((a, b) => a + b.byteLength, 0));
	let o = 0;
	for (const p of parts) {
		out.set(p, o);
		o += p.byteLength;
	}
	return out;
}

// ---------- slab header (64 bytes, "VIBS") ----------

export const SLAB_MAGIC = 0x53424956; // "VIBS" LE
export const SLAB_ENTRY_BYTES = 16;

export interface SlabHeader {
	/** 1 = int8 only (read whole, no phase 2); 2 = 4-bit scan + int8 rerank; 3 = PQ scan + int8 rerank. */
	version: number;
	dim: number;
	count: number;
	cell: number;
	centroidOff: number;
	/** Entry table: `count` x 16 B `[id u32, payloadOff u32, payloadLen u32, attrs u32]`. */
	entriesOff: number;
	/** Bytes to range-read for a scan (`[0, scanLen)`); for v1 the payload offset (the slab is read whole anyway). */
	scanLen: number;
	/** v2/v3: rerank record `i` is `[rerankOff + i * recLen, +recLen)`; 0 for v1. */
	rerankOff: number;
	/** `4 + dim` for v2/v3, 0 for v1. */
	recLen: number;
	payloadOff: number;
	payloadLen: number;
	/** v3: PQ subspaces of the scan tier (0 otherwise). */
	pqM: number;
}

export function parseSlabHeader(b: Uint8Array): SlabHeader {
	if (b.byteLength < 64) throw new ThreadError(`slab header needs 64 bytes, have ${b.byteLength}`);
	const dv = new DataView(b.buffer, b.byteOffset, 64);
	if (dv.getUint32(0, true) !== SLAB_MAGIC) throw new ThreadError("bad slab magic");
	const version = dv.getUint16(4, true);
	const dim = dv.getUint32(8, true);
	const count = dv.getUint32(12, true);
	const cell = dv.getUint32(16, true);
	const centroidOff = dv.getUint32(20, true);
	const entriesOff = dv.getUint32(24, true);
	if (version === 2 || version === 3) {
		// v2 and v3 share every field read here (v3 stores pq_m at 32, where v2 has scales4_off).
		return { version, dim, count, cell, centroidOff, entriesOff, rerankOff: dv.getUint32(36, true), payloadOff: dv.getUint32(40, true), payloadLen: dv.getUint32(44, true), scanLen: dv.getUint32(48, true), recLen: 4 + dim, pqM: version === 3 ? dv.getUint32(32, true) : 0 };
	}
	if (version === 1) {
		const payloadOff = dv.getUint32(36, true);
		return { version, dim, count, cell, centroidOff, entriesOff, rerankOff: 0, payloadOff, payloadLen: dv.getUint32(40, true), scanLen: payloadOff, recLen: 0, pqM: 0 };
	}
	throw new ThreadError(`unknown slab version ${version}`);
}

/** The cell mean stored in a slab prefix (copied out, so it outlives the prefix). */
export function slabCentroid(b: Uint8Array, h: SlabHeader): Float32Array {
	const end = h.centroidOff + h.dim * 4;
	if (b.byteLength < end) throw new ThreadError(`slab prefix too short for the centroid (${b.byteLength} < ${end})`);
	return new Float32Array(copyBytes(b.subarray(h.centroidOff, end)).buffer);
}

export interface SlabEntry {
	id: number;
	payloadOff: number;
	payloadLen: number;
	attrs: number;
}

/** Entry `i` of the slab entry table (inside the scan prefix). */
export function slabEntry(b: Uint8Array, h: SlabHeader, i: number): SlabEntry {
	const o = h.entriesOff + i * SLAB_ENTRY_BYTES;
	if (i >= h.count || b.byteLength < o + SLAB_ENTRY_BYTES) throw new ThreadError(`slab entry ${i} out of range`);
	const dv = new DataView(b.buffer, b.byteOffset + o, SLAB_ENTRY_BYTES);
	return { id: dv.getUint32(0, true), payloadOff: dv.getUint32(4, true), payloadLen: dv.getUint32(8, true), attrs: dv.getUint32(12, true) };
}

// ---------- delta segment header (64 bytes, "VIBD") ----------

export const DELTA_MAGIC = 0x44424956; // "VIBD" LE
export const DELTA_ENTRY_BYTES = 24;

export interface DeltaHeader {
	version: number;
	dim: number;
	count: number;
	pqM: number;
	seq: number;
	/** Entry table: `count` x 24 B `[id, cell, attrs, payloadOff, payloadLen, reserved]` (u32 each). */
	entriesOff: number;
	rerankOff: number;
	payloadOff: number;
	payloadLen: number;
}

export function parseDeltaHeader(b: Uint8Array): DeltaHeader {
	if (b.byteLength < 64) throw new ThreadError(`delta header needs 64 bytes, have ${b.byteLength}`);
	const dv = new DataView(b.buffer, b.byteOffset, 64);
	if (dv.getUint32(0, true) !== DELTA_MAGIC) throw new ThreadError("bad delta magic");
	const version = dv.getUint16(4, true);
	if (version !== 1) throw new ThreadError(`unknown delta version ${version}`);
	return { version, dim: dv.getUint32(8, true), count: dv.getUint32(12, true), pqM: dv.getUint32(16, true), seq: dv.getUint32(20, true), entriesOff: dv.getUint32(24, true), rerankOff: dv.getUint32(28, true), payloadOff: dv.getUint32(44, true), payloadLen: dv.getUint32(48, true) };
}

export interface DeltaEntry extends SlabEntry {
	cell: number;
}

export function deltaEntry(b: Uint8Array, h: DeltaHeader, i: number): DeltaEntry {
	const o = h.entriesOff + i * DELTA_ENTRY_BYTES;
	if (i >= h.count || b.byteLength < o + DELTA_ENTRY_BYTES) throw new ThreadError(`delta entry ${i} out of range`);
	const dv = new DataView(b.buffer, b.byteOffset + o, DELTA_ENTRY_BYTES);
	return { id: dv.getUint32(0, true), cell: dv.getUint32(4, true), attrs: dv.getUint32(8, true), payloadOff: dv.getUint32(12, true), payloadLen: dv.getUint32(16, true) };
}

// ---------- manifest, slabs table, current pointer ----------

/** Query defaults recorded in a manifest; an absent query parameter takes its value from here. */
export interface QueryDefaults {
	nprobe: number;
	rerank: number;
	pc: number;
}

/** Defaults of manifests without `defaults` (generations before g3). */
export const LEGACY_DEFAULTS: QueryDefaults = { nprobe: 1, rerank: 32, pc: 0 };

/**
 * Row of a slabs table (array indexed by cell): `[scanLen, rerankOff, count, bytes, slabRev?]`. `slabRev`
 * (absent = 0) names the slab object: 0 = `slab/{cell:05}`, r > 0 = `slab/{cell:05}.{r}` (written by a
 * compaction that read manifest rev r - 1).
 */
export type SlabRow = [number, number, number, number] | [number, number, number, number, number];
export const slabRevOf = (row: SlabRow | undefined): number => (row && row.length > 4 ? (row[4] as number) : 0);

/** A delta segment listed in a manifest. */
export interface DeltaRef {
	seq: number;
	key: string;
	count: number;
	bytes: number;
	/** The manifest rev that first listed this segment: tombstone sets with rev > addedRev hide its entries. */
	addedRev: number;
	cells?: number;
}

/**
 * A lexical/docs segment listed in a manifest (`idx/{gen}/seg/{seq}.thread`, or the base `seg/base.{rev}.thread` a
 * compaction wrote): a `THREADIX` container with `meta`, optionally `terms` + `postings` (BM25 over its documents),
 * `docs` (id -> metadata, optionally the text) and `keys` (unique string keys -> ids). Filtered like a delta: sets
 * with rev > addedRev hide its entries.
 */
export interface SegmentRef {
	/** The delta seq of the upsert that wrote it (0 for a compaction's base segment). */
	seq: number;
	key: string;
	/** The manifest rev that first listed the segment. */
	addedRev: number;
	/** Documents in the segment. */
	count: number;
	bytes: number;
	/** Which sections it holds. */
	lex: boolean;
	docs: boolean;
	text: boolean;
	/** Holds a `keys` section (string keys -> ids); absent = no. */
	keys?: boolean;
	/** Holds an `edges` section (typed edges from its documents to other nodes); absent = no. */
	edges?: boolean;
	/** Written by a compaction (holds every live document of the segments it replaced). */
	base?: boolean;
	/**
	 * Written by an upsert that replaces: the tombstone set of `addedRev` holds every document of this segment, so an
	 * id that is live in an older segment is not in this one. Absent = not known.
	 */
	replaces?: boolean;
}

/**
 * The lexical/docs configuration of a generation (`manifest.lex`): how upserts build segments and how queries
 * tokenize. Set with `index.configureLexical(...)` (a manifest revision); every segment of a generation shares it.
 */
export interface LexConfig {
	/** The `tokenizer` object (bm25s-compatible keys: lowercase, token_pattern, stopwords, stemmer, segmenter, identifiers). */
	tokenizer?: Record<string, unknown>;
	/** BM25 parameters (default 1.2 / 0.75). */
	k1?: number;
	b?: number;
	/** How postings carry document lengths: `exact` (default) or `byte` (one SmallFloat byte, smaller, scores within a few %). */
	lengths?: "exact" | "byte";
	/** Terms per `terms` bucket (default 256): fewer = smaller reads per query term, more = smaller resident directory. */
	bucketTerms?: number;
	/** Write `docs` entries (default true) and store the texts in them (default false). */
	docs?: boolean;
	text?: boolean;
	/** Documents per `docs` bucket (default 128). */
	bucketDocs?: number;
	/** Keys per `keys` bucket (default 128): fewer = smaller reads per key lookup, more = smaller resident directory. */
	bucketKeys?: number;
	/** Query defaults for `search` (unset: the core's RRF constant 60, per-list depth max(topK, 50), weights 1 / 1). */
	defaults?: { rrfK?: number; recallK?: number; weights?: { dense?: number; lexical?: number } };
}

export interface ResolvedLexConfig {
	tokenizer: Record<string, unknown> | null;
	k1: number;
	b: number;
	lengths: "exact" | "byte";
	bucketTerms: number;
	docs: boolean;
	text: boolean;
	bucketDocs: number;
	bucketKeys: number;
}

/** `manifest.lex` with its defaults filled in (`null` when the generation has no lexical configuration). */
export function resolveLexConfig(m: Manifest): ResolvedLexConfig | null {
	const c = m.lex;
	if (!c) return null;
	return {
		tokenizer: c.tokenizer ?? null,
		k1: c.k1 ?? 1.2,
		b: c.b ?? 0.75,
		lengths: c.lengths ?? "exact",
		bucketTerms: c.bucketTerms ?? 256,
		docs: c.docs ?? true,
		text: c.text ?? false,
		bucketDocs: c.bucketDocs ?? 128,
		bucketKeys: c.bucketKeys ?? 128,
	};
}

/**
 * Which side of a document a tombstone set hides: the dense entries (slabs, deltas), the lexical/docs/keys side, or
 * its edges.
 */
export type TombScope = "dense" | "lexical" | "edges";

/** A tombstone set: ids deleted (or replaced by an upsert) at manifest rev `rev`. */
export interface TombRef {
	rev: number;
	key: string;
	count: number;
	/**
	 * The side it hides (a scoped upsert, `upsert({ scope })`); absent = every side. A manifest with a scoped set lists
	 * `"scoped-tombstones"` in `features`, which readers that do not apply scopes refuse.
	 */
	scope?: TombScope;
}

/** `manifest.features`: format extensions a reader must understand to read the revision correctly. */
export const FEATURE_SCOPED_TOMBSTONES = "scoped-tombstones";
/**
 * The index has edges. An SDK that does not know them is refused, also as a reader: as a writer it would merge a
 * segment without its edges and drop the sets that hide them, and nothing would tell.
 */
export const FEATURE_EDGES = "edges";
/** The features this SDK reads; a manifest naming any other is refused (it could be misread). */
export const KNOWN_FEATURES: readonly string[] = [FEATURE_SCOPED_TOMBSTONES, FEATURE_EDGES];

/** Objects a revision reads. Manifests without `files` (rev 0) use the generation's fixed names. */
export interface IndexFiles {
	coarse: string;
	fine: string;
	pq: string | null;
	slabs: string | null;
	/**
	 * The newest base pack of the generation (`idx/{gen}/base.{rev}.threadpack`, written by publish / publish-rev
	 * for that rev; later revisions inherit the name). For discoverability: a reader fetches the base pack of the
	 * revision it opens by its conventional key (`keys.basePack`), and never needs this field.
	 */
	base?: string;
	/** The newest cold base pack (`idx/{gen}/base.cold.{rev}.threadpack`), likewise. */
	baseCold?: string;
}

/** Element type of a routing table: the f32 means, IEEE half floats, or int8 with one f32 scale per row. */
export type RoutingElem = "f32" | "f16" | "i8";

/** The routing table a reader loads: an element type, or `"auto"` for the smallest one the revision has. */
export type RoutingOption = RoutingElem | "auto";

/** Bytes of one routing table row. */
export const routingRowBytes = (dim: number, elem: RoutingElem): number => (elem === "f32" ? 4 * dim : elem === "f16" ? 2 * dim : 4 + dim);

/** Bytes of a whole routing table of `k` rows (i8: the f32 centre the rows are residuals from, then the rows). */
export const routingTableBytes = (dim: number, k: number, elem: RoutingElem): number => (elem === "i8" ? 4 * dim : 0) + k * routingRowBytes(dim, elem);

export interface RoutingTableRef {
	key: string;
	bytes: number;
}

/**
 * The fine means in centroid-tree group order (`fine.grouped.{rev}.{elem}`, "VIBG"): group g's rows are
 * `[dataOff + offsets[g] * rowBytes, +count * rowBytes)` with the tree's CSR `offsets`, so a reader holding the tree
 * range-reads just the groups a query needs.
 */
export interface GroupedRoutingRef {
	key: string;
	/** The centroid tree whose group order the rows follow (a reader checks it is `manifest.tree.key`). */
	tree: string;
	elem: RoutingElem;
	groups: number;
	rows: number;
	dataOff: number;
	rowBytes: number;
	bytes: number;
}

/**
 * Compact copies of the fine means (`manifest.routing`). They apply only while `files.fine` is the table they were
 * made from (`fine`): a compaction that splits cells writes new means, and a reader then falls back to them.
 */
export interface RoutingTables {
	fine: string;
	f16?: RoutingTableRef;
	i8?: RoutingTableRef;
	grouped?: GroupedRoutingRef;
}

/** Centroid tree over the fine means (`manifest.tree`, written by the Worker's publish / publish-rev). */
export interface TreeRef {
	key: string;
	groups: number;
	beam: number;
	bytes?: number;
	[extra: string]: unknown;
}

/**
 * `manifest.compaction`: when the Worker's automatic compaction runs after a write and how it splits cells (see
 * docs/update-path.md). `createGeneration` writes the profile's policy; `publish-rev` changes it.
 */
export interface CompactionPolicy {
	/** Thresholds: more delta segments / bytes of them / tombstone ids than this trigger a run. */
	maxDeltas: number;
	maxDeltaBytes: number;
	maxTombstones: number;
	/** A rewritten cell with more entries than this is split in two (0 = never). */
	maxCellEntries?: number;
	cellsPerRun?: number;
	deadlineMs?: number;
	splitCellsPerRun?: number;
	slots?: number;
	cellsPerSlot?: number;
}

/** Automatic compaction policies by profile (the Worker's defaults; `edge` splits cells at 3000 entries, `local` at 1000). */
export const COMPACTION_PROFILES: Record<"edge" | "local", CompactionPolicy> = {
	edge: { maxDeltas: 16, maxDeltaBytes: 32 * 1024 * 1024, maxTombstones: 50_000, maxCellEntries: 3000, cellsPerRun: 256, deadlineMs: 27_000 },
	local: { maxDeltas: 16, maxDeltaBytes: 32 * 1024 * 1024, maxTombstones: 50_000, maxCellEntries: 1000, cellsPerRun: 256, deadlineMs: 27_000 },
};

export interface Manifest {
	gen: string;
	k1: number;
	k2: number;
	dim: number;
	m: number;
	probeCoarse?: number;
	vectors: number;
	/** 3 = PQ scan + int8 rerank tiers; 2 = 4-bit scan + int8 rerank; absent/1 = int8-only slabs. */
	format?: number;
	profile?: string;
	tiers?: string;
	pq?: { m: number };
	nNeigh?: number;
	defaults?: QueryDefaults;
	createdAt?: string;
	notes?: unknown;
	/** Revision; absent = 0 (`idx/{gen}/manifest.json`). */
	rev?: number;
	parentRev?: number;
	updatedAt?: string;
	change?: Record<string, unknown>;
	files?: IndexFiles;
	deltas?: DeltaRef[];
	tombstones?: TombRef[];
	/** Next delta sequence number. */
	nextSeq?: number;
	/**
	 * The next id a keyed upsert (`upsert({keys})`) allocates to a new key; absent = `vectors` (a built base holds
	 * ids `[0, vectors)`). Explicit-id upserts move it past their largest id.
	 */
	nextId?: number;
	/** Lexical / docs configuration (absent: the generation has no lexical index and no docs store). */
	lex?: LexConfig;
	/** Attribute schema: named fields packed into each document's 32-bit `attrs` word (absent: the raw word). */
	attrs?: AttrSchema;
	/** Lexical / docs segments, oldest first (a compaction's base first). */
	segments?: SegmentRef[];
	/** Compact routing tables (fine.f16, fine.i8, tree-grouped means). */
	routing?: RoutingTables;
	/** Centroid tree over the fine means. */
	tree?: TreeRef;
	/**
	 * The embedding model the dense index is for (`createGeneration({embedding})`): queries and upserts given texts
	 * without vectors embed them through it (`open({embed})`). Absent: vectors come from the caller.
	 */
	embedding?: EmbeddingConfig;
	/** Automatic compaction policy (the Worker's); absent: no automatic compaction, no splits. */
	compaction?: CompactionPolicy;
	/**
	 * Format extensions this revision uses (`KNOWN_FEATURES`); a reader refuses a manifest with one it does not know.
	 * Inherited by later revisions.
	 */
	features?: string[];
}

/** `idx/current.json`: the generation and revision queries use by default. */
export interface CurrentPointer {
	gen: string;
	rev: number;
	/**
	 * The manifest of (gen, rev) when `current.json` carries a copy of it (`"manifest"`, written by the SDK writers
	 * when it is at most `INLINE_MANIFEST_MAX` bytes): an open then skips the manifest GET. Absent otherwise.
	 */
	manifest?: Manifest;
}

/** Largest manifest (serialized, UTF-8 bytes) the writers copy into `idx/current.json`; the pointer is re-read every 30 s. */
export const INLINE_MANIFEST_MAX = 16 * 1024;

/** The body of `idx/current.json` for (gen, rev): with an inline copy of `manifest` when it is small enough. */
export function currentBody(gen: string, rev: number, manifest?: Manifest): string {
	if (manifest) {
		const m = JSON.stringify(manifest);
		if (new TextEncoder().encode(m).byteLength <= INLINE_MANIFEST_MAX) return `{"gen":${JSON.stringify(gen)},"rev":${rev},"manifest":${m}}`;
	}
	return JSON.stringify({ gen, rev });
}

export const pad5 = (n: number): string => n.toString().padStart(5, "0");

/** Object keys of the index layout, relative to the store prefix. */
export const keys = {
	current: (): string => "idx/current.json",
	manifest: (gen: string, rev: number): string => (rev === 0 ? `idx/${gen}/manifest.json` : `idx/${gen}/manifest.${rev}.json`),
	slabsTable: (gen: string, rev: number): string => (rev === 0 ? `idx/${gen}/slabs.json` : `idx/${gen}/slabs.${rev}.json`),
	slab: (gen: string, cell: number, slabRev = 0): string => (slabRev === 0 ? `idx/${gen}/slab/${pad5(cell)}` : `idx/${gen}/slab/${pad5(cell)}.${slabRev}`),
	tombstones: (gen: string, rev: number): string => `idx/${gen}/tombstones.${rev}.u32`,
	delta: (gen: string, seq: number): string => `idx/${gen}/delta/${seq}.vibd`,
	segment: (gen: string, seq: number): string => `idx/${gen}/seg/${seq}.thread`,
	segmentBase: (gen: string, rev: number): string => `idx/${gen}/seg/base.${rev}.thread`,
	/** The base pack of a revision: every object a cold open reads, in one file (`docs/query-path.md`). */
	basePack: (gen: string, rev: number): string => `idx/${gen}/base.${rev}.threadpack`,
	/** The cold base pack: the base pack without the full routing table (for `coldRouting: "tree"`). */
	baseColdPack: (gen: string, rev: number): string => `idx/${gen}/base.cold.${rev}.threadpack`,
	/** Compact routing tables derived from the f32 means at `fine` (`idx/g4/fine.105.f32` -> `idx/g4/fine.105.f16`). */
	routingTable: (fine: string, elem: RoutingElem): string => (elem === "f32" ? fine : fine.replace(/\.f32$/, "") + `.${elem}`),
	groupedTable: (gen: string, rev: number, elem: RoutingElem): string => `idx/${gen}/fine.grouped.${rev}.${elem}`,
};

/** The usable compact routing tables of a revision: those made from the means `files.fine` names. */
export function routingTablesOf(m: Manifest, files: IndexFiles = manifestFiles(m)): RoutingTables | null {
	const r = m.routing;
	if (!r || r.fine !== files.fine) return null;
	return r;
}

/** The routing table to load for `opt`: falls back to f32 when the revision has no such table. */
export function chooseRouting(m: Manifest, files: IndexFiles, opt: RoutingOption = "f32"): { elem: RoutingElem; key: string } {
	const r = routingTablesOf(m, files);
	const pick = (e: RoutingElem): { elem: RoutingElem; key: string } | null => {
		if (e === "f32") return { elem: "f32", key: files.fine };
		const t = r?.[e];
		return t ? { elem: e, key: t.key } : null;
	};
	if (opt === "auto") return pick("i8") ?? pick("f16") ?? pick("f32")!;
	return pick(opt) ?? pick("f32")!;
}

/** The tree-grouped table of a revision, if it has one that follows its current tree and means. */
export function groupedTableOf(m: Manifest, files: IndexFiles = manifestFiles(m)): GroupedRoutingRef | null {
	const g = routingTablesOf(m, files)?.grouped;
	if (!g || !m.tree || g.tree !== m.tree.key || m.k1 !== 1) return null;
	return g;
}

export function manifestFiles(m: Manifest): IndexFiles {
	if (m.files) return m.files;
	const g = m.gen;
	return { coarse: `idx/${g}/coarse.f32`, fine: `idx/${g}/fine.f32`, pq: (m.format ?? 1) === 3 ? `idx/${g}/pq.bin` : null, slabs: `idx/${g}/slabs.json` };
}

const utf8 = new TextDecoder();
export const decodeJson = <T>(b: Uint8Array): T => JSON.parse(utf8.decode(b)) as T;

/** Parses `idx/current.json`; a pointer without `rev` (older publishes) means rev 0. */
export function parseCurrent(b: Uint8Array): CurrentPointer {
	const j = decodeJson<{ gen?: unknown; rev?: unknown; manifest?: unknown }>(b);
	if (typeof j.gen !== "string" || !j.gen) throw new ThreadError("current.json has no gen");
	const rev = j.rev === undefined ? 0 : Number(j.rev);
	if (!Number.isInteger(rev) || rev < 0) throw new ThreadError(`current.json has a bad rev ${String(j.rev)}`);
	// An inline manifest is an optimization: one that does not check out is ignored (the reader fetches the manifest).
	if (j.manifest && typeof j.manifest === "object") {
		try {
			return { gen: j.gen, rev, manifest: checkManifest(j.manifest as Manifest, j.gen, rev) };
		} catch {
			/* fall through */
		}
	}
	return { gen: j.gen, rev };
}

/** Whether a generation has a dense index (a lexical-only generation is published with `k2: 0, dim: 0`). */
export const hasDense = (m: Manifest): boolean => m.k2 > 0 && m.dim > 0;

/** Parses a manifest and checks it is for `gen`; fills `rev` (absent in rev-0 manifests). */
export function parseManifest(b: Uint8Array, gen: string, rev: number): Manifest {
	return checkManifest(decodeJson<Manifest>(b), gen, rev);
}

/** Checks a parsed manifest is for (gen, rev); fills `rev` (absent in rev-0 manifests). */
export function checkManifest(m: Manifest, gen: string, rev: number): Manifest {
	if (!m || typeof m !== "object") throw new ThreadError(`manifest for ${gen} rev ${rev} is not an object`);
	if (m.gen !== gen) throw new ThreadError(`manifest for ${gen} rev ${rev} is for generation ${m.gen}`);
	for (const f of ["k1", "k2", "dim", "vectors"] as const) if (!Number.isInteger(m[f])) throw new ThreadError(`manifest ${gen} rev ${rev}: missing ${f}`);
	if ((m.rev ?? 0) !== rev) throw new ThreadError(`manifest ${gen} rev ${rev} says rev ${m.rev}`);
	const unknown = (m.features ?? []).filter((f) => !KNOWN_FEATURES.includes(f));
	if (unknown.length) throw new ThreadError(`manifest ${gen} rev ${rev} uses ${unknown.join(", ")}, which this SDK does not understand: upgrade it`, 400);
	return { ...m, rev };
}

export function parseSlabsTable(b: Uint8Array, cells: number, key: string): SlabRow[] {
	const t = decodeJson<unknown>(b);
	if (!Array.isArray(t) || t.length !== cells) throw new ThreadError(`${key} has ${Array.isArray(t) ? t.length : "no"} rows, expected ${cells}`);
	return t as SlabRow[];
}

// ---------- tombstones ----------

/** Sorted unique union of id sets as a tombstone buffer (`u32` LE), the format `filter_hits` takes. */
export function idUnion(sets: ArrayLike<number>[]): Uint8Array {
	let n = 0;
	for (const s of sets) n += s.length;
	const all = new Uint32Array(n);
	let o = 0;
	for (const s of sets) {
		all.set(s, o);
		o += s.length;
	}
	all.sort();
	let w = 0;
	for (let i = 0; i < all.length; i++) if (i === 0 || all[i] !== all[i - 1]) all[w++] = all[i];
	return new Uint8Array(all.buffer, 0, w * 4);
}

/** One parsed tombstone set (`scope` absent = every side). */
export interface TombSet {
	rev: number;
	ids: Uint32Array;
	scope?: TombScope;
}

/**
 * The tombstone sets of a revision, parsed once, with three views: the dense one (sets without a scope or scoped
 * `dense`: slabs and deltas), the lexical one (without a scope or scoped `lexical`: segments, docs, keys) and that of
 * the edges (without a scope or scoped `edges`).
 * `unions` caches the per-slabRev filter buffers.
 */
export interface TombState {
	sets: TombSet[];
	/** Ids over all sets (with repeats). */
	total: number;
	/** id -> highest rev of a set of the lexical view containing it (the segment rule). */
	maxRev: Map<number, number>;
	unions: Map<number, Uint8Array>;
	/** Union of the dense sets with rev > a (the filter for delta segments added at rev a), by a. */
	deltaUnions: Map<number, Uint8Array>;
	/** Union of the lexical sets with rev > a (the filter for lexical segments added at rev a), by a. */
	segmentUnions: Map<number, Uint8Array>;
	/** Union of the sets of the edges with rev > a (the filter for the edges of segments added at rev a), by a. */
	edgeUnions: Map<number, Uint8Array>;
}

/** Whether a set applies to the dense side (slabs, deltas). */
export const hidesDense = (s: { scope?: TombScope }): boolean => s.scope !== "lexical" && s.scope !== "edges";
/** Whether a set applies to the lexical side (segments: postings, docs, keys). */
export const hidesLexical = (s: { scope?: TombScope }): boolean => s.scope !== "dense" && s.scope !== "edges";
/** Whether a set applies to the edges (segments: edges). */
export const hidesEdges = (s: { scope?: TombScope }): boolean => s.scope !== "dense" && s.scope !== "lexical";
/** Whether a set applies to something in the segments: it stays while a segment predates it. */
export const hidesInSegments = (s: { scope?: TombScope }): boolean => hidesLexical(s) || hidesEdges(s);

/** Sorted binary search in a `Uint32Array`. */
function hasSortedU32(arr: Uint32Array, id: number): boolean {
	let lo = 0;
	let hi = arr.length;
	while (lo < hi) {
		const mid = (lo + hi) >>> 1;
		const v = arr[mid];
		if (v === id) return true;
		if (v < id) lo = mid + 1;
		else hi = mid;
	}
	return false;
}

export function buildTombState(sets: TombSet[]): TombState {
	let total = 0;
	const lexSets: TombSet[] = [];
	for (const s of sets) {
		total += s.ids.length;
		if (hidesLexical(s) && s.ids.length > 0) lexSets.push(s);
	}
	let cachedMaxRev: Map<number, number> | null = null;
	const buildMaxRev = (): Map<number, number> => {
		if (!cachedMaxRev) {
			cachedMaxRev = new Map<number, number>();
			for (const s of lexSets) for (const id of s.ids) if ((cachedMaxRev.get(id) ?? -1) < s.rev) cachedMaxRev.set(id, s.rev);
		}
		return cachedMaxRev;
	};
	const state: TombState & { _lexSets?: TombSet[]; _hidesChecks?: number; _hasMaxRev?: () => boolean } = {
		sets,
		total,
		get maxRev() {
			return buildMaxRev();
		},
		unions: new Map(),
		deltaUnions: new Map(),
		segmentUnions: new Map(),
		edgeUnions: new Map(),
		_lexSets: lexSets,
		_hidesChecks: 0,
		_hasMaxRev: () => cachedMaxRev !== null,
	};
	return state;
}

/**
 * Filter buffer for hits of a slab with revision `slabRev`: the union of the sets with rev >= slabRev. A slab
 * written by a compaction that read manifest rev R has slabRev R + 1 and already excludes the sets with
 * rev <= R; rev-0 slabs are hidden by every set.
 */
export function tombFor(t: TombState, slabRev: number): Uint8Array {
	let u = t.unions.get(slabRev);
	if (!u) {
		u = idUnion(t.sets.filter((s) => s.rev >= slabRev && hidesDense(s)).map((s) => s.ids));
		t.unions.set(slabRev, u);
	}
	return u;
}

/**
 * Filter buffer for the entries of a delta segment added at manifest rev `addedRev`: the union of the sets with
 * rev > addedRev (the upsert's own set has rev = addedRev and hides older copies, not the new one).
 */
export function tombForDelta(t: TombState, addedRev: number): Uint8Array {
	let u = t.deltaUnions.get(addedRev);
	if (!u) {
		u = idUnion(t.sets.filter((s) => s.rev > addedRev && hidesDense(s)).map((s) => s.ids));
		t.deltaUnions.set(addedRev, u);
	}
	return u;
}

/** Filter buffer for the entries of a lexical/docs segment added at rev `addedRev`: the delta rule over the lexical view. */
export function tombForSegment(t: TombState, addedRev: number): Uint8Array {
	let u = t.segmentUnions.get(addedRev);
	if (!u) {
		u = idUnion(t.sets.filter((s) => s.rev > addedRev && hidesLexical(s)).map((s) => s.ids));
		t.segmentUnions.set(addedRev, u);
	}
	return u;
}

/** The documents whose edges are hidden in a segment added at rev `addedRev`: the delta rule over the view of the edges. */
export function tombForEdges(t: TombState, addedRev: number): Uint8Array {
	let u = t.edgeUnions.get(addedRev);
	if (!u) {
		u = idUnion(t.sets.filter((s) => s.rev > addedRev && hidesEdges(s)).map((s) => s.ids));
		t.edgeUnions.set(addedRev, u);
	}
	return u;
}

/** Whether `id` is hidden in a lexical segment added at `addedRev` (a set of the lexical view with rev > addedRev holds it). */
export function tombHides(t: TombState | null, id: number, addedRev: number): boolean {
	if (!t) return false;
	const ext = t as TombState & { _lexSets?: TombSet[]; _hidesChecks?: number; _hasMaxRev?: () => boolean };
	if (ext._lexSets && !ext._hasMaxRev?.()) {
		if (ext._lexSets.length === 0) return false;
		// For a handful of lookups (`docs`, `resolveKeys`), binary-search the sorted sets directly (O(1) open).
		// Switch to the O(1) map automatically if a caller checks many ids (e.g. a large `listKeys`).
		if ((ext._hidesChecks = (ext._hidesChecks ?? 0) + 1) <= 256) {
			for (let i = 0; i < ext._lexSets.length; i++) {
				const s = ext._lexSets[i];
				if (s.rev > addedRev && hasSortedU32(s.ids, id)) return true;
			}
			return false;
		}
	}
	const r = t.maxRev.get(id);
	return r !== undefined && r > addedRev;
}

export const NO_TOMBSTONES: Uint8Array = new Uint8Array(0);
