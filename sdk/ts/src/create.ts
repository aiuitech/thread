/**
 * `createGeneration`: a dense generation from nothing, for an embedding model or a vector size. Kept apart from
 * write.ts so the Worker (which has its own wasm bindings) can import it without the SDK's wasm glue.
 */
import type { BlobStore } from "./store.js";
import { defineAttrs, validateSchema, type AttrFieldSpec, type AttrSchema } from "./attrs.js";
import { validateEmbeddingConfig, type EmbeddingConfig } from "./embed.js";
import { COMPACTION_PROFILES, currentBody, decodeJson, keys, parseCurrent, ThreadError, type CompactionPolicy, type CurrentPointer, type LexConfig, type Manifest, type QueryDefaults, type SlabRow } from "./wire.js";

function writable(store: BlobStore): Required<Pick<BlobStore, "put">> & BlobStore {
	if (!store.put) throw new ThreadError("this store is read-only (no put)", 400);
	return store as Required<Pick<BlobStore, "put">> & BlobStore;
}

async function putIfAbsent(store: BlobStore, key: string, data: Uint8Array | string, contentType?: string): Promise<boolean> {
	return (await writable(store).put(key, data, { ifAbsent: true, contentType })) !== null;
}

async function readCurrent(store: BlobStore): Promise<{ cur: CurrentPointer; etag: string } | null> {
	const h = await store.head(keys.current());
	if (!h) return null;
	const b = await store.get(keys.current());
	if (!b) return null;
	return { cur: parseCurrent(b), etag: h.etag };
}

/** Slabs `createGeneration` writes at a time. */
const SLAB_BATCH = 16;

/** Canonical JSON of what a creator asked for: the date and the notes can differ between two tries. */
function askedFor(m: Manifest): string {
	const { createdAt: _c, notes: _n, ...rest } = m;
	return JSON.stringify(rest, (_, v) => (v && typeof v === "object" && !Array.isArray(v) ? Object.fromEntries(Object.entries(v).sort(([a], [b]) => (a < b ? -1 : 1))) : v));
}

/** Whether `gen` has a revision after rev 0. A copied index can hold its newest revision only: rev 0 and rev 1 say nothing. */
export async function hasLaterRevision(store: BlobStore, gen: string): Promise<boolean> {
	const prefix = `idx/${gen}/manifest.`;
	// A wrapper of a store that cannot list has the method, and it answers 400.
	const listed = await store.list?.(prefix).catch((e: unknown) => {
		if (e instanceof ThreadError && e.status === 400) return undefined;
		throw e;
	});
	if (listed) return listed.some((k) => /^[1-9]\d*\.json$/.test(k.slice(prefix.length)));
	const cur = await readCurrent(store);
	const revs = cur?.cur.gen === gen && cur.cur.rev > 1 ? [1, cur.cur.rev] : [1];
	return (await Promise.all(revs.map((r) => store.head(keys.manifest(gen, r))))).some((h) => h);
}

/**
 * Takes the name `gen` for a creator. What a creator can find under the name, and what it then does:
 *
 * | Found | Then |
 * |---|---|
 * | nothing | the create-only put of rev 0's manifest takes the name; write the objects, then the pointer |
 * | rev 0 of the same options, an object or the pointer is missing | finish it, under the stored manifest |
 * | rev 0 of other options, an object or the pointer is missing | 409, nothing is written |
 * | rev 0 of the same options, all there | 409, nothing is written (`finished: "take"`: go on, as `bulkBuild` does) |
 * | a later revision, with or without rev 0 (written to, or a copy of one revision) | 409, nothing is written |
 * | another creator at work, same options | both finish one generation: each object is the same from both |
 * | another creator at work, other options | the manifest was theirs first: 409, nothing is written |
 * | another creator at work, other `means` | `fine.f32` was theirs first: 409, and they finish it |
 * | no manifest, but objects that a rev 0 has too | the same bytes are taken; others are a 409, and stay |
 *
 * "The pointer is missing": `setCurrent` is on and there is no `idx/current.json` at all. One that names another
 * generation is not a sign: the finished generation can be there on purpose, beside the live one.
 *
 * A creator never replaces an object: each put is create-only (`writeOnce`), so a state that this table does not
 * have costs a 409 and not data. `last`: the objects a creator writes last. Returns the manifest to go on with, and
 * `live`: the generation the pointer named before the claim, for `publishGeneration`.
 */
export async function claimGeneration(store: BlobStore, manifest: Manifest, last: readonly string[], setCurrent: boolean, finished: "refuse" | "take" = "refuse"): Promise<{ manifest: Manifest; live: string | null }> {
	const { gen } = manifest;
	const exists = new ThreadError(`generation ${gen} already exists`, 409);
	const live = setCurrent ? ((await readCurrent(store))?.cur.gen ?? null) : null;
	if (await hasLaterRevision(store, gen)) throw exists;
	if (await putIfAbsent(store, keys.manifest(gen, 0), JSON.stringify(manifest), "application/json")) return { manifest, live };
	const [b, current, ...there] = await Promise.all([store.get(keys.manifest(gen, 0)), store.head(keys.current()), ...last.map((k) => store.head(k))]);
	if (!b) throw exists;
	const whole = !(setCurrent && !current) && there.every((h) => h);
	if (whole && finished === "refuse") throw exists;
	const theirs = decodeJson<Manifest>(b);
	if (askedFor(theirs) !== askedFor(manifest)) throw whole ? exists : new ThreadError(`generation ${gen} already exists: its creation did not finish, and it had other options (create it with those, or drop it)`, 409);
	// The one that finished it can have written to it, and collected its first objects, since the look above.
	if (await hasLaterRevision(store, gen)) throw exists;
	return { manifest: theirs, live };
}

/** Writes an object of rev 0, or takes the one that is there when it is the same; another one is a 409 and stays. */
async function writeOnce(store: BlobStore, gen: string, key: string, data: Uint8Array | string, other: string): Promise<void> {
	if (await putIfAbsent(store, key, data, typeof data === "string" ? "application/json" : undefined)) return;
	const theirs = await store.get(key);
	// JSON is compared by value: the SDKs do not space it alike.
	const same = theirs && (typeof data === "string" ? JSON.stringify(decodeJson(theirs)) === JSON.stringify(JSON.parse(data)) : theirs.byteLength === data.byteLength && theirs.every((x, i) => x === data[i]));
	if (!same) throw new ThreadError(`generation ${gen} already exists: ${key} is there, and it is of ${other}`, 409);
}

/**
 * Points `idx/current.json` at rev 0 of a new generation. `live`: the generation it named when the creation started.
 * False when another writer moved the pointer to another generation since, or wrote to this one. A new revision of
 * `live` does not count: the caller asked to replace that generation.
 */
export async function publishGeneration(store: BlobStore, manifest: Manifest, live: string | null): Promise<boolean> {
	const { gen } = manifest;
	const cur = await readCurrent(store);
	const body = currentBody(gen, 0, manifest);
	if (cur && cur.cur.gen !== gen && cur.cur.gen !== live) return false;
	// Two creators can finish one generation, and the first can have writes already: never back to rev 0.
	if (await hasLaterRevision(store, gen)) return false;
	if (!cur) return putIfAbsent(store, keys.current(), body, "application/json");
	return (await writable(store).put(keys.current(), body, { ifMatch: cur.etag, contentType: "application/json" })) !== null;
}

export interface CreateGenerationOptions {
	store: BlobStore;
	gen: string;
	/**
	 * The embedding model the generation is for (`manifest.embedding`): its `dim` sizes the index, and texts
	 * upserted or searched without vectors are embedded through it. Without one, pass `dim` and bring vectors.
	 */
	embedding?: EmbeddingConfig;
	/** Vector size; required without `embedding` (and must equal `embedding.dim` with one). */
	dim?: number;
	/**
	 * Lexical / docs configuration (default `{}`: BM25 over texts, metas stored, texts not); needed for keys. `null`
	 * for a dense-only generation (ids only).
	 */
	lex?: LexConfig | null;
	/** Attribute schema (`defineAttrs` or a field spec map), optional. */
	attrs?: AttrSchema | Record<string, AttrFieldSpec>;
	/**
	 * The cells' means (`k x dim` floats, e.g. from k-means over a sample; `bulkBuild` passes them): rev 0 then has
	 * `k` empty cells (`k2 = k`) instead of one, and upserts route to the nearest. Default: one cell with an arbitrary
	 * unit mean, which compaction splits as the data grows.
	 */
	means?: Float32Array;
	/** Compaction profile: `edge` (split cells at 3000 entries; default) or `local` (1000). */
	profile?: "edge" | "local";
	/** Query defaults (default nprobe 32, rerank 150, pc 0; nprobe is clamped to the cell count). */
	defaults?: Partial<QueryDefaults>;
	/** Automatic compaction policy (default: the profile's); `null` for none (no automatic compaction, no splits). */
	compaction?: Partial<CompactionPolicy> | null;
	/** Point `idx/current.json` at the new generation (default true). */
	setCurrent?: boolean;
	notes?: unknown;
}

export interface CreateGenerationResult {
	gen: string;
	rev: number;
	manifest: Manifest;
	/** The objects written (manifest, means, the empty slab, the slabs table). */
	keys: string[];
	currentUpdated: boolean;
}

/** The wasm exports `createGeneration` needs (the SDK's bindings or the Worker's own). */
export interface SlabWasm {
	SlabJob: new (dim: number, cell: number, centroid_mean: Float32Array, format?: number) => { finish(): Uint8Array; free(): void };
	slab_info: (slab: Uint8Array) => Uint32Array;
}

/** `defaults` of a generation `createGeneration` publishes. */
export const CREATE_DEFAULTS: QueryDefaults = { nprobe: 32, rerank: 150, pc: 0 };

/**
 * Publishes a dense generation from nothing, for an embedding model (`embedding`) or a vector size (`dim`): rev 0
 * with ONE cell (an empty format-2 slab, `fine.f32` and `coarse.f32` of one unit row, a slabs table) plus the lexical
 * configuration (default `{}`) and the compaction policy of `profile`. Vectors (or texts, with `embedding` and an
 * embedder) are then added with ordinary upserts: they go to delta segments, the Worker's automatic compaction
 * folds them into the cell and splits it in two (2-means) when it passes `maxCellEntries`, so the cell count grows
 * with the data. No k-means build, no PQ codebook: the scan tier is 4-bit (`sq4+sq8`). Needs the wasm `SlabJob`
 * (`thread.wasm`, or the Worker's bindings). A name that exists is a 409, except when its creation stopped before the
 * end: the same call then finishes it (`claimGeneration` has every case). `finished: "take"` is for a caller that
 * cannot tell if its own earlier call came to its end: the same rev 0, complete and with no write yet, is then a
 * result and not a 409.
 */
export async function createGeneration(w: SlabWasm, opts: CreateGenerationOptions, finished: "refuse" | "take" = "refuse"): Promise<CreateGenerationResult> {
	const { store, gen } = opts;
	writable(store);
	if (!/^[A-Za-z0-9_.-]+$/.test(gen)) throw new ThreadError(`bad generation name ${JSON.stringify(gen)}`, 400);
	const embedding = opts.embedding !== undefined ? validateEmbeddingConfig(opts.embedding, opts.dim) : undefined;
	const dim = embedding ? embedding.dim : opts.dim;
	if (dim === undefined) throw new ThreadError("createGeneration needs an embedding model (embedding) or a vector size (dim)", 400);
	if (!Number.isInteger(dim) || dim < 1 || dim > 65_536) throw new ThreadError("dim must be an integer in [1, 65536]", 400);
	const profile = opts.profile ?? "edge";
	if (profile !== "edge" && profile !== "local") throw new ThreadError(`profile must be "edge" or "local"`, 400);
	const defaults: QueryDefaults = { ...CREATE_DEFAULTS, ...(opts.defaults ?? {}) };
	for (const [name, v, min] of [["nprobe", defaults.nprobe, 1], ["rerank", defaults.rerank, 0], ["pc", defaults.pc, 0]] as const) if (!Number.isInteger(v) || v < min) throw new ThreadError(`defaults.${name} must be an integer >= ${min}`, 400);
	const compaction: CompactionPolicy | null = opts.compaction === null ? null : { ...COMPACTION_PROFILES[profile], ...(opts.compaction ?? {}) };
	const lex: LexConfig | null = opts.lex === undefined ? {} : opts.lex;
	const attrs = opts.attrs === undefined ? undefined : "fields" in opts.attrs && Array.isArray((opts.attrs as AttrSchema).fields) ? validateSchema(opts.attrs as AttrSchema) : defineAttrs(opts.attrs as Record<string, AttrFieldSpec>);
	// One cell whose mean is an arbitrary unit vector (the data decides the means once compaction splits the cell),
	// or one empty cell per given mean.
	const mean = new Float32Array(dim).fill(1 / Math.sqrt(dim));
	const means = opts.means ?? mean;
	if (!(means instanceof Float32Array) || means.length === 0 || means.length % dim !== 0) throw new ThreadError(`means must be a Float32Array of k x ${dim} floats`, 400);
	if (!means.every(Number.isFinite)) throw new ThreadError("means must be finite", 400);
	const k = means.length / dim;
	const slabs: Uint8Array[] = [];
	const rows: SlabRow[] = [];
	for (let cell = 0; cell < k; cell++) {
		const slab = new w.SlabJob(dim, cell, means.subarray(cell * dim, (cell + 1) * dim), 2).finish();
		const info = w.slab_info(slab);
		slabs.push(slab);
		rows.push([info[5], info[6], 0, slab.byteLength]);
	}
	const meanBytes = new Uint8Array(mean.buffer, mean.byteOffset, mean.byteLength);
	const fineBytes = new Uint8Array(means.buffer, means.byteOffset, means.byteLength);
	const asked: Manifest = {
		gen,
		k1: 1,
		k2: k,
		dim,
		m: 1,
		probeCoarse: 1,
		vectors: 0,
		format: 2,
		tiers: "sq4+sq8",
		profile,
		defaults,
		createdAt: new Date().toISOString(),
		...(opts.notes !== undefined ? { notes: opts.notes } : {}),
		...(lex ? { lex } : {}),
		...(attrs ? { attrs } : {}),
		...(embedding ? { embedding } : {}),
		...(compaction ? { compaction } : {}),
		deltas: [],
		tombstones: [],
		segments: [],
		nextSeq: 1,
		nextId: 0,
	};
	const [coarseKey, fineKey, tableKey] = [`idx/${gen}/coarse.f32`, `idx/${gen}/fine.f32`, keys.slabsTable(gen, 0)];
	const slabKeys = slabs.map((_, cell) => keys.slab(gen, cell));
	const { manifest, live } = await claimGeneration(store, asked, [coarseKey, fineKey, tableKey, ...slabKeys.slice(-SLAB_BATCH)], opts.setCurrent !== false, finished);
	const once = (key: string, data: Uint8Array | string, other = "another index (use another name, or drop it)") => writeOnce(store, gen, key, data, other);
	// The means before the slabs: they keep two creators with other means apart, as the manifest does for the options.
	await Promise.all([once(coarseKey, meanBytes), once(fineKey, fineBytes, "other means (create it with those, or drop it)"), once(tableKey, JSON.stringify(rows))]);
	for (let i = 0; i < slabs.length; i += SLAB_BATCH) await Promise.all(slabs.slice(i, i + SLAB_BATCH).map((slab, j) => once(slabKeys[i + j], slab)));
	const written = [keys.manifest(gen, 0), coarseKey, fineKey, ...slabKeys, tableKey];
	const currentUpdated = opts.setCurrent !== false && (await publishGeneration(store, manifest, live));
	return { gen, rev: 0, manifest, keys: written, currentUpdated };
}
