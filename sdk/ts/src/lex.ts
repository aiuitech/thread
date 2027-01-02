import { join } from "./join.js";
/**
 * The lexical side of an index: its segments (`manifest.segments`, each a `THREADIX` container object with a BM25
 * index over a batch of documents and/or their `docs` entries) read on demand through the wasm `SegmentReader`.
 *
 * Every wasm call either succeeds or throws `MissingRanges` naming every blob-absolute range its current round
 * still needs; `LexSegment.run` fetches them from the store (one multi-range request where the store can, else one
 * range per request), feeds them and calls again. The resident parts (container table, `meta`, section headers,
 * the terms and docs directories) are fetched once per segment per isolate; after that a search is two rounds per
 * segment (the query terms' buckets, then their posting lists), run for every segment concurrently, a docs
 * lookup one or two (buckets, then texts) and a key lookup one (the keys' buckets, newest segment first). Scores
 * use corpus-wide statistics (N, average length, per-term df summed over the segments), so the segments together
 * score exactly like one index over all documents.
 */
import type { BlobRange, BlobStore, BlobTrace } from "./store.js";
import { checkRanges } from "./ranges.js";
import { newTrace, nowMs, phaseStat, snapTrace } from "./store.js";
import { envelope, ioOf, Kernels, mergeKernels, phaseSpan, shiftSpans, type TraceEnvelope, type TraceSpan } from "./trace.js";
import type * as W from "./wasm/thread.js";
import { filterMatches } from "./attrs.js";
import { hidesLexical, parseHits, tombForSegment, tombHides, ThreadError, type ResolvedLexConfig, type SegmentRef, type TombState } from "./wire.js";

export interface Range {
	offset: number;
	len: number;
}

/**
 * Compares two keys by their UTF-8 bytes, the order of the key sections and of the `after` cursor in the core. `<`
 * compares UTF-16 code units, which puts a character beyond U+FFFF (a surrogate pair) before U+E000 to U+FFFF.
 */
export function compareKeys(a: string, b: string): number {
	const n = Math.min(a.length, b.length);
	for (let i = 0; i < n; i++) {
		const x = a.charCodeAt(i);
		const y = b.charCodeAt(i);
		if (x === y) continue;
		const xs = x >= 0xd800 && x <= 0xdfff;
		const ys = y >= 0xd800 && y <= 0xdfff;
		return xs === ys ? x - y : xs ? (y > 0xdfff ? 1 : x - y) : x > 0xdfff ? -1 : x - y;
	}
	return a.length - b.length;
}

/** The error the wasm reader throws when bytes are not held yet (`name === "MissingRanges"`). */
export interface MissingRangesError extends Error {
	ranges: Range[];
}

export function isMissingRanges(e: unknown): e is MissingRangesError {
	return e instanceof Error && e.name === "MissingRanges" && Array.isArray((e as MissingRangesError).ranges);
}

/** Segments up to this size are cached whole on a miss (`LexSegmentOptions.fillBytes`). */
export const LEX_FILL_BYTES = 2 * 1024 * 1024;
/** Small segments up to this size are fetched whole on open (one read covers open, lookup, score, docs and keys). */
const WHOLE_SEG_BYTES = 256 * 1024;
/** Initial open prefetch size: covers container header, section table, `meta`, `terms` header and `terms` directory in one read. */
const OPEN_PREFETCH_BYTES = 64 * 1024;
/** Direct-range open prefetch when `fillBytes` is 0 (tests / raw range stores). */
const OPEN_PREFETCH_SMALL = 32 * 1024;
/** `docs` sections up to this size are fetched whole when lazily opened (header, directory, buckets and texts in one read). */
const WHOLE_DOCS_BYTES = 128 * 1024;

/** Ranges closer than this are fetched as one (the core's `PLAN_GAP`). */
export const PLAN_GAP = 4096;

/** Sorts and merges ranges whose gap is at most `maxGap` bytes. */
export function coalesce(ranges: readonly Range[], maxGap = PLAN_GAP): Range[] {
	const sorted = ranges
		.filter((r) => r.len > 0)
		.map((r) => ({ offset: r.offset, len: r.len }))
		.sort((a, b) => a.offset - b.offset);
	const out: Range[] = [];
	for (const r of sorted) {
		const last = out[out.length - 1];
		if (last && r.offset <= last.offset + last.len + maxGap) {
			const end = Math.max(last.offset + last.len, r.offset + r.len);
			last.len = end - last.offset;
		} else out.push(r);
	}
	return out;
}

/** Most rounds of one read over the edges of a segment. */
const EDGE_MAX_ROUNDS = 24;

/**
 * `coalesce` with a wider gap while there are more than `max` ranges: a round of hundreds of small reads waits for
 * the connections, not for the bytes. It stops before the bytes pass twice those asked for (or 4 MB: ids and hashes
 * are small and far apart).
 */
export function coalesceTo(ranges: readonly Range[], max: number): Range[] {
	const total = (rs: readonly Range[]) => rs.reduce((n, r) => n + r.len, 0);
	let out = coalesce(ranges);
	const most = Math.max(2 * total(out), 4 * 1024 * 1024);
	for (let gap = PLAN_GAP * 2; out.length > max; gap *= 2) {
		const wider = coalesce(out, gap);
		if (total(wider) > most) break;
		out = wider;
	}
	return out;
}

/** Subtracts `keep` intervals from `span`, returning the remaining sub-ranges. */
function subtractRanges(span: Range, keep: readonly Range[]): Range[] {
	const merged = coalesce(keep, 0);
	const out: Range[] = [];
	let cur = span.offset;
	const end = span.offset + span.len;
	for (const k of merged) {
		const ks = k.offset;
		const ke = k.offset + k.len;
		if (ke <= cur) continue;
		if (ks >= end) break;
		if (ks > cur) out.push({ offset: cur, len: ks - cur });
		cur = Math.max(cur, ke);
	}
	if (cur < end) out.push({ offset: cur, len: end - cur });
	return out;
}

/** What a lexical call cost (rounds and bytes over every segment). */
export interface LexIo {
	rounds: number;
	ranges: number;
	bytes: number;
}

export interface LexSegmentInfo {
	numDocs: number;
	totalLen: number;
	numTerms: number;
	numPostings: number;
	k1: number;
	b: number;
	lengths: "exact" | "byte" | null;
	bucketTerms: number;
	termsDirectoryBytes: number;
	termsBytes: number;
	postingsBytes: number;
	docs: { n: number; hasText: boolean; bucketDocs: number; directoryBytes: number; textBytes: number; nbytes: number } | null;
	keys: { n: number; bucketKeys: number; directoryBytes: number; nbytes: number } | null;
	/** Its edges, once one of them was read. */
	edges?: { n: number; nodes: number; sources: number; headBytes: number; nbytes: number } | null;
}

export interface LexSegmentOptions {
	/** Transient bytes (buckets, posting lists, texts) a reader may hold before they are evicted (default 8 MB). */
	transientBudget?: number;
	/** Fetch rounds per call before giving up (default 8). */
	maxRounds?: number;
	/**
	 * Segments up to this size are read whole on a cache miss (`fill`) and cached whole; larger ones are read by range
	 * with their size, which a Cache API store serves from cached blocks (`CachedBlobStoreOptions.blockBytes`)
	 * (default `LEX_FILL_BYTES`, 2 MiB).
	 */
	fillBytes?: number;
	/**
	 * Defer loading `postings` header and `docs` / `keys` headers & directories until those sections are actually read
	 * (default false for direct `LexSegment.open` callers; true for `ThreadIndex` searches).
	 */
	lazy?: boolean;
}

interface SegMeta {
	lex?: {
		num_docs?: number;
		total_len?: number;
		terms?: number;
		num_postings?: number;
		k1?: number;
		b?: number;
		lengths?: "exact" | "byte";
		bucket_terms?: number;
		terms_nbytes?: number;
		postings_nbytes?: number;
	};
	docs?: {
		n?: number;
		text?: boolean;
		bucket_docs?: number;
		nbytes?: number;
	};
	keys?: {
		n?: number;
		bucket_keys?: number;
		nbytes?: number;
	};
	edges?: { head_nbytes?: number };
}

/**
 * One segment object under demand paging. `open` fetches the resident parts; `run` executes a wasm call through the
 * `MissingRanges` loop. One per segment key per isolate; wasm objects belong to the instance epoch they were
 * created in (dropped without `free` after a reset).
 */
export class LexSegment {
	readonly reader: W.SegmentReader;
	info: LexSegmentInfo | null = null;
	hasLex = false;
	hasDocs = false;
	hasKeys = false;
	hasEdges = false;
	/** The tokenizer config recorded in the segment's `meta` (JSON) or null. */
	tokenizer: string | null = null;
	readonly transientBudget: number;
	readonly maxRounds: number;
	readonly fillBytes: number;
	private transient: Range[] = [];
	private transientBytes = 0;
	private resident: Range[] = [];
	private sections = new Map<string, Range>();
	private meta: SegMeta | null = null;
	private docsReady = false;
	private keysReady = false;
	private edgesReady = false;

	constructor(
		readonly w: typeof W,
		readonly store: BlobStore,
		readonly ref: SegmentRef,
		readonly epoch: number,
		readonly size: number,
		opts: LexSegmentOptions = {},
	) {
		this.reader = new w.SegmentReader(size);
		this.transientBudget = opts.transientBudget ?? 8 * 1024 * 1024;
		this.maxRounds = opts.maxRounds ?? 8;
		this.fillBytes = opts.fillBytes ?? LEX_FILL_BYTES;
	}

	/** Opens the segment: container table + meta, and the resident headers & directories (1 round lazy, <= 2 eager). */
	static async open(w: typeof W, store: BlobStore, ref: SegmentRef, epoch: number, io: LexIo, trace?: BlobTrace, opts: LexSegmentOptions = {}): Promise<LexSegment> {
		let size = ref.bytes;
		if (!size) {
			const h = await store.head(ref.key);
			if (!h) throw new ThreadError(`missing segment ${ref.key}`, 404);
			size = h.size;
		}
		const seg = new LexSegment(w, store, ref, epoch, size, opts);
		try {
			// Prefetch into transient tracking first; only actual headers + directories are promoted to `resident`,
			// so `trim()` can evict prefetched bodies when `transientBudget` is small (e.g. many small segments).
			const wholeOk = seg.fillBytes > 0 && seg.transientBudget >= size && size <= Math.min(WHOLE_SEG_BYTES, seg.fillBytes);
			const prefetch = wholeOk ? size : Math.min(size, seg.fillBytes > 0 ? OPEN_PREFETCH_BYTES : OPEN_PREFETCH_SMALL);
			await seg.fetch([{ offset: 0, len: prefetch }], io, trace, false);
			const o = (await seg.run(() => seg.reader.open(), io, trace, true, true)) as {
				hasLex: boolean;
				hasDocs: boolean;
				hasKeys: boolean;
				hasEdges: boolean;
				tokenizer: Record<string, unknown> | null;
				meta?: SegMeta;
				headerBytes?: number;
				sections?: { name: string; offset: number; len: number }[];
			};
			seg.hasLex = o.hasLex;
			seg.hasDocs = o.hasDocs;
			seg.hasKeys = o.hasKeys;
			seg.hasEdges = o.hasEdges;
			seg.tokenizer = o.tokenizer ? JSON.stringify(o.tokenizer) : null;
			seg.meta = o.meta ?? null;
			if (o.sections) for (const s of o.sections) seg.sections.set(s.name, { offset: s.offset, len: s.len });
			const keep: Range[] = [{ offset: 0, len: Math.min(size, o.headerBytes ?? 1024) }];

			if (opts.lazy) {
				// Lazy open: read lexical counts directly from the `terms` header (never trusting optional `meta.lex`)
				// and ensure only `terms` header + directory; `postings` header rides in `search()`, `docs`/`keys`
				// open on demand.
				type LexHeaderInfo = {
					numDocs: number;
					totalLen: number;
					numTerms: number;
					numPostings: number;
					k1: number;
					b: number;
					lengths: "exact" | "byte" | null;
					bucketTerms: number;
					termsDirectoryBytes: number;
					termsBytes: number;
					postingsBytes: number;
					termsDirRanges: Range[];
				};
				let li: LexHeaderInfo | null = null;
				if (seg.hasLex) {
					const tSec = seg.sections.get("terms");
					if (tSec) {
						const h = { offset: tSec.offset, len: Math.min(96, tSec.len) };
						keep.push(h);
						await seg.fetch([h], io, trace, true);
					}
					li = (await seg.run(() => seg.reader.lex_info(), io, trace, true, true)) as LexHeaderInfo;
					for (const d of li.termsDirRanges) keep.push(d);
					if (li.termsDirRanges.length) await seg.fetch(li.termsDirRanges, io, trace, true);
				}
				const md = seg.meta?.docs;
				const mk = seg.meta?.keys;
				seg.info = {
					numDocs: li?.numDocs ?? 0,
					totalLen: li?.totalLen ?? 0,
					numTerms: li?.numTerms ?? 0,
					numPostings: li?.numPostings ?? 0,
					k1: li?.k1 ?? 0,
					b: li?.b ?? 0,
					lengths: li?.lengths ?? null,
					bucketTerms: li?.bucketTerms ?? 0,
					termsDirectoryBytes: li?.termsDirectoryBytes ?? 0,
					termsBytes: li?.termsBytes ?? 0,
					postingsBytes: li?.postingsBytes ?? 0,
					docs: seg.hasDocs && md && typeof md.n === "number" ? { n: md.n, hasText: Boolean(md.text), bucketDocs: md.bucket_docs ?? 128, directoryBytes: 0, textBytes: 0, nbytes: md.nbytes ?? seg.sections.get("docs")?.len ?? 0 } : null,
					keys: seg.hasKeys && mk && typeof mk.n === "number" ? { n: mk.n, bucketKeys: mk.bucket_keys ?? 128, directoryBytes: 0, nbytes: mk.nbytes ?? seg.sections.get("keys")?.len ?? 0 } : null,
				};
				seg.docsReady = !seg.hasDocs;
				seg.keysReady = !seg.hasKeys;
			} else {
				// Eager open: combine section headers with exact `docs` directory (known from `meta.docs`) and
				// any remaining `terms` directory into one round when possible.
				const extra = (seg.reader.plan_headers() as Range[]).slice();
				const dRange = seg.docsHeaderDirRange(false);
				if (dRange) extra.push(dRange);
				for (const r of extra) keep.push(r);
				await seg.fetch(extra, io, trace, true);
				seg.info = (await seg.run(() => seg.reader.info(), io, trace, true, true)) as LexSegmentInfo;
				const dirs = (await seg.run(() => seg.reader.plan_directories(), io, trace, true, true)) as Range[];
				for (const r of dirs) keep.push(r);
				await seg.fetch(dirs, io, trace, true);
				seg.docsReady = true;
				seg.keysReady = true;
			}
			// Keep only headers and directories resident; evict the rest of any prefetched bytes if over budget.
			const nextTransient: Range[] = [];
			let nextBytes = 0;
			for (const t of seg.transient) {
				for (const rem of subtractRanges(t, keep)) {
					nextTransient.push(rem);
					nextBytes += rem.len;
				}
			}
			seg.transient = nextTransient;
			seg.transientBytes = nextBytes;
			for (const k of keep) seg.resident.push(k);
			seg.trim();
			return seg;
		} catch (e) {
			seg.free();
			throw e;
		}
	}

	/** Exact byte range of `docs` header + directory from `meta.docs` (or the whole `docs` section when small). */
	private docsHeaderDirRange(allowWhole: boolean): Range | null {
		const sec = this.sections.get("docs");
		if (!sec || !sec.len) return null;
		if (allowWhole && this.fillBytes > 0 && sec.len <= WHOLE_DOCS_BYTES) return { offset: sec.offset, len: sec.len };
		const md = this.meta?.docs;
		if (md && typeof md.n === "number" && typeof md.bucket_docs === "number" && md.bucket_docs > 0) {
			const buckets = Math.ceil(md.n / md.bucket_docs);
			return { offset: sec.offset, len: Math.min(sec.len, 64 + 16 * buckets) };
		}
		return { offset: sec.offset, len: Math.min(sec.len, 64) };
	}

	/** Lazily fetches `docs` header + directory (+ initial buckets when `fillBytes > 0`) in one read (no-op once loaded). */
	async ensureDocs(io: LexIo, trace?: BlobTrace, signal?: { aborted: boolean }): Promise<void> {
		if (this.docsReady || !this.hasDocs || signal?.aborted) return;
		const sec = this.sections.get("docs");
		const r = this.docsHeaderDirRange(false);
		if (sec && r) {
			// Prefetch up to WHOLE_DOCS_BYTES (128 KiB) starting at `docs` offset so header, directory and
			// initial buckets arrive in one round trip; bytes past header+dir are tracked as transient.
			// Pending reads stay scoped to the calling request so an abandoned speculative read cannot hang later callers.
			const prefetchLen = this.fillBytes > 0 && this.transientBudget > 0 ? Math.min(sec.len, Math.max(r.len, WHOLE_DOCS_BYTES)) : r.len;
			if (prefetchLen > r.len) {
				await this.fetch([{ offset: r.offset, len: prefetchLen }], io, trace, true, r.offset + r.len, signal);
			} else {
				await this.fetch([r], io, trace, true, undefined, signal);
			}
			if (signal?.aborted) return;
			if (this.info) {
				this.info.docs = (await this.run(() => this.reader.docs_info(), io, trace, true, false, signal)) as LexSegmentInfo["docs"];
			}
		}
		if (!signal?.aborted) this.docsReady = true;
	}

	/** Lazily fetches `keys` header + directory (no-op once loaded). */
	async ensureKeys(io: LexIo, trace?: BlobTrace, signal?: { aborted: boolean }): Promise<void> {
		if (this.keysReady || !this.hasKeys || signal?.aborted) return;
		const sec = this.sections.get("keys");
		if (sec && sec.len) {
			const prefetch = Math.min(sec.len, this.fillBytes > 0 && this.transientBudget > 0 ? OPEN_PREFETCH_BYTES : OPEN_PREFETCH_SMALL);
			const resEnd = sec.offset + Math.min(sec.len, 64);
			await this.fetch([{ offset: sec.offset, len: prefetch }], io, trace, true, resEnd, signal);
			if (signal?.aborted) return;
			if (this.info) {
				this.info.keys = (await this.run(() => this.reader.keys_info(), io, trace, true, false, signal)) as LexSegmentInfo["keys"];
			}
		}
		if (!signal?.aborted) this.keysReady = true;
	}

	/** Lazily fetches the head of `edges`: its header, types and directory, in one read (no-op once loaded). */
	async ensureEdges(io: LexIo, trace?: BlobTrace): Promise<void> {
		if (this.edgesReady || !this.hasEdges) return;
		const sec = this.sections.get("edges")!;
		await this.fetch([{ offset: sec.offset, len: Math.min(sec.len, this.meta?.edges?.head_nbytes ?? OPEN_PREFETCH_BYTES) }], io, trace, true);
		const info = (await this.run(() => this.reader.edges_info(), io, trace, true)) as LexSegmentInfo["edges"];
		if (this.info) this.info.edges = info;
		this.edgesReady = true;
	}

	get stats(): { numDocs: number; totalLen: number } {
		return { numDocs: this.info?.numDocs ?? 0, totalLen: this.info?.totalLen ?? 0 };
	}

	/** Fetches `ranges` (coalesced) and feeds them; `resident` ranges (up to optional `residentEnd`) are never evicted. */
	private async fetch(ranges: Range[], io: LexIo, trace: BlobTrace | undefined, resident: boolean, residentEnd?: number, signal?: { aborted: boolean }): Promise<void> {
		if (signal?.aborted) return;
		const wanted = coalesce(ranges).filter((r) => r.offset < this.size).map((r) => ({ offset: r.offset, len: Math.min(r.len, this.size - r.offset) }));
		const missing = this.reader.missing(new Float64Array(wanted.flatMap((r) => [r.offset, r.len]))) as Range[];
		if (missing.length === 0) return;
		const track = (m: Range) => {
			if (!resident) {
				this.transient.push(m);
				this.transientBytes += m.len;
			} else if (residentEnd !== undefined && m.offset + m.len > residentEnd) {
				const resLen = Math.max(0, residentEnd - m.offset);
				if (resLen > 0) this.resident.push({ offset: m.offset, len: resLen });
				const tOff = m.offset + resLen;
				const tLen = m.len - resLen;
				if (tLen > 0) {
					this.transient.push({ offset: tOff, len: tLen });
					this.transientBytes += tLen;
				}
			} else {
				this.resident.push(m);
			}
		};
		const blobRanges: BlobRange[] = missing.map((r) => ({ offset: r.offset, length: r.len }));
		// A small segment is cached whole on its first miss; a larger one is read by range with its size, so a cache
		// with blocks serves it from them (a block miss reads and caches that block only, never the whole segment).
		const opts = { trace, fill: this.size <= this.fillBytes, size: this.size };
		let parts: Uint8Array[] | null = null;
		if (blobRanges.length > 1 && this.store.getRanges) parts = await this.store.getRanges(this.ref.key, blobRanges, opts);
		if (!parts) {
			parts = await join(
				blobRanges.map(async (r) => {
					const b = await this.store.get(this.ref.key, r, opts);
					if (!b) throw new ThreadError(`missing segment ${this.ref.key}`, 404);
					return b;
				}),
			);
		}
		if (signal?.aborted) return;
		checkRanges(this.ref.key, blobRanges, parts);
		for (let i = 0; i < missing.length; i++) {
			this.reader.feed(missing[i].offset, parts[i]);
			io.bytes += parts[i].byteLength;
			track(missing[i]);
		}
		io.ranges += missing.length;
		io.rounds += 1;
	}

	/**
	 * Calls `fn` until it stops throwing `MissingRanges`, fetching what it asks for. `maxRanges`: a read over the
	 * edges, in about that many reads a round (`coalesceTo`) and in more rounds (a page of a long list can have to pass
	 * many hidden edges).
	 */
	async run<T>(fn: () => T, io: LexIo, trace?: BlobTrace, resident = false, skipTrim = false, signal?: { aborted: boolean }, maxRanges?: number): Promise<T> {
		const most = maxRanges ? EDGE_MAX_ROUNDS : this.maxRounds;
		for (let round = 0; ; round++) {
			if (signal?.aborted) throw new ThreadError("aborted");
			try {
				const v = fn();
				if (!skipTrim) this.trim();
				return v;
			} catch (e) {
				if (!isMissingRanges(e)) throw e;
				if (round >= most) throw new ThreadError(`${this.ref.key}: still missing ${e.ranges.length} range(s) after ${most} rounds`);
				await this.fetch(maxRanges ? coalesceTo(e.ranges, maxRanges) : e.ranges, io, trace, resident, undefined, signal);
			}
		}
	}

	/** Evicts the transient bytes once they exceed the budget (the resident parts stay). */
	trim(budget = this.transientBudget): void {
		if (this.transientBytes <= budget || !this.transient.length) return;
		const flat = new Float64Array(this.transient.flatMap((r) => [r.offset, r.len]));
		this.reader.evict_ranges(flat);
		this.transient = [];
		this.transientBytes = 0;
		// Re-feed nothing: resident ranges were never in the transient list, but a coalesced transient fetch may
		// have overlapped one (same object, adjacent sections); the next call simply re-fetches that sliver.
	}

	/** Bytes held in wasm memory for this segment. */
	heldBytes(): number {
		return this.reader.held_bytes();
	}

	free(): void {
		try {
			this.reader.free();
		} catch {
			/* poisoned instance */
		}
	}
}

const SEG_HINTS = new WeakMap<LexSearchResult, Map<number, number>>();
/** Internal segment hints for lexical hits (used by `ThreadIndex.search` to skip older segments during `docs`). */
export const segHintOf = (res: LexSearchResult | undefined): Map<number, number> | undefined => (res ? SEG_HINTS.get(res) : undefined);

/** One result of a lexical search. */
export interface LexHit {
	id: number;
	/** BM25 score (float32), corpus-wide statistics. */
	score: number;
}

export interface LexSearchOptions {
	trace?: BlobTrace;
	/** Also return the query's tokens and how many segments had each. */
	explain?: boolean;
	/**
	 * A compiled attribute filter (`compileFilter`): the BM25 list is taken deeper than `k`, each candidate's
	 * attrs word is resolved through the `docs` store and non-matching hits are dropped, deepening until `k` match
	 * or the lists are exhausted (at most `maxDepth`).
	 */
	filter?: Uint32Array;
	/** First depth of a filtered search (default `max(4 k, 32)`) and the deepest it goes (default 1 << 16). */
	filterDepth?: number;
	maxDepth?: number;
	/**
	 * Only these document ids may be returned: a must-clause ("the text matches, and the document is one of these").
	 * Scored inside each segment's scan, so the top `k` is exactly the top `k` of the set, however many other
	 * documents score higher. An empty list returns nothing.
	 */
	ids?: readonly number[];
}

/** Ids as the wasm takes an id set: `u32` LE, sorted, unique. */
const idSetBytes = (ids: readonly number[]): Uint8Array => {
	const sorted = Uint32Array.from(new Set(ids.filter((i) => Number.isInteger(i) && i >= 0 && i <= 0xffffffff))).sort();
	return new Uint8Array(sorted.buffer, sorted.byteOffset, sorted.byteLength);
};

export interface LexSearchResult {
	hits: LexHit[];
	/** The query's tokens (after the index's tokenizer). */
	tokens: string[];
	/** Tokens found in at least one segment. */
	found: number;
	stats: {
		segments: number;
		/** Corpus-wide counts used for scoring. */
		numDocs: number;
		totalLen: number;
		/** Per distinct token: its corpus-wide df. */
		df: Record<string, number>;
		io: LexIo;
		ms: number;
		/** With a filter: the list depth used and the candidates the filter dropped. */
		depth?: number;
		filterDropped?: number;
		/**
		 * The search's trace envelope (docs/observability.md): `lookup` (term lookups in every segment) and `score`
		 * (BM25 over the postings) spans, one `pass` + `attrs` pair per depth of a filtered search. Kernel `calls`
		 * count attempts: a reader that needs pages it does not hold yet is run again after they are fetched.
		 */
		trace: TraceEnvelope;
	};
}

/** One page of a key listing. */
export interface KeyPage {
	/** `{key, id}` in key order. */
	entries: { key: string; id: number }[];
	/** Whether more keys with the prefix may follow: continue with `after: next`. */
	more: boolean;
	/** The cursor for the next page (the last key examined; set when `more`). */
	next?: string;
}

export interface ListKeysOptions {
	/** Keys starting with this (default: every key). */
	prefix?: string;
	/** Only keys after this one (the last key of the previous page). */
	after?: string;
	/** Page size (default 100, at most 10,000). */
	limit?: number;
}

export const MAX_LIST_KEYS = 10_000;

/** A resolved document. */
export interface DocRecord {
	id: number;
	meta: string;
	/** The document's attribute word (0 when none was stored). */
	attrs: number;
	/** The text, when stored and requested. */
	text?: string;
}

/**
 * For each segment: whether its write hid the older copies of every document in it. An id that is live in an older
 * segment is then not in this one. The writer says so (`replaces`): the length of its tombstone set does not, because
 * a `replace: false` upsert of chunks has a set too, of the chunks that it drops. False for a merged segment, and for
 * one of a writer that does not say.
 */
const replacesOlder = (segments: readonly { ref: SegmentRef }[], tomb: TombState | null): boolean[] => {
	const revs = new Set(tomb?.sets.filter(hidesLexical).map((s) => s.rev));
	return segments.map(({ ref }) => ref.replaces === true && revs.has(ref.addedRev));
};

/**
 * The lexical index of one revision: its segments, tokenizer and tombstones. Built by `ThreadIndex` per revision;
 * segment handles are shared across revisions by key.
 */
export class LexIndex {
	readonly tokenizer: W.LexTokenizer;
	/** `replacesOlder` of the segments. */
	private readonly replaces: boolean[];
	constructor(
		readonly w: typeof W,
		readonly config: ResolvedLexConfig,
		/** Oldest first (a compaction's base first). */
		readonly segments: { ref: SegmentRef; seg: LexSegment }[],
		readonly tomb: TombState | null,
	) {
		this.tokenizer = new w.LexTokenizer(JSON.stringify(config.tokenizer ?? {}));
		this.replaces = replacesOlder(segments, tomb);
	}

	get hasLex(): boolean {
		return this.segments.some((s) => s.seg.hasLex);
	}
	get hasDocs(): boolean {
		return this.segments.some((s) => s.seg.hasDocs);
	}
	get hasKeys(): boolean {
		return this.segments.some((s) => s.seg.hasKeys);
	}
	get hasEdges(): boolean {
		return this.segments.some((s) => s.seg.hasEdges);
	}

	/** Corpus-wide statistics over the lexical segments. */
	stats(): { numDocs: number; totalLen: number } {
		let numDocs = 0;
		let totalLen = 0;
		for (const { seg } of this.segments) {
			if (!seg.hasLex) continue;
			numDocs += seg.stats.numDocs;
			totalLen += seg.stats.totalLen;
		}
		return { numDocs, totalLen };
	}

	tokenize(text: string): string[] {
		return this.tokenizer.tokenize(text);
	}

	/**
	 * BM25 top `k` over every segment: tokenize, look the distinct tokens up in every lexical segment (one round
	 * each, concurrently), sum their df, score every segment with the corpus-wide statistics (one round each),
	 * merge. Tombstoned ids never take a slot.
	 */
	async search(text: string, k: number, opts: LexSearchOptions = {}): Promise<LexSearchResult> {
		if (!opts.filter?.length) return this.searchUnfiltered(text, k, opts);
		// A filtered search: take the list deeper, resolve the candidates' attrs through `docs`, keep the matches.
		const t0 = Date.now();
		const tt0 = nowMs();
		const trace = opts.trace ?? newTrace();
		opts = { ...opts, trace };
		const spans: TraceSpan[] = [];
		const passKernels: TraceEnvelope["kernels"][] = [];
		const filter = opts.filter!;
		const attrsOf = new Map<number, number>();
		let depth = Math.max(opts.filterDepth ?? Math.max(4 * k, 32), k);
		const maxDepth = Math.max(opts.maxDepth ?? 1 << 16, depth);
		let dropped = 0;
		let rounds = 0;
		let ranges = 0;
		for (;;) {
			const tPass = nowMs() - tt0;
			const raw = await this.searchUnfiltered(text, depth, opts);
			const pt = raw.stats.trace;
			spans.push({ name: "pass", start: tPass, ms: pt.ms, io: pt.io, children: shiftSpans(pt.spans, tPass) });
			passKernels.push(pt.kernels);
			const unknown = raw.hits.filter((h) => !attrsOf.has(h.id)).map((h) => h.id);
			if (unknown.length) {
				const tA = nowMs();
				const trA = snapTrace(trace);
				const found = await this.attrs(unknown, trace, raw.stats.io, segHintOf(raw));
				for (const id of unknown) attrsOf.set(id, found.get(id) ?? 0);
				spans.push(phaseSpan("attrs", tA - tt0, phaseStat(nowMs() - tA, trace, trA)));
			}
			rounds += raw.stats.io.rounds;
			ranges += raw.stats.io.ranges;
			const hits = raw.hits.filter((h) => filterMatches(filter, attrsOf.get(h.id)!));
			dropped = raw.hits.length - hits.length;
			if (hits.length >= k || raw.hits.length < depth || depth >= maxDepth) {
				const out = hits.slice(0, k);
				const env = envelope({
					op: "lexical",
					t0: tt0,
					at: t0,
					attrs: { ...pt.attrs, filtered: true },
					io: ioOf(trace),
					spans,
					counters: { ...pt.counters, hits: out.length, rounds, ranges, depth, filterDropped: dropped, passes: passKernels.length },
					kernels: mergeKernels(...passKernels),
				});
				const res: LexSearchResult = { ...raw, hits: out, stats: { ...raw.stats, depth, filterDropped: dropped, ms: Date.now() - t0, trace: env } };
				const rawHint = SEG_HINTS.get(raw);
				if (rawHint?.size && out.length) {
					const filteredHint = new Map<number, number>();
					for (const h of out) {
						const idx = rawHint.get(h.id);
						if (idx !== undefined) filteredHint.set(h.id, idx);
					}
					if (filteredHint.size) SEG_HINTS.set(res, filteredHint);
				}
				return res;
			}
			depth = Math.min(maxDepth, depth * 4);
		}
	}

	/**
	 * The attrs words of `ids` through the `docs` sections (newest live copy); ids without an entry are absent.
	 * `segHint`: the segment of a live copy of an id (it saves reads and does not change the result).
	 */
	async attrs(ids: readonly number[], trace?: BlobTrace, io?: LexIo, segHint?: ReadonlyMap<number, number>): Promise<Map<number, number>> {
		const out = new Map<number, number>();
		const r = await this.docs(ids, { trace, segHint, newest: true });
		if (io) {
			io.rounds += r.io.rounds;
			io.ranges += r.io.ranges;
			io.bytes += r.io.bytes;
		}
		for (const [id, d] of r.docs) out.set(id, d.attrs);
		return out;
	}

	private async searchUnfiltered(text: string, k: number, opts: LexSearchOptions = {}): Promise<LexSearchResult> {
		const t0 = Date.now();
		const tt0 = nowMs();
		const trace = opts.trace ?? newTrace();
		const kern = new Kernels();
		const spans: TraceSpan[] = [];
		const io: LexIo = { rounds: 0, ranges: 0, bytes: 0 };
		const tokens = kern.time("tokenize", () => this.tokenize(text));
		const weights = new Map<string, number>();
		for (const t of tokens) weights.set(t, (weights.get(t) ?? 0) + 1);
		const distinct = [...weights.keys()];
		const lexSegs = this.segments.filter((s) => s.seg.hasLex);
		const { numDocs, totalLen } = this.stats();
		const traced = (hits: LexHit[], found: number): TraceEnvelope =>
			envelope({
				op: "lexical",
				t0: tt0,
				at: t0,
				attrs: { topK: k, filtered: false },
				io: ioOf(trace),
				spans,
				counters: { hits: hits.length, segments: lexSegs.length, numDocs, tokens: tokens.length, distinct: distinct.length, found, rounds: io.rounds, ranges: io.ranges },
				kernels: kern.done(),
			});
		const empty = (df: Record<string, number> = {}): LexSearchResult => ({ hits: [], tokens, found: 0, stats: { segments: lexSegs.length, numDocs, totalLen, df, io, ms: Date.now() - t0, trace: traced([], 0) } });
		if (!distinct.length || !lexSegs.length || k < 1) return empty();
		// A must-clause with no ids allows nothing; with ids, the scan keeps to them (`LexSearchOptions.ids`).
		if (opts.ids && opts.ids.length === 0) return empty();
		const allow = opts.ids ? idSetBytes(opts.ids) : new Uint8Array(0);
		const tL = nowMs();
		const trL = snapTrace(trace);
		const infos = await join(lexSegs.map(({ seg }) => seg.run(() => kern.time("bm25Lookup", () => seg.reader.lookup(distinct)), io, trace)));
		spans.push(phaseSpan("lookup", tL - tt0, phaseStat(nowMs() - tL, trace, trL)));
		const dfs = new Float64Array(distinct.length);
		for (const inf of infos) for (let i = 0; i < distinct.length; i++) if (inf[3 * i] >= 0) dfs[i] += inf[3 * i];
		const dfRecord: Record<string, number> = {};
		distinct.forEach((t, i) => (dfRecord[t] = dfs[i]));
		const found = distinct.filter((_, i) => dfs[i] > 0).length;
		if (!found) return empty(dfRecord);
		const w = Float32Array.from(distinct, (t) => weights.get(t)!);
		const tS = nowMs();
		const trS = snapTrace(trace);
		const packed = await join(
			lexSegs.map(({ ref, seg }, i) => {
				const inf = infos[i];
				if (!inf.some((v, j) => j % 3 === 0 && v >= 0)) return Promise.resolve(null);
				const tomb = this.tomb ? tombForSegment(this.tomb, ref.addedRev) : new Uint8Array(0);
				return seg.run(() => kern.time("bm25Score", () => seg.reader.search(inf, dfs, w, numDocs, totalLen, this.config.k1, this.config.b, k, tomb, allow)), io, trace);
			}),
		);
		spans.push(phaseSpan("score", tS - tt0, phaseStat(nowMs() - tS, trace, trS)));
		const best = new Map<number, { score: number; segIdx: number }>();
		for (let i = 0; i < packed.length; i++) {
			const p = packed[i];
			if (!p) continue;
			const segIdx = this.segments.indexOf(lexSegs[i]);
			for (const h of parseHits(p)) {
				const prev = best.get(h.id);
				if (!prev || h.score > prev.score || (h.score === prev.score && segIdx > prev.segIdx)) best.set(h.id, { score: h.score, segIdx });
			}
		}
		const sorted = [...best].sort((a, b) => b[1].score - a[1].score || a[0] - b[0]).slice(0, k);
		const hits = sorted.map(([id, v]) => ({ id, score: v.score }));
		const segHint = new Map<number, number>();
		for (const [id, v] of sorted) if (v.segIdx >= 0 && this.segments[v.segIdx].seg.hasDocs) segHint.set(id, v.segIdx);
		const res: LexSearchResult = { hits, tokens, found, stats: { segments: lexSegs.length, numDocs, totalLen, df: dfRecord, io, ms: Date.now() - t0, trace: traced(hits, found) } };
		if (segHint.size) SEG_HINTS.set(res, segHint);
		return res;
	}

	/**
	 * Resolves ids through the `docs` sections, newest segment first (the live copy of a replaced id is the newest
	 * one not hidden by a later tombstone set). Runs candidate segments concurrently while preserving newest-wins
	 * semantics. Ids with no live entry are absent from the result. A `segHint` names the segment to read for an id;
	 * with `newest`, the newer segments that can hold another live copy are read too, and the newest copy wins.
	 */
	async docs(ids: readonly number[], opts: { text?: boolean; drain?: boolean; trace?: BlobTrace; segHint?: ReadonlyMap<number, number>; newest?: boolean } = {}): Promise<{ docs: Map<number, DocRecord>; io: LexIo }> {
		const io: LexIo = { rounds: 0, ranges: 0, bytes: 0 };
		const out = new Map<number, DocRecord>();
		const unique = [...new Set(ids)];
		if (!unique.length) return { docs: out, io };
		const hint = opts.segHint;
		const withText = opts.text ?? false;
		const querySeg = async (i: number, want: number[], signal: { aborted: boolean }) => {
			const { seg } = this.segments[i];
			const segIo: LexIo = { rounds: 0, ranges: 0, bytes: 0 };
			await seg.ensureDocs(segIo, opts.trace, signal);
			if (signal.aborted) return { want, got: [], segIo };
			const got = (await seg.run(() => seg.reader.docs_get(Uint32Array.from(want), withText), segIo, opts.trace, false, false, signal)) as ({ id: number; meta: string; text: string | null; attrs: number } | null)[];
			return { want, got, segIo };
		};
		const runPass = async (reqs: { want: number[]; signal: { aborted: boolean }; p: Promise<{ want: number[]; got: ({ id: number; meta: string; text: string | null; attrs: number } | null)[]; segIo: LexIo }> }[]) => {
			if (!reqs.length) return;
			// All candidate segment reads are already in flight in parallel. Suppress unhandled rejections from older
			// segments in case newer segments resolve every id (or fail first) and we cancel & stop early.
			for (const req of reqs) req.p.catch(() => {});
			try {
				// Await newest-first so a definitive result or error from a newer segment returns immediately without
				// waiting for pending or failed reads on older segments.
				for (let k = reqs.length - 1; k >= 0; k--) {
					const req = reqs[k];
					if (!req.want.some((id) => !out.has(id))) {
						req.signal.aborted = true;
						continue;
					}
					const r = await req.p;
					io.rounds += r.segIo.rounds;
					io.ranges += r.segIo.ranges;
					io.bytes += r.segIo.bytes;
					for (let j = 0; j < r.got.length; j++) {
						const g = r.got[j];
						const id = r.want[j];
						if (!g || out.has(id)) continue;
						out.set(id, { id, meta: g.meta, attrs: g.attrs, ...(g.text !== null && withText ? { text: g.text } : {}) });
					}
				}
			} finally {
				for (const req of reqs) req.signal.aborted = true;
				if (opts.drain) await Promise.allSettled(reqs.map((req) => req.p));
			}
		};
		// Query candidate segments concurrently. When a lexical segHint identifies the live segment holding an id
		// (with `hasDocs`), query that segment directly so multi-segment indexes avoid reading `docs` from every
		// newer segment that does not hold the id. Fall back to the other live segments if a hinted id is missing: the
		// newer ones, and with `newest` the older ones too.
		const primary: { want: number[]; signal: { aborted: boolean }; p: Promise<{ want: number[]; got: ({ id: number; meta: string; text: string | null; attrs: number } | null)[]; segIo: LexIo }> }[] = [];
		for (let i = 0; i < this.segments.length; i++) {
			const { ref, seg } = this.segments[i];
			if (!seg.hasDocs) continue;
			const want = unique.filter((id) => {
				const hinted = hint?.get(id);
				if (hinted !== undefined && (!opts.newest || i <= hinted || this.replaces[i])) return i === hinted;
				return !tombHides(this.tomb, id, ref.addedRev);
			});
			if (want.length) {
				const signal = { aborted: false };
				primary.push({ want, signal, p: querySeg(i, want, signal) });
			}
		}
		await runPass(primary);
		if (hint?.size) {
			const missed = unique.filter((id) => !out.has(id) && hint.has(id));
			if (missed.length) {
				const fallback: typeof primary = [];
				for (let i = 0; i < this.segments.length; i++) {
					const { ref, seg } = this.segments[i];
					if (!seg.hasDocs) continue;
					const want = missed.filter((id) => (opts.newest || i > hint.get(id)!) && !tombHides(this.tomb, id, ref.addedRev));
					if (want.length) {
						const signal = { aborted: false };
						fallback.push({ want, signal, p: querySeg(i, want, signal) });
					}
				}
				await runPass(fallback);
			}
		}
		return { docs: out, io };
	}

	/**
	 * Resolves string keys to ids through the `keys` sections, newest segment first (a key's live entry is the
	 * newest one whose id a later tombstone set does not hide). Runs candidate segments concurrently. With `before`,
	 * only the oldest `before` segments answer: what the keys resolve to when no newer segment has them.
	 */
	async resolveKeys(keys: readonly string[], opts: { trace?: BlobTrace; hints?: Map<number, number>; before?: number } = {}): Promise<{ ids: Map<string, number>; io: LexIo }> {
		const io: LexIo = { rounds: 0, ranges: 0, bytes: 0 };
		const out = new Map<string, number>();
		const unique = [...new Set(keys)];
		if (!unique.length) return { ids: out, io };
		const reqs: { ref: SegmentRef; signal: { aborted: boolean }; p: Promise<{ got: Float64Array; segIo: LexIo }> }[] = [];
		for (const { ref, seg } of this.segments.slice(0, opts.before)) {
			if (!seg.hasKeys) continue;
			const signal = { aborted: false };
			reqs.push({
				ref,
				signal,
				p: (async () => {
					const segIo: LexIo = { rounds: 0, ranges: 0, bytes: 0 };
					await seg.ensureKeys(segIo, opts.trace, signal);
					if (signal.aborted) return { got: new Float64Array(0), segIo };
					const got = (await seg.run(() => seg.reader.keys_get(unique), segIo, opts.trace, false, false, signal)) as Float64Array;
					return { got, segIo };
				})(),
			});
		}
		for (const req of reqs) req.p.catch(() => {});
		const decided = new Set<string>();
		// Await newest-first while all reads run in parallel: stop as soon as every key is decided, and cancel older
		// reads so they never feed a closed reader or mutate returned io counters.
		try {
			for (let i = reqs.length - 1; i >= 0; i--) {
				if (decided.size === unique.length) {
					reqs[i].signal.aborted = true;
					continue;
				}
				const { got, segIo } = await reqs[i].p;
				io.rounds += segIo.rounds;
				io.ranges += segIo.ranges;
				io.bytes += segIo.bytes;
				const ref = reqs[i].ref;
				for (let j = 0; j < unique.length; j++) {
					const key = unique[j];
					if (decided.has(key)) continue;
					const id = got[j];
					if (id < 0) continue;
					// The newest copy decides: a hidden one means the key was deleted (or its id replaced under another key).
					decided.add(key);
					if (!tombHides(this.tomb, id, ref.addedRev)) {
						out.set(key, id);
						opts.hints?.set(id, this.segments.findIndex((s) => s.ref === ref));
					}
				}
			}
		} finally {
			for (const req of reqs) req.signal.aborted = true;
		}
		return { ids: out, io };
	}

	/**
	 * Keys with a prefix, in key order (UTF-8 bytes), over every segment (the newest copy of a key decides whether it
	 * is live), paged with `after` / `more`.
	 */
	async listKeys(opts: ListKeysOptions & { trace?: BlobTrace; hints?: Map<number, number> } = {}): Promise<KeyPage & { io: LexIo }> {
		const io: LexIo = { rounds: 0, ranges: 0, bytes: 0 };
		const prefix = opts.prefix ?? "";
		const limit = Math.min(MAX_LIST_KEYS, Math.max(0, Math.floor(opts.limit ?? 100)));
		const after = opts.after;
		const segs = this.segments.filter((s) => s.seg.hasKeys);
		if (!limit || !segs.length) return { entries: [], more: false, io };
		const pages = await join(
			segs.map(async ({ seg }) => {
				await seg.ensureKeys(io, opts.trace);
				return seg.run(() => seg.reader.keys_list(prefix, after, limit), io, opts.trace) as Promise<{ entries: [string, number][]; more: boolean }>;
			}),
		);
		// Newest segment first: the first copy of a key decides whether it is live. A segment page that stops early
		// bounds what is known: keys past its last entry may have a newer copy there, so the merged page stops at the
		// smallest such cursor and the caller continues from it.
		const decided = new Set<string>();
		const live = new Map<string, number>();
		let cursor: string | null = null;
		for (let i = segs.length - 1; i >= 0; i--) {
			const page = pages[i];
			if (page.more && page.entries.length) {
				const last = page.entries[page.entries.length - 1][0];
				if (cursor === null || compareKeys(last, cursor) < 0) cursor = last;
			}
			for (const [key, id] of page.entries) {
				if (decided.has(key)) continue;
				decided.add(key);
				if (!tombHides(this.tomb, id, segs[i].ref.addedRev)) {
					live.set(key, id);
					opts.hints?.set(id, this.segments.indexOf(segs[i]));
				}
			}
		}
		let entries = [...live].map(([key, id]) => ({ key, id })).sort((a, b) => compareKeys(a.key, b.key));
		let more = false;
		let next: string | undefined;
		if (cursor !== null) {
			entries = entries.filter((e) => compareKeys(e.key, cursor!) <= 0);
			more = true;
			next = cursor;
		}
		if (entries.length > limit) {
			entries.length = limit;
			more = true;
			next = entries[limit - 1].key;
		}
		return { entries, more, ...(more ? { next } : {}), io };
	}

	free(): void {
		try {
			this.tokenizer.free();
		} catch {
			/* poisoned instance */
		}
	}
}
