/**
 * Edges: typed links from the documents of an index to other nodes, readable from both ends (docs/edges.md). A node
 * is a string: the key of a document here or elsewhere, or any other name. Every segment has its own `edges` section
 * (`upsert({ edges })`), and an edge is hidden with the document it starts from. A read asks every segment side by
 * side and joins the answers, so the number of segments does not change a result.
 */
import { join } from "./join.js";
import { compareKeys, type LexIndex, type LexIo, type LexSegment } from "./lex.js";
import { safeFree } from "./query.js";
import type { ThreadIndex } from "./index.js";
import type { BlobTrace } from "./store.js";
import type { TraceEnvelope } from "./trace.js";
import type * as W from "./wasm/thread.js";
import { ThreadError, tombForEdges } from "./wire.js";

/** An edge of a document, as it is written (`upsert({ edges })`). Unique by (document, type, target). */
export interface Edge {
	/** What the edge says (`"cites"`, `"part-of"`): a small vocabulary, at most 128 bytes each. */
	type: string;
	/** The node it points to: the key of a document of this index or of another one, or any other string. */
	target: string;
	/** A short string that comes back with the edge (where it was found, who said it); at most 1,024 bytes. */
	meta?: string;
}

/** Most edges of one document. */
export const MAX_EDGES = 4096;
/** Most edges of one upsert. */
export const MAX_UPSERT_EDGES = 100_000;
export const MAX_EDGE_TYPE_BYTES = 128;
export const MAX_EDGE_META_BYTES = 1024;
/** Most keys of one `neighbors`, `edgeCounts` or `traverse`. */
export const MAX_EDGE_KEYS = 10_000;
/** Most steps of a `traverse`. */
export const MAX_TRAVERSE_STEPS = 8;
/** About how many reads one round of a traversal makes for a segment (`coalesceTo`). */
const ROUND_READS = 64;

/** `"out"`: the edges that start at a node. `"in"`: those that point to it. */
export type EdgeDirection = "out" | "in";

export interface NeighborsOptions {
	/** Default `"out"`. */
	direction?: EdgeDirection;
	/** Only edges of these types (default: every type). */
	types?: readonly string[];
	/** Most edges for each key (default 100, at most 10,000). */
	limit?: number;
	/** With one key: only edges after this one (`next` of the page before). */
	after?: { type: string; key: string };
}

export interface Neighbor {
	type: string;
	/** The node at the other end of the edge. */
	key: string;
	meta?: string;
}

/** A page of the edges of one node, by type and then by key (UTF-8 bytes). */
export interface NeighborPage {
	edges: Neighbor[];
	/** Whether more edges may follow: continue with `after: next`. */
	more: boolean;
	next?: { type: string; key: string };
}

export interface EdgeCountsOptions {
	/**
	 * Leave out every hidden edge. Without it, a count of the edges that point to a node can still hold those of
	 * documents that were replaced or deleted since the last compaction (`exact: false` says so), and costs one small
	 * read whatever the number of edges; with it, the list is read when there are such documents.
	 */
	exact?: boolean;
}

/** The number of edges of a node by type. */
export interface EdgeCounts {
	out: Record<string, number>;
	in: Record<string, number>;
	/** Whether `in` is exact; else it can be too high. `out` always is. */
	exact: boolean;
}

export interface TraverseOptions {
	/** Which edges to follow (default `"out"`). */
	direction?: EdgeDirection | "both";
	/** Only edges of these types (default: every type). */
	types?: readonly string[];
	/** Steps from the start keys (default 1, at most 8). */
	steps?: number;
	/** Most nodes returned for each step (default 100, at most 10,000): those that most edges lead to. */
	limit?: number;
	/** Most nodes that a step starts from (default 1,000, at most 10,000): those that most edges lead to. */
	maxFrontier?: number;
	/**
	 * A node with more edges than this (default 1,000, at most 100,000) is returned but not followed. Hidden edges do
	 * not count, except those in to a node that has more than four times this number with them.
	 */
	maxDegree?: number;
	/**
	 * Other open indexes (of the same `Thread`) to walk together with this one: a key names the same node in each of
	 * them. The result is that of one index with the edges of all.
	 */
	others?: readonly ThreadIndex[];
}

export interface TraversedNode {
	key: string;
	/** The step that first reached it, from 1. */
	step: number;
	/** How many edges lead to it from the nodes that this step started from. */
	paths: number;
	/** One of those edges: the node it was reached from, its type and the direction in which it was followed. */
	via: { key: string; type: string; direction: EdgeDirection };
}

export interface TraverseResult {
	/** By step; within a step, the nodes that most edges lead to come first, then by key. Never a start key. */
	nodes: TraversedNode[];
	/** The nodes that were not followed because they have more than `maxDegree` edges. */
	stopped: { key: string; edges: number }[];
	/** Per step: the nodes it started from, how many of them were not followed, the edges followed, the new nodes found. */
	steps: { frontier: number; stopped: number; edges: number; reached: number }[];
	io: LexIo;
	trace: TraceEnvelope;
}

const bounded = (v: number | undefined, def: number, max: number, name: string): number => {
	if (v === undefined) return def;
	if (!Number.isInteger(v) || v < 1 || v > max) throw new ThreadError(`${name} must be an integer from 1 to ${max}`, 400);
	return v;
};

function keysOf(keys: readonly string[]): string[] {
	const out = [...new Set(keys)];
	if (out.length > MAX_EDGE_KEYS) throw new ThreadError(`at most ${MAX_EDGE_KEYS} keys`, 400);
	for (const k of out) if (typeof k !== "string") throw new ThreadError("a key is not a string", 400);
	return out;
}

const typesOf = (types: readonly string[] | undefined): string[] | undefined => (types ? [...types] : undefined);

/** Every segment with edges, with the documents whose edges are hidden in it. */
function edgeSegments(lex: LexIndex): { seg: LexSegment; tomb: Uint8Array }[] {
	return lex.segments.filter((s) => s.seg.hasEdges).map(({ ref, seg }) => ({ seg, tomb: lex.tomb ? tombForEdges(lex.tomb, ref.addedRev) : new Uint8Array(0) }));
}

/**
 * Asks every segment side by side. `rounds` counts those of the slowest one, `ranges` and `bytes` all. `keep`: hold
 * the bytes over the budget of a segment too, for a next question about the same nodes.
 */
async function ask<T>(segs: { seg: LexSegment }[], io: LexIo, trace: BlobTrace | undefined, fn: (r: W.SegmentReader, i: number) => T, keep = false): Promise<T[]> {
	const ios = segs.map((): LexIo => ({ rounds: 0, ranges: 0, bytes: 0 }));
	const out = await join(
		segs.map(async ({ seg }, i) => {
			await seg.ensureEdges(ios[i], trace);
			return seg.run(() => fn(seg.reader, i), ios[i], trace, false, keep, undefined, ROUND_READS);
		}),
	);
	io.rounds += Math.max(0, ...ios.map((x) => x.rounds));
	for (const x of ios) {
		io.ranges += x.ranges;
		io.bytes += x.bytes;
	}
	return out;
}

const compareEdges = (a: { type: string; key: string }, b: { type: string; key: string }): number => compareKeys(a.type, b.type) || compareKeys(a.key, b.key);

/** @internal `index.neighbors`. */
export async function neighbors(lex: LexIndex, keysIn: readonly string[], opts: NeighborsOptions, io: LexIo, trace?: BlobTrace): Promise<Map<string, NeighborPage>> {
	const keys = keysOf(keysIn);
	const limit = bounded(opts.limit, 100, 10_000, "limit");
	const direction = opts.direction ?? "out";
	if (direction !== "out" && direction !== "in") throw new ThreadError(`direction must be "out" or "in"`, 400);
	if (opts.after && keys.length !== 1) throw new ThreadError("after continues the edges of one key", 400);
	const segs = edgeSegments(lex);
	const answers = keys.length ? await ask(segs, io, trace, (r, i) => r.edges_neighbors(keys, direction === "in", typesOf(opts.types), opts.after?.type, opts.after?.key, limit, segs[i].tomb) as { edges: [string, string, string][]; more: boolean }[]) : [];
	const out = new Map<string, NeighborPage>();
	keys.forEach((k, i) => {
		const pages = answers.map((a) => a[i]);
		let edges = pages.flatMap((p) => p.edges.map(([type, key, meta]): Neighbor => ({ type, key, ...(meta ? { meta } : {}) })));
		if (pages.length > 1) edges.sort(compareEdges);
		// A segment's page that stops early bounds what is known: the joined page stops at the first such end.
		let end: Neighbor | null = null;
		for (const p of pages) {
			if (!p.more) continue;
			const [type, key] = p.edges[p.edges.length - 1];
			if (!end || compareEdges({ type, key }, end) < 0) end = { type, key };
		}
		if (end) edges = edges.filter((e) => compareEdges(e, end!) <= 0);
		const more = end !== null || edges.length > limit;
		edges.length = Math.min(edges.length, limit);
		const last = edges[edges.length - 1];
		out.set(k, { edges, more, ...(more ? { next: { type: last.type, key: last.key } } : {}) });
	});
	return out;
}

/** @internal `index.edgeCounts`. */
export async function edgeCounts(lex: LexIndex, keysIn: readonly string[], opts: EdgeCountsOptions, io: LexIo, trace?: BlobTrace): Promise<Map<string, EdgeCounts>> {
	const keys = keysOf(keysIn);
	const segs = edgeSegments(lex);
	const answers = keys.length ? await ask(segs, io, trace, (r, i) => r.edges_counts(keys, segs[i].tomb, opts.exact ?? false) as ({ out: [string, number][]; in: [string, number][]; exact: boolean } | null)[]) : [];
	return new Map(
		keys.map((k, i) => {
			const sum = { out: new Map<string, number>(), in: new Map<string, number>() };
			let exact = true;
			for (const a of answers) {
				const c = a[i];
				if (!c) continue;
				exact &&= c.exact;
				for (const side of ["out", "in"] as const) for (const [type, n] of c[side]) sum[side].set(type, (sum[side].get(type) ?? 0) + n);
			}
			const sorted = (m: Map<string, number>) => Object.fromEntries([...m].sort((a, b) => compareKeys(a[0], b[0])));
			return [k, { out: sorted(sum.out), in: sorted(sum.in), exact }];
		}),
	);
}

/** @internal `index.traverse`, over one or more indexes. `alive`: whether the wasm instance is still theirs. */
export async function traverse(indexes: readonly LexIndex[], keysIn: readonly string[], opts: TraverseOptions, io: LexIo, alive: () => boolean, trace?: BlobTrace): Promise<Omit<TraverseResult, "io" | "trace">> {
	const keys = keysOf(keysIn);
	const steps = bounded(opts.steps, 1, MAX_TRAVERSE_STEPS, "steps");
	const limit = bounded(opts.limit, 100, 10_000, "limit");
	const maxFrontier = bounded(opts.maxFrontier, 1000, 10_000, "maxFrontier");
	const maxDegree = bounded(opts.maxDegree, 1000, 100_000, "maxDegree");
	const directions = { out: 1, in: 2, both: 3 }[opts.direction ?? "out"];
	if (!directions) throw new ThreadError(`direction must be "out", "in" or "both"`, 400);
	const types = typesOf(opts.types);
	const segs = indexes.flatMap(edgeSegments);
	if (!keys.length || !segs.length) return { nodes: [], stopped: [], steps: [] };
	// The wasm objects belong to one instance: after a reset (by another request, during a read) they are not used
	// and not freed, because their addresses mean something else in the new one. The caller runs the walk again.
	const mine = new Set<{ free(): void }>();
	const own = <T extends { free(): void }>(o: T): T => (mine.add(o), o);
	const release = (o: { free(): void }) => mine.delete(o) && safeFree(o);
	const all = async <T>(fn: (r: W.SegmentReader, i: number) => T, keep = true): Promise<T[]> => {
		const out = await ask(segs, io, trace, fn, keep);
		if (!alive()) throw new ThreadError("the wasm instance was reset during a traversal");
		return out;
	};
	const walk = own(new indexes[0].w.EdgeWalk(keys, steps, limit, maxFrontier, maxDegree));
	try {
		for (;;) {
			const frontier = walk.frontier();
			for (const s of await all((r, i) => own(r.edges_starts(frontier, directions, types, segs[i].tomb, maxDegree)))) {
				walk.add_starts(s);
				release(s);
			}
			const follow = walk.follow();
			(await all((r, i) => own(r.edges_reach(follow, directions, types, segs[i].tomb)))).forEach((x, i) => {
				walk.absorb(i, x);
				release(x);
			});
			walk.close_step();
			const wanted = segs.map((_, i) => walk.wanted(i));
			// The last question of a step: each segment goes back to its budget.
			(await all((r, i) => r.edges_names(wanted[i]), false)).forEach((names, i) => walk.set_names(i, names));
			if (!walk.next_step()) break;
		}
		mine.delete(walk);
		const r = walk.finish() as { nodes: [string, number, number, string, number, string][]; stopped: [string, number][]; steps: [number, number, number, number][] };
		return {
			nodes: r.nodes.map(([key, step, paths, from, d, type]) => ({ key, step, paths, via: { key: from, type, direction: d === 1 ? "out" : "in" } })),
			stopped: r.stopped.map(([key, edges]) => ({ key, edges })),
			steps: r.steps.map(([f, stopped, edges, reached]) => ({ frontier: f, stopped, edges, reached })),
		};
	} finally {
		if (alive()) for (const o of mine) safeFree(o);
	}
}
