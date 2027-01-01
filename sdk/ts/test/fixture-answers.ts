/**
 * The requests of the shared fixtures and the answers the SDK gives, in the shape the fixtures record them
 * (`read-fixtures.test.ts`, `rust-fixtures.test.ts`).
 */
import type { ThreadIndex } from "../src/index.js";

export type Req =
	| { kind: "query"; vector: number[]; topK: number; nprobe?: number; rerank?: number; filter?: unknown; maxNprobe?: number; payload?: boolean }
	| { kind: "lexical"; text: string; topK: number; filter?: unknown; ids?: number[] }
	| { kind: "search"; text?: string; vector?: number[]; topK: number; nprobe?: number; filter?: unknown; docs?: boolean | "text"; recallK?: number; rrfK?: number; weights?: { dense?: number; lexical?: number }; ids?: number[]; minDenseScore?: number }
	| { kind: "docs"; ids: number[]; text: boolean }
	| { kind: "get"; keys: string[]; text: boolean }
	| { kind: "listKeys"; prefix?: string; after?: string; limit?: number }
	| { kind: "neighbors"; keys: string[]; direction?: "out" | "in"; types?: string[]; limit?: number; after?: { type: string; key: string } }
	| { kind: "edgeCounts"; keys: string[]; exact?: boolean }
	| { kind: "traverse"; keys: string[]; direction?: "out" | "in" | "both"; types?: string[]; steps?: number; limit?: number; maxFrontier?: number; maxDegree?: number }
	| { kind: "compile"; filter: unknown };

const utf8 = new TextDecoder();

export async function answer(index: ThreadIndex, req: Req): Promise<unknown> {
	switch (req.kind) {
		case "query": {
			const r = await index.query(Float32Array.from(req.vector), { topK: req.topK, nprobe: req.nprobe, rerank: req.rerank, returnPayload: req.payload ?? false, filter: req.filter as never, maxNprobe: req.maxNprobe });
			return { hits: r.hits.map((h) => [h.id, h.score, h.attrs, h.source, h.payload ? utf8.decode(h.payload) : null]), cells: r.stats.cells };
		}
		case "lexical": {
			const r = await index.lexicalSearch(req.text, req.topK, { ...(req.filter ? { filter: index.compileFilter(req.filter as never) } : {}), ...(req.ids ? { ids: req.ids } : {}) });
			return { tokens: r.tokens, found: r.found, numDocs: r.stats.numDocs, hits: r.hits.map((h) => [h.id, h.score]) };
		}
		case "search": {
			const r = await index.search({ text: req.text, vector: req.vector ? Float32Array.from(req.vector) : undefined, topK: req.topK, dense: req.nprobe ? { nprobe: req.nprobe } : undefined, filter: req.filter as never, docs: req.docs, recallK: req.recallK, rrfK: req.rrfK, weights: req.weights, ids: req.ids, minDenseScore: req.minDenseScore });
			return {
				mode: r.mode,
				params: r.params,
				hits: r.hits.map((h) => [h.id, h.score, h.dense ? [h.dense.rank, h.dense.score] : null, h.lexical ? [h.lexical.rank, h.lexical.score] : null, h.doc === undefined ? "absent" : h.doc ? [h.doc.meta, h.doc.text ?? null, h.doc.attrs] : null]),
			};
		}
		case "docs": {
			const r = await index.docs(req.ids, { text: req.text });
			return req.ids.map((id) => {
				const d = r.docs.get(id);
				return d ? [d.id, d.meta, d.text ?? null, d.attrs] : null;
			});
		}
		case "get": {
			const r = await index.get(req.keys, { text: req.text });
			return req.keys.map((k) => {
				const d = r.records.get(k);
				return d ? [d.key, d.id, d.meta, d.text ?? null, d.attrs] : null;
			});
		}
		case "listKeys": {
			const r = await index.listKeys({ prefix: req.prefix, after: req.after, limit: req.limit });
			return { entries: r.entries.map((e) => [e.key, e.id]), more: r.more, next: r.next ?? null };
		}
		case "neighbors": {
			const { nodes } = await index.neighbors(req.keys, req);
			return req.keys.map((k) => {
				const p = nodes.get(k)!;
				return { edges: p.edges.map((e) => [e.type, e.key, e.meta ?? null]), more: p.more, next: p.next ? [p.next.type, p.next.key] : null };
			});
		}
		case "edgeCounts": {
			const { counts } = await index.edgeCounts(req.keys, { exact: req.exact });
			return req.keys.map((k) => counts.get(k));
		}
		case "traverse": {
			const r = await index.traverse(req.keys, req);
			return {
				nodes: r.nodes.map((n) => [n.key, n.step, n.paths, n.via.key, n.via.type, n.via.direction]),
				stopped: r.stopped.map((s) => [s.key, s.edges]),
				steps: r.steps.map((s) => [s.frontier, s.stopped, s.edges, s.reached]),
			};
		}
		case "compile":
			return Array.from(index.compileFilter(req.filter as never));
	}
}

