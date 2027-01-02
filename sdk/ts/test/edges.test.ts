/**
 * Edges: written with a document or alone, read from both ends over many segments, hidden with their document, kept
 * by every compaction. The random case compares each read with a plain list of the live edges.
 */
import { describe, expect, it } from "vitest";
import { createLexicalGeneration, FEATURE_EDGES, MemoryBlobStore, tombDroppable, tombMergeRuns, type Edge, type Manifest, type ThreadIndex } from "../src/index.js";
import { buildGen, rng, thread, unitRows } from "./helpers.js";

const cites = (target: string, meta?: string): Edge => ({ type: "cites", target, ...(meta ? { meta } : {}) });
const list = async (ix: ThreadIndex, key: string, direction: "out" | "in" = "out") => (await ix.neighbors([key], { direction })).nodes.get(key)!.edges.map((e) => `${e.type}:${e.key}${e.meta ? `(${e.meta})` : ""}`);

async function fresh(gen: string) {
	const store = new MemoryBlobStore();
	await createLexicalGeneration({ store, gen, lex: { bucketKeys: 4 } });
	return { store, ix: await thread.open({ store, cache: false }) };
}

describe("edges", () => {
	it("reads the edges of a document from both ends, by type, with their meta", async () => {
		const { ix } = await fresh("e");
		const r = await ix.upsert({
			keys: ["a", "b", "c"],
			texts: ["first", "second", "third"],
			edges: [[cites("b", "line 4"), { type: "part-of", target: "https://example.com/é" }, cites("nobody")], [cites("c")], null],
		});
		expect(ix.manifest.segments![0]).toMatchObject({ key: r.keys.segment, lex: true, keys: true, edges: true, replaces: true });
		expect(ix.manifest.features).toEqual([FEATURE_EDGES]);
		expect(ix.manifest.change).toMatchObject({ edges: 4 });
		expect(await list(ix, "a")).toEqual(["cites:b(line 4)", "cites:nobody", "part-of:https://example.com/é"]);
		expect(await list(ix, "b", "in")).toEqual(["cites:a(line 4)"]);
		// a node that is not a document
		expect(await list(ix, "https://example.com/é", "in")).toEqual(["part-of:a"]);
		const some = await ix.neighbors(["a", "b", "x"], { types: ["part-of"] });
		expect([...some.nodes].map(([k, p]) => [k, p.edges.length, p.more])).toEqual([["a", 1, false], ["b", 0, false], ["x", 0, false]]);
		expect(some.trace).toMatchObject({ op: "neighbors", counters: { keys: 3, edges: 1 } });
		const c = (await ix.edgeCounts(["a", "b", "x"])).counts;
		expect(c.get("a")).toEqual({ out: { cites: 2, "part-of": 1 }, in: {}, exact: true });
		expect(c.get("b")).toEqual({ out: { cites: 1 }, in: { cites: 1 }, exact: true });
		expect(c.get("x")).toEqual({ out: {}, in: {}, exact: true });
		const t = await ix.traverse(["a"], { steps: 2 });
		expect(t.nodes.map((n) => [n.step, n.key, n.via.key])).toEqual([
			[1, "b", "a"],
			[1, "https://example.com/é", "a"],
			[1, "nobody", "a"],
			[2, "c", "b"],
		].sort((x, y) => (x[0] as number) - (y[0] as number) || ((x[1] as string) < (y[1] as string) ? -1 : 1)));
		ix.close();
	});

	it("replaces, keeps and removes the edges with the side of the document that a write changes", async () => {
		const { ix } = await fresh("sides");
		await ix.upsert({ keys: ["a", "b"], texts: ["old words", "other"], edges: [[cites("b")], [cites("a")]] });
		// the text alone: the edges stay
		await ix.upsert({ keys: ["a"], texts: ["new words"], scope: "lexical" });
		expect(await list(ix, "a")).toEqual(["cites:b"]);
		// the edges alone: the text stays, no text is written, and the document keeps its id
		const e = await ix.upsert({ keys: ["a"], edges: [[cites("c"), cites("d")]], scope: "edges" });
		expect(ix.manifest.segments!.at(-1)).toMatchObject({ lex: false, docs: false, edges: true, count: 1 });
		expect(ix.manifest.segments!.at(-1)!.replaces).toBeUndefined();
		expect(ix.manifest.tombstones!.at(-1)).toMatchObject({ rev: e.rev, scope: "edges", count: 1 });
		expect(await list(ix, "a")).toEqual(["cites:c", "cites:d"]);
		expect(await list(ix, "b", "in")).toEqual([]);
		expect((await ix.lexicalSearch("new", 5)).hits.map((h) => h.id)).toEqual([e.ids[0]]);
		expect((await ix.get(["a"])).records.get("a")!.id).toBe(e.ids[0]);
		// the whole document without edges: none are left
		await ix.upsert({ keys: ["a"], texts: ["newest"] });
		expect(await list(ix, "a")).toEqual([]);
		await ix.upsert({ keys: ["a"], edges: [[cites("b")]], scope: "edges" });
		// an empty list clears them, without a segment
		const before = ix.manifest.segments!.length;
		const cleared = await ix.upsert({ keys: ["a"], edges: [[]], scope: "edges" });
		expect(cleared.keys.segment).toBeNull();
		expect(ix.manifest.segments!.length).toBe(before);
		expect(await list(ix, "a")).toEqual([]);
		// a deletion takes the edges of the document; those that point to it stay
		await ix.deleteKeys(["a"]);
		expect(await list(ix, "a", "in")).toEqual(["cites:b"]);
		await ix.deleteKeys(["b"]);
		expect(await list(ix, "a", "in")).toEqual([]);
		// a new document with the key has none of the old ones
		await ix.upsert({ keys: ["b"], texts: ["again"] });
		expect(await list(ix, "b")).toEqual([]);
		ix.close();
	});

	it("says when a count can hold hidden edges, and leaves them out when asked", async () => {
		const { ix } = await fresh("counts");
		await ix.upsert({ keys: ["a", "b", "c"], edges: [[cites("hub")], [cites("hub")], [cites("hub")]] });
		await ix.upsert({ keys: ["a"], edges: [[cites("else")]], scope: "edges" });
		const hub = async (exact?: boolean) => (await ix.edgeCounts(["hub"], { exact })).counts.get("hub");
		expect(await hub()).toEqual({ out: {}, in: { cites: 3 }, exact: false });
		expect(await hub(true)).toEqual({ out: {}, in: { cites: 2 }, exact: true });
		await ix.compactSegments();
		expect(ix.manifest.tombstones).toEqual([]);
		expect(await hub()).toEqual({ out: {}, in: { cites: 2 }, exact: true });
		ix.close();
	});

	it("refuses a write that it cannot keep", async () => {
		const { ix } = await fresh("bad");
		await ix.upsert({ keys: ["a"], texts: ["x"] });
		const rev = ix.rev;
		const bad: [Parameters<ThreadIndex["upsert"]>[0], RegExp][] = [
			[{ ids: [1], texts: ["x"], edges: [[cites("b")]] }, /need keys/],
			[{ keys: ["a"], edges: [] }, /0 lists of edges for 1/],
			[{ keys: ["a"], edges: [[cites("")]] }, /target is not a non-empty string/],
			[{ keys: ["a"], edges: [[{ type: "é".repeat(65), target: "b" }]] }, /longer than 128 bytes/],
			[{ keys: ["a"], edges: [[cites("b", "m".repeat(1025))]] }, /longer than 1024 bytes/],
			[{ keys: ["a"], edges: [[cites("b"), cites("b", "again")]] }, /twice/],
			[{ keys: ["a"], edges: [Array.from({ length: 4097 }, (_, i) => cites(`t${i}`))] }, /at most 4096/],
			[{ keys: ["a"], texts: ["x y"], edges: [[cites("b")]], chunk: true }, /chunk/],
			[{ keys: ["a"], texts: ["x"], edges: [[cites("b")]], scope: "lexical" }, /leaves the edges alone/],
			[{ keys: ["a"], texts: ["x"], edges: [[cites("b")]], scope: "edges" }, /no texts/],
			[{ keys: ["a"], scope: "edges" }, /needs keys and edges/],
			[{ keys: ["a", "new"], edges: [[cites("b")], null], scope: "edges" }, /unknown keys "new"/],
		];
		for (const [input, why] of bad) await expect(ix.upsert(input), String(why)).rejects.toThrow(why);
		expect(ix.rev).toBe(rev);
		await expect(ix.neighbors(["a", "b"], { after: { type: "t", key: "k" } })).rejects.toThrow(/one key/);
		await expect(ix.neighbors(["a"], { limit: 0 })).rejects.toThrow(/limit/);
		await expect(ix.traverse(["a"], { steps: 9 })).rejects.toThrow(/steps/);
		expect((await ix.neighbors([])).nodes.size).toBe(0);
		expect((await ix.traverse([])).nodes).toEqual([]);
		ix.close();
	});

	it("answers like a list of the live edges, before and after each kind of compaction", async () => {
		const { ix, store } = await fresh("model");
		const r = rng(11);
		const int = (n: number) => Math.floor(r() * n);
		const names = Array.from({ length: 40 }, (_, i) => (i % 5 === 0 ? `\u{1f600}/${i}` : i % 5 === 1 ? `\uffee/${i}` : `notes/${i % 3}/${i}.md`));
		const types = ["cites", "part-of", "same-as"];
		const live = new Map<string, Edge[]>();
		const randomEdges = () => {
			const m = new Map<string, Edge>();
			for (let i = int(6); i > 0; i--) {
				const e = { type: types[int(3)], target: names[int(40)], ...(int(2) ? { meta: `m${int(4)}` } : {}) };
				m.set(`${e.type} ${e.target}`, e);
			}
			return [...m.values()];
		};
		const enc = new TextEncoder();
		const cmp = (a: string, b: string) => Buffer.compare(enc.encode(a), enc.encode(b));
		const check = async () => {
			for (const direction of ["out", "in"] as const) {
				const want = new Map(names.map((n) => [n, [] as { type: string; key: string; meta?: string }[]]));
				for (const [k, es] of live) for (const e of es) want.get(direction === "out" ? k : e.target)!.push({ type: e.type, key: direction === "out" ? e.target : k, ...(e.meta ? { meta: e.meta } : {}) });
				for (const v of want.values()) v.sort((a, b) => cmp(a.type, b.type) || cmp(a.key, b.key));
				const all = (await ix.neighbors(names, { direction, limit: 1000 })).nodes;
				const counts = (await ix.edgeCounts(names, { exact: true })).counts;
				for (const n of names) {
					expect(all.get(n)!.edges).toEqual(want.get(n));
					expect(Object.values(counts.get(n)![direction]).reduce((a, b) => a + b, 0)).toBe(want.get(n)!.length);
				}
				// pages of two
				const one = names[int(40)];
				const got = [];
				for (let after: { type: string; key: string } | undefined; ; ) {
					const p = (await ix.neighbors([one], { direction, limit: 2, after })).nodes.get(one)!;
					got.push(...p.edges);
					if (!p.more) break;
					after = p.next;
				}
				expect(got).toEqual(want.get(one));
				// a walk of three steps
				const seeds = [names[int(40)], names[int(40)]];
				const seen = new Set(seeds);
				const steps: [number, string, number][] = [];
				let front = [...seen];
				for (let step = 1; step <= 3; step++) {
					const found = new Map<string, number>();
					for (const f of front) for (const e of want.get(f)!) if (!seen.has(e.key)) found.set(e.key, (found.get(e.key) ?? 0) + 1);
					for (const [k, n] of found) steps.push([step, k, n]);
					front = [...found.keys()];
					front.forEach((k) => seen.add(k));
				}
				const t = await ix.traverse(seeds, { direction, steps: 3 });
				const key = (x: [number, string, number]) => x.join(" ");
				expect(t.nodes.map((n) => key([n.step, n.key, n.paths])).sort()).toEqual(steps.map(key).sort());
				for (const n of t.nodes) expect(want.get(n.via.key)!.some((e) => e.key === n.key && e.type === n.via.type)).toBe(true);
			}
		};
		for (let round = 0; round < 24; round++) {
			const some = [...new Set(Array.from({ length: 1 + int(6) }, () => names[int(40)]))];
			const op = int(5);
			if (op === 0) {
				await ix.deleteKeys(some);
				for (const k of some) live.delete(k);
			} else if (op <= 2 && some.every((k) => live.has(k))) {
				const edges = some.map(randomEdges);
				await ix.upsert({ keys: some, edges, scope: "edges" });
				some.forEach((k, i) => live.set(k, edges[i]));
			} else if (op === 3 && some.every((k) => live.has(k))) {
				await ix.upsert({ keys: some, texts: some, scope: "lexical" });
			} else {
				const edges = some.map(randomEdges);
				await ix.upsert({ keys: some, texts: some, edges });
				some.forEach((k, i) => live.set(k, edges[i]));
			}
			if (round % 6 === 3) await ix.compactSegments({ maxInputBytes: 9000 });
			if (round % 4 === 1 || round > 20) await check();
		}
		await ix.compactSegments();
		expect(ix.manifest.segments!.length).toBe(1);
		await check();
		// a fresh handle that reads by range gives the same
		const other = await thread.open({ store, cache: false, lexTransientBytes: 0 });
		for (const n of names.slice(0, 5)) expect(await list(other, n, "in")).toEqual(await list(ix, n, "in"));
		other.close();
		ix.close();
	});

	it("bounds a walk, and does not follow a hub", async () => {
		const { ix } = await fresh("hub");
		const n = 300;
		const ks = Array.from({ length: n }, (_, i) => `d${i}`);
		await ix.upsert({ keys: ks, edges: ks.map((_, i) => [cites("hub"), cites(`d${(i + 1) % n}`)]) });
		const t = await ix.traverse(["d0"], { direction: "both", steps: 3, maxDegree: 50 });
		expect(t.stopped).toEqual([{ key: "hub", edges: n }]);
		expect(t.nodes.map((x) => x.key).sort()).toEqual(["d1", "d2", "d298", "d299", "d3", "d297", "hub"].sort());
		const wide = await ix.traverse(["d0"], { direction: "both", steps: 2, limit: 10 });
		expect(wide.nodes.filter((x) => x.step === 2).length).toBe(10);
		expect(wide.steps[1].reached).toBe(n - 3);
		expect((await ix.traverse(["hub"], { direction: "in", maxDegree: 10 })).stopped).toEqual([{ key: "hub", edges: n }]);
		ix.close();
	});

	it("follows a node by its live edges, and breaks ties in the same way in any number of segments", async () => {
		const { ix } = await fresh("live");
		const many = Array.from({ length: 12 }, (_, i) => `t${i}`);
		await ix.upsert({ keys: ["a", "b"], edges: [[cites("old")], many.map((t) => cites(t))] });
		await ix.upsert({ keys: many, edges: many.map((t) => [cites(`${t}-next`)]) });
		await ix.upsert({ keys: ["a"], edges: [[cites("new")]] });
		// One live edge out of `a`, and one into `new`; the replaced one does not count.
		const one = await ix.traverse(["a"], { maxDegree: 1 });
		expect([one.nodes.map((n) => n.key), one.stopped]).toEqual([["new"], []]);
		for (let i = 0; i < 3; i++) await ix.upsert({ keys: ["x", "y"], edges: [[cites("c")], [cites("c")]] });
		const into = { direction: "in", maxDegree: 2 } as const;
		expect((await ix.traverse(["c"], into)).nodes.map((n) => n.key)).toEqual(["x", "y"]);
		const walk = async () => (await ix.traverse(["b"], { steps: 2, maxFrontier: 3, limit: 4 })).nodes.map((n) => [n.step, n.key]);
		const before = await walk();
		await ix.compactSegments();
		expect(ix.manifest.segments).toHaveLength(1);
		expect(await walk()).toEqual(before);
		expect((await ix.traverse(["c"], into)).stopped).toEqual([]);
		ix.close();
	});

	it("gives a page of the edges into a node after most of its documents are gone", async () => {
		const { store, ix } = await fresh("gone");
		const keys = Array.from({ length: 24_000 }, (_, i) => `s${String(i).padStart(5, "0")}`);
		for (let i = 0; i < keys.length; i += 4000) await ix.upsert({ keys: keys.slice(i, i + 4000), edges: keys.slice(i, i + 4000).map(() => [cites("hub")]) });
		await ix.compactSegments();
		for (let i = 0; i < 20_000; i += 4000) await ix.deleteKeys(keys.slice(i, i + 4000));
		// Cold, and only what is asked for in each round.
		const cold = await thread.open({ store, cache: false });
		for (const limit of [1, 100]) expect((await cold.neighbors(["hub"], { direction: "in", limit })).nodes.get("hub")!.edges.map((e) => e.key)).toEqual(keys.slice(20_000, 20_000 + limit));
		cold.close();
		ix.close();
	});

	it("does not let a key with edges move to another id", async () => {
		const { ix } = await fresh("moved");
		await ix.upsert({ ids: [7, 9], keys: ["a", "z"], texts: ["one", "two"], edges: [[cites("b")], null] });
		const rev = ix.rev;
		await expect(ix.upsert({ ids: [8], keys: ["a"], texts: ["one"] })).rejects.toThrow(/keeps its id: "a" names id 7/);
		await expect(ix.upsert({ ids: [7], keys: ["c"], texts: ["one"], scope: "lexical" })).rejects.toThrow(/"c" names no document/);
		expect(ix.rev).toBe(rev);
		await ix.upsert({ ids: [7], keys: ["a"], texts: ["again"], scope: "lexical" });
		expect(await list(ix, "a")).toEqual(["cites:b"]);
		await ix.deleteKeys(["a"]);
		await ix.upsert({ ids: [8], keys: ["a"], texts: ["one"] });
		expect(await list(ix, "a")).toEqual([]);
		ix.close();
	});

	it("walks several indexes as one graph", async () => {
		const r = rng(5);
		const all = await fresh("all");
		const parts = await Promise.all(["p0", "p1", "p2"].map(fresh));
		const names = Array.from({ length: 90 }, (_, i) => `k${i}`);
		const edges = names.map(() => [...new Map(Array.from({ length: 4 }, () => cites(r() < 0.2 ? "hub" : names[Math.floor(r() * 90)])).map((e) => [e.target, e])).values()]);
		await all.ix.upsert({ keys: names, edges });
		for (let p = 0; p < 3; p++) {
			const mine = names.map((_, i) => i).filter((i) => i % 3 === p);
			// Two segments each, one with a document that is replaced: the sets of one index do not touch another's.
			await parts[p].ix.upsert({ keys: mine.map((i) => names[i]), edges: mine.map((i) => (i < 9 ? [cites("old")] : edges[i])) });
			await parts[p].ix.upsert({ keys: mine.slice(0, 3).map((i) => names[i]), edges: mine.slice(0, 3).map((i) => edges[i]), scope: "edges" });
		}
		const [first, ...others] = parts.map((p) => p.ix);
		const byKey = (t: Awaited<ReturnType<ThreadIndex["traverse"]>>) => ({ nodes: t.nodes.map((n) => [n.step, n.key, n.paths]).sort(), stopped: t.stopped, steps: t.steps });
		for (const direction of ["out", "in", "both"] as const) {
			const opts = { direction, steps: 3, limit: 1000, maxDegree: 12 };
			const want = byKey(await all.ix.traverse(["k1", "k2"], opts));
			expect(want.nodes.length).toBeGreaterThan(5);
			expect(byKey(await first.traverse(["k1", "k2"], { ...opts, others }))).toEqual(want);
			// an index given twice counts once
			expect(byKey(await first.traverse(["k1", "k2"], { ...opts, others: [...others, first, others[0]] }))).toEqual(want);
		}
		others[1].close();
		await expect(first.traverse(["k1"], { others })).rejects.toThrow(/closed/);
		for (const ix of [all.ix, first, others[0]]) ix.close();
	});

	it("keeps the edges beside vectors, and an older SDK refuses the index", async () => {
		const { store } = await buildGen("dense", 2, { n: 40 });
		const ix = await thread.open({ store, cache: false });
		await ix.configureLexical({});
		const [v] = [unitRows(1, 16, rng(3))];
		await ix.upsert({ keys: ["a"], texts: ["x"], vectors: v, edges: [[cites("b")]] });
		await ix.upsert({ keys: ["a"], vectors: v, scope: "dense" });
		const e = await ix.upsert({ keys: ["a"], edges: [[cites("c")]], scope: "edges" });
		// the vector is still there, and the edges are the last ones
		expect((await ix.query(v, { topK: 1 })).hits[0].id).toBe(e.ids[0]);
		expect(await list(ix, "a")).toEqual(["cites:c"]);
		await ix.compact();
		await ix.compactSegments();
		await ix.compact();
		expect((await ix.query(v, { topK: 1 })).hits[0].id).toBe(e.ids[0]);
		expect(await list(ix, "a")).toEqual(["cites:c"]);
		expect(ix.manifest.features).toContain(FEATURE_EDGES);
		ix.close();
	});

	it("holds a set of the edges while a segment predates it, and merges such sets apart", () => {
		const t = (rev: number, scope?: "edges" | "lexical") => ({ rev, key: `t${rev}`, count: 1, ids: Uint32Array.of(1), ...(scope ? { scope } : {}) });
		expect(tombDroppable(t(5, "edges"), [{ addedRev: 1 }], [], 10, [{ addedRev: 4 }])).toBe(false);
		// neither a delta nor a build id holds it
		expect(tombDroppable(t(5, "edges"), [{ addedRev: 1 }], [], 10, [{ addedRev: 5 }])).toBe(true);
		const runs = tombMergeRuns([t(2, "edges"), t(3, "lexical"), t(4, "edges"), t(6, "edges"), t(7, "edges")], [], [], [{ addedRev: 5 }]);
		expect(runs.map((r) => r.map((x) => x.rev))).toEqual([[2, 4], [6, 7]]);
	});

	it("takes a merged segment from elsewhere only when it says that it has edges", async () => {
		const { ix, store } = await fresh("merged");
		await ix.upsert({ keys: ["a"], texts: ["x"], edges: [[cites("b")]] });
		await ix.upsert({ keys: ["a"], edges: [[cites("c")]], scope: "edges" });
		const m = ix.manifest as Manifest;
		const parts = await Promise.all(m.segments!.map(async (s) => (await store.get(s.key))!));
		const cat = (bs: Uint8Array[]) => Uint8Array.from(bs.flatMap((b) => [...b]));
		const lens = Float64Array.from(parts, (p) => p.byteLength);
		const none = new Uint32Array(2);
		const id = (await ix.resolveKeys(["a"])).ids.get("a")!;
		const merge = (edges: boolean) => thread.wasm.merge_segments(cat(parts), lens, new Uint8Array(0), none, "{}", 1.2, 0.75, "exact", 256, true, false, 128, false, 4, edges ? new Uint8Array(Uint32Array.of(id).buffer) : undefined, edges ? Uint32Array.of(4, 0) : undefined);
		expect(() => merge(false)).toThrow(/has edges/);
		const out = merge(true);
		const key = `idx/merged/seg/other.thread`;
		await store.put(key, out);
		const input = { run: m.segments!.map((s) => s.key), readRev: m.rev!, key, bytes: out.byteLength, count: 1, keys: true };
		await expect(ix.commitMergedSegment(input)).rejects.toThrow(/has edges section/);
		expect((await ix.commitMergedSegment({ ...input, edges: true })).merged).toBe(2);
		expect(ix.manifest.segments).toMatchObject([{ key, edges: true, base: true }]);
		expect(await list(ix, "a")).toEqual(["cites:c"]);
		ix.close();
	});
});
