/**
 * End-to-end lexical and hybrid search in Node: a lexical-only generation (texts in, BM25 out, docs resolved),
 * then a dense generation given a lexical configuration (hybrid RRF), replace/delete through tombstones, segment
 * compaction, refresh on another handle and a wasm reset.
 */
import { describe, expect, it } from "vitest";
import { filterMatches } from "../src/attrs.js";
import { createLexicalGeneration, isMissingRanges, keys, LexSegment, MemoryBlobStore, ThreadError, type Manifest } from "../src/index.js";
import { buildGen, rng, thread, unitRows, w } from "./helpers.js";

const DOCS: { id: number; text: string; meta: string }[] = [
	{ id: 10, text: "The deployments failed on Tuesday after the budget review", meta: JSON.stringify({ title: "Deploy failure" }) },
	{ id: 3, text: "Retry the deployment, then retry the deployment again", meta: "Retry notes" },
	{ id: 1000, text: "Budget review for the galaxy budget", meta: "Budget" },
	{ id: 42, text: "galaxy galaxy budget", meta: "Galaxy" },
	{ id: 7, text: "", meta: "empty" },
	{ id: 99, text: "Nothing to see here, move along", meta: "Nothing" },
];

/** Reference RRF (`Σ weight / (k + rank)`, rank from 1, ties by ascending id) to check the core's fusion against. */
function referenceRrf(lists: [number, number[]][], k: number, topN: number): { ids: number[]; scores: number[] } {
	const scores = new Map<number, number>();
	for (const [weight, ids] of lists) ids.forEach((id, i) => scores.set(id, (scores.get(id) ?? 0) + weight / (k + i + 1)));
	const ranked = [...scores].sort((a, b) => b[1] - a[1] || a[0] - b[0]).slice(0, topN);
	return { ids: ranked.map((p) => p[0]), scores: ranked.map((p) => p[1]) };
}

/** Reference BM25 (bm25s/Lucene arithmetic) over the live documents for a tokenized query. */
function referenceBm25(docs: { id: number; tokens: string[] }[], query: string[], k1 = 1.2, b = 0.75): { id: number; score: number }[] {
	const n = docs.length;
	const avg = docs.reduce((a, d) => a + d.tokens.length, 0) / n;
	const out: { id: number; score: number }[] = [];
	for (const d of docs) {
		let s = 0;
		for (const q of query) {
			const df = docs.filter((x) => x.tokens.includes(q)).length;
			const tf = d.tokens.filter((t) => t === q).length;
			if (!tf) continue;
			const idf = Math.fround(Math.log(1 + (n - df + 0.5) / (df + 0.5)));
			const norm = k1 * (1 - b + (b * d.tokens.length) / avg);
			s = Math.fround(s + Math.fround(idf * (tf / (norm + tf))));
		}
		if (s > 0) out.push({ id: d.id, score: s });
	}
	return out.sort((a, b) => b.score - a.score || a.id - b.id);
}

// Give the other writer the next manifest slot, after the first writer encoded its objects.
function race(store: MemoryBlobStore, other: () => Promise<unknown>) {
	const put = store.put.bind(store);
	store.put = async (key, data, opts) => {
		if (key.includes("/manifest.")) {
			store.put = put;
			await other();
		}
		return put(key, data, opts);
	};
}

describe("lexical-only generation", () => {
	it("rebuilds postings after losing the first upsert to a tokenizer change", async () => {
		const store = new MemoryBlobStore();
		await createLexicalGeneration({ store, gen: "race", lex: { tokenizer: { stopwords: "en" } } });
		const ix = await thread.open({ store, cache: false });
		const other = await thread.open({ store, cache: false });
		race(store, () => other.configureLexical({ tokenizer: { stopwords: null } }));
		expect((await ix.upsert({ ids: [1], texts: ["the cat"] })).conflicts).toBe(1);
		expect((await ix.lexicalSearch("the", 5)).hits.map(h => h.id)).toEqual([1]);
		ix.close();
		other.close();
	});

	it.each(["delete", "missing", "truncated", "empty"])("checks the winning delete on a compaction retry (%s)", async mode => {
		const store = new MemoryBlobStore();
		await createLexicalGeneration({ store, gen: "race", lex: { text: true } });
		const ix = await thread.open({ store, cache: false });
		await ix.upsert({ keys: ["a"], texts: ["galaxy"] });
		await ix.upsert({ keys: ["b"], texts: ["galaxy"] });
		const other = await thread.open({ store, cache: false });
		race(store, async () => {
			const { key } = await other.deleteKeys(["a"]);
			if (mode === "missing") await store.delete(key);
			if (mode === "truncated" || mode === "empty") await store.put(key, new Uint8Array(mode === "empty" ? 0 : 3));
		});
		if (mode === "delete") {
			expect((await ix.compactSegments()).conflicts).toBe(1);
			expect((await ix.resolveKeys(["a"])).ids.size).toBe(0);
			expect((await ix.lexicalSearch("galaxy", 5)).hits.map(h => h.id)).toEqual([1]);
		} else {
			await expect(ix.compactSegments({ maxInputBytes: 1 << 20 })).rejects.toMatchObject({ status: mode === "missing" ? 404 : 500 });
		}
		ix.close();
		other.close();
	});

	it("bounds compaction input and preserves newer replacements after a cold reopen", async () => {
		const store = new MemoryBlobStore();
		await createLexicalGeneration({ store, gen: "bounded", lex: { docs: true, text: true } });
		const ix = await thread.open({ store, cache: false, refreshInterval: 0 });
		await ix.upsert({ keys: ["a"], texts: ["old apple"] });
		await ix.upsert({ keys: ["b"], texts: ["banana"] });
		await ix.upsert({ keys: ["a"], texts: ["new apple"] });
		await ix.upsert({ keys: ["c"], texts: ["cherry"] });
		const before = ix.segments;
		const budget = before[0].bytes + before[1].bytes + (ix.manifest.tombstones ?? []).reduce((n, t) => n + t.count * 4, 0);
		const merged = await ix.compactSegments({ maxInputBytes: budget });
		expect(merged.merged).toBe(2);
		expect(merged.readBytes).toBeLessThanOrEqual(budget);
		expect(ix.segments.length).toBe(3);
		expect(ix.segments.slice(1).map((s) => s.key)).toEqual(before.slice(2).map((s) => s.key));
		ix.close();
		const cold = await thread.open({ store, cache: false, refreshInterval: 0 });
		const got = (await cold.get(["a", "b", "c"], { text: true })).records;
		expect(got.get("a")?.text).toBe("new apple");
		expect(got.get("b")?.text).toBe("banana");
		expect(got.get("c")?.text).toBe("cherry");
		expect((await cold.compactSegments({ maxInputBytes: 1 })).merged).toBe(0);
		cold.close();
	});

	it("leaves the sets newer than a bounded run to the readers, so an older copy of a key stays hidden", async () => {
		const store = new MemoryBlobStore();
		await createLexicalGeneration({ store, gen: "moved", lex: { docs: true, text: true } });
		const ix = await thread.open({ store, cache: false, refreshInterval: 0 });
		const long = Array.from({ length: 400 }, (_, i) => `word${i}`).join(" ");
		await ix.upsert({ ids: [1], keys: ["k"], texts: [long] });
		await ix.upsert({ ids: [2], keys: ["k"], texts: ["second copy of k"] });
		await ix.upsert({ ids: [3], keys: ["x"], texts: ["the document x"] });
		const segs = ix.segments;
		const budget = segs[1].bytes + segs[2].bytes + 4 * 4 + 64;
		await ix.upsert({ ids: [2], keys: ["j"], texts: [long] });
		const ids = async () => [...(await ix.resolveKeys(["k", "x", "j"])).ids.entries()].sort();
		expect(await ids()).toEqual([["j", 2], ["x", 3]]);
		expect((await ix.compactSegments({ maxInputBytes: budget })).merged).toBe(2);
		expect(await ids()).toEqual([["j", 2], ["x", 3]]);
		await ix.compactSegments();
		expect(await ids()).toEqual([["j", 2], ["x", 3]]);
		ix.close();
	});

	it("does not merge a bounded run that would expose an older copy of a key before it", async () => {
		const store = new MemoryBlobStore();
		await createLexicalGeneration({ store, gen: "prefix", lex: { docs: true, text: true } });
		const ix = await thread.open({ store, cache: false, refreshInterval: 0 });
		const ids = async () => [...(await ix.resolveKeys(["k", "x", "j"])).ids.entries()].sort();
		const fit = (from: number) => ix.segments.slice(from, from + 2).reduce((n, s) => n + s.bytes, 0) + (ix.manifest.tombstones ?? []).reduce((n, t) => n + t.count * 4, 0);
		await ix.upsert({ ids: [1], keys: ["k"], texts: [Array.from({ length: 400 }, (_, i) => `word${i}`).join(" ")] });
		await ix.upsert({ ids: [2], keys: ["k"], texts: ["second"] });
		await ix.upsert({ ids: [2], keys: ["j"], texts: ["moved"] });
		// The newest set of the run hides k -> 2, so the merge would leave k out, and k -> 1 would resolve again.
		const r = await ix.compactSegments({ maxInputBytes: fit(1) });
		expect([r.merged, r.key, ix.segments.length]).toEqual([0, null, 3]);
		expect(await ids()).toEqual([["j", 2]]);
		// The next run is safe.
		await ix.upsert({ ids: [3], keys: ["x"], texts: ["other"] });
		expect((await ix.compactSegments({ maxInputBytes: fit(2) })).merged).toBe(2);
		expect(await ids()).toEqual([["j", 2], ["x", 3]]);
		await ix.compactSegments();
		expect(await ids()).toEqual([["j", 2], ["x", 3]]);
		ix.close();
	});

	it("creates, upserts texts, searches by text with corpus-wide scores across segments, resolves docs", async () => {
		const store = new MemoryBlobStore();
		const created = await createLexicalGeneration({ store, gen: "lx", lex: { text: true, bucketTerms: 4, bucketDocs: 2 } });
		expect(created.rev).toBe(0);
		const index = await thread.open({ store, cache: false });
		expect(index.gen).toBe("lx");
		expect(index.hasDense).toBe(false);
		expect(index.lexConfig?.k1).toBe(1.2);
		await expect(index.query(new Float32Array(4))).rejects.toThrow(/no dense index/);
		await expect(index.search({ text: "x", vector: new Float32Array(4) })).rejects.toThrow(/no dense index/);

		// two upserts = two segments; tokens of the query stem like the documents ("deployment" -> "deploy")
		const first = DOCS.slice(0, 3);
		const second = DOCS.slice(3);
		const up1 = await index.upsert({ ids: first.map((d) => d.id), texts: first.map((d) => d.text), metas: first.map((d) => d.meta) });
		expect(up1.rev).toBe(1);
		expect(up1.keys.segment).toBe("idx/lx/seg/1.thread");
		expect(up1.keys.delta).toBeNull();
		expect(up1.keys.tombstones).toBe("idx/lx/tombstones.1.u32");
		const up2 = await index.upsert({ ids: second.map((d) => d.id), texts: second.map((d) => d.text), metas: second.map((d) => d.meta), replace: false });
		expect(up2.rev).toBe(2);
		expect(up2.keys.segment).toBe("idx/lx/seg/2.thread");
		expect(up2.keys.tombstones).toBeNull();
		expect(index.segments.length).toBe(2);
		expect(index.segments.map((s) => s.addedRev)).toEqual([1, 2]);

		const tokens = await index.tokenize("Deployment retries");
		expect(tokens).toEqual(["deploy", "retri"]);
		const res = await index.search({ text: "deployment retries", topK: 5, docs: "text" });
		expect(res.mode).toBe("lexical");
		expect(res.hits.map((h) => h.id)).toEqual([3, 10]);
		expect(res.hits[0].lexical?.rank).toBe(1);
		expect(res.hits[0].doc).toEqual({ id: 3, meta: "Retry notes", attrs: 0, text: DOCS[1].text });
		expect(res.hits[1].doc?.meta).toBe(JSON.stringify({ title: "Deploy failure" }));
		expect(res.lexical?.tokens).toEqual(["deploy", "retri"]);
		expect(res.lexical?.found).toBe(2);
		expect(res.lexical?.stats.segments).toBe(2);
		expect(res.lexical?.stats.numDocs).toBe(6);
		expect(res.lexical?.stats.io.rounds).toBeGreaterThanOrEqual(0); // tiny segments are resident after open

		// scores equal the reference over the whole corpus although the documents sit in two segments
		const tok = new w.LexTokenizer("{}");
		const corpus = DOCS.map((d) => ({ id: d.id, tokens: tok.tokenize(d.text) }));
		for (const q of ["galaxy budget", "deployment", "budget review galaxy nothing", "zebra"]) {
			const want = referenceBm25(corpus, tok.tokenize(q)).slice(0, 10);
			const got = await index.lexicalSearch(q, 10);
			expect(got.hits.map((h) => h.id)).toEqual(want.map((x) => x.id));
			got.hits.forEach((h, i) => expect(h.score).toBeCloseTo(want[i].score, 6));
		}
		tok.free();

		// docs: unknown ids are absent, the empty document has an entry
		const d = await index.docs([7, 12345, 42], { text: true });
		expect(d.docs.get(7)).toEqual({ id: 7, meta: "empty", attrs: 0, text: "" });
		expect(d.docs.has(12345)).toBe(false);
		expect(d.docs.get(42)?.meta).toBe("Galaxy");

		// a second handle sees the segments after refresh
		const other = await thread.open({ store, cache: false, refreshInterval: 0 });
		expect(other.rev).toBe(2);
		expect((await other.search({ text: "galaxy" })).hits.map((h) => h.id)).toEqual([42, 1000]);

		// replace id 3 with new text and metadata: the old copy is hidden by the tombstone set
		const up3 = await index.upsert({ ids: [3], texts: ["Completely different content about zebras"], metas: ["Zebra"] });
		expect(up3.rev).toBe(3);
		const r3 = await index.search({ text: "retry deployment", docs: true });
		expect(r3.hits.map((h) => h.id)).toEqual([10]);
		const z = await index.search({ text: "zebras", docs: true });
		expect(z.hits.map((h) => h.id)).toEqual([3]);
		expect(z.hits[0].doc?.meta).toBe("Zebra");
		// delete 1000: gone from search and docs
		await index.delete([1000]);
		expect((await index.search({ text: "budget" })).hits.map((h) => h.id)).toEqual([42, 10]);
		expect((await index.docs([1000])).docs.size).toBe(0);
		expect(index.segments.length).toBe(3);
		expect(index.manifest.tombstones?.length).toBe(3);

		// compaction: one base segment, same answers, replaced/deleted documents gone for good
		const before = await index.search({ text: "budget galaxy deployment zebras", topK: 10, docs: "text" });
		const c = await index.compactSegments();
		expect(c.merged).toBe(3);
		expect(c.key).toBe("idx/lx/seg/base.5.thread");
		expect(c.count).toBe(5); // 10, 3, 42, 7, 99
		expect(index.rev).toBe(5);
		expect(index.segments.length).toBe(1);
		expect(index.segments[0].base).toBe(true);
		const after = await index.search({ text: "budget galaxy deployment zebras", topK: 10, docs: "text" });
		expect(after.hits.map((h) => [h.id, h.doc?.meta, h.doc?.text])).toEqual(before.hits.map((h) => [h.id, h.doc?.meta, h.doc?.text]));
		// Before the compaction the replaced and deleted copies still counted in N and avg_len (as Lucene's deleted
		// documents do); afterwards the scores equal a fresh index over the live documents.
		expect(before.lexical?.stats.numDocs).toBe(7); // 3 + 3 + 1 (the replacement), dead copies included
		expect(after.lexical?.stats.numDocs).toBe(4); // the empty document 7 has no postings and leaves the lexical count
		const tok2 = new w.LexTokenizer("{}");
		const live = [
			{ id: 10, tokens: tok2.tokenize(DOCS[0].text) },
			{ id: 3, tokens: tok2.tokenize("Completely different content about zebras") },
			{ id: 42, tokens: tok2.tokenize(DOCS[3].text) },
			{ id: 99, tokens: tok2.tokenize(DOCS[5].text) },
		];
		const want = referenceBm25(live, tok2.tokenize("budget galaxy deployment zebras"));
		tok2.free();
		expect(after.hits.map((h) => h.id)).toEqual(want.map((x) => x.id));
		after.hits.forEach((h, i) => expect(h.score).toBeCloseTo(want[i].score, 6));
		// a second compaction is a no-op (one segment, no newer tombstone set)
		const c2 = await index.compactSegments();
		expect(c2.merged).toBe(0);
		expect(c2.rev).toBe(5);
		// the other handle follows
		expect(await other.refresh()).toBe(true);
		expect((await other.search({ text: "zebras" })).hits.map((h) => h.id)).toEqual([3]);
		// the tokenizer of a generation with segments is frozen; other knobs may change
		await expect(index.configureLexical({ tokenizer: { stemmer: null }, text: true })).rejects.toThrow(/tokenizer/);
		await index.configureLexical({ text: true, bucketTerms: 64 });
		expect(index.lexConfig?.bucketTerms).toBe(64);
		index.close();
		other.close();
		await expect(index.search({ text: "x" })).rejects.toThrow(/closed/);
	});

	it("rejects bad input", async () => {
		const store = new MemoryBlobStore();
		await createLexicalGeneration({ store, gen: "lb", lex: {} });
		await expect(createLexicalGeneration({ store, gen: "lb", lex: {} })).rejects.toThrow(/exists/);
		const index = await thread.open({ store, cache: false });
		await expect(index.upsert({ ids: [1], texts: ["a", "b"] })).rejects.toThrow(/texts/);
		await expect(index.upsert({ ids: [1, 1], texts: ["a", "b"] })).rejects.toThrow(/duplicate/);
		await expect(index.upsert({ ids: [1] })).rejects.toThrow(/needs/);
		await expect(index.upsert({ ids: [1], vectors: [[1, 0]] })).rejects.toThrow(/no dense index/);
		await expect(index.search({})).rejects.toThrow(/text, a vector/);
		await expect(index.configureLexical({ lengths: "fuzzy" as "exact" })).rejects.toThrow(/lengths/);
		await expect(index.configureLexical({ tokenizer: { stemmer: "klingon" } })).rejects.toThrow(/stemmer/);
		// a query with only unknown terms is empty, not an error; an empty text is rejected
		await index.upsert({ ids: [1], texts: ["hello world"] });
		expect((await index.search({ text: "zzz" })).hits).toEqual([]);
		await expect(index.search({ text: "   " })).rejects.toThrow(/text, a vector/);
		index.close();
	});
});

describe("hybrid search on a dense generation", () => {
	it("configures lexical, upserts vectors + texts, fuses with RRF, survives a reset", async () => {
		const b = await buildGen("gh", 3);
		const index = await thread.open({ store: b.store, cache: false });
		expect(index.lexConfig).toBeNull();
		await expect(index.search({ text: "x" })).rejects.toThrow(/configureLexical/);
		const cfg = await index.configureLexical({ lengths: "byte", docs: true, text: false, defaults: { rrfK: 10, weights: { dense: 1, lexical: 0.5 } } });
		expect(cfg.rev).toBe(1);
		expect(index.lexConfig?.lengths).toBe("byte");
		// dense queries are unaffected by the configuration
		expect((await index.query(b.vectors.subarray(0, 16), { nprobe: 8 })).hits[0].id).toBe(0);

		// 1000..1003 get vectors and texts; 2000 text only (lexical-only document in a dense generation)
		const r = rng(5);
		const fresh = unitRows(4, b.dim, r);
		const up = await index.upsert({
			ids: [1000, 1001, 1002, 1003],
			vectors: fresh,
			texts: ["alpha bravo charlie", "alpha bravo", "charlie delta", "echo foxtrot"],
			metas: ["A", "B", "C", "D"],
			attrs: [1, 2, 3, 4],
		});
		expect(up.keys.delta).toBe("idx/gh/delta/1.vibd");
		expect(up.keys.segment).toBe("idx/gh/seg/1.thread");
		expect(up.cells.length).toBe(4);
		const textOnly = await index.upsert({ ids: [2000], texts: ["alpha alpha alpha"], metas: ["text only"] });
		expect(textOnly.keys.delta).toBeNull();
		expect(textOnly.keys.segment).toBe("idx/gh/seg/2.thread");

		// lexical alone
		const lex = await index.search({ text: "alpha", docs: true });
		expect(lex.mode).toBe("lexical");
		expect(lex.hits.map((h) => h.id)).toEqual([2000, 1001, 1000]);
		expect(lex.hits[0].doc?.meta).toBe("text only");
		expect(lex.hits[0].doc?.text).toBeUndefined();
		// dense alone through search()
		const den = await index.search({ vector: fresh.subarray(0, 16), topK: 3, dense: { nprobe: 8 } });
		expect(den.mode).toBe("dense");
		expect(den.hits[0].id).toBe(1000);
		expect(den.hits[0].dense?.rank).toBe(1);
		// hybrid: the fused order is RRF over the two lists with the manifest's rrfK and weights
		const hy = await index.search({ text: "alpha bravo", vector: fresh.subarray(16, 32), topK: 5, dense: { nprobe: 8 }, docs: true });
		expect(hy.mode).toBe("hybrid");
		expect(hy.params).toEqual({ topK: 5, recallK: 50, rrfK: 10, weights: { dense: 1, lexical: 0.5 } });
		const fused = referenceRrf(
			[
				[1, hy.dense!.hits.map((h) => h.id)],
				[0.5, hy.lexical!.hits.map((h) => h.id)],
			],
			10,
			5,
		);
		expect(hy.hits.map((h) => h.id)).toEqual(fused.ids);
		hy.hits.forEach((h, i) => expect(h.score).toBe(fused.scores[i]));
		expect(hy.hits[0].id).toBe(1001); // first in both lists
		expect(hy.hits[0].dense?.rank).toBe(1);
		expect(hy.hits[0].lexical?.rank).toBe(1);
		expect(hy.hits[0].doc?.meta).toBe("B");
		// a dense-only hit (a base vector) has no docs entry: doc is null
		const baseHit = hy.hits.find((h) => h.id < 1000);
		expect(baseHit?.doc).toBeNull();
		expect(baseHit?.lexical).toBeUndefined();
		// explicit weights / rrfK override the manifest defaults
		const hy2 = await index.search({ text: "alpha bravo", vector: fresh.subarray(16, 32), topK: 3, rrfK: 60, weights: { lexical: 2 }, recallK: 100, dense: { nprobe: 8 } });
		expect(hy2.params).toEqual({ topK: 3, recallK: 100, rrfK: 60, weights: { dense: 1, lexical: 2 } });

		// delete 1001 everywhere; replace 1000's text only (its vector copy stays... no: replace tombstones every copy)
		await index.delete([1001]);
		// 1000 holds both terms; 2000 only "alpha" (saturated tf)
		expect((await index.search({ text: "alpha bravo" })).hits.map((h) => h.id)).toEqual([1000, 2000]);
		expect((await index.query(fresh.subarray(16, 32), { topK: 1, nprobe: 8 })).hits[0].id).not.toBe(1001);
		await index.upsert({ ids: [1000], vectors: fresh.subarray(0, 16), texts: ["golf hotel"], metas: ["A2"] });
		expect((await index.search({ text: "alpha" })).hits.map((h) => h.id)).toEqual([2000]);
		const golf = await index.search({ text: "golf", vector: fresh.subarray(0, 16), docs: true, dense: { nprobe: 8 } });
		expect(golf.hits[0].id).toBe(1000);
		expect(golf.hits[0].doc?.meta).toBe("A2");

		// compaction of the segments keeps the dense deltas and tombstone sets as they are
		const c = await index.compactSegments();
		expect(c.merged).toBe(3);
		expect(index.manifest.deltas?.length).toBe(2); // the text-only upsert wrote no delta
		expect(index.manifest.tombstones?.length).toBe(4);
		expect((await index.search({ text: "golf hotel", docs: true })).hits.map((h) => [h.id, h.doc?.meta])).toEqual([[1000, "A2"]]);
		expect((await index.docs([1001, 2000])).docs.size).toBe(1);

		// wasm reset: the lexical readers are rebuilt
		thread.reset("test");
		const again = await index.search({ text: "alpha", vector: fresh.subarray(0, 16), dense: { nprobe: 8 }, docs: true, weights: { lexical: 1 } });
		expect(again.hits.map((h) => h.id)).toContain(2000);
		expect(again.hits.map((h) => h.id)).toContain(1000);
		index.close();
	});

	it("attribute filters on the lexical list, hybrid search and docs", async () => {
		const b = await buildGen("gl", 3);
		const index = await thread.open({ store: b.store, cache: false });
		await index.configureLexical({ text: true });
		await index.configureAttrs({ lang: { values: ["en", "fr"] }, public: "bool" });
		const fresh = unitRows(4, b.dim, rng(8));
		await index.upsert({
			ids: [1000, 1001, 1002, 1003],
			vectors: fresh,
			texts: ["alpha bravo", "alpha bravo charlie", "alpha", "alpha bravo delta"],
			metas: ["A", "B", "C", "D"],
			attrs: [{ lang: "en", public: true }, { lang: "fr", public: true }, { lang: "en" }, { lang: "fr" }],
		});
		// a text-only document carries attrs too (they live in the docs store)
		await index.upsert({ ids: [2000], texts: ["alpha alpha alpha bravo"], metas: ["T"], attrs: [{ lang: "en", public: true }] });
		const all = await index.search({ text: "alpha bravo", topK: 10 });
		expect(all.hits.map((h) => h.id)).toEqual([1000, 2000, 1001, 1003, 1002]);
		const en = await index.search({ text: "alpha bravo", topK: 10, filter: { lang: "en" }, docs: true });
		expect(en.hits.map((h) => h.id)).toEqual([1000, 2000, 1002]);
		expect(en.hits.map((h) => index.unpackAttrs(h.doc!.attrs).lang)).toEqual(["en", "en", "en"]);
		expect(en.lexical?.stats.filterDropped).toBe(2);
		expect(en.lexical?.stats.depth).toBe(40);
		const pubFr = await index.search({ text: "alpha", topK: 2, filter: { public: true, lang: "fr" } });
		expect(pubFr.hits.map((h) => h.id)).toEqual([1001]);
		// the list deepens until k match: with a depth of 1 the first round sees one candidate (1000), which fails
		const deep = await index.lexicalSearch("alpha bravo", 2, { filter: index.compileFilter({ lang: "fr" }), filterDepth: 1 });
		expect(deep.hits.map((h) => h.id)).toEqual([1001, 1003]);
		expect(deep.stats.depth).toBe(8);
		expect((await index.lexicalSearch("alpha", 1, { filter: index.compileFilter({ lang: "fr" }), filterDepth: 1, maxDepth: 1 })).hits).toEqual([]); // depth is never below k; capped at 1 here
		// hybrid: both lists filtered, so the fused result holds only matching ids; docs carry the word
		const hy = await index.search({ text: "alpha bravo", vector: fresh.subarray(0, 16), topK: 5, dense: { nprobe: 8 }, filter: { lang: "fr" }, docs: true });
		expect(hy.mode).toBe("hybrid");
		expect(hy.hits.map((h) => h.id).sort()).toEqual([1001, 1003]);
		expect(hy.hits.every((h) => index.unpackAttrs(h.doc!.attrs).lang === "fr")).toBe(true);
		expect(hy.dense!.hits.every((h) => h.id === 1001 || h.id === 1003)).toBe(true);
		expect(hy.lexical!.hits.map((h) => h.id)).toEqual([1001, 1003]);
		// dense-only through search(), filtered by a bool
		const pub = await index.search({ vector: fresh.subarray(0, 16), topK: 5, dense: { nprobe: 8 }, filter: { public: true } });
		expect(pub.hits.map((h) => h.id).sort()).toEqual([1000, 1001]);
		// docs() returns the word; a replace rewrites it (newest copy wins) and a compaction keeps it
		expect((await index.docs([1002, 2000])).docs.get(2000)?.attrs).toBe(index.packAttrs({ lang: "en", public: true }));
		await index.upsert({ ids: [1002], texts: ["alpha"], metas: ["C2"], attrs: [{ lang: "fr", public: true }] });
		expect((await index.search({ text: "alpha", topK: 10, filter: { lang: "fr", public: true } })).hits.map((h) => h.id).sort()).toEqual([1001, 1002]);
		await index.compactSegments();
		expect((await index.search({ text: "alpha", topK: 10, filter: { lang: "fr", public: true } })).hits.map((h) => h.id).sort()).toEqual([1001, 1002]);
		expect((await index.docs([1002])).docs.get(1002)).toMatchObject({ meta: "C2", attrs: index.packAttrs({ lang: "fr", public: true }) });
		index.close();
	});

	it("manifest round trip: segments, lex config and change records", async () => {
		const b = await buildGen("gm", 2);
		const index = await thread.open({ store: b.store, cache: false });
		await index.configureLexical({});
		await index.upsert({ ids: [5000], texts: ["some text"], metas: ["m"] });
		const m = JSON.parse(new TextDecoder().decode((await b.store.get(keys.manifest("gm", 2)))!)) as Manifest;
		expect(m.lex).toEqual({});
		expect(m.segments).toEqual([{ seq: 1, key: "idx/gm/seg/1.thread", addedRev: 2, count: 1, bytes: expect.any(Number), lex: true, docs: true, text: false, replaces: true }]);
		expect(m.change).toMatchObject({ op: "upsert", dense: false, lexical: true });
		expect(m.nextSeq).toBe(2);
		// the segment object is a container whose meta records the tokenizer and counts
		const meta = JSON.parse(w.segment_meta((await b.store.get("idx/gm/seg/1.thread"))!)) as { format: string; tokenizer: { stemmer: string }; lex: { num_docs: number }; docs: { n: number } };
		expect(meta.format).toBe("thread-seg");
		expect(meta.tokenizer.stemmer).toBe("english");
		expect(meta.lex.num_docs).toBe(1);
		expect(meta.docs.n).toBe(1);
		index.close();
	});
});

describe("LexSegment paging", () => {
	it("opens with a handful of fetches and searches in two rounds per call; MissingRanges is structured", async () => {
		const store = new MemoryBlobStore();
		const job = new w.SegmentJob("{}", 1.2, 0.75, "exact", 4, true, true, 4, false, 0);
		const rows: string[] = [];
		// a wide vocabulary, so the buckets and lists of one query are a small part of the sections
		for (let i = 0; i < 3000; i++) {
			rows.push(`document number ${i} talks about topic${i % 170} and theme${i % 50} with word${i} and item${(i * 7) % 1000} filler`);
			job.add(i * 3, rows[i], `meta ${i}`);
		}
		const bytes = job.finish();
		await store.put("seg", bytes);
		const trace = { reads: 0, hits: 0, misses: 0, r206: 0, r200: 0, bytes: 0 };
		const io = { rounds: 0, ranges: 0, bytes: 0 };
		const seg = await LexSegment.open(w, store, { seq: 1, key: "seg", addedRev: 1, count: 200, bytes: bytes.byteLength, lex: true, docs: true, text: true }, thread.epoch, io, trace, { fillBytes: 0 });
		expect(seg.hasLex && seg.hasDocs).toBe(true);
		expect(seg.info?.numDocs).toBe(3000);
		expect(seg.info?.lengths).toBe("exact");
		expect(seg.info?.docs?.hasText).toBe(true);
		expect(io.rounds).toBeLessThanOrEqual(4);
		expect(io.bytes).toBeLessThan(bytes.byteLength / 4);
		const opened = io.bytes;
		// a search: lookup (one round) then search (one round)
		const q = { rounds: 0, ranges: 0, bytes: 0 };
		const infos = await seg.run(() => seg.reader.lookup(["topic3", "theme1", "nope"]), q, trace);
		expect(infos.length).toBe(9);
		expect(infos[0]).toBeGreaterThan(0);
		expect(infos[6]).toBe(-1);
		expect(q.rounds).toBe(1);
		const hits = await seg.run(() => seg.reader.search(infos, Float64Array.from([infos[0], infos[3], 0]), Float32Array.from([1, 1, 1]), 3000, seg.info!.totalLen, 1.2, 0.75, 5, new Uint8Array(0), new Uint8Array(0)), q, trace);
		expect(q.rounds).toBe(2);
		expect(new DataView(hits.buffer, hits.byteOffset).getUint32(0, true)).toBe(5);
		expect(q.bytes).toBeLessThan(bytes.byteLength / 4);
		// warm: the same call needs no fetch
		const q2 = { rounds: 0, ranges: 0, bytes: 0 };
		await seg.run(() => seg.reader.lookup(["topic3"]), q2, trace);
		expect(q2.rounds).toBe(0);
		// a raw MissingRanges error carries the ranges
		const cold = new w.SegmentReader(bytes.byteLength);
		try {
			cold.open();
			expect.unreachable();
		} catch (e) {
			expect(isMissingRanges(e)).toBe(true);
			if (isMissingRanges(e)) expect(e.ranges[0]).toEqual({ offset: 0, len: expect.any(Number) });
		}
		cold.free();
		// docs: entries then texts
		const d = { rounds: 0, ranges: 0, bytes: 0 };
		const got = (await seg.run(() => seg.reader.docs_get(Uint32Array.from([3, 4, 8997]), true), d, trace)) as ({ id: number; meta: string; text: string } | null)[];
		expect(got[0]).toEqual({ id: 3, meta: "meta 1", text: rows[1], attrs: 0 });
		expect(got[1]).toBeNull();
		expect(got[2]?.meta).toBe("meta 2999");
		expect(d.rounds).toBeLessThanOrEqual(2);
		expect(seg.heldBytes()).toBeGreaterThan(opened);
		seg.free();
		expect(() => new ThreadError("x")).not.toThrow();
	});

	it("lazy open defers docs/keys until needed and coalesces postings header into search", async () => {
		const store = new MemoryBlobStore();
		const job = new w.SegmentJob("{}", 1.2, 0.75, "exact", 4, true, true, 4, false, 0);
		for (let i = 0; i < 600; i++) job.add(i * 2, `doc ${i} alpha${i % 30} beta${i % 15}`, `meta ${i}`);
		const bytes = job.finish();
		await store.put("seg-lazy", bytes);
		const io = { rounds: 0, ranges: 0, bytes: 0 };
		const seg = await LexSegment.open(w, store, { seq: 1, key: "seg-lazy", addedRev: 1, count: 600, bytes: bytes.byteLength, lex: true, docs: true, text: true }, thread.epoch, io, undefined, { fillBytes: 0, lazy: true });
		expect(seg.info?.numDocs).toBe(600);
		expect(io.rounds).toBeLessThanOrEqual(2);
		const q = { rounds: 0, ranges: 0, bytes: 0 };
		const infos = await seg.run(() => seg.reader.lookup(["alpha5", "beta3"]), q);
		const hits = await seg.run(() => seg.reader.search(infos, Float64Array.from([infos[0], infos[3]]), Float32Array.from([1, 1]), 600, seg.info!.totalLen, 1.2, 0.75, 5, new Uint8Array(0), new Uint8Array(0)), q);
		expect(new DataView(hits.buffer, hits.byteOffset).getUint32(0, true)).toBe(5);
		// Postings header rides with posting lists: lookup + search take at most 2 rounds total.
		expect(q.rounds).toBeLessThanOrEqual(2);
		const d = { rounds: 0, ranges: 0, bytes: 0 };
		await seg.ensureDocs(d);
		const got = (await seg.run(() => seg.reader.docs_get(Uint32Array.of(0, 10), true), d)) as ({ id: number; meta: string; text: string } | null)[];
		expect(got[0]?.meta).toBe("meta 0");
		expect(got[1]?.meta).toBe("meta 5");
		seg.free();
	});

	it("hybrid search overlaps embed with lexical and prefetches docs accurately", async () => {
		const b = await buildGen("ov", 2, { n: 20, dim: 8 });
		const index = await thread.open({ store: b.store, cache: false, refreshInterval: 0 });
		await index.configureLexical({ text: true });
		const r = rng(11);
		const vecs = unitRows(12, b.dim, r);
		const texts = Array.from({ length: 12 }, (_, i) => `item${i} shared ${i < 6 ? "alpha" : "beta"}`);
		await index.upsert({
			ids: Array.from({ length: 12 }, (_, i) => 100 + i),
			vectors: Array.from({ length: 12 }, (_, i) => vecs.subarray(i * b.dim, (i + 1) * b.dim)),
			texts,
			metas: texts.map((_, i) => `m-${i}`),
		});
		// Open a handle with a slow embedder that records whether lexical ran before embed finished.
		let lexicalSawReadBeforeEmbedDone = false;
		let embedResolved = false;
		const spyingStore = Object.assign(Object.create(b.store), {
			get: async (key: string, range?: { offset: number; length: number }, opts?: unknown) => {
				if (key.includes("/seg/") && !embedResolved) lexicalSawReadBeforeEmbedDone = true;
				return b.store.get(key, range, opts as never);
			},
			getRanges: async (key: string, ranges: { offset: number; length: number }[], opts?: unknown) => {
				if (key.includes("/seg/") && !embedResolved) lexicalSawReadBeforeEmbedDone = true;
				return b.store.getRanges(key, ranges, opts as never);
			},
		});
		// Configure a custom embedding model on the manifest to exercise `willEmbed`.
		const mKey = keys.manifest("ov", index.rev);
		const rawM = JSON.parse(new TextDecoder().decode((await b.store.get(mKey))!)) as Record<string, unknown>;
		rawM.embedding = { provider: "custom", model: "test-8d", dim: b.dim };
		await b.store.put(mKey, JSON.stringify(rawM));
		const cur = JSON.parse(new TextDecoder().decode((await b.store.get(keys.current()))!)) as Record<string, unknown>;
		cur.manifest = rawM;
		await b.store.put(keys.current(), JSON.stringify(cur));

		const qVec = vecs.subarray(0, b.dim);
		const slowIx = await thread.open({
			store: spyingStore,
			cache: false,
			refreshInterval: 0,
			embed: async () => {
				await new Promise((res) => setTimeout(res, 25));
				embedResolved = true;
				return [qVec];
			},
		});
		const overlapped = await slowIx.search({ text: "alpha item0", topK: 5, docs: "text" });
		const direct = await index.search({ text: "alpha item0", vector: qVec, topK: 5, docs: "text" });
		expect(lexicalSawReadBeforeEmbedDone).toBe(true);
		expect(overlapped.hits).toEqual(direct.hits);
		slowIx.close();
		index.close();
	});

	it("segHint avoids reading docs from unrelated newer segments on multi-segment keyword search", async () => {
		const store = new MemoryBlobStore();
		await createLexicalGeneration({ store, gen: "sh", lex: { docs: true, text: true } });
		const ix = await thread.open({ store, cache: false, refreshInterval: 0 });
		await ix.upsert({ ids: [1, 2], texts: ["uniquealpha term", "other"], metas: ["m1", "m2"] });
		await ix.upsert({ ids: [3, 4], texts: ["unrelated beta", "unrelated gamma"], metas: ["m3", "m4"] });
		await ix.upsert({ ids: [5, 6], texts: ["unrelated delta", "unrelated epsilon"], metas: ["m5", "m6"] });
		const refs = ix.segments;
		const cfg = ix.lexConfig!;
		const tomb = ix.revision.tomb;
		ix.close();

		const { LexIndex, segHintOf } = await import("../src/lex.js");
		const segReads = new Map<string, number>();
		const spy = Object.assign(Object.create(store), {
			get: async (key: string, range?: { offset: number; length: number }, opts?: unknown) => {
				if (key.includes("/seg/")) segReads.set(key, (segReads.get(key) ?? 0) + 1);
				return store.get(key, range, opts as never);
			},
			getRanges: async (key: string, ranges: { offset: number; length: number }[], opts?: unknown) => {
				if (key.includes("/seg/")) segReads.set(key, (segReads.get(key) ?? 0) + 1);
				return store.getRanges(key, ranges, opts as never);
			},
		});
		const openIo = { rounds: 0, ranges: 0, bytes: 0 };
		const segs = await Promise.all(refs.map(async (ref) => ({ ref, seg: await LexSegment.open(w, spy, ref, thread.epoch, openIo, undefined, { lazy: true, fillBytes: 0 }) })));
		const lex = new LexIndex(w, cfg, segs, tomb);
		const res = await lex.search("uniquealpha", 5);
		expect(res.hits.map((h) => h.id)).toEqual([1]);
		const beforeDocs2 = segReads.get("idx/sh/seg/2.thread") ?? 0;
		const beforeDocs3 = segReads.get("idx/sh/seg/3.thread") ?? 0;
		const got = await lex.docs([1], { text: true, segHint: segHintOf(res) });
		expect(got.docs.get(1)).toEqual({ id: 1, meta: "m1", attrs: 0, text: "uniquealpha term" });
		// Unrelated newer segments must not be touched during hinted docs resolution.
		expect(segReads.get("idx/sh/seg/2.thread") ?? 0).toBe(beforeDocs2);
		expect(segReads.get("idx/sh/seg/3.thread") ?? 0).toBe(beforeDocs3);
		lex.free();
		for (const s of segs) s.seg.free();
	});

	it("pins hybrid search to one revision across concurrent writes and compaction during embed", async () => {
		const b = await buildGen("pin", 2, { n: 20, dim: 8 });
		const ix = await thread.open({ store: b.store, cache: false, refreshInterval: 0 });
		await ix.configureLexical({ text: true });
		const r = rng(19);
		const vecs = unitRows(4, b.dim, r);
		await ix.upsert({ ids: [1], vectors: [vecs.subarray(0, b.dim)], texts: ["alpha one"], metas: ["m1"] });
		await ix.upsert({ ids: [2], vectors: [vecs.subarray(b.dim, 2 * b.dim)], texts: ["beta two"], metas: ["m2"] });
		await ix.upsert({ ids: [7], vectors: [vecs.subarray(2 * b.dim, 3 * b.dim)], texts: ["alpha seven"], metas: ["m7"] });
		// Add custom embedding config to the head manifest.
		const mKey = keys.manifest("pin", ix.rev);
		const rawM = JSON.parse(new TextDecoder().decode((await b.store.get(mKey))!)) as Record<string, unknown>;
		rawM.embedding = { provider: "custom", model: "test-8d", dim: b.dim };
		await b.store.put(mKey, JSON.stringify(rawM));
		const cur = JSON.parse(new TextDecoder().decode((await b.store.get(keys.current()))!)) as Record<string, unknown>;
		cur.manifest = rawM;
		await b.store.put(keys.current(), JSON.stringify(cur));

		let resumeEmbed!: () => void;
		let embedStarted!: () => void;
		const embedGate = new Promise<void>((res) => (resumeEmbed = res));
		const embedRunning = new Promise<void>((res) => (embedStarted = res));
		const handle = await thread.open({
			store: b.store,
			cache: false,
			refreshInterval: 0,
			embed: async () => {
				embedStarted();
				await embedGate;
				return [vecs.subarray(0, b.dim)];
			},
		});
		const searchP = handle.search({ text: "alpha", topK: 5, docs: "text" });
		await embedRunning;
		// Mutate the same handle mid-embed: delete 1 & 7, insert 8, compact 3 segments into 1.
		await handle.delete([1, 7]);
		await handle.upsert({ ids: [8], vectors: [vecs.subarray(0, b.dim)], texts: ["alpha eight"], metas: ["m8"] });
		await handle.compactSegments();
		resumeEmbed();
		const res = await searchP;
		// Result must come purely from the pre-mutation snapshot: never include id 8, and both 1 & 7 resolve docs.
		expect(res.hits.some((h) => h.id === 8)).toBe(false);
		for (const h of res.hits) if (h.id === 1 || h.id === 7) expect(h.doc?.text).toContain("alpha");
		handle.close();
		ix.close();
	});

	it("small segment respects transientBudget: 0 and ignores zero-padded range views", async () => {
		const store = new MemoryBlobStore();
		const job = new w.SegmentJob("{}", 1.2, 0.75, "exact", 16, true, true, 16, false, 0);
		for (let i = 0; i < 400; i++) job.add(i, `document ${i} term${i} common`, `meta ${i}`);
		const bytes = job.finish();
		expect(bytes.byteLength).toBeLessThan(256 * 1024);
		await store.put("seg-small", bytes);
		const io = { rounds: 0, ranges: 0, bytes: 0 };
		const seg = await LexSegment.open(w, store, { seq: 1, key: "seg-small", addedRev: 1, count: 400, bytes: bytes.byteLength, lex: true, docs: true, text: true }, thread.epoch, io, undefined, { lazy: true, transientBudget: 0 });
		// Only container header + meta + terms header + terms directory remain held after trim.
		expect(seg.heldBytes()).toBeLessThan(bytes.byteLength / 2);
		seg.free();

		// A store returning a requested range as a view into a segment-sized zero-padded buffer must not corrupt open/search.
		const paddedStore = Object.assign(Object.create(store), {
			get: async (key: string, range?: { offset: number; length: number }) => {
				const full = (await store.get(key))!;
				if (!range) return full;
				const backing = new Uint8Array(full.byteLength);
				backing.set(full.subarray(range.offset, range.offset + range.length), range.offset);
				return backing.subarray(range.offset, range.offset + range.length);
			},
			getRanges: undefined,
		});
		const io2 = { rounds: 0, ranges: 0, bytes: 0 };
		const seg2 = await LexSegment.open(w, paddedStore, { seq: 1, key: "seg-small", addedRev: 1, count: 400, bytes: bytes.byteLength, lex: true, docs: true, text: true }, thread.epoch, io2, undefined, { lazy: true });
		const q = { rounds: 0, ranges: 0, bytes: 0 };
		const infos = await seg2.run(() => seg2.reader.lookup(["term399"]), q);
		expect(infos[0]).toBe(1);
		seg2.free();
	});

	it("newest-first docs and resolveKeys succeed even when an unreadable older segment fails", async () => {
		const store = new MemoryBlobStore();
		await createLexicalGeneration({ store, gen: "nf", lex: { docs: true, text: true } });
		const ix = await thread.open({ store, cache: false, refreshInterval: 0 });
		await ix.upsert({ keys: ["old"], texts: ["old text"], metas: ["m-old"] });
		await ix.upsert({ keys: ["new"], texts: ["new text"], metas: ["m-new"], replace: false });
		const oldSegKey = ix.segments[0].key;
		// Warm segment opens, then make subsequent reads of only the older segment fail.
		await ix.search({ text: "new", topK: 5 });
		const origGet = store.get.bind(store);
		const origGetRanges = store.getRanges.bind(store);
		let failOld = true;
		store.get = async (key, range, opts) => {
			if (failOld && key === oldSegKey) throw new Error("old segment unavailable");
			return origGet(key, range, opts);
		};
		store.getRanges = async (key, ranges, opts) => {
			if (failOld && key === oldSegKey) throw new Error("old segment unavailable");
			return origGetRanges(key, ranges, opts);
		};
		// Force re-fetch of docs/keys by opening a fresh handle where seg1 is readable and seg0 fails on docs/keys.
		failOld = false;
		const reader = await thread.open({ store, cache: false, refreshInterval: 0, lexTransientBytes: 0 });
		await reader.search({ text: "new", topK: 5 });
		failOld = true;
		const gotKey = await reader.get(["new"], { text: true });
		expect(gotKey.records.get("new")?.text).toBe("new text");
		const gotDoc = await reader.docs([gotKey.records.get("new")!.id], { text: true });
		expect(gotDoc.docs.get(gotKey.records.get("new")!.id)?.text).toBe("new text");
		reader.close();
		ix.close();
	});

	it("newest-segment error surfaces immediately without waiting for a pending older read", async () => {
		const store = new MemoryBlobStore();
		await createLexicalGeneration({ store, gen: "ne", lex: { docs: true, text: true } });
		const ix = await thread.open({ store, cache: false, refreshInterval: 0 });
		await ix.upsert({ keys: ["old"], texts: ["old text"], metas: ["m-old"] });
		await ix.upsert({ keys: ["new"], texts: ["new text"], metas: ["m-new"], replace: false });
		const [oldKey, newKey] = ix.segments.map((s) => s.key);
		ix.close();

		const reader = await thread.open({ store, cache: false, refreshInterval: 0, lexTransientBytes: 0 });
		await reader.search({ text: "new", topK: 5 });
		const origGet = store.get.bind(store);
		const origGetRanges = store.getRanges.bind(store);
		let releaseOld!: () => void;
		const oldPending = new Promise<void>((res) => (releaseOld = res));
		store.get = async (key, range, opts) => {
			if (key === oldKey) {
				await oldPending;
				return origGet(key, range, opts);
			}
			if (key === newKey) throw new Error("newest segment failed");
			return origGet(key, range, opts);
		};
		store.getRanges = async (key, ranges, opts) => {
			if (key === oldKey) {
				await oldPending;
				return origGetRanges(key, ranges, opts);
			}
			if (key === newKey) throw new Error("newest segment failed");
			return origGetRanges(key, ranges, opts);
		};
		// Must reject immediately with newest segment's error even while oldKey's read is still pending.
		await expect(reader.resolveKeys(["new"])).rejects.toThrow("newest segment failed");
		await expect(reader.docs([1])).rejects.toThrow("newest segment failed");
		releaseOld();
		reader.close();
	});

	describe("the filter of a keyword search", () => {
		/** Documents `ids` with a word of their own set (`w`), a shared word, and `deleted` for the ids in `dead`. */
		const put = (w: string, ids: number[], dead: number[] = []) => ({
			ids,
			texts: ids.map((id) => `${w} shared common${id % 3}`),
			attrs: ids.map((id) => ({ deleted: dead.includes(id) })),
		});
		const seq = (a: number, b: number) => Array.from({ length: b - a }, (_, i) => a + i);
		const create = async (gen: string) => {
			const store = new MemoryBlobStore();
			await createLexicalGeneration({ store, gen, lex: { docs: true, text: true } });
			const ix = await thread.open({ store, cache: false, refreshInterval: 0 });
			await ix.configureAttrs({ deleted: "bool" });
			return { store, ix };
		};

		it("reads the segment of the hits, and a newer one only when it can hold another copy", async () => {
			const { store, ix } = await create("fr");
			await ix.upsert(put("oldest", seq(0, 50)));
			await ix.upsert(put("middle", seq(50, 100)));
			await ix.upsert(put("newest", seq(100, 150)));
			await ix.upsert({ ...put("appended", seq(150, 200)), replace: false });
			const keys = ix.segments.map((s) => s.key);
			ix.close();
			/** The reads of each segment by one search on a new handle that keeps no bytes. */
			const reads = async (text: string, filtered: boolean) => {
				const n = keys.map(() => 0);
				const seen = (key: string) => {
					if (keys.includes(key)) n[keys.indexOf(key)]++;
				};
				const spy = Object.assign(Object.create(store) as MemoryBlobStore, {
					get: (...a: Parameters<MemoryBlobStore["get"]>) => (seen(a[0]), store.get(...a)),
					getRanges: (...a: Parameters<MemoryBlobStore["getRanges"]>) => (seen(a[0]), store.getRanges(...a)),
				});
				const reader = await thread.open({ store: spy, cache: false, refreshInterval: 0, lexTransientBytes: 0 });
				const r = await reader.lexicalSearch(text, 100, filtered ? { filter: reader.compileFilter({ deleted: false }) } : {});
				expect(r.hits.length).toBe(50);
				reader.close();
				return n;
			};
			const readForFilter = async (text: string) => {
				const plain = await reads(text, false);
				return (await reads(text, true)).map((n, i) => n > plain[i]);
			};
			// The last segment has no tombstone set (`replace: false`), so it can hold a newer copy of any id.
			expect(await readForFilter("oldest")).toEqual([true, false, false, true]);
			expect(await readForFilter("newest")).toEqual([false, false, true, true]);
			expect(await readForFilter("appended")).toEqual([false, false, false, true]);
		});

		it("gives what the newest live copies say, after updates across segments", async () => {
			const { ix } = await create("fe");
			const check = async () => {
				const filter = ix.compileFilter({ deleted: false });
				for (const text of ["w0", "w2", "w5 shared", "shared", "common1", "w1 w3 w8", "none"]) {
					const all = await ix.lexicalSearch(text, 1000);
					const docs = (await ix.docs(all.hits.map((h) => h.id))).docs;
					const live = all.hits.filter((h) => filterMatches(filter, docs.get(h.id)?.attrs ?? 0));
					for (const [k, filterDepth] of [[5, 5], [20, undefined], [1000, undefined]] as const) {
						const got = await ix.lexicalSearch(text, k, { filter, filterDepth });
						expect(got.hits).toEqual(live.slice(0, k));
					}
				}
			};
			const steps: (() => Promise<unknown>)[] = [
				() => ix.upsert(put("w0", seq(0, 60), seq(0, 10))),
				() => ix.upsert(put("w1", seq(60, 90))),
				() => ix.upsert(put("w2", seq(5, 25), [20, 21])), // new copies, some deleted and some live again
				() => ix.upsert({ ...put("w3", seq(90, 120), [95]), replace: false }),
				// Known ids without tombstones: two live copies, and the newest one decides.
				() => ix.upsert({ ...put("w4", [1, 30, 31, 61], [30, 61]), replace: false }),
				() => ix.delete([40, 41, 100]),
				() => ix.upsert({ ...put("w5", [40, 62, 96]), scope: "lexical", attrs: undefined }),
				() => ix.compactSegments({ maxInputBytes: ix.segments.slice(0, 3).reduce((n, s) => n + s.bytes, 4 * 400) }),
				() => ix.upsert(put("w8", [1, ...seq(28, 34), 61], [33])), // one live copy of each again
				() => ix.compactSegments(),
				() => ix.upsert(put("w0", [2, 200], [2])),
			];
			for (const step of steps) {
				await step();
				await check();
			}
			ix.close();
		});

		it("gives what the newest copy says after an upsert that drops chunks and does not replace", async () => {
			const { ix } = await create("fk");
			const words = (word: string, chunks: number) => Array.from({ length: chunks }, (_, i) => `${word} c${i}`).join(" ");
			const write = (word: string, chunks: number, deleted: boolean, replace: boolean) => ix.upsert({ keys: ["p"], texts: [words(word, chunks)], attrs: [{ deleted }], chunk: { words: 2, overlap: 0 }, replace });
			const check = async () => {
				const filter = ix.compileFilter({ deleted: false });
				for (const text of ["w0", "w1", "w2", "c0", "c1"]) {
					const all = await ix.lexicalSearch(text, 100);
					const docs = (await ix.docs(all.hits.map((h) => h.id))).docs;
					expect((await ix.lexicalSearch(text, 100, { filter })).hits, text).toEqual(all.hits.filter((h) => filterMatches(filter, docs.get(h.id)!.attrs)));
				}
			};
			await ix.upsert(put("before", [900]));
			await write("w0", 6, true, true);
			// The set of this one has the ids of the dropped chunks: as many as the segment has documents, and none of them.
			await write("w1", 3, false, false);
			expect((await ix.lexicalSearch("w0", 100, { filter: ix.compileFilter({ deleted: false }) })).hits).toHaveLength(3);
			await check();
			await write("w2", 1, true, false);
			await check();
			// The merge of the last two keeps the revision of a set that is longer than it.
			await ix.compactSegments({ maxInputBytes: ix.segments.slice(-2).reduce((n, s) => n + s.bytes, 200) });
			await check();
			await write("w0", 2, false, true);
			await check();
			ix.close();
		});

		it("`replaces` is true of its segment after each merge, and without it the results are the same", async () => {
			const b = await buildGen("fm", 2);
			const ix = await thread.open({ store: b.store, cache: false, refreshInterval: 0 });
			await ix.configureLexical({ docs: true, text: true });
			await ix.configureAttrs({ deleted: "bool" });
			let seed = 1;
			const both = (word: string, ids: number[], dead: number[] = []) => ({ ...put(word, ids, dead), vectors: unitRows(ids.length, b.dim, rng(seed++)) });
			/** The same objects as an SDK that does not know the field writes them. */
			const withoutTheField = () => {
				const old = new MemoryBlobStore();
				for (const [k, o] of b.store.objects) old.objects.set(k, k.endsWith(".json") ? { ...o, bytes: new TextEncoder().encode(new TextDecoder().decode(o.bytes).replaceAll(',"replaces":true', "")) } : o);
				return old;
			};
			const written = new Map<string, number[]>();
			const write = async (input: ReturnType<typeof put> & { vectors?: Float32Array; scope?: "lexical" }) => written.set((await ix.upsert(input)).keys.segment!, input.ids);
			let marked = 0;
			const check = async (step: string) => {
				const m = (await ix.refresh(), ix.revision.manifest);
				for (const s of m.segments ?? []) {
					if (!s.replaces) continue;
					expect(s.base, step).toBeUndefined();
					const own = (m.tombstones ?? []).find((t) => t.rev === s.addedRev && t.scope !== "dense");
					if (!own) continue; // dropped or merged into a newer one: a reader does not use the field
					marked++;
					const hidden = new Set(new Uint32Array(b.store.objects.get(own.key)!.bytes.slice().buffer));
					expect(written.get(s.key)!.filter((id) => !hidden.has(id)), step).toEqual([]);
				}
				const old = await thread.open({ store: withoutTheField(), cache: false, refreshInterval: 0 });
				expect(old.segments.some((s) => s.replaces)).toBe(false);
				const filter = ix.compileFilter({ deleted: false });
				for (const text of ["w0", "w1", "w2", "w3", "shared", "common1"]) {
					const r = await ix.lexicalSearch(text, 1000);
					const docs = (await ix.docs(r.hits.map((h) => h.id))).docs;
					const want = r.hits.filter((h) => filterMatches(filter, docs.get(h.id)!.attrs));
					expect((await ix.lexicalSearch(text, 1000, { filter })).hits, `${step}: ${text}`).toEqual(want);
					expect((await old.lexicalSearch(text, 1000, { filter })).hits, `${step}: ${text}, no field`).toEqual(want);
				}
				old.close();
			};
			const steps: [string, () => Promise<unknown>][] = [
				["w0", () => write(both("w0", seq(500, 540), seq(500, 520)))],
				["w1", () => write({ ...put("w1", seq(5045, 5065), [5050]), scope: "lexical" })],
				["w2", () => write({ ...put("w2", seq(5048, 5056), [5050]), scope: "lexical" })],
				["dense compaction", () => ix.compact({ force: true })],
				["delete", () => ix.delete([511, 5052])],
				["bounded merge", () => ix.compactSegments({ maxInputBytes: ix.segments.slice(0, 2).reduce((n, s) => n + s.bytes, 2000) })],
				["w3", () => write(both("w3", seq(505, 545), [506]))],
				["dense compaction again", () => ix.compact({ force: true })],
				["full merge", () => ix.compactSegments()],
				["w1 again", () => write(both("w1", seq(500, 510), [501]))],
			];
			for (const [name, step] of steps) {
				await step();
				await check(name);
			}
			expect(marked).toBeGreaterThan(0);
			ix.close();
		});
	});
});
