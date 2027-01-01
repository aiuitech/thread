/**
 * The read fixtures that the Rust SDK (`crates/thread-sdk`) is checked against: small indexes written by this SDK,
 * each with a list of requests and the answers this SDK gives (`test/fixtures/read/<name>/` holds the objects,
 * `test/fixtures/read/<name>.json` the cases). This test reopens every fixture and checks that the SDK still gives
 * the recorded answers, so the fixtures stay the TypeScript truth. It also records the store reads of a cold open
 * plus one keyword query and one dense query, which the Rust SDK must not exceed.
 *
 * To write the fixtures again (after a change of the format or of an answer): `THREAD_WRITE_FIXTURES=1 npx vitest
 * run test/read-fixtures.test.ts`. The writes run on a fixed clock, so the same SDK writes the same bytes.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it, vi } from "vitest";
import { createLexicalGeneration, keys, MemoryBlobStore, type BlobRange, type BlobStore, type GetOptions, type ThreadIndex } from "../src/index.js";
import { FileBlobStore } from "../src/node.js";
import { answer, type Req } from "./fixture-answers.js";
import { dot, f32bytes, rng, thread, unitRows, w } from "./helpers.js";

const ROOT = path.join(path.dirname(fileURLToPath(import.meta.url)), "fixtures", "read");
const WRITE = process.env.THREAD_WRITE_FIXTURES === "1";

/** A store that counts every request it passes on (a miss counts too: it is a request to the origin). */
class CountingStore implements BlobStore {
	reads = 0;
	constructor(readonly inner: BlobStore) {}
	get(key: string, range?: BlobRange, opts?: GetOptions) {
		this.reads++;
		return this.inner.get(key, range, opts);
	}
	getRanges(key: string, ranges: BlobRange[], opts?: GetOptions) {
		this.reads++;
		return this.inner.getRanges!(key, ranges, opts);
	}
	head(key: string) {
		this.reads++;
		return this.inner.head(key);
	}
	list(prefix: string) {
		this.reads++;
		return this.inner.list!(prefix);
	}
}

/** Fixture file: the revision the cases were recorded at (pinned opens name it), the cases, the read counts. */
interface Fixture {
	name: string;
	gen: string;
	rev: number;
	pinned: { gen: string; rev: number; cases: { req: Req; want: unknown }[] }[];
	cases: { req: Req; want: unknown }[];
	reads: { keyword: { text: string; topK: number; open: number; query: number } | null; dense: { vector: number[]; topK: number; open: number; query: number; speculative: number } | null };
}

const fixtureFile = (name: string) => path.join(ROOT, `${name}.json`);
const fixtureDir = (name: string) => path.join(ROOT, name);

async function record(index: ThreadIndex, reqs: Req[]): Promise<{ req: Req; want: unknown }[]> {
	const out = [];
	for (const req of reqs) out.push({ req, want: JSON.parse(JSON.stringify(await answer(index, req))) as unknown });
	return out;
}

/** Store reads of `thread.open` and then of one request, on a fresh index (nothing cached). */
async function coldReads(dir: string, run: (ix: ThreadIndex) => Promise<unknown>): Promise<{ open: number; query: number }> {
	const store = new CountingStore(new FileBlobStore(dir));
	const ix = await thread.open({ store, cache: false, refreshInterval: 0 });
	const open = store.reads;
	await run(ix);
	const query = store.reads - open;
	ix.close();
	return { open, query };
}

/**
 * The cold dense query whose reads are recorded. `speculate: false` makes the count independent of timing (a
 * speculative read of rerank records starts while slab scans are still in flight, so whether it happens, and
 * how many ranges it misses, depends on the order the reads complete in).
 */
const denseQuery = (d: { vector: number[]; topK: number }, speculate: boolean) => (x: ThreadIndex) => x.query(Float32Array.from(d.vector), { topK: d.topK, speculate });

// ---- deterministic inputs ----

const WORDS = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet", "kilo", "lima", "deploy", "deployments", "failed", "budget", "review", "galaxy"];
const textOf = (i: number) => `${WORDS[i % 18]} ${WORDS[(i * 7) % 18]} ${WORDS[(i * 5 + 3) % 18]} item${i % 23} ${i % 3 ? "budget" : "review"}`;
const LONG = "The deploy failed because the migration timed out. The team rolled back the release and opened a review. A second deploy ran the migration in batches and passed. The budget review asked why the galaxy service needed three tries. The answer was a lock on the orders table that the old migration held for too long.";

/** A unit vector from a text (FNV hash seed): the embedder of chunked upserts. */
function embedText(dim: number) {
	return (texts: string[]) =>
		texts.map((t) => {
			let h = 2166136261;
			for (let i = 0; i < t.length; i++) h = Math.imul(h ^ t.charCodeAt(i), 16777619) >>> 0;
			return Array.from(unitRows(1, dim, rng(h)));
		});
}

const row = (v: Float32Array, dim: number, i: number) => Array.from(v.subarray(i * dim, (i + 1) * dim));

/** A format-3 (PQ) generation like the Worker's publish: `n` vectors in `k2` cells, each in its `m` nearest. */
async function buildPq(store: BlobStore, gen: string, dim: number, k2: number, n: number): Promise<Float32Array> {
	const r = rng(42);
	const fine = unitRows(k2, dim, r);
	const vectors = unitRows(n, dim, r, fine, 0.6);
	const coarse = new Float32Array(dim).fill(1 / Math.sqrt(dim));
	const job = new w.AssignJob(dim, 1, k2, coarse, fine, 1, 2);
	const assign = new Uint32Array(n);
	for (let i = 0; i < n; i++) {
		let best = -1;
		let bs = -Infinity;
		for (let c = 0; c < k2; c++) {
			const s = dot(vectors, fine, i * dim, c * dim, dim);
			if (s > bs) (bs = s), (best = c);
		}
		assign[i] = best;
	}
	const pqM = 4;
	const codebook = w.pq_init_codebook(w.residuals_for(vectors, fine, assign, dim), dim, pqM, 7);
	job.set_codebook(codebook);
	job.add_batch(vectors, 0);
	const part = job.take_part(0);
	job.free();
	const dir = w.part_directory(part);
	const rows: number[][] = [];
	for (let cell = 0; cell < k2; cell++) {
		const [count, off, len] = [dir[2 + cell * 3], dir[3 + cell * 3], dir[4 + cell * 3]];
		const sj = new w.SlabJob(dim, cell, fine.subarray(cell * dim, (cell + 1) * dim), 3);
		if (len && sj.add_records(part.subarray(off, off + len)) !== count) throw new Error("records");
		const bytes = sj.finish();
		const info = w.slab_info(bytes);
		rows.push([info[5], info[6], info[1], bytes.byteLength]);
		await store.put!(keys.slab(gen, cell), bytes);
	}
	await store.put!(`idx/${gen}/coarse.f32`, f32bytes(coarse));
	await store.put!(`idx/${gen}/fine.f32`, f32bytes(fine));
	await store.put!(`idx/${gen}/pq.bin`, codebook);
	await store.put!(`idx/${gen}/slabs.json`, JSON.stringify(rows));
	const manifest = { gen, k1: 1, k2, dim, m: 2, probeCoarse: 1, vectors: n, format: 3, tiers: `pq${pqM}+sq8`, pq: { m: pqM }, defaults: { nprobe: 3, rerank: 24, pc: 0 } };
	await store.put!(keys.manifest(gen, 0), JSON.stringify(manifest));
	await store.put!(keys.current(), JSON.stringify({ gen, rev: 0 }));
	return vectors;
}

// ---- the fixtures ----

interface Built {
	gen: string;
	rev: number;
	cases: Req[];
	pinned: { rev: number; cases: Req[] }[];
	/** Null for an index with no keyword index. */
	keyword: { text: string; topK: number } | null;
	dense: { vector: number[]; topK: number } | null;
}

/**
 * `hybrid`: a format-3 (PQ) dense generation with a lexical index, an attribute schema, upserts with vectors, texts,
 * payloads and attrs, replaces and deletes, keyed and chunked documents, a dense compaction that folds the deltas
 * and splits cells, a segment compaction (a base segment), and more writes after both (deltas and segments over
 * compacted slabs and the base). The revision before the compactions is recorded too (a pinned open).
 */
async function buildHybrid(store: BlobStore): Promise<Built> {
	const DIM = 16;
	const base = await buildPq(store, "hy", DIM, 8, 240);
	const index = await thread.open({ store, cache: false, refreshInterval: 0 });
	await index.configureLexical({ text: true, bucketTerms: 8, bucketDocs: 8, bucketKeys: 4, defaults: { rrfK: 30 } });
	await index.configureAttrs({ kind: { values: ["doc", "note", "ticket"] }, public: "bool", team: { bits: 6 } });
	const fresh = unitRows(80, DIM, rng(9));
	const ids = Array.from({ length: 60 }, (_, i) => 10000 + i);
	const attrsOf = (i: number) => ({ kind: ["doc", "note", "ticket"][i % 3], public: i % 2 === 0, team: i % 5 });
	const vec = (i: number) => fresh.subarray(i * DIM, (i + 1) * DIM);
	const vecs = (a: number, b: number) => fresh.subarray(a * DIM, b * DIM);
	await index.upsert({ ids: ids.slice(0, 40), vectors: vecs(0, 40), texts: ids.slice(0, 40).map(textOf), metas: ids.slice(0, 40).map((i) => `m${i}`), attrs: ids.slice(0, 40).map(attrsOf), payloads: ids.slice(0, 40).map((i) => `p${i}`) });
	await index.upsert({ ids: ids.slice(40), vectors: vecs(40, 60), texts: ids.slice(40).map(textOf), metas: ids.slice(40).map((i) => `m${i}`), attrs: ids.slice(40).map((i) => i % 7) });
	await index.upsert({ ids: [20000, 20001, 20002], texts: ["galaxy budget review", "galaxy galaxy", "deployments failed"], metas: ["g0", "g1", "g2"], attrs: [{ kind: "note", public: true }, { kind: "ticket" }, { team: 3 }] });
	await index.upsert({ ids: [5, 10001], vectors: vecs(60, 62), texts: ["replaced five", "replaced 10001 galaxy"], metas: ["r5", "r10001"], payloads: ["p5b", "p10001b"] });
	await index.delete([7, 10002, 20001]);
	await index.upsert({ keys: ["k/a", "k/b", "k/c", "k/d"], texts: ["keyed alpha galaxy", "keyed bravo", "keyed charlie budget", "keyed delta"], metas: ["ka", "kb", "kc", "kd"], attrs: [{ kind: "note" }, { team: 2 }, {}, { public: true }] });
	await index.upsert({ keys: ["doc/long"], texts: [LONG], metas: ["Long"], attrs: [{ kind: "doc", team: 4 }], chunk: { words: 12, overlap: 2 }, embed: embedText(DIM) });
	await index.upsert({ keys: ["k/b", "k/e"], vectors: vecs(62, 64), texts: ["keyed bravo again galaxy", "keyed echo"], metas: ["kb2", "ke"] });
	await index.deleteKeys(["k/c"]);
	const beforeRev = index.rev;
	// Dense compaction: fold every delta, split cells over 50 entries (new fine means); then one base segment.
	for (let i = 0; i < 20; i++) if (!(await index.compact({ force: true, maxCellEntries: 50 })).more) break;
	if (index.manifest.deltas!.length !== 0 || index.manifest.k2 <= 8) throw new Error(`compaction left ${index.manifest.deltas!.length} deltas, k2 ${index.manifest.k2}`);
	await index.compactSegments();
	// Writes after the compactions: replace an id in a compacted slab, new ids, a delete, a key, a shorter chunked text.
	await index.upsert({ ids: [10003, 30000, 30001], vectors: vecs(64, 67), texts: ["replaced after compaction galaxy", "thirty thousand budget", "thirty thousand one review"], metas: ["r10003", "t0", "t1"], attrs: [{ kind: "ticket", team: 1 }, { kind: "doc" }, { public: true }], payloads: ["pa", "pb", "pc"] });
	await index.delete([10010, 12]);
	await index.upsert({ keys: ["k/f"], vectors: vecs(67, 68), texts: ["keyed foxtrot galaxy"], metas: ["kf"] });
	await index.upsert({ keys: ["doc/long"], texts: [LONG.slice(0, 120)], metas: ["Long v2"], chunk: { words: 12, overlap: 2 }, embed: embedText(DIM) });

	const qr = rng(11);
	const cases: Req[] = [];
	for (let i = 0; i < 8; i++) cases.push({ kind: "query", vector: Array.from(unitRows(1, DIM, qr)), topK: 10, nprobe: 2 + (i % 5), rerank: 30 });
	for (const i of [0, 5, 7, 12, 150, 239]) cases.push({ kind: "query", vector: row(base, DIM, i), topK: 5, nprobe: 4, rerank: 40, payload: true });
	for (const i of [0, 3, 41, 60, 64, 65, 67]) cases.push({ kind: "query", vector: Array.from(vec(i)), topK: 5, nprobe: 3, payload: true });
	cases.push({ kind: "query", vector: Array.from(vec(1)), topK: 8, nprobe: 3, rerank: 0 });
	cases.push({ kind: "query", vector: Array.from(vec(2)), topK: 4 });
	for (const t of ["galaxy budget", "deployment review", "alpha kilo item3", "replaced", "nothing-here", "keyed", "migration deploy", "galaxy galaxy galaxy", "thirty"]) cases.push({ kind: "lexical", text: t, topK: 10 });
	cases.push({ kind: "lexical", text: "budget review", topK: 5, ids: [10004, 10005, 10006, 10011, 30000] });
	cases.push({ kind: "lexical", text: "budget", topK: 5, ids: [] });
	for (const [t, i] of [["alpha bravo", 0], ["galaxy", 51], ["budget item7", 9], ["migration", 65]] as const) cases.push({ kind: "search", text: t, vector: Array.from(vec(i)), topK: 8, nprobe: 4, docs: "text" });
	cases.push({ kind: "search", text: "deployments failed", topK: 5, docs: true });
	cases.push({ kind: "search", vector: Array.from(vec(4)), topK: 5, nprobe: 3, docs: "text" });
	cases.push({ kind: "search", text: "keyed galaxy", vector: Array.from(vec(63)), topK: 6, recallK: 12, rrfK: 10, weights: { dense: 2, lexical: 0.5 } });
	cases.push({ kind: "search", text: "galaxy review", vector: Array.from(vec(3)), topK: 6, ids: [10003, 20000, 10004, 30001, 4], docs: true });
	cases.push({ kind: "search", text: "budget", vector: Array.from(vec(10)), topK: 8, minDenseScore: 0.5, docs: true });
	const filters = [{ kind: "doc" }, { public: true, team: { $gte: 2 } }, { kind: { $in: ["note", "ticket"] }, public: false }, { team: { $gt: 1, $lt: 4 } }, { kind: { $ne: "doc" } }];
	for (const [i, f] of filters.entries()) {
		cases.push({ kind: "query", vector: Array.from(vec(i)), topK: 6, nprobe: 2, rerank: 30, filter: f, maxNprobe: 2 + i * 3, payload: true });
		cases.push({ kind: "lexical", text: ["alpha", "galaxy budget", "deployments", "item3 review", "bravo"][i], topK: 6, filter: f });
		cases.push({ kind: "search", text: ["alpha bravo", "galaxy", "deployments", "budget", "echo"][i], vector: Array.from(vec(i + 20)), topK: 6, nprobe: 4, filter: f, docs: "text" });
		cases.push({ kind: "compile", filter: f });
	}
	cases.push({ kind: "docs", ids: [10000, 10001, 10002, 10003, 5, 20000, 20001, 30000, 99999], text: true });
	cases.push({ kind: "docs", ids: [10004, 20002], text: false });
	cases.push({ kind: "get", keys: ["k/a", "k/b", "k/c", "k/d", "k/e", "k/f", "k/none", "doc/long#0", "doc/long#1", "doc/long#5"], text: true });
	cases.push({ kind: "get", keys: ["k/a", "doc/long#2"], text: false });
	cases.push({ kind: "listKeys", prefix: "k/", limit: 10 });
	cases.push({ kind: "listKeys", prefix: "k/", limit: 2 });
	cases.push({ kind: "listKeys", prefix: "k/", limit: 2, after: "k/b" });
	cases.push({ kind: "listKeys", prefix: "doc/long#", limit: 100 });
	cases.push({ kind: "listKeys" });
	const pinned: Req[] = [];
	for (const i of [0, 3, 41, 61]) pinned.push({ kind: "query", vector: Array.from(vec(i)), topK: 5, nprobe: 3, payload: true });
	for (const t of ["galaxy budget", "keyed", "migration deploy"]) pinned.push({ kind: "lexical", text: t, topK: 8 });
	pinned.push({ kind: "search", text: "galaxy", vector: Array.from(vec(51)), topK: 6, nprobe: 4, docs: "text" });
	pinned.push({ kind: "get", keys: ["k/a", "k/b", "k/c", "doc/long#5"], text: true });
	pinned.push({ kind: "listKeys", limit: 50 });
	const rev = index.rev;
	index.close();
	return { gen: "hy", rev, cases, pinned: [{ rev: beforeRev, cases: pinned }], keyword: { text: "galaxy budget review", topK: 10 }, dense: { vector: Array.from(vec(3)), topK: 10 } };
}

/**
 * `lexical`: a keyword-only generation (no dense index) with keys, chunked documents, deletes by key and by id, a
 * partial segment compaction (a merged run between other segments) and writes after it.
 */
async function buildLexical(store: BlobStore): Promise<Built> {
	await createLexicalGeneration({ store, gen: "lx", lex: { text: true, bucketTerms: 4, bucketDocs: 4, bucketKeys: 4, tokenizer: { stemmer: "english", stopwords: "en" }, defaults: { recallK: 20 } } });
	const index = await thread.open({ store, cache: false, refreshInterval: 0 });
	await index.configureAttrs({ lang: { values: ["en", "fr", "de"] }, year: { bits: 7, min: 1970 } });
	const notes = (a: number, b: number) => Array.from({ length: b - a }, (_, j) => a + j);
	const put = (ns: number[]) => index.upsert({ keys: ns.map((i) => `notes/${String(i).padStart(3, "0")}.md`), texts: ns.map(textOf), metas: ns.map((i) => JSON.stringify({ title: `Note ${i}` })), attrs: ns.map((i) => ({ lang: ["en", "fr", "de"][i % 3], year: 2000 + (i % 25) })) });
	await put(notes(0, 30));
	await put(notes(30, 45));
	await index.upsert({ keys: ["handbook.md"], texts: [LONG], metas: ["Handbook"], attrs: [{ lang: "en", year: 2024 }], chunk: { words: 10, overlap: 3 } });
	await put(notes(45, 60));
	await index.deleteKeys(["notes/003.md", "notes/031.md"]);
	await put([5, 32, 61]); // re-puts keep their ids, 61 is new
	await index.compactSegments({ maxInputBytes: 9000 });
	if (index.segments.length < 2) throw new Error(`a partial compaction should leave several segments, has ${index.segments.length}`);
	await put(notes(62, 70));
	await index.upsert({ keys: ["handbook.md"], texts: [LONG.slice(0, 90)], metas: ["Handbook v2"], attrs: [{ lang: "en", year: 2025 }], chunk: { words: 10, overlap: 3 } });
	const idOf = (await index.resolveKeys(["notes/010.md"])).ids.get("notes/010.md")!;
	await index.delete([idOf]);

	const cases: Req[] = [];
	for (const t of ["galaxy budget", "deploying deployments", "the review", "alpha kilo item3", "migration", "tables locked", "nothing-here", "Note", "item1 item2 item3 item4"]) cases.push({ kind: "lexical", text: t, topK: 10 });
	cases.push({ kind: "lexical", text: "budget review", topK: 50 });
	cases.push({ kind: "lexical", text: "budget", topK: 4, ids: [1, 2, 4, 8, 16, 32, 64] });
	for (const t of ["galaxy budget", "migration timed out", "review"]) cases.push({ kind: "search", text: t, topK: 6, docs: "text" });
	cases.push({ kind: "search", text: "budget", topK: 3 });
	const filters = [{ lang: "fr" }, { year: { $gte: 2010, $lt: 2020 } }, { lang: { $nin: ["de"] }, year: 2005 }, { year: { $lte: 1990 } }];
	for (const [i, f] of filters.entries()) {
		cases.push({ kind: "lexical", text: ["budget", "review galaxy", "alpha", "budget"][i], topK: 5, filter: f });
		cases.push({ kind: "search", text: ["item1 budget", "galaxy", "review", "alpha"][i], topK: 5, filter: f, docs: true });
		cases.push({ kind: "compile", filter: f });
	}
	cases.push({ kind: "docs", ids: [0, 1, 3, 10, 30, 61, 62, 500], text: true });
	cases.push({ kind: "get", keys: ["notes/000.md", "notes/003.md", "notes/005.md", "notes/010.md", "notes/031.md", "notes/061.md", "notes/069.md", "handbook.md#0", "handbook.md#4", "handbook.md#9", "nope"], text: true });
	cases.push({ kind: "listKeys", prefix: "notes/", limit: 25 });
	cases.push({ kind: "listKeys", prefix: "notes/", limit: 25, after: "notes/024.md" });
	cases.push({ kind: "listKeys", prefix: "notes/0", limit: 7, after: "notes/055.md" });
	cases.push({ kind: "listKeys", prefix: "handbook.md#", limit: 100 });
	cases.push({ kind: "listKeys", limit: 1000 });
	cases.push({ kind: "listKeys", prefix: "zzz", limit: 5 });
	const rev = index.rev;
	index.close();
	return { gen: "lx", rev, cases, pinned: [], keyword: { text: "galaxy budget review", topK: 10 }, dense: null };
}

/**
 * `sq4`: a dense generation made with `createGeneration` (format 2: 4-bit scan tier, no PQ) and grown by upserts:
 * compactions split its one cell, later writes add deltas, and scoped upserts (dense-only and lexical-only) write
 * scoped tombstone sets, and a delete commits while a compaction runs.
 */
async function buildSq4(store: BlobStore): Promise<Built> {
	const DIM = 8;
	await thread.createGeneration({ store, gen: "sq", dim: DIM, lex: {}, attrs: { tag: { bits: 4 } }, defaults: { nprobe: 4, rerank: 30 }, compaction: { maxCellEntries: 40 } });
	const index = await thread.open({ store, cache: false, refreshInterval: 0 });
	const r = rng(77);
	const centers = unitRows(5, DIM, r);
	const v = unitRows(160, DIM, r, centers, 0.35);
	const vk = (i: number) => `v/${i}`;
	const put = (a: number, b: number) => index.upsert({ keys: Array.from({ length: b - a }, (_, j) => vk(a + j)), vectors: v.subarray(a * DIM, b * DIM), texts: Array.from({ length: b - a }, (_, j) => textOf(a + j)), metas: Array.from({ length: b - a }, (_, j) => `meta ${a + j}`), attrs: Array.from({ length: b - a }, (_, j) => ({ tag: (a + j) % 16 })), payloads: Array.from({ length: b - a }, (_, j) => `pl${a + j}`) });
	await put(0, 60);
	await put(60, 120);
	for (let i = 0; i < 20; i++) if (!(await index.compact({ force: true })).more) break;
	await put(120, 150);
	await index.upsert({ keys: [vk(3), vk(4)], vectors: v.subarray(150 * DIM, 152 * DIM), attrs: [{ tag: 3 }, { tag: 4 }], scope: "dense" });
	await index.upsert({ keys: [vk(5), vk(130)], texts: ["renamed five galaxy", "renamed one thirty galaxy"], metas: ["m5b", "m130b"], scope: "lexical" });
	await index.deleteKeys([vk(6), vk(125)]);
	await put(152, 160);
	if (!index.manifest.features?.includes("scoped-tombstones")) throw new Error("expected scoped tombstone sets");
	// A delete that commits while a compaction runs: the compaction read rev R and commits at R + 2 with slabs of
	// slab rev R + 1, which still hold the deleted ids; the delete's set (rev R + 1) hides them (the `>=` rule).
	const raced = (await index.resolveKeys([vk(153), vk(156), vk(40)])).ids;
	const other = await thread.open({ store, cache: false, refreshInterval: 0 });
	const [compacted, deleted] = await Promise.all([index.compact({ force: true }), other.delete([...raced.values()])]);
	other.close();
	if (compacted.rev !== deleted.rev + 1 || compacted.baseRev !== deleted.rev - 1) throw new Error(`no race: compaction ${compacted.baseRev} -> ${compacted.rev}, delete at ${deleted.rev}`);
	await index.refresh();

	const qr = rng(5);
	const cases: Req[] = [];
	for (let i = 0; i < 6; i++) cases.push({ kind: "query", vector: Array.from(unitRows(1, DIM, qr)), topK: 10, nprobe: 1 + i, rerank: 20 });
	for (const i of [0, 3, 4, 5, 6, 40, 125, 130, 151, 153, 155, 156]) cases.push({ kind: "query", vector: row(v, DIM, i), topK: 4, nprobe: 3, payload: true });
	cases.push({ kind: "query", vector: row(v, DIM, 20), topK: 5, filter: { tag: { $in: [1, 2, 3] } }, nprobe: 1, payload: true });
	cases.push({ kind: "query", vector: row(v, DIM, 40), topK: 8, nprobe: 3, rerank: 0, payload: true });
	for (const t of ["galaxy", "renamed", "budget review", "alpha"]) cases.push({ kind: "lexical", text: t, topK: 8 });
	cases.push({ kind: "search", text: "renamed galaxy", vector: row(v, DIM, 5), topK: 6, docs: "text" });
	cases.push({ kind: "search", text: "budget", vector: row(v, DIM, 140), topK: 6, filter: { tag: { $lt: 8 } }, docs: true });
	cases.push({ kind: "get", keys: [vk(3), vk(5), vk(6), vk(40), vk(130), vk(153), vk(159), "v/none"], text: false });
	cases.push({ kind: "listKeys", prefix: "v/1", limit: 30 });
	const rev = index.rev;
	index.close();
	return { gen: "sq", rev, cases, pinned: [], keyword: { text: "galaxy budget", topK: 10 }, dense: { vector: row(v, DIM, 42), topK: 10 } };
}

/**
 * `unikeys`: keys whose UTF-8 order and UTF-16 order differ (U+FF3A sorts before U+1F600 in UTF-8, after it in
 * UTF-16), in separate segments. The listings page across them.
 */
async function buildUnikeys(store: BlobStore): Promise<Built> {
	await createLexicalGeneration({ store, gen: "uk", lex: { text: true, bucketKeys: 2 } });
	const index = await thread.open({ store, cache: false, refreshInterval: 0 });
	await index.upsert({ keys: ["k/a", "k/\uFF3A", "k/b"], texts: ["alpha wide", "zulu wide", "bravo"] });
	await index.upsert({ keys: ["k/\u{1F600}", "k/c", "k/\u00E9"], texts: ["smile wide", "charlie", "accent"] });
	const cases: Req[] = [];
	cases.push({ kind: "get", keys: ["k/a", "k/\uFF3A", "k/\u{1F600}", "k/\u00E9", "k/none"], text: true });
	cases.push({ kind: "lexical", text: "wide", topK: 5 });
	cases.push({ kind: "listKeys", prefix: "k/", limit: 2 });
	cases.push({ kind: "listKeys", prefix: "k/", limit: 100 });
	cases.push({ kind: "listKeys", prefix: "k/", limit: 1, after: "k/\u00E9" });
	cases.push({ kind: "listKeys", prefix: "k/", limit: 1, after: "k/\uFF3A" });
	const rev = index.rev;
	index.close();
	return { gen: "uk", rev, cases, pinned: [], keyword: { text: "wide", topK: 5 }, dense: null };
}

/**
 * `edges`: edges written with their documents and alone, replaced, kept by a write of the text and hidden by a delete,
 * over five segments (the pinned revision), then a bounded and a full compaction and one more write on top.
 */
async function buildEdges(store: BlobStore): Promise<Built> {
	await createLexicalGeneration({ store, gen: "ed", lex: { text: true, bucketKeys: 4 } });
	const index = await thread.open({ store, cache: false, refreshInterval: 0 });
	const k = (i: number) => (i % 7 === 3 ? `n/\uFF3A${i}` : i % 7 === 5 ? `n/\u{1F600}${i}` : `n/${i}.md`);
	const N = 60;
	const of = (i: number) => [
		{ type: "cites", target: k((i * 7 + 1) % N), ...(i % 3 ? { meta: `line ${i % 4}` } : {}) },
		{ type: "part-of", target: "hub" },
		...(i % 2 ? [{ type: "cites", target: k((i * 3) % N) }, { type: "same-as", target: `https://example.com/${i % 5}` }] : []),
	];
	const range = (a: number, b: number) => Array.from({ length: b - a }, (_, i) => a + i);
	const put = (is: number[]) => index.upsert({ keys: is.map(k), texts: is.map(textOf), edges: is.map((i) => (i % 10 === 9 ? null : of(i))) });
	await put(range(0, 30));
	await put(range(30, N));
	await index.upsert({ keys: [4, 5, 6].map(k), edges: [[{ type: "cites", target: k(50), meta: "new" }], [], of(6)], scope: "edges" });
	await index.upsert({ keys: [7, 8].map(k), texts: ["seven again", "eight again"], scope: "lexical" });
	await index.upsert({ keys: [11].map(k), texts: ["eleven has none"] });
	await index.upsert({ keys: [12].map(k), edges: [[]], scope: "edges" });
	await index.deleteKeys([k(20), k(33)]);
	const requests = (): Req[] => [
		{ kind: "neighbors", keys: [0, 4, 5, 6, 7, 9, 11, 12, 20, 33, 41].map(k) },
		{ kind: "neighbors", keys: [k(1), k(50), "hub", "https://example.com/1", "nobody"], direction: "in" },
		{ kind: "neighbors", keys: ["hub"], direction: "in", limit: 7, after: { type: "part-of", key: k(3) } },
		{ kind: "neighbors", keys: ["hub", k(3)], direction: "in", limit: 5, types: ["part-of", "none"] },
		{ kind: "edgeCounts", keys: ["hub", k(1), k(4), k(20), "nobody"] },
		{ kind: "edgeCounts", keys: ["hub", k(1), k(4), k(20), "nobody"], exact: true },
		{ kind: "traverse", keys: [k(0)], steps: 3, types: ["cites"] },
		{ kind: "traverse", keys: [k(1), k(2)], steps: 2, direction: "both", maxDegree: 20 },
		{ kind: "traverse", keys: ["https://example.com/2"], steps: 3, direction: "both", limit: 5, maxFrontier: 4 },
		{ kind: "get", keys: [k(4), k(7), k(11), k(20)], text: true },
		{ kind: "lexical", text: "again budget", topK: 6 },
	];
	const pinned = [{ rev: index.rev, cases: requests() }];
	await index.compactSegments({ maxInputBytes: 4000 });
	await index.compactSegments();
	await index.upsert({ keys: [0, 1].map(k), edges: [[{ type: "cites", target: "hub" }], of(2)], scope: "edges" });
	const rev = index.rev;
	index.close();
	return { gen: "ed", rev, cases: requests(), pinned, keyword: { text: "budget", topK: 5 }, dense: null };
}

/**
 * `v1`: a format-1 generation (int8 slabs, no rerank tier) with a slabs table and payloads. No SDK writes one today
 * (compaction needs format 2), so the slabs of a format-2 index are written again as format 1.
 *
 * `v1-no-table`: the same one without `slabs.json`, as the first format-1 generations were. Each slab is read whole.
 */
async function buildV1(store: BlobStore, slabsTable = true): Promise<Built> {
	const DIM = 8;
	const N = 60;
	const from = new MemoryBlobStore();
	await thread.createGeneration({ store: from, gen: "sq", dim: DIM, compaction: { maxCellEntries: 20 } });
	const index = await thread.open({ store: from, cache: false, refreshInterval: 0 });
	const r = rng(21);
	const v = unitRows(N, DIM, r, unitRows(4, DIM, r), 0.35);
	const ids = Array.from({ length: N }, (_, i) => i);
	await index.upsert({ ids, vectors: v, attrs: ids.map((i) => i % 5), payloads: ids.map((i) => (i % 7 ? `v1 payload ${i}` : "")) });
	for (let i = 0; i < 20; i++) if (!(await index.compact({ force: true })).more) break;
	const m = index.manifest;
	const k2 = m.k2;
	if (m.deltas!.length || k2 < 2) throw new Error(`compaction left ${m.deltas!.length} deltas, k2 ${k2}`);
	const rows = JSON.parse(new TextDecoder().decode((await from.get(m.files!.slabs!))!)) as number[][];
	const fine = (await from.get(m.files!.fine!))!;
	const means = new Float32Array(fine.slice().buffer);
	const table: number[][] = [];
	for (let cell = 0; cell < k2; cell++) {
		const slab = (await from.get(keys.slab("sq", cell, rows[cell][4] ?? 0)))!;
		const job = new w.SlabJob(DIM, cell, means.subarray(cell * DIM, (cell + 1) * DIM), 1);
		job.add_records(w.slab_to_records(slab, new Uint8Array(0)));
		const bytes = job.finish();
		const info = w.slab_info(bytes);
		table.push([info[5], info[6], info[1], bytes.byteLength]);
		await store.put!(keys.slab("v1", cell), bytes);
	}
	await store.put!("idx/v1/coarse.f32", (await from.get(m.files!.coarse!))!);
	await store.put!("idx/v1/fine.f32", fine);
	if (slabsTable) await store.put!("idx/v1/slabs.json", JSON.stringify(table));
	await store.put!(keys.manifest("v1", 0), JSON.stringify({ gen: "v1", k1: 1, k2, dim: DIM, m: 1, vectors: N, format: 1, defaults: { nprobe: 2, rerank: 0, pc: 0 } }));
	await store.put!(keys.current(), JSON.stringify({ gen: "v1", rev: 0 }));
	index.close();
	const cases: Req[] = [];
	for (const i of [0, 7, 13, 42]) cases.push({ kind: "query", vector: row(v, DIM, i), topK: 6, payload: true });
	// A format-1 slab has no rerank tier: the rerank is passed over.
	cases.push({ kind: "query", vector: row(v, DIM, 20), topK: 6, nprobe: k2, rerank: 20, payload: true });
	cases.push({ kind: "query", vector: row(v, DIM, 33), topK: 6 });
	return { gen: "v1", rev: 0, cases, pinned: [], keyword: null, dense: { vector: row(v, DIM, 5), topK: 5 } };
}

const BUILDERS: Record<string, (store: BlobStore) => Promise<Built>> = { hybrid: buildHybrid, lexical: buildLexical, sq4: buildSq4, unikeys: buildUnikeys, edges: buildEdges, v1: (s) => buildV1(s), "v1-no-table": (s) => buildV1(s, false) };

async function writeFixture(name: string): Promise<void> {
	const dir = fixtureDir(name);
	fs.rmSync(dir, { recursive: true, force: true });
	fs.mkdirSync(dir, { recursive: true });
	// A fixed clock: manifests record their creation time, and the objects should not change when written again.
	vi.useFakeTimers({ toFake: ["Date"] });
	vi.setSystemTime(new Date("2026-01-01T00:00:00Z"));
	// Built in memory, where concurrent writes interleave the same way on every run, then written out.
	const mem = new MemoryBlobStore();
	let built: Built;
	try {
		built = await BUILDERS[name](mem);
	} finally {
		vi.useRealTimers();
	}
	const store = new FileBlobStore(dir);
	for (const key of await mem.list("")) {
		// The compaction report names a random owner and is not part of the index.
		if (key.endsWith("/compact.last.json")) continue;
		await store.put(key, (await mem.get(key))!);
	}
	const ix = await thread.open({ store, cache: false, refreshInterval: 0 });
	if (ix.rev !== built.rev) throw new Error(`${name}: current.json is at ${ix.rev}, built ${built.rev}`);
	const cases = await record(ix, built.cases);
	ix.close();
	const pinned = [];
	for (const p of built.pinned) {
		const px = await thread.open({ store, cache: false, gen: built.gen, rev: p.rev });
		pinned.push({ gen: built.gen, rev: p.rev, cases: await record(px, p.cases) });
		px.close();
	}
	const kw = built.keyword;
	const keyword = kw ? { ...kw, ...(await coldReads(dir, (x) => x.lexicalSearch(kw.text, kw.topK))) } : null;
	const dense = built.dense ? { ...built.dense, ...(await coldReads(dir, denseQuery(built.dense, false))), speculative: (await coldReads(dir, denseQuery(built.dense, true))).query } : null;
	const fx: Fixture = { name, gen: built.gen, rev: built.rev, pinned, cases, reads: { keyword, dense } };
	fs.writeFileSync(fixtureFile(name), JSON.stringify(fx, null, 1) + "\n");
}

function readFixture(name: string): Fixture {
	return JSON.parse(fs.readFileSync(fixtureFile(name), "utf8")) as Fixture;
}

describe("read fixtures (shared with crates/thread-sdk)", () => {
	for (const name of Object.keys(BUILDERS)) {
		it(`${name}: the SDK gives the recorded answers`, { timeout: 60_000 }, async () => {
			if (WRITE) await writeFixture(name);
			const fx = readFixture(name);
			const store = new FileBlobStore(fixtureDir(name));
			const ix = await thread.open({ store, cache: false, refreshInterval: 0 });
			expect([ix.gen, ix.rev]).toEqual([fx.gen, fx.rev]);
			for (const c of fx.cases) expect(JSON.parse(JSON.stringify(await answer(ix, c.req))), JSON.stringify(c.req).slice(0, 120)).toEqual(c.want);
			ix.close();
			for (const p of fx.pinned) {
				const px = await thread.open({ store, cache: false, gen: p.gen, rev: p.rev });
				for (const c of p.cases) expect(JSON.parse(JSON.stringify(await answer(px, c.req))), JSON.stringify(c.req).slice(0, 120)).toEqual(c.want);
				px.close();
			}
			// The cold read counts are what they were when the fixture was written.
			const k = fx.reads.keyword;
			if (k) expect(await coldReads(fixtureDir(name), (x) => x.lexicalSearch(k.text, k.topK))).toEqual({ open: k.open, query: k.query });
			const d = fx.reads.dense;
			if (d) {
				expect(await coldReads(fixtureDir(name), denseQuery(d, false))).toEqual({ open: d.open, query: d.query });
				// With speculation (the default) the count depends on timing, and is never below the count without.
				expect((await coldReads(fixtureDir(name), denseQuery(d, true))).query).toBeGreaterThanOrEqual(d.query);
			}
		});
	}

	for (const cut of ["range", "bytes"] as const) {
		it(`v1: a payload read refuses an answer with a missing ${cut === "range" ? "range" : "end"}`, async () => {
			class Short extends FileBlobStore {
				override async getRanges(key: string, ranges: BlobRange[], opts?: GetOptions) {
					const got = await super.getRanges(key, ranges, opts);
					return got && [...got.slice(0, -1), ...(cut === "range" ? [] : [got[got.length - 1].subarray(1)])];
				}
			}
			const ix = await thread.open({ store: new Short(fixtureDir("v1")), cache: false, refreshInterval: 0 });
			let refused = 0;
			for (const c of readFixture("v1").cases) {
				if (c.req.kind !== "query" || !c.req.payload) continue;
				try {
					expect(JSON.parse(JSON.stringify(await answer(ix, c.req)))).toEqual(c.want);
				} catch (e) {
					expect((e as Error).message).toMatch(/came back as/);
					refused++;
				}
			}
			expect(refused).toBeGreaterThan(0);
			ix.close();
		});
	}
});
