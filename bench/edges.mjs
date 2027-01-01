#!/usr/bin/env node
/**
 * Reads over the edges of an index with the TypeScript SDK in this process (docs/edges.md): what a graph step adds to
 * a search. It builds an index with random edges and one hub, then measures `neighbors`, `edgeCounts` and `traverse`
 * from a set of start keys, on an open handle (warm) and on a new one over a store with a network model (cold).
 *
 *   (cd sdk/ts && npm run build)
 *   node bench/edges.mjs                                  # 500,000 documents, 10 edges each, a hub of 50,000
 *   node bench/edges.mjs --indexes 11                     # the same documents over 11 indexes, asked side by side
 *   node bench/edges.mjs --docs 50000 --n 100 --json
 *
 * Options: --docs N, --edges E (per document), --hub H (edges that point to one node), --indexes I, --segments S (0:
 * one segment after a full compaction; S: that, and S later upserts on top), --seeds K (start keys of a walk, default
 * 100), --n runs, --network MS:MB[,MS:MB] (the cold stores: each request waits MS, then transfers at MB megabytes a
 * second; default 20:100,3:400, a bucket and a cache nearby), --inflight C (requests at a time for each index),
 * --memory MB (`lexTransientBytes`, default that of the SDK), --json.
 *
 * With several indexes the edges cross them: `traverse({ others })` walks them as one graph, and the other reads ask each
 * index.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const dist = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../sdk/ts/dist");
if (!fs.existsSync(path.join(dist, "edges.js"))) {
	console.error("sdk/ts/dist is missing or old: cd sdk/ts && npm run build");
	process.exit(1);
}
const { Thread, MemoryBlobStore, createLexicalGeneration } = await import(path.join(dist, "index.js"));
const args = {};
for (let i = 2; i < process.argv.length; i++) {
	const m = process.argv[i].match(/^--(\S+)$/);
	if (m) args[m[1]] = process.argv[i + 1] && !process.argv[i + 1].startsWith("--") ? process.argv[++i] : "1";
}
const num = (k, d) => Number(args[k] ?? d);
const DOCS = num("docs", 500_000);
const EDGES = num("edges", 10);
const HUB = num("hub", 50_000);
const INDEXES = num("indexes", 1);
const LATER = num("segments", 0);
const SEEDS = num("seeds", 100);
const N = num("n", 50);
const NETWORKS = String(args.network ?? "20:100,3:400").split(",").map((n) => n.split(":").map(Number));
const MEMORY = args.memory ? { lexTransientBytes: num("memory", 0) * 1e6 } : {};
const INFLIGHT = num("inflight", 32);

const thread = await Thread.init({ wasmModule: new WebAssembly.Module(fs.readFileSync(path.join(dist, "wasm/thread_bg.wasm"))) });

let s = 7;
const rnd = () => {
	s = (s + 0x6d2b79f5) >>> 0;
	let t = s;
	t = Math.imul(t ^ (t >>> 15), t | 1);
	t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
	return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};
const int = (n) => Math.floor(rnd() * n);
const key = (i) => `s3://bucket-${i % INDEXES}/records/${(i % 97).toString(36)}/${i}.md`;
const TYPES = ["cites", "mentions", "part-of", "same-as"];
const edgesOf = (i) => {
	const m = new Map();
	if (i < HUB) m.set("hub", { type: "mentions", target: "entity:hub" });
	while (m.size < EDGES) {
		// Half of the links stay near, as the links of a folder do.
		const t = rnd() < 0.5 ? Math.min(DOCS - 1, Math.max(0, i - 50 + int(100))) : int(DOCS);
		const e = { type: TYPES[int(4)], target: key(t) };
		m.set(`${e.type} ${e.target}`, e);
	}
	return [...m.values()];
};

/** A store over a network: each request waits for one of `INFLIGHT` connections, then for the latency and the bytes. */
class NetworkStore {
	remote = true;
	inflight = INFLIGHT;
	requests = 0;
	bytes = 0;
	#free = INFLIGHT;
	#queue = [];
	constructor(inner, [latency, mbps]) {
		this.inner = inner;
		this.latency = latency;
		this.mbps = mbps;
	}
	async #send(read) {
		if (this.#free > 0) this.#free--;
		else await new Promise((go) => this.#queue.push(go));
		try {
			const r = await read();
			const n = r?.byteLength ?? r?.bytes?.byteLength ?? 0;
			this.requests++;
			this.bytes += n;
			await new Promise((go) => setTimeout(go, this.latency + n / (this.mbps * 1000)));
			return r;
		} finally {
			const next = this.#queue.shift();
			if (next) next();
			else this.#free++;
		}
	}
	get(k, range, o) {
		return this.#send(() => this.inner.get(k, range, o));
	}
	head(k) {
		return this.#send(() => this.inner.head(k));
	}
}

const round = (x, d = 1) => Math.round(x * 10 ** d) / 10 ** d;
const pct = (xs, p) => xs.sort((a, b) => a - b)[Math.min(xs.length - 1, Math.floor(p * xs.length))];
const log = (...a) => !args.json && console.log(...a);

// ---- build ----
const stores = [];
const t0 = performance.now();
let lastUpsert = 0;
let upserts = 0;
for (let x = 0; x < INDEXES; x++) {
	const store = new MemoryBlobStore();
	await createLexicalGeneration({ store, gen: "bench", lex: {} });
	const ix = await thread.open({ store, cache: false });
	const mine = [];
	for (let i = x; i < DOCS; i += INDEXES) mine.push(i);
	const put = async (ids, scope) => {
		const input = { keys: ids.map(key), edges: ids.map(edgesOf), ...(scope ? { scope } : {}) };
		const t = performance.now();
		await ix.upsert(input);
		lastUpsert += performance.now() - t;
		upserts++;
	};
	for (let a = 0; a < mine.length; a += 4096) await put(mine.slice(a, a + 4096));
	const t = performance.now();
	await ix.compactSegments();
	if (x === 0) log(`full compaction of one index: ${round(performance.now() - t, 0)} ms`);
	for (let j = 0; j < LATER; j++) await put(Array.from(new Set(Array.from({ length: 100 }, () => mine[int(mine.length)]))), "edges");
	stores.push(store);
	ix.close();
}
const seg = stores.map((st) => [...st.objects].filter(([k]) => k.includes("/seg/base.")).reduce((n, [, o]) => Math.max(n, o.bytes.byteLength), 0));
log(`${DOCS} documents, ${DOCS * EDGES} edges, hub ${HUB}, ${INDEXES} index(es), ${LATER} later segment(s): built in ${round((performance.now() - t0) / 1000)} s`);
log(`upsert of up to 4,096 documents with their edges: ${round(lastUpsert / upserts)} ms; segments ${round(seg.reduce((a, b) => a + b, 0) / 1e6)} MB (keys and edges)`);

// ---- reads ----
const open = (wrap) => Promise.all(stores.map((st) => thread.open({ store: wrap ? wrap(st) : st, cache: false, refreshInterval: 0, ...MEMORY })));

/** A walk over all the indexes as one graph. */
const walk = ([first, ...others], seeds, opts) => first.traverse(seeds, { ...opts, others });
const seedsOf = () => Array.from(new Set(Array.from({ length: SEEDS }, () => key(int(DOCS)))));
const READS = {
	"counts of the hub": (ixs) => Promise.all(ixs.map((ix) => ix.edgeCounts(["entity:hub"]))),
	"first page of the hub": (ixs) => Promise.all(ixs.map((ix) => ix.neighbors(["entity:hub"], { direction: "in" }))),
	[`neighbors of ${SEEDS} keys`]: (ixs) => Promise.all(ixs.map((ix) => ix.neighbors(seedsOf()))),
	[`1 step from ${SEEDS} keys`]: (ixs) => walk(ixs, seedsOf(), { steps: 1 }),
	[`2 steps from ${SEEDS} keys`]: (ixs) => walk(ixs, seedsOf(), { steps: 2 }),
	[`2 steps from ${SEEDS} keys, both ways`]: (ixs) => walk(ixs, seedsOf(), { steps: 2, direction: "both" }),
};
const rows = [];
const warm = await open();
for (const [name, read] of Object.entries(READS)) {
	for (let i = 0; i < 5; i++) await read(warm);
	const ms = [];
	for (let i = 0; i < N; i++) {
		const t = performance.now();
		await read(warm);
		ms.push(performance.now() - t);
	}
	const row = { read: name, warm_p50_ms: round(pct(ms, 0.5), 2), warm_p95_ms: round(pct(ms, 0.95), 2) };
	rows.push(row);
	const COLD = 5;
	for (const net of NETWORKS) {
		const cold = [];
		let requests = 0;
		let bytes = 0;
		for (let i = 0; i < COLD; i++) {
			const nets = [];
			const ixs = await open((st) => (nets.push(new NetworkStore(st, net)), nets.at(-1)));
			const before = nets.reduce((a, n) => [a[0] + n.requests, a[1] + n.bytes], [0, 0]);
			const t = performance.now();
			await read(ixs);
			cold.push(performance.now() - t);
			requests += nets.reduce((a, n) => a + n.requests, 0) - before[0];
			bytes += nets.reduce((a, n) => a + n.bytes, 0) - before[1];
			for (const ix of ixs) ix.close();
		}
		row[`cold_${net[0]}ms`] = round(pct(cold, 0.5), 0);
		row.requests = round(requests / COLD, 0);
		row.MB = round(bytes / COLD / 1e6, 1);
	}
}
if (args.json) console.log(JSON.stringify({ docs: DOCS, edges: EDGES, hub: HUB, indexes: INDEXES, later: LATER, seeds: SEEDS, networks: NETWORKS, ...MEMORY, inflight: INFLIGHT, rows }));
else console.table(rows);
