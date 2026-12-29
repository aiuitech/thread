/**
 * Indexes the Rust SDK wrote (`crates/thread-sdk/tests/write_proofs.rs`), read by this SDK. Each fixture in
 * `test/fixtures/rust/` holds the objects the Rust writer wrote and `<name>.json` the answers the Rust SDK gives. A
 * continued fixture holds only the objects Rust added on top of a TypeScript fixture of `test/fixtures/read/`: the
 * index is the two together.
 *
 * Ids, their order, keyword scores, fused scores, documents, keys and filter words must be equal; cosine scores
 * agree to a relative 1e-5 (the wasm build of the core adds dot products in another order than a native build).
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { MemoryBlobStore, type BlobStore } from "../src/index.js";
import { FileBlobStore } from "../src/node.js";
import { buildRoutingObjects } from "../src/routing.js";
import { answer, type Req } from "./fixture-answers.js";
import { thread } from "./helpers.js";

const FIXTURES = path.join(path.dirname(fileURLToPath(import.meta.url)), "fixtures");
const BASES: Record<string, string | undefined> = { "lexical-continued": "lexical", "sq4-continued": "sq4", "sq4-routed": "sq4", "lexical-derived": "lexical", "dense-rust": undefined };

interface RustFixture {
	name: string;
	gen: string;
	rev: number;
	cases: { req: Req; want: unknown }[];
}

/** The fixture's objects over those of the TypeScript fixture it continues. */
async function storeOf(name: string): Promise<BlobStore> {
	const mem = new MemoryBlobStore();
	const base = BASES[name];
	for (const dir of [base ? path.join(FIXTURES, "read", base) : null, path.join(FIXTURES, "rust", name)]) {
		if (!dir) continue;
		const files = new FileBlobStore(dir);
		for (const key of await files.list("")) await mem.put(key, new Uint8Array((await files.get(key))!));
	}
	return mem;
}

/** Paths whose numbers are cosines: equal to a relative 1e-5. */
function approx(kind: string, mode: string | undefined, p: string[]): boolean {
	if (kind === "query") return p.length === 3 && p[0] === "hits" && p[2] === "1";
	if (kind === "search") return (p.length === 4 && p[0] === "hits" && p[2] === "2" && p[3] === "1") || (mode === "dense" && p.length === 3 && p[0] === "hits" && p[2] === "1");
	return false;
}

function diff(kind: string, mode: string | undefined, want: unknown, got: unknown, p: string[], out: string[]): void {
	if (typeof want === "number" && typeof got === "number") {
		const ok = approx(kind, mode, p) ? Math.abs(want - got) <= Math.max(1e-6, 1e-5 * Math.max(Math.abs(want), Math.abs(got))) : want === got;
		if (!ok) out.push(`${p.join(".")}: want ${want}, got ${got}`);
	} else if (Array.isArray(want) && Array.isArray(got)) {
		if (want.length !== got.length) out.push(`${p.join(".")}: want ${JSON.stringify(want)}, got ${JSON.stringify(got)}`);
		else want.forEach((w, i) => diff(kind, mode, w, got[i], [...p, String(i)], out));
	} else if (want && got && typeof want === "object" && typeof got === "object") {
		for (const [k, w] of Object.entries(want)) diff(kind, mode, w, (got as Record<string, unknown>)[k] ?? null, [...p, k], out);
	} else if (JSON.stringify(want) !== JSON.stringify(got)) out.push(`${p.join(".")}: want ${JSON.stringify(want)}, got ${JSON.stringify(got)}`);
}

describe("Rust-written fixtures (crates/thread-sdk/tests/write_proofs.rs)", () => {
	for (const name of Object.keys(BASES)) {
		it(`${name}: this SDK reads what the Rust SDK wrote and gives its answers`, { timeout: 60_000 }, async () => {
			const fx = JSON.parse(fs.readFileSync(path.join(FIXTURES, "rust", `${name}.json`), "utf8")) as RustFixture;
			const ix = await thread.open({ store: await storeOf(name), cache: false, refreshInterval: 0 });
			expect([ix.gen, ix.rev]).toEqual([fx.gen, fx.rev]);
			const failures: string[] = [];
			for (const c of fx.cases) {
				const got = JSON.parse(JSON.stringify(await answer(ix, c.req))) as unknown;
				const out: string[] = [];
				diff(c.req.kind, (c.want as { mode?: string }).mode, c.want, got, [], out);
				if (out.length) failures.push(`${c.req.kind} ${JSON.stringify(c.req).slice(0, 100)}:\n  ${out.join("\n  ")}`);
			}
			ix.close();
			expect(failures, failures.join("\n")).toEqual([]);
			expect(fx.cases.length).toBeGreaterThan(10);
		});
	}

	it("sq4-routed: the tree and the routing tables of a Rust compaction are the ones this SDK builds", async () => {
		const store = await storeOf("sq4-routed");
		const ix = await thread.open({ store, cache: false, refreshInterval: 0 });
		const m = ix.manifest;
		ix.close();
		expect(m.change).toMatchObject({ op: "compact", splits: expect.any(Array) });
		expect(m.k2).toBeGreaterThan(5);
		const fine = (await store.get(m.files!.fine))!;
		const means = new Float32Array(new Uint8Array(fine).buffer);
		expect(means.length).toBe(m.k2 * m.dim);
		const t = m.tree! as unknown as { key: string; groups: number; iters: number; seed: number };
		const tree = new Uint8Array((await store.get(t.key))!);
		const mine = thread.wasm.build_centroid_tree(means, m.dim, t.groups, t.iters, t.seed);
		// The same groups and members; the group means agree up to the order of the additions.
		const words = (b: Uint8Array) => ({ u: new Uint32Array(b.slice().buffer), f: new Float32Array(b.slice().buffer) });
		const [a, b] = [words(tree), words(mine)];
		expect(a.u.length).toBe(b.u.length);
		expect([...a.u].filter((x, i) => x !== b.u[i] && Math.abs(a.f[i]! - b.f[i]!) > 1e-6)).toEqual([]);
		const { objects, routing } = buildRoutingObjects(thread.wasm, { fineKey: m.files!.fine, fine: means, dim: m.dim, grouped: { gen: ix.gen, rev: m.rev!, treeKey: t.key, tree, elem: "i8" } });
		expect(m.routing).toEqual(routing);
		for (const [key, bytes] of objects) expect(new Uint8Array((await store.get(key))!), key).toEqual(bytes);
	});
});
