/** A creation that stops before its end: the next creator with the same options finishes it. */
import { describe, expect, it } from "vitest";
import { copyObjects, createLexicalGeneration, gcGeneration, keys, MemoryBlobStore, PrefixedBlobStore, setCurrent, snapshotKeys, type BlobStore, type CreateGenerationOptions } from "../src/index.js";
import { buildGen, rng, thread, unitRows } from "./helpers.js";

const DIM = 8;
const VEC = unitRows(1, DIM, rng(1));

/** Stops, as a process that dies, before the write of an index object after `writes`. */
class DyingStore extends MemoryBlobStore {
	writes = Number.POSITIVE_INFINITY;
	override async put(...a: Parameters<MemoryBlobStore["put"]>) {
		if (a[0].startsWith("idx/") && this.writes-- <= 0) throw new Error("died");
		return super.put(...a);
	}
}

async function dies(store: DyingStore, writes: number, create: () => Promise<unknown>): Promise<void> {
	store.writes = writes;
	await expect(create()).rejects.toThrow("died");
	store.writes = Number.POSITIVE_INFINITY;
}

const dense = (store: MemoryBlobStore, opts: Partial<CreateGenerationOptions> = {}) => thread.createGeneration({ store, gen: "g", dim: DIM, lex: { text: true }, attrs: { tag: { bits: 4 } }, ...opts });

async function works(store: MemoryBlobStore, vectors: boolean, gen?: string): Promise<void> {
	const ix = await thread.open({ store, gen, cache: false });
	await ix.upsert({ keys: ["a"], texts: ["hello"], ...(vectors ? { vectors: VEC } : {}) });
	expect((await ix.search({ text: "hello" })).hits).toHaveLength(1);
	if (vectors) expect((await ix.query(VEC, { topK: 1 })).hits).toHaveLength(1);
	ix.close();
}

describe("a creation that stopped", () => {
	const means = unitRows(20, DIM, rng(2));
	it.each<[string, number, boolean, (s: MemoryBlobStore, notes: number) => Promise<unknown>, string?]>([
		["one cell", 6, true, (s, notes) => dense(s, { notes })],
		["given means", 25, true, (s) => dense(s, { means })],
		["beside the current one", 5, true, (s) => dense(s, { setCurrent: false }), "g"],
		["lexical", 2, false, (s, notes) => createLexicalGeneration({ store: s, gen: "g", lex: { text: true }, notes })],
	])("is finished by the next one, from each write: %s", async (_, writes, vectors, create, gen) => {
		const whole = new MemoryBlobStore();
		await create(whole, 0);
		expect(whole.objects.size).toBe(writes);
		for (let n = 0; n < writes; n++) {
			const store = new DyingStore();
			await dies(store, n, () => create(store, 0));
			expect(store.objects.size).toBe(n);
			await create(store, 1);
			expect([...store.objects.keys()].sort()).toEqual([...whole.objects.keys()].sort());
			for (const [k, o] of whole.objects) if (!k.endsWith(".json")) expect(store.objects.get(k)!.bytes).toEqual(o.bytes);
			// The pointer's copy of the manifest is the stored one, not the second creator's.
			if (!gen) expect(JSON.parse(new TextDecoder().decode((await store.get(keys.current()))!)).manifest).toEqual(JSON.parse(new TextDecoder().decode((await store.get(keys.manifest("g", 0)))!)));
			await expect(create(store, 2)).rejects.toMatchObject({ status: 409 });
			await works(store, vectors, gen);
			await expect(create(store, 2)).rejects.toMatchObject({ status: 409 });
		}
	});

	it("is finished by a bulk build, which loads its documents into it", async () => {
		for (let n = 1; n < 6; n++) {
			const store = new DyingStore();
			const b = await thread.bulkBuild({ store, gen: "g", dim: DIM, lex: { text: true } });
			await b.add({ keys: ["a", "b"], texts: ["hello", "x"], vectors: unitRows(2, DIM, rng(3)) });
			await b.seal();
			await dies(store, n, async () => {
				while (!(await b.step({ deadlineMs: 10_000 })).done);
			});
			const again = await thread.bulkBuild({ store, gen: "g" });
			while (!(await again.step({ deadlineMs: 10_000 })).done);
			await works(store, true, "g");
			again.close();
			b.close();
		}
	});

	it("is not finished with other options or other means", async () => {
		const store = new DyingStore();
		await dies(store, 4, () => dense(store, { means }));
		await expect(dense(store, { means, lex: {} })).rejects.toMatchObject({ status: 409, message: expect.stringContaining("other options") });
		await expect(dense(store, { means: unitRows(20, DIM, rng(9)) })).rejects.toMatchObject({ status: 409, message: expect.stringContaining("other means") });
		await dense(store, { means });
	});

	it("is not seen in a generation whose first objects were collected", async () => {
		const store = new MemoryBlobStore();
		await dense(store, { setCurrent: false, compaction: { maxDeltas: 0, maxCellEntries: 100 } });
		const ix = await thread.open({ store, gen: "g", cache: false });
		for (const k of ["a", "b"]) {
			await ix.upsert({ keys: [k], texts: [k], vectors: VEC });
			await ix.compact({ force: true });
		}
		ix.close();
		await gcGeneration(store, { gen: "g", keep: 1, graceSec: 0, dryRun: false });
		expect(await store.head(keys.slab("g", 0))).toBeNull();
		await expect(dense(store, { setCurrent: false, compaction: { maxDeltas: 0, maxCellEntries: 100 } })).rejects.toMatchObject({ status: 409 });
		expect(await store.head(keys.slab("g", 0))).toBeNull();
	});

	it("does not move the pointer back when the first creator was only slow", async () => {
		const store = new MemoryBlobStore();
		const put = store.put.bind(store);
		let go = () => {};
		const held = new Promise<void>((r) => (go = r));
		let slow = true;
		const slowStore = Object.assign(Object.create(store) as MemoryBlobStore, {
			put: async (...a: Parameters<MemoryBlobStore["put"]>) => {
				if (slow && a[0] === keys.slab("g", 0)) await held;
				return put(...a);
			},
		});
		const first = dense(slowStore);
		while (!(await store.head(keys.slabsTable("g", 0)))) await new Promise((r) => setTimeout(r, 1));
		await dense(store);
		await works(store, true);
		slow = false;
		go();
		expect(await first).toMatchObject({ rev: 0, currentUpdated: false });
		const ix = await thread.open({ store, cache: false });
		expect(ix.rev).toBe(1);
		expect((await ix.query(VEC, { topK: 1 })).hits).toHaveLength(1);
		ix.close();
	});

	// `during` runs while the creator is at its slab, after the lock and before the pointer.
	const creates = async (store: MemoryBlobStore, during: () => Promise<unknown>) => {
		let first = true;
		const slow = Object.assign(Object.create(store) as MemoryBlobStore, {
			put: async (...a: Parameters<MemoryBlobStore["put"]>) => {
				if (first && a[0] === keys.slab("g", 0)) {
					first = false;
					await during();
				}
				return store.put(...a);
			},
		});
		return dense(slow);
	};
	const live = async (store: MemoryBlobStore) => {
		const ix = await thread.open({ store, cache: false });
		ix.close();
		return [ix.gen, ix.rev];
	};
	const lexical = (store: MemoryBlobStore, gen: string) => createLexicalGeneration({ store, gen, lex: { text: true } });

	it.each([
		["another creator finished it, wrote to it, and switched to a newer one", null, async (s: MemoryBlobStore) => (await dense(s), await works(s, true), await lexical(s, "newer"))],
		["another generation went live first", null, (s: MemoryBlobStore) => lexical(s, "newer")],
		["another generation replaced the one that was live", "old", (s: MemoryBlobStore) => lexical(s, "newer")],
		["it was finished, written to, and the old one is back", "newer", async (s: MemoryBlobStore) => (await dense(s), await works(s, true), await setCurrent(s, { gen: "newer" }))],
	])("does not undo a switch that came while it was slow: %s", async (_, before, during) => {
		const store = new MemoryBlobStore();
		if (before) await lexical(store, before);
		expect(await creates(store, () => during(store))).toMatchObject({ currentUpdated: false });
		expect(await live(store)).toEqual(["newer", 0]);
	});

	it("replaces the live generation also when that one had a write meanwhile", async () => {
		const store = new MemoryBlobStore();
		await lexical(store, "old");
		expect(await creates(store, () => works(store, false))).toMatchObject({ currentUpdated: true });
		expect(await live(store)).toEqual(["g", 0]);
	});
});

/** Every object of a store with its etag: a put changes it, also one of the same bytes. */
const etags = (store: MemoryBlobStore) => [...store.objects].map(([k, o]) => [k, o.etag]).sort();

const conflict = { status: 409 };

describe("a creator that finds the name in use writes nothing", () => {
	const other = { dim: 4, attrs: undefined } satisfies Partial<CreateGenerationOptions>;
	const lexical = (store: BlobStore) => createLexicalGeneration({ store, gen: "g", lex: { text: true } });

	it.each<[string, Partial<CreateGenerationOptions>]>([
		["the same options", {}],
		["other options", other],
	])("a complete generation, live or not: %s", async (_, opts) => {
		for (const first of [{}, { setCurrent: false }]) {
			const store = new MemoryBlobStore();
			await dense(store, first);
			const before = etags(store);
			await expect(dense(store, { ...first, ...opts })).rejects.toMatchObject(conflict);
			await works(store, true, "g");
			const written = etags(store);
			await expect(dense(store, { ...first, ...opts })).rejects.toMatchObject(conflict);
			expect(etags(store)).toEqual(written);
			expect(before.every(([k, e]) => k === keys.current() || store.objects.get(k)!.etag === e)).toBe(true);
		}
	});

	it("an unfinished generation of other options", async () => {
		const store = new DyingStore();
		await dies(store, 3, () => dense(store));
		const before = etags(store);
		await expect(dense(store, other)).rejects.toMatchObject(conflict);
		expect(etags(store)).toEqual(before);
	});

	/** A copy of rev 2 of an index: no manifest of rev 0 or 1, but base slabs of rev 0 with documents. */
	async function copyOf(pointer: boolean) {
		const b = await buildGen("g", 2);
		const ix = await thread.open({ store: b.store, cache: false });
		await ix.configureLexical({ text: true });
		await ix.upsert({ ids: [9000], texts: ["hello"], vectors: unitRows(1, b.dim, rng(5)) });
		const copy = new MemoryBlobStore();
		await copyObjects(b.store, copy, snapshotKeys(ix.revision));
		if (pointer) await setCurrent(copy, { gen: "g", rev: 2 });
		ix.close();
		expect(copy.objects.has(keys.manifest("g", 0)) || copy.objects.has(keys.manifest("g", 1))).toBe(false);
		expect(copy.objects.has(keys.slab("g", 0))).toBe(true);
		return { copy, dim: b.dim, query: b.vectors.subarray(0, b.dim) };
	}
	const creators: [string, (s: BlobStore, dim: number) => Promise<unknown>][] = [
		["dense", (s, dim) => thread.createGeneration({ store: s, gen: "g", dim })],
		["dense of another size", (s) => thread.createGeneration({ store: s, gen: "g", dim: 4 })],
		["dense with means", (s, dim) => thread.createGeneration({ store: s, gen: "g", dim, means: unitRows(8, dim, rng(9)), setCurrent: false })],
		["lexical", lexical],
		["bulk build", (s, dim) => thread.bulkBuild({ store: s, gen: "g", dim })],
	];
	it.each(creators)("a copy of one later revision: %s", async (_, create) => {
		for (const pointer of [true, false]) {
			const { copy, dim, query } = await copyOf(pointer);
			const before = etags(copy);
			await expect(create(copy, dim)).rejects.toMatchObject(conflict);
			expect(etags(copy)).toEqual(before);
			const ix = await thread.open({ store: copy, gen: "g", cache: false });
			expect(ix.rev).toBe(2);
			expect((await ix.query(query, { topK: 1 })).hits[0].id).toBe(0);
			ix.close();
		}
	});

	it("a copy in a store that cannot list, also under a wrapper", async () => {
		for (const wrap of [(s: BlobStore) => s, (s: BlobStore) => new PrefixedBlobStore(s, "")])
			for (const pointer of [true, false]) {
				const { copy, dim } = await copyOf(pointer);
				const store = wrap(Object.assign(Object.create(copy) as MemoryBlobStore, { list: undefined }));
				const before = etags(copy);
				for (const [name, create] of creators.slice(0, 3)) await expect(create(store, dim), name).rejects.toMatchObject(conflict);
				// With no pointer nothing says that rev 2 is there. The creator then stops at the first object that is not its own.
				const now = new Map(etags(copy) as [string, string][]);
				for (const [k, e] of before) expect(now.get(k as string)).toBe(e);
				if (pointer) expect(now.size).toBe(before.length);
			}
	});

	it("objects of another index without a manifest", async () => {
		const { store: from, dim } = await buildGen("g", 2);
		const store = new MemoryBlobStore();
		await copyObjects(from, store, [keys.slab("g", 0)]);
		const slab = store.objects.get(keys.slab("g", 0))!.etag;
		await expect(thread.createGeneration({ store, gen: "g", dim })).rejects.toMatchObject({ ...conflict, message: expect.stringContaining(keys.slab("g", 0)) });
		expect(store.objects.get(keys.slab("g", 0))!.etag).toBe(slab);
		expect(store.objects.has(keys.current())).toBe(false);
	});
});

describe("two creators at the same time", () => {
	/** The first creator, with the whole of the second one before its put `n`. */
	async function race(n: number, first: Partial<CreateGenerationOptions>, second: Partial<CreateGenerationOptions>) {
		const store = new MemoryBlobStore();
		let at = 0;
		const outcome: { second?: PromiseSettledResult<unknown> } = {};
		const slow = Object.assign(Object.create(store) as MemoryBlobStore, {
			put: async (...a: Parameters<MemoryBlobStore["put"]>) => {
				if (at++ === n) [outcome.second] = await Promise.allSettled([dense(store, second)]);
				return store.put(...a);
			},
		});
		const [one] = await Promise.allSettled([dense(slow, first)]);
		return { store, one, two: outcome.second! };
	}
	const means = [2, 3].map((seed) => unitRows(20, DIM, rng(seed)));

	it("with the same options make one generation, and write each object once", async () => {
		const whole = new MemoryBlobStore();
		await dense(whole, { means: means[0] });
		for (let n = 0; n < 25; n++) {
			const { store, one, two } = await race(n, { means: means[0] }, { means: means[0] });
			// Before the manifest of the first one, the second one makes all of it: the name is then in use.
			expect([one.status, two.status]).toEqual([n === 0 ? "rejected" : "fulfilled", "fulfilled"]);
			expect([...store.objects.keys()].sort()).toEqual([...whole.objects.keys()].sort());
			for (const [k, o] of whole.objects) if (!k.endsWith(".json")) expect(store.objects.get(k)!.bytes).toEqual(o.bytes);
			await works(store, true);
		}
	});

	it.each<[string, Partial<CreateGenerationOptions>, Partial<CreateGenerationOptions>]>([
		["other options", { means: means[0] }, { means: means[0], lex: { text: true, k1: 2 } }],
		["other means", { means: means[0] }, { means: means[1] }],
	])("with %s: one gets it, whole, and the other one a 409", async (_, first, second) => {
		const winners = new Set<number>();
		for (let n = 0; n < 25; n++) {
			const { store, one, two } = await race(n, first, second);
			expect([one.status, two.status].sort()).toEqual(["fulfilled", "rejected"]);
			expect((one.status === "rejected" ? one : (two as PromiseRejectedResult)).reason).toMatchObject(conflict);
			const won = one.status === "fulfilled" ? first : second;
			winners.add(won === first ? 1 : 2);
			const whole = new MemoryBlobStore();
			await dense(whole, won);
			expect([...store.objects.keys()].sort()).toEqual([...whole.objects.keys()].sort());
			for (const [k, o] of whole.objects) if (!k.endsWith(".json")) expect(store.objects.get(k)!.bytes, k).toEqual(o.bytes);
			await works(store, true);
		}
		expect(winners.size).toBe(2);
	});
});

describe("a bulk build that finds its name in use at its create phase", () => {
	const build = async (store: DyingStore) => {
		const b = await thread.bulkBuild({ store, gen: "g", dim: DIM, lex: { text: true } });
		await b.add({ keys: ["a", "b"], texts: ["hello", "x"], vectors: unitRows(2, DIM, rng(3)) });
		await b.seal();
		// Its first write under idx/ is the one of the create phase.
		await dies(store, 0, () => b.step({ deadlineMs: 10_000 }));
		expect(b.state.phase).toBe("create");
		return b;
	};
	it("does not load its documents into another generation with as many cells", async () => {
		for (const during of [(s: MemoryBlobStore) => dense(s, { attrs: undefined, setCurrent: false }), async (s: MemoryBlobStore) => (await dense(s, { attrs: undefined, setCurrent: false }), await works(s, true, "g"))]) {
			const store = new DyingStore();
			const b = await build(store);
			await during(store);
			const before = etags(store);
			await expect(b.step({ deadlineMs: 10_000 })).rejects.toMatchObject(conflict);
			expect(etags(store)).toEqual(before);
			b.close();
		}
	});
});
