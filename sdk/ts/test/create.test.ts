/** A creation that stops before its end: the next creator with the same options finishes it. */
import { describe, expect, it } from "vitest";
import { createLexicalGeneration, gcGeneration, keys, MemoryBlobStore, setCurrent, type CreateGenerationOptions } from "../src/index.js";
import { rng, thread, unitRows } from "./helpers.js";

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
