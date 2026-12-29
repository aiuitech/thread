import type { BlobRange } from "./store.js";
import { ThreadError } from "./wire.js";

/**
 * `got`, when it is what `ranges` of `key` asked for: a store that answers with a range missing, or with one of another
 * length, must not become a hit without its payload or a search without a posting list.
 */
export function checkRanges(key: string, ranges: readonly BlobRange[], got: Uint8Array[]): Uint8Array[] {
	if (got.length !== ranges.length) throw new ThreadError(`${key}: ${ranges.length} ranges came back as ${got.length}`);
	ranges.forEach((r, i) => {
		if (got[i].byteLength !== r.length) throw new ThreadError(`${key} [${r.offset}, +${r.length}) came back as ${got[i].byteLength} bytes`);
	});
	return got;
}
