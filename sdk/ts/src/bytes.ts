/** A copy with a buffer of its own. (`b.slice()` is a view when a store gives a Node Buffer.) */
export const copyBytes = (b: Uint8Array): Uint8Array<ArrayBuffer> => new Uint8Array(b);
