/** Keep the revision and its readers alive until all sibling operations finish, even on error. */
export async function join<T extends readonly unknown[]>(work: readonly [...T]): Promise<{ -readonly [K in keyof T]: Awaited<T[K]> }> {
	try {
		return await Promise.all(work);
	} catch (error) {
		await Promise.allSettled(work);
		throw error;
	}
}
