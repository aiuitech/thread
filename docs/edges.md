# Edges

An edge is a typed link from a document to something else: another document, a URL, a person, a topic. Edges make
an index a small graph. You can ask what a document points to, what points to it, and what is two steps away.

```ts
await index.upsert({
  keys: ["notes/deploy.md"],
  texts: [text],
  edges: [[
    { type: "cites", target: "notes/rollback.md" },
    { type: "mentions", target: "person:ada", meta: "line 12" },
  ]],
});

const { nodes } = await index.neighbors(["notes/rollback.md"], { direction: "in" });
nodes.get("notes/rollback.md").edges;     // [{ type: "cites", key: "notes/deploy.md" }]
```

```python
index.upsert(keys=["notes/deploy.md"], texts=[text], edges=[[("cites", "notes/rollback.md"), ("mentions", "person:ada", "line 12")]])

index.neighbors(["notes/rollback.md"], direction="in")["notes/rollback.md"].edges
# [Neighbor(type="cites", key="notes/deploy.md", meta=None)]
```

Edges need [keys](keys.md): an edge starts at the key of its document.

## What an edge is

| Part | What it is |
|---|---|
| Source | The key of the document that you write the edge with |
| `type` | What the edge says: `cites`, `part-of`, `same-as`. Use a small set of types. |
| `target` | Any string. It can be the key of a document here, the key of a document in another index, or a name that has no document. |
| `meta` | Optional. A short string that comes back with the edge: where it was found, who said it. |

A document has at most one edge with the same type and target.

**The target does not have to exist.** An edge to a document that you write next week works: both ends are names,
and nothing checks them. So a target must be written in exactly the same way as the key that it means.
`notes/a b.md` and `notes/a%20b.md` are two different nodes.

## Write edges

An upsert replaces the whole document, and its edges are part of it. An upsert without `edges` leaves the document
with none.

To change only the edges, use `scope: "edges"`. The text, the meta and the vector stay as they are, nothing is
embedded again, and the document must exist.

```ts
await index.upsert({ keys: ["notes/deploy.md"], edges: [[{ type: "cites", target: "notes/v2.md" }]], scope: "edges" });
```

The list that you give becomes the full list. To add one edge, read the edges of the document, add yours, and write
them all.

| Write | The edges of the document |
|---|---|
| `upsert({ keys, texts, edges })` | The new list |
| `upsert({ keys, texts })` | None |
| `upsert({ keys, edges, scope: "edges" })` | The new list. The rest of the document stays. |
| `upsert({ keys, texts, scope: "lexical" })`, `upsert({ keys, vectors, scope: "dense" })` | No change |
| `deleteKeys(keys)` | The edges that start at the document go. Those that point to it stay. |

## Read edges

| Question | TypeScript | Python |
|---|---|---|
| What does this point to? | `index.neighbors([key])` | `index.neighbors([key])` |
| What points to this? | `index.neighbors([key], { direction: "in" })` | `index.neighbors([key], direction="in")` |
| How many edges, by type? | `index.edgeCounts([key])` | `index.edge_counts([key])` |
| What is near these? | `index.traverse(keys, { steps: 2 })` | `index.traverse(keys, steps=2)` |

All of them take many keys in one call, and `types` to follow only some edges. Rust has the same calls
([Rust SDK](rust-sdk.md#the-calls)).

`neighbors` returns the edges by type and then by key, 100 for each key by default. For more, ask one key at a time and
continue with `after`:

```ts
let after;
do {
  const page = (await index.neighbors(["person:ada"], { direction: "in", limit: 1000, after })).nodes.get("person:ada");
  for (const { type, key, meta } of page.edges) console.log(type, key, meta);
  after = page.more ? page.next : undefined;
} while (after);
```

`edgeCounts` is one small read, also for a node with a million edges. After a replace or a delete, a count of the
edges that point to a node can be too high until the next compaction. `exact: false` in the result tells you. Pass
`{ exact: true }` to leave the hidden edges out.

### Walk the graph from search hits

`traverse` starts at some keys and follows edges for 1 to 8 steps. A common use is to widen a search: take the keys of
the hits, and find what they have in common.

```ts
const near = await index.traverse(hitKeys, { steps: 2, direction: "both" });
near.nodes[0];
// { key: "notes/rollback.md", step: 1, paths: 7, via: { key: "notes/deploy.md", type: "cites", direction: "out" } }
```

`paths` is the number of edges that lead to the node in the step that found it. Within a step the nodes with the most
paths come first; nodes with the same number come in an order that is always the same (sorted by key in the result).
A node comes back once, at the step that first reached it, and a start key never comes back.

Three limits keep a walk small:

| Option | Default | What it does |
|---|---|---|
| `limit` | 100 | Nodes returned for each step |
| `maxFrontier` | 1,000 | Nodes that the next step starts from, those with the most paths |
| `maxDegree` | 1,000 | A node with more edges than this is returned but not followed. It is listed in `stopped`. |

`maxDegree` matters most. When half of your documents point to one node, that node says little about any of them, and a
walk through it would reach everything. Edges that a replace or a delete has hidden do not count. There is one
exception: when a segment holds more than four times `maxDegree` edges into a node, the walk does not read that list, and
counts its hidden edges too until the next compaction.

### Edges over several indexes

Nodes are names, so an edge can point to a document of another index. Each index knows only the edges of its own
documents:

- **What a document points to:** ask the index that holds the document.
- **What points to a node:** ask every index, and join the answers by key.
- **A walk:** give `traverse` the other open indexes. It walks all of them as one graph.

```ts
await notes.traverse(hitKeys, { steps: 2, others: [mail, tickets] });
```

```python
notes.traverse(hit_keys, steps=2, others=[mail, tickets])
```

## What it costs

Measured on a laptop (Apple M2 Pro, Node 26) with `bench/edges.mjs`: 500,000 documents with 10 edges each, 5 million
edges, and one node that 50,000 documents point to. The targets are random, which is the worst case for the reads.

- **Warm**: an index that is open and has answered such questions before, with its files in memory. Median.
- **Cold**: an index that was just opened, over a simulated network with 32 requests at a time for each index: a store
  nearby (3 ms for a request, 400 MB/s) and a bucket (20 ms, 100 MB/s).

| One index | Warm | Cold, nearby store | Cold, bucket | Requests |
|---|---:|---:|---:|---:|
| Counts of the node with 50,000 edges | 0.01 ms | 13 ms | 71 ms | 3 |
| Its first 100 edges | 0.1 ms | 24 ms | 137 ms | 6 |
| Edges of 100 documents | 5 ms | 101 ms | 568 ms | 742 |
| 1 step from 100 documents | 2 ms | 38 ms | 210 ms | 171 |
| 2 steps from 100 documents | 14 ms | 220 ms | 1,206 ms | 1,512 |
| 2 steps, both directions | 17 ms | 232 ms | 1,241 ms | 1,575 |

| 2 steps from 100 documents | Warm | Cold, nearby store | Cold, bucket | Requests |
|---|---:|---:|---:|---:|
| One index | 14 ms | 220 ms | 1,206 ms | 1,512 |
| One index with 10 later writes, not compacted | 29 ms | 232 ms | 1,195 ms | 1,545 |
| The same documents over 11 indexes | 80 ms | 134 ms | 485 ms | 4,544 |
| 11 indexes, 32 MB of memory for each segment | 46 ms | 141 ms | 493 ms | 4,544 |

What to do with these numbers:

- **The first walk of a new process is slow.** It reads hundreds of places in a file. Use fewer steps or a smaller
  `maxFrontier` when it must be fast. Keep the index open when you can.
- **Give a walk over many indexes more memory.** `open({ lexTransientBytes })` is the memory that each segment may keep
  between calls, 8 MB by default. A second step can need more than that, and then reads the same bytes again.
- **Compact.** Each segment answers each question.

The edges take about 11 bytes each, for both directions and the names: 53 MB for the 5 million. Over 11 indexes they
take 159 MB, because each index stores the names that its edges point to. A full compaction of the one index, keys
and edges, takes 4 seconds.

Edges cost a search nothing: no search reads them.

## Good to know

- **Old SDKs refuse an index with edges.** The first write of edges puts a feature flag in the manifest. An SDK that
  does not know edges stops with a clear error, because it would lose them in a compaction. Update every
  reader and writer first.
- **A key with edges keeps its id.** This matters only when you give `ids` and `keys` together. In an index with edges,
  such an upsert is refused (400) when a key already names another id: the edges of the old id would stay on the key.
  Give the keys alone, or delete the document first. With `scope: "lexical"` each key must already name its id.
- **Edges are not ranked and not searched.** `search` does not look at them. Give the result of `traverse` to your own
  ranking.
- **No edge has a weight.** Put a number in `meta` if you need one, and read it yourself.
- **Chunks cannot have edges.** `edges` and `chunk` do not go in one upsert. Write the edges on a document of their
  own, for example one with the key of the parent.
- **There is no query language.** These calls answer neighbours, counts and walks. They do not match patterns or find
  the shortest path.

The limits: 128 bytes for a type, 4,096 for a target, 1,024 for a meta, 4,096 edges for each document, 100,000 for each
upsert, 10,000 keys for each read, 8 steps.

## Under the hood

### One section, both directions

A segment can carry an `edges` section (`segments[].edges: true`), next to its terms, docs and keys
([lexical.md](lexical.md)). It has one entry for each node that an edge of the segment names, sorted by name:

- the edges out of the node, and the edges in, each as a count and a list;
- the lists hold the **ordinals** of the other nodes (their positions in name order), as gaps. A document links mostly to
  a few places, so a gap is 1 to 3 bytes.

So one bucket of about 4 KB answers "what does it point to", "what points to it" and "how many". A list over 1 KB moves
to a spill area in blocks of up to 1,024 edges, and its counts stay in the entry. That is why the count of a hub costs
the same as any other count, and a page of its list reads only the blocks of the page.

Names are stored once, with the prefix that they share with the name before left out. Metas are stored once for each
distinct string. The layout, byte by byte, is at the top of `crates/thread-core/src/edges.rs`.

### Several segments as one graph

An ordinal means something in one segment only. Each node therefore also has a 64-bit hash of its name, in a column by
ordinal. A walk goes from segment to segment with the hashes and reads names only for the nodes that it
returns. Two names with the same hash would be one node to a walk; at 10 million nodes the chance that any two share
one is about 1 in 370,000. `others` works in the same way: the segments of all the indexes are one list.

The hash also decides which nodes a limit keeps when they have the same number of paths. So the result does not depend
on how many segments there are, and a compaction does not change it. This costs a read of the hash column, also in an
index with one segment. It is about half of the time of a cold walk there.

Every read asks all segments side by side and joins the answers. A full compaction makes it one segment again.

### A walk, read by read

Each step is a few rounds: the entries of the nodes, then the long lists, then the hashes of the nodes that they name.
A walk touches many small places, so the SDKs join ranges that are near each other until a round is about 64 reads for a
segment, as long as the bytes stay within twice what was asked for, or 4 MiB.

### Edges are a third side of a document

A document has three sides: its vector, its text with the meta and the key, and its edges. A tombstone set hides a side or
all of them ([update-path.md](update-path.md#scoped-tombstone-sets-one-sided-updates)). `scope: "edges"` writes a
segment that holds only an `edges` section, and a set with `"scope": "edges"`. Edges are hidden by their **source**:
an edge belongs to the document that it starts from, and goes with it.

A compaction takes two sets for each segment, one for the text side and one for the edges, and drops a node when no live
edge names it. It needs both: a compaction that does not know about the edges is refused when a segment has some.

### Why not a list of keys in the document

The simplest design stores each link as a term, or as JSON in the meta. It was measured against the section with 50,000
documents and 10 edges each: 134 MB against 5 MB, and 0.50 ms against 0.003 ms for the count of a hub
(`cargo run --release -p thread-core --example edges_bench`).

### Not done

- A full merge holds all its segments in memory, as it does for the text side.
- A backfill writes the full list of each document. There is no call that adds one edge.
