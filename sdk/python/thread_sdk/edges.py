"""Edges: typed links from the documents of an index to other nodes, readable from both ends (docs/edges.md). A node is
a string: the key of a document here or elsewhere, or any other name. Every segment has its own `edges` section
(`upsert(edges=...)`), and an edge is hidden with the document it starts from. A read asks every segment side by side
and joins the answers, so the number of segments does not change a result.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Literal, Mapping, NamedTuple, Sequence, TypeVar

from . import _native
from .lex import LexIndex, LexIo, LexSegment
from .store import BlobTrace
from .wire import ThreadError, tomb_for_edges

__all__ = ["Edge", "EdgeCounts", "Neighbor", "NeighborPage", "TraversedNode", "TraverseResult", "MAX_EDGES",
           "MAX_UPSERT_EDGES", "MAX_EDGE_KEYS", "MAX_TRAVERSE_STEPS"]

T = TypeVar("T")

#: Most edges of one document, and of one upsert.
MAX_EDGES = 4096
MAX_UPSERT_EDGES = 100_000
MAX_EDGE_TYPE_BYTES = 128
MAX_EDGE_META_BYTES = 1024
#: Most keys of one `neighbors`, `edge_counts` or `traverse`.
MAX_EDGE_KEYS = 10_000
#: Most steps of a `traverse`.
MAX_TRAVERSE_STEPS = 8
#: About how many reads one round makes for a segment.
_ROUND_READS = 64

Direction = Literal["out", "in"]


class Edge(NamedTuple):
    """An edge of a document, as it is written (`upsert(edges=...)`, which also takes a tuple or a dict with these
    names). Unique by (document, type, target)."""

    #: What the edge says ("cites", "part-of"): a small vocabulary.
    type: str
    #: The node it points to: the key of a document of this index or of another one, or any other string.
    target: str
    #: A short string that comes back with the edge.
    meta: str | None = None


class Neighbor(NamedTuple):
    type: str
    #: The node at the other end of the edge.
    key: str
    meta: str | None = None


@dataclass
class NeighborPage:
    """A page of the edges of one node, by type and then by key. `more`: continue with `after=next`."""

    edges: list[Neighbor]
    more: bool = False
    next: tuple[str, str] | None = None


@dataclass
class EdgeCounts:
    """The number of edges of a node by type."""

    out: dict[str, int] = field(default_factory=dict)
    in_: dict[str, int] = field(default_factory=dict)
    #: Whether `in_` is exact; else it can hold the edges of documents that were replaced or deleted since the last
    #: compaction. `out` always is.
    exact: bool = True


@dataclass
class TraversedNode:
    key: str
    #: The step that first reached it, from 1.
    step: int
    #: How many edges lead to it from the nodes that this step started from.
    paths: int
    #: One of those edges: the node it was reached from, its type and the direction in which it was followed.
    via_key: str
    via_type: str
    via_direction: Direction


@dataclass
class TraverseResult:
    #: By step; within a step, the nodes that most edges lead to come first. Never a start key.
    nodes: list[TraversedNode] = field(default_factory=list)
    #: The nodes that were not followed because they have more than `max_degree` edges, with their number.
    stopped: list[tuple[str, int]] = field(default_factory=list)
    #: Per step: `{frontier, stopped, edges, reached}`.
    steps: list[dict[str, int]] = field(default_factory=list)
    trace: dict[str, Any] | None = field(default=None, compare=False, repr=False)


def check_edges(edges: Sequence[Any] | None, keys: Sequence[str] | None, n: int,
                max_key_bytes: int) -> list[list[tuple[str, str, str]]] | None:
    """The edges of a batch as `(type, target, meta)`, checked before anything is written."""
    if edges is None:
        return None
    if keys is None:
        raise ThreadError("edges need keys: an edge starts at the key of its document", 400)
    if len(edges) != n:
        raise ThreadError(f"{len(edges)} lists of edges for {n} documents", 400)

    def check(s: Any, most: int, what: str, empty: bool = False) -> str:
        if not isinstance(s, str) or (not empty and not s):
            raise ThreadError(f"{what} is not a {'' if empty else 'non-empty '}string", 400)
        if len(s) * 4 > most and len(s.encode("utf-8")) > most:
            raise ThreadError(f"{what} is longer than {most} bytes", 400)
        return s

    out: list[list[tuple[str, str, str]]] = []
    total = 0
    for i, edges_of in enumerate(edges):
        rows = list(edges_of or [])
        total += len(rows)
        if len(rows) > MAX_EDGES:
            raise ThreadError(f"edges[{i}]: {len(rows)} edges, at most {MAX_EDGES} for a document", 400)
        if total > MAX_UPSERT_EDGES:
            raise ThreadError(f"at most {MAX_UPSERT_EDGES} edges per upsert", 400)
        seen: set[tuple[str, str]] = set()
        checked = []
        for j, e in enumerate(rows):
            at = f"edges[{i}][{j}]"
            try:
                t, target, meta = Edge(**e) if isinstance(e, Mapping) else Edge(*e)
            except TypeError:
                raise ThreadError(f"{at} is not (type, target, meta)", 400) from None
            row = (check(t, MAX_EDGE_TYPE_BYTES, f"{at}.type"), check(target, max_key_bytes, f"{at}.target"),
                   check(meta if meta is not None else "", MAX_EDGE_META_BYTES, f"{at}.meta", True))
            if row[:2] in seen:
                raise ThreadError(f"{at}: the document has the edge {t!r} to {target!r} twice", 400)
            seen.add(row[:2])
            checked.append(row)
        out.append(checked)
    return out


def _keys_of(keys: Iterable[str]) -> list[str]:
    if isinstance(keys, str):
        raise ThreadError("keys must be a list of strings", 400)
    out = list(dict.fromkeys(keys))
    if len(out) > MAX_EDGE_KEYS:
        raise ThreadError(f"at most {MAX_EDGE_KEYS} keys", 400)
    if not all(isinstance(k, str) for k in out):
        raise ThreadError("a key is not a string", 400)
    return out


def _bounded(v: int, most: int, name: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= most:
        raise ThreadError(f"{name} must be an integer from 1 to {most}", 400)
    return v


class _Reads:
    """The segments with edges of one or more indexes, each with the documents whose edges are hidden in it."""

    def __init__(self, lex: LexIndex, io: LexIo, trace: BlobTrace | None, others: Sequence[LexIndex] = ()) -> None:
        self.lex, self.io, self.trace = lex, io, trace
        found = [(s, tomb_for_edges(x.tomb, s.ref["addedRev"]) if x.tomb else None)
                 for x in (lex, *others) for s in x.segments if s.has_edges]
        self.segs, self.tombs = [s for s, _ in found], [t for _, t in found]
        self.at = {id(s): i for i, s in enumerate(self.segs)}

    def ask(self, fn: Callable[[Any, int], T], keep: bool = False) -> list[T]:
        """Every segment side by side. `keep`: for a next question about the same nodes (`LexSegment.run`)."""
        def one(seg: LexSegment) -> T:
            seg.ensure_edges(self.io, self.trace)
            return seg.run(lambda: fn(seg.reader, self.at[id(seg)]), self.io, self.trace, most_ranges=_ROUND_READS,
                           keep=keep)

        return self.lex._each(self.segs, one)


def neighbors(lex: LexIndex, keys_in: Iterable[str], direction: Direction, types: Sequence[str] | None, limit: int,
              after: tuple[str, str] | None, io: LexIo, trace: BlobTrace | None = None) -> dict[str, NeighborPage]:
    keys = _keys_of(keys_in)
    _bounded(limit, 10_000, "limit")
    if direction not in ("out", "in"):
        raise ThreadError('direction must be "out" or "in"', 400)
    if after is not None and len(keys) != 1:
        raise ThreadError("after continues the edges of one key", 400)
    if not keys:
        return {}
    reads = _Reads(lex, io, trace)
    types = list(types) if types is not None else None
    after = tuple(after) if after is not None else None  # type: ignore[assignment]
    answers = reads.ask(lambda r, i: r.edges_neighbors(keys, direction == "in", types, after, limit, reads.tombs[i]))
    out: dict[str, NeighborPage] = {}
    for i, k in enumerate(keys):
        pages = [a[i] for a in answers]
        # The order of code points, which Python compares by, is that of the UTF-8 bytes of the sections.
        edges = sorted(e for p, _ in pages for e in p)
        # A segment's page that stops early bounds what is known: the joined page stops at the first such end.
        ends = [p[-1][:2] for p, more in pages if more]
        if ends:
            end = min(ends)
            edges = [e for e in edges if e[:2] <= end]
        more = bool(ends) or len(edges) > limit
        found = [Neighbor(t, key, meta or None) for t, key, meta in edges[:limit]]
        out[k] = NeighborPage(found, more, (found[-1].type, found[-1].key) if more else None)
    return out


def edge_counts(lex: LexIndex, keys_in: Iterable[str], exact: bool, io: LexIo,
                trace: BlobTrace | None = None) -> dict[str, EdgeCounts]:
    keys = _keys_of(keys_in)
    out = {k: EdgeCounts() for k in keys}
    if not keys:
        return out
    reads = _Reads(lex, io, trace)
    for answer in reads.ask(lambda r, i: r.edges_counts(keys, reads.tombs[i], exact)):
        for k, c in zip(keys, answer):
            if c is None:
                continue
            total = out[k]
            total.exact = total.exact and c[2]
            for side, rows in ((total.out, c[0]), (total.in_, c[1])):
                for t, n in rows:
                    side[t] = side.get(t, 0) + n
    for c in out.values():
        c.out, c.in_ = dict(sorted(c.out.items())), dict(sorted(c.in_.items()))
    return out


def traverse(indexes: Sequence[LexIndex], keys_in: Iterable[str], direction: str, types: Sequence[str] | None, steps: int, limit: int,
             max_frontier: int, max_degree: int, io: LexIo, trace: BlobTrace | None = None) -> TraverseResult:
    keys = _keys_of(keys_in)
    _bounded(steps, MAX_TRAVERSE_STEPS, "steps")
    _bounded(limit, 10_000, "limit")
    _bounded(max_frontier, 10_000, "max_frontier")
    _bounded(max_degree, 100_000, "max_degree")
    mask = {"out": 1, "in": 2, "both": 3}.get(direction)
    if mask is None:
        raise ThreadError('direction must be "out", "in" or "both"', 400)
    types = list(types) if types is not None else None
    if not keys or not indexes:
        return TraverseResult()
    reads = _Reads(indexes[0], io, trace, indexes[1:])
    if not reads.segs:
        return TraverseResult()
    walk = _native.EdgeWalk(keys, len(reads.segs), steps, limit, max_frontier, max_degree)
    while True:
        frontier = walk.frontier()
        for s in reads.ask(lambda r, _: r.edges_starts(frontier, mask, types), True):
            walk.add_starts(s)
        follow, hashed = walk.follow(), walk.hashed()
        for i, x in enumerate(reads.ask(lambda r, i: r.edges_reach(follow, mask, types, reads.tombs[i], hashed), True)):
            walk.absorb(i, x)
        walk.close_step()
        wanted = [walk.wanted(i) for i in range(len(reads.segs))]
        for i, names in enumerate(reads.ask(lambda r, i: r.edges_names(wanted[i]))):  # the last of a step: trims
            walk.set_names(i, names)
        if not walk.next_step():
            break
    nodes, stopped, stats = walk.finish()
    return TraverseResult(
        [TraversedNode(k, step, paths, via, t, "out" if d == 1 else "in") for k, step, paths, via, d, t in nodes],
        stopped, [dict(zip(("frontier", "stopped", "edges", "reached"), s)) for s in stats])
