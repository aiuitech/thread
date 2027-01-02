"""The lexical side of an index: its segments (`manifest["segments"]`, each a `THREADIX` container object with a
BM25 index over a batch of documents and/or their `docs` entries) read on demand through the native
`SegmentReader`.

Every native call either succeeds or raises `MissingRanges` naming every blob-absolute range its current round still
needs; `LexSegment.run` fetches them from the store (one multi-range request where the store can, else one range per
request), feeds them and calls again. The resident parts (container table, `meta`, section headers, the terms and
docs and keys directories) are fetched once per segment; after that a search is two rounds per segment (the query
terms' buckets, then their posting lists), run for every segment concurrently, a docs lookup one or two (buckets,
then texts) and a key lookup one (the keys' buckets, newest segment first). Scores use corpus-wide statistics (N, average length, per-term df summed over the segments), so the
segments together score exactly like one index over all documents.
"""

from __future__ import annotations

import functools
import json
import threading
import time
from array import array
from concurrent.futures import Executor
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Sequence, TypeVar

from . import _native
from ._native import MissingRanges
from .attrs import filter_matches
from .store import BlobRange, BlobStore, BlobTrace, check_ranges, phase_stat
from .trace import Kernels, envelope, io_of, merge_kernels, phase_span, shift_spans
from .wire import ResolvedLexConfig, TombState, ThreadError, parse_hits, tomb_for_segment, tomb_hides

__all__ = ["LexIo", "LexSegment", "LexIndex", "LexHit", "LexSearchResult", "DocRecord", "KeyPage", "coalesce",
           "PLAN_GAP", "MAX_LIST_KEYS"]

T = TypeVar("T")

#: Ranges closer than this are fetched as one (the core's `PLAN_GAP`).
PLAN_GAP = 4096
#: Largest page `list_keys` returns.
MAX_LIST_KEYS = 10_000


def coalesce(ranges: Iterable[tuple[int, int]], max_gap: int = PLAN_GAP) -> list[tuple[int, int]]:
    """Sorts and merges `(offset, len)` ranges whose gap is at most `max_gap` bytes."""
    out: list[list[int]] = []
    for off, n in sorted((o, n) for o, n in ranges if n > 0):
        if out and off <= out[-1][0] + out[-1][1] + max_gap:
            out[-1][1] = max(out[-1][0] + out[-1][1], off + n) - out[-1][0]
        else:
            out.append([off, n])
    return [(o, n) for o, n in out]


#: Most rounds of one read over the edges of a segment: a page of a long list can have to pass many hidden edges.
EDGE_MAX_ROUNDS = 24


def coalesce_to(ranges: Iterable[tuple[int, int]], most_ranges: int) -> list[tuple[int, int]]:
    """`coalesce` with a wider gap while there are more than `most_ranges`: a round of hundreds of small reads waits
    for the connections, not for the bytes. It stops before the bytes pass twice those asked for (or 4 MiB)."""
    out = coalesce(ranges)
    most = max(2 * sum(n for _, n in out), 4 * 1024 * 1024)
    gap = PLAN_GAP * 2
    while len(out) > most_ranges:
        wider = coalesce(out, gap)
        if sum(n for _, n in wider) > most:
            break
        out = wider
        gap *= 2
    return out


@dataclass
class LexIo:
    """What a lexical call cost (fetch rounds, ranges and bytes over every segment)."""

    rounds: int = 0
    ranges: int = 0
    bytes: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def add(self, rounds: int, ranges: int, nbytes: int) -> None:
        with self._lock:
            self.rounds += rounds
            self.ranges += ranges
            self.bytes += nbytes

    def as_dict(self) -> dict[str, int]:
        return {"rounds": self.rounds, "ranges": self.ranges, "bytes": self.bytes}


class LexSegment:
    """One segment object under demand paging. `open` fetches the resident parts; `run` executes a native call
    through the `MissingRanges` loop. One per segment key, shared by every revision that lists it and safe to use
    from several threads."""

    def __init__(self, store: BlobStore, ref: dict[str, Any], size: int, *, transient_budget: int = 8 * 1024 * 1024,
                 max_rounds: int = 8, fill_bytes: int = 2 * 1024 * 1024) -> None:
        self.store = store
        self.ref = ref
        self.key: str = ref["key"]
        self.size = size
        self.reader = _native.SegmentReader(size)
        self.info: dict[str, Any] | None = None
        self.has_lex = False
        self.has_docs = False
        self.has_keys = False
        self.has_edges = False
        #: The head of `edges` (header, types and directory): read before the first edge, then None.
        self._edges_range: tuple[int, int] | None = None
        #: The tokenizer config recorded in the segment's `meta` (JSON) or None.
        self.tokenizer: str | None = None
        self.transient_budget = transient_budget
        self.max_rounds = max_rounds
        self.fill_bytes = fill_bytes
        self._transient: list[tuple[int, int]] = []
        self._transient_bytes = 0
        self._lock = threading.Lock()

    @classmethod
    def open(cls, store: BlobStore, ref: dict[str, Any], io: LexIo | None = None, trace: BlobTrace | None = None,
             **opts: Any) -> "LexSegment":
        """Opens the segment: container table + meta, section headers, directories (three fetches cold, once)."""
        io = io if io is not None else LexIo()
        size = ref.get("bytes") or 0
        if not size:
            h = store.head(ref["key"])
            if h is None:
                raise ThreadError(f"missing segment {ref['key']}", 404)
            size = h.size
        seg = cls(store, ref, size, **opts)
        seg._fetch(seg.reader.plan_open(), io, trace, True)
        o = seg.run(seg.reader.open, io, trace, True)
        seg.has_lex = o["has_lex"]
        seg.has_docs = o["has_docs"]
        seg.has_keys = o["has_keys"]
        seg.has_edges = o["has_edges"]
        if seg.has_edges:
            off, n = next((off, n) for name, off, n in o["sections"] if name == "edges")
            head = (json.loads(o["meta"]).get("edges") or {}).get("head_nbytes") or 65_536
            seg._edges_range = (off, min(n, head))
        seg.tokenizer = o["tokenizer"]
        seg._fetch(seg.run(seg.reader.plan_headers, io, trace, True), io, trace, True)
        seg.info = seg.run(seg.reader.info, io, trace, True)
        seg._fetch(seg.run(seg.reader.plan_directories, io, trace, True), io, trace, True)
        return seg

    @property
    def num_docs(self) -> int:
        return self.info["num_docs"] if self.info else 0

    @property
    def total_len(self) -> int:
        return self.info["total_len"] if self.info else 0

    def _fetch(self, ranges: list[tuple[int, int]], io: LexIo, trace: BlobTrace | None, resident: bool) -> None:
        """Fetches `ranges` (coalesced) and feeds them; resident ranges are never evicted."""
        wanted = [(o, min(n, self.size - o)) for o, n in coalesce(ranges) if o < self.size]
        missing = self.reader.missing(wanted)
        if not missing:
            return
        blob_ranges = [BlobRange(o, n) for o, n in missing]
        fill = self.size <= self.fill_bytes
        parts = self.store.get_ranges(self.key, blob_ranges, trace=trace, fill=fill) if len(blob_ranges) > 1 else None
        if parts is None:
            parts = []
            for r in blob_ranges:
                b = self.store.get(self.key, r, trace=trace, fill=fill)
                if b is None:
                    raise ThreadError(f"missing segment {self.key}", 404)
                parts.append(b)
        check_ranges(self.key, blob_ranges, parts)
        for (off, _), b in zip(missing, parts):
            self.reader.feed(off, b)
        if not resident:
            with self._lock:
                self._transient.extend(missing)
                self._transient_bytes += sum(n for _, n in missing)
        io.add(1, len(missing), sum(len(b) for b in parts))

    def ensure_edges(self, io: LexIo, trace: BlobTrace | None = None) -> None:
        """Reads the head of the `edges` section, once."""
        r = self._edges_range
        if r is not None:
            self._fetch([r], io, trace, True)
            self.run(self.reader.edges_info, io, trace, True)
            self._edges_range = None

    def run(self, fn: Callable[[], T], io: LexIo, trace: BlobTrace | None = None, resident: bool = False,
            most_ranges: int | None = None, keep: bool = False) -> T:
        """Calls `fn` until it stops raising `MissingRanges`, fetching what it asks for (in about `most_ranges` reads
        a round, `coalesce_to`). `keep`: hold the bytes over the budget too, until the next `trim`."""
        most_rounds = EDGE_MAX_ROUNDS if most_ranges else self.max_rounds
        round = 0
        while True:
            try:
                v = fn()
            except MissingRanges as e:
                if round >= most_rounds:
                    raise ThreadError(f"{self.key}: still missing {len(e.ranges)} range(s) after {most_rounds} rounds") from e
                self._fetch(coalesce_to(e.ranges, most_ranges) if most_ranges else e.ranges, io, trace, resident)
                round += 1
                continue
            if not keep:
                self.trim()
            return v

    def trim(self) -> None:
        """Evicts the transient bytes once they exceed the budget (the resident parts stay). A coalesced transient
        fetch may have overlapped a resident range; the next call simply re-fetches that sliver."""
        with self._lock:
            if self._transient_bytes <= self.transient_budget or not self._transient:
                return
            ranges, self._transient, self._transient_bytes = self._transient, [], 0
        self.reader.evict_ranges(ranges)

    @property
    def held_bytes(self) -> int:
        """Bytes held in native memory for this segment."""
        return self.reader.held_bytes


@dataclass
class LexHit:
    id: int
    #: BM25 score (float32), corpus-wide statistics.
    score: float


@dataclass
class LexSearchResult:
    hits: list[LexHit]
    #: The query's tokens (after the index's tokenizer).
    tokens: list[str]
    #: Distinct tokens found in at least one segment.
    found: int
    #: `{segments, num_docs, total_len, df: {token: corpus df}, io: {rounds, ranges, bytes}, ms}`.
    stats: dict[str, Any]
    #: For each hit, the position of the segment its score came from (internal).
    seg_hint: dict[int, int] = field(default_factory=dict, compare=False, repr=False)


@dataclass
class KeyPage:
    """One page of a key listing: `(key, id)` entries in key order; `more` says whether keys with the prefix may
    follow, continue with `after=next`."""

    entries: list[tuple[str, int]]
    more: bool
    next: str | None = None
    #: The listing's trace envelope (`ThreadIndex.list_keys`; docs/observability.md).
    trace: dict[str, Any] | None = field(default=None, compare=False, repr=False)


@dataclass
class DocRecord:
    """A resolved document: its metadata string, when stored and requested its text, and its attribute word."""

    id: int
    meta: str
    text: str | None = None
    attrs: int = 0


def _replaces_older(segments: list[LexSegment], tomb: TombState | None) -> list[bool]:
    """For each segment: whether its write hid the older copies of every document in it. An id that is live in an older
    segment is then not in this one. The writer says so (`replaces`): the length of its tombstone set does not, because
    a `replace=False` upsert of chunks has a set too, of the chunks that it drops. False for a merged segment, and for
    one of a writer that does not say."""
    revs = {rev for rev, _ in tomb.lexical()} if tomb else set()
    return [s.ref.get("replaces") is True and s.ref["addedRev"] in revs for s in segments]


class LexIndex:
    """The lexical index of one revision: its segments (oldest first), tokenizer and tombstones."""

    def __init__(self, config: ResolvedLexConfig, segments: list[LexSegment], tomb: TombState | None,
                 io_pool: Executor | None = None) -> None:
        self.config = config
        self.segments = segments
        self.tomb = tomb
        self.io_pool = io_pool
        self._replaces = _replaces_older(segments, tomb)
        self.tokenizer = _native.LexTokenizer(json.dumps(config.tokenizer or {}, separators=(",", ":")))

    @property
    def has_lex(self) -> bool:
        return any(s.has_lex for s in self.segments)

    @property
    def has_docs(self) -> bool:
        return any(s.has_docs for s in self.segments)

    @property
    def has_keys(self) -> bool:
        return any(s.has_keys for s in self.segments)

    def stats(self) -> tuple[int, int]:
        """Corpus-wide `(num_docs, total_len)` over the lexical segments."""
        lex = [s for s in self.segments if s.has_lex]
        return sum(s.num_docs for s in lex), sum(s.total_len for s in lex)

    def tokenize(self, text: str) -> list[str]:
        return self.tokenizer.tokenize(text)

    def _each(self, segs: list[LexSegment], fn: Callable[[LexSegment], T]) -> list[T]:
        """`fn` over the segments, concurrently on the I/O pool when there are several (each call is a leaf: it
        fetches and feeds, never waits for another task)."""
        if len(segs) <= 1 or self.io_pool is None:
            return [fn(s) for s in segs]
        futs = [self.io_pool.submit(fn, s) for s in segs]
        return [f.result() for f in futs]

    def search(self, text: str, k: int, trace: BlobTrace | None = None, *, filter: Sequence[int] | None = None,
               filter_depth: int | None = None, max_depth: int | None = None) -> LexSearchResult:
        """BM25 top `k` over every segment: tokenize, look the distinct tokens up in every lexical segment (one round
        each, concurrently), sum their df, score every segment with the corpus-wide statistics (one round each),
        merge. Tombstoned ids never take a slot. With a compiled attribute `filter`, the list is taken deeper
        (`filter_depth`, default max(4 k, 32)), each candidate's attrs word is resolved through the `docs` store and
        non-matching hits are dropped, deepening (x4) until `k` match, the lists are exhausted or `max_depth`
        (default 1 << 16)."""
        if not filter:
            return self._search(text, k, trace)
        t0 = time.perf_counter()
        at = time.time()
        trace = trace if trace is not None else BlobTrace()
        spans: list[dict[str, Any]] = []
        pass_kernels: list[dict[str, Any]] = []
        rounds = ranges = 0
        attrs_of: dict[int, int] = {}
        depth = max(filter_depth if filter_depth is not None else max(4 * k, 32), k)
        max_d = max(max_depth if max_depth is not None else 1 << 16, depth)
        while True:
            t_pass = (time.perf_counter() - t0) * 1000
            raw = self._search(text, depth, trace)
            pt = raw.stats["trace"]
            spans.append({"name": "pass", "start": round(t_pass, 3), "ms": pt["ms"], "io": pt["io"],
                          "children": shift_spans(pt["spans"], t_pass)})
            pass_kernels.append(pt["kernels"])
            unknown = [h.id for h in raw.hits if h.id not in attrs_of]
            if unknown:
                t_a = time.perf_counter()
                tr_a = trace.as_dict()
                found, io = self.docs(unknown, trace=trace, seg_hint=raw.seg_hint)
                raw.stats["io"] = {k_: raw.stats["io"][k_] + v for k_, v in io.as_dict().items()}
                for i in unknown:
                    attrs_of[i] = found[i].attrs if i in found else 0
                spans.append(phase_span("attrs", (t_a - t0) * 1000,
                                        phase_stat((time.perf_counter() - t_a) * 1000, trace, tr_a)))
            rounds += raw.stats["io"]["rounds"]
            ranges += raw.stats["io"]["ranges"]
            hits = [h for h in raw.hits if filter_matches(filter, attrs_of[h.id])]
            if len(hits) >= k or len(raw.hits) < depth or depth >= max_d:
                out = hits[:k]
                dropped = len(raw.hits) - len(hits)
                env = envelope("lexical", t0, at, attrs={**pt["attrs"], "filtered": True}, io=io_of(trace),
                               spans=spans, counters={**pt["counters"], "hits": len(out), "rounds": rounds,
                                                      "ranges": ranges, "depth": depth, "filterDropped": dropped,
                                                      "passes": len(pass_kernels)},
                               kernels=merge_kernels(*pass_kernels))
                raw.stats.update(depth=depth, filter_dropped=dropped,
                                 ms=round((time.perf_counter() - t0) * 1000, 3), trace=env)
                return LexSearchResult(out, raw.tokens, raw.found, raw.stats)
            depth = min(max_d, depth * 4)

    def attrs(self, ids: Iterable[int], trace: BlobTrace | None = None) -> dict[int, int]:
        """The attrs words of `ids` through the `docs` sections (newest live copy); ids without an entry are absent."""
        found, _ = self.docs(ids, trace=trace)
        return {i: d.attrs for i, d in found.items()}

    def _search(self, text: str, k: int, trace: BlobTrace | None = None) -> LexSearchResult:
        t0 = time.perf_counter()
        at = time.time()
        trace = trace if trace is not None else BlobTrace()
        kern = Kernels()
        spans: list[dict[str, Any]] = []
        io = LexIo()
        tokens = kern.time("tokenize", lambda: self.tokenize(text))
        weights: dict[str, int] = {}
        for t in tokens:
            weights[t] = weights.get(t, 0) + 1
        distinct = list(weights)
        lex_segs = [s for s in self.segments if s.has_lex]
        num_docs, total_len = self.stats()

        def result(hits: list[LexHit], found: int, df: dict[str, float]) -> LexSearchResult:
            lio = io.as_dict()
            env = envelope("lexical", t0, at, attrs={"topK": k, "filtered": False}, io=io_of(trace), spans=spans,
                           counters={"hits": len(hits), "segments": len(lex_segs), "numDocs": num_docs,
                                     "tokens": len(tokens), "distinct": len(distinct), "found": found,
                                     "rounds": lio["rounds"], "ranges": lio["ranges"]},
                           kernels=kern.done())
            return LexSearchResult(hits, tokens, found, {"segments": len(lex_segs), "num_docs": num_docs,
                                                         "total_len": total_len, "df": df, "io": lio,
                                                         "ms": round((time.perf_counter() - t0) * 1000, 3),
                                                         "trace": env})

        if not distinct or not lex_segs or k < 1:
            return result([], 0, {})
        t_l = time.perf_counter()
        tr_l = trace.as_dict()
        infos = self._each(lex_segs, lambda s: s.run(lambda: kern.time("bm25Lookup", lambda: s.reader.lookup(distinct)),
                                                     io, trace))
        spans.append(phase_span("lookup", (t_l - t0) * 1000, phase_stat((time.perf_counter() - t_l) * 1000, trace, tr_l)))
        dfs = [0.0] * len(distinct)
        for inf in infos:
            for i, (df, _, _) in enumerate(inf):
                if df >= 0:
                    dfs[i] += df
        df_record = dict(zip(distinct, dfs))
        found = sum(1 for d in dfs if d > 0)
        if not found:
            return result([], 0, df_record)
        w = [float(weights[t]) for t in distinct]
        cfg = self.config
        t_s = time.perf_counter()
        tr_s = trace.as_dict()

        def score(i: int) -> bytes | None:
            seg, inf = lex_segs[i], infos[i]
            if not any(df >= 0 for df, _, _ in inf):
                return None
            tomb = tomb_for_segment(self.tomb, seg.ref["addedRev"]) if self.tomb else b""
            return seg.run(lambda: kern.time("bm25Score", lambda: seg.reader.search(inf, dfs, w, num_docs, total_len,
                                                                                   cfg.k1, cfg.b, k, tomb)), io, trace)

        packed = self._each(list(range(len(lex_segs))), score)  # type: ignore[arg-type]
        spans.append(phase_span("score", (t_s - t0) * 1000, phase_stat((time.perf_counter() - t_s) * 1000, trace, tr_s)))
        # Ids are unique across live segments (older copies of a replaced id are tombstoned); keep the best anyway.
        best: dict[int, float] = {}
        hint: dict[int, int] = {}
        positions = [i for i, s in enumerate(self.segments) if s.has_lex]
        for i, p in zip(positions, packed):
            if p:
                for h in parse_hits(p):
                    if best.get(h.id, float("-inf")) < h.score:
                        best[h.id] = h.score
                        hint[h.id] = i
        hits = sorted((LexHit(i, s) for i, s in best.items()), key=lambda h: (-h.score, h.id))[:k]
        res = result(hits, found, df_record)
        res.seg_hint = hint
        return res

    def resolve_keys(self, keys: Iterable[str], trace: BlobTrace | None = None,
                     before: int | None = None) -> tuple[dict[str, int], LexIo]:
        """Resolves string keys to ids through the `keys` sections, newest segment first (a key's live entry is the
        newest one whose id a later tombstone set does not hide). Keys with no live document are absent. With
        `before`, only the oldest `before` segments answer."""
        io = LexIo()
        out: dict[str, int] = {}
        pending = list(dict.fromkeys(keys))
        for seg in reversed(self.segments[:before]):
            if not pending:
                break
            if not seg.has_keys:
                continue
            got = seg.run(functools.partial(seg.reader.keys_get, pending), io, trace)
            added = seg.ref["addedRev"]
            resolved = set()
            for key, id in zip(pending, got):
                if id is None:
                    continue
                # The newest copy decides: a hidden one means the key was deleted.
                resolved.add(key)
                if not tomb_hides(self.tomb, id, added):
                    out[key] = id
            pending = [k for k in pending if k not in resolved]
        return out, io

    def list_keys(self, prefix: str = "", after: str | None = None, limit: int = 100,
                  trace: BlobTrace | None = None) -> tuple[KeyPage, LexIo]:
        """Keys with a prefix, in key order, over every segment (the newest copy of a key decides whether it is
        live), paged: continue with `after=page.next` while `page.more`."""
        io = LexIo()
        limit = min(MAX_LIST_KEYS, max(0, int(limit)))
        segs = [s for s in self.segments if s.has_keys]
        if not limit or not segs:
            return KeyPage([], False), io
        pages = self._each(segs, lambda s: s.run(functools.partial(s.reader.keys_list, prefix, after, limit), io, trace))
        # Newest segment first: the first copy of a key decides. A segment page that stops early bounds what is
        # known (keys past its last entry may have a newer copy there), so the merged page stops at the smallest
        # such cursor and the caller continues from it.
        decided: set[str] = set()
        live: dict[str, int] = {}
        cursor: str | None = None
        for seg, page in reversed(list(zip(segs, pages))):
            if page["more"] and page["entries"]:
                last = page["entries"][-1][0]
                if cursor is None or last < cursor:
                    cursor = last
            added = seg.ref["addedRev"]
            for key, id in page["entries"]:
                if key in decided:
                    continue
                decided.add(key)
                if not tomb_hides(self.tomb, id, added):
                    live[key] = id
        entries = sorted(live.items())
        more = False
        nxt: str | None = None
        if cursor is not None:
            entries = [e for e in entries if e[0] <= cursor]
            more, nxt = True, cursor
        if len(entries) > limit:
            entries = entries[:limit]
            more, nxt = True, entries[-1][0]
        return KeyPage(entries, more, nxt if more else None), io

    def docs(self, ids: Iterable[int], *, text: bool = False, trace: BlobTrace | None = None,
             seg_hint: Mapping[int, int] | None = None) -> tuple[dict[int, DocRecord], LexIo]:
        """Resolves ids through the `docs` sections, newest segment first (the live copy of a replaced id is the
        newest one not hidden by a later tombstone set). Ids with no live entry are absent. `seg_hint`: the segment
        of a live copy of an id; a newer segment that cannot hold another copy is not read for it."""
        io = LexIo()
        out: dict[int, DocRecord] = {}
        pending = list(dict.fromkeys(ids))
        hint = seg_hint or {}
        for at, seg in reversed(list(enumerate(self.segments))):
            if not pending:
                break
            if not seg.has_docs:
                continue
            added = seg.ref["addedRev"]
            want = [i for i in pending
                    if not (self._replaces[at] and at > hint.get(i, at)) and not tomb_hides(self.tomb, i, added)]
            if not want:
                continue
            got = seg.run(functools.partial(seg.reader.docs_get, array("I", want), text), io, trace)
            resolved = set()
            for wid, g in zip(want, got):
                if g is None:
                    continue
                resolved.add(wid)
                out[wid] = DocRecord(wid, g[1], g[2] if text and g[2] is not None else None, g[3])
            pending = [i for i in pending if i not in resolved]
        return out, io
