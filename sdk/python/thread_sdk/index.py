"""`ThreadIndex`: one opened index, the Python counterpart of the TypeScript SDK's `ThreadIndex`."""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from array import array
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Literal, Mapping, Sequence

from . import _native
from .attrs import AttrFilterExpr, AttrSchema, compile_filter, pack_attrs, unpack_attrs, validate_schema
from .cold import ColdRouting
from .chunk import ChunkOptions
from .edges import EdgeCounts, NeighborPage, TraverseResult, edge_counts, neighbors, traverse
from .embed import Rows, normalize_rows, resolve_embedder
from .lex import MAX_LIST_KEYS, DocRecord, KeyPage, LexIndex, LexIo, LexSearchResult, LexSegment
from .query import Base, QueryContext, QueryResult, RevState, execute_query
from .store import BlobCache, BlobStore, BlobTrace, CachedBlobStore, MemoryCache, PrefixedBlobStore, keeping_caches, keeps_reads, phase_stat
from .pack import PackedBlobStore, PrefetchStore, is_pack_header, store_at
from .revision import base_keys_of, get_required, head_revision, load_rev_state, resolve_target, snapshot_keys
from .warm import WarmPrefixStore, WarmPackStats, fetch_warm_pack, revision_slab_keys, seed_warm_pack
from .trace import (TraceSink, add_io, emit_trace, envelope, io_of, merge_kernels, numeric_fields, phase_span,
                    prefix_counters, shift_spans, zero_io)
from .wire import (
    LEGACY_DEFAULTS,
    BytesLike,
    ResolvedLexConfig,
    ThreadError,
    choose_routing,
    dumps,
    grouped_table_of,
    has_dense,
    keys,
    manifest_files,
    parse_manifest,
    resolve_lex_config,
    routing_table_bytes,
    slab_rev_of,
)
from .write import (
    CompactSegmentsResult,
    ConfigureAttrsResult,
    ConfigureLexicalResult,
    DeleteResult,
    UpsertResult,
    WriterContext,
    compact_segments,
    configure_attrs,
    configure_lexical,
    delete_ids,
    delete_keys,
    lex_config_from_kwargs,
    upsert,
)

__all__ = ["ThreadIndex", "open_index", "SearchHit", "SearchResult", "Rank", "resolve_target", "load_rev_state",
           "head_revision"]
_ = (resolve_target, load_rev_state, head_revision)  # re-exported from here for compatibility

log = logging.getLogger("thread_sdk")

#: Bytes a revision switch prefetches by default (`prefetch_bytes`).
DEFAULT_PREFETCH_BYTES = 64 * 1024 * 1024


@dataclass
class Rank:
    """A hit's position in one list (1-based) and its score there."""

    rank: int
    score: float


@dataclass
class SearchHit:
    id: int
    #: The fused RRF score (hybrid), the cosine (dense only) or the BM25 score (lexical only).
    score: float
    dense: Rank | None = None
    lexical: Rank | None = None
    #: With `docs`: the document's metadata (and text); None when the id has no docs entry or docs were not asked.
    doc: DocRecord | None = None


@dataclass
class KeyRecord(DocRecord):
    """A document fetched by key: its key, id and `docs` entry."""

    key: str = ""


@dataclass
class SearchResult:
    hits: list[SearchHit]
    mode: Literal["dense", "lexical", "hybrid"]
    #: `{top_k, recall_k, rrf_k, weights: {dense, lexical}}`.
    params: dict[str, Any]
    #: The dense query's full result (when a vector was given).
    dense: QueryResult | None
    #: The lexical query's full result (when a text was given).
    lexical: LexSearchResult | None
    #: `{docs_io?, timing: {total, dense, lexical, docs}}` (ms).
    stats: dict[str, Any]


def load_base(store: BlobStore, rev: RevState, io: ThreadPoolExecutor, loaded: dict[str, Any] | None = None,
              routing: str = "f32") -> Base:
    """Loads the routing table (and PQ codebook) of a revision's generation into native memory. `routing` picks the
    table: `fine.f32` (default), the compact `fine.f16` / `fine.i8` copies (decoded to f32 on load) or "auto" (the
    smallest the revision has); a revision without the requested table falls back to `fine.f32`. With `loaded`,
    records the load as `loaded["stat"]`: `phase_stat` fields plus `fetch` (ms reading the files, concurrently),
    `build` (ms building the native objects) and `files` (`{coarse, fine, pq}` bytes)."""
    m, files = rev.manifest, rev.files
    elem, table_key = choose_routing(m, files, routing)
    t0 = time.perf_counter()
    trace = BlobTrace()
    fc = io.submit(get_required, store, files["coarse"], trace)
    ff = io.submit(get_required, store, table_key, trace)
    fp = io.submit(get_required, store, files["pq"], trace) if files.get("pq") else None
    c, f, p = fc.result(), ff.result(), fp.result() if fp else None
    t1 = time.perf_counter()
    if rev.format == 3 and p is None:
        raise ThreadError(f"format 3 generation {rev.gen} has no PQ codebook")
    pq = None
    if p is not None:
        pq = _native.PqCodebook(p)
        if pq.dim != m["dim"] or (m.get("pq") and pq.m != m["pq"]["m"]):
            raise ThreadError(f"{files['pq']} is dim {pq.dim} m {pq.m}, manifest dim {m['dim']} pq {m.get('pq')}")
    k = m["k1"] * m["k2"]
    if len(c) != m["k1"] * m["dim"] * 4:
        raise ThreadError(f"{files['coarse']} is {len(c)} bytes, expected {m['k1']} x {m['dim']} f32")
    if len(f) != routing_table_bytes(m["dim"], k, elem):
        raise ThreadError(f"{table_key} is {len(f)} bytes, expected {k} {elem} rows of dim {m['dim']}")
    if elem == "f32":
        searcher = _native.Searcher(m["dim"], m["k1"], m["k2"], c, f)
    else:
        searcher = _native.Searcher.from_table(m["dim"], m["k1"], m["k2"], c, f, elem)
    t2 = time.perf_counter()
    if loaded is not None:
        loaded["stat"] = {**phase_stat((t2 - t0) * 1000, trace), "fetch": round((t1 - t0) * 1000, 3),
                          "build": round((t2 - t1) * 1000, 3),
                          "files": {"coarse": len(c), "fine": len(f), "pq": len(p) if p is not None else 0}}
    return Base(rev.base_key, searcher, pq, elem)


def _prefetch_index_pack(pre: PrefetchStore, packed: PackedBlobStore | None, with_routing: bool = True
                         ) -> dict[str, Any] | None:
    """A `PackedBlobStore`'s recorded base range, read with one range read into `pre` (None when there is none)."""
    if packed is None:
        return None
    t0 = time.perf_counter()
    trace = BlobTrace()
    got = packed.read_base(trace, with_routing)
    if got is None:
        return None
    for k, b in got.items():
        pre.set(k, b)
    return {**phase_stat((time.perf_counter() - t0) * 1000, trace), "source": "index-pack", "key": packed.key}


def _prefetch_open(store: BlobStore, pre: PrefetchStore, gen: str, rev: int, packed: bool,
                   base_pack: bool, cold: bool, routing: str, io: ThreadPoolExecutor,
                   inline: dict[str, Any] | None = None) -> dict[str, Any]:
    """Starts the reads of an open before the loaders ask for them: the revision's base pack (one GET, in parallel
    with the manifest in case there is none), a `PackedBlobStore`'s base range, or, without a pack, every base object
    as soon as the manifest is in. The loaders then read `pre`, which serves those objects from memory. `inline`: the
    manifest when `current.json` carried it (nothing waits for the manifest GET, and none is issued). Returns
    `open_stats["prefetch"]`."""
    t0 = time.perf_counter()
    trace = BlobTrace()

    def done(source: str, key: str | None) -> dict[str, Any]:
        return {**phase_stat((time.perf_counter() - t0) * 1000, trace), "source": source, "key": key}

    if not base_pack:
        return done("none", None)
    mkey = keys.manifest(gen, rev)
    m0 = inline if inline is not None and inline.get("gen") == gen and inline.get("rev", 0) == rev else None

    def manifest_of() -> dict[str, Any] | None:
        if m0 is not None:
            return m0
        try:
            mb = pre.peek(mkey)
            return parse_manifest(mb, gen, rev) if mb is not None else None
        except Exception:  # noqa: BLE001 - load_rev_state reports it
            return None

    # A base pack holds the smallest routing table (publish's default): worth its GET for cold routing and for
    # routing "auto" / "i8"; an f32 / f16 open would download that table for nothing and reads the files instead.
    # (A pack is looked up by its conventional key whatever `files.base` says: it may have been written after the
    # manifest.)
    pack_key = keys.base_cold_pack(gen, rev) if cold else keys.base_pack(gen, rev)
    if not packed and (cold or routing in ("auto", "i8")):
        if m0 is None:
            pre.prefetch(mkey, io)  # in case there is no pack
        if not cold:
            # Should the pack hold another table than the one asked for (a generation without fine.i8), start that
            # one as soon as the manifest is in rather than after the pack.
            def other_table() -> None:
                try:
                    m = manifest_of()
                    if m is None or not has_dense(m):
                        return
                    files = manifest_files(m)
                    want = choose_routing(m, files, routing)[1]
                    if want != choose_routing(m, files, "auto")[1]:
                        pre.prefetch(want, io)
                except Exception:  # noqa: BLE001 - the loaders report it
                    pass

            threading.Thread(target=other_table, daemon=True).start()
        try:
            b = store.get(pack_key, None, trace=trace)
        except Exception:  # noqa: BLE001 - an unreadable pack only means the separate files
            b = None
        if b is not None and is_pack_header(b):
            try:
                meta = pre.add_pack(b)
                if meta.get("gen") == gen and meta.get("rev") == rev:
                    return done("base-pack", pack_key)
            except ThreadError as e:
                log.error("thread_sdk: ignoring the base pack %s: %s", pack_key, e)
    # No pack (or not worth one): every base object as soon as the manifest is in (each read is accounted where its
    # bytes are used).
    if m0 is None:
        pre.prefetch(mkey, io)
    m = manifest_of()
    if m is not None:
        for k in base_keys_of(m, gen, rev, "cold" if cold else "base", "f32" if cold else routing):
            if not (m0 is not None and k == mkey):
                pre.prefetch(k, io)
    return done("files", None)


def _cold_key(rev: RevState) -> str:
    g = grouped_table_of(rev.manifest, rev.files)
    return f"{rev.base_key}|{g['key'] if g else '-'}"


def load_cold_base(store: BlobStore, rev: RevState, io: ThreadPoolExecutor, beam: int | None = None,
                   loaded: dict[str, Any] | None = None) -> Base:
    """Loads a cold base (`cold_routing="tree"`): the centroid tree and the PQ codebook, plus an empty cold router over
    the tree-grouped table that queries fill group by group. `beam` defaults to `manifest.defaults.beam`, else 16."""
    m, files = rev.manifest, rev.files
    g = grouped_table_of(m, files)
    if g is None:
        raise ThreadError(f"{rev.gen} rev {rev.rev} has no tree-grouped routing table for its tree")
    b = beam if beam is not None else (m.get("defaults") or {}).get("beam") or 16
    if isinstance(b, bool) or not isinstance(b, int) or b < 1:
        raise ThreadError("cold_beam must be an integer >= 1", 400)
    t0 = time.perf_counter()
    trace = BlobTrace()
    ft = io.submit(get_required, store, g["tree"], trace)
    fp = io.submit(get_required, store, files["pq"], trace) if files.get("pq") else None
    # (i8 rows are residuals from a centre in the grouped table's head: the first group read fetches it too.)
    t, p = ft.result(), fp.result() if fp else None
    t1 = time.perf_counter()
    if rev.format == 3 and p is None:
        raise ThreadError(f"format 3 generation {rev.gen} has no PQ codebook")
    pq = None
    if p is not None:
        pq = _native.PqCodebook(p)
        if pq.dim != m["dim"] or (m.get("pq") and pq.m != m["pq"]["m"]):
            raise ThreadError(f"{files['pq']} is dim {pq.dim} m {pq.m}, manifest dim {m['dim']} pq {m.get('pq')}")
    router = _native.ColdRouter(t, g["elem"])
    k = m["k1"] * m["k2"]
    if router.k != k or router.dim != m["dim"] or router.groups != g["groups"] or router.row_bytes != g["rowBytes"]:
        raise ThreadError(f"{g['tree']} (k {router.k}, dim {router.dim}, {router.groups} groups) does not match "
                          f"{g['key']} / the manifest (k {k}, dim {m['dim']}, {g['groups']} groups)")
    cold = ColdRouting(store, router, g, b, io)
    t2 = time.perf_counter()
    if loaded is not None:
        loaded["stat"] = {**phase_stat((t2 - t0) * 1000, trace), "fetch": round((t1 - t0) * 1000, 3),
                          "build": round((t2 - t1) * 1000, 3),
                          "files": {"coarse": 0, "fine": len(t), "pq": len(p) if p is not None else 0}}
    return Base(_cold_key(rev), None, pq, g["elem"], cold)


class ThreadIndex:
    """An opened index: one (gen, rev) snapshot plus the generation's routing table in native memory. Safe to share
    between threads; `query`, `search` and the write methods may run concurrently."""

    def __init__(self, store: BlobStore, rev: RevState, *, gen: str | None, pinned: bool, refresh_interval: float,
                 delta_cache_bytes: int, lex_transient_bytes: int, io_workers: int, job_workers: int,
                 cold_policy: dict[str, Any] | None = None, prefetch_bytes: int = DEFAULT_PREFETCH_BYTES,
                 routing: str = "f32", cold_routing: str = "off", cold_beam: int | None = None,
                 embed: Callable[[list[str], str], Any] | Mapping[str, Any] | None = None,
                 on_trace: TraceSink | None = None, trace_sample: float = 1.0) -> None:
        self.store = store
        self._on_trace = on_trace
        self._trace_sample = trace_sample
        #: The open's trace envelope (the `open_stats` steps as spans).
        self.open_trace: dict[str, Any] = {}
        self._embed_opt = embed
        #: The embedder resolved for the current `manifest.embedding` (keyed by its JSON); None = cannot embed.
        self._embedder_for: tuple[str, Callable[[Sequence[str], str], Rows] | None] | None = None
        self._rev = rev
        self._gen_opt = gen
        self._pinned = pinned
        self._refresh_interval = refresh_interval
        self._delta_budget = delta_cache_bytes
        self._lex_transient = lex_transient_bytes
        self._routing = routing
        if cold_routing not in ("tree", "off"):
            raise ThreadError(f'cold_routing must be "tree" or "off" (got {cold_routing!r})', 400)
        self._cold_routing = cold_routing
        self._cold_beam = cold_beam
        #: (cold key, future of the cold Base) while queries route cold.
        self._cold: tuple[str, Future] | None = None
        self._bg_load: threading.Thread | None = None
        #: The prefetching view `open` reads through (None after the open).
        self._open_store: BlobStore | None = None
        self._io = ThreadPoolExecutor(max_workers=io_workers, thread_name_prefix="thread-io")
        self._jobs = ThreadPoolExecutor(max_workers=job_workers, thread_name_prefix="thread-job")
        self._lock = threading.RLock()
        #: (base key, future of the Base) of the routing table queries use.
        self._base: tuple[str, Future] | None = None
        #: The base a revision switch in progress loaded for the new revision.
        self._pre_base: tuple[str, Future] | None = None
        self._delta_cache: dict[str, Future] = {}
        self._seg_cache: dict[str, Future] = {}
        self._lex: tuple[str, int, Future] | None = None
        self._last_check = time.monotonic()
        self._refresh_lock = threading.Lock()
        self._refreshing = False
        self._cold_policy = cold_policy
        self._prefetch_bytes = prefetch_bytes
        self._closed = False
        #: Where `open` spent its time and reads: `{total, current, manifest, slabs, base}` (see `open_index`).
        self.open_stats: dict[str, Any] = {}
        #: The warm-pack layer (`warm_pack=`), None without one.
        self.warm_layer: WarmPrefixStore | None = None
        #: Where the warm pack's prefixes went (the cache store or `warm_layer`), None without one.
        self._warm_target: Any = None
        self._warm_stats: WarmPackStats | None = None
        #: Resolves (with `warm_stats`) once the warm pack is seeded or failed; None without one. Never raises.
        self.warm_ready: Future | None = None

    @classmethod
    def open(
        cls,
        store: BlobStore | str | os.PathLike[str],
        *,
        prefix: str = "",
        gen: str | None = None,
        rev: int | None = None,
        cache: BlobCache | bool | None = None,
        refresh_interval: float = 30.0,
        delta_cache_bytes: int = 40 * 1024 * 1024,
        lex_transient_bytes: int = 8 * 1024 * 1024,
        io_workers: int = 32,
        job_workers: int | None = None,
        miss_policy: str | None = None,
        warm_concurrency: int = 2,
        warmup: bool | int | None = None,
        cold_policy: dict[str, Any] | None = None,
        prefetch_bytes: int = DEFAULT_PREFETCH_BYTES,
        routing: str = "f32",
        cold_routing: str = "off",
        cold_beam: int | None = None,
        base_pack: bool = True,
        warm_pack: str | None = None,
        embed: Callable[[list[str], str], Any] | Mapping[str, Any] | None = None,
        on_trace: TraceSink | None = None,
        trace_sample: float = 1.0,
    ) -> "ThreadIndex":
        """Opens the index under `store` (see `open_index`)."""
        if not isinstance(store, BlobStore):
            store = store_at(store)
        pack_store = store if isinstance(store, PackedBlobStore) else None
        pack = pack_store.open_stats if pack_store is not None else None
        packed = pack_store if not prefix else None
        if prefix:
            store = PrefixedBlobStore(store, prefix)
        if cache is None:
            cache = MemoryCache() if store.remote else False
        elif cache is True:
            cache = MemoryCache()
        if cache:
            store = CachedBlobStore(store, cache, miss_policy=miss_policy,  # type: ignore[arg-type]
                                    warm_concurrency=warm_concurrency)
        t0 = time.perf_counter()
        at = time.time()
        warm: tuple[Any, WarmPrefixStore | None, Future] | None = None
        if warm_pack:
            # The warm pack's one GET starts first and runs alongside the whole open; nothing waits for it. Its
            # prefixes go into the in-process cache when it holds prefixes (`MemoryCache`), else into a prefix layer
            # in front of the store. It is read around an in-process cache (it is not an index object).
            source = pack_store.inner if pack_store is not None else \
                store.inner if isinstance(store, CachedBlobStore) else store
            got: Future = Future()

            def fetch() -> None:
                try:
                    got.set_result(fetch_warm_pack(source, warm_pack, t0))
                except BaseException as e:  # noqa: BLE001 - reported through warm_stats
                    got.set_exception(e)

            threading.Thread(target=fetch, name="thread-warm", daemon=True).start()
            if isinstance(store, CachedBlobStore) and store.seeds_prefixes:
                warm = (store, None, got)
            else:
                layer = WarmPrefixStore(store)
                warm = (layer, layer, got)
                store = layer
        timeline: dict[str, Any] = {}
        ix = cls(store, None, gen=gen, pinned=gen is not None and rev is not None,  # type: ignore[arg-type]
                 refresh_interval=refresh_interval, delta_cache_bytes=delta_cache_bytes,
                 lex_transient_bytes=lex_transient_bytes, io_workers=io_workers,
                 job_workers=job_workers or max(4, min(16, os.cpu_count() or 4)), cold_policy=cold_policy,
                 prefetch_bytes=prefetch_bytes, routing=routing, cold_routing=cold_routing, cold_beam=cold_beam,
                 embed=embed, on_trace=on_trace, trace_sample=trace_sample)
        try:
            # Connection warm-up: HEADs on the I/O pool's threads (each keeps its own connection), overlapping the
            # open's own sequential reads (current.json, manifest, base files).
            n = (store.inflight or 12) if warmup is None or warmup is True else int(warmup or 0)
            if warmup is None and not store.remote:
                n = 0
            if n > 0:
                store.warmup(n, ix._io)
            # The open's reads go through a prefetching view: a pack's base range, the base pack, or the files
            # started together. A PackedBlobStore's base range (it starts with idx/current.json) is read before
            # anything else. The range ends with the smallest routing table (`fine{.r}.{elem}`): an open that loads
            # another one stops before it.
            pre = PrefetchStore(store)
            rk = packed.meta.get("baseRouting") if packed is not None else None
            in_range = None if not isinstance(rk, str) else "i8" if rk.endswith(".i8") else "f16" if rk.endswith(
                ".f16") else "f32"
            from_pack = _prefetch_index_pack(pre, packed, cold_routing == "tree" or routing in ("auto", in_range)) \
                if base_pack else None
            # A manifest inlined in current.json saves its GET (and the base files start right after current.json).
            inline: dict[str, Any] = {}
            t_current = (time.perf_counter() - t0) * 1000
            g, r = resolve_target(pre if from_pack else store, gen, rev, timeline, inline)
            t_prefetch = (time.perf_counter() - t0) * 1000
            m0 = inline.get("manifest")
            if from_pack is not None and (m0 is not None or pre.has(keys.manifest(g, r))):
                prefetch = from_pack
            else:
                prefetch = _prefetch_open(store, pre, g, r, packed is not None, base_pack, cold_routing == "tree",
                                          routing, ix._io, m0)
            t_rev = (time.perf_counter() - t0) * 1000
            state = load_rev_state(pre, g, r, timeline, m0)
            t_base = (time.perf_counter() - t0) * 1000
        except BaseException:
            ix.close()
            raise
        ix._rev = state
        ix._open_store = pre
        if warm is not None:
            ix._start_warm(warm[0], warm[1], warm[2], warm_pack, t0)  # type: ignore[arg-type]
        loaded: dict[str, Any] = {}
        try:
            if has_dense(state.manifest):
                if ix._cold_wanted(state):
                    # Cold routing: wait for the tree and the codebook only; the full table loads in the background.
                    ix._acquire_cold(state, loaded)
                    ix._load_full_in_background()
                else:
                    ix._acquire_base(state, loaded)
        except BaseException:
            ix.close()
            raise
        ix._open_store = None  # the prefetched bytes are not kept
        none = phase_stat(0, BlobTrace())
        ix.open_stats = {"total": round((time.perf_counter() - t0) * 1000, 3), "prefetch": prefetch,
                         **{k: timeline.get(k, none) for k in ("current", "manifest", "slabs")},
                         "base": loaded.get("stat")}
        if pack is not None:
            ix.open_stats["pack"] = pack
        ix.open_trace = _open_envelope(ix.open_stats, at, {"current": t_current,
                                                           "prefetch": 0 if from_pack is not None else t_prefetch,
                                                           "revision": t_rev, "base": t_base}, state)
        ix._emit(ix.open_trace)
        return ix

    def _emit(self, t: dict[str, Any] | None) -> None:
        emit_trace(self._on_trace, self._trace_sample, t)

    # ---- properties ----

    @property
    def manifest(self) -> dict[str, Any]:
        return self._rev.manifest

    @property
    def gen(self) -> str:
        return self._rev.gen

    @property
    def rev(self) -> int:
        return self._rev.rev

    @property
    def dim(self) -> int:
        return self._rev.manifest["dim"]

    @property
    def cells(self) -> int:
        """Fine cells (`k1 * k2`)."""
        return self._rev.manifest["k1"] * self._rev.manifest["k2"]

    @property
    def format(self) -> int:
        """Slab format: 1 int8 only, 2 sq4 + sq8, 3 pq + sq8."""
        return self._rev.format

    @property
    def defaults(self) -> dict[str, int]:
        """The query defaults a query without explicit parameters uses."""
        return self._rev.manifest.get("defaults") or dict(LEGACY_DEFAULTS)

    @property
    def revision(self) -> RevState:
        """The revision state (manifest, slabs table, deltas, tombstones, segments) queries read."""
        return self._rev

    @property
    def has_dense(self) -> bool:
        """Whether the generation has a dense (vector) index. A lexical-only generation has none."""
        return has_dense(self._rev.manifest)

    @property
    def embedding(self) -> dict[str, Any] | None:
        """The embedding model the generation is for (`manifest.embedding`), or None."""
        return self._rev.manifest.get("embedding")

    @property
    def can_embed(self) -> bool:
        """Whether `embed` works: the generation names a model and `open_index(embed=...)` gave a way to call it."""
        return self._embedder() is not None

    def embed(self, texts: Sequence[str], kind: str) -> list[array]:
        """Embeds texts through the generation's model (`manifest.embedding`): one unit-normalized `array("f")` row per
        text, as a `"query"` (search) or a `"document"` (upsert), with the config's prefix. Raises when the index
        cannot embed."""
        fn = self._embedder()
        if fn is None:
            cfg = self.embedding
            raise ThreadError(f"this index cannot embed: open_index(embed=...) with credentials or a function for "
                              f"{cfg['provider']} {cfg['model']}" if cfg else
                              "this generation names no embedding model (create_generation(embedding=...))", 400)
        if kind not in ("query", "document"):
            raise ThreadError('kind must be "query" or "document"', 400)
        return fn(texts, kind) if texts else []

    def _embedder(self) -> Callable[[Sequence[str], str], Rows] | None:
        cfg = self._rev.manifest.get("embedding")
        if not cfg:
            return None
        key = dumps(cfg)
        with self._lock:
            if self._embedder_for is not None and self._embedder_for[0] == key:
                return self._embedder_for[1]
        fn: Callable[[Sequence[str], str], Rows] | None = None
        e = self._embed_opt
        try:
            if e is None:
                inner = None if cfg["provider"] == "custom" else resolve_embedder(cfg)
            elif callable(e):
                inner = resolve_embedder(cfg, embedder=e)
            else:
                inner = resolve_embedder(cfg, **dict(e))
        except ThreadError as err:
            # No credentials for the provider: the index reads and takes vectors, but cannot embed.
            if err.status != 400:
                raise
            inner = None
        if inner is not None:
            what = f"{cfg['provider']} {cfg['model']}"
            fn = lambda texts, kind, _i=inner, _w=what: normalize_rows(_i(texts, kind), _w)  # noqa: E731
        with self._lock:
            self._embedder_for = (key, fn)
        return fn

    @property
    def lex_config(self) -> ResolvedLexConfig | None:
        """The lexical / docs configuration (`manifest.lex`, defaults filled in), or None."""
        return resolve_lex_config(self._rev.manifest)

    @property
    def segments(self) -> list[dict[str, Any]]:
        """The lexical / docs segments of the revision, oldest first."""
        return self._rev.segments

    @property
    def attr_schema(self) -> AttrSchema | None:
        """The attribute schema (`manifest["attrs"]`), or None: the raw 32-bit word is then the one field, `attrs`."""
        a = self._rev.manifest.get("attrs")
        return validate_schema(a) if a else None

    def pack_attrs(self, values: Any) -> int:
        """Packs field values into a document's attrs word under the schema (`{"tenant": 5, "lang": "en"}`)."""
        return pack_attrs(self.attr_schema, values)

    def unpack_attrs(self, word: int) -> dict[str, Any]:
        """The field values of a hit's `attrs` word under the schema."""
        return unpack_attrs(self.attr_schema, word)

    def compile_filter(self, filter: AttrFilterExpr | None) -> Any:
        """Compiles a filter expression against the schema into the words `query(filter=...)` takes."""
        return compile_filter(self.attr_schema, filter)

    # ---- warm pack ----

    @property
    def warm_stats(self) -> dict[str, Any] | None:
        """How loading the warm pack went (`{key, state: loading|ready|failed, target: cache|layer, fetch, entries,
        seeded, skipped, seeded_bytes, ready_ms, error?}`), None without one."""
        return self._warm_stats.as_dict() if self._warm_stats is not None else None

    def _start_warm(self, target: Any, layer: WarmPrefixStore | None, got: Future, key: str, t0: float) -> None:
        """Seeds the warm-pack target (the cache store or `warm_layer`) once the warm pack's GET lands (only prefixes
        of slabs the current revision reads)."""
        self.warm_layer = layer
        self._warm_target = target
        st = self._warm_stats = WarmPackStats(key, target="layer" if layer is not None else "cache")
        ready: Future = Future()
        self.warm_ready = ready

        def done(f: Future) -> None:
            try:
                data, stat = f.result()
                st.fetch = stat
                if self._closed:
                    raise ThreadError("index closed while the warm pack loaded")
                with self._lock:
                    current = revision_slab_keys(self._rev)
                r = seed_warm_pack(data, target, current.__contains__)
                st.entries, st.seeded, st.skipped, st.seeded_bytes = r["entries"], r["seeded"], r["skipped"], \
                    r["seeded_bytes"]
                st.ready_ms = round((time.perf_counter() - t0) * 1000, 3)
                st.state = "ready"
            except BaseException as e:  # noqa: BLE001 - a warm pack never fails the index
                st.state = "failed"
                st.error = str(e)
                log.error("thread_sdk: warm pack %s not used: %s", key, e)
            ready.set_result(st.as_dict())

        got.add_done_callback(done)

    # ---- revisions ----

    def _check_open(self) -> None:
        if self._closed:
            raise ThreadError("index is closed", 400)

    def refresh(self) -> bool:
        """Re-reads `idx/current.json` (or the generation's head) and switches to the new revision if it changed
        (after loading what its first query would wait for, see `use_revision`). Returns True when it did. A pinned
        index (`gen` and `rev` given) never changes."""
        self._check_open()
        if self._pinned:
            return False
        with self._refresh_lock:
            inline: dict[str, Any] = {}
            g, r = resolve_target(self.store, self._gen_opt, None, None, inline)
            self._last_check = time.monotonic()
            if g == self._rev.gen and r == self._rev.rev:
                return False
            self.use_revision(g, r, inline.get("manifest"))
            return True

    def _maybe_refresh(self) -> None:
        """Starts a background refresh when `refresh_interval` has elapsed (queries never wait for it)."""
        if self._refresh_interval <= 0 or self._pinned or time.monotonic() - self._last_check <= self._refresh_interval:
            return
        with self._lock:
            if self._refreshing:
                return
            self._refreshing = True
            self._last_check = time.monotonic()

        def run() -> None:
            try:
                self.refresh()
            except Exception as e:  # noqa: BLE001 - a failed refresh keeps the current revision
                log.error("thread_sdk: refresh failed: %s", e)
            finally:
                with self._lock:
                    self._refreshing = False

        try:
            self._jobs.submit(run)
        except RuntimeError:  # closed
            with self._lock:
                self._refreshing = False

    def use_revision(self, gen: str, rev: int, manifest: dict[str, Any] | None = None) -> None:
        """Switches to (gen, rev); drops delta and lexical segments the new revision no longer lists. Before switching
        it loads what the first query on the new revision would otherwise wait for: the manifest, slabs table and
        tombstones, the base files when they changed (routing table, PQ codebook) and the new delta segments; then it
        warms the rest of the difference (`warm`) in the background. `manifest`: its manifest when already known (an
        inline copy in `idx/current.json`), saving the GET."""
        prev = self._rev
        nxt = load_rev_state(self.store, gen, rev, None, manifest)
        if has_dense(nxt.manifest):
            self._acquire_base(nxt, install=False)
        if sum(d.get("bytes", 0) for d in nxt.deltas) <= self._delta_budget:
            futs = [self._get_delta(d, BlobTrace(), nxt) for d in nxt.deltas]
            for f in futs:
                f.exception()
        with self._lock:
            self._rev = nxt
            if self._warm_target is not None:
                current = revision_slab_keys(nxt)
                self._warm_target.retain(current.__contains__)
            listed = {d["key"] for d in nxt.deltas}
            for k in [k for k in self._delta_cache if k not in listed]:
                del self._delta_cache[k]
            segs = {s["key"] for s in nxt.segments}
            for k in [k for k in self._seg_cache if k not in segs]:
                del self._seg_cache[k]
            self._lex = None
            if self._base is not None and self._base[0] != nxt.base_key:
                self._base = None
            pre = self._pre_base
            if pre is not None and pre[0] == nxt.base_key and self._base is None:
                self._base = pre
                self._cold = None  # the full table takes over from cold routing
            self._pre_base = None
            if self._cold is not None and self._cold[0] != _cold_key(nxt):
                self._cold = None
        before = set(snapshot_keys(prev))
        fresh = [k for k in snapshot_keys(nxt) if k not in before]
        if fresh and self._prefetch_bytes > 0:
            def bg() -> None:
                try:
                    self.warm(fresh)
                except Exception as e:  # noqa: BLE001 - prefetching is best effort
                    log.error("thread_sdk: prefetch failed: %s", e)

            try:
                self._jobs.submit(bg)
            except RuntimeError:
                pass

    def warm(self, keys_: Sequence[str] | None = None, *, budget: int | None = None,
             workers: int = 4) -> dict[str, int]:
        """Reads `keys_` (default: every object of the current revision, `snapshot_keys(index.revision)`) through the
        store so its cache holds them: slabs as a `fill` read of their scan prefix (the cache's miss policy decides
        whether the whole slab is cached now or in the background), every other object whole. Keys already cached are
        skipped; slab prefixes and delta / lexical segments take at most `budget` bytes (default `prefetch_bytes`,
        64 MB): one that does not fit in the rest of it is skipped, and so is one that no cache would keep for its size.
        Without a cache to fill (`keeps_reads`: `cache=False`, the "range" miss policy, a local directory) nothing is
        read. A revision switch runs this on the keys the new revision adds. Returns `{objects, bytes, skipped}`."""
        rev = self._rev
        out = {"objects": 0, "bytes": 0, "skipped": 0}
        if not keeps_reads(self.store):
            return out
        left = [self._prefetch_bytes if budget is None else budget]
        caches = keeping_caches(self.store)

        def kept(size: int) -> bool:
            limits = [getattr(c.cache, "max_object_bytes", None) for c in caches]
            return not limits or any(m is None or size <= m for m in limits)

        # A slab costs its scan prefix, or the whole slab when a miss reads it whole (the "whole" policy) or may do so
        # (a store that hides its cache).
        whole = not caches or caches[0].miss_policy == "whole"
        # What the manifest says of an object: its size, what a read costs if the budget holds for it, a slab's prefix.
        m = rev.manifest
        sized: dict[str, tuple[int, int | None, int | None]] = {
            rev.files["coarse"]: (m["k1"] * m["dim"] * 4, None, None),
            rev.files["fine"]: (m["k1"] * m["k2"] * m["dim"] * 4, None, None),
            **{t["key"]: (t["count"] * 4, None, None) for t in m.get("tombstones") or []}}
        for cell, row in enumerate(rev.slabs or ()):
            if row:
                sized[keys.slab(rev.gen, cell, slab_rev_of(row))] = (row[3], row[3] if whole else row[0], row[0])
        for d in [*rev.deltas, *rev.segments]:
            sized[d["key"]] = (d.get("bytes", 0), d.get("bytes", 0), None)
        todo = list(keys_ if keys_ is not None else snapshot_keys(rev))
        lock = threading.Lock()
        trace = BlobTrace()

        def worker() -> None:
            from .store import BlobRange
            while True:
                with lock:
                    if not todo:
                        return
                    k = todo.pop(0)
                size, cost, prefix = sized.get(k, (0, None, None))
                skip = self.store.contains(k) or not kept(size)
                with lock:
                    if skip or (cost is not None and (left[0] <= 0 or cost > left[0])):
                        out["skipped"] += 1
                        continue
                    left[0] -= cost or 0  # before the read: the other workers see it
                if prefix is not None:
                    b = self.store.get(k, BlobRange(0, prefix), trace=trace, fill=True)
                else:
                    b = self.store.get(k, trace=trace)
                with lock:
                    if b is None:
                        left[0] += cost or 0
                        continue
                    if cost == 0:
                        left[0] -= len(b)  # a manifest that does not give the size
                    out["objects"] += 1
                    out["bytes"] += len(b)

        threads = [threading.Thread(target=worker, daemon=True) for _ in range(max(1, workers))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return out

    def _acquire_base(self, rev: RevState, loaded: dict[str, Any] | None = None, install: bool = True,
                      store: BlobStore | None = None) -> Base:
        """The routing table of `rev`'s base files, loaded once (concurrent callers share the load); `loaded["stat"]`
        is set when this call did the load. With `install=False` (a revision switch preparing its base) a new base is
        kept aside until the switch."""
        with self._lock:
            slot = self._base
            pre = self._pre_base
            if slot is not None and slot[0] == rev.base_key:
                fut, owner = slot[1], False
            elif pre is not None and pre[0] == rev.base_key:
                fut, owner = pre[1], False
            else:
                fut, owner = Future(), True
                slot = (rev.base_key, fut)
                if install:
                    self._base = slot
                else:
                    self._pre_base = slot
        if not owner:
            return fut.result()
        try:
            base = load_base(store or self._open_store or self.store, rev, self._io, loaded, self._routing)
        except BaseException as e:
            with self._lock:
                if self._base is slot:
                    self._base = None
                if self._pre_base is slot:
                    self._pre_base = None
            fut.set_exception(e)
            raise
        fut.set_result(base)
        return base

    # ---- cold routing ----

    def _cold_wanted(self, rev: RevState) -> bool:
        """Whether queries of `rev` may route cold (the option is on and the revision has a usable grouped table)."""
        return self._cold_routing == "tree" and has_dense(rev.manifest) and grouped_table_of(rev.manifest,
                                                                                           rev.files) is not None

    def _full_ready(self, rev: RevState) -> bool:
        with self._lock:
            slot = self._base
        return slot is not None and slot[0] == rev.base_key and slot[1].done() and slot[1].exception() is None

    def _acquire_query_base(self, rev: RevState, loaded: dict[str, Any]) -> Base:
        """The base a query uses: the full routing table once it is loaded; before that, with cold routing, the cold
        base (and the full table keeps loading in the background)."""
        if self._full_ready(rev) or not self._cold_wanted(rev):
            return self._acquire_base(rev, loaded)
        self._load_full_in_background()
        return self._acquire_cold(rev, loaded)

    def _load_full_in_background(self) -> None:
        """Starts loading the full routing table on a background thread (once per revision's base)."""
        with self._lock:
            if self._bg_load is not None and self._bg_load.is_alive():
                return
            rev = self._rev
            if self._base is not None and self._base[0] == rev.base_key:
                return

            # the open's prefetching view, while the open is still running (its codebook and coarse are in it)
            store = self._open_store or self.store

            def run() -> None:
                try:
                    self._acquire_base(rev, store=store)
                    with self._lock:
                        self._cold = None  # the full table takes over from cold routing
                except BaseException as e:  # noqa: BLE001 - cold routing continues
                    if not self._closed:
                        log.error("thread_sdk: loading the routing table failed (cold routing continues): %s", e)

            self._bg_load = threading.Thread(target=run, name="thread-routing-load", daemon=True)
            self._bg_load.start()

    def _acquire_cold(self, rev: RevState, loaded: dict[str, Any] | None = None) -> Base:
        key = _cold_key(rev)
        with self._lock:
            slot = self._cold
            if slot is not None and slot[0] == key:
                fut, owner = slot[1], False
            else:
                fut, owner = Future(), True
                slot = self._cold = (key, fut)
        if not owner:
            return fut.result()
        try:
            base = load_cold_base(self._open_store or self.store, rev, self._io, self._cold_beam, loaded)
        except BaseException as e:
            with self._lock:
                if self._cold is slot:
                    self._cold = None
            fut.set_exception(e)
            raise
        fut.set_result(base)
        return base

    @property
    def routing_state(self) -> str:
        """"full" once the routing table is loaded, "cold" while queries route cold, "none" before either."""
        if self._full_ready(self._rev):
            return "full"
        with self._lock:
            c = self._cold
        return "cold" if c is not None and c[1].done() and c[1].exception() is None else "none"

    def when_full_routing(self) -> None:
        """Waits until the full routing table is loaded (starting the load if needed)."""
        if self.has_dense:
            self._acquire_base(self._rev)
            with self._lock:
                self._cold = None

    def _get_delta(self, ref: dict[str, Any], trace: BlobTrace, rev: RevState | None = None) -> Future:
        key = ref["key"]
        with self._lock:
            hit = self._delta_cache.get(key)
            if hit is not None:
                return hit

        def read() -> BytesLike:
            b = self.store.get(key, None, trace=trace)
            if b is None:
                raise ThreadError(f"missing delta segment {key}", 404)
            return b

        fut = self._io.submit(read)
        if sum(d.get("bytes", 0) for d in (rev or self._rev).deltas) <= self._delta_budget:
            with self._lock:
                self._delta_cache.setdefault(key, fut)

            def forget(f: Future) -> None:
                if f.exception() is not None:
                    with self._lock:
                        if self._delta_cache.get(key) is f:
                            del self._delta_cache[key]

            fut.add_done_callback(forget)
        return fut

    # ---- dense ----

    def query(
        self,
        vector: Any,
        *,
        top_k: int = 10,
        nprobe: int | None = None,
        rerank: int | None = None,
        pc: int | None = None,
        return_payload: bool = False,
        inflight: int | None = None,
        speculate: bool = True,
        filter: Any = None,
        max_nprobe: int | None = None,
        coalesce_bytes: int | None = None,
        span_bytes: int | None = None,
        cold_policy: dict[str, Any] | Literal[False] | None = None,
        beam: int | None = None,
        trace_events: bool = False,
    ) -> QueryResult:
        """Nearest neighbours of `vector` (any norm; normalized): a list of floats, an `array('f')`, a numpy array or
        raw f32 bytes of `dim` values. `nprobe` slabs are scanned, the best `rerank` scan-tier candidates re-scored
        with the int8 tier (0 = scan-tier scores only), `pc` coarse groups probed (0 = flat routing); absent ones take
        the manifest defaults. `filter`: an attribute filter (field conditions under the schema, e.g. `{"tenant": 5,
        "lang": {"$in": ["en", "fr"]}}`, or compiled words) applied inside every scan before top-k insertion; with
        one, probing widens past `nprobe` in routing order until `max(top_k, rerank)` candidates match or
        `max_nprobe` cells were scanned (default 4 x nprobe). `inflight` (default: the store's, 32 against S3, else
        12), `coalesce_bytes` / `span_bytes` (phase-2 range merging) and `cold_policy` (`{"nprobe", "rerank",
        "threshold"}`, applied when more than `threshold` of the probed slabs are not cached; `False` disables an
        index-wide one) tune the I/O. `beam`: groups ranked by a cold-routed query (`cold_routing="tree"`, before the
        full routing table has loaded; default `cold_beam`). `trace_events`: record every store read in
        `stats["trace"]["events"]` (the trace envelope, docs/observability.md, is always in `stats["trace"]`)."""
        r = self._query(vector, top_k=top_k, nprobe=nprobe, rerank=rerank, pc=pc, return_payload=return_payload,
                        inflight=inflight, speculate=speculate, filter=filter, max_nprobe=max_nprobe,
                        coalesce_bytes=coalesce_bytes, span_bytes=span_bytes, cold_policy=cold_policy, beam=beam,
                        trace_events=trace_events)
        self._emit(r.stats["trace"])
        return r

    def _query(self, vector: Any, **opts: Any) -> QueryResult:
        """`query` without handing the envelope to the sink (a search's dense list)."""
        self._check_open()
        if not self.has_dense:
            raise ThreadError("this generation has no dense index (lexical only): use search(text=...)", 400)
        self._maybe_refresh()
        rev = self._rev
        loaded: dict[str, Any] = {}
        base = self._acquire_query_base(rev, loaded)
        ctx = QueryContext(self.store, rev, base, self._io, self._get_delta, self._cold_policy)
        filter = opts.pop("filter", None)
        words = filter if filter is None or not isinstance(filter, Mapping) else compile_filter(
            validate_schema(rev.manifest["attrs"]) if rev.manifest.get("attrs") else None, filter)
        r = execute_query(ctx, vector, filter=words, **opts)
        if "stat" in loaded:  # this query (re)loaded the routing table (a switch to another generation)
            r.stats["timeline"]["base"] = loaded["stat"]
            r.stats["trace"] = _with_base_span(r.stats["trace"], loaded["stat"])
        return r

    def query_many(self, vectors: Iterable[Any], **opts: Any) -> list[QueryResult]:
        """Several queries against the same snapshot and routing table, concurrently."""
        futs = [self._jobs.submit(self.query, v, **opts) for v in vectors]
        return [f.result() for f in futs]

    # ---- lexical ----

    def _lex_index(self) -> LexIndex:
        """The lexical index of the current revision (segments opened on first use and cached by key)."""
        cfg = self.lex_config
        if cfg is None:
            raise ThreadError("this generation has no lexical index (index.configure_lexical first)", 400)
        with self._lock:
            rev = self._rev
            if self._lex is not None and self._lex[0] == rev.gen and self._lex[1] == rev.rev:
                fut = self._lex[2]
                owner = False
            else:
                fut = Future()
                self._lex = (rev.gen, rev.rev, fut)
                owner = True
        if not owner:
            return fut.result()
        try:
            io = LexIo()
            seg_futs = []
            with self._lock:
                for ref in rev.segments:
                    f = self._seg_cache.get(ref["key"])
                    if f is None:
                        f = self._io.submit(LexSegment.open, self.store, ref, io, None,
                                            transient_budget=self._lex_transient)
                        self._seg_cache[ref["key"]] = f
                    seg_futs.append(f)
            segs = []
            for ref, f in zip(rev.segments, seg_futs):
                try:
                    segs.append(f.result())
                except BaseException:
                    with self._lock:
                        if self._seg_cache.get(ref["key"]) is f:
                            del self._seg_cache[ref["key"]]
                    raise
            index = LexIndex(cfg, segs, rev.tomb, self._io)
        except BaseException as e:
            with self._lock:
                if self._lex is not None and self._lex[2] is fut:
                    self._lex = None
            fut.set_exception(e)
            raise
        fut.set_result(index)
        return index

    def lexical_search(self, text: str, k: int = 10, *, filter: Any = None) -> LexSearchResult:
        """BM25 top `k` for `text` over the revision's lexical segments; `filter` is an attribute filter expression
        or its compiled words (see `LexIndex.search`)."""
        r = self._lexical(text, k, filter=filter)
        r.stats["trace"]["attrs"].update(gen=self._rev.gen, rev=self._rev.rev)
        self._emit(r.stats["trace"])
        return r

    def _lexical(self, text: str, k: int, *, filter: Any = None) -> LexSearchResult:
        """`lexical_search` without handing the envelope to the sink (a search's lexical list)."""
        self._check_open()
        words = compile_filter(self.attr_schema, filter) if isinstance(filter, Mapping) else filter
        return self._lex_index().search(text, k, filter=words)

    def tokenize(self, text: str) -> list[str]:
        """The query's tokens under the index's tokenizer."""
        return self._lex_index().tokenize(text)

    def docs(self, ids: Iterable[int], *, text: bool = False) -> dict[int, DocRecord]:
        """Resolves ids through the `docs` store (newest live copy of each id); ids without an entry are absent."""
        return self._docs(ids, text=text)[0]

    def _docs(self, ids: Iterable[int], *, text: bool, trace: BlobTrace | None = None
              ) -> tuple[dict[int, DocRecord], LexIo]:
        self._check_open()
        if self.lex_config is None:
            return {}, LexIo()
        return self._lex_index().docs(ids, text=text, trace=trace)

    # ---- keys ----

    def resolve_keys(self, keys_: Iterable[str]) -> dict[str, int]:
        """Resolves string keys (`upsert(keys=...)`) to ids through the `keys` sections, newest segment first; keys
        with no live document are absent."""
        self._check_open()
        if self.lex_config is None:
            return {}
        return self._lex_index().resolve_keys(keys_)[0]

    def get(self, keys_: Iterable[str], *, text: bool = False) -> dict[str, KeyRecord]:
        """Fetches documents by key: each key's id (`resolve_keys`) and its `docs` entry (`docs`), two rounds against
        cached objects. Keys with no live document are absent; with `text`, the stored text comes along. Its trace
        envelope goes to `on_trace` only (the result is a plain dict)."""
        self._check_open()
        t0 = time.perf_counter()
        at = time.time()
        keys_ = list(keys_)
        spans: list[dict[str, Any]] = []
        rounds = ranges = 0
        out: dict[str, KeyRecord] = {}

        def finish() -> dict[str, KeyRecord]:
            self._emit(envelope("get", t0, at, attrs={"gen": self._rev.gen, "rev": self._rev.rev}, spans=spans,
                                counters={"keys": len(keys_), "found": len(out), "rounds": rounds, "ranges": ranges}))
            return out

        if self.lex_config is None:
            return finish()
        lex = self._lex_index()
        t_k = time.perf_counter()
        kt = BlobTrace()
        ids, kio = lex.resolve_keys(keys_, trace=kt)
        spans.append({"name": "keys", "start": round((t_k - t0) * 1000, 3),
                      "ms": round((time.perf_counter() - t_k) * 1000, 3), "io": io_of(kt)})
        rounds, ranges = kio.rounds, kio.ranges
        if not ids:
            return finish()
        t_d = time.perf_counter()
        dt = BlobTrace()
        docs, dio = lex.docs(ids.values(), text=text, trace=dt)
        spans.append({"name": "docs", "start": round((t_d - t0) * 1000, 3),
                      "ms": round((time.perf_counter() - t_d) * 1000, 3), "io": io_of(dt)})
        rounds, ranges = rounds + dio.rounds, ranges + dio.ranges
        for key, id in ids.items():
            d = docs.get(id)
            out[key] = KeyRecord(id, d.meta, d.text, d.attrs, key) if d is not None else KeyRecord(id, "", None, 0, key)
        return finish()

    def list_keys(self, prefix: str = "", *, after: str | None = None, limit: int = 100) -> KeyPage:
        """Lists keys with a prefix in key order, paged: continue with `after=page.next` while `page.more`. The page's
        `trace` is its trace envelope."""
        self._check_open()
        t0 = time.perf_counter()
        at = time.time()
        kt = BlobTrace()
        if self.lex_config is None:
            page, lio = KeyPage([], False), LexIo()
        else:
            page, lio = self._lex_index().list_keys(prefix, after, limit, trace=kt)
        page.trace = envelope("listKeys", t0, at, attrs={"gen": self._rev.gen, "rev": self._rev.rev, "limit": limit},
                              spans=[{"name": "keys", "start": 0, "ms": round((time.perf_counter() - t0) * 1000, 3),
                                      "io": io_of(kt)}],
                              counters={"entries": len(page.entries), "more": 1 if page.more else 0,
                                        "rounds": lio.rounds, "ranges": lio.ranges})
        self._emit(page.trace)
        return page

    # ---- edges ----

    def _edge_read(self, op: str, run: Callable[[LexIndex, LexIo, BlobTrace], Any], empty: Callable[[], Any],
                   counts: Callable[[Any], dict[str, int]]) -> tuple[Any, dict[str, Any]]:
        self._check_open()
        t0 = time.perf_counter()
        at = time.time()
        bt, lio = BlobTrace(), LexIo()
        r = run(self._lex_index(), lio, bt) if self.lex_config is not None else empty()
        trace = envelope(op, t0, at, attrs={"gen": self._rev.gen, "rev": self._rev.rev},
                         spans=[{"name": "edges", "start": 0, "ms": round((time.perf_counter() - t0) * 1000, 3),
                                 "io": io_of(bt)}],
                         counters={**counts(r), "rounds": lio.rounds, "ranges": lio.ranges})
        self._emit(trace)
        return r, trace

    def neighbors(self, keys: Iterable[str], *, direction: Literal["out", "in"] = "out",
                  types: Sequence[str] | None = None, limit: int = 100,
                  after: tuple[str, str] | None = None) -> dict[str, NeighborPage]:
        """The edges of each key (`upsert(edges=...)`): those that start at it, or with `direction="in"` those that
        point to it, by type and then by key. Paged: with one key, continue with `after=page.next` while `page.more`.
        A key needs no document: the edges that point to any string are found by it."""
        return self._edge_read("neighbors", lambda lex, io, t: neighbors(lex, keys, direction, types, limit, after, io, t),
                               lambda: {k: NeighborPage([]) for k in keys},
                               lambda r: {"keys": len(r), "edges": sum(len(p.edges) for p in r.values())})[0]

    def edge_counts(self, keys: Iterable[str], *, exact: bool = False) -> dict[str, EdgeCounts]:
        """How many edges each key has, by type and direction: one small read a key, also for a node with a million
        edges. Without `exact`, the edges that point to a node can still count those of documents that were replaced or
        deleted since the last compaction (`.exact` says so)."""
        return self._edge_read("edgeCounts", lambda lex, io, t: edge_counts(lex, keys, exact, io, t),
                               lambda: {k: EdgeCounts() for k in keys}, lambda r: {"keys": len(r)})[0]

    def traverse(self, keys: Iterable[str], *, direction: Literal["out", "in", "both"] = "out",
                 types: Sequence[str] | None = None, steps: int = 1, limit: int = 100, max_frontier: int = 1000,
                 max_degree: int = 1000, others: Sequence[ThreadIndex] = ()) -> TraverseResult:
        """Follows edges from the keys, step by step: the nodes that each step reaches for the first time, those that
        most edges lead to first. `limit`: most nodes returned for each step; `max_frontier`: most nodes that a step
        starts from; a node with more than `max_degree` edges is returned but not followed. `others`: other open
        indexes to walk together with this one; a key names the same node in each, and the result is that of one
        index with the edges of all."""
        more = [ix for i, ix in enumerate(others) if ix is not self and ix not in others[:i]]
        for ix in more:
            ix._check_open()
        rest = [ix._lex_index() for ix in more if ix.lex_config is not None]

        def walk(lex: LexIndex | None, io: LexIo, t: BlobTrace) -> TraverseResult:
            return traverse([lex, *rest] if lex else rest, keys, direction, types, steps, limit, max_frontier, max_degree,
                            io, t)

        r, trace = self._edge_read(
            "traverse", walk, lambda: walk(None, LexIo(), BlobTrace()), lambda r: {"nodes": len(r.nodes), "stopped": len(r.stopped), "steps": len(r.steps),
                                       "edges": sum(s["edges"] for s in r.steps)})
        r.trace = trace
        return r

    def delete_keys(self, keys_: Iterable[str]) -> DeleteResult:
        """Deletes documents by key (their vectors, texts, docs entries and keys): one tombstone set in a new manifest
        revision (none when no key has a live document)."""
        r = delete_keys(self._writer(), keys_)
        if r.key:
            self.use_revision(r.gen, r.rev)
        return r

    def _lex_index_for(self, manifest: dict[str, Any]) -> LexIndex:
        """A lexical index over another revision's segments (the head a writer reads), sharing the segment cache."""
        rev = self._rev
        if manifest.get("gen") == rev.gen and (manifest.get("rev") or 0) == rev.rev:
            return self._lex_index()
        cfg = resolve_lex_config(manifest)
        if cfg is None:
            raise ThreadError("this generation has no lexical index (index.configure_lexical first)", 400)
        state = load_rev_state(self.store, manifest["gen"], manifest.get("rev") or 0, None, manifest)
        io = LexIo()
        seg_futs = []
        with self._lock:
            for ref in state.segments:
                f = self._seg_cache.get(ref["key"])
                if f is None:
                    f = self._io.submit(LexSegment.open, self.store, ref, io, None, transient_budget=self._lex_transient)
                    self._seg_cache[ref["key"]] = f
                seg_futs.append(f)
        segs = []
        for ref, f in zip(state.segments, seg_futs):
            try:
                segs.append(f.result())
            except BaseException:
                with self._lock:
                    if self._seg_cache.get(ref["key"]) is f:
                        del self._seg_cache[ref["key"]]
                raise
        return LexIndex(cfg, segs, state.tomb, self._io)

    # ---- unified search ----

    def search(
        self,
        text: str | None = None,
        vector: Any = None,
        *,
        top_k: int = 10,
        recall_k: int | None = None,
        rrf_k: float | None = None,
        weights: dict[str, float] | None = None,
        dense: dict[str, Any] | None = None,
        docs: bool | Literal["text"] = False,
        filter: AttrFilterExpr | None = None,
        embed: bool | None = None,
    ) -> SearchResult:
        """Searches by text, by vector, or by both: the dense list (`query`, options in `dense`) and the lexical list
        (BM25 over the segments) run concurrently at depth `recall_k` and are fused with Reciprocal Rank Fusion
        (`rrf_k`, list `weights` `{dense, lexical}`; defaults from `manifest.lex.defaults`); a single list is returned
        as is. With `docs`, hits are resolved through the `docs` store (`"text"`: the stored text too). `filter`
        (field conditions under the attribute schema) applies to both lists: the dense scan drops non-matching
        entries before top-k insertion (widening its probes up to `dense["max_nprobe"]`), the BM25 list is taken
        deeper and resolved through the `docs` store. When the generation names its embedding model and the index
        can call it (`open_index(embed=...)`), a `text` without a `vector` is also embedded for the dense list
        (`embed=False` keeps it lexical-only; `embed=True` fails when the index cannot embed)."""
        self._check_open()
        t0 = time.perf_counter()
        at = time.time()
        spans: list[dict[str, Any]] = []
        spans_lock = threading.Lock()
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise ThreadError("top_k must be an integer >= 1", 400)
        has_text = isinstance(text, str) and text.strip() != ""
        self._maybe_refresh()
        # The query text is embedded for the dense list when the index can (and no vector was given).
        if has_text and vector is None and embed is not False and self.has_dense and (embed or self.can_embed):
            t_e = time.perf_counter()
            vector = self.embed([text], "query")[0]  # type: ignore[list-item]
            spans.append({"name": "embed", "start": round((t_e - t0) * 1000, 3),
                          "ms": round((time.perf_counter() - t_e) * 1000, 3)})
        has_vector = vector is not None
        lex_cfg = self._rev.manifest.get("lex")
        # A text the index embedded is a dense query; it is also a BM25 query when the generation has a lexical index.
        lex_text = has_text and (lex_cfg is not None or not has_vector)
        if lex_text and lex_cfg is None:
            raise ThreadError("this generation has no lexical index (index.configure_lexical first)", 400)
        # Mode, list depth, RRF constant and weights are resolved by the core against `manifest.lex.defaults`.
        md = (lex_cfg or {}).get("defaults") or {}
        w, mw = weights or {}, md.get("weights") or {}
        try:
            plan = _native.plan_search(float(top_k), lex_text, has_vector, lex_cfg is not None, self.has_dense,
                                       (rrf_k, recall_k, w.get("dense"), w.get("lexical")),
                                       (md.get("rrfK"), md.get("recallK"), mw.get("dense"), mw.get("lexical")))
        except ValueError as e:
            raise ThreadError(str(e), 400) from None
        depth = plan.depth
        timing = {"dense": 0.0, "lexical": 0.0, "docs": 0.0}
        # The filter is compiled once and applied to both lists.
        words = compile_filter(self.attr_schema, filter) if filter else None

        def nested(name: str, start: float, e: dict[str, Any]) -> None:
            s0 = (start - t0) * 1000
            with spans_lock:
                spans.append({"name": name, "start": round(s0, 3), "ms": e["ms"], "io": e["io"],
                              "children": shift_spans(e["spans"], s0)})

        def run_lex() -> LexSearchResult:
            t = time.perf_counter()
            r = self._lexical(text, depth, filter=words)  # type: ignore[arg-type]
            timing["lexical"] = round((time.perf_counter() - t) * 1000, 3)
            nested("lexical", t, r.stats["trace"])
            return r

        lex_fut = self._jobs.submit(run_lex) if lex_text and has_vector else None
        dense_r: QueryResult | None = None
        lex_r: LexSearchResult | None = None
        if has_vector:
            t = time.perf_counter()
            dense_r = self._query(vector, **{**(dense or {}), "top_k": depth, **({"filter": words} if words else {})})
            timing["dense"] = round((time.perf_counter() - t) * 1000, 3)
            nested("dense", t, dense_r.stats["trace"])
        if lex_fut is not None:
            lex_r = lex_fut.result()
        elif lex_text:
            lex_r = run_lex()

        def ranked(hits: Any) -> tuple[list[int], list[float]] | None:
            return None if hits is None else ([h.id for h in hits], [h.score for h in hits])

        t_f = time.perf_counter()
        fused = _native.fuse_search(plan, ranked(dense_r.hits if dense_r else None), ranked(lex_r.hits if lex_r else None))
        hits = [SearchHit(i, s, Rank(*d) if d else None, Rank(*lx) if lx else None) for i, s, d, lx in fused]
        spans.append({"name": "fuse", "start": round((t_f - t0) * 1000, 3),
                      "ms": round((time.perf_counter() - t_f) * 1000, 3)})
        stats: dict[str, Any] = {}
        counters: dict[str, int] = {"hits": len(hits)}
        if docs and hits:
            t = time.perf_counter()
            dt = BlobTrace()
            found, io = self._docs([h.id for h in hits], text=docs == "text", trace=dt)
            for h in hits:
                h.doc = found.get(h.id)
            stats["docs_io"] = io.as_dict()
            timing["docs"] = round((time.perf_counter() - t) * 1000, 3)
            spans.append({"name": "docs", "start": round((t - t0) * 1000, 3), "ms": timing["docs"], "io": io_of(dt)})
            counters.update({"docs.rounds": io.rounds, "docs.ranges": io.ranges})
        stats["timing"] = {"total": round((time.perf_counter() - t0) * 1000, 3), **timing}
        params = {"top_k": plan.top_k, "recall_k": depth, "rrf_k": plan.rrf_k,
                  "weights": {"dense": plan.dense_weight, "lexical": plan.lexical_weight}}
        spans.sort(key=lambda s_: s_.get("start", 0))
        dense_t = dense_r.stats["trace"] if dense_r else None
        lex_t = lex_r.stats["trace"] if lex_r else None
        stats["trace"] = envelope(
            "search", t0, at,
            attrs={"mode": plan.mode, "gen": self._rev.gen, "rev": self._rev.rev, "topK": plan.top_k, "recallK": depth,
                   "rrfK": plan.rrf_k, "filtered": words is not None, "docs": str(docs).lower() if docs else "none"},
            spans=spans,
            counters={"hits": len(hits), **prefix_counters("dense", dense_t["counters"] if dense_t else None),
                      **prefix_counters("lexical", lex_t["counters"] if lex_t else None),
                      **{k_: v for k_, v in counters.items() if k_ != "hits"}},
            kernels=merge_kernels(dense_t["kernels"] if dense_t else None, lex_t["kernels"] if lex_t else None),
            events=[{**e, "start": round(e["start"] + next(s_["start"] for s_ in spans if s_["name"] == "dense"), 3)}
                    for e in dense_t["events"]] if dense_t and "events" in dense_t else None)
        self._emit(stats["trace"])
        return SearchResult(hits, plan.mode, params, dense_r, lex_r, stats)

    # ---- writes ----

    def _writer(self) -> WriterContext:
        self._check_open()

        def borrow_pq(base_key: str) -> Any:
            with self._lock:
                slot = self._base
            if slot is not None and slot[0] == base_key and slot[1].done() and slot[1].exception() is None:
                return slot[1].result().pq
            return None

        def resolve_keys(manifest: dict[str, Any], keys_: Sequence[str], before: int | None = None) -> dict[str, int]:
            return self._lex_index_for(manifest).resolve_keys(keys_, before=before)[0]

        def list_keys(manifest: dict[str, Any], prefix: str) -> list[str]:
            lex = self._lex_index_for(manifest)
            out: list[str] = []
            after: str | None = None
            while True:
                page = lex.list_keys(prefix, after, MAX_LIST_KEYS)[0]
                out.extend(k for k, _ in page.entries)
                if not page.more:
                    return out
                after = page.next

        def doc_attrs(manifest: dict[str, Any], ids: Sequence[int]) -> dict[int, int]:
            return self._lex_index_for(manifest).attrs(ids)

        return WriterContext(self.store, self._rev.gen, self._io, borrow_pq, resolve_keys, list_keys, self._embedder(),
                             doc_attrs)

    def upsert(
        self,
        ids: Iterable[int] | None = None,
        vectors: Any = None,
        *,
        attrs: Iterable[Any] | None = None,
        payloads: Sequence[bytes | str] | None = None,
        texts: Sequence[str | None] | None = None,
        metas: Sequence[str | None] | None = None,
        keys: Sequence[str] | None = None,
        replace: bool = True,
        chunk: ChunkOptions | Mapping[str, Any] | bool | None = None,
        embed: Callable[[list[str]], Any] | Literal[False] | None = None,
        scope: Literal["both", "dense", "lexical", "edges"] = "both",
        edges: Sequence[Any] | None = None,
    ) -> UpsertResult:
        """Adds or replaces documents: one delta segment (vectors: `n * dim` floats flat, one row per id, or an
        `(n, dim)` numpy array; any norm; in the one-row-per-id form a row may be None: that document is written
        without a vector, text, meta and key only, and an older vector of it is hidden), one lexical/docs/keys segment (`texts` indexed by BM25, `metas` stored in
        the docs store, `keys` unique string keys; needs `configure_lexical`) and, with `replace` (default), a
        tombstone set hiding older copies of the ids, committed as a new manifest revision; the index then reads
        that revision. With `keys` and no `ids`, a known key keeps its id and a new one is allocated the next id
        (`manifest.nextId`); the result lists the ids. `attrs`: one attribute word per document, as field values
        under the schema (`{"tenant": 5, "lang": "en"}`) or a raw u32; stored with the vector and in the docs store,
        and what `filter` tests. `payloads`: one per document with a vector (empty for a None row). Up to 4096 per
        call.

        `chunk` (True = the defaults, or `{"words": 200, "overlap": 0}` / `ChunkOptions`) splits each text into flat
        word windows (`chunk_text`) and writes one document per chunk: chunk `i` of the document keyed `k` is stored
        under the key `k#i` (`chunk_key`) with the parent's meta and attrs, and its vector comes from `embed`. Needs
        `keys` (not `ids`) and `texts`; `vectors` cannot be given. Chunk keys of the parent that this put no longer
        writes (a shorter text) are tombstoned in the same revision; `r.chunks` counts documents, chunks and stale
        keys. At most 4096 chunks per call. `embed` is called once with the texts to index (the chunks when chunking,
        else `texts`) and returns one vector per text, as `vectors` takes them; the SDK runs no model itself. Absent,
        with texts and no vectors, a generation that names its model (`manifest.embedding`) embeds the texts through
        the index's embedder (`open_index(embed=...)`); `embed=False` skips that (text-only documents).

        `scope` picks the side of the documents the upsert replaces (default "both", the whole document).
        "lexical": writes the segment and a tombstone set that hides only older lexical copies; the vectors stay (no
        `vectors`, `payloads`, `embed` or `chunk`); absent `attrs` keep each document's live word, and in a dense
        generation a different word is refused. "dense": writes the delta and a tombstone set that hides only older
        dense copies; docs, texts and keys stay; keys must already exist; `texts` are only the embedder's input; no
        `metas` or `chunk`. `"edges"`: replaces the edges of existing documents and nothing else (`keys` and `edges`
        only). Deletes stay unscoped.

        `edges`: per document, its edges (`Edge(type, target, meta)`, a tuple or a dict): typed links to other documents
        or to any other string. They replace all the edges that the document had; None or `[]` = none. Needs `keys`, and
        not with `chunk`. Read them with `neighbors`, `edge_counts` and `traverse` (docs/edges.md)."""
        t0 = time.perf_counter()
        at = time.time()
        r = upsert(self._writer(), ids, vectors, attrs=attrs, payloads=payloads, texts=texts, metas=metas,
                   keys_=keys, replace=replace, chunk=chunk, embed=embed, scope=scope, edges=edges)
        t_use = time.perf_counter()
        self.use_revision(r.gen, r.rev)
        r.trace = self._write_envelope("upsert", r, t0, at, t_use)
        return r

    def delete(self, ids: Iterable[int]) -> DeleteResult:
        """Deletes ids (their vectors, texts and docs entries): one tombstone set in a new manifest revision."""
        t0 = time.perf_counter()
        at = time.time()
        r = delete_ids(self._writer(), ids)
        t_use = time.perf_counter()
        self.use_revision(r.gen, r.rev)
        r.trace = self._write_envelope("delete", r, t0, at, t_use)
        return r

    def _write_envelope(self, op: str, r: Any, t0: float, at: float, t_use: float) -> dict[str, Any]:
        """A write's envelope: the commit (objects + the manifest CAS) and switching the index to the new revision."""
        t = envelope(op, t0, at, attrs={"gen": r.gen, "rev": r.rev},
                     spans=[{"name": "commit", "start": 0, "ms": round((t_use - t0) * 1000, 3)},
                            {"name": "useRevision", "start": round((t_use - t0) * 1000, 3),
                             "ms": round((time.perf_counter() - t_use) * 1000, 3)}],
                     counters=_camel(numeric_fields(r, ("rev", "ms"))))
        self._emit(t)
        return t

    def configure_lexical(self, config: dict[str, Any] | None = None, **kwargs: Any) -> ConfigureLexicalResult:
        """Gives the generation a lexical index / docs store, or changes its configuration for future segments: a
        manifest revision with `lex`. `config` is the wire-format dict (`{"bucketTerms": 64}`); keyword arguments
        may use snake_case (`bucket_terms=64, text=True, lengths="byte", defaults={"rrf_k": 10}`). Existing
        documents are not indexed retroactively: upsert them again with their texts."""
        r = configure_lexical(self._writer(), lex_config_from_kwargs(config, kwargs))
        self.use_revision(r.gen, r.rev)
        return r

    def configure_attrs(self, spec: Mapping[str, Any] | None = None, **fields: Any) -> ConfigureAttrsResult:
        """Declares (or extends) the attribute schema: named fields packed into each document's 32-bit attrs word, in
        declaration order (`configure_attrs(tenant={"bits": 12}, lang={"values": ["en", "fr"]}, public="bool")`, or a
        schema dict), as a manifest revision. Existing fields keep their layout (an enum may append values);
        documents written before keep their words."""
        r = configure_attrs(self._writer(), {**(spec or {}), **fields})
        self.use_revision(r.gen, r.rev)
        return r

    def compact_segments(self, max_input_bytes: int | None = None) -> CompactSegmentsResult:
        """Merges every lexical/docs segment of the head revision into one base segment (tombstoned documents
        dropped, replaced ids resolved to their newest copy) and commits a revision listing only it. By default
        reads every segment whole; `max_input_bytes` bounds segment and tombstone bytes to a contiguous run (it
        can merge nothing, `merged` 0, when no two adjacent segments fit). Allow extra memory for the output."""
        r = compact_segments(self._writer(), max_input_bytes)
        self.use_revision(r.gen, r.rev)
        return r

    # ---- lifecycle ----

    def close(self) -> None:
        """Releases the thread pools and the native objects. The index cannot be used afterwards."""
        if self._closed:
            return
        self._closed = True
        self._io.shutdown(wait=False, cancel_futures=True)
        self._jobs.shutdown(wait=False, cancel_futures=True)
        if isinstance(self.store, CachedBlobStore):
            self.store.close()
        with self._lock:
            self._base = None
            self._cold = None
            self._delta_cache.clear()
            self._seg_cache.clear()
            self._lex = None

    def __enter__(self) -> "ThreadIndex":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"<ThreadIndex gen={self.gen!r} rev={self.rev} dim={self.dim} cells={self.cells} format={self.format}>"


def open_index(
    store: BlobStore | str | os.PathLike[str],
    *,
    prefix: str = "",
    gen: str | None = None,
    rev: int | None = None,
    cache: BlobCache | bool | None = None,
    refresh_interval: float = 30.0,
    delta_cache_bytes: int = 40 * 1024 * 1024,
    lex_transient_bytes: int = 8 * 1024 * 1024,
    io_workers: int = 32,
    job_workers: int | None = None,
    miss_policy: str | None = None,
    warm_concurrency: int = 2,
    warmup: bool | int | None = None,
    cold_policy: dict[str, Any] | None = None,
    prefetch_bytes: int = DEFAULT_PREFETCH_BYTES,
    routing: str = "f32",
    cold_routing: str = "off",
    cold_beam: int | None = None,
    base_pack: bool = True,
    warm_pack: str | None = None,
    embed: Callable[[list[str], str], Any] | Mapping[str, Any] | None = None,
    on_trace: TraceSink | None = None,
    trace_sample: float = 1.0,
) -> ThreadIndex:
    """Opens the index under `store`: a `BlobStore`, or a path to a directory holding an index layout or to a pack
    file (`store_at`).

    - `prefix`: key prefix in front of `idx/` (several indexes in one bucket);
    - `gen` / `rev`: read a specific generation / revision (default: `idx/current.json`); with both, the index is
      pinned and never refreshes;
    - `cache`: a `MemoryCache` / `DiskCache` in front of the store (default: a 256 MB `MemoryCache` for remote
      stores, none for local ones; `True` for the default cache, `False` for none);
    - `refresh_interval`: seconds after which a query re-reads `current.json` first (0 = only `refresh()`);
    - `delta_cache_bytes`: delta segments kept in memory across queries;
    - `lex_transient_bytes`: transient lexical bytes (buckets, posting lists, texts) each segment reader may hold;
    - `io_workers`: threads for reads (shared by concurrent queries; each query keeps at most `inflight` in flight);
    - `job_workers`: threads for `query_many` and the lexical half of a hybrid search;
    - `miss_policy`: what a slab-prefix cache miss reads: "whole", "range" or "range+warm" (default: the cache's,
      "range+warm" for `MemoryCache` / `DiskCache`); `warm_concurrency`: background whole-object fetches at once;
    - `warmup`: open connections to a remote store while opening (True = the store's `inflight`, an int = that many,
      False = none; default on for remote stores);
    - `cold_policy`: `{"nprobe", "rerank", "threshold"}` applied to queries whose probed slabs are mostly not cached
      (off by default);
    - `prefetch_bytes`: slab prefixes / delta and lexical segments a revision switch prefetches into the cache
      (0 = none; without a cache nothing is prefetched);
    - `routing`: the routing table to load: "f32" (default, `fine.f32`), "f16" / "i8" (the compact copies, half and a
      quarter of the bytes, decoded to f32 on load) or "auto" (the smallest the revision has); a revision without the
      table falls back to f32. It only picks which cells to probe: slabs are scored with their own f32 means;
    - `cold_routing`: "tree" makes a cold open wait only for the centroid tree and the PQ codebook; until the full
      routing table has loaded (in the background), queries rank the cells of the tree's best `cold_beam` groups,
      range-reading just those groups' means from the tree-grouped table (needs `manifest.routing.grouped`; else the
      open loads the full table as usual). `cold_beam` defaults to `manifest.defaults.beam`, else 16;
    - `base_pack`: (default True) a cold open first GETs the revision's base pack (`idx/{gen}/base.{rev}.threadpack`,
      `base.cold.{rev}` with `cold_routing="tree"`), every object the open reads in one object, in parallel with the
      manifest; from a `PackedBlobStore` it reads the pack's recorded base range. Without a pack, the open starts
      every read as soon as the manifest is in. False: the reads one after another, as before;
    - `warm_pack`: key of a warm pack (`meta.kind: "warm"`, see warm.py): the scan prefixes of the most-probed slabs in
      one object. `open` starts ONE GET of it on a background thread and does not wait for it; once it is in, its
      prefixes (those of slabs the open revision reads) are served from memory, so a query probing those cells skips
      their prefix reads (phase-2 reads of those slabs still go to the store). They go into the in-process cache when
      it holds prefixes (`MemoryCache`: a prefix hit of a fill read then warms the whole slab in the background under
      the cache's miss policy, and counts as resident for `cold_policy`), else into a prefix layer in front of the
      store (`index.warm_layer`). Read from `store` (with `prefix`, around an in-process cache), or from the inner
      store of a `PackedBlobStore`. `index.warm_ready` (a Future) resolves once it is seeded; `index.warm_stats` says
      how it went. Measured: no gain on the dbpedia workload (docs/cold-start.md, "Warm packs"); opt-in;
    - `embed`: how the index embeds texts when the generation names its model (`manifest.embedding`,
      `create_generation(embedding=...)`): a function `(texts, kind) -> vectors` (used for any provider), or
      credentials for the provider: `{"account_id", "api_token"}` for Workers AI (its REST API), `{"api_key"}` for
      an OpenAI-compatible endpoint. Without it, `search` needs a `vector` and `upsert` needs `vectors` or `embed`;
    - `on_trace`: called with one trace envelope per operation (open, query, search, lexical_search, get, list_keys,
      upsert, delete; docs/observability.md), `trace_sample` of them (default 1.0). It runs on the calling thread
      and must not block; one that raises is ignored.
    """
    return ThreadIndex.open(store, prefix=prefix, gen=gen, rev=rev, cache=cache, refresh_interval=refresh_interval,
                            delta_cache_bytes=delta_cache_bytes, lex_transient_bytes=lex_transient_bytes,
                            io_workers=io_workers, job_workers=job_workers, miss_policy=miss_policy,
                            warm_concurrency=warm_concurrency, warmup=warmup, cold_policy=cold_policy,
                            prefetch_bytes=prefetch_bytes, routing=routing, cold_routing=cold_routing,
                            cold_beam=cold_beam, base_pack=base_pack, warm_pack=warm_pack, embed=embed,
                            on_trace=on_trace, trace_sample=trace_sample)


def _camel(d: Mapping[str, Any]) -> dict[str, Any]:
    """snake_case keys as camelCase (a write result's fields under the envelope's names)."""
    return {re.sub(r"_([a-z])", lambda m: m.group(1).upper(), k): v for k, v in d.items()}


def _with_base_span(t: dict[str, Any], base: Mapping[str, Any]) -> dict[str, Any]:
    """A query envelope with the routing-table load that preceded it (`timeline["base"]`) as its first span."""
    children = [{"name": "fetch", "start": 0, "ms": base["fetch"]},
                {"name": "build", "start": base["fetch"], "ms": base["build"]}]
    f = base["files"]
    return {**t, "at": t["at"] - int(base["ms"]), "ms": round(t["ms"] + base["ms"], 3), "io": add_io(t["io"], io_of(base)),
            "spans": [phase_span("base", 0, base, children), *shift_spans(t["spans"], base["ms"])],
            "counters": {**t["counters"], "baseBytes": f["coarse"] + f["fine"] + f["pq"]}}


def _open_envelope(st: Mapping[str, Any], at: float, starts: Mapping[str, float], rev: RevState) -> dict[str, Any]:
    """The open's envelope: its `open_stats` steps as spans, started at the given offsets (ms from the open's start)."""
    spans = [phase_span("current", starts["current"], st["current"]),
             phase_span("prefetch", starts["prefetch"], st["prefetch"]),
             phase_span("manifest", starts["revision"], st["manifest"]),
             phase_span("slabs", starts["revision"] + st["manifest"]["ms"], st["slabs"])]
    b = st.get("base")
    if b:
        spans.append(phase_span("base", starts["base"], b, [{"name": "fetch", "start": round(starts["base"], 3),
                                                             "ms": b["fetch"]},
                                                            {"name": "build",
                                                             "start": round(starts["base"] + b["fetch"], 3),
                                                             "ms": b["build"]}]))
    io = zero_io()
    for s in spans:
        io = add_io(io, s["io"])
    # A PackedBlobStore was opened before `open_index` (its footer and directory): a span without a start.
    if st.get("pack"):
        spans.insert(0, phase_span("pack", None, st["pack"]))
    return envelope("open", 0, at, ms=st["total"],
                    attrs={"gen": rev.gen, "rev": rev.rev, "format": rev.format, "prefetch": st["prefetch"]["source"],
                           "base": bool(b)},
                    io=io, spans=spans,
                    counters={"wasmInitMs": 0, "slabs": len(rev.slabs or []), "deltas": len(rev.deltas),
                              "segments": len(rev.segments)})
