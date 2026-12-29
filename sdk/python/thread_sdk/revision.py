"""Resolving and loading a revision from a store: `idx/current.json` (or a generation's head) to (gen, rev), then
the manifest, slabs table and tombstone sets that revision reads; and `snapshot_keys`, the objects it reads. No
native code here, so the pack writer and other tools can use it without an index."""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Any, Iterator

from .query import RevState
from .store import BlobStore, BlobTrace, phase_stat
from .wire import (
    BytesLike,
    ThreadError,
    build_tomb_state,
    choose_routing,
    grouped_table_of,
    has_dense,
    keys,
    manifest_files,
    manifest_rev_of_key,
    parse_current_full,
    parse_manifest,
    parse_slabs_table,
    routing_tables_of,
    slab_rev_of,
    u32_array,
)

__all__ = ["head_revision", "resolve_target", "load_rev_state", "snapshot_keys", "base_keys", "base_keys_of"]


@contextmanager
def _timed(timeline: dict[str, Any] | None, name: str) -> Iterator[BlobTrace | None]:
    """Records the wall time and store work of the block as `timeline[name]` (when a timeline is given)."""
    if timeline is None:
        yield None
        return
    t0 = time.perf_counter()
    trace = BlobTrace()
    try:
        yield trace
    finally:
        timeline[name] = phase_stat((time.perf_counter() - t0) * 1000, trace)


def get_required(store: BlobStore, key: str | None, trace: BlobTrace | None = None) -> BytesLike:
    assert key is not None
    b = store.get(key, trace=trace)
    if b is None:
        raise ThreadError(f"missing object {key}", 404)
    return b


def head_revision(store: BlobStore, gen: str, trace: BlobTrace | None = None) -> int:
    """The newest manifest revision of `gen` present in the store (needs `list`), else 0 (legacy `manifest.json`)."""
    if not store.supports_list:
        return 0
    prefix = f"idx/{gen}/manifest."
    head = -1
    listed = store.list(prefix)
    if trace is not None:
        trace.add(reads=1)  # a listing (its size is not accounted)
    for key in listed:
        r = manifest_rev_of_key(key[len(prefix):])
        if r is not None:
            head = max(head, r)
    if head < 0:
        raise ThreadError(f"no manifest for generation {gen}", 404)
    return head


def resolve_target(store: BlobStore, gen: str | None = None, rev: int | None = None,
                   timeline: dict[str, Any] | None = None, inline: dict[str, Any] | None = None) -> tuple[str, int]:
    """The (gen, rev) to read: both given; `gen` alone at its head (current.json's rev when it names that
    generation, else the newest manifest in the store); else `idx/current.json` (rev absent = 0). With `timeline`,
    records the step as `timeline["current"]` (see `load_rev_state`). With `inline` (a dict), sets
    `inline["manifest"]` to the manifest of the returned (gen, rev) when `current.json` carries a copy of it."""
    with _timed(timeline, "current") as trace:
        if gen is not None and rev is not None:
            return gen, rev
        cur = store.get(keys.current(), trace=trace)
        if cur is None:
            if gen is None:
                raise ThreadError("no published index (idx/current.json missing)", 404)
            return gen, head_revision(store, gen, trace)
        cgen, crev, manifest = parse_current_full(cur)
        if gen is None or gen == cgen:
            r = rev if rev is not None else crev
            if inline is not None and manifest is not None and r == crev:
                inline["manifest"] = manifest
            return cgen, r
        return gen, head_revision(store, gen, trace)


def load_rev_state(store: BlobStore, gen: str, rev: int, timeline: dict[str, Any] | None = None,
                   manifest: dict[str, Any] | None = None) -> RevState:
    """Loads a revision: manifest, slabs table, tombstone sets. With `timeline`, records the wall time and store work
    of each step (`phase_stat`) as `timeline["manifest"]` and `timeline["slabs"]` (the slabs table and the tombstone
    sets). `manifest`: the manifest when `idx/current.json` carried it (see `resolve_target`'s `inline`); used instead
    of a GET when it is for (gen, rev)."""
    with _timed(timeline, "manifest") as trace:
        if manifest is None or manifest.get("gen") != gen or manifest.get("rev", 0) != rev:
            mb = store.get(keys.manifest(gen, rev), trace=trace)
            if mb is None:
                raise ThreadError(f"no manifest {keys.manifest(gen, rev)}", 404)
            manifest = parse_manifest(mb, gen, rev)
    files = manifest_files(manifest)
    fmt = manifest.get("format") or 1
    cells = manifest["k1"] * manifest["k2"]
    slabs = None
    slabs_key = files.get("slabs")
    with _timed(timeline, "slabs") as trace:
        if slabs_key and has_dense(manifest):
            b = store.get(slabs_key, trace=trace)
            if b is not None:
                slabs = parse_slabs_table(b, cells, slabs_key)
            elif fmt >= 2 or manifest.get("files"):
                # v1 generations may predate slabs tables: their slabs are read whole.
                raise ThreadError(f"missing {files['slabs']}", 404)
        refs = manifest.get("tombstones") or []
        sets = [(t["rev"], u32_array(get_required(store, t["key"], trace), t["key"])) for t in refs]
        scopes = [t.get("scope") for t in refs]
    if fmt >= 2 and slabs is None and has_dense(manifest):
        raise ThreadError(f"{files['slabs']} missing for format {fmt}")
    return RevState(gen=gen, rev=rev, manifest=manifest, files=files, format=fmt, slabs=slabs,
                    deltas=list(manifest.get("deltas") or []), segments=list(manifest.get("segments") or []),
                    tomb=build_tomb_state(sets, scopes) if sets else None,
                    base_key=f"{gen}|{files['coarse']}|{files['fine']}|{files.get('pq') or '-'}")


def snapshot_keys(rev: RevState) -> list[str]:
    """Every object a revision reads, sorted: its manifest, the base files (`coarse`, `fine`, `pq`, `slabs` and any
    other file the manifest lists), one slab per cell at the revision the slabs table names, the delta segments,
    tombstone sets and lexical/docs segments. `idx/current.json` is not included: a snapshot writes its own pointer."""
    m: dict[str, Any] = rev.manifest
    out = {keys.manifest(rev.gen, rev.rev)}
    if has_dense(m):
        for name, v in rev.files.items():
            if name == "slabs" and rev.slabs is None:
                continue  # v1 generations without a slabs table
            if name in ("base", "baseCold"):
                continue  # base packs repeat objects listed here
            if isinstance(v, str) and v:
                out.add(v)
        # Compact routing tables made from the current means (fine.f16, fine.i8, the tree-grouped table).
        r = routing_tables_of(m, rev.files) or {}
        for t in (r.get("f16"), r.get("i8"), grouped_table_of(m, rev.files)):
            if isinstance(t, dict) and isinstance(t.get("key"), str):
                out.add(t["key"])
        for cell in range(m["k1"] * m["k2"]):
            out.add(keys.slab(rev.gen, cell, slab_rev_of(rev.slabs[cell]) if rev.slabs is not None else 0))
    # A centroid tree (written by the Worker's publish-rev --tree) is read by the Worker's beam routing.
    tree = m.get("tree")
    if isinstance(tree, dict) and isinstance(tree.get("key"), str):
        out.add(tree["key"])
    for d in rev.deltas:
        out.add(d["key"])
    for t in m.get("tombstones") or []:
        out.add(t["key"])
    for s in rev.segments:
        out.add(s["key"])
    return sorted(out)


def base_keys(rev: RevState, kind: str = "base", routing: str = "auto") -> list[str]:
    """The objects a cold open of `rev` reads, in the order a base pack stores them: the manifest, the slabs table,
    the tombstone sets, `coarse.f32`, the PQ codebook, the centroid tree and, for `kind="base"`, the routing table
    `routing` picks ("auto": the smallest the revision has). A cold base pack (`kind="cold"`, for
    `cold_routing="tree"`) leaves the routing table out."""
    return base_keys_of(rev.manifest, rev.gen, rev.rev, kind, routing, rev.slabs is not None)


def base_keys_of(m: dict[str, Any], gen: str, rev: int, kind: str = "base", routing: str = "auto",
                 with_slabs: bool = True) -> list[str]:
    """`base_keys` from a manifest alone (`with_slabs`: whether the revision has a slabs table, v1 ones may not)."""
    files = manifest_files(m)
    out = [keys.manifest(gen, rev)]
    slabs, pq = files.get("slabs"), files.get("pq")
    if has_dense(m) and slabs and with_slabs:
        out.append(slabs)
    for t in m.get("tombstones") or []:
        out.append(t["key"])
    if has_dense(m):
        out.append(files["coarse"])
        if pq:
            out.append(pq)
        tree = m.get("tree")
        if isinstance(tree, dict) and isinstance(tree.get("key"), str):
            out.append(tree["key"])
        if kind == "base":
            out.append(choose_routing(m, files, routing)[1])
    return list(dict.fromkeys(out))
