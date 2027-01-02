"""Edges: the answers and the segment bytes of the TypeScript SDK on the shared fixture
(`sdk/ts/test/fixtures/read/edges`), and the writes that are refused."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from thread_sdk import Edge, FileBlobStore, MemoryBlobStore, ThreadError, create_lexical_generation, open_index

ROOT = Path(__file__).resolve().parents[2] / "ts" / "test" / "fixtures" / "read"


def answer(ix, req):
    keys, kind = req["keys"] if "keys" in req else None, req["kind"]
    if kind == "neighbors":
        after = (req["after"]["type"], req["after"]["key"]) if "after" in req else None
        r = ix.neighbors(keys, direction=req.get("direction", "out"), types=req.get("types"), limit=req.get("limit", 100),
                         after=after)
        return [{"edges": [list(e) for e in r[k].edges], "more": r[k].more, "next": list(r[k].next) if r[k].next else None}
                for k in keys]
    if kind == "edgeCounts":
        r = ix.edge_counts(keys, exact=req.get("exact", False))
        return [{"out": r[k].out, "in": r[k].in_, "exact": r[k].exact} for k in keys]
    if kind == "traverse":
        r = ix.traverse(keys, direction=req.get("direction", "out"), types=req.get("types"), steps=req.get("steps", 1),
                        limit=req.get("limit", 100), max_frontier=req.get("maxFrontier", 1000),
                        max_degree=req.get("maxDegree", 1000))
        return {"nodes": [[n.key, n.step, n.paths, n.via_key, n.via_type, n.via_direction] for n in r.nodes],
                "stopped": [list(s) for s in r.stopped], "steps": [list(s.values()) for s in r.steps]}
    if kind == "get":
        r = ix.get(keys, text=req["text"])
        return [[k, r[k].id, r[k].meta, r[k].text, r[k].attrs] if k in r else None for k in keys]
    return None


def test_the_answers_are_those_of_the_typescript_sdk():
    fx = json.loads((ROOT / "edges.json").read_text())
    store = FileBlobStore(str(ROOT / "edges"))
    checked = 0
    for rev, cases in [(fx["rev"], fx["cases"]), *((p["rev"], p["cases"]) for p in fx["pinned"])]:
        with open_index(store, gen=fx["gen"], rev=rev) as ix:
            for c in cases:
                got = answer(ix, c["req"])
                if got is not None:
                    assert got == c["want"], (rev, c["req"])
                    checked += 1
    assert checked == 20


WORDS = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet", "kilo", "lima",
         "deploy", "deployments", "failed", "budget", "review", "galaxy"]


def test_the_segments_have_the_bytes_of_the_typescript_sdk():
    store = MemoryBlobStore()
    create_lexical_generation(store, "ed", {"text": True, "bucketKeys": 4})

    def k(i: int) -> str:
        return f"n/\uff3a{i}" if i % 7 == 3 else f"n/\U0001f600{i}" if i % 7 == 5 else f"n/{i}.md"

    def text(i: int) -> str:
        return f"{WORDS[i % 18]} {WORDS[i * 7 % 18]} {WORDS[(i * 5 + 3) % 18]} item{i % 23} {'budget' if i % 3 else 'review'}"

    def of(i: int) -> list:
        out: list = [Edge("cites", k((i * 7 + 1) % 60), f"line {i % 4}" if i % 3 else None), ("part-of", "hub")]
        if i % 2:
            out += [{"type": "cites", "target": k(i * 3 % 60)}, ("same-as", f"https://example.com/{i % 5}", None)]
        return out

    with open_index(store) as ix:
        for r in (range(30), range(30, 60)):
            ix.upsert(keys=[k(i) for i in r], texts=[text(i) for i in r], edges=[None if i % 10 == 9 else of(i) for i in r])
        ix.upsert(keys=[k(4), k(5), k(6)], edges=[[("cites", k(50), "new")], [], of(6)], scope="edges")
        ix.upsert(keys=[k(7), k(8)], texts=["seven again", "eight again"], scope="lexical")
        ix.upsert(keys=[k(11)], texts=["eleven has none"])
        ix.upsert(keys=[k(12)], edges=[[]], scope="edges")
        ix.delete_keys([k(20), k(33)])
        ix.compact_segments(max_input_bytes=4000)
        ix.compact_segments()
        ix.upsert(keys=[k(0), k(1)], edges=[[("cites", "hub")], of(2)], scope="edges")
        want = {str(p.relative_to(ROOT / "edges")): p.read_bytes() for p in (ROOT / "edges").rglob("*") if p.is_file()}
        objects = [key for key in want if key.endswith((".thread", ".u32"))]
        assert len(objects) > 10
        for key in objects:
            assert bytes(store.get(key) or b"") == want[key], key
        theirs = json.loads(want["idx/ed/manifest.10.json"])
        for f in ("segments", "tombstones", "features", "nextId", "nextSeq"):
            assert ix.manifest[f] == theirs[f], f
        assert ix.traverse([k(0)]).trace["op"] == "traverse"


def test_bad_edges_are_refused_before_a_write():
    store = MemoryBlobStore()
    create_lexical_generation(store, "bad")
    with open_index(store) as ix:
        ix.upsert(keys=["a"], texts=["x"])
        rev = ix.rev
        e = [("cites", "b")]
        for why, kw in [
            ("need keys", dict(ids=[1], texts=["x"], edges=[e])),
            ("0 lists of edges for 1", dict(keys=["a"], edges=[])),
            ("target is not a non-empty", dict(keys=["a"], edges=[[("cites", "")]])),
            ("longer than 128 bytes", dict(keys=["a"], edges=[[("é" * 65, "b")]])),
            ("longer than 1024 bytes", dict(keys=["a"], edges=[[("cites", "b", "m" * 1025)]])),
            ("twice", dict(keys=["a"], edges=[[("cites", "b"), ("cites", "b", "again")]])),
            ("at most 4096", dict(keys=["a"], edges=[[("cites", f"t{i}") for i in range(4097)]])),
            ("is not", dict(keys=["a"], edges=[[("cites",)]])),
            ("chunk", dict(keys=["a"], texts=["x y"], edges=[e], chunk=True)),
            ("leaves the edges alone", dict(keys=["a"], texts=["x"], edges=[e], scope="lexical")),
            ("changes only the edges", dict(keys=["a"], texts=["x"], edges=[e], scope="edges")),
            ("needs keys and edges", dict(keys=["a"], scope="edges")),
            ('unknown keys "new"', dict(keys=["a", "new"], edges=[e, None], scope="edges")),
        ]:
            with pytest.raises(ThreadError, match=why):
                ix.upsert(**kw)
        assert ix.rev == rev
        assert ix.neighbors(["a"])["a"].edges == []
        with pytest.raises(ThreadError, match="one key"):
            ix.neighbors(["a", "b"], after=("t", "k"))
        with pytest.raises(ThreadError, match="steps"):
            ix.traverse(["a"], steps=9)


def test_several_indexes_are_walked_as_one_graph():
    def index(docs: dict):
        store = MemoryBlobStore()
        create_lexical_generation(store, "g")
        ix = open_index(store)
        ix.upsert(keys=list(docs), edges=[[("cites", t) for t in ts] for ts in docs.values()])
        return ix

    left = {"a": ["b", "x"], "c": ["x", "d"]}
    right = {"b": ["c", "x"], "d": ["a", "e"]}
    both, one, two = index({**left, **right}), index(left), index(right)
    for direction in ("out", "in", "both"):
        want = both.traverse(["a"], direction=direction, steps=3)
        assert len(want.nodes) >= 3
        got = one.traverse(["a"], direction=direction, steps=3, others=[two, one, two])
        assert sorted((n.step, n.key, n.paths) for n in got.nodes) == sorted((n.step, n.key, n.paths) for n in want.nodes)
        assert got.steps == want.steps
    two.close()
    with pytest.raises(ThreadError, match="closed"):
        one.traverse(["a"], others=[two])


def test_a_key_with_edges_keeps_its_id():
    store = MemoryBlobStore()
    create_lexical_generation(store, "g")
    with open_index(store) as ix:
        ix.upsert([7], keys=["a"], texts=["one"], edges=[[("cites", "b")]])
        with pytest.raises(ThreadError, match='"a" names id 7'):
            ix.upsert([8], keys=["a"], texts=["one"])
        with pytest.raises(ThreadError, match='"c" names no document'):
            ix.upsert([7], keys=["c"], texts=["one"], scope="lexical")
        ix.upsert([7], keys=["a"], texts=["again"], scope="lexical")
        assert len(ix.neighbors(["a"])["a"].edges) == 1
        ix.delete_keys(["a"])
        ix.upsert([8], keys=["a"], texts=["one"])
        assert ix.neighbors(["a"])["a"].edges == []
