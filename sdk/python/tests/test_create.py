"""A creation that stops before its end: the next creator with the same options finishes it (the TypeScript SDK's
test/create.test.ts)."""

from __future__ import annotations

import pytest

from thread_sdk import (
    MemoryBlobStore,
    ThreadError,
    copy_objects,
    create_generation,
    create_lexical_generation,
    keys,
    open_index,
    snapshot_keys,
)

from helpers import build_gen, rng, unit_rows

DIM = 8
VEC = [1.0] + [0.0] * (DIM - 1)


class DyingStore(MemoryBlobStore):
    """Stops, as a process that dies, before the write after `writes`."""

    writes = 1 << 30

    def put(self, key, data, **kw):
        if self.writes <= 0:
            raise RuntimeError("died")
        self.writes -= 1
        return super().put(key, data, **kw)


def dies(store, writes, create):
    store.writes = writes
    with pytest.raises(RuntimeError, match="died"):
        create(store)
    store.writes = 1 << 30


def dense(store, **kw):
    return create_generation(store, "g", **{"dim": DIM, "lex": {"text": True}, "attrs": {"tag": {"bits": 4}}, **kw})


CASES = {
    "dense": (6, True, None, lambda s, notes=0: dense(s, notes=notes)),
    "beside": (5, True, "g", lambda s, notes=0: dense(s, set_current=False)),
    "lexical": (2, False, None, lambda s, notes=0: create_lexical_generation(s, "g", {"text": True}, notes=notes)),
}


@pytest.mark.parametrize("case", CASES)
def test_the_next_creator_finishes_from_each_write(case):
    writes, vectors, gen, create = CASES[case]
    whole = MemoryBlobStore()
    create(whole)
    assert len(whole.list("")) == writes
    for n in range(writes):
        store = DyingStore()
        dies(store, n, create)
        assert len(store.list("")) == n
        create(store, 1)
        assert store.list("") == whole.list("")
        for _ in range(2):
            with pytest.raises(ThreadError, match="already exists") as e:
                create(store, 2)
            assert e.value.status == 409
            with open_index(store, gen=gen, cache=False) as ix:
                ix.upsert(keys=["a"], texts=["hello"], **({"vectors": [VEC]} if vectors else {}))
                assert len(ix.search(text="hello").hits) == 1
                if vectors:
                    assert len(ix.query(VEC, top_k=1).hits) == 1


def test_other_options_do_not_finish_it():
    store = DyingStore()
    dies(store, 3, dense)
    with pytest.raises(ThreadError, match="other options"):
        dense(store, lex={})
    store.put("idx/g/fine.f32", b"\0" * (4 * DIM))
    with pytest.raises(ThreadError, match="other means"):
        dense(store)


def test_a_slow_creator_does_not_move_the_pointer_back():
    store = MemoryBlobStore()
    put = store.put

    def slow(key, data, **kw):
        # Another creator finishes the generation, and writes to it, while this one is at its slab.
        if key == keys.slab("g", 0):
            store.put = put
            dense(store)
            with open_index(store, cache=False) as ix:
                ix.upsert(keys=["a"], texts=["hello"], vectors=[VEC])
        return put(key, data, **kw)

    store.put = slow
    dense(store)
    with open_index(store, cache=False) as ix:
        assert ix.rev == 1
        assert len(ix.query(VEC, top_k=1).hits) == 1


def creates(store, during):
    """`during` runs while the creator is at its slab, after the lock and before the pointer."""
    put = store.put

    def slow(key, data, **kw):
        if key == keys.slab("g", 0):
            store.put = put
            during()
        return put(key, data, **kw)

    store.put = slow
    dense(store)


def write(store, **kw):
    with open_index(store, cache=False) as ix:
        ix.upsert(keys=["a"], texts=["hello"], **kw)


@pytest.mark.parametrize("before", [None, "old"])
@pytest.mark.parametrize("finished", [False, True])
def test_a_slow_creator_does_not_undo_a_switch(before, finished):
    store = MemoryBlobStore()
    if before:
        create_lexical_generation(store, before)

    def during():
        if finished:
            dense(store)
            write(store, vectors=[VEC])
        create_lexical_generation(store, "newer")

    creates(store, during)
    with open_index(store, cache=False) as ix:
        assert (ix.gen, ix.rev) == ("newer", 0)


def test_a_creator_replaces_a_live_generation_that_had_a_write_meanwhile():
    store = MemoryBlobStore()
    create_lexical_generation(store, "old", {"text": True})
    creates(store, lambda: write(store))
    with open_index(store, cache=False) as ix:
        assert (ix.gen, ix.rev) == ("g", 0)


def etags(store):
    """Every object of a store with its etag: a put changes it, also one of the same bytes."""
    return {k: store.head(k).etag for k in store.list("")}


def refused(create):
    with pytest.raises(ThreadError, match="already exists") as e:
        create()
    assert e.value.status == 409


OTHER = {"dim": 4, "attrs": None}


@pytest.mark.parametrize("live", [True, False])
@pytest.mark.parametrize("opts", [{}, OTHER])
def test_a_complete_generation_is_left_alone(live, opts):
    store = MemoryBlobStore()
    dense(store, set_current=live)
    for _ in range(2):  # as it was made, then with a write
        before = etags(store)
        refused(lambda: dense(store, **{"set_current": live, **opts}))
        assert etags(store) == before
        with open_index(store, gen="g", cache=False) as ix:
            ix.upsert(keys=["a"], texts=["hello"], vectors=[VEC])


def test_an_unfinished_generation_of_other_options_is_left_alone():
    store = DyingStore()
    dies(store, 3, dense)
    before = etags(store)
    refused(lambda: dense(store, **OTHER))
    assert etags(store) == before


def test_an_unfinished_generation_of_another_sdk_is_finished():
    whole = MemoryBlobStore()
    dense(whole)
    store = DyingStore()
    dies(store, 3, dense)
    table = keys.slabs_table("g", 0)
    store.put(table, bytes(whole.get(table)).replace(b",", b", "))
    dense(store)
    assert store.list("") == whole.list("")


def copy_of(pointer):
    """A copy of rev 2 of an index: no manifest of rev 0 or 1, but base slabs of rev 0 with documents."""
    b = build_gen("g", 2)
    copy = MemoryBlobStore()
    with open_index(b.store, cache=False) as ix:
        ix.configure_lexical(text=True)
        ix.upsert([9000], unit_rows(1, b.dim, rng(5)), texts=["hello"])
        copy_objects(b.store, copy, snapshot_keys(ix.revision))
    if pointer:
        copy.put(keys.current(), '{"gen": "g", "rev": 2}')
    assert copy.head(keys.manifest("g", 0)) is None and copy.head(keys.manifest("g", 1)) is None
    assert copy.head(keys.slab("g", 0)) is not None
    return copy, b


CREATORS = {
    "dense": lambda s, dim: create_generation(s, "g", dim=dim),
    "dense of another size": lambda s, dim: create_generation(s, "g", dim=4),
    "beside": lambda s, dim: create_generation(s, "g", dim=dim, set_current=False),
    "lexical": lambda s, dim: create_lexical_generation(s, "g", {"text": True}),
}


@pytest.mark.parametrize("pointer", [True, False])
@pytest.mark.parametrize("name", CREATORS)
def test_a_copy_of_one_later_revision_is_left_alone(name, pointer):
    copy, b = copy_of(pointer)
    before = etags(copy)
    refused(lambda: CREATORS[name](copy, b.dim))
    assert etags(copy) == before
    with open_index(copy, gen="g", cache=False) as ix:
        assert ix.rev == 2
        assert ix.query(b.vectors[: b.dim], top_k=1).hits[0].id == 0


class NoList(MemoryBlobStore):
    supports_list = False


@pytest.mark.parametrize("pointer", [True, False])
def test_a_copy_in_a_store_that_cannot_list_is_left_alone(pointer):
    listed, b = copy_of(pointer)
    copy = NoList()
    copy_objects(listed, copy, listed.list(""))
    before = etags(copy)
    for name in ("dense", "dense of another size", "beside"):
        refused(lambda: CREATORS[name](copy, b.dim))
        # With no pointer nothing says that rev 2 is there. The creator then stops at the first object of another index.
        now = etags(copy)
        assert {k: now[k] for k in before} == before
        assert not pointer or now == before


def test_objects_of_another_index_without_a_manifest_are_left_alone():
    b = build_gen("g", 2)
    store = MemoryBlobStore()
    copy_objects(b.store, store, [keys.slab("g", 0)])
    etag = store.head(keys.slab("g", 0)).etag
    refused(lambda: create_generation(store, "g", dim=b.dim))
    assert store.head(keys.slab("g", 0)).etag == etag
    assert store.head(keys.current()) is None


@pytest.mark.parametrize("other", [None, {"lex": {"text": True, "k1": 2}}])
@pytest.mark.parametrize("n", range(6))
def test_two_creators_at_the_same_time_make_one_generation(n, other):
    """The whole of a second creator before put `n` of the first one."""
    store = MemoryBlobStore()
    put, at, outcome = store.put, [0], {}

    def attempt(name, **kw):
        try:
            outcome[name] = dense(store, **kw)
        except ThreadError as e:
            assert e.status == 409
            outcome[name] = None

    def slow(key, data, **kw):
        at[0] += 1
        if at[0] == n + 1:
            store.put = put
            attempt("second", **(other or {}))
        return put(key, data, **kw)

    store.put = slow
    attempt("first")
    won = {k for k, v in outcome.items() if v is not None}
    # Before the manifest of the first one, the second one makes all of it: the name is then in use.
    assert won == ({"second"} if n == 0 else {"first"} if other else {"first", "second"})
    whole = MemoryBlobStore()
    dense(whole, **((other or {}) if won == {"second"} else {}))
    assert store.list("") == whole.list("")
    for k in whole.list(""):
        if not k.endswith(".json"):
            assert bytes(store.get(k)) == bytes(whole.get(k))
    with open_index(store, cache=False) as ix:
        ix.upsert(keys=["a"], texts=["hello"], vectors=[VEC])
        assert len(ix.query(VEC, top_k=1).hits) == 1
