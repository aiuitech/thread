"""A creation that stops before its end: the next creator with the same options finishes it (the TypeScript SDK's
test/create.test.ts)."""

from __future__ import annotations

import pytest

from thread_sdk import MemoryBlobStore, ThreadError, create_generation, create_lexical_generation, keys, open_index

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
