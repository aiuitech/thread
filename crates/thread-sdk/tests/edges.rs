//! Edges through the Rust SDK: what a write keeps, what it refuses, and what a compaction leaves. The answers and the
//! bytes that it shares with the other SDKs are in `parity.rs` and `write_parity.rs`.

use std::sync::Arc;

use thread_sdk::{
    block_on, create_lexical_generation, CreateLexicalOptions, Direction, Edge, EdgeDirections,
    Index, MemoryBlobStore, NeighborsOptions, OpenOptions, TraverseOptions, UpsertInput,
    UpsertScope, Writer, WriterOptions,
};

fn edge(kind: &str, target: &str) -> Edge {
    Edge {
        kind: kind.into(),
        target: target.into(),
        meta: None,
    }
}

fn keyed(keys: &[&str]) -> UpsertInput {
    UpsertInput {
        keys: Some(keys.iter().map(|k| k.to_string()).collect()),
        ..UpsertInput::default()
    }
}

fn setup() -> (Arc<MemoryBlobStore>, Writer) {
    let store = Arc::new(MemoryBlobStore::new());
    let opts = WriterOptions::default();
    let lex = CreateLexicalOptions {
        gen: "g".into(),
        ..CreateLexicalOptions::default()
    };
    block_on(create_lexical_generation(store.as_ref(), &lex, &opts)).unwrap();
    let w = Writer::new(store.clone(), "g", opts);
    (store, w)
}

fn open(store: &Arc<MemoryBlobStore>) -> Index {
    block_on(Index::open(store.clone(), OpenOptions::default())).unwrap()
}

fn linked(ix: &Index, key: &str, direction: Direction) -> Vec<(String, String)> {
    let opts = NeighborsOptions {
        direction,
        ..NeighborsOptions::default()
    };
    let pages = block_on(ix.neighbors(&[key.to_string()], &opts)).unwrap();
    let edges = pages.into_values().next().unwrap().edges;
    edges.into_iter().map(|e| (e.kind, e.key)).collect()
}

fn pairs(want: &[(&str, &str)]) -> Vec<(String, String)> {
    want.iter()
        .map(|(a, b)| (a.to_string(), b.to_string()))
        .collect()
}

#[test]
fn each_scope_changes_its_own_side() {
    let (store, w) = setup();
    w.track_live_count(None);
    let up = |input: UpsertInput| block_on(w.upsert(input)).unwrap();
    up(UpsertInput {
        texts: Some(vec![Some("one".into()), Some("two".into())]),
        edges: Some(vec![
            vec![edge("cites", "b"), edge("cites", "x")],
            vec![edge("cites", "x")],
        ]),
        ..keyed(&["a", "b"])
    });
    assert_eq!(
        linked(&open(&store), "x", Direction::In),
        pairs(&[("cites", "a"), ("cites", "b")])
    );

    // The text alone: the edges stay. The edges alone: the text stays, and so does the count of documents.
    up(UpsertInput {
        texts: Some(vec![Some("uno".into())]),
        scope: UpsertScope::Lexical,
        ..keyed(&["a"])
    });
    assert_eq!(
        linked(&open(&store), "a", Direction::Out),
        pairs(&[("cites", "b"), ("cites", "x")])
    );
    let r = up(UpsertInput {
        edges: Some(vec![vec![edge("part-of", "y")]]),
        scope: UpsertScope::Edges,
        ..keyed(&["a"])
    });
    assert_eq!(r.live_count, Some(2));
    let check = |ix: &Index| {
        assert_eq!(linked(ix, "a", Direction::Out), pairs(&[("part-of", "y")]));
        assert_eq!(linked(ix, "x", Direction::In), pairs(&[("cites", "b")]));
        assert_eq!(
            block_on(ix.lexical_search("uno", 5, &Default::default()))
                .unwrap()
                .hits
                .len(),
            1
        );
    };
    check(&open(&store));
    block_on(w.compact_segments(None)).unwrap();
    check(&open(&store));

    // A whole document without edges has none; a delete takes the edges out of it, not those into it.
    up(UpsertInput {
        texts: Some(vec![Some("one".into())]),
        ..keyed(&["a"])
    });
    assert!(linked(&open(&store), "a", Direction::Out).is_empty());
    up(UpsertInput {
        edges: Some(vec![vec![edge("cites", "b")]]),
        scope: UpsertScope::Edges,
        ..keyed(&["a"])
    });
    block_on(w.delete_keys(&["b".into()])).unwrap();
    let ix = open(&store);
    assert!(linked(&ix, "x", Direction::In).is_empty());
    assert_eq!(linked(&ix, "b", Direction::In), pairs(&[("cites", "a")]));
    let walk = TraverseOptions {
        direction: EdgeDirections::Both,
        steps: 2,
        ..TraverseOptions::default()
    };
    let r = block_on(ix.traverse(&["b".into()], &walk)).unwrap();
    let found: Vec<_> = r.nodes.iter().map(|n| (n.key.as_str(), n.step)).collect();
    assert_eq!(found, [("a", 1)]);
}

#[test]
fn bad_edges_are_refused_before_a_write() {
    let (store, w) = setup();
    block_on(w.upsert(UpsertInput {
        texts: Some(vec![Some("one".into())]),
        ..keyed(&["a"])
    }))
    .unwrap();
    let rev = open(&store).rev();
    let one = || Some(vec![vec![edge("cites", "b")]]);
    let with = |edges: Vec<Edge>| UpsertInput {
        edges: Some(vec![edges]),
        ..keyed(&["a"])
    };
    let long = Edge {
        meta: Some("m".repeat(1025)),
        ..edge("cites", "b")
    };
    let cases: Vec<(&str, UpsertInput)> = vec![
        (
            "edges need keys",
            UpsertInput {
                ids: Some(vec![1]),
                texts: Some(vec![Some("x".into())]),
                edges: one(),
                ..UpsertInput::default()
            },
        ),
        (
            "for 1 documents",
            UpsertInput {
                edges: Some(vec![]),
                ..keyed(&["a"])
            },
        ),
        ("target", with(vec![edge("cites", "")])),
        ("128 bytes", with(vec![edge(&"é".repeat(65), "b")])),
        ("1024 bytes", with(vec![long])),
        ("twice", with(vec![edge("cites", "b"), edge("cites", "b")])),
        (
            "at most 4096",
            with((0..4097).map(|i| edge("cites", &format!("t{i}"))).collect()),
        ),
        (
            "leaves the edges alone",
            UpsertInput {
                texts: Some(vec![Some("x".into())]),
                edges: one(),
                scope: UpsertScope::Lexical,
                ..keyed(&["a"])
            },
        ),
        (
            "changes only the edges",
            UpsertInput {
                texts: Some(vec![Some("x".into())]),
                edges: one(),
                scope: UpsertScope::Edges,
                ..keyed(&["a"])
            },
        ),
        (
            "needs keys and edges",
            UpsertInput {
                scope: UpsertScope::Edges,
                ..keyed(&["a"])
            },
        ),
        (
            "new",
            UpsertInput {
                edges: one(),
                scope: UpsertScope::Edges,
                ..keyed(&["new"])
            },
        ),
    ];
    for (why, input) in cases {
        let e = block_on(w.upsert(input)).expect_err(why).to_string();
        assert!(e.contains(why), "{why}: {e}");
    }
    assert_eq!(open(&store).rev(), rev);
}

#[test]
fn several_indexes_are_walked_as_one_graph() {
    let index = |docs: &[(&str, &[&str])]| {
        let (store, w) = setup();
        let keys: Vec<&str> = docs.iter().map(|d| d.0).collect();
        let edges = |d: &(&str, &[&str])| d.1.iter().map(|t| edge("cites", t)).collect();
        block_on(w.upsert(UpsertInput {
            edges: Some(docs.iter().map(edges).collect()),
            ..keyed(&keys)
        }))
        .unwrap();
        open(&store)
    };
    let left: [(&str, &[&str]); 2] = [("a", &["b", "x"]), ("c", &["x", "d"])];
    let right: [(&str, &[&str]); 2] = [("b", &["c", "x"]), ("d", &["a", "e"])];
    let (both, one, two) = (index(&[left, right].concat()), index(&left), index(&right));
    for direction in [
        EdgeDirections::Out,
        EdgeDirections::In,
        EdgeDirections::Both,
    ] {
        let opts = TraverseOptions {
            direction,
            steps: 3,
            ..TraverseOptions::default()
        };
        let want = block_on(both.traverse(&["a".into()], &opts)).unwrap();
        let got = block_on(one.traverse_with(&[&two], &["a".into()], &opts)).unwrap();
        let sorted = |r: &thread_sdk::TraverseResult| {
            let mut v: Vec<_> = (r.nodes.iter())
                .map(|n| (n.step, n.key.clone(), n.paths))
                .collect();
            v.sort();
            v
        };
        assert!(want.nodes.len() >= 3);
        assert_eq!(sorted(&got), sorted(&want));
        assert_eq!(got.steps, want.steps);
    }
}

#[test]
fn a_key_with_edges_keeps_its_id() {
    let (store, w) = setup();
    let at = |id: u32, key: &str, scope: UpsertScope| UpsertInput {
        ids: Some(vec![id]),
        texts: Some(vec![Some("one".into())]),
        scope,
        ..keyed(&[key])
    };
    let first = UpsertInput {
        edges: Some(vec![vec![edge("cites", "b")]]),
        ..at(7, "a", UpsertScope::Both)
    };
    block_on(w.upsert(first)).unwrap();
    for (input, why) in [
        (at(8, "a", UpsertScope::Both), "\"a\" names id 7"),
        (at(7, "c", UpsertScope::Lexical), "\"c\" names no document"),
    ] {
        let e = block_on(w.upsert(input)).expect_err(why).to_string();
        assert!(e.contains(why), "{e}");
    }
    block_on(w.upsert(at(7, "a", UpsertScope::Lexical))).unwrap();
    assert_eq!(linked(&open(&store), "a", Direction::Out).len(), 1);
    block_on(w.delete_keys(&["a".into()])).unwrap();
    block_on(w.upsert(at(8, "a", UpsertScope::Both))).unwrap();
    assert!(linked(&open(&store), "a", Direction::Out).is_empty());
}
