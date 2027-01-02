//! Edges: typed links from the documents of an index to other nodes, read from both ends (`docs/edges.md`). A node
//! is a string: the key of a document here or elsewhere, or any other name. Every segment has its own `edges` section
//! ([`crate::UpsertInput::edges`]), and an edge is hidden with the document it starts from. A read asks every segment
//! side by side and joins the answers, so the number of segments does not change a result.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use thread_core::edges::{self as core, Direction, Edges, StepStats, Traversal};
use thread_core::source::{Prefetched, SourceError, SubSource};
use thread_core::tomb::Tombstones;

use crate::error::{Error, Result};
use crate::join::try_join_all;
use crate::lex::{LexIndex, LexIo, LexSegment};
use crate::store::BoxFuture;

/// The most edges of one document.
pub const MAX_EDGES: usize = 4096;
/// The most edges of one upsert.
pub const MAX_UPSERT_EDGES: usize = 100_000;
pub const MAX_EDGE_KIND_BYTES: usize = core::MAX_KIND_LEN;
pub const MAX_EDGE_META_BYTES: usize = core::MAX_META_LEN;
/// The most keys of one read.
pub const MAX_EDGE_KEYS: usize = 10_000;
/// The most steps of a traversal.
pub const MAX_TRAVERSE_STEPS: u32 = 8;
/// The most edges a key, nodes a step and nodes that a step starts from.
const MAX_LIMIT: usize = 10_000;
const MAX_DEGREE: u32 = 100_000;

/// An edge of a document, as it is written. Unique by (document, kind, target).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Edge {
    /// What the edge says (`cites`, `part-of`): a small vocabulary. It is `type` in the other SDKs and in JSON.
    pub kind: String,
    /// The node it points to: the key of a document of this index or of another one, or any other string.
    pub target: String,
    /// A short string that comes back with the edge.
    pub meta: Option<String>,
}

#[derive(Clone, Debug)]
pub struct NeighborsOptions {
    /// `Out` (the default): the edges that start at a key. `In`: those that point to it.
    pub direction: Direction,
    /// Only edges of these kinds (`None`: every kind).
    pub kinds: Option<Vec<String>>,
    /// The most edges for each key (default 100, at most 10,000).
    pub limit: usize,
    /// With one key: only edges after this (kind, key), the `next` of the page before.
    pub after: Option<(String, String)>,
}

impl Default for NeighborsOptions {
    fn default() -> Self {
        NeighborsOptions {
            direction: Direction::Out,
            kinds: None,
            limit: 100,
            after: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Neighbor {
    pub kind: String,
    /// The node at the other end of the edge.
    pub key: String,
    pub meta: Option<String>,
}

/// A page of the edges of one node, by kind and then by key.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NeighborPage {
    pub edges: Vec<Neighbor>,
    /// Whether more edges may follow: continue with `after: next`.
    pub more: bool,
    pub next: Option<(String, String)>,
}

/// The number of edges of a node by kind.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EdgeCounts {
    pub outgoing: BTreeMap<String, u64>,
    pub incoming: BTreeMap<String, u64>,
    /// Whether `incoming` is exact. Else it can hold the edges of documents that were replaced or deleted since the
    /// last compaction. `outgoing` always is.
    pub exact: bool,
}

impl Default for EdgeCounts {
    fn default() -> Self {
        EdgeCounts {
            outgoing: BTreeMap::new(),
            incoming: BTreeMap::new(),
            exact: true,
        }
    }
}

/// Which edges a traversal follows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EdgeDirections {
    #[default]
    Out,
    In,
    Both,
}

#[derive(Clone, Debug)]
pub struct TraverseOptions {
    pub direction: EdgeDirections,
    /// Only edges of these kinds (`None`: every kind).
    pub kinds: Option<Vec<String>>,
    /// Steps from the start keys (default 1, at most 8).
    pub steps: u32,
    /// The most nodes returned for each step (default 100, at most 10,000): those that most edges lead to.
    pub limit: usize,
    /// The most nodes that a step starts from (default 1,000, at most 10,000): those that most edges lead to.
    pub max_frontier: usize,
    /// A node with more edges than this (default 1,000, at most 100,000) is returned but not followed.
    pub max_degree: u32,
}

impl Default for TraverseOptions {
    fn default() -> Self {
        let d = core::TraverseOptions::default();
        TraverseOptions {
            direction: EdgeDirections::Out,
            kinds: None,
            steps: d.steps,
            limit: d.limit,
            max_frontier: d.max_frontier,
            max_degree: d.max_degree,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraversedNode {
    pub key: String,
    /// The step that first reached it, from 1.
    pub step: u32,
    /// How many edges lead to it from the nodes that this step started from.
    pub paths: u32,
    /// One of those edges: the node it was reached from, its kind and the direction in which it was followed.
    pub from: String,
    pub kind: String,
    pub direction: Direction,
}

/// A node that was not followed because it has more than `max_degree` edges.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoppedNode {
    pub key: String,
    pub edges: u32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TraverseResult {
    /// By step; within a step, the nodes that most edges lead to come first. Never a start key.
    pub nodes: Vec<TraversedNode>,
    pub stopped: Vec<StoppedNode>,
    pub steps: Vec<StepStats>,
    pub io: LexIo,
}

fn bounded(v: usize, max: usize, name: &str) -> Result<()> {
    if v < 1 || v > max {
        return Err(Error::invalid(format!("{name} must be from 1 to {max}")));
    }
    Ok(())
}

/// Each key once, in the order given.
fn unique(keys: &[String]) -> Result<Vec<&str>> {
    let mut seen = HashSet::new();
    let out: Vec<&str> = (keys.iter().map(String::as_str))
        .filter(|k| seen.insert(*k))
        .collect();
    if out.len() > MAX_EDGE_KEYS {
        return Err(Error::invalid(format!("at most {MAX_EDGE_KEYS} keys")));
    }
    Ok(out)
}

/// A segment with edges, and the documents whose edges are hidden in it.
type EdgeSegment = (Arc<LexSegment>, Option<Arc<Tombstones>>);

/// Asks every segment side by side. `keep`: see [`LexSegment::edges`].
async fn ask<T: Send>(
    segs: &[EdgeSegment],
    io: &mut LexIo,
    keep: bool,
    f: impl for<'a> Fn(&Edges<SubSource<'a, Prefetched>>, usize) -> std::result::Result<T, SourceError>
        + Sync,
) -> Result<Vec<T>> {
    let f = &f;
    let reads: Vec<BoxFuture<'_, Result<(T, LexIo)>>> = segs
        .iter()
        .enumerate()
        .map(|(i, (seg, _))| {
            Box::pin(async move {
                let mut sio = LexIo::default();
                let v = seg.edges(&mut sio, keep, |e| f(e, i)).await?;
                Ok((v, sio))
            }) as BoxFuture<'_, _>
        })
        .collect();
    let mut out = Vec::with_capacity(segs.len());
    for (v, sio) in try_join_all(reads).await? {
        io.add(sio);
        out.push(v);
    }
    Ok(out)
}

fn filter_of(kinds: &Option<Vec<String>>) -> Option<Vec<&str>> {
    kinds
        .as_ref()
        .map(|k| k.iter().map(String::as_str).collect())
}

pub(crate) async fn neighbors(
    lex: &LexIndex,
    keys: &[String],
    opts: &NeighborsOptions,
) -> Result<(HashMap<String, NeighborPage>, LexIo)> {
    let keys = unique(keys)?;
    bounded(opts.limit, MAX_LIMIT, "limit")?;
    if opts.after.is_some() && keys.len() != 1 {
        return Err(Error::invalid("after continues the edges of one key"));
    }
    let mut io = LexIo::default();
    let segs = lex.edge_segments();
    let kinds = filter_of(&opts.kinds);
    let after = opts.after.as_ref().map(|(k, n)| (k.as_str(), n.as_str()));
    let mut answers = ask(&segs, &mut io, false, |e, i| {
        e.neighbors(
            &keys,
            opts.direction,
            kinds.as_deref(),
            after,
            opts.limit,
            segs[i].1.as_deref(),
        )
    })
    .await?;
    let mut out = HashMap::with_capacity(keys.len());
    for (i, key) in keys.iter().enumerate() {
        let mut edges = Vec::new();
        // A segment's page that stops early bounds what is known: the joined page stops at the first such end.
        let mut end: Option<(String, String)> = None;
        for a in &mut answers {
            let p = std::mem::take(&mut a[i]);
            if let (true, Some(last)) = (p.more, p.edges.last()) {
                let last = (last.kind.clone(), last.name.clone());
                if end.as_ref().is_none_or(|e| last < *e) {
                    end = Some(last);
                }
            }
            edges.extend(p.edges.into_iter().map(|e| Neighbor {
                kind: e.kind,
                key: e.name,
                meta: (!e.meta.is_empty()).then_some(e.meta),
            }));
        }
        // By UTF-8 bytes, the order of the sections.
        edges.sort_by(|a, b| (&a.kind, &a.key).cmp(&(&b.kind, &b.key)));
        if let Some((kind, name)) = &end {
            edges.retain(|e| (&e.kind, &e.key) <= (kind, name));
        }
        let more = end.is_some() || edges.len() > opts.limit;
        edges.truncate(opts.limit);
        let next = (edges.last().filter(|_| more)).map(|e| (e.kind.clone(), e.key.clone()));
        out.insert(key.to_string(), NeighborPage { edges, more, next });
    }
    Ok((out, io))
}

pub(crate) async fn edge_counts(
    lex: &LexIndex,
    keys: &[String],
    exact: bool,
) -> Result<(HashMap<String, EdgeCounts>, LexIo)> {
    let keys = unique(keys)?;
    let mut io = LexIo::default();
    let segs = lex.edge_segments();
    let answers = ask(&segs, &mut io, false, |e, i| {
        e.counts(&keys, segs[i].1.as_deref(), exact)
    })
    .await?;
    let mut out: HashMap<String, EdgeCounts> = HashMap::with_capacity(keys.len());
    for key in &keys {
        out.insert(key.to_string(), EdgeCounts::default());
    }
    for a in answers {
        for (key, c) in keys.iter().zip(a) {
            let Some(c) = c else { continue };
            let sum = out.get_mut(*key).expect("every key");
            sum.exact &= c.exact;
            for (kind, n) in c.out {
                *sum.outgoing.entry(kind).or_default() += u64::from(n);
            }
            for (kind, n) in c.inn {
                *sum.incoming.entry(kind).or_default() += u64::from(n);
            }
        }
    }
    Ok((out, io))
}

pub(crate) async fn traverse(
    indexes: &[Arc<LexIndex>],
    keys: &[String],
    opts: &TraverseOptions,
) -> Result<TraverseResult> {
    let keys = unique(keys)?;
    bounded(opts.steps as usize, MAX_TRAVERSE_STEPS as usize, "steps")?;
    bounded(opts.limit, MAX_LIMIT, "limit")?;
    bounded(opts.max_frontier, MAX_LIMIT, "max_frontier")?;
    bounded(opts.max_degree as usize, MAX_DEGREE as usize, "max_degree")?;
    let segs: Vec<EdgeSegment> = indexes.iter().flat_map(|l| l.edge_segments()).collect();
    if keys.is_empty() || segs.is_empty() {
        return Ok(TraverseResult::default());
    }
    let directions: &[Direction] = match opts.direction {
        EdgeDirections::Out => &[Direction::Out],
        EdgeDirections::In => &[Direction::In],
        EdgeDirections::Both => &[Direction::Out, Direction::In],
    };
    let kinds = filter_of(&opts.kinds);
    let mut io = LexIo::default();
    let mut walk = Traversal::new(
        &keys,
        core::TraverseOptions {
            steps: opts.steps,
            limit: opts.limit,
            max_frontier: opts.max_frontier,
            max_degree: opts.max_degree,
        },
    );
    loop {
        let frontier = walk.frontier().to_vec();
        let names: Vec<&str> = frontier.iter().map(String::as_str).collect();
        for s in ask(&segs, &mut io, true, |e, i| {
            let hidden = segs[i].1.as_deref();
            e.starts(
                &names,
                directions,
                kinds.as_deref(),
                hidden,
                opts.max_degree,
            )
        })
        .await?
        {
            walk.add_starts(&s);
        }
        let follow = walk.follow();
        let names: Vec<&str> = follow.iter().map(String::as_str).collect();
        let reached = ask(&segs, &mut io, true, |e, i| {
            let hidden = segs[i].1.as_deref();
            e.reach(&names, directions, kinds.as_deref(), hidden)
        })
        .await?;
        for (i, r) in reached.iter().enumerate() {
            walk.absorb(i, r);
        }
        walk.close_step();
        let wanted: Vec<Vec<u32>> = (0..segs.len()).map(|i| walk.wanted(i)).collect();
        // The last question of a step: each segment goes back to its budget.
        let named = ask(&segs, &mut io, false, |e, i| e.names(&wanted[i])).await?;
        for (i, names) in named.into_iter().enumerate() {
            walk.set_names(i, names);
        }
        if !walk.next_step() {
            break;
        }
    }
    let r = walk.finish();
    Ok(TraverseResult {
        nodes: (r.nodes.into_iter())
            .map(|n| TraversedNode {
                key: n.name,
                step: n.step,
                paths: n.paths,
                from: n.from,
                kind: n.kind,
                direction: n.direction,
            })
            .collect(),
        stopped: (r.stopped.into_iter())
            .map(|(key, edges)| StoppedNode { key, edges })
            .collect(),
        steps: r.steps,
        io,
    })
}
