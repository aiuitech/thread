//! The walk over the edges of an index (`thread_core::edges::Traversal`). It reads nothing: the host asks every
//! segment (`SegmentReader.edges_*`) and gives the answers back.

use crate::value_err;
use pyo3::prelude::*;
use thread_core::edges::{self, Direction, Traversal, TraverseOptions};

pub(crate) fn str_refs(v: &[String]) -> Vec<&str> {
    v.iter().map(String::as_str).collect()
}

/// 1 = out, 2 = in, 3 = both.
pub(crate) fn directions_of(mask: u32) -> PyResult<&'static [Direction]> {
    match mask {
        1 => Ok(&[Direction::Out]),
        2 => Ok(&[Direction::In]),
        3 => Ok(&[Direction::Out, Direction::In]),
        _ => Err(value_err(format!(
            "directions must be 1 (out), 2 (in) or 3 (both), got {mask}"
        ))),
    }
}

/// The answer of `SegmentReader.edges_starts`, for `EdgeWalk.add_starts`.
#[pyclass(frozen, module = "thread_sdk._native")]
pub struct EdgeStarts(pub(crate) edges::Starts);

/// The answer of `SegmentReader.edges_reach`, for `EdgeWalk.absorb`.
#[pyclass(frozen, module = "thread_sdk._native")]
pub struct EdgeReached(pub(crate) edges::Reached);

/// A walk, step by step. Each step: `frontier()` to every segment's `edges_starts` and `add_starts`; `follow()` to
/// every `edges_reach` and `absorb`; `close_step()`; `wanted(i)` to `edges_names` and `set_names(i)`; then
/// `next_step()` says whether to go on.
#[pyclass(module = "thread_sdk._native")]
pub struct EdgeWalk {
    t: Option<Traversal>,
}

impl EdgeWalk {
    fn walk(&mut self) -> PyResult<&mut Traversal> {
        self.t
            .as_mut()
            .ok_or_else(|| value_err("EdgeWalk is finished"))
    }
}

/// `(nodes: [(name, step, paths, from, direction, type)], stopped: [(name, edges)], steps: [(frontier, stopped,
/// edges, reached)])` (direction 1 = out, 2 = in).
type Walked = (
    Vec<(String, u32, u32, String, u32, String)>,
    Vec<(String, u32)>,
    Vec<(u32, u32, u64, u32)>,
);

#[pymethods]
impl EdgeWalk {
    #[new]
    fn new(
        seeds: Vec<String>,
        segments: usize,
        steps: u32,
        limit: usize,
        max_frontier: usize,
        max_degree: u32,
    ) -> Self {
        let opts = TraverseOptions {
            steps,
            limit,
            max_frontier,
            max_degree,
        };
        EdgeWalk {
            t: Some(Traversal::new(&str_refs(&seeds), segments, opts)),
        }
    }
    fn hashed(&mut self) -> PyResult<bool> {
        Ok(self.walk()?.hashed())
    }
    fn frontier(&mut self) -> PyResult<Vec<String>> {
        Ok(self.walk()?.frontier().to_vec())
    }
    fn add_starts(&mut self, s: &EdgeStarts) -> PyResult<()> {
        self.walk()?.add_starts(&s.0);
        Ok(())
    }
    fn follow(&mut self) -> PyResult<Vec<String>> {
        Ok(self.walk()?.follow())
    }
    fn absorb(&mut self, segment: usize, r: &EdgeReached) -> PyResult<()> {
        self.walk()?.absorb(segment, &r.0);
        Ok(())
    }
    fn close_step(&mut self) -> PyResult<()> {
        self.walk()?.close_step();
        Ok(())
    }
    fn wanted(&mut self, segment: usize) -> PyResult<Vec<u32>> {
        Ok(self.walk()?.wanted(segment))
    }
    fn set_names(&mut self, segment: usize, names: Vec<String>) -> PyResult<()> {
        self.walk()?.set_names(segment, names);
        Ok(())
    }
    fn next_step(&mut self) -> PyResult<bool> {
        Ok(self.walk()?.next_step())
    }
    /// The result; the walk cannot be used afterwards.
    fn finish(&mut self) -> PyResult<Walked> {
        let t = self.t.take();
        let t = t.ok_or_else(|| value_err("EdgeWalk is finished"))?.finish();
        let way = |d| if d == Direction::Out { 1 } else { 2 };
        Ok((
            (t.nodes.into_iter())
                .map(|n| (n.name, n.step, n.paths, n.from, way(n.direction), n.kind))
                .collect(),
            t.stopped,
            (t.steps.iter())
                .map(|s| (s.frontier, s.stopped, s.edges, s.reached))
                .collect(),
        ))
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<EdgeStarts>()?;
    m.add_class::<EdgeReached>()?;
    m.add_class::<EdgeWalk>()?;
    Ok(())
}
