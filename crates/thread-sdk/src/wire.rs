//! The index layout as the reader sees it: object keys, `idx/current.json`, manifests, slabs tables and
//! tombstone sets (`docs/update-path.md`, `docs/lexical.md`).

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use serde_json::Value;
use thread_core::tomb::Tombstones;

use crate::error::{Error, Result};

/// Format extensions this reader applies. A manifest that lists another one is refused.
pub const KNOWN_FEATURES: &[&str] = &["scoped-tombstones", "edges"];

/// Object keys of the index layout, relative to the store root.
pub mod keys {
    pub fn current() -> String {
        "idx/current.json".into()
    }
    pub fn manifest(gen: &str, rev: u64) -> String {
        if rev == 0 {
            format!("idx/{gen}/manifest.json")
        } else {
            format!("idx/{gen}/manifest.{rev}.json")
        }
    }
    pub fn slabs_table(gen: &str, rev: u64) -> String {
        if rev == 0 {
            format!("idx/{gen}/slabs.json")
        } else {
            format!("idx/{gen}/slabs.{rev}.json")
        }
    }
    pub fn slab(gen: &str, cell: usize, slab_rev: u64) -> String {
        if slab_rev == 0 {
            format!("idx/{gen}/slab/{cell:05}")
        } else {
            format!("idx/{gen}/slab/{cell:05}.{slab_rev}")
        }
    }
}

/// `manifest.defaults`: the query parameters an absent option takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueryDefaults {
    pub nprobe: u32,
    pub rerank: u32,
    pub pc: u32,
}

/// The defaults of manifests without `defaults`.
pub const LEGACY_DEFAULTS: QueryDefaults = QueryDefaults {
    nprobe: 1,
    rerank: 32,
    pc: 0,
};

/// The objects a dense generation reads at open.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndexFiles {
    pub coarse: String,
    pub fine: String,
    pub pq: Option<String>,
    pub slabs: Option<String>,
}

/// A delta segment of the manifest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeltaRef {
    pub key: String,
    pub bytes: u64,
    /// The rev that first listed it: tombstone sets with a higher rev hide its entries.
    pub added_rev: u64,
}

/// A lexical / docs segment of the manifest (oldest first in the list).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SegmentRef {
    pub key: String,
    /// Its size; 0 when the manifest does not say (the reader then asks the store).
    pub bytes: u64,
    pub added_rev: u64,
    /// The writer's word that the tombstone set of `added_rev` holds every document of the segment.
    pub replaces: bool,
}

/// Which side a tombstone set hides.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TombScope {
    Both,
    Dense,
    Lexical,
    Edges,
}

impl TombScope {
    /// The scope of a manifest entry. One that this SDK does not know hides every side.
    pub(crate) fn parse(scope: Option<&str>) -> TombScope {
        match scope {
            Some("dense") => TombScope::Dense,
            Some("lexical") => TombScope::Lexical,
            Some("edges") => TombScope::Edges,
            _ => TombScope::Both,
        }
    }
}

/// A tombstone set of the manifest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TombRef {
    pub rev: u64,
    pub key: String,
    pub scope: TombScope,
}

/// `manifest.lex.defaults`: the fusion parameters of `search`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LexDefaults {
    pub rrf_k: Option<f64>,
    pub recall_k: Option<u32>,
    pub dense_weight: Option<f64>,
    pub lexical_weight: Option<f64>,
}

/// `manifest.lex` with its defaults filled in.
#[derive(Clone, Debug, PartialEq)]
pub struct LexConfig {
    /// The tokenizer object (JSON), `None` for the default tokenizer.
    pub tokenizer: Option<Value>,
    pub k1: f64,
    pub b: f64,
    pub defaults: LexDefaults,
}

/// A parsed manifest: the fields the reader uses, plus the whole document as JSON.
#[derive(Clone, Debug)]
pub struct Manifest {
    pub gen: String,
    pub rev: u64,
    pub k1: u32,
    pub k2: u32,
    pub dim: u32,
    pub vectors: u64,
    /// 1 (int8 slabs), 2 (4-bit scan + int8 rerank) or 3 (PQ scan + int8 rerank).
    pub format: u32,
    pub defaults: Option<QueryDefaults>,
    /// `pq.m`, the PQ subspaces of a format-3 generation.
    pub pq_m: Option<u32>,
    pub files: IndexFiles,
    /// Whether the manifest names its files (`files`); without it, a format-1 generation may lack a slabs table.
    pub has_files: bool,
    pub lex: Option<LexConfig>,
    /// `attrs`, the attribute schema (JSON).
    pub attrs: Option<Value>,
    pub deltas: Vec<DeltaRef>,
    pub segments: Vec<SegmentRef>,
    pub tombstones: Vec<TombRef>,
    pub features: Vec<String>,
    /// The whole manifest.
    pub json: Value,
}

impl Manifest {
    /// Whether the generation has a dense index (a lexical-only one has `k2: 0, dim: 0`).
    pub fn has_dense(&self) -> bool {
        self.k2 > 0 && self.dim > 0
    }
    /// Whether `other` is this revision, with the same content.
    pub(crate) fn same(&self, other: &Manifest) -> bool {
        self.rev == other.rev && self.gen == other.gen && self.json == other.json
    }
    /// Cells: `k1 * k2`.
    pub fn cells(&self) -> usize {
        self.k1 as usize * self.k2 as usize
    }
}

fn int_field(m: &Value, f: &str, what: &str) -> Result<u64> {
    let v = m
        .get(f)
        .ok_or_else(|| Error::corrupt(format!("{what}: missing {f}")))?;
    as_uint(v).ok_or_else(|| Error::corrupt(format!("{what}: missing {f}")))
}

/// A JSON number that is a non-negative integer.
fn as_uint(v: &Value) -> Option<u64> {
    if let Some(u) = v.as_u64() {
        return Some(u);
    }
    let f = v.as_f64()?;
    (f >= 0.0 && f.fract() == 0.0 && f <= u64::MAX as f64).then_some(f as u64)
}

fn opt_uint(v: Option<&Value>) -> Option<u64> {
    v.and_then(as_uint)
}

fn str_field(v: &Value, f: &str) -> Option<String> {
    v.get(f).and_then(Value::as_str).map(str::to_string)
}

/// Parses and checks a manifest for (`gen`, `rev`), as the TypeScript `checkManifest` does.
pub fn check_manifest(m: Value, gen: &str, rev: u64) -> Result<Manifest> {
    let what = format!("manifest {gen} rev {rev}");
    if !m.is_object() {
        return Err(Error::corrupt(format!(
            "manifest for {gen} rev {rev} is not an object"
        )));
    }
    let mg = m.get("gen").and_then(Value::as_str).unwrap_or_default();
    if mg != gen {
        return Err(Error::corrupt(format!(
            "manifest for {gen} rev {rev} is for generation {mg}"
        )));
    }
    for f in ["k1", "k2", "dim", "vectors"] {
        int_field(&m, f, &what)?;
    }
    let mrev = match m.get("rev") {
        None | Some(Value::Null) => 0,
        Some(v) => as_uint(v).ok_or_else(|| Error::corrupt(format!("{what} says rev {v}")))?,
    };
    if mrev != rev {
        return Err(Error::corrupt(format!("{what} says rev {mrev}")));
    }
    let features: Vec<String> = m
        .get("features")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|f| f.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    let unknown: Vec<&str> = features
        .iter()
        .map(String::as_str)
        .filter(|f| !KNOWN_FEATURES.contains(f))
        .collect();
    if !unknown.is_empty() {
        return Err(Error::invalid(format!(
            "{what} uses {}, which this SDK does not understand: upgrade it",
            unknown.join(", ")
        )));
    }
    let format = opt_uint(m.get("format")).unwrap_or(1) as u32;
    let files = match m.get("files") {
        Some(f) if f.is_object() => IndexFiles {
            coarse: str_field(f, "coarse").unwrap_or_default(),
            fine: str_field(f, "fine").unwrap_or_default(),
            pq: str_field(f, "pq"),
            slabs: str_field(f, "slabs"),
        },
        _ => IndexFiles {
            coarse: format!("idx/{gen}/coarse.f32"),
            fine: format!("idx/{gen}/fine.f32"),
            pq: (format == 3).then(|| format!("idx/{gen}/pq.bin")),
            slabs: Some(format!("idx/{gen}/slabs.json")),
        },
    };
    let defaults = m
        .get("defaults")
        .filter(|d| d.is_object())
        .map(|d| QueryDefaults {
            nprobe: opt_uint(d.get("nprobe")).unwrap_or(0) as u32,
            rerank: opt_uint(d.get("rerank")).unwrap_or(0) as u32,
            pc: opt_uint(d.get("pc")).unwrap_or(0) as u32,
        });
    let lex = m.get("lex").filter(|l| l.is_object()).map(|l| {
        let d = l.get("defaults");
        let w = d.and_then(|d| d.get("weights"));
        LexConfig {
            tokenizer: l.get("tokenizer").filter(|t| !t.is_null()).cloned(),
            k1: l.get("k1").and_then(Value::as_f64).unwrap_or(1.2),
            b: l.get("b").and_then(Value::as_f64).unwrap_or(0.75),
            defaults: LexDefaults {
                rrf_k: d.and_then(|d| d.get("rrfK")).and_then(Value::as_f64),
                recall_k: d
                    .and_then(|d| d.get("recallK"))
                    .and_then(as_uint)
                    .map(|v| v as u32),
                dense_weight: w.and_then(|w| w.get("dense")).and_then(Value::as_f64),
                lexical_weight: w.and_then(|w| w.get("lexical")).and_then(Value::as_f64),
            },
        }
    });
    let list = |f: &str| {
        m.get(f)
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default()
    };
    let deltas = list("deltas")
        .iter()
        .map(|d| DeltaRef {
            key: str_field(d, "key").unwrap_or_default(),
            bytes: opt_uint(d.get("bytes")).unwrap_or(0),
            added_rev: opt_uint(d.get("addedRev")).unwrap_or(0),
        })
        .collect();
    let segments = list("segments")
        .iter()
        .map(|s| SegmentRef {
            key: str_field(s, "key").unwrap_or_default(),
            bytes: opt_uint(s.get("bytes")).unwrap_or(0),
            added_rev: opt_uint(s.get("addedRev")).unwrap_or(0),
            replaces: s.get("replaces").and_then(Value::as_bool) == Some(true),
        })
        .collect();
    let tombstones = list("tombstones")
        .iter()
        .map(|t| TombRef {
            rev: opt_uint(t.get("rev")).unwrap_or(0),
            key: str_field(t, "key").unwrap_or_default(),
            scope: TombScope::parse(t.get("scope").and_then(Value::as_str)),
        })
        .collect();
    Ok(Manifest {
        gen: gen.to_string(),
        rev,
        k1: int_field(&m, "k1", &what)? as u32,
        k2: int_field(&m, "k2", &what)? as u32,
        dim: int_field(&m, "dim", &what)? as u32,
        vectors: int_field(&m, "vectors", &what)?,
        format,
        defaults,
        pq_m: m
            .get("pq")
            .and_then(|p| p.get("m"))
            .and_then(as_uint)
            .map(|v| v as u32),
        has_files: m.get("files").is_some_and(Value::is_object),
        files,
        lex,
        attrs: m.get("attrs").filter(|a| !a.is_null()).cloned(),
        deltas,
        segments,
        tombstones,
        features,
        json: m,
    })
}

/// Parses manifest bytes for (`gen`, `rev`).
pub fn parse_manifest(b: &[u8], gen: &str, rev: u64) -> Result<Manifest> {
    let v: Value = serde_json::from_slice(b)
        .map_err(|e| Error::corrupt(format!("manifest {gen} rev {rev}: {e}")))?;
    check_manifest(v, gen, rev)
}

/// `idx/current.json`: the generation and revision an open reads by default.
#[derive(Clone, Debug)]
pub struct CurrentPointer {
    pub gen: String,
    pub rev: u64,
    /// The manifest of (gen, rev) when the pointer carries a valid copy of it.
    pub manifest: Option<Manifest>,
}

/// Parses `idx/current.json`; a pointer without `rev` means rev 0. An inline manifest that does not check out is
/// ignored (the reader then fetches the manifest).
pub fn parse_current(b: &[u8]) -> Result<CurrentPointer> {
    let j: Value =
        serde_json::from_slice(b).map_err(|e| Error::corrupt(format!("current.json: {e}")))?;
    let gen = match j.get("gen").and_then(Value::as_str) {
        Some(g) if !g.is_empty() => g.to_string(),
        _ => return Err(Error::corrupt("current.json has no gen")),
    };
    let rev = match j.get("rev") {
        None => 0,
        Some(v) => {
            as_uint(v).ok_or_else(|| Error::corrupt(format!("current.json has a bad rev {v}")))?
        }
    };
    let manifest = match j.get("manifest") {
        Some(m) if m.is_object() => check_manifest(m.clone(), &gen, rev).ok(),
        _ => None,
    };
    Ok(CurrentPointer { gen, rev, manifest })
}

/// One row of a slabs table: `[scanLen, rerankOff, count, bytes, slabRev?]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlabRow {
    pub scan_len: u64,
    pub rerank_off: u64,
    pub count: u64,
    pub bytes: u64,
    pub slab_rev: u64,
}

/// Parses a slabs table of `cells` rows.
pub fn parse_slabs_table(b: &[u8], cells: usize, key: &str) -> Result<Vec<SlabRow>> {
    let t: Value = serde_json::from_slice(b).map_err(|e| Error::corrupt(format!("{key}: {e}")))?;
    let rows = t
        .as_array()
        .ok_or_else(|| Error::corrupt(format!("{key} has no rows, expected {cells}")))?;
    if rows.len() != cells {
        return Err(Error::corrupt(format!(
            "{key} has {} rows, expected {cells}",
            rows.len()
        )));
    }
    rows.iter()
        .map(|r| {
            let a = r
                .as_array()
                .filter(|a| a.len() >= 4)
                .ok_or_else(|| Error::corrupt(format!("{key}: bad row {r}")))?;
            let n = |i: usize| a.get(i).and_then(as_uint);
            Ok(SlabRow {
                scan_len: n(0).ok_or_else(|| Error::corrupt(format!("{key}: bad row {r}")))?,
                rerank_off: n(1).unwrap_or(0),
                count: n(2).unwrap_or(0),
                bytes: n(3).unwrap_or(0),
                slab_rev: n(4).unwrap_or(0),
            })
        })
        .collect()
}

// ---- tombstones ----

/// One tombstone set, its ids sorted and unique.
#[derive(Clone, Debug)]
pub struct TombSet {
    pub rev: u64,
    pub ids: Vec<u32>,
    pub scope: TombScope,
}

/// How many ids [`TombState::hides_in_segment`] looks up in the sets before it makes the table of its side: a few
/// lookups (`docs`, `resolve_keys`) cost less than the table. The TypeScript reader has the same rule.
const CHECKS_BEFORE_TABLE: usize = 256;

/// How many ids the unions of one side may hold together between two uses (16 MiB), or as many as the side has when
/// that is more. A union past it is made again for each use, in one pass over the table of the side.
const KEPT_UNION_IDS: usize = 4 << 20;

/// The side of a revision that a lookup is for.
#[derive(Clone, Copy, Debug)]
enum Side {
    Dense,
    Lexical,
    Edges,
}

impl TombSet {
    fn hides(&self, side: Side) -> bool {
        self.scope == TombScope::Both
            || self.scope
                == match side {
                    Side::Dense => TombScope::Dense,
                    Side::Lexical => TombScope::Lexical,
                    Side::Edges => TombScope::Edges,
                }
    }
}

/// The tombstone sets of a revision with the rule of `docs/update-path.md`.
///
/// - A slab entry of a slab written at slab rev `s` is hidden by a dense-side set with rev `>= s`.
/// - A delta entry of a segment added at rev `a` is hidden by a dense-side set with rev `> a`.
/// - A lexical segment entry of a segment added at rev `a` is hidden by a lexical-side set with rev `> a`,
///   and the edges of a document in it by a set of the edges with rev `> a`.
///
/// A set without a scope hides every side.
#[derive(Debug, Default)]
pub struct TombState {
    sets: Vec<TombSet>,
    /// Made at the first use (the sets do not change).
    dense: OnceLock<SideSets>,
    lexical: OnceLock<SideSets>,
    edges: OnceLock<SideSets>,
    checks: AtomicUsize,
}

/// The sets of one side as one table (12 bytes per distinct id), and the unions made from it.
#[derive(Debug)]
struct SideSets {
    /// The distinct ids, ascending, and for each the highest rev of a set that has it.
    ids: Vec<u32>,
    last: Vec<u64>,
    kept: Mutex<KeptUnions>,
}

#[derive(Debug, Default)]
struct KeptUnions {
    by_oldest: HashMap<u64, Arc<Tombstones>>,
    ids: usize,
}

impl SideSets {
    fn new<'a>(sets: impl Iterator<Item = &'a TombSet>) -> SideSets {
        let mut pairs: Vec<(u32, u64)> = Vec::new();
        for s in sets {
            pairs.extend(s.ids.iter().map(|&id| (id, s.rev)));
        }
        // The highest rev of an id first: it is the one that stays.
        pairs.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
        pairs.dedup_by_key(|p| p.0);
        let (ids, last) = pairs.into_iter().unzip();
        SideSets {
            ids,
            last,
            kept: Mutex::default(),
        }
    }

    fn hides_after(&self, id: u32, rev: u64) -> bool {
        self.ids
            .binary_search(&id)
            .is_ok_and(|i| self.last[i] > rev)
    }

    /// The union of the sets from rev `oldest` on.
    fn union(&self, oldest: u64) -> Arc<Tombstones> {
        if let Some(u) = self.kept.lock().unwrap().by_oldest.get(&oldest) {
            return u.clone();
        }
        let ids: Vec<u32> = (self.ids.iter().zip(&self.last))
            .filter(|(_, &last)| last >= oldest)
            .map(|(&id, _)| id)
            .collect();
        let union = Arc::new(Tombstones::from_ids(&ids));
        let mut kept = self.kept.lock().unwrap();
        if kept.ids + ids.len() <= KEPT_UNION_IDS.max(self.ids.len())
            && kept.by_oldest.insert(oldest, union.clone()).is_none()
        {
            kept.ids += ids.len();
        }
        union
    }
}

impl TombState {
    /// Builds the state; each set's ids are sorted and deduplicated (membership does not change).
    pub fn new(mut sets: Vec<TombSet>) -> TombState {
        for s in &mut sets {
            s.ids.sort_unstable();
            s.ids.dedup();
        }
        TombState {
            sets,
            ..TombState::default()
        }
    }

    /// The sets, in the order of the manifest.
    pub fn sets(&self) -> &[TombSet] {
        &self.sets
    }

    /// Ids over every set, with repeats.
    pub fn total(&self) -> usize {
        self.sets.iter().map(|s| s.ids.len()).sum()
    }

    fn of_side(&self, side: Side) -> impl Iterator<Item = &TombSet> {
        self.sets
            .iter()
            .filter(move |s| s.hides(side) && !s.ids.is_empty())
    }

    fn side(&self, side: Side) -> &SideSets {
        let slot = match side {
            Side::Dense => &self.dense,
            Side::Lexical => &self.lexical,
            Side::Edges => &self.edges,
        };
        slot.get_or_init(|| SideSets::new(self.of_side(side)))
    }

    /// The union of the sets of `side` whose rev `applies` (true from some rev on); `None` when it has no ids.
    fn union(&self, side: Side, applies: impl Fn(u64) -> bool) -> Option<Arc<Tombstones>> {
        let oldest = self
            .of_side(side)
            .map(|s| s.rev)
            .filter(|&r| applies(r))
            .min()?;
        Some(self.side(side).union(oldest))
    }

    /// The ids hidden in a slab written at `slab_rev` (`None`: no id is).
    pub fn for_slab(&self, slab_rev: u64) -> Option<Arc<Tombstones>> {
        self.union(Side::Dense, |rev| rev >= slab_rev)
    }

    /// The ids hidden in a delta segment added at `added_rev` (`None`: no id is).
    pub fn for_delta(&self, added_rev: u64) -> Option<Arc<Tombstones>> {
        self.union(Side::Dense, |rev| rev > added_rev)
    }

    /// The ids hidden in a lexical segment added at `added_rev` (`None`: no id is).
    pub fn for_segment(&self, added_rev: u64) -> Option<Arc<Tombstones>> {
        self.union(Side::Lexical, |rev| rev > added_rev)
    }

    /// The documents whose edges are hidden in a segment added at `added_rev` (`None`: no document is).
    pub fn for_edges(&self, added_rev: u64) -> Option<Arc<Tombstones>> {
        self.union(Side::Edges, |rev| rev > added_rev)
    }

    /// Whether the revision still lists the lexical-side set of `rev`.
    pub(crate) fn has_set_of(&self, rev: u64) -> bool {
        self.of_side(Side::Lexical).any(|s| s.rev == rev)
    }

    /// Whether `id` is hidden in a lexical segment added at `added_rev`.
    pub fn hides_in_segment(&self, id: u32, added_rev: u64) -> bool {
        if self.lexical.get().is_none()
            && self.checks.fetch_add(1, Ordering::Relaxed) < CHECKS_BEFORE_TABLE
        {
            return self
                .of_side(Side::Lexical)
                .any(|s| s.rev > added_rev && s.ids.binary_search(&id).is_ok());
        }
        self.side(Side::Lexical).hides_after(id, added_rev)
    }
}

/// The u32 little-endian bytes of sorted ids (the tombstone buffer format).
pub fn id_bytes(ids: &[u32]) -> Vec<u8> {
    ids.iter().flat_map(|i| i.to_le_bytes()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(rev: u64, scope: TombScope, ids: &[u32]) -> TombSet {
        TombSet {
            rev,
            ids: ids.to_vec(),
            scope,
        }
    }

    fn state() -> TombState {
        TombState::new(vec![
            set(2, TombScope::Both, &[9, 1, 1]),
            set(4, TombScope::Dense, &[2, 9]),
            set(6, TombScope::Lexical, &[3, 1]),
            set(8, TombScope::Both, &[]),
        ])
    }

    fn ids(t: Option<Arc<Tombstones>>) -> Vec<u32> {
        t.map_or(Vec::new(), |t| t.ids().to_vec())
    }

    #[test]
    fn a_set_hides_a_slab_of_its_revision_but_not_a_delta() {
        let t = state();
        // In both orders, so that a kept union of one rule is not given to the other.
        for t in [&t, &t, &state()] {
            assert_eq!(ids(t.for_delta(4)), [0u32; 0]);
            assert_eq!(ids(t.for_slab(4)), [2, 9]);
            assert_eq!(ids(t.for_delta(3)), [2, 9]);
            assert_eq!(ids(t.for_slab(2)), [1, 2, 9]);
            assert_eq!(ids(t.for_delta(2)), [2, 9]);
            assert_eq!(ids(t.for_segment(1)), [1, 3, 9]);
            assert_eq!(ids(t.for_segment(2)), [1, 3]);
            assert_eq!(ids(t.for_segment(6)), [0u32; 0]);
        }
        assert!(
            t.for_segment(6).is_none(),
            "a set without ids hides nothing"
        );
    }

    #[test]
    fn the_test_of_one_id_is_the_same_before_and_after_the_table() {
        let t = state();
        let ask = || -> Vec<bool> {
            (0..=10)
                .flat_map(|id| (0..=9).map(move |rev| (id, rev)))
                .map(|(id, rev)| t.hides_in_segment(id, rev))
                .collect()
        };
        let other = state();
        let want: Vec<bool> = (0..=10)
            .flat_map(|id| (0..=9).map(move |rev| (id, rev)))
            .map(|(id, rev)| ids(other.for_segment(rev)).contains(&id))
            .collect();
        assert_eq!(ask(), want);
        assert!(t.lexical.get().is_none());
        while t.lexical.get().is_none() {
            assert_eq!(ask(), want);
        }
        assert_eq!(ask(), want);
    }
}
