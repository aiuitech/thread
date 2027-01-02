//! The `edges` section: typed, directed edges from the documents of a segment to other nodes,
//! readable from both ends.
//!
//! A **node** is a string. The node of a document is its key (see [`crate::keys`]); the target of
//! an edge is any string: the key of a document here, the key of one in another index, a URL, a
//! name. A target does not have to exist. An edge belongs to its **source** document: it is
//! written, replaced and hidden with that document, and it is unique by (source, kind, target).
//!
//! Every node of the segment has one entry, sorted by name, that holds its edges out and its
//! edges in. So one bucket read answers "what does this point to", "what points here" and "how
//! many", and related names (paths of one folder) share buckets. Lists name other nodes by
//! their **ordinal** (position in name order) as gaps, which takes 1 to 3 bytes an edge and
//! direction. A list longer than [`INLINE_BYTES`] moves to the spill area and leaves its counts in
//! the entry: the degree of a hub costs the same read as that of any node, and a page of its list
//! reads only the blocks of the page.
//!
//! ```text
//! Header, 128 bytes
//! 0   magic "THRDEDGE"
//! 8   version u32 = 1           12 flags u32 = 0
//! 16  nodes u32                 20 kinds u32
//! 24  edges u64                 32 sources u32        36 buckets u32
//! 40  metas u32                 44 metas per page u32
//! 48  kinds_off u64 (= 128)     56 dir_off u64        64 head_end u64
//! 72  ids_off u64               80 hashes_off u64
//! 88  metas_off u64             96 metas_len u64
//! 104 buckets_off u64          112 spill_off u64     120 spill_len u64
//! kinds: per kind, in byte order: varint length, UTF-8
//! directory: (buckets + 1) x 16 bytes (bucket offset u64, first ordinal u32, separator offset u32),
//!   the last one a sentinel; then the separators back to back: the shortest string that is above
//!   every name of the buckets before and not above the first name of its bucket
//! ids: nodes x u32, the document id of a source, else u32::MAX
//! hashes: nodes x u64, FNV-1a of the name ([`name_hash`]): one identity for a node in every segment
//! metas: (pages + 1) x u64 offsets, then per string, in byte order: varint length, UTF-8
//! bucket entry: shared prefix varint, suffix length varint, suffix, body length varint, body
//!   body: id + 1 varint (0 = not a source), side out, side in
//!   side: edges varint, and when that is not 0, a varint form:
//!     0  inline: byte length varint, groups
//!     k  spilled: k x (kind varint, edges varint), spill offset varint, byte length varint,
//!        blocks varint
//!   group: kind varint, edges varint, meta form varint (0 none, 1 per edge, m + 1 all have meta m),
//!     then per edge the ordinal (the first as a zigzag distance from the entry's own ordinal, the
//!     next ones as the gap - 1), followed by its meta varint in form 1 (0 none)
//! spilled list: blocks x 16 bytes (kind u32, first ordinal u32, edges u32, offset u32), then one
//!   group per block
//! ```
//!
//! [`merge`] keeps the edges of every live source and drops nodes that no live edge names.
//! [`Traversal`] walks the edges of one or many segments step by step.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use crate::error::Error;
use crate::source::{ByteSource, Plan, Range, SourceError};
use crate::tomb::Tombstones;
use crate::varint;

pub const MAGIC: &[u8; 8] = b"THRDEDGE";
pub const VERSION: u32 = 1;
pub const HEADER_LEN: u64 = 128;
const DIR_ENTRY_LEN: u64 = 16;
const BLOCK_ENTRY_LEN: u64 = 16;
/// A bucket closes when it holds this many bytes: one small read for each node.
pub const BUCKET_BYTES: usize = 4096;
/// A list of more bytes than this moves to the spill area.
pub const INLINE_BYTES: usize = 1024;
/// Edges per block of a spilled list.
pub const BLOCK_EDGES: usize = 1024;
/// Meta strings per page.
pub const PAGE_METAS: u32 = 64;
pub const PLAN_GAP: u64 = 4096;
/// Longest node name (bytes): that of a key.
pub const MAX_NODE_LEN: usize = crate::keys::MAX_KEY_LEN;
/// Longest kind (bytes).
pub const MAX_KIND_LEN: usize = 128;
/// Longest meta of an edge (bytes).
pub const MAX_META_LEN: usize = 1024;
/// A spilled list up to this size is read whole; a longer one is read by its block table.
const WHOLE_LIST_BYTES: u64 = 64 * 1024;
const NO_ID: u32 = u32::MAX;

#[inline]
fn align8(x: u64) -> u64 {
    (x + 7) & !7
}
#[inline]
fn u32_at(buf: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(buf[o..o + 4].try_into().unwrap())
}
#[inline]
fn u64_at(buf: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(buf[o..o + 8].try_into().unwrap())
}
#[inline]
fn zigzag(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}
#[inline]
fn unzigzag(v: u64) -> i64 {
    ((v >> 1) as i64) ^ -((v & 1) as i64)
}
fn bad(what: impl Into<String>) -> Error {
    Error::Format(format!("edges: {}", what.into()))
}

/// The 64-bit FNV-1a hash of a node's name: its identity across segments and indexes.
pub fn name_hash(name: &[u8]) -> u64 {
    name.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// The end of a document's edge that a reader starts from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Direction {
    /// From the source: what the node points to.
    Out,
    /// From the target: what points to the node.
    In,
}

/// One edge of a document, as it is written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Edge<'a> {
    pub kind: &'a str,
    pub target: &'a str,
    /// A short string that comes back with the edge (a basis, a position); `""` = none.
    pub meta: &'a str,
}

/// An edge of a list: kind, the other node's ordinal, meta (0 = none, else ordinal + 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Item {
    kind: u32,
    ord: u32,
    meta: u32,
}

// ---- writing ---------------------------------------------------------------------------------------

/// Appends the group of `items` (all of one kind, ordinals strictly ascending) of node `own`.
fn put_group(out: &mut Vec<u8>, own: u32, items: &[Item]) {
    let first = items[0];
    varint::put(out, first.kind as u64);
    varint::put(out, items.len() as u64);
    let uniform = items.iter().all(|i| i.meta == first.meta);
    let form = match (uniform, first.meta) {
        (true, 0) => 0,
        (true, m) => m as u64 + 1,
        (false, _) => 1,
    };
    varint::put(out, form);
    let mut prev: Option<u32> = None;
    for i in items {
        match prev {
            None => varint::put(out, zigzag(i.ord as i64 - own as i64)),
            Some(p) => varint::put(out, (i.ord - p - 1) as u64),
        }
        prev = Some(i.ord);
        if form == 1 {
            varint::put(out, i.meta as u64);
        }
    }
}

/// Runs of one kind in a list sorted by kind.
fn kind_runs(items: &[Item]) -> impl Iterator<Item = &[Item]> {
    items.chunk_by(|a, b| a.kind == b.kind)
}

/// Writes the entries in name order; `finish` puts the section together.
struct SectionWriter {
    buckets: Vec<u8>,
    spill: Vec<u8>,
    dir: Vec<u8>,
    seps: Vec<u8>,
    ids: Vec<u8>,
    hashes: Vec<u8>,
    bucket_start: usize,
    open: bool,
    prev: Vec<u8>,
    nodes: u32,
    sources: u32,
    edges: u64,
    body: Vec<u8>,
    list: Vec<u8>,
}

impl SectionWriter {
    fn new() -> SectionWriter {
        SectionWriter {
            buckets: Vec::new(),
            spill: Vec::new(),
            dir: Vec::new(),
            seps: Vec::new(),
            ids: Vec::new(),
            hashes: Vec::new(),
            bucket_start: 0,
            open: false,
            prev: Vec::new(),
            nodes: 0,
            sources: 0,
            edges: 0,
            body: Vec::new(),
            list: Vec::new(),
        }
    }

    fn put_side(&mut self, own: u32, items: &[Item]) -> Result<(), Error> {
        varint::put(&mut self.body, items.len() as u64);
        if items.is_empty() {
            return Ok(());
        }
        self.list.clear();
        for run in kind_runs(items) {
            put_group(&mut self.list, own, run);
        }
        if self.list.len() <= INLINE_BYTES {
            varint::put(&mut self.body, 0);
            varint::put(&mut self.body, self.list.len() as u64);
            self.body.extend_from_slice(&self.list);
            return Ok(());
        }
        varint::put(&mut self.body, kind_runs(items).count() as u64);
        for run in kind_runs(items) {
            varint::put(&mut self.body, run[0].kind as u64);
            varint::put(&mut self.body, run.len() as u64);
        }
        let blocks: Vec<&[Item]> = kind_runs(items)
            .flat_map(|r| r.chunks(BLOCK_EDGES))
            .collect();
        let start = self.spill.len();
        let table = blocks.len() * BLOCK_ENTRY_LEN as usize;
        self.spill.resize(start + table, 0);
        for (i, b) in blocks.iter().enumerate() {
            let at = u32::try_from(self.spill.len() - start)
                .map_err(|_| bad("a list is longer than 4 GiB"))?;
            let e = start + i * BLOCK_ENTRY_LEN as usize;
            self.spill[e..e + 4].copy_from_slice(&b[0].kind.to_le_bytes());
            self.spill[e + 4..e + 8].copy_from_slice(&b[0].ord.to_le_bytes());
            self.spill[e + 8..e + 12].copy_from_slice(&(b.len() as u32).to_le_bytes());
            self.spill[e + 12..e + 16].copy_from_slice(&at.to_le_bytes());
            put_group(&mut self.spill, own, b);
        }
        varint::put(&mut self.body, start as u64);
        varint::put(&mut self.body, (self.spill.len() - start) as u64);
        varint::put(&mut self.body, blocks.len() as u64);
        Ok(())
    }

    /// Adds the next node in name order. `out` and `inn` are sorted by (kind, ordinal).
    fn node(
        &mut self,
        name: &[u8],
        id: Option<u32>,
        out: &[Item],
        inn: &[Item],
    ) -> Result<(), Error> {
        // A list that is not in order comes from corrupt bytes: its gaps could not be written.
        let sorted = |l: &[Item]| {
            l.windows(2)
                .all(|w| (w[0].kind, w[0].ord) < (w[1].kind, w[1].ord))
        };
        if !sorted(out) || !sorted(inn) {
            return Err(bad("a list is not in order"));
        }
        let own = self.nodes;
        self.body.clear();
        varint::put(&mut self.body, id.map_or(0, |i| i as u64 + 1));
        self.put_side(own, out)?;
        self.put_side(own, inn)?;
        let lcp = self
            .prev
            .iter()
            .zip(name)
            .take_while(|(a, b)| a == b)
            .count();
        if !self.open || self.buckets.len() - self.bucket_start >= BUCKET_BYTES {
            self.bucket_start = self.buckets.len();
            self.dir
                .extend_from_slice(&(self.bucket_start as u64).to_le_bytes());
            self.dir.extend_from_slice(&own.to_le_bytes());
            let sep = u32::try_from(self.seps.len())
                .map_err(|_| bad("the directory is longer than 4 GiB"))?;
            self.dir.extend_from_slice(&sep.to_le_bytes());
            if self.open {
                self.seps.extend_from_slice(&name[..lcp + 1]);
            }
            self.open = true;
            varint::put(&mut self.buckets, 0);
            varint::put(&mut self.buckets, name.len() as u64);
            self.buckets.extend_from_slice(name);
        } else {
            varint::put(&mut self.buckets, lcp as u64);
            varint::put(&mut self.buckets, (name.len() - lcp) as u64);
            self.buckets.extend_from_slice(&name[lcp..]);
        }
        varint::put(&mut self.buckets, self.body.len() as u64);
        self.buckets.extend_from_slice(&self.body);
        self.prev.clear();
        self.prev.extend_from_slice(name);
        self.ids
            .extend_from_slice(&id.unwrap_or(NO_ID).to_le_bytes());
        self.hashes
            .extend_from_slice(&name_hash(name).to_le_bytes());
        self.edges += out.len() as u64;
        self.sources += id.is_some() as u32;
        self.nodes = self
            .nodes
            .checked_add(1)
            .filter(|&n| n < NO_ID)
            .ok_or_else(|| bad("too many nodes"))?;
        Ok(())
    }

    fn finish(mut self, kinds: &[&[u8]], metas: &[&[u8]]) -> Result<Vec<u8>, Error> {
        let n_buckets = (self.dir.len() as u64 / DIR_ENTRY_LEN) as u32;
        self.dir
            .extend_from_slice(&(self.buckets.len() as u64).to_le_bytes());
        self.dir.extend_from_slice(&self.nodes.to_le_bytes());
        self.dir
            .extend_from_slice(&(self.seps.len() as u32).to_le_bytes());
        let mut kind_bytes = Vec::new();
        for k in kinds {
            varint::put(&mut kind_bytes, k.len() as u64);
            kind_bytes.extend_from_slice(k);
        }
        let mut meta_bytes = Vec::new();
        if !metas.is_empty() {
            let mut strings = Vec::new();
            for page in metas.chunks(PAGE_METAS as usize) {
                meta_bytes.extend_from_slice(&(strings.len() as u64).to_le_bytes());
                for m in page {
                    varint::put(&mut strings, m.len() as u64);
                    strings.extend_from_slice(m);
                }
            }
            meta_bytes.extend_from_slice(&(strings.len() as u64).to_le_bytes());
            meta_bytes.extend_from_slice(&strings);
        }
        let kinds_off = HEADER_LEN;
        let dir_off = align8(kinds_off + kind_bytes.len() as u64);
        let head_end = dir_off + (self.dir.len() + self.seps.len()) as u64;
        let ids_off = align8(head_end);
        let hashes_off = align8(ids_off + self.ids.len() as u64);
        let metas_off = hashes_off + self.hashes.len() as u64;
        let buckets_off = align8(metas_off + meta_bytes.len() as u64);
        let spill_off = align8(buckets_off + self.buckets.len() as u64);
        let mut h = Vec::with_capacity((spill_off + self.spill.len() as u64) as usize);
        h.extend_from_slice(MAGIC);
        for v in [
            VERSION,
            0,
            self.nodes,
            kinds.len() as u32,
            self.edges as u32,
            (self.edges >> 32) as u32,
            self.sources,
            n_buckets,
            metas.len() as u32,
            PAGE_METAS,
        ] {
            h.extend_from_slice(&v.to_le_bytes());
        }
        for v in [
            kinds_off,
            dir_off,
            head_end,
            ids_off,
            hashes_off,
            metas_off,
            meta_bytes.len() as u64,
            buckets_off,
            spill_off,
            self.spill.len() as u64,
        ] {
            h.extend_from_slice(&v.to_le_bytes());
        }
        debug_assert_eq!(h.len() as u64, HEADER_LEN);
        h.extend_from_slice(&kind_bytes);
        for (off, part) in [
            (dir_off, std::mem::take(&mut self.dir)),
            (head_end - self.seps.len() as u64, self.seps),
            (ids_off, self.ids),
            (hashes_off, self.hashes),
            (metas_off, meta_bytes),
            (buckets_off, self.buckets),
            (spill_off, self.spill),
        ] {
            h.resize(off as usize, 0);
            h.extend_from_slice(&part);
        }
        Ok(h)
    }
}

/// Strings -> first-seen numbers, and the order that sorts them.
#[derive(Default)]
struct Interner {
    map: HashMap<Box<[u8]>, u32>,
}

impl Interner {
    fn intern(&mut self, s: &[u8]) -> u32 {
        if let Some(&i) = self.map.get(s) {
            return i;
        }
        let i = self.map.len() as u32;
        self.map.insert(s.into(), i);
        i
    }
    /// The strings in byte order, and first-seen number -> position in that order.
    fn sorted(&self) -> (Vec<&[u8]>, Vec<u32>) {
        let mut all: Vec<(&[u8], u32)> = self.map.iter().map(|(k, &v)| (&**k, v)).collect();
        all.sort_unstable();
        let mut rank = vec![0u32; all.len()];
        for (r, (_, i)) in all.iter().enumerate() {
            rank[*i as usize] = r as u32;
        }
        (all.into_iter().map(|(s, _)| s).collect(), rank)
    }
}

/// Builds an `edges` section from the edges of each document, in any order.
#[derive(Default)]
pub struct EdgesBuilder {
    nodes: Interner,
    kinds: Interner,
    metas: Interner,
    /// The document id of each node that is a source.
    ids: HashMap<u32, u32>,
    /// (source, kind, target, meta), first-seen numbers; meta 0 = none.
    edges: Vec<(u32, u32, u32, u32)>,
}

impl EdgesBuilder {
    pub fn new() -> EdgesBuilder {
        EdgesBuilder::default()
    }
    /// Edges added so far.
    pub fn len(&self) -> u64 {
        self.edges.len() as u64
    }
    pub fn is_empty(&self) -> bool {
        self.edges.is_empty()
    }

    /// Adds all the edges of the document `id` with the key `source`. A document without edges
    /// leaves nothing. Fails on a source that was added before, the same (kind, target) twice, a
    /// name, kind or meta that is too long, and an empty name or kind; nothing is added then.
    pub fn add(&mut self, id: u32, source: &str, edges: &[Edge<'_>]) -> Result<(), Error> {
        if edges.is_empty() {
            return Ok(());
        }
        if id == NO_ID {
            return Err(Error::Format("document id u32::MAX is reserved".into()));
        }
        let check = |what: &str, s: &str, max: usize| {
            if s.is_empty() {
                return Err(bad(format!("an empty {what}")));
            }
            if s.len() > max {
                return Err(bad(format!(
                    "a {what} of {} bytes (at most {max})",
                    s.len()
                )));
            }
            Ok(())
        };
        check("source", source, MAX_NODE_LEN)?;
        let mut seen = HashSet::with_capacity(edges.len());
        for e in edges {
            check("kind", e.kind, MAX_KIND_LEN)?;
            check("target", e.target, MAX_NODE_LEN)?;
            if e.meta.len() > MAX_META_LEN {
                return Err(bad(format!(
                    "a meta of {} bytes (at most {MAX_META_LEN})",
                    e.meta.len()
                )));
            }
            if !seen.insert((e.kind, e.target)) {
                return Err(bad(format!(
                    "{source:?} has the edge {:?} to {:?} twice",
                    e.kind, e.target
                )));
            }
        }
        if let Some(n) = self.nodes.map.get(source.as_bytes()) {
            if self.ids.contains_key(n) {
                return Err(bad(format!("duplicate source {source:?}")));
            }
        }
        let s = self.nodes.intern(source.as_bytes());
        self.ids.insert(s, id);
        for e in edges {
            let k = self.kinds.intern(e.kind.as_bytes());
            let t = self.nodes.intern(e.target.as_bytes());
            let m = match e.meta {
                "" => 0,
                m => self.metas.intern(m.as_bytes()) + 1,
            };
            self.edges.push((s, k, t, m));
        }
        Ok(())
    }

    pub fn finish(&self) -> Result<Vec<u8>, Error> {
        let (names, node_rank) = self.nodes.sorted();
        let (kinds, kind_rank) = self.kinds.sorted();
        let (metas, meta_rank) = self.metas.sorted();
        let meta_of = |m: u32| {
            if m == 0 {
                0
            } else {
                meta_rank[m as usize - 1] + 1
            }
        };
        let mut ids = vec![None; names.len()];
        for (&n, &id) in &self.ids {
            ids[node_rank[n as usize] as usize] = Some(id);
        }
        let mut out: Vec<(u32, Item)> = Vec::with_capacity(self.edges.len());
        let mut inn: Vec<(u32, Item)> = Vec::with_capacity(self.edges.len());
        for &(s, k, t, m) in &self.edges {
            let (s, t) = (node_rank[s as usize], node_rank[t as usize]);
            let (kind, meta) = (kind_rank[k as usize], meta_of(m));
            out.push((s, Item { kind, ord: t, meta }));
            inn.push((t, Item { kind, ord: s, meta }));
        }
        out.sort_unstable();
        inn.sort_unstable();
        let mut w = SectionWriter::new();
        let (mut o, mut i) = (0, 0);
        let (mut outs, mut ins) = (Vec::new(), Vec::new());
        for (n, name) in names.iter().enumerate() {
            outs.clear();
            ins.clear();
            while o < out.len() && out[o].0 == n as u32 {
                outs.push(out[o].1);
                o += 1;
            }
            while i < inn.len() && inn[i].0 == n as u32 {
                ins.push(inn[i].1);
                i += 1;
            }
            w.node(name, ids[n], &outs, &ins)?;
        }
        w.finish(&kinds, &metas)
    }
}

// ---- reading ---------------------------------------------------------------------------------------

/// `meta.edges`.
pub fn meta_json(nodes: u32, sources: u32, edges: u64, head: u64, nbytes: u64) -> String {
    format!(
        r#"{{"version":{VERSION},"n":{edges},"nodes":{nodes},"sources":{sources},"head_nbytes":{head},"nbytes":{nbytes}}}"#
    )
}

pub fn is_edges(head: &[u8]) -> bool {
    head.len() >= 8 && &head[..8] == MAGIC
}

/// One direction of a node, parsed from its entry.
#[derive(Clone, Debug)]
enum Side {
    Empty,
    /// The groups, as a range of the entry's body.
    Inline {
        edges: u32,
        at: std::ops::Range<usize>,
    },
    Spilled {
        edges: u32,
        counts: Vec<(u32, u32)>,
        /// Relative to the spill area.
        at: Range,
        blocks: u32,
    },
}

/// The entry of a node.
#[derive(Clone, Debug)]
struct Node {
    ord: u32,
    id: Option<u32>,
    body: Vec<u8>,
    out: Side,
    inn: Side,
}

impl Node {
    fn side(&self, d: Direction) -> &Side {
        match d {
            Direction::Out => &self.out,
            Direction::In => &self.inn,
        }
    }
}

/// `None` on corrupt bytes, here and in the parsers below.
fn parse_side(body: &[u8], pos: &mut usize) -> Option<Side> {
    let edges = u32::try_from(varint::read(body, pos)).ok()?;
    if edges == 0 {
        return Some(Side::Empty);
    }
    let form = varint::read(body, pos) as usize;
    if form == 0 {
        let len = varint::read(body, pos) as usize;
        let end = pos.checked_add(len).filter(|&e| e <= body.len())?;
        let at = *pos..end;
        *pos = end;
        return Some(Side::Inline { edges, at });
    }
    if form > body.len() {
        return None;
    }
    let mut counts = Vec::with_capacity(form);
    for _ in 0..form {
        let k = u32::try_from(varint::read(body, pos)).ok()?;
        counts.push((k, u32::try_from(varint::read(body, pos)).ok()?));
    }
    let off = varint::read(body, pos);
    let len = varint::read(body, pos);
    let blocks = u32::try_from(varint::read(body, pos)).ok()?;
    (blocks as u64 * BLOCK_ENTRY_LEN <= len).then_some(Side::Spilled {
        edges,
        counts,
        at: Range::new(off, len),
        blocks,
    })
}

fn parse_node(ord: u32, body: &[u8]) -> Option<Node> {
    let mut pos = 0;
    let id = varint::read(body, &mut pos);
    let out = parse_side(body, &mut pos)?;
    let inn = parse_side(body, &mut pos)?;
    Some(Node {
        ord,
        id: match id {
            0 => None,
            i => Some(u32::try_from(i - 1).ok()?),
        },
        body: body.to_vec(),
        out,
        inn,
    })
}

/// Reads the group at `pos`; its edges go to `f` when `want` takes the kind.
fn read_group(
    buf: &[u8],
    pos: &mut usize,
    own: u32,
    want: &dyn Fn(u32) -> bool,
    f: &mut dyn FnMut(Item),
) -> Option<()> {
    let kind = u32::try_from(varint::read(buf, pos)).ok()?;
    let n = varint::read(buf, pos) as usize;
    let form = varint::read(buf, pos);
    if n == 0 || n > buf.len() - *pos {
        return None;
    }
    let wanted = want(kind);
    let all = if form > 1 {
        u32::try_from(form - 1).ok()?
    } else {
        0
    };
    let mut ord = 0u64;
    for i in 0..n {
        let v = varint::read(buf, pos);
        ord = if i == 0 {
            u64::try_from((own as i64).checked_add(unzigzag(v))?).ok()?
        } else {
            ord.checked_add(v)?.checked_add(1)?
        };
        let meta = if form == 1 {
            u32::try_from(varint::read(buf, pos)).ok()?
        } else {
            all
        };
        if wanted {
            f(Item {
                kind,
                ord: u32::try_from(ord).ok()?,
                meta,
            });
        }
    }
    Some(())
}

/// Walks the entries of a bucket: `f(ordinal, name, body)` until it returns false.
fn walk_bucket(buf: &[u8], first: u32, mut f: impl FnMut(u32, &[u8], &[u8]) -> bool) -> Option<()> {
    let mut name: Vec<u8> = Vec::with_capacity(128);
    let (mut pos, mut ord) = (0usize, first);
    while pos < buf.len() {
        let shared = varint::read(buf, &mut pos) as usize;
        let suffix = varint::read(buf, &mut pos) as usize;
        if shared > name.len() {
            return None;
        }
        name.truncate(shared);
        name.extend_from_slice(buf.get(pos..pos.checked_add(suffix)?)?);
        pos += suffix;
        let len = varint::read(buf, &mut pos) as usize;
        let body = buf.get(pos..pos.checked_add(len)?)?;
        pos += len;
        if !f(ord, &name, body) {
            break;
        }
        ord = ord.checked_add(1)?;
    }
    Some(())
}

/// The ordinal and the body of the entry of `want` in a bucket (`Some(None)`: it has none). Names are
/// not put together: the shared prefix of an entry says how it compares with `want`, unless it ends
/// where `want` and the entry before part.
fn seek_bucket<'b>(buf: &'b [u8], first: u32, want: &[u8]) -> Option<Option<(u32, &'b [u8])>> {
    let (mut pos, mut ord, mut before) = (0usize, first, 0usize);
    // The bytes that `want` shares with the entry before, which is below it.
    let mut same = 0usize;
    while pos < buf.len() {
        let shared = varint::read(buf, &mut pos) as usize;
        let suffix = varint::read(buf, &mut pos) as usize;
        if shared > before {
            return None;
        }
        let tail = buf.get(pos..pos.checked_add(suffix)?)?;
        pos += suffix;
        let len = varint::read(buf, &mut pos) as usize;
        let end = pos.checked_add(len)?;
        if shared < same {
            return Some(None); // it parts from `want` upwards
        }
        if shared == same {
            let rest = &want[same..];
            let n = tail.iter().zip(rest).take_while(|(a, b)| a == b).count();
            match (tail.get(n), rest.get(n)) {
                (None, None) => return Some(Some((ord, buf.get(pos..end)?))),
                (Some(_), None) => return Some(None),
                (Some(a), Some(b)) if a > b => return Some(None),
                _ => same += n,
            }
        }
        before = shared + suffix;
        pos = end;
        ord = ord.checked_add(1)?;
    }
    Some(None)
}

/// Collects what is missing over many reads, so that one round fetches it all.
#[derive(Default)]
struct Gather {
    missing: Plan,
}

impl Gather {
    /// The value, or `None` when its bytes are still to fetch.
    fn take<T>(&mut self, r: Result<T, SourceError>) -> Result<Option<T>, SourceError> {
        match r {
            Ok(v) => Ok(Some(v)),
            Err(SourceError::Missing(rs)) => {
                self.missing.extend(rs);
                Ok(None)
            }
            Err(e) => Err(e),
        }
    }
    fn done(mut self) -> Result<(), SourceError> {
        if self.missing.is_empty() {
            return Ok(());
        }
        self.missing.coalesce(PLAN_GAP);
        Err(SourceError::Missing(self.missing.into_ranges()))
    }
}

/// An edge of a node, as a reader gets it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Neighbor {
    pub kind: String,
    /// The node at the other end.
    pub name: String,
    pub meta: String,
}

/// One page of a node's edges, in (kind, name) order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NeighborPage {
    pub edges: Vec<Neighbor>,
    /// Whether more edges follow the last one.
    pub more: bool,
}

/// The edges of a node by kind, in kind order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub out: Vec<(String, u32)>,
    pub inn: Vec<(String, u32)>,
    /// Whether `inn` leaves out every hidden source. When false it can be too high.
    pub exact: bool,
}

/// What one segment knows about the nodes that a step starts from ([`Edges::starts`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Starts {
    /// The edges of each node in the directions and kinds asked for (0 without an entry).
    pub degrees: Vec<u32>,
}

/// What [`Edges::reach`] found in one segment.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Reached {
    pub nodes: Vec<ReachedNode>,
    /// The kinds that `ReachedNode::kind` numbers, in byte order.
    pub kinds: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReachedNode {
    /// The identity: [`name_hash`].
    pub key: u64,
    pub ord: u32,
    /// Edges that lead here from the start nodes.
    pub paths: u32,
    /// The first of those edges: the start node's position, the direction and the kind.
    pub from: u32,
    pub direction: Direction,
    pub kind: u32,
}

/// The `edges` section over any [`ByteSource`]. `open` reads the header only. Every other call
/// needs the head ([`Edges::plan_head`]) and names every range that its round still needs.
pub struct Edges<S: ByteSource> {
    source: S,
    nodes: u32,
    kinds: u32,
    edges: u64,
    sources: u32,
    buckets: u32,
    metas: u32,
    page_metas: u32,
    dir_off: u64,
    head: Range,
    ids: Range,
    hashes: Range,
    meta_bytes: Range,
    bucket_bytes: Range,
    spill: Range,
}

/// The resident head, held for one call.
struct Head<'a> {
    bytes: Cow<'a, [u8]>,
    dir: usize,
    seps: usize,
}

impl<S: ByteSource> Edges<S> {
    pub fn open(source: S) -> Result<Edges<S>, Error> {
        let h = source.read(Range::new(0, HEADER_LEN))?;
        if !is_edges(&h) {
            return Err(Error::Format(
                "not a thread edges section (bad magic)".into(),
            ));
        }
        let version = u32_at(&h, 8);
        if version != VERSION {
            return Err(Error::Format(format!(
                "unsupported edges version {version} (expected {VERSION})"
            )));
        }
        let (nodes, kinds, edges) = (u32_at(&h, 16), u32_at(&h, 20), u64_at(&h, 24));
        let (sources, buckets) = (u32_at(&h, 32), u32_at(&h, 36));
        let (metas, page_metas) = (u32_at(&h, 40), u32_at(&h, 44));
        let o: Vec<u64> = (0..10).map(|i| u64_at(&h, 48 + 8 * i)).collect();
        drop(h);
        let total = source.len();
        let [kinds_off, dir_off, head_end, ids_off, hashes_off, metas_off, metas_len, buckets_off, spill_off, spill_len] =
            o[..]
        else {
            unreachable!()
        };
        let pages = (metas as u64).div_ceil(page_metas.max(1) as u64);
        let ordered = [
            HEADER_LEN,
            kinds_off,
            dir_off,
            head_end,
            ids_off,
            hashes_off,
            metas_off,
            buckets_off,
            spill_off,
            total,
        ];
        let fits = |from: u64, len: u64, to: u64| from.checked_add(len).is_some_and(|e| e <= to);
        if kinds_off != HEADER_LEN
            || ordered.windows(2).any(|w| w[0] > w[1])
            || !fits(
                dir_off,
                (buckets as u64 + 1).saturating_mul(DIR_ENTRY_LEN),
                head_end,
            )
            || !fits(ids_off, nodes as u64 * 4, hashes_off)
            || !fits(hashes_off, nodes as u64 * 8, metas_off)
            || !fits(metas_off, metas_len, buckets_off)
            || (metas > 0 && (page_metas == 0 || metas_len < (pages + 1) * 8))
            || !fits(spill_off, spill_len, total)
            || (nodes > 0) != (buckets > 0)
            // Each string takes bytes, so a count that its bytes cannot hold is never allocated.
            || metas as u64 > metas_len
            || kinds as u64 > dir_off
        {
            return Err(Error::Format("corrupt edges header".into()));
        }
        Ok(Edges {
            source,
            nodes,
            kinds,
            edges,
            sources,
            buckets,
            metas,
            page_metas,
            dir_off,
            head: Range::span(0, head_end),
            ids: Range::new(ids_off, nodes as u64 * 4),
            hashes: Range::new(hashes_off, nodes as u64 * 8),
            meta_bytes: Range::new(metas_off, metas_len),
            bucket_bytes: Range::span(buckets_off, spill_off),
            spill: Range::new(spill_off, spill_len),
        })
    }

    pub fn source(&self) -> &S {
        &self.source
    }
    /// Edges in the section (each counted once).
    pub fn n(&self) -> u64 {
        self.edges
    }
    pub fn nodes(&self) -> u32 {
        self.nodes
    }
    /// Documents with at least one edge.
    pub fn sources(&self) -> u32 {
        self.sources
    }
    pub fn is_empty(&self) -> bool {
        self.edges == 0
    }
    pub fn nbytes(&self) -> u64 {
        self.source.len()
    }
    pub fn head_nbytes(&self) -> u64 {
        self.head.len
    }
    pub fn meta_json(&self) -> String {
        meta_json(
            self.nodes,
            self.sources,
            self.edges,
            self.head.len,
            self.nbytes(),
        )
    }

    /// The header, the kinds and the directory: one range that a host fetches once and keeps.
    pub fn plan_head(&self) -> Plan {
        Plan::from(vec![self.head]).absolute(&self.source)
    }

    fn corrupt(&self, r: Range) -> SourceError {
        SourceError::OutOfBounds(self.source.to_absolute(r))
    }

    fn head(&self) -> Result<Head<'_>, SourceError> {
        let dir = self.dir_off as usize;
        Ok(Head {
            bytes: self.source.read(self.head)?,
            dir,
            seps: dir + (self.buckets as usize + 1) * DIR_ENTRY_LEN as usize,
        })
    }

    fn bucket(&self, h: &Head<'_>, i: usize) -> Result<(Range, u32), SourceError> {
        let o = h.dir + i * DIR_ENTRY_LEN as usize;
        let (a, b) = (u64_at(&h.bytes, o), u64_at(&h.bytes, o + 16));
        if a > b || b > self.bucket_bytes.len {
            return Err(self.corrupt(self.head));
        }
        Ok((
            Range::span(self.bucket_bytes.offset + a, self.bucket_bytes.offset + b),
            u32_at(&h.bytes, o + 8),
        ))
    }

    fn separator<'h>(&self, h: &'h Head<'_>, i: usize) -> Result<&'h [u8], SourceError> {
        let o = h.dir + i * DIR_ENTRY_LEN as usize + 12;
        let (a, b) = (
            u32_at(&h.bytes, o) as usize,
            u32_at(&h.bytes, o + 16) as usize,
        );
        if a > b {
            return Err(self.corrupt(self.head));
        }
        h.bytes
            .get(h.seps + a..h.seps + b)
            .ok_or_else(|| self.corrupt(self.head))
    }

    /// The bucket that holds `name` if any does (there is at least one).
    fn bucket_of_name(&self, h: &Head<'_>, name: &[u8]) -> Result<usize, SourceError> {
        let (mut lo, mut hi) = (1usize, self.buckets as usize);
        while lo < hi {
            let mid = (lo + hi) / 2;
            if self.separator(h, mid)? <= name {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        Ok(lo - 1)
    }

    fn bucket_of_ord(&self, h: &Head<'_>, ord: u32) -> Result<usize, SourceError> {
        if ord >= self.nodes {
            return Err(self.corrupt(self.head));
        }
        let (mut lo, mut hi) = (1usize, self.buckets as usize);
        while lo < hi {
            let mid = (lo + hi) / 2;
            if u32_at(&h.bytes, h.dir + mid * DIR_ENTRY_LEN as usize + 8) <= ord {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        Ok(lo - 1)
    }

    /// The kinds, in byte order.
    pub fn kinds(&self) -> Result<Vec<String>, SourceError> {
        let h = self.head()?;
        let buf = &h.bytes[HEADER_LEN as usize..h.dir];
        let mut pos = 0;
        let mut out = Vec::with_capacity(self.kinds.min(1 << 16) as usize);
        for _ in 0..self.kinds {
            let len = varint::read(buf, &mut pos) as usize;
            let s = pos
                .checked_add(len)
                .and_then(|e| buf.get(pos..e))
                .and_then(|b| std::str::from_utf8(b).ok())
                .ok_or_else(|| self.corrupt(self.head))?;
            out.push(s.to_string());
            pos += len;
        }
        Ok(out)
    }

    /// The entry of each name (`None`: the segment has no such node). One round.
    fn find(&self, names: &[&str]) -> Result<Vec<Option<Node>>, SourceError> {
        let mut out: Vec<Option<Node>> = vec![None; names.len()];
        if self.nodes == 0 || names.is_empty() {
            return Ok(out);
        }
        let h = self.head()?;
        let mut order: Vec<usize> = (0..names.len()).collect();
        order.sort_unstable_by_key(|&i| names[i].as_bytes());
        // All buckets first: with one of them missing, this is called again, and no entry was read in vain.
        let mut g = Gather::default();
        let mut buckets = Vec::new();
        let mut j = 0;
        while j < order.len() {
            let b = self.bucket_of_name(&h, names[order[j]].as_bytes())?;
            let end = if b + 1 < self.buckets as usize {
                let next = self.separator(&h, b + 1)?;
                j + order[j..].partition_point(|&i| names[i].as_bytes() < next)
            } else {
                order.len()
            };
            let (r, first) = self.bucket(&h, b)?;
            let end = end.max(j + 1);
            if let Some(buf) = g.take(self.source.read(r))? {
                buckets.push((buf, r, first, j..end));
            }
            j = end;
        }
        g.done()?;
        for (buf, r, first, at) in &buckets {
            for &i in &order[at.clone()] {
                let entry = seek_bucket(buf, *first, names[i].as_bytes());
                if let Some((ord, body)) = entry.ok_or_else(|| self.corrupt(*r))? {
                    out[i] = Some(parse_node(ord, body).ok_or_else(|| self.corrupt(*r))?);
                }
            }
        }
        Ok(out)
    }

    /// The name of each ordinal. One round.
    pub fn names(&self, ords: &[u32]) -> Result<Vec<String>, SourceError> {
        let mut out = vec![String::new(); ords.len()];
        if ords.is_empty() {
            return Ok(out);
        }
        let h = self.head()?;
        let mut order: Vec<usize> = (0..ords.len()).collect();
        order.sort_unstable_by_key(|&i| ords[i]);
        let mut g = Gather::default();
        let mut j = 0;
        while j < order.len() {
            let b = self.bucket_of_ord(&h, ords[order[j]])?;
            let (r, first) = self.bucket(&h, b)?;
            let (_, next) = if b + 1 < self.buckets as usize {
                self.bucket(&h, b + 1)?
            } else {
                (r, self.nodes)
            };
            let end = j + order[j..].partition_point(|&i| ords[i] < next);
            if let Some(buf) = g.take(self.source.read(r))? {
                let mut k = j;
                let mut ok = true;
                walk_bucket(&buf, first, |ord, name, _| {
                    while k < end && ords[order[k]] == ord {
                        match std::str::from_utf8(name) {
                            Ok(s) => out[order[k]] = s.to_string(),
                            Err(_) => ok = false,
                        }
                        k += 1;
                    }
                    k < end
                })
                .filter(|_| ok && k == end)
                .ok_or_else(|| self.corrupt(r))?;
            }
            j = end.max(j + 1);
        }
        g.done()?;
        Ok(out)
    }

    /// The first ordinal whose name is above `name`.
    fn above(&self, name: &str) -> Result<u32, SourceError> {
        if self.nodes == 0 {
            return Ok(0);
        }
        let h = self.head()?;
        let b = self.bucket_of_name(&h, name.as_bytes())?;
        let (r, first) = self.bucket(&h, b)?;
        let buf = self.source.read(r)?;
        let mut at = first;
        walk_bucket(&buf, first, |ord, n, _| {
            if n <= name.as_bytes() {
                at = ord + 1;
            }
            n <= name.as_bytes()
        })
        .ok_or_else(|| self.corrupt(r))?;
        Ok(at)
    }

    /// Fixed-size rows of a column by ascending ordinal; `f(position, bytes)`.
    fn column(
        &self,
        col: Range,
        width: u64,
        ords: &[u32],
        mut f: impl FnMut(usize, &[u8]),
    ) -> Result<(), SourceError> {
        let mut g = Gather::default();
        for (i, &o) in ords.iter().enumerate() {
            let r = Range::new(col.offset + o as u64 * width, width);
            if r.end() > col.end() {
                return Err(self.corrupt(r));
            }
            if let Some(b) = g.take(self.source.read(r))? {
                f(i, &b);
            }
        }
        g.done()
    }

    /// The meta strings (1-based ordinals, 0 = none). Two rounds: the page offsets, the pages.
    fn meta_strings(&self, wanted: &[u32]) -> Result<HashMap<u32, String>, SourceError> {
        let mut want: Vec<u32> = wanted.iter().copied().filter(|&m| m > 0).collect();
        want.sort_unstable();
        want.dedup();
        let mut out = HashMap::with_capacity(want.len());
        if want.is_empty() {
            return Ok(out);
        }
        if *want.last().unwrap() > self.metas {
            return Err(self.corrupt(self.meta_bytes));
        }
        let pages = (self.metas as u64).div_ceil(self.page_metas as u64);
        let base = self.meta_bytes.offset + (pages + 1) * 8;
        let mut g = Gather::default();
        for run in want.chunk_by(|a, b| (a - 1) / self.page_metas == (b - 1) / self.page_metas) {
            let page = ((run[0] - 1) / self.page_metas) as u64;
            let at = Range::new(self.meta_bytes.offset + page * 8, 16);
            let Some(o) = g.take(self.source.read(at))? else {
                continue;
            };
            let (a, b) = (u64_at(&o, 0), u64_at(&o, 8));
            if a > b || b > self.meta_bytes.end() - base {
                return Err(self.corrupt(at));
            }
            let r = Range::span(base + a, base + b);
            let Some(buf) = g.take(self.source.read(r))? else {
                continue;
            };
            let (mut pos, mut m) = (0, page as u32 * self.page_metas + 1);
            let last = *run.last().unwrap();
            while m <= last {
                let len = varint::read(&buf, &mut pos) as usize;
                let s = pos
                    .checked_add(len)
                    .and_then(|e| buf.get(pos..e))
                    .and_then(|b| std::str::from_utf8(b).ok())
                    .ok_or_else(|| self.corrupt(r))?;
                if run.binary_search(&m).is_ok() {
                    out.insert(m, s.to_string());
                }
                pos += len;
                m += 1;
            }
        }
        g.done()?;
        Ok(out)
    }

    /// The edges of one side of a node from `from` (kind, ordinal) on, at least `take` of them
    /// when there are as many, and whether the list goes on after them.
    fn list(
        &self,
        node: &Node,
        d: Direction,
        want: &dyn Fn(u32) -> bool,
        from: (u32, u32),
        take: usize,
    ) -> Result<(Vec<Item>, bool), SourceError> {
        let mut items = Vec::new();
        let mut push = |i: Item| {
            if (i.kind, i.ord) >= from && i.ord < self.nodes {
                items.push(i)
            }
        };
        match node.side(d) {
            Side::Empty => Ok((items, false)),
            Side::Inline { at, .. } => {
                let buf = &node.body[at.clone()];
                let mut pos = 0;
                while pos < buf.len() {
                    read_group(buf, &mut pos, node.ord, want, &mut push)
                        .ok_or_else(|| self.corrupt(self.bucket_bytes))?;
                }
                Ok((items, false))
            }
            Side::Spilled {
                at, blocks, edges, ..
            } => {
                if at.end() > self.spill.len {
                    return Err(self.corrupt(self.bucket_bytes));
                }
                let list = at.shifted(self.spill.offset);
                let table = Range::new(list.offset, *blocks as u64 * BLOCK_ENTRY_LEN);
                if list.len <= WHOLE_LIST_BYTES && take >= *edges as usize {
                    self.source.read(list)?;
                }
                let t = self.source.read(table)?;
                let row = |i: usize| {
                    let o = i * BLOCK_ENTRY_LEN as usize;
                    (u32_at(&t, o), u32_at(&t, o + 4))
                };
                let off = |i: usize| match i < *blocks as usize {
                    true => u32_at(&t, i * BLOCK_ENTRY_LEN as usize + 12) as u64,
                    false => list.len,
                };
                // The block before the first one that starts after `from` can hold it.
                let (mut lo, mut hi) = (0usize, *blocks as usize);
                while lo < hi {
                    let mid = (lo + hi) / 2;
                    if row(mid) <= from {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                let mut g = Gather::default();
                let mut have = 0usize;
                let mut more = false;
                for i in lo.saturating_sub(1)..*blocks as usize {
                    if !want(row(i).0) {
                        continue;
                    }
                    if have >= take {
                        more = true;
                        break;
                    }
                    let (a, b) = (off(i), off(i + 1));
                    if a > b || b > list.len {
                        return Err(self.corrupt(table));
                    }
                    let r = Range::span(list.offset + a, list.offset + b);
                    // The first block can start before `from`: count only the next ones.
                    if row(i) >= from {
                        have += u32_at(&t, i * BLOCK_ENTRY_LEN as usize + 8) as usize;
                    }
                    if let Some(buf) = g.take(self.source.read(r))? {
                        read_group(&buf, &mut 0, node.ord, want, &mut push)
                            .ok_or_else(|| self.corrupt(r))?;
                    }
                }
                g.done()?;
                Ok((items, more))
            }
        }
    }

    /// Which kinds (by ordinal) a filter takes; `None` takes all.
    fn kind_filter(
        &self,
        kinds: &[String],
        filter: Option<&[&str]>,
    ) -> Result<Option<Vec<bool>>, SourceError> {
        Ok(filter.map(|f| kinds.iter().map(|k| f.contains(&k.as_str())).collect()))
    }

    /// Drops the in-edges whose source is hidden: items are `(position, item)`.
    fn live_sources(
        &self,
        ords: impl Iterator<Item = u32>,
        hidden: &Tombstones,
    ) -> Result<HashSet<u32>, SourceError> {
        let mut all: Vec<u32> = ords.collect();
        all.sort_unstable();
        all.dedup();
        let mut live = HashSet::with_capacity(all.len());
        self.column(self.ids, 4, &all, |i, b| {
            if !hidden.contains(u32_at(b, 0)) {
                live.insert(all[i]);
            }
        })?;
        Ok(live)
    }

    /// The edges of each node in direction `d`, in (kind, name) order: at most `limit`, of the
    /// given kinds, after the edge `after` (kind, name). Edges of `hidden` documents are left
    /// out. Rounds: the entries; a long list's table, then its blocks; the other nodes' names;
    /// the metas.
    pub fn neighbors(
        &self,
        names: &[&str],
        d: Direction,
        filter: Option<&[&str]>,
        after: Option<(&str, &str)>,
        limit: usize,
        hidden: Option<&Tombstones>,
    ) -> Result<Vec<NeighborPage>, SourceError> {
        let hidden = hidden.filter(|t| !t.is_empty());
        let mut pages = vec![NeighborPage::default(); names.len()];
        if self.nodes == 0 || names.is_empty() || limit == 0 {
            return Ok(pages);
        }
        let kinds = self.kinds()?;
        let takes = self.kind_filter(&kinds, filter)?;
        let want = |k: u32| match &takes {
            Some(t) => t.get(k as usize).copied().unwrap_or(false),
            None => (k as usize) < kinds.len(),
        };
        let from = match after {
            None => (0, 0),
            Some((k, n)) => match kinds.binary_search_by(|x| x.as_str().cmp(k)) {
                Ok(i) => (i as u32, self.above(n)?),
                Err(i) => (i as u32, 0),
            },
        };
        let found = self.find(names)?;
        let mut g = Gather::default();
        let mut lists: Vec<(Vec<Item>, bool)> = vec![Default::default(); names.len()];
        for (i, node) in found.iter().enumerate() {
            let Some(node) = node else { continue };
            if d == Direction::Out && hidden.zip(node.id).is_some_and(|(t, id)| t.contains(id)) {
                continue;
            }
            let one = || -> Result<(Vec<Item>, bool), SourceError> {
                let mut take = limit + 1;
                loop {
                    let (mut items, more) = self.list(node, d, &want, from, take)?;
                    if let (Direction::In, Some(t)) = (d, hidden) {
                        let live = self.live_sources(items.iter().map(|i| i.ord), t)?;
                        items.retain(|i| live.contains(&i.ord));
                    }
                    if items.len() > limit || !more {
                        let more = items.len() > limit;
                        items.truncate(limit);
                        return Ok((items, more));
                    }
                    // Each time around is two rounds that wait for each other, so few and large ones.
                    take = take.saturating_mul(16);
                }
            };
            if let Some(l) = g.take(one())? {
                lists[i] = l;
            }
        }
        g.done()?;
        let all: Vec<Item> = lists.iter().flat_map(|l| l.0.iter().copied()).collect();
        let mut g = Gather::default();
        let ords: Vec<u32> = all.iter().map(|i| i.ord).collect();
        let others = g.take(self.names(&ords))?;
        let metas = g.take(self.meta_strings(&all.iter().map(|i| i.meta).collect::<Vec<_>>()))?;
        g.done()?;
        let (mut others, metas) = (others.unwrap().into_iter(), metas.unwrap());
        for (page, (items, more)) in pages.iter_mut().zip(&lists) {
            page.more = *more;
            page.edges = items
                .iter()
                .map(|i| Neighbor {
                    kind: kinds[i.kind as usize].clone(),
                    name: others.next().unwrap(),
                    meta: metas.get(&i.meta).cloned().unwrap_or_default(),
                })
                .collect();
        }
        Ok(pages)
    }

    /// The edges per kind of one side of a node. Needs no list.
    fn side_counts(&self, node: &Node, d: Direction) -> Result<Vec<(u32, u32)>, SourceError> {
        match node.side(d) {
            Side::Empty => Ok(Vec::new()),
            Side::Spilled { counts, .. } => Ok(counts.clone()),
            Side::Inline { at, .. } => {
                let buf = &node.body[at.clone()];
                let (mut pos, mut out) = (0, Vec::<(u32, u32)>::new());
                while pos < buf.len() {
                    read_group(
                        buf,
                        &mut pos,
                        node.ord,
                        &|_| true,
                        &mut |i| match out.last_mut() {
                            Some((k, n)) if *k == i.kind => *n += 1,
                            _ => out.push((i.kind, 1)),
                        },
                    )
                    .ok_or_else(|| self.corrupt(self.bucket_bytes))?;
                }
                Ok(out)
            }
        }
    }

    /// How many edges of each kind every node has (`None`: no entry here). One round: a hub costs
    /// what any node costs. The edges in of `hidden` documents are still counted then, which
    /// `Counts::exact` says; with `exact` their lists are read and they are left out.
    pub fn counts(
        &self,
        names: &[&str],
        hidden: Option<&Tombstones>,
        exact: bool,
    ) -> Result<Vec<Option<Counts>>, SourceError> {
        let hidden = hidden.filter(|t| !t.is_empty());
        if self.nodes == 0 {
            return Ok(vec![None; names.len()]);
        }
        let kinds = self.kinds()?;
        let named = |c: Vec<(u32, u32)>| -> Result<Vec<(String, u32)>, SourceError> {
            c.into_iter()
                .map(|(k, n)| {
                    let k = kinds
                        .get(k as usize)
                        .ok_or_else(|| self.corrupt(self.bucket_bytes))?;
                    Ok((k.clone(), n))
                })
                .collect()
        };
        let mut g = Gather::default();
        let mut out = Vec::with_capacity(names.len());
        for node in self.find(names)? {
            let Some(node) = node else {
                out.push(None);
                continue;
            };
            let gone = hidden.zip(node.id).is_some_and(|(t, id)| t.contains(id));
            let mut c = Counts {
                out: match gone {
                    true => Vec::new(),
                    false => named(self.side_counts(&node, Direction::Out)?)?,
                },
                inn: Vec::new(),
                exact: true,
            };
            match hidden {
                Some(t) if exact => {
                    let one = || -> Result<Vec<(u32, u32)>, SourceError> {
                        let (items, _) =
                            self.list(&node, Direction::In, &|_| true, (0, 0), usize::MAX)?;
                        let live = self.live_sources(items.iter().map(|i| i.ord), t)?;
                        let mut by: Vec<(u32, u32)> = Vec::new();
                        for i in items.iter().filter(|i| live.contains(&i.ord)) {
                            match by.last_mut() {
                                Some((k, n)) if *k == i.kind => *n += 1,
                                _ => by.push((i.kind, 1)),
                            }
                        }
                        Ok(by)
                    };
                    if let Some(by) = g.take(one())? {
                        c.inn = named(by)?;
                    }
                }
                _ => {
                    c.inn = named(self.side_counts(&node, Direction::In)?)?;
                    c.exact = hidden.is_none() || c.inn.is_empty();
                }
            }
            out.push(Some(c));
        }
        g.done()?;
        Ok(out)
    }

    /// The edges of each node in the given directions and kinds, as one number a node, without those
    /// of `hidden` documents. Only a list of edges in that is longer than four times `max_degree` is
    /// not read for that: its number can be too high. Rounds: the entries; with hidden documents,
    /// the lists and then the ids of their sources, which [`Edges::reach`] needs too.
    pub fn starts(
        &self,
        names: &[&str],
        directions: &[Direction],
        filter: Option<&[&str]>,
        hidden: Option<&Tombstones>,
        max_degree: u32,
    ) -> Result<Starts, SourceError> {
        let hidden = hidden.filter(|t| !t.is_empty());
        if self.nodes == 0 {
            return Ok(Starts {
                degrees: vec![0; names.len()],
            });
        }
        let takes = match filter {
            Some(_) => self.kind_filter(&self.kinds()?, filter)?,
            None => None,
        };
        let want = |k: u32| match &takes {
            Some(t) => t.get(k as usize).copied().unwrap_or(false),
            None => true,
        };
        let mut g = Gather::default();
        let mut out = Starts::default();
        for node in self.find(names)? {
            let mut n = 0u32;
            for &d in directions {
                let Some(node) = &node else { break };
                let gone = hidden.zip(node.id).is_some_and(|(t, id)| t.contains(id));
                if d == Direction::Out && gone {
                    continue;
                }
                let all = match (&takes, node.side(d)) {
                    (_, Side::Empty) => 0,
                    (None, Side::Inline { edges, .. } | Side::Spilled { edges, .. }) => *edges,
                    (Some(_), _) => (self.side_counts(node, d)?.iter())
                        .filter(|(k, _)| want(*k))
                        .map(|(_, n)| n)
                        .sum(),
                };
                n = n.saturating_add(match hidden {
                    Some(t) if d == Direction::In && all > 0 && all / 4 <= max_degree => {
                        let live = || -> Result<u32, SourceError> {
                            let (items, _) = self.list(node, d, &want, (0, 0), usize::MAX)?;
                            let live = self.live_sources(items.iter().map(|i| i.ord), t)?;
                            Ok(items.iter().filter(|i| live.contains(&i.ord)).count() as u32)
                        };
                        g.take(live())?.unwrap_or(0)
                    }
                    _ => all,
                });
            }
            out.degrees.push(n);
        }
        g.done()?;
        Ok(out)
    }

    /// Every node one edge away from the start nodes, each once, with how many edges lead to it.
    /// Names are not read: a node comes with its hash, which is its identity in every segment.
    /// Rounds: the entries; the long lists; the columns.
    pub fn reach(
        &self,
        names: &[&str],
        directions: &[Direction],
        filter: Option<&[&str]>,
        hidden: Option<&Tombstones>,
    ) -> Result<Reached, SourceError> {
        let hidden = hidden.filter(|t| !t.is_empty());
        if self.nodes == 0 || names.is_empty() {
            return Ok(Reached::default());
        }
        let kinds = self.kinds()?;
        let takes = self.kind_filter(&kinds, filter)?;
        let want = |k: u32| match &takes {
            Some(t) => t.get(k as usize).copied().unwrap_or(false),
            None => (k as usize) < kinds.len(),
        };
        let found = self.find(names)?;
        let mut g = Gather::default();
        // (ordinal, start, direction, kind): sorted, the first of a node is the edge to report.
        let mut hits: Vec<(u32, u32, Direction, u32)> = Vec::new();
        for (i, node) in found.iter().enumerate() {
            let Some(node) = node else { continue };
            for &d in directions {
                if d == Direction::Out && hidden.zip(node.id).is_some_and(|(t, id)| t.contains(id))
                {
                    continue;
                }
                if let Some((items, _)) = g.take(self.list(node, d, &want, (0, 0), usize::MAX))? {
                    hits.extend(items.iter().map(|e| (e.ord, i as u32, d, e.kind)));
                }
            }
        }
        g.done()?;
        let mut g = Gather::default();
        if let Some(t) = hidden {
            let sources = hits
                .iter()
                .filter(|h| h.2 == Direction::In)
                .map(|h| h.0)
                .collect::<Vec<_>>();
            if let Some(live) = g.take(self.live_sources(sources.into_iter(), t))? {
                hits.retain(|h| h.2 == Direction::Out || live.contains(&h.0));
            }
        }
        hits.sort_unstable();
        let mut nodes: Vec<ReachedNode> = Vec::new();
        for &(ord, from, direction, kind) in &hits {
            match nodes.last_mut() {
                Some(n) if n.ord == ord => n.paths += 1,
                _ => nodes.push(ReachedNode {
                    key: 0,
                    ord,
                    paths: 1,
                    from,
                    direction,
                    kind,
                }),
            }
        }
        let ords: Vec<u32> = nodes.iter().map(|n| n.ord).collect();
        g.take(self.column(self.hashes, 8, &ords, |i, b| nodes[i].key = u64_at(b, 0)))?;
        g.done()?;
        Ok(Reached { nodes, kinds })
    }
}

// ---- traversal -------------------------------------------------------------------------------------

/// The bounds of a [`Traversal`].
#[derive(Clone, Debug, PartialEq)]
pub struct TraverseOptions {
    pub steps: u32,
    /// Nodes returned for each step: those that most edges lead to.
    pub limit: usize,
    /// Nodes that the next step starts from: those that most edges lead to.
    pub max_frontier: usize,
    /// A node with more edges than this (in the directions and kinds asked for) is returned but
    /// not followed.
    pub max_degree: u32,
}

impl Default for TraverseOptions {
    fn default() -> Self {
        TraverseOptions {
            steps: 1,
            limit: 100,
            max_frontier: 1000,
            max_degree: 1000,
        }
    }
}

/// A node that a traversal reached.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraversedNode {
    pub name: String,
    /// The step that first reached it (from 1).
    pub step: u32,
    /// Edges that lead to it from the nodes that this step started from.
    pub paths: u32,
    /// The first of those edges.
    pub from: String,
    pub direction: Direction,
    pub kind: String,
}

/// What one step did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepStats {
    /// Nodes that the step started from.
    pub frontier: u32,
    /// Of those, the ones with too many edges to follow.
    pub stopped: u32,
    /// Edges followed.
    pub edges: u64,
    /// New nodes found.
    pub reached: u32,
}

/// The result of a [`Traversal`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Traversed {
    /// By step; in a step, the nodes that most edges lead to first.
    pub nodes: Vec<TraversedNode>,
    /// Nodes that were not followed, with their edges.
    pub stopped: Vec<(String, u32)>,
    pub steps: Vec<StepStats>,
}

#[derive(Clone, Debug)]
struct Candidate {
    paths: u32,
    from: u32,
    direction: Direction,
    kind: u32,
    segment: u32,
    ord: u32,
}

/// A breadth-first walk over the edges of an index, whatever the number of its segments. It reads
/// nothing itself: the host asks each segment and gives the answers back, so the segments of a
/// step run side by side. For each step:
///
/// 1. [`frontier`](Self::frontier): the names to start from. Ask every segment for their
///    [`Edges::starts`] and give each answer to [`add_starts`](Self::add_starts).
/// 2. [`follow`](Self::follow): the names to follow. Ask every segment for [`Edges::reach`]
///    and give each answer to [`absorb`](Self::absorb).
/// 3. [`close_step`](Self::close_step), then for each segment the names of
///    [`wanted`](Self::wanted) to [`set_names`](Self::set_names).
/// 4. [`next_step`](Self::next_step): whether there is another step.
///
/// [`finish`](Self::finish) gives the result. [`traverse`] does all this over sources in memory.
pub struct Traversal {
    opts: TraverseOptions,
    step: u32,
    frontier: Vec<String>,
    degrees: Vec<u32>,
    following: Vec<u32>,
    visited: HashSet<u64>,
    found: HashMap<u64, Candidate>,
    kinds: Interner,
    kind_names: Vec<String>,
    /// The nodes of the closed step, best first, and their names.
    ranked: Vec<Candidate>,
    names: Vec<String>,
    stats: StepStats,
    result: Traversed,
}

impl Traversal {
    pub fn new(seeds: &[&str], opts: TraverseOptions) -> Traversal {
        let mut seen = HashSet::new();
        let frontier: Vec<String> = seeds
            .iter()
            .filter(|s| seen.insert(**s))
            .map(|s| s.to_string())
            .collect();
        // A node has one identity for the whole walk, the same for any number of segments: its hash.
        let visited = frontier.iter().map(|n| name_hash(n.as_bytes())).collect();
        Traversal {
            degrees: vec![0; frontier.len()],
            frontier,
            opts,
            step: 1,
            following: Vec::new(),
            visited,
            found: HashMap::new(),
            kinds: Interner::default(),
            kind_names: Vec::new(),
            ranked: Vec::new(),
            names: Vec::new(),
            stats: StepStats::default(),
            result: Traversed::default(),
        }
    }

    pub fn frontier(&self) -> &[String] {
        &self.frontier
    }

    pub fn add_starts(&mut self, s: &Starts) {
        for (d, x) in self.degrees.iter_mut().zip(&s.degrees) {
            *d = d.saturating_add(*x);
        }
    }

    /// The names to follow: those with at most `max_degree` edges.
    pub fn follow(&mut self) -> Vec<String> {
        self.following.clear();
        self.stats = StepStats {
            frontier: self.frontier.len() as u32,
            ..StepStats::default()
        };
        for (i, (name, &d)) in self.frontier.iter().zip(&self.degrees).enumerate() {
            if d > self.opts.max_degree {
                self.stats.stopped += 1;
                self.result.stopped.push((name.clone(), d));
            } else {
                self.following.push(i as u32);
            }
        }
        self.following
            .iter()
            .map(|&i| self.frontier[i as usize].clone())
            .collect()
    }

    /// Takes the answer of segment number `segment` for the names of [`follow`](Self::follow).
    pub fn absorb(&mut self, segment: usize, r: &Reached) {
        let kinds: Vec<u32> = r
            .kinds
            .iter()
            .map(|k| {
                let i = self.kinds.intern(k.as_bytes());
                if i as usize == self.kind_names.len() {
                    self.kind_names.push(k.clone());
                }
                i
            })
            .collect();
        for n in &r.nodes {
            self.stats.edges += n.paths as u64;
            let c = Candidate {
                paths: n.paths,
                from: self.following[n.from as usize],
                direction: n.direction,
                kind: kinds[n.kind as usize],
                segment: segment as u32,
                ord: n.ord,
            };
            let names = &self.kind_names;
            self.found
                .entry(n.key)
                .and_modify(|x| {
                    let rank = |c: &Candidate| (c.from, c.direction, &names[c.kind as usize]);
                    let paths = x.paths + c.paths;
                    if rank(&c) < rank(x) {
                        *x = c.clone();
                    }
                    x.paths = paths;
                })
                .or_insert(c);
        }
    }

    /// Ends the step: ranks what it found and decides which names are needed. Nodes with the same
    /// number of paths are in the order of their hash, which does not depend on the segments.
    pub fn close_step(&mut self) {
        let mut new: Vec<(u64, Candidate)> = self
            .found
            .drain()
            .filter(|(k, _)| !self.visited.contains(k))
            .collect();
        new.sort_unstable_by(|a, b| b.1.paths.cmp(&a.1.paths).then(a.0.cmp(&b.0)));
        self.stats.reached = new.len() as u32;
        let keep = match self.step < self.opts.steps {
            true => self.opts.limit.max(self.opts.max_frontier),
            false => self.opts.limit,
        };
        self.visited.extend(new.iter().map(|(k, _)| *k));
        new.truncate(keep);
        self.ranked = new.into_iter().map(|(_, c)| c).collect();
        self.names = vec![String::new(); self.ranked.len()];
    }

    /// The ordinals in segment number `segment` whose names the walk needs.
    pub fn wanted(&self, segment: usize) -> Vec<u32> {
        self.ranked
            .iter()
            .filter(|c| c.segment as usize == segment)
            .map(|c| c.ord)
            .collect()
    }

    /// The names of [`wanted`](Self::wanted), in its order.
    pub fn set_names(&mut self, segment: usize, names: Vec<String>) {
        let slots = self
            .ranked
            .iter()
            .enumerate()
            .filter(|(_, c)| c.segment as usize == segment)
            .map(|(i, _)| i);
        for (i, n) in slots.zip(names) {
            self.names[i] = n;
        }
    }

    /// Records the step; true when there is another one to do.
    pub fn next_step(&mut self) -> bool {
        let mut best: Vec<_> = (self.ranked.iter().zip(&self.names))
            .take(self.opts.limit)
            .collect();
        best.sort_by(|(a, x), (b, y)| b.paths.cmp(&a.paths).then_with(|| x.cmp(y)));
        for (c, name) in best {
            self.result.nodes.push(TraversedNode {
                name: name.clone(),
                step: self.step,
                paths: c.paths,
                from: self.frontier[c.from as usize].clone(),
                direction: c.direction,
                kind: self.kind_names[c.kind as usize].clone(),
            });
        }
        self.result.steps.push(self.stats);
        self.frontier = std::mem::take(&mut self.names);
        self.frontier.truncate(self.opts.max_frontier);
        self.degrees = vec![0; self.frontier.len()];
        self.ranked.clear();
        self.step += 1;
        self.step <= self.opts.steps && !self.frontier.is_empty()
    }

    pub fn finish(self) -> Traversed {
        self.result
    }
}

/// Walks the edges of segments that are in memory (each with the documents hidden in it).
pub fn traverse<S: ByteSource>(
    segments: &[(&Edges<S>, Option<&Tombstones>)],
    seeds: &[&str],
    directions: &[Direction],
    filter: Option<&[&str]>,
    opts: TraverseOptions,
) -> Result<Traversed, SourceError> {
    let mut t = Traversal::new(seeds, opts.clone());
    loop {
        let starts: Vec<Starts> = {
            let names: Vec<&str> = t.frontier().iter().map(String::as_str).collect();
            segments
                .iter()
                .map(|(e, hidden)| e.starts(&names, directions, filter, *hidden, opts.max_degree))
                .collect::<Result<_, _>>()?
        };
        for s in &starts {
            t.add_starts(s);
        }
        let follow = t.follow();
        let names: Vec<&str> = follow.iter().map(String::as_str).collect();
        for (i, (e, hidden)) in segments.iter().enumerate() {
            let r = e.reach(&names, directions, filter, *hidden)?;
            t.absorb(i, &r);
        }
        t.close_step();
        for (i, (e, _)) in segments.iter().enumerate() {
            let names = e.names(&t.wanted(i))?;
            t.set_names(i, names);
        }
        if !t.next_step() {
            return Ok(t.finish());
        }
    }
}

// ---- merging ---------------------------------------------------------------------------------------

/// A whole section walked entry by entry.
struct Cursor<'a> {
    buf: &'a [u8],
    /// Offsets where a bucket starts (the name restarts there by itself: shared = 0).
    pos: usize,
    ord: u32,
    name: Vec<u8>,
    body: &'a [u8],
    done: bool,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Cursor<'a> {
        Cursor {
            buf,
            pos: 0,
            ord: u32::MAX,
            name: Vec::new(),
            body: &[],
            done: false,
        }
    }
    fn advance(&mut self, nodes: u32) -> Option<()> {
        self.ord = self.ord.wrapping_add(1);
        if self.ord >= nodes {
            self.done = true;
            return Some(());
        }
        let shared = varint::read(self.buf, &mut self.pos) as usize;
        let suffix = varint::read(self.buf, &mut self.pos) as usize;
        if shared > self.name.len() {
            return None;
        }
        self.name.truncate(shared);
        self.name
            .extend_from_slice(self.buf.get(self.pos..self.pos.checked_add(suffix)?)?);
        self.pos += suffix;
        let len = varint::read(self.buf, &mut self.pos) as usize;
        self.body = self.buf.get(self.pos..self.pos.checked_add(len)?)?;
        self.pos += len;
        Some(())
    }
}

/// The sorted union of string tables, without the strings that nothing uses, and for each table
/// its number -> the union's.
fn union_tables<'t>(
    tables: &'t [Vec<String>],
    used: &[Vec<bool>],
) -> (Vec<&'t [u8]>, Vec<Vec<u32>>) {
    let mut all: Vec<&[u8]> = tables
        .iter()
        .zip(used)
        .flat_map(|(t, u)| t.iter().zip(u).filter(|(_, u)| **u))
        .map(|(s, _)| s.as_bytes())
        .collect();
    all.sort_unstable();
    all.dedup();
    let maps = tables
        .iter()
        .map(|t| {
            t.iter()
                .map(|s| all.binary_search(&s.as_bytes()).unwrap_or(0) as u32)
                .collect()
        })
        .collect();
    (all, maps)
}

/// Merges sections (**oldest first**, each with the documents hidden in it) into one. The edges
/// of a hidden document go; of a source that is live in two inputs, the newest copy counts. The
/// result is the one that a build from the live edges gives.
pub fn merge<S: ByteSource>(inputs: &[(&Edges<S>, Option<&Tombstones>)]) -> Result<Vec<u8>, Error> {
    let corrupt = || bad("corrupt section");
    let n = inputs.len();
    let bufs: Vec<Cow<'_, [u8]>> = inputs
        .iter()
        .map(|(e, _)| e.source.read(e.bucket_bytes))
        .collect::<Result<_, _>>()?;
    // 1. The union of the names, and the one input that each source is live in.
    let mut union: Vec<Vec<u32>> = inputs
        .iter()
        .map(|(e, _)| Vec::with_capacity(e.nodes as usize))
        .collect();
    let mut live: Vec<Vec<bool>> = inputs
        .iter()
        .map(|(e, _)| vec![false; e.nodes as usize])
        .collect();
    let mut total = 0u32;
    {
        let mut cur: Vec<Cursor<'_>> = bufs.iter().map(|b| Cursor::new(b)).collect();
        for (c, (e, _)) in cur.iter_mut().zip(inputs) {
            c.advance(e.nodes).ok_or_else(corrupt)?;
        }
        let mut at: Vec<usize> = Vec::with_capacity(n);
        loop {
            at.clear();
            for i in (0..n).filter(|&i| !cur[i].done) {
                match at.first().map(|&b| cur[i].name.cmp(&cur[b].name)) {
                    Some(std::cmp::Ordering::Greater) => {}
                    Some(std::cmp::Ordering::Equal) => at.push(i),
                    _ => {
                        at.clear();
                        at.push(i);
                    }
                }
            }
            if at.is_empty() {
                break;
            }
            let mut owner = None;
            for &i in &at {
                union[i].push(total);
                let id = varint::read(cur[i].body, &mut 0);
                if id > 0 && !inputs[i].1.is_some_and(|t| t.contains((id - 1) as u32)) {
                    owner = Some((i, cur[i].ord));
                }
            }
            if let Some((i, ord)) = owner {
                live[i][ord as usize] = true;
            }
            for &i in &at {
                cur[i].advance(inputs[i].0.nodes).ok_or_else(corrupt)?;
            }
            total = total.checked_add(1).ok_or_else(|| bad("too many nodes"))?;
        }
    }
    // 2. The nodes, kinds and metas that a live edge names.
    let mut keep = vec![false; total as usize];
    let mut kind_tables = Vec::with_capacity(n);
    let mut meta_tables = Vec::with_capacity(n);
    let mut kind_used = Vec::with_capacity(n);
    let mut meta_used = Vec::with_capacity(n);
    for (i, (e, _)) in inputs.iter().enumerate() {
        let kinds = e.kinds()?;
        let mut ku = vec![false; kinds.len()];
        let mut mu = vec![false; e.metas as usize];
        let mut c = Cursor::new(&bufs[i]);
        c.advance(e.nodes).ok_or_else(corrupt)?;
        while !c.done {
            if live[i][c.ord as usize] {
                let node = parse_node(c.ord, c.body).ok_or_else(corrupt)?;
                let (items, _) = e.list(&node, Direction::Out, &|_| true, (0, 0), usize::MAX)?;
                keep[union[i][c.ord as usize] as usize] |= !items.is_empty();
                for it in items {
                    *ku.get_mut(it.kind as usize).ok_or_else(corrupt)? = true;
                    if it.meta > 0 {
                        *mu.get_mut(it.meta as usize - 1).ok_or_else(corrupt)? = true;
                    }
                    keep[union[i][it.ord as usize] as usize] = true;
                }
            }
            c.advance(e.nodes).ok_or_else(corrupt)?;
        }
        let wanted: Vec<u32> = (1..=e.metas).filter(|m| mu[*m as usize - 1]).collect();
        let mut strings = e.meta_strings(&wanted)?;
        meta_tables.push(
            (1..=e.metas)
                .map(|m| strings.remove(&m).unwrap_or_default())
                .collect::<Vec<String>>(),
        );
        kind_tables.push(kinds);
        kind_used.push(ku);
        meta_used.push(mu);
    }
    let (kinds, kind_map) = union_tables(&kind_tables, &kind_used);
    let (metas, meta_map) = union_tables(&meta_tables, &meta_used);
    let mut next = 0u32;
    let new_ord: Vec<u32> = keep
        .iter()
        .map(|&k| {
            let o = next;
            next += k as u32;
            o
        })
        .collect();
    drop(keep);
    for u in &mut union {
        for o in u.iter_mut() {
            // A node that goes keeps no number: the position tells (its successor has the same).
            let (at, gone) = (
                new_ord[*o as usize],
                new_ord.get(*o as usize + 1).copied().unwrap_or(next) == new_ord[*o as usize],
            );
            *o = if gone { NO_ID } else { at };
        }
    }
    drop(new_ord);
    // 3. The entries, in the same order. Every map keeps the order, so the lists stay sorted.
    let mut w = SectionWriter::new();
    let mut cur: Vec<Cursor<'_>> = bufs.iter().map(|b| Cursor::new(b)).collect();
    for (c, (e, _)) in cur.iter_mut().zip(inputs) {
        c.advance(e.nodes).ok_or_else(corrupt)?;
    }
    let (mut outs, mut ins): (Vec<Item>, Vec<Item>) = (Vec::new(), Vec::new());
    for ord in 0..next {
        outs.clear();
        ins.clear();
        let mut id = None;
        let mut name: Option<Vec<u8>> = None;
        for i in 0..n {
            let e = inputs[i].0;
            while !cur[i].done && union[i][cur[i].ord as usize] == NO_ID {
                cur[i].advance(e.nodes).ok_or_else(corrupt)?;
            }
            if cur[i].done || union[i][cur[i].ord as usize] != ord {
                continue;
            }
            let node = parse_node(cur[i].ord, cur[i].body).ok_or_else(corrupt)?;
            // The two lists of an edge agree in a valid section; in a corrupt one they can differ.
            let map = |it: &Item| {
                Some(Item {
                    kind: *kind_map[i].get(it.kind as usize)?,
                    ord: union[i][it.ord as usize],
                    meta: match it.meta {
                        0 => 0,
                        m => meta_map[i].get(m as usize - 1)? + 1,
                    },
                })
            };
            if live[i][node.ord as usize] {
                let (items, _) = e.list(&node, Direction::Out, &|_| true, (0, 0), usize::MAX)?;
                if !items.is_empty() {
                    id = node.id;
                }
                for it in &items {
                    outs.push(map(it).ok_or_else(corrupt)?);
                }
            }
            let (items, _) = e.list(&node, Direction::In, &|_| true, (0, 0), usize::MAX)?;
            for it in items.iter().filter(|it| live[i][it.ord as usize]) {
                ins.push(map(it).ok_or_else(corrupt)?);
            }
            if name.is_none() {
                name = Some(cur[i].name.clone());
            }
            cur[i].advance(e.nodes).ok_or_else(corrupt)?;
        }
        ins.sort_unstable();
        w.node(&name.ok_or_else(corrupt)?, id, &outs, &ins)?;
    }
    w.finish(&kinds, &metas)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::Prefetched;
    use std::collections::BTreeMap;

    /// xorshift: the same cases on each run.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % n as u64) as usize
        }
    }

    /// (source, kind, target) -> meta, and the ids of the sources.
    #[derive(Clone, Default)]
    struct Model {
        edges: BTreeMap<(String, String, String), String>,
        ids: BTreeMap<String, u32>,
    }

    impl Model {
        fn put(&mut self, id: u32, source: &str, edges: &[(String, String, String)]) {
            self.remove(source);
            self.ids.insert(source.into(), id);
            for (k, t, m) in edges {
                self.edges
                    .insert((source.into(), k.clone(), t.clone()), m.clone());
            }
        }
        fn remove(&mut self, source: &str) {
            let gone: Vec<_> = self.of(source).map(|(k, _)| k.clone()).collect();
            for k in gone {
                self.edges.remove(&k);
            }
            self.ids.remove(source);
        }
        fn of<'a>(
            &'a self,
            source: &'a str,
        ) -> impl Iterator<Item = (&'a (String, String, String), &'a String)> {
            self.edges
                .range((source.to_string(), String::new(), String::new())..)
                .take_while(move |((s, _, _), _)| s == source)
        }
        fn build(&self) -> Vec<u8> {
            let mut b = EdgesBuilder::new();
            for (s, &id) in &self.ids {
                let es: Vec<Edge<'_>> = self
                    .of(s)
                    .map(|((_, k, t), m)| Edge {
                        kind: k,
                        target: t,
                        meta: m,
                    })
                    .collect();
                b.add(id, s, &es).unwrap();
            }
            b.finish().unwrap()
        }
        fn list(&self, n: &str, d: Direction, kinds: Option<&[&str]>) -> Vec<Neighbor> {
            let row = |k: &String, n: &String, m: &String| Neighbor {
                kind: k.clone(),
                name: n.clone(),
                meta: m.clone(),
            };
            let mut v: Vec<Neighbor> = match d {
                Direction::Out => self.of(n).map(|((_, k, t), m)| row(k, t, m)).collect(),
                Direction::In => (self.edges.iter())
                    .filter(|((_, _, t), _)| t == n)
                    .map(|((s, k, _), m)| row(k, s, m))
                    .collect(),
            };
            v.retain(|e| kinds.is_none_or(|f| f.contains(&e.kind.as_str())));
            v.sort_by(|a, b| (&a.kind, &a.name).cmp(&(&b.kind, &b.name)));
            v
        }
        /// (name, step) -> (paths, (from, direction, kind)), with no bounds.
        fn walk(
            &self,
            seeds: &[&str],
            ds: &[Direction],
            kinds: Option<&[&str]>,
            steps: u32,
        ) -> BTreeMap<String, (u32, u32)> {
            let mut seen: HashSet<String> = seeds.iter().map(|s| s.to_string()).collect();
            let mut front: Vec<String> = seeds.iter().map(|s| s.to_string()).collect();
            let mut out = BTreeMap::new();
            for step in 1..=steps {
                let mut found: BTreeMap<String, u32> = BTreeMap::new();
                for f in &front {
                    for &d in ds {
                        for e in self.list(f, d, kinds) {
                            if !seen.contains(&e.name) {
                                *found.entry(e.name).or_default() += 1;
                            }
                        }
                    }
                }
                front = found.keys().cloned().collect();
                seen.extend(front.iter().cloned());
                out.extend(found.into_iter().map(|(n, p)| (n, (step, p))));
            }
            out
        }
    }

    const KINDS: [&str; 4] = ["cites", "mentions", "part-of", "same-as"];

    fn name(i: usize) -> String {
        match i % 7 {
            0 => format!("https://example.com/\u{e9}/{i}"),
            1 => format!("x{i}"),
            _ => format!(
                "notes/folder-{}/a rather long document name {i:05}.md",
                i % 13
            ),
        }
    }

    fn random_edges(r: &mut Rng, nodes: usize, max: usize) -> Vec<(String, String, String)> {
        let mut by: BTreeMap<(String, String), String> = BTreeMap::new();
        for _ in 0..r.next(max + 1) {
            let m = match r.next(4) {
                0 => String::new(),
                1 => format!("unique {}", r.next(1 << 30)),
                _ => format!("basis-{}", r.next(3)),
            };
            by.insert((KINDS[r.next(4)].into(), name(r.next(nodes))), m);
        }
        by.into_iter().map(|((k, t), m)| (k, t, m)).collect()
    }

    fn random_model(seed: u64, sources: usize, nodes: usize, max: usize) -> Model {
        let mut r = Rng(seed);
        let mut m = Model::default();
        for i in 0..sources {
            let es = random_edges(&mut r, nodes, max);
            m.put(i as u32, &name(i), &es);
        }
        // a hub: most sources cite it
        for i in 0..sources {
            m.edges.insert(
                (name(i), "cites".into(), name(3)),
                if i % 5 == 0 {
                    "hub".into()
                } else {
                    String::new()
                },
            );
        }
        m
    }

    fn check(bytes: &[u8], m: &Model, nodes: usize) {
        let e = Edges::open(bytes).unwrap();
        assert_eq!(e.n(), m.edges.len() as u64);
        let names: Vec<String> = (0..nodes + 5).map(name).collect();
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        for d in [Direction::Out, Direction::In] {
            for f in [None, Some(&["cites", "same-as"][..]), Some(&["nope"][..])] {
                let pages = e
                    .neighbors(&refs, d, f, None, usize::MAX / 8, None)
                    .unwrap();
                for (n, p) in refs.iter().zip(&pages) {
                    assert!(!p.more);
                    assert_eq!(p.edges, m.list(n, d, f), "{n} {d:?} {f:?}");
                }
            }
        }
        let counts = e.counts(&refs, None, false).unwrap();
        for (n, c) in refs.iter().zip(&counts) {
            let count = |d| {
                let mut by: BTreeMap<String, u32> = BTreeMap::new();
                for x in m.list(n, d, None) {
                    *by.entry(x.kind).or_default() += 1;
                }
                by.into_iter().collect::<Vec<_>>()
            };
            let c = c.clone().unwrap_or(Counts {
                exact: true,
                ..Counts::default()
            });
            assert!(c.exact);
            assert_eq!(
                (c.out, c.inn),
                (count(Direction::Out), count(Direction::In))
            );
        }
    }

    #[test]
    fn answers_like_the_model() {
        for (seed, sources, nodes, max) in [(1, 40, 60, 6), (2, 3000, 3500, 5), (3, 30, 900, 400)] {
            let m = random_model(seed, sources, nodes, max);
            check(&m.build(), &m, nodes.min(300));
        }
        let empty = EdgesBuilder::new().finish().unwrap();
        check(&empty, &Model::default(), 3);
        assert_eq!(merge::<&[u8]>(&[]).unwrap(), empty);
    }

    #[test]
    fn pages_follow_each_other() {
        let m = random_model(4, 5000, 5200, 2);
        let bytes = m.build();
        let e = Edges::open(bytes.as_slice()).unwrap();
        let (hub, hidden) = (
            name(3),
            Tombstones::from_ids(&(0..4000).collect::<Vec<_>>()),
        );
        for (limit, hide) in [(1000, None), (333, None), (77, Some(&hidden))] {
            let all: Vec<Neighbor> = m
                .list(&hub, Direction::In, None)
                .into_iter()
                .filter(|x| hide.is_none_or(|t| !t.contains(m.ids[&x.name])))
                .collect();
            let mut got: Vec<Neighbor> = Vec::new();
            loop {
                let after = got.last().map(|n| (n.kind.clone(), n.name.clone()));
                let p = e
                    .neighbors(
                        &[&hub],
                        Direction::In,
                        None,
                        after.as_ref().map(|(k, n)| (k.as_str(), n.as_str())),
                        limit,
                        hide,
                    )
                    .unwrap()
                    .remove(0);
                got.extend(p.edges);
                if !p.more {
                    break;
                }
            }
            assert_eq!(got, all);
        }
        // a cursor whose kind or name does not exist
        let p = |k, n| {
            e.neighbors(&[&hub], Direction::In, None, Some((k, n)), 1, None)
                .unwrap()
                .remove(0)
                .edges
        };
        assert_eq!(p("a", "zzz"), m.list(&hub, Direction::In, None)[..1]);
        assert!(p("zzz", "").is_empty());
    }

    #[test]
    fn hidden_documents_are_left_out() {
        let m = random_model(5, 400, 420, 4);
        let bytes = m.build();
        let gone: Vec<u32> = (0..400).filter(|i| i % 3 == 0).collect();
        let t = Tombstones::from_ids(&gone);
        let mut live = m.clone();
        for i in &gone {
            live.remove(&name(*i as usize));
        }
        let e = Edges::open(bytes.as_slice()).unwrap();
        let names: Vec<String> = (0..430).map(name).collect();
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        for d in [Direction::Out, Direction::In] {
            let pages = e.neighbors(&refs, d, None, None, 10_000, Some(&t)).unwrap();
            for (n, p) in refs.iter().zip(pages) {
                assert_eq!(p.edges, live.list(n, d, None));
            }
        }
        let n = |c: &[(String, u32)]| c.iter().map(|x| x.1).sum::<u32>() as usize;
        let (fast, exact) = (
            e.counts(&refs, Some(&t), false).unwrap(),
            e.counts(&refs, Some(&t), true).unwrap(),
        );
        for (i, name) in refs.iter().enumerate() {
            let (Some(f), Some(x)) = (&fast[i], &exact[i]) else {
                continue;
            };
            assert!(x.exact);
            assert_eq!(n(&x.out), live.list(name, Direction::Out, None).len());
            assert_eq!(n(&x.inn), live.list(name, Direction::In, None).len());
            assert_eq!(f.out, x.out);
            assert!(n(&f.inn) >= n(&x.inn));
            assert!(!f.exact || f.inn == x.inn);
        }
        // a merge of one input applies the set, and equals a build of what is left
        assert_eq!(merge(&[(&e, Some(&t))]).unwrap(), live.build());
    }

    #[test]
    fn a_merge_equals_a_build() {
        for seed in 1..25u64 {
            let mut r = Rng(seed * 7919);
            let (nodes, mut m) = (150, Model::default());
            let mut parts: Vec<(Vec<u8>, Vec<u32>)> = Vec::new();
            for _ in 0..1 + r.next(5) {
                let (mut part, mut ids) = (Model::default(), Vec::new());
                for _ in 0..r.next(60) {
                    let i = r.next(nodes);
                    if part.ids.contains_key(&name(i)) {
                        continue;
                    }
                    ids.push(i as u32);
                    let es = random_edges(&mut r, nodes, 6);
                    m.put(i as u32, &name(i), &es);
                    if r.next(6) > 0 {
                        part.put(i as u32, &name(i), &es);
                    } else {
                        m.remove(&name(i)); // a delete
                    }
                }
                for p in &mut parts {
                    p.1.extend(&ids);
                }
                parts.push((part.build(), Vec::new()));
            }
            let sets: Vec<Tombstones> = parts.iter().map(|p| Tombstones::from_ids(&p.1)).collect();
            let open: Vec<Edges<&[u8]>> = parts
                .iter()
                .map(|p| Edges::open(p.0.as_slice()).unwrap())
                .collect();
            let inputs: Vec<_> = open.iter().zip(sets.iter().map(Some)).collect();
            let whole = merge(&inputs).unwrap();
            assert_eq!(whole, m.build(), "seed {seed}");
            check(&whole, &m, nodes);
            // the segments apart answer a walk like the merged one
            let seeds = [&*name(2), &*name(9), "nobody"];
            for ds in [
                &[Direction::Out][..],
                &[Direction::In],
                &[Direction::Out, Direction::In],
            ] {
                let opts = TraverseOptions {
                    steps: 3,
                    limit: 10_000,
                    max_frontier: 10_000,
                    max_degree: u32::MAX,
                };
                let one = Edges::open(whole.as_slice()).unwrap();
                let want = m.walk(&seeds, ds, None, 3);
                for segs in [&inputs[..], &[(&one, None)]] {
                    let t = traverse(segs, &seeds, ds, None, opts.clone()).unwrap();
                    let got: BTreeMap<String, (u32, u32)> = t
                        .nodes
                        .iter()
                        .map(|n| (n.name.clone(), (n.step, n.paths)))
                        .collect();
                    assert_eq!(got.len(), t.nodes.len());
                    assert_eq!(got, want, "seed {seed} {ds:?}");
                    for n in &t.nodes {
                        let back = m.list(&n.from, n.direction, Some(&[&n.kind]));
                        assert!(back.iter().any(|e| e.name == n.name));
                    }
                }
            }
        }
    }

    #[test]
    fn a_walk_keeps_its_bounds() {
        let m = random_model(6, 2000, 2100, 3);
        let bytes = m.build();
        let e = Edges::open(bytes.as_slice()).unwrap();
        let (a, hub) = (name(40), name(3));
        let both = [Direction::Out, Direction::In];
        let opts = TraverseOptions {
            steps: 2,
            limit: 5,
            max_frontier: 7,
            max_degree: 100,
        };
        let t = traverse(&[(&e, None)], &[&a, &a], &both, None, opts.clone()).unwrap();
        assert!(t.steps[0].frontier == 1 && t.steps[1].frontier <= 7);
        assert_eq!(t.stopped.iter().filter(|s| s.0 == hub).count(), 1);
        for s in 1..=2 {
            let paths: Vec<u32> = (t.nodes.iter().filter(|n| n.step == s))
                .map(|n| n.paths)
                .collect();
            assert!(paths.len() <= 5 && paths.windows(2).all(|w| w[0] >= w[1]));
        }
        // a seed that is not followed is not found again through its neighbors
        for segs in [&[(&e, None)][..], &[(&e, None), (&e, None)]] {
            let t = traverse(segs, &[&hub, &a], &both, None, opts.clone()).unwrap();
            assert!(t.nodes.iter().all(|n| n.name != hub && n.name != a));
            assert_eq!(t.stopped[0].0, hub);
        }
    }

    /// Runs `f` as a host does: fetch what is missing, call again. Gives the rounds and the bytes.
    fn paged<T>(
        bytes: &[u8],
        src: &mut Prefetched,
        f: impl Fn(&Edges<&Prefetched>) -> Result<T, SourceError>,
    ) -> (T, u32, u64) {
        let (mut rounds, mut read) = (0, 0);
        loop {
            let r = Edges::open(&*src)
                .map_err(Error::into_source)
                .and_then(|e| f(&e));
            match r {
                Ok(v) => return (v, rounds, read),
                Err(SourceError::Missing(rs)) => {
                    rounds += 1;
                    assert!(rounds < 12, "does not end");
                    for r in rs {
                        read += r.len;
                        let b = bytes[r.offset as usize..r.end() as usize].to_vec();
                        src.insert(r.offset, b).unwrap();
                    }
                }
                Err(e) => panic!("{e}"),
            }
        }
    }

    #[test]
    fn reads_only_what_a_call_needs() {
        let m = random_model(7, 20_000, 21_000, 3);
        let bytes = m.build();
        let whole = Edges::open(bytes.as_slice()).unwrap();
        let held = || {
            let mut s = Prefetched::new(bytes.len() as u64);
            paged(&bytes, &mut s, |e| e.kinds());
            s
        };
        let (hub, one) = (name(3), name(40));
        // the degree of a hub: one bucket
        let (c, rounds, read) = paged(&bytes, &mut held(), |e| e.counts(&[&hub], None, false));
        assert_eq!(c, whole.counts(&[&hub], None, false).unwrap());
        assert_eq!(rounds, 1);
        assert!(read < 10_000, "{read}");
        // the edges of one node: its bucket, the names, the metas (offsets, page)
        let ask =
            |e: &Edges<&Prefetched>| e.neighbors(&[&one], Direction::Out, None, None, 50, None);
        let (_, rounds, _) = paged(&bytes, &mut held(), ask);
        assert!(rounds <= 4, "{rounds}");
        // a page in the middle of the hub: not the whole list
        let mid = m.list(&hub, Direction::In, None)[9000].clone();
        let after = Some((mid.kind.as_str(), mid.name.as_str()));
        let t = Tombstones::from_ids(&[1, 5, 9]);
        let (p, rounds, read) = paged(&bytes, &mut held(), |e| {
            e.neighbors(&[&hub], Direction::In, None, after, 20, Some(&t))
        });
        let want = whole
            .neighbors(&[&hub], Direction::In, None, after, 20, Some(&t))
            .unwrap();
        assert_eq!(p, want);
        assert_eq!((p[0].edges.len(), p[0].more), (20, true));
        assert!(rounds <= 7, "{rounds}");
        assert!(read < 120_000, "{read} of {}", bytes.len());
        let both = [Direction::Out, Direction::In];
        {
            let (r, rounds, _) = paged(&bytes, &mut held(), |e| {
                e.reach(&[&one, &hub], &both, None, Some(&t))
            });
            assert_eq!(
                r,
                whole.reach(&[&one, &hub], &both, None, Some(&t)).unwrap()
            );
            assert!(rounds <= 4, "{rounds}");
        }
    }

    #[test]
    fn refuses_bad_input() {
        let mut b = EdgesBuilder::new();
        let e = |kind, target| Edge {
            kind,
            target,
            meta: "",
        };
        let long = "x".repeat(5000);
        b.add(1, "a", &[e("k", "a")]).unwrap(); // an edge to itself is fine
        for (id, s, es) in [
            (1, "a", vec![e("k", "c")]),
            (2, "", vec![e("k", "c")]),
            (2, "b", vec![e("", "c")]),
            (2, "b", vec![e("k", "")]),
            (2, "b", vec![e("k", "c"), e("k", "c")]),
            (2, "b", vec![e("k", &long)]),
            (2, "b", vec![e(&long, "c")]),
            (2, &long, vec![e("k", "c")]),
            (
                2,
                "b",
                vec![Edge {
                    kind: "k",
                    target: "c",
                    meta: &long,
                }],
            ),
            (u32::MAX, "b", vec![e("k", "c")]),
        ] {
            assert!(b.add(id, s, &es).is_err());
        }
        assert_eq!(b.len(), 1);
        b.add(2, "b", &[]).unwrap();
        b.add(2, "b", &[e("k", "a")]).unwrap();
    }

    #[test]
    fn corrupt_bytes_do_not_panic() {
        let m = random_model(8, 300, 320, 4);
        let bytes = m.build();
        let names: Vec<String> = (0..50).map(name).collect();
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let t = Tombstones::from_ids(&[1, 2]);
        let both = [Direction::Out, Direction::In];
        let case = |r: &mut Rng, i: usize| {
            let mut b = bytes.clone();
            for _ in 0..1 + r.next(4) {
                let at = match i % 2 {
                    0 => r.next(bytes.len()),
                    _ => r.next(2000),
                };
                b[at] = r.next(256) as u8;
            }
            if i % 50 == 0 {
                b.truncate(r.next(bytes.len()));
            }
            let Ok(e) = Edges::open(b.as_slice()) else {
                return;
            };
            let _ = e.neighbors(
                &refs,
                Direction::In,
                None,
                Some(("cites", "x")),
                9,
                Some(&t),
            );
            let _ = e.counts(&refs, Some(&t), true);
            let _ = e.reach(&refs, &both, Some(&["cites"]), Some(&t));
            let _ = merge(&[(&e, Some(&t))]);
        };
        std::thread::scope(|s| {
            for part in 0..4u64 {
                let case = &case;
                s.spawn(move || {
                    let mut r = Rng(99 + part);
                    (0..750).for_each(|i| case(&mut r, i));
                });
            }
        });
    }

    #[test]
    fn a_lookup_finds_exactly_the_names_that_are_there() {
        // Prefixes of each other, and names that part from a neighbour at every length.
        let mut names: Vec<Vec<u8>> = Vec::new();
        for a in [
            "", "a", "aa", "ab", "b", "ba/é", "ba/", "ba/x", "ba/xy", "c",
        ] {
            for b in ["", "a", "b", "aab", "\u{ff3a}"] {
                names.push(format!("{a}{b}").into_bytes());
            }
        }
        names.sort();
        names.dedup();
        for skip in 1..4 {
            let there: Vec<&Vec<u8>> = names.iter().step_by(skip).collect();
            let mut buf = Vec::new();
            let mut before: &[u8] = &[];
            for (i, n) in there.iter().enumerate() {
                let shared = n.iter().zip(before).take_while(|(a, b)| a == b).count();
                varint::put(&mut buf, shared as u64);
                let suffix: &[u8] = &n[shared..];
                varint::put(&mut buf, suffix.len() as u64);
                buf.extend_from_slice(suffix);
                varint::put(&mut buf, 1);
                buf.push(i as u8);
                before = n;
            }
            for n in &names {
                let want = (there.iter().position(|t| *t == n)).map(|i| (7 + i as u32, i as u8));
                let got = seek_bucket(&buf, 7, n).expect("a valid bucket");
                assert_eq!(got.map(|(ord, body)| (ord, body[0])), want, "{n:?}");
            }
        }
    }
}
