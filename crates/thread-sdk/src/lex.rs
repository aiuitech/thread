//! The lexical side of a revision: its segments (`manifest.segments`, `THREADIX` containers with BM25 terms and
//! postings, `docs` and `keys` sections), read by demand paging.
//!
//! Each segment is a [`Prefetched`] source of the core. A core call either succeeds or names the byte ranges it
//! still needs (`SourceError::Missing`); [`LexSegment::run`] fetches them (one multi-range request where the store
//! can, else one request per range) and calls again. A segment of at most 256 KiB is read whole at open, so a
//! search over small segments costs one read per segment, once.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use thread_core::container;
use thread_core::docs::DocEntry;
use thread_core::edges::Edges;
use thread_core::filter::AttrFilter;
use thread_core::lex::{QueryTerm, Stats, TermInfo, POSTINGS_HEADER_LEN, TERMS_HEADER_LEN};
use thread_core::segment::Segment;
use thread_core::source::{Plan, Prefetched, Range, SourceError, SubSource};
use thread_core::tokenize::{Tokenizer, TokenizerConfig};
use thread_core::tomb::Tombstones;

use crate::error::{Error, Result};
use crate::join::{join_all, try_join_all};
use crate::store::{BlobStore, BoxFuture, ByteRange};
use crate::wire::{LexConfig, SegmentRef, TombState};

/// Segments up to this size are read whole at open.
const WHOLE_SEG_BYTES: u64 = 256 * 1024;
/// What an open of a larger segment reads first: container header, section table, `meta`, `terms` header and
/// directory, in one read.
const OPEN_PREFETCH_BYTES: u64 = 64 * 1024;
/// `docs` sections up to this size are read whole on first use.
const WHOLE_DOCS_BYTES: u64 = 128 * 1024;
/// Ranges closer than this are read as one.
pub const PLAN_GAP: u64 = 4096;
/// The largest page of [`LexIndex::list_keys`].
pub const MAX_LIST_KEYS: usize = 10_000;
/// Fetch rounds per call before a segment call gives up.
const MAX_ROUNDS: usize = 8;
/// The same for a read over the edges: a page of a long list can have to pass many hidden edges.
const EDGE_MAX_ROUNDS: usize = 24;
/// About how many reads one round over the edges of a segment makes ([`coalesce_to`]).
const EDGE_ROUND_READS: usize = 64;
/// Bytes beyond the resident parts a segment keeps before it evicts them.
pub const DEFAULT_TRANSIENT_BYTES: u64 = 8 * 1024 * 1024;
/// Reads a lexical-only search fills its segments with on a store miss (the TypeScript `fillBytes`).
const FILL_BYTES: u64 = 2 * 1024 * 1024;

/// What a lexical call read: fetch rounds, ranges and bytes over every segment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LexIo {
    pub rounds: u64,
    pub ranges: u64,
    pub bytes: u64,
}

impl LexIo {
    pub(crate) fn add(&mut self, o: LexIo) {
        self.rounds += o.rounds;
        self.ranges += o.ranges;
        self.bytes += o.bytes;
    }
}

/// Sorts and merges ranges whose gap is at most `max_gap` bytes.
fn coalesce(ranges: &[Range], max_gap: u64) -> Vec<Range> {
    let mut sorted: Vec<Range> = ranges.iter().copied().filter(|r| r.len > 0).collect();
    sorted.sort_by_key(|r| r.offset);
    let mut out: Vec<Range> = Vec::new();
    for r in sorted {
        if let Some(last) = out.last_mut() {
            if r.offset <= last.end() + max_gap {
                let end = last.end().max(r.end());
                last.len = end - last.offset;
                continue;
            }
        }
        out.push(r);
    }
    out
}

/// [`coalesce`] with a wider gap while there are more than `max` ranges: a round of hundreds of small reads waits for
/// the connections, not for the bytes. It stops before the bytes pass twice those asked for (or 4 MiB). The
/// TypeScript reader has the same rule.
fn coalesce_to(ranges: &[Range], max: usize) -> Vec<Range> {
    let total = |rs: &[Range]| rs.iter().map(|r| r.len).sum::<u64>();
    let mut out = coalesce(ranges, PLAN_GAP);
    let most = (2 * total(&out)).max(4 * 1024 * 1024);
    let mut gap = PLAN_GAP * 2;
    while out.len() > max {
        let wider = coalesce(&out, gap);
        if total(&wider) > most {
            break;
        }
        out = wider;
        gap *= 2;
    }
    out
}

/// `span` minus the `keep` ranges.
fn subtract(span: Range, keep: &[Range]) -> Vec<Range> {
    let merged = coalesce(keep, 0);
    let mut out = Vec::new();
    let mut cur = span.offset;
    let end = span.end();
    for k in merged {
        if k.end() <= cur {
            continue;
        }
        if k.offset >= end {
            break;
        }
        if k.offset > cur {
            out.push(Range::span(cur, k.offset));
        }
        cur = cur.max(k.end());
    }
    if cur < end {
        out.push(Range::span(cur, end));
    }
    out
}

/// Why a segment call stopped: it needs bytes, or it failed.
enum Stop {
    Missing(Vec<Range>),
    Failed(Error),
}

impl From<SourceError> for Stop {
    fn from(e: SourceError) -> Stop {
        match e {
            SourceError::Missing(r) => Stop::Missing(r),
            e => Stop::Failed(Error::corrupt(e.to_string())),
        }
    }
}

impl From<thread_core::Error> for Stop {
    fn from(e: thread_core::Error) -> Stop {
        match e {
            thread_core::Error::Source(s) => s.into(),
            e => Stop::Failed(Error::corrupt(e.to_string())),
        }
    }
}

impl From<Error> for Stop {
    fn from(e: Error) -> Stop {
        Stop::Failed(e)
    }
}

type Step<T> = std::result::Result<T, Stop>;

/// The bytes held of one segment, and what is kept resident.
struct Held {
    source: Prefetched,
    seg: Option<Arc<Segment>>,
    transient: Vec<Range>,
    transient_bytes: u64,
    docs_ready: bool,
    keys_ready: bool,
    edges_ready: bool,
}

/// A document's entry in a `docs` section.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DocRecord {
    pub id: u32,
    pub meta: String,
    /// The document's attribute word (0 when none was stored).
    pub attrs: u32,
    /// The text, when the segment stores texts and it was asked for.
    pub text: Option<String>,
}

/// One segment object under demand paging. Opened once per key and shared by the revisions that list it.
pub(crate) struct LexSegment {
    store: Arc<dyn BlobStore>,
    key: String,
    size: u64,
    transient_budget: u64,
    held: Mutex<Held>,
    sections: HashMap<String, Range>,
    meta_docs: Option<(u64, Option<u64>)>,
    /// The bytes of the head of `edges` (header, types and directory).
    edges_head: Option<u64>,
    pub has_lex: bool,
    pub has_docs: bool,
    pub has_keys: bool,
    pub has_edges: bool,
    pub num_docs: u64,
    pub total_len: u64,
}

impl LexSegment {
    /// Opens a segment lazily: its container table and `meta` and, with a lexical index, the `terms` header and
    /// directory. A segment of at most 256 KiB is read whole (one read covers every later call).
    pub async fn open(
        store: Arc<dyn BlobStore>,
        r: &SegmentRef,
        transient_budget: u64,
        io: &mut LexIo,
    ) -> Result<LexSegment> {
        let mut size = r.bytes;
        if size == 0 {
            size = store
                .head(&r.key)
                .await?
                .ok_or_else(|| Error::not_found(format!("missing segment {}", r.key)))?
                .size;
        }
        let held = Held {
            source: Prefetched::new(size),
            seg: None,
            transient: Vec::new(),
            transient_bytes: 0,
            docs_ready: false,
            keys_ready: false,
            edges_ready: false,
        };
        let mut s = LexSegment {
            store,
            key: r.key.clone(),
            size,
            transient_budget,
            held: Mutex::new(held),
            sections: HashMap::new(),
            meta_docs: None,
            edges_head: None,
            has_lex: false,
            has_docs: false,
            has_keys: false,
            has_edges: false,
            num_docs: 0,
            total_len: 0,
        };
        let whole = transient_budget >= size && size <= WHOLE_SEG_BYTES.min(FILL_BYTES);
        let prefetch = if whole {
            size
        } else {
            size.min(OPEN_PREFETCH_BYTES)
        };
        s.fetch(&[Range::new(0, prefetch)], io, Residency::Transient)
            .await?;
        let seg = s
            .run(io, true, true, |h| {
                let seg = Segment::open(&h.source)?;
                Ok(Arc::new(seg))
            })
            .await?;
        s.held.lock().unwrap().seg = Some(seg.clone());
        s.has_lex = seg.has_lex();
        s.has_docs = seg.has_docs();
        s.has_keys = seg.has_keys();
        s.has_edges = seg.has_edges();
        s.edges_head = edges_head(seg.meta());
        for (name, range) in seg.container().sections() {
            s.sections.insert(name.clone(), *range);
        }
        s.meta_docs = meta_docs(seg.meta());
        let table_end =
            container::HEADER_LEN + seg.container().sections().len() as u64 * container::ENTRY_LEN;
        let meta_end = seg.section(container::SEC_META).map_or(0, |r| r.end());
        let mut keep = vec![Range::new(0, size.min(table_end.max(meta_end)))];
        if s.has_lex {
            if let Some(t) = s.sections.get(container::SEC_TERMS).copied() {
                let h = Range::new(t.offset, TERMS_HEADER_LEN.min(t.len));
                keep.push(h);
                s.fetch(&[h], io, Residency::Resident).await?;
            }
            let (num_docs, total_len, dirs) = s
                .run(io, true, true, |h| {
                    let seg = h.seg.as_ref().expect("opened");
                    let terms = seg.terms(&h.source).expect("has_lex")?;
                    let mut plan = terms.plan_directory();
                    plan.coalesce(PLAN_GAP);
                    Ok((
                        terms.num_docs() as u64,
                        terms.total_len(),
                        plan.into_ranges(),
                    ))
                })
                .await?;
            s.num_docs = num_docs;
            s.total_len = total_len;
            keep.extend(dirs.iter().copied());
            if !dirs.is_empty() {
                s.fetch(&dirs, io, Residency::Resident).await?;
            }
        }
        {
            let mut h = s.held.lock().unwrap();
            h.docs_ready = !s.has_docs;
            h.keys_ready = !s.has_keys;
            h.edges_ready = !s.has_edges;
            // Keep the headers and directories; the rest of a prefetched body is transient.
            let mut transient = Vec::new();
            let mut bytes = 0;
            for t in std::mem::take(&mut h.transient) {
                for rem in subtract(t, &keep) {
                    bytes += rem.len;
                    transient.push(rem);
                }
            }
            h.transient = transient;
            h.transient_bytes = bytes;
            trim(&mut h, s.transient_budget);
        }
        Ok(s)
    }

    /// The `docs` header and directory range (from `meta.docs` when it says how many buckets there are).
    fn docs_header_dir_range(&self) -> Option<Range> {
        let sec = self
            .sections
            .get(container::SEC_DOCS)
            .copied()
            .filter(|s| s.len > 0)?;
        if let Some((n, Some(bucket_docs))) = self.meta_docs {
            if bucket_docs > 0 {
                let buckets = n.div_ceil(bucket_docs);
                return Some(Range::new(sec.offset, sec.len.min(64 + 16 * buckets)));
            }
        }
        Some(Range::new(sec.offset, sec.len.min(64)))
    }

    /// Reads the `docs` header and directory, with the first buckets (up to 128 KiB of the section), once.
    async fn ensure_docs(&self, io: &mut LexIo) -> Result<()> {
        if self.held.lock().unwrap().docs_ready || !self.has_docs {
            return Ok(());
        }
        if let (Some(sec), Some(r)) = (
            self.sections.get(container::SEC_DOCS).copied(),
            self.docs_header_dir_range(),
        ) {
            let len = if self.transient_budget > 0 {
                sec.len.min(r.len.max(WHOLE_DOCS_BYTES))
            } else {
                r.len
            };
            if len > r.len {
                self.fetch(&[Range::new(r.offset, len)], io, Residency::Until(r.end()))
                    .await?;
            } else {
                self.fetch(&[r], io, Residency::Resident).await?;
            }
            // The header must parse (the TypeScript reader reads `docs_info` here).
            self.run(io, true, false, |h| {
                let seg = h.seg.as_ref().expect("opened");
                seg.docs(&h.source).expect("has_docs")?;
                Ok(())
            })
            .await?;
        }
        self.held.lock().unwrap().docs_ready = true;
        Ok(())
    }

    /// Reads the `keys` header and directory (the first 64 KiB of the section), once.
    async fn ensure_keys(&self, io: &mut LexIo) -> Result<()> {
        if self.held.lock().unwrap().keys_ready || !self.has_keys {
            return Ok(());
        }
        if let Some(sec) = self
            .sections
            .get(container::SEC_KEYS)
            .copied()
            .filter(|s| s.len > 0)
        {
            let len = sec.len.min(if self.transient_budget > 0 {
                OPEN_PREFETCH_BYTES
            } else {
                32 * 1024
            });
            let res_end = sec.offset + sec.len.min(64);
            self.fetch(
                &[Range::new(sec.offset, len)],
                io,
                Residency::Until(res_end),
            )
            .await?;
            self.run(io, true, false, |h| {
                let seg = h.seg.as_ref().expect("opened");
                seg.keys(&h.source).expect("has_keys")?;
                Ok(())
            })
            .await?;
        }
        self.held.lock().unwrap().keys_ready = true;
        Ok(())
    }

    /// Reads the head of `edges` (header, types and directory), once.
    async fn ensure_edges(&self, io: &mut LexIo) -> Result<()> {
        if self.held.lock().unwrap().edges_ready {
            return Ok(());
        }
        let sec = self.sections[container::SEC_EDGES];
        let len = sec.len.min(self.edges_head.unwrap_or(OPEN_PREFETCH_BYTES));
        self.fetch(&[Range::new(sec.offset, len)], io, Residency::Resident)
            .await?;
        self.run(io, true, false, |h| {
            Self::segment(h)
                .edges(&h.source)
                .expect("has_edges")?
                .kinds()?;
            Ok(())
        })
        .await?;
        self.held.lock().unwrap().edges_ready = true;
        Ok(())
    }

    /// Reads the edges of a segment that has some: `f` is called again with each round of bytes that it asked for.
    /// `keep`: hold the bytes over the budget too, for a next question about the same nodes.
    pub(crate) async fn edges<T>(
        &self,
        io: &mut LexIo,
        keep: bool,
        f: impl for<'a> Fn(&Edges<SubSource<'a, Prefetched>>) -> std::result::Result<T, SourceError>,
    ) -> Result<T> {
        self.ensure_edges(io).await?;
        self.run_within(io, false, keep, Some(EDGE_ROUND_READS), |h| {
            let e = Self::segment(h).edges(&h.source).expect("has_edges")?;
            Ok(f(&e)?)
        })
        .await
    }

    /// Fetches the parts of `ranges` not held yet (coalesced, clipped to the object) and feeds them.
    async fn fetch(&self, ranges: &[Range], io: &mut LexIo, residency: Residency) -> Result<()> {
        let wanted: Vec<Range> = coalesce(ranges, PLAN_GAP)
            .into_iter()
            .filter(|r| r.offset < self.size)
            .map(|r| Range::new(r.offset, r.len.min(self.size - r.offset)))
            .collect();
        let missing = self.held.lock().unwrap().source.missing(&wanted);
        if missing.is_empty() {
            return Ok(());
        }
        let blob: Vec<ByteRange> = missing
            .iter()
            .map(|r| ByteRange::new(r.offset, r.len))
            .collect();
        let mut parts: Option<Vec<Vec<u8>>> = None;
        if blob.len() > 1 {
            if let Some(f) = self.store.get_ranges(&self.key, &blob) {
                parts = f.await?;
            }
        }
        let parts = match parts {
            Some(p) => p,
            None => {
                let reads: Vec<BoxFuture<'_, Result<Vec<u8>>>> = blob
                    .iter()
                    .map(|r| {
                        let r = *r;
                        Box::pin(async move {
                            self.store.get(&self.key, Some(r)).await?.ok_or_else(|| {
                                Error::not_found(format!("missing segment {}", self.key))
                            })
                        }) as BoxFuture<'_, Result<Vec<u8>>>
                    })
                    .collect();
                try_join_all(reads).await?
            }
        };
        if parts.len() != missing.len() {
            return Err(Error::corrupt(format!(
                "{}: the store returned {} of {} ranges",
                self.key,
                parts.len(),
                missing.len()
            )));
        }
        let mut h = self.held.lock().unwrap();
        for (m, p) in missing.iter().zip(parts) {
            io.bytes += p.len() as u64;
            if p.len() as u64 != m.len {
                return Err(Error::corrupt(format!(
                    "{}: asked {} bytes at {}, got {}",
                    self.key,
                    m.len,
                    m.offset,
                    p.len()
                )));
            }
            h.source
                .insert(m.offset, p)
                .map_err(|e| Error::corrupt(format!("{}: {e}", self.key)))?;
            match residency {
                Residency::Transient => {
                    h.transient.push(*m);
                    h.transient_bytes += m.len;
                }
                Residency::Resident => {}
                Residency::Until(end) if m.end() > end => {
                    let res = end.saturating_sub(m.offset);
                    let t = Range::new(m.offset + res, m.len - res);
                    if t.len > 0 {
                        h.transient.push(t);
                        h.transient_bytes += t.len;
                    }
                }
                Residency::Until(_) => {}
            }
        }
        io.ranges += missing.len() as u64;
        io.rounds += 1;
        Ok(())
    }

    /// Calls `f` until it stops asking for bytes, fetching what it asks for (at most 8 rounds).
    async fn run<T>(
        &self,
        io: &mut LexIo,
        resident: bool,
        skip_trim: bool,
        f: impl Fn(&Held) -> Step<T>,
    ) -> Result<T> {
        self.run_within(io, resident, skip_trim, None, f).await
    }

    /// [`Self::run`] that makes about `max_ranges` reads in a round ([`coalesce_to`]).
    async fn run_within<T>(
        &self,
        io: &mut LexIo,
        resident: bool,
        skip_trim: bool,
        max_ranges: Option<usize>,
        f: impl Fn(&Held) -> Step<T>,
    ) -> Result<T> {
        let most = if max_ranges.is_some() {
            EDGE_MAX_ROUNDS
        } else {
            MAX_ROUNDS
        };
        let mut round = 0;
        loop {
            let step = {
                let mut h = self.held.lock().unwrap();
                let r = f(&h);
                if r.is_ok() && !skip_trim {
                    trim(&mut h, self.transient_budget);
                }
                r
            };
            match step {
                Ok(v) => return Ok(v),
                Err(Stop::Failed(e)) => return Err(e),
                Err(Stop::Missing(ranges)) => {
                    if round >= most {
                        return Err(Error::corrupt(format!(
                            "{}: still missing {} range(s) after {most} rounds",
                            self.key,
                            ranges.len()
                        )));
                    }
                    round += 1;
                    let res = if resident {
                        Residency::Resident
                    } else {
                        Residency::Transient
                    };
                    let ranges = match max_ranges {
                        Some(max) => coalesce_to(&ranges, max),
                        None => ranges,
                    };
                    self.fetch(&ranges, io, res).await?;
                }
            }
        }
    }

    fn segment(h: &Held) -> &Segment {
        h.seg.as_ref().expect("opened")
    }

    /// `[df, postings range]` of each term (`None` when the segment lacks it).
    async fn lookup(&self, terms: &[String], io: &mut LexIo) -> Result<Vec<Option<TermInfo>>> {
        if !self.has_lex {
            return Ok(vec![None; terms.len()]);
        }
        let refs: Vec<&str> = terms.iter().map(String::as_str).collect();
        self.run(io, false, false, |h| {
            let t = Self::segment(h).terms(&h.source).expect("has_lex")?;
            Ok(t.lookup(&refs)?)
        })
        .await
    }

    /// BM25 top `k` of this segment with corpus-wide statistics (the wasm `SegmentReader.search`).
    #[allow(clippy::too_many_arguments)]
    async fn search(
        &self,
        infos: &[Option<TermInfo>],
        dfs: &[f64],
        weights: &[f32],
        stats: Stats,
        k1: f64,
        b: f64,
        k: usize,
        hidden: Option<(&TombState, u64)>,
        allow: Option<&Tombstones>,
        io: &mut LexIo,
    ) -> Result<Vec<(u32, f32)>> {
        let scoring = stats.scoring(k1, b);
        let terms: Vec<QueryTerm> = infos
            .iter()
            .zip(dfs)
            .zip(weights)
            .filter_map(|((i, &df), &w)| {
                i.map(|info| QueryTerm {
                    info,
                    idf: stats.idf(df.max(0.0) as u64),
                    weight: w,
                })
            })
            .collect();
        if !self.has_lex || terms.is_empty() {
            return Ok(Vec::new());
        }
        let post = self.sections[container::SEC_POSTINGS];
        let head = Range::new(post.offset, POSTINGS_HEADER_LEN.min(post.len));
        self.run(io, false, false, |h| {
            if !h.source.holds(head) {
                // A lazy open did not read the postings header: ask for it with every list, in one round.
                let mut plan = Plan::new();
                plan.push(head);
                for t in &terms {
                    if t.info.df > 0 && t.weight != 0.0 {
                        let r = t.info.postings;
                        if r.offset >= POSTINGS_HEADER_LEN
                            && r.offset.checked_add(r.len).is_some_and(|e| e <= post.len)
                        {
                            plan.push(Range::new(post.offset + r.offset, r.len));
                        }
                    }
                }
                plan.coalesce(PLAN_GAP);
                let missing = h.source.missing(plan.ranges());
                if !missing.is_empty() {
                    return Err(Stop::Missing(missing));
                }
            }
            let p = Self::segment(h).postings(&h.source).expect("has_lex")?;
            // Made here, after the reads: the segments that wait for theirs do not each hold a set.
            let skip = hidden.and_then(|(tomb, added_rev)| tomb.for_segment(added_rev));
            let hits = p.search_in(&terms, &scoring, k, skip.as_deref(), allow)?;
            Ok(hits.into_iter().map(|h| (h.id, h.score)).collect())
        })
        .await
    }

    /// The entries of `ids` (`None` where the segment has none), with texts when asked and stored.
    async fn docs_get(
        &self,
        ids: &[u32],
        with_text: bool,
        io: &mut LexIo,
    ) -> Result<Vec<Option<DocRecord>>> {
        if !self.has_docs {
            return Ok(vec![None; ids.len()]);
        }
        self.run(io, false, false, |h| {
            let d = Self::segment(h).docs(&h.source).expect("has_docs")?;
            let entries: Vec<Option<DocEntry>> = d.lookup(ids)?;
            let texts = if with_text && d.has_text() {
                let present: Vec<DocEntry> = entries.iter().flatten().cloned().collect();
                Some(d.texts(&present)?)
            } else {
                None
            };
            let mut tx = texts.map(|t| t.into_iter());
            Ok(entries
                .into_iter()
                .map(|e| {
                    e.map(|e| {
                        let text = tx.as_mut().and_then(|it| it.next());
                        DocRecord {
                            id: e.id,
                            meta: e.meta,
                            attrs: e.attrs,
                            text,
                        }
                    })
                })
                .collect())
        })
        .await
    }

    /// The id of each key in this segment (`None` when it lacks the key).
    async fn keys_get(&self, keys: &[String], io: &mut LexIo) -> Result<Vec<Option<u32>>> {
        if !self.has_keys {
            return Ok(vec![None; keys.len()]);
        }
        let refs: Vec<&str> = keys.iter().map(String::as_str).collect();
        self.run(io, false, false, |h| {
            let k = Self::segment(h).keys(&h.source).expect("has_keys")?;
            Ok(k.lookup(&refs)?)
        })
        .await
    }

    /// Up to `limit` keys with `prefix` (after `after`), in key order, and whether more follow.
    async fn keys_list(
        &self,
        prefix: &str,
        after: Option<&str>,
        limit: usize,
        io: &mut LexIo,
    ) -> Result<(Vec<(String, u32)>, bool)> {
        if !self.has_keys {
            return Ok((Vec::new(), false));
        }
        self.run(io, false, false, |h| {
            let k = Self::segment(h).keys(&h.source).expect("has_keys")?;
            let page = k.list(prefix, after, limit)?;
            Ok((page.entries, page.more))
        })
        .await
    }
}

#[derive(Clone, Copy)]
enum Residency {
    /// Evicted once the transient bytes pass the budget.
    Transient,
    /// Kept.
    Resident,
    /// Kept up to this offset, transient after it.
    Until(u64),
}

/// Evicts the transient bytes once they pass `budget` (resident parts stay).
fn trim(h: &mut Held, budget: u64) {
    if h.transient_bytes <= budget || h.transient.is_empty() {
        return;
    }
    for r in std::mem::take(&mut h.transient) {
        h.source.evict(r);
    }
    h.transient_bytes = 0;
}

/// `(n, bucket_docs)` of `meta.docs`.
fn meta_docs(meta: &str) -> Option<(u64, Option<u64>)> {
    let v: serde_json::Value = serde_json::from_str(meta).ok()?;
    let d = v.get("docs")?;
    let n = d.get("n")?.as_f64()?;
    Some((
        n as u64,
        d.get("bucket_docs")
            .and_then(serde_json::Value::as_f64)
            .map(|b| b as u64),
    ))
}

/// `head_nbytes` of `meta.edges`.
fn edges_head(meta: &str) -> Option<u64> {
    let v: serde_json::Value = serde_json::from_str(meta).ok()?;
    v.get("edges")?.get("head_nbytes")?.as_u64()
}

/// One BM25 hit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LexHit {
    pub id: u32,
    /// BM25 score (float32) with corpus-wide statistics.
    pub score: f32,
}

/// The result of a keyword search.
#[derive(Clone, Debug, PartialEq)]
pub struct LexSearchResult {
    pub hits: Vec<LexHit>,
    /// The query's tokens (after the index's tokenizer).
    pub tokens: Vec<String>,
    /// Distinct tokens found in at least one segment.
    pub found: usize,
    /// Corpus-wide counts the scores use.
    pub num_docs: u64,
    pub total_len: u64,
    /// Lexical segments searched.
    pub segments: usize,
    /// With a filter: the list depth used, and the candidates the filter dropped.
    pub depth: Option<usize>,
    pub filter_dropped: Option<usize>,
    pub io: LexIo,
    /// For each hit, the position of the segment its score came from (in the revision's segment list).
    pub(crate) seg_hint: HashMap<u32, usize>,
}

/// Options of a keyword search.
#[derive(Clone, Debug, Default)]
pub struct LexSearchOptions {
    /// Compiled filter words (see [`Index::compile_filter`](crate::Index::compile_filter)); empty = none.
    pub filter: Vec<u32>,
    /// With a filter: the first list depth (default `max(4k, 32)`).
    pub filter_depth: Option<usize>,
    /// With a filter: the deepest list (default 65,536).
    pub max_depth: Option<usize>,
    /// Only these ids may be returned (a must-clause); an empty list returns nothing.
    pub ids: Option<Vec<u32>>,
}

/// One page of a key listing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeyPage {
    /// `(key, id)` in key order.
    pub entries: Vec<(String, u32)>,
    /// Whether more keys with the prefix may follow: continue with `after: next`.
    pub more: bool,
    pub next: Option<String>,
}

/// The lexical index of one revision: its segments, tokenizer and tombstones.
pub(crate) struct LexIndex {
    config: LexConfig,
    /// Oldest first.
    pub segments: Vec<(SegmentRef, Arc<LexSegment>)>,
    /// For each segment: [`replaces_older`].
    replaces: Vec<bool>,
    tomb: Option<Arc<TombState>>,
    tokenizer: Mutex<Tokenizer>,
}

/// Whether the write of a segment hid the older copies of every document in it. An id that is live in an older segment
/// is then not in this one. The writer says so (`replaces`): the length of its tombstone set does not, because a
/// `replace: false` upsert of chunks has a set too, of the chunks that it drops. False for a merged segment, and for
/// one of a writer that does not say.
fn replaces_older(r: &SegmentRef, tomb: Option<&TombState>) -> bool {
    r.replaces && tomb.is_some_and(|t| t.has_set_of(r.added_rev))
}

impl LexIndex {
    pub fn new(
        config: LexConfig,
        segments: Vec<(SegmentRef, Arc<LexSegment>)>,
        tomb: Option<Arc<TombState>>,
    ) -> Result<LexIndex> {
        let json = match &config.tokenizer {
            Some(t) => t.to_string(),
            None => "{}".to_string(),
        };
        let cfg = TokenizerConfig::from_json(&json)
            .map_err(|e| Error::invalid(format!("tokenizer: {e}")))?;
        let tokenizer =
            Tokenizer::new(&cfg).map_err(|e| Error::invalid(format!("tokenizer: {e}")))?;
        let replaces = segments
            .iter()
            .map(|(r, _)| replaces_older(r, tomb.as_deref()))
            .collect();
        Ok(LexIndex {
            config,
            replaces,
            segments,
            tomb,
            tokenizer: Mutex::new(tokenizer),
        })
    }

    /// The segments with edges, each with the documents whose edges are hidden in it.
    pub(crate) fn edge_segments(&self) -> Vec<(Arc<LexSegment>, Option<Arc<Tombstones>>)> {
        (self.segments.iter())
            .filter(|(_, seg)| seg.has_edges)
            .map(|(r, seg)| {
                let hidden = self.tomb.as_ref().and_then(|t| t.for_edges(r.added_rev));
                (seg.clone(), hidden)
            })
            .collect()
    }

    /// The tokens of `text` under the index's tokenizer.
    pub fn tokenize(&self, text: &str) -> Vec<String> {
        self.tokenizer.lock().unwrap().tokenize(text)
    }

    fn stats(&self) -> Stats {
        let mut s = Stats::default();
        for (_, seg) in &self.segments {
            if seg.has_lex {
                s.add(Stats {
                    num_docs: seg.num_docs,
                    total_len: seg.total_len,
                });
            }
        }
        s
    }

    fn hides(&self, id: u32, added_rev: u64) -> bool {
        self.tomb
            .as_ref()
            .is_some_and(|t| t.hides_in_segment(id, added_rev))
    }

    /// BM25 top `k` over every segment; with a filter, the list is taken deeper until `k` hits pass it.
    pub async fn search(
        &self,
        text: &str,
        k: usize,
        opts: &LexSearchOptions,
    ) -> Result<LexSearchResult> {
        if opts.filter.is_empty() {
            return self.search_unfiltered(text, k, opts.ids.as_deref()).await;
        }
        let filter = AttrFilter::from_words(&opts.filter)?;
        let mut attrs_of: HashMap<u32, u32> = HashMap::new();
        let mut depth = opts.filter_depth.unwrap_or((4 * k).max(32)).max(k);
        let max_depth = opts.max_depth.unwrap_or(1 << 16).max(depth);
        let mut io = LexIo::default();
        loop {
            let raw = self
                .search_unfiltered(text, depth, opts.ids.as_deref())
                .await?;
            io.add(raw.io);
            let unknown: Vec<u32> = raw
                .hits
                .iter()
                .map(|h| h.id)
                .filter(|id| !attrs_of.contains_key(id))
                .collect();
            if !unknown.is_empty() {
                let (found, dio) = self.attrs(&unknown, &raw.seg_hint).await?;
                io.add(dio);
                for id in unknown {
                    attrs_of.insert(id, found.get(&id).copied().unwrap_or(0));
                }
            }
            let mut hits: Vec<LexHit> = raw
                .hits
                .iter()
                .copied()
                .filter(|h| filter.as_ref().is_none_or(|f| f.matches(attrs_of[&h.id])))
                .collect();
            let dropped = raw.hits.len() - hits.len();
            if hits.len() >= k || raw.hits.len() < depth || depth >= max_depth {
                hits.truncate(k);
                let seg_hint = hits
                    .iter()
                    .filter_map(|h| raw.seg_hint.get(&h.id).map(|s| (h.id, *s)))
                    .collect();
                return Ok(LexSearchResult {
                    hits,
                    depth: Some(depth),
                    filter_dropped: Some(dropped),
                    io,
                    seg_hint,
                    ..raw
                });
            }
            depth = max_depth.min(depth * 4);
        }
    }

    async fn search_unfiltered(
        &self,
        text: &str,
        k: usize,
        ids: Option<&[u32]>,
    ) -> Result<LexSearchResult> {
        let tokens = self.tokenize(text);
        let mut distinct: Vec<String> = Vec::new();
        let mut weights: HashMap<String, f32> = HashMap::new();
        for t in &tokens {
            let w = weights.entry(t.clone()).or_insert(0.0);
            if *w == 0.0 {
                distinct.push(t.clone());
            }
            *w += 1.0;
        }
        let lex: Vec<usize> = (0..self.segments.len())
            .filter(|&i| self.segments[i].1.has_lex)
            .collect();
        let stats = self.stats();
        let mut res = LexSearchResult {
            hits: Vec::new(),
            tokens,
            found: 0,
            num_docs: stats.num_docs,
            total_len: stats.total_len,
            segments: lex.len(),
            depth: None,
            filter_dropped: None,
            io: LexIo::default(),
            seg_hint: HashMap::new(),
        };
        if distinct.is_empty() || lex.is_empty() || k < 1 {
            return Ok(res);
        }
        // A must-clause with no ids allows nothing.
        let allow = match ids {
            Some([]) => return Ok(res),
            Some(ids) => {
                let mut v = ids.to_vec();
                v.sort_unstable();
                v.dedup();
                Some(Tombstones::from_ids(&v))
            }
            None => None,
        };
        let lookups: Vec<BoxFuture<'_, Result<(Vec<Option<TermInfo>>, LexIo)>>> = lex
            .iter()
            .map(|&i| {
                let seg = &self.segments[i].1;
                let distinct = &distinct;
                Box::pin(async move {
                    let mut io = LexIo::default();
                    let r = seg.lookup(distinct, &mut io).await?;
                    Ok((r, io))
                }) as BoxFuture<'_, _>
            })
            .collect();
        let mut infos = Vec::with_capacity(lex.len());
        for r in join_all(lookups).await {
            let (inf, io) = r?;
            res.io.add(io);
            infos.push(inf);
        }
        let mut dfs = vec![0f64; distinct.len()];
        for inf in &infos {
            for (i, t) in inf.iter().enumerate() {
                if let Some(t) = t {
                    dfs[i] += t.df as f64;
                }
            }
        }
        res.found = dfs.iter().filter(|&&d| d > 0.0).count();
        if res.found == 0 {
            return Ok(res);
        }
        let w: Vec<f32> = distinct.iter().map(|t| weights[t]).collect();
        let (k1, b) = (self.config.k1, self.config.b);
        let scores: Vec<BoxFuture<'_, Result<Option<(Vec<(u32, f32)>, LexIo)>>>> = lex
            .iter()
            .enumerate()
            .map(|(j, &i)| {
                let (r, seg) = &self.segments[i];
                let (inf, dfs, w, allow) = (&infos[j], &dfs, &w, allow.as_ref());
                let hidden = self.tomb.as_deref().map(|t| (t, r.added_rev));
                Box::pin(async move {
                    if inf.iter().all(Option::is_none) {
                        return Ok(None);
                    }
                    let mut io = LexIo::default();
                    let hits = seg
                        .search(inf, dfs, w, stats, k1, b, k, hidden, allow, &mut io)
                        .await?;
                    Ok(Some((hits, io)))
                }) as BoxFuture<'_, _>
            })
            .collect();
        let mut best: HashMap<u32, (f32, usize)> = HashMap::new();
        for (j, r) in join_all(scores).await.into_iter().enumerate() {
            let Some((hits, io)) = r? else { continue };
            res.io.add(io);
            let seg_idx = lex[j];
            for (id, score) in hits {
                match best.get(&id) {
                    Some(&(s, si)) if !(score > s || (score == s && seg_idx > si)) => {}
                    _ => {
                        best.insert(id, (score, seg_idx));
                    }
                }
            }
        }
        let mut sorted: Vec<(u32, (f32, usize))> = best.into_iter().collect();
        sorted.sort_by(|a, b| {
            b.1 .0
                .partial_cmp(&a.1 .0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.cmp(&b.0))
        });
        sorted.truncate(k);
        for (id, (_, si)) in &sorted {
            if self.segments[*si].1.has_docs {
                res.seg_hint.insert(*id, *si);
            }
        }
        res.hits = sorted
            .into_iter()
            .map(|(id, (score, _))| LexHit { id, score })
            .collect();
        Ok(res)
    }

    /// Resolves ids through the `docs` sections: the newest copy not hidden by a later tombstone set. With
    /// `hint` (id -> segment position), a hinted id is read from that segment, and from newer ones if it is not
    /// there. Ids without a live entry are absent.
    pub async fn docs(
        &self,
        ids: &[u32],
        with_text: bool,
        hint: Option<&HashMap<u32, usize>>,
    ) -> Result<(HashMap<u32, DocRecord>, LexIo)> {
        let mut io = LexIo::default();
        let mut out: HashMap<u32, DocRecord> = HashMap::new();
        let mut unique: Vec<u32> = Vec::new();
        let mut seen = HashSet::new();
        for &id in ids {
            if seen.insert(id) {
                unique.push(id);
            }
        }
        if unique.is_empty() {
            return Ok((out, io));
        }
        let reqs = self.docs_requests(&unique, |i, id, added_rev| {
            match hint.and_then(|h| h.get(&id)) {
                Some(&h) => i == h,
                None => !self.hides(id, added_rev),
            }
        });
        self.docs_pass(&reqs, with_text, &mut out, &mut io).await?;
        if let Some(hint) = hint.filter(|h| !h.is_empty()) {
            let missed: Vec<u32> = unique
                .iter()
                .copied()
                .filter(|id| !out.contains_key(id) && hint.contains_key(id))
                .collect();
            if !missed.is_empty() {
                let fallback = self.docs_requests(&missed, |i, id, added_rev| {
                    i > hint[&id] && !self.hides(id, added_rev)
                });
                self.docs_pass(&fallback, with_text, &mut out, &mut io)
                    .await?;
            }
        }
        Ok((out, io))
    }

    /// The attribute words of the hits `ids`: of the newest live copy of each, as [`Self::docs`] without a hint finds
    /// it; an id without a live entry is absent. A hit is live in the segment its score came from (`hint`), so only
    /// that segment is read, and the newer ones that can hold another copy ([`replaces_older`]). The others are read
    /// for an id with no entry there.
    async fn attrs(
        &self,
        ids: &[u32],
        hint: &HashMap<u32, usize>,
    ) -> Result<(HashMap<u32, u32>, LexIo)> {
        let mut io = LexIo::default();
        let mut out = HashMap::new();
        let first = |i: usize, id: u32| {
            hint.get(&id)
                .is_none_or(|&h| i == h || (i > h && !self.replaces[i]))
        };
        let reqs = self.docs_requests(ids, |i, id, added_rev| {
            first(i, id) && !self.hides(id, added_rev)
        });
        self.docs_pass(&reqs, false, &mut out, &mut io).await?;
        let missed: Vec<u32> = ids
            .iter()
            .copied()
            .filter(|id| !out.contains_key(id))
            .collect();
        let rest = self.docs_requests(&missed, |i, id, added_rev| {
            !first(i, id) && !self.hides(id, added_rev)
        });
        self.docs_pass(&rest, false, &mut out, &mut io).await?;
        Ok((out.into_iter().map(|(id, d)| (id, d.attrs)).collect(), io))
    }

    /// For each segment with a `docs` section: the ids that `wants(segment position, id, added_rev)` asks of it.
    fn docs_requests(
        &self,
        ids: &[u32],
        wants: impl Fn(usize, u32, u64) -> bool,
    ) -> Vec<(usize, Vec<u32>)> {
        let mut reqs = Vec::new();
        for (i, (r, seg)) in self.segments.iter().enumerate() {
            if !seg.has_docs {
                continue;
            }
            let want: Vec<u32> = ids
                .iter()
                .copied()
                .filter(|&id| wants(i, id, r.added_rev))
                .collect();
            if !want.is_empty() {
                reqs.push((i, want));
            }
        }
        reqs
    }

    /// Reads every request concurrently and takes the results newest segment first (the first copy wins).
    async fn docs_pass(
        &self,
        reqs: &[(usize, Vec<u32>)],
        with_text: bool,
        out: &mut HashMap<u32, DocRecord>,
        io: &mut LexIo,
    ) -> Result<()> {
        if reqs.is_empty() {
            return Ok(());
        }
        let futs: Vec<BoxFuture<'_, Result<(Vec<Option<DocRecord>>, LexIo)>>> = reqs
            .iter()
            .map(|(i, want)| {
                let seg = &self.segments[*i].1;
                Box::pin(async move {
                    let mut sio = LexIo::default();
                    seg.ensure_docs(&mut sio).await?;
                    let got = seg.docs_get(want, with_text, &mut sio).await?;
                    Ok((got, sio))
                }) as BoxFuture<'_, _>
            })
            .collect();
        let results = join_all(futs).await;
        for ((_, want), r) in reqs.iter().zip(results).rev() {
            if !want.iter().any(|id| !out.contains_key(id)) {
                continue;
            }
            let (got, sio) = r?;
            io.add(sio);
            for (id, g) in want.iter().zip(got) {
                if let Some(mut g) = g {
                    if out.contains_key(id) {
                        continue;
                    }
                    if !with_text {
                        g.text = None;
                    }
                    g.id = *id;
                    out.insert(*id, g);
                }
            }
        }
        Ok(())
    }

    /// Resolves keys to ids, newest segment first: a key's newest copy decides, and a hidden copy means the key
    /// is absent. `hints` receives id -> segment position.
    pub async fn resolve_keys(
        &self,
        keys: &[String],
        hints: Option<&mut HashMap<u32, usize>>,
    ) -> Result<(HashMap<String, u32>, LexIo)> {
        self.resolve_keys_before(keys, self.segments.len(), hints)
            .await
    }

    /// [`Self::resolve_keys`] from the oldest `before` segments only: what the keys resolve to when no newer segment
    /// has them.
    pub(crate) async fn resolve_keys_before(
        &self,
        keys: &[String],
        before: usize,
        mut hints: Option<&mut HashMap<u32, usize>>,
    ) -> Result<(HashMap<String, u32>, LexIo)> {
        let mut io = LexIo::default();
        let mut out = HashMap::new();
        let mut unique: Vec<String> = Vec::new();
        for k in keys {
            if !unique.contains(k) {
                unique.push(k.clone());
            }
        }
        if unique.is_empty() {
            return Ok((out, io));
        }
        let segs: Vec<usize> = (0..before.min(self.segments.len()))
            .filter(|&i| self.segments[i].1.has_keys)
            .collect();
        let futs: Vec<BoxFuture<'_, Result<(Vec<Option<u32>>, LexIo)>>> = segs
            .iter()
            .map(|&i| {
                let seg = &self.segments[i].1;
                let unique = &unique;
                Box::pin(async move {
                    let mut sio = LexIo::default();
                    seg.ensure_keys(&mut sio).await?;
                    let got = seg.keys_get(unique, &mut sio).await?;
                    Ok((got, sio))
                }) as BoxFuture<'_, _>
            })
            .collect();
        let results = join_all(futs).await;
        let mut decided: HashSet<String> = HashSet::new();
        for (&i, r) in segs.iter().zip(results).rev() {
            if decided.len() == unique.len() {
                continue;
            }
            let (got, sio) = r?;
            io.add(sio);
            let added = self.segments[i].0.added_rev;
            for (key, id) in unique.iter().zip(got) {
                if decided.contains(key) {
                    continue;
                }
                let Some(id) = id else { continue };
                decided.insert(key.clone());
                if !self.hides(id, added) {
                    out.insert(key.clone(), id);
                    if let Some(h) = hints.as_deref_mut() {
                        h.insert(id, i);
                    }
                }
            }
        }
        Ok((out, io))
    }

    /// Keys with `prefix` in key order over every segment (the newest copy of a key decides), paged.
    pub async fn list_keys(
        &self,
        prefix: &str,
        after: Option<&str>,
        limit: Option<usize>,
    ) -> Result<(KeyPage, LexIo)> {
        let mut io = LexIo::default();
        let limit = limit.unwrap_or(100).min(MAX_LIST_KEYS);
        let segs: Vec<usize> = (0..self.segments.len())
            .filter(|&i| self.segments[i].1.has_keys)
            .collect();
        if limit == 0 || segs.is_empty() {
            return Ok((
                KeyPage {
                    entries: Vec::new(),
                    more: false,
                    next: None,
                },
                io,
            ));
        }
        let futs: Vec<BoxFuture<'_, Result<((Vec<(String, u32)>, bool), LexIo)>>> = segs
            .iter()
            .map(|&i| {
                let seg = &self.segments[i].1;
                Box::pin(async move {
                    let mut sio = LexIo::default();
                    seg.ensure_keys(&mut sio).await?;
                    let page = seg.keys_list(prefix, after, limit, &mut sio).await?;
                    Ok((page, sio))
                }) as BoxFuture<'_, _>
            })
            .collect();
        let mut pages = Vec::with_capacity(segs.len());
        for r in join_all(futs).await {
            let (p, sio) = r?;
            io.add(sio);
            pages.push(p);
        }
        let mut decided: HashSet<String> = HashSet::new();
        let mut live: Vec<(String, u32)> = Vec::new();
        let mut cursor: Option<String> = None;
        for (j, (entries, more)) in pages.into_iter().enumerate().rev() {
            if more {
                if let Some((last, _)) = entries.last() {
                    if cursor.as_deref().is_none_or(|c| last.as_str() < c) {
                        cursor = Some(last.clone());
                    }
                }
            }
            let added = self.segments[segs[j]].0.added_rev;
            for (key, id) in entries {
                if !decided.insert(key.clone()) {
                    continue;
                }
                if !self.hides(id, added) {
                    live.push((key, id));
                }
            }
        }
        // UTF-8 byte order, the order of the key sections and of the `after` cursor in the core.
        live.sort_by(|a, b| a.0.cmp(&b.0));
        let mut more = false;
        let mut next = None;
        if let Some(c) = cursor {
            live.retain(|(k, _)| *k <= c);
            more = true;
            next = Some(c);
        }
        if live.len() > limit {
            live.truncate(limit);
            more = true;
            next = Some(live[limit - 1].0.clone());
        }
        Ok((
            KeyPage {
                entries: live,
                more,
                next,
            },
            io,
        ))
    }
}

/// Bounds of a lexical open: how many bytes beyond the resident parts each segment keeps.
pub(crate) async fn open_segments(
    store: &Arc<dyn BlobStore>,
    refs: &[SegmentRef],
    cache: &Mutex<HashMap<String, Arc<LexSegment>>>,
    transient_budget: u64,
) -> Result<(Vec<(SegmentRef, Arc<LexSegment>)>, LexIo)> {
    let mut io = LexIo::default();
    let futs: Vec<BoxFuture<'_, Result<(Arc<LexSegment>, LexIo)>>> = refs
        .iter()
        .map(|r| {
            let store = store.clone();
            Box::pin(async move {
                if let Some(s) = cache.lock().unwrap().get(&r.key).cloned() {
                    return Ok((s, LexIo::default()));
                }
                let mut sio = LexIo::default();
                let seg = Arc::new(LexSegment::open(store, r, transient_budget, &mut sio).await?);
                let seg = cache
                    .lock()
                    .unwrap()
                    .entry(r.key.clone())
                    .or_insert(seg)
                    .clone();
                Ok((seg, sio))
            }) as BoxFuture<'_, _>
        })
        .collect();
    let mut out = Vec::with_capacity(refs.len());
    for (r, res) in refs.iter().zip(join_all(futs).await) {
        let (seg, sio) = res?;
        io.add(sio);
        out.push((r.clone(), seg));
    }
    Ok((out, io))
}
