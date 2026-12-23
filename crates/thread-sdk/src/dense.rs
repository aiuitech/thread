//! The dense query path (`docs/query-path.md`):
//!
//! 1. route: rank the cells by `q · mean` (flat) or through the coarse groups, build the PQ table (format 3);
//! 2. phase 1: read the scan prefix of each probed slab (all at once), scan it with the tombstones and the
//!    filter applied before top-k insertion; scan every delta segment (int8 scores, final);
//! 3. phase 2: re-score the global top `T` of the slab candidates with their int8 rerank records, one
//!    multi-range read per slab;
//! 4. the top `k` over reranked slab hits and delta hits, one copy per id.

use std::collections::HashMap;
use std::sync::Arc;

use thread_core::delta::DeltaView;
use thread_core::filter::AttrFilter;
use thread_core::pq::{Codebook, QueryTable};
use thread_core::route::Router;
use thread_core::search::{rerank_records, scan_delta, scan_slab, scan_slab_pq};
use thread_core::slab::{Entry, SlabView};
use thread_core::tomb::Tombstones;
use thread_core::topk::TopK;

use crate::error::{Error, Result};
use crate::join::{join2, join_all, try_join_all};
use crate::revision::{get_required, RevState};
use crate::store::{BlobStore, BoxFuture, ByteRange};
use crate::wire::{keys, LEGACY_DEFAULTS};

/// A filtered query's default `max_nprobe`, as a multiple of `nprobe`.
pub const FILTER_WIDEN: u32 = 4;
/// Rerank records of one slab within this span share one range.
pub const MULTI_COALESCE: u64 = 4 * 1024;

/// The routing table and PQ codebook of a generation.
pub(crate) struct Base {
    pub router: Router,
    pub pq: Option<Codebook>,
}

/// Reads `coarse.f32`, `fine.f32` and the PQ codebook (format 3) of a revision.
pub(crate) async fn load_base(store: &dyn BlobStore, rev: &RevState) -> Result<Base> {
    let m = &rev.manifest;
    let files = &m.files;
    let coarse_f = get_required(store, &files.coarse);
    let fine_f = get_required(store, &files.fine);
    let pq_f: BoxFuture<'_, Result<Option<Vec<u8>>>> = match &files.pq {
        Some(k) => Box::pin(async move { get_required(store, k).await.map(Some) }),
        None => Box::pin(async { Ok(None) }),
    };
    let (cf, (ff, pf)) = join2(Box::pin(coarse_f), Box::pin(join2(Box::pin(fine_f), pq_f))).await;
    let (c, f, p) = (cf?, ff?, pf?);
    if m.format == 3 && p.is_none() {
        return Err(Error::corrupt(format!(
            "format 3 generation {} has no PQ codebook",
            rev.gen
        )));
    }
    let (dim, k1, k2) = (m.dim as usize, m.k1 as usize, m.k2 as usize);
    let coarse = as_f32(&c, &files.coarse)?;
    let fine = as_f32(&f, &files.fine)?;
    if coarse.len() != k1 * dim || fine.len() != k1 * k2 * dim {
        return Err(Error::corrupt("centroid buffer size mismatch"));
    }
    let pq = match p {
        Some(b) => {
            let cb = Codebook::from_bytes(&b)?;
            if cb.dim != dim || m.pq_m.is_some_and(|pm| pm as usize != cb.m) {
                return Err(Error::corrupt(format!(
                    "{} is dim {} m {}, manifest dim {dim} pq m {:?}",
                    files.pq.as_deref().unwrap_or("pq"),
                    cb.dim,
                    cb.m,
                    m.pq_m
                )));
            }
            Some(cb)
        }
        None => None,
    };
    Ok(Base {
        router: Router::new(dim, k1, k2, &coarse, fine),
        pq,
    })
}

fn as_f32(b: &[u8], what: &str) -> Result<Vec<f32>> {
    if !b.len().is_multiple_of(4) {
        return Err(Error::corrupt(format!("{what} is not f32-aligned")));
    }
    Ok(b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

/// Options of a dense query. An absent value takes the manifest's default (`manifest.defaults`).
#[derive(Clone, Debug, Default)]
pub struct QueryOptions {
    /// Results to return (default 10).
    pub top_k: Option<u32>,
    /// Cells to scan.
    pub nprobe: Option<u32>,
    /// Scan-tier candidates re-scored with the int8 tier (formats 2 and 3); 0 skips phase 2.
    pub rerank: Option<u32>,
    /// Coarse groups to probe (two-level indexes); 0 = flat routing over every cell.
    pub pc: Option<u32>,
    /// Also return each hit's payload.
    pub return_payload: bool,
    /// Compiled attribute filter words; empty = none.
    pub filter: Vec<u32>,
    /// With a filter: scan more cells in routing order, in batches, until `max(top_k, rerank)` candidates pass it
    /// or this many cells were scanned (default `4 * nprobe`, at most every cell).
    pub max_nprobe: Option<u32>,
}

/// One dense hit.
#[derive(Clone, Debug, PartialEq)]
pub struct Hit {
    pub id: u32,
    /// Cosine similarity: int8-tier scale for reranked slab hits and delta hits, scan-tier scale when rerank is 0.
    pub score: f32,
    /// The attribute word stored with the vector.
    pub attrs: u32,
    pub source: HitSource,
    /// With `return_payload`: the payload bytes (empty when none was stored).
    pub payload: Option<Vec<u8>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HitSource {
    Slab,
    Delta,
}

impl HitSource {
    pub fn as_str(self) -> &'static str {
        match self {
            HitSource::Slab => "slab",
            HitSource::Delta => "delta",
        }
    }
}

/// The parameters a query ran with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueryParams {
    pub top_k: u32,
    pub nprobe: u32,
    pub rerank: u32,
    pub pc: u32,
    /// With a filter: the widening bound.
    pub max_nprobe: Option<u32>,
}

/// The result of a dense query.
#[derive(Clone, Debug, PartialEq)]
pub struct QueryResult {
    pub hits: Vec<Hit>,
    pub params: QueryParams,
    /// The cells scanned, in routing order.
    pub cells: Vec<u32>,
    /// Distinct slab candidates of phase 1.
    pub candidates: usize,
}

/// One best scan-tier copy of an id.
#[derive(Clone)]
struct Cand {
    cell: u32,
    idx: u32,
    score: f32,
    attrs: u32,
    payload_off: u32,
    payload_len: u32,
    /// The payload, when the scan read the whole slab (a format-1 slab without a slabs table).
    payload: Option<Vec<u8>>,
}

/// What phase 2 and the payloads need of a scanned slab.
struct SlabInfo {
    key: String,
    /// Whether phase 2 can re-score its entries (a version 2 or 3 slab, rerank on).
    rerankable: bool,
    centroid: Vec<f32>,
    rerank_off: u64,
    rec_len: u64,
    payload_off: u64,
}

/// The state of phase 1.
struct Phase1 {
    /// Best scan-tier copy per id.
    cand: HashMap<u32, Cand>,
    /// 1 ULP below the T-th best candidate score so far: later slabs skip hopeless entries.
    global_floor: f32,
    updates_since_floor: usize,
    slab_info: HashMap<u32, SlabInfo>,
    versions: Vec<u16>,
}

/// The payload of an entry of a slab read whole. The entry's range is checked against the payload section: the
/// slab parser checks the section, not each entry.
fn slab_payload(view: &SlabView<'_>, e: &Entry, cell: u32) -> Result<Vec<u8>> {
    if !view.has_payload() {
        return Err(Error::corrupt(format!(
            "slab {cell} is shorter than its payload section"
        )));
    }
    let (a, n) = (e.payload_off as usize, e.payload_len as usize);
    a.checked_add(n)
        .and_then(|b| view.payload_section().get(a..b))
        .map(<[u8]>::to_vec)
        .ok_or_else(|| Error::corrupt(format!("slab {cell}: payload of id {} out of range", e.id)))
}

/// Greatest f32 strictly below `x` (the TypeScript `nextDownF32`).
fn next_down(x: f32) -> f32 {
    if !x.is_finite() {
        return f32::NEG_INFINITY;
    }
    let bits = x.to_bits();
    let nb = if bits == 0 || bits == 0x8000_0000 {
        0x8000_0001
    } else if bits < 0x8000_0000 {
        bits - 1
    } else {
        bits + 1
    };
    f32::from_bits(nb)
}

/// Groups ascending record indexes into runs read as one range each (adjacent records within `coalesce` bytes).
fn coalesce_runs(idxs: &[u32], rec_len: u64, coalesce: u64) -> Vec<(u32, u32, Vec<u32>)> {
    let mut runs: Vec<(u32, u32, Vec<u32>)> = Vec::new();
    for &i in idxs {
        if let Some(run) = runs.last_mut() {
            if (i - run.0 + 1) as u64 * rec_len <= coalesce {
                run.1 = i;
                run.2.push(i);
                continue;
            }
        }
        runs.push((i, i, vec![i]));
    }
    runs
}

/// Reads `ranges` of `key`: one multi-range request when there are several and the store can, else one `get`
/// per range, together. An answer with another number of ranges, or a range of another length, is an error.
async fn read_ranges(
    store: &dyn BlobStore,
    key: &str,
    ranges: &[ByteRange],
) -> Result<Vec<Vec<u8>>> {
    if ranges.len() > 1 {
        if let Some(f) = store.get_ranges(key, ranges) {
            if let Some(got) = f.await? {
                return check_ranges(key, ranges, got);
            }
        }
    }
    let futs: Vec<BoxFuture<'_, Result<Vec<u8>>>> = ranges
        .iter()
        .map(|r| {
            let r = *r;
            Box::pin(async move {
                store
                    .get(key, Some(r))
                    .await?
                    .ok_or_else(|| Error::not_found(format!("missing slab {key}")))
            }) as BoxFuture<'_, _>
        })
        .collect();
    check_ranges(key, ranges, try_join_all(futs).await?)
}

/// A store must return each range whole: a wrong answer must not become truncated records or payloads.
fn check_ranges(key: &str, ranges: &[ByteRange], got: Vec<Vec<u8>>) -> Result<Vec<Vec<u8>>> {
    if got.len() != ranges.len() {
        return Err(Error::corrupt(format!(
            "{key}: the store returned {} ranges, expected {}",
            got.len(),
            ranges.len()
        )));
    }
    for (b, r) in got.iter().zip(ranges) {
        if b.len() as u64 != r.length {
            return Err(Error::corrupt(format!(
                "{key}: the store returned {} bytes for the range at {}, expected {}",
                b.len(),
                r.offset,
                r.length
            )));
        }
    }
    Ok(got)
}

fn tombstones(ids: Vec<u32>) -> Option<Tombstones> {
    (!ids.is_empty()).then(|| Tombstones::from_ids(&ids))
}

/// Runs a dense query against a loaded revision (`deltas`: the delta segments, whole, in manifest order).
pub(crate) async fn execute_query(
    store: &dyn BlobStore,
    rev: &RevState,
    base: &Base,
    deltas: BoxFuture<'_, Result<Vec<Arc<Vec<u8>>>>>,
    q_raw: &[f32],
    o: &QueryOptions,
) -> Result<QueryResult> {
    let m = &rev.manifest;
    if q_raw.len() != m.dim as usize {
        return Err(Error::invalid(format!(
            "query dim {} != index dim {}",
            q_raw.len(),
            m.dim
        )));
    }
    let k = o.top_k.unwrap_or(10);
    if k < 1 {
        return Err(Error::invalid("topK must be an integer >= 1"));
    }
    let defaults = m.defaults.unwrap_or(LEGACY_DEFAULTS);
    let nprobe = o.nprobe.unwrap_or(defaults.nprobe);
    let pc = o.pc.unwrap_or(defaults.pc);
    let rerank = o.rerank.unwrap_or(defaults.rerank);
    if nprobe < 1 {
        return Err(Error::invalid("nprobe must be an integer >= 1"));
    }
    let filter = AttrFilter::from_words(&o.filter)?;
    let filtered = !o.filter.is_empty();
    let n_cells = m.cells() as u32;
    if let Some(mx) = o.max_nprobe {
        if mx < nprobe {
            return Err(Error::invalid(format!(
                "maxNprobe must be an integer >= nprobe ({nprobe})"
            )));
        }
    }
    let max_nprobe = if filtered {
        n_cells.min(o.max_nprobe.unwrap_or(nprobe * FILTER_WIDEN))
    } else {
        nprobe
    };
    let params = QueryParams {
        top_k: k,
        nprobe,
        rerank,
        pc,
        max_nprobe: filtered.then_some(max_nprobe),
    };
    let dim = m.dim as usize;
    let mut q = q_raw.to_vec();
    thread_core::math::normalize(&mut q);
    let flat = pc == 0 || pc >= m.k1;
    let route_n = nprobe.max(max_nprobe) as usize;
    let cell_dots = (flat || !rev.manifest.deltas.is_empty()).then(|| base.router.cell_dots(&q));
    let cells: Vec<u32> = if flat {
        base.router
            .route_flat_from_dots(cell_dots.as_ref().expect("flat"), route_n)
    } else {
        base.router.route(&q, pc as usize, route_n)
    }
    .into_iter()
    .map(|(c, _)| c as u32)
    .collect();
    let do_rerank = rev.format() >= 2 && rev.slabs.is_some() && rerank > 0;
    let t = if do_rerank {
        k.max(rerank) as usize
    } else {
        k as usize
    };
    let table = match &base.pq {
        Some(cb) => Some(QueryTable::new(&q, cb)?),
        None => None,
    };
    let tomb = rev.tomb.as_ref();

    // Phase 1: the slab prefixes of a batch are read together, then scanned in routing order.
    let mut st = Phase1 {
        cand: HashMap::new(),
        global_floor: f32::NEG_INFINITY,
        updates_since_floor: 0,
        slab_info: HashMap::new(),
        versions: Vec::new(),
    };

    let read_batch = |batch: Vec<u32>| -> BoxFuture<'_, Result<Vec<(u32, Vec<u8>, String, u64)>>> {
        let futs: Vec<BoxFuture<'_, Result<(u32, Vec<u8>, String, u64)>>> = batch
            .into_iter()
            .map(|cell| {
                Box::pin(async move {
                    match &rev.slabs {
                        None => {
                            let key = keys::slab(&rev.gen, cell as usize, 0);
                            let b = store
                                .get(&key, None)
                                .await?
                                .ok_or_else(|| Error::not_found(format!("missing slab {key}")))?;
                            Ok((cell, b, key, 0))
                        }
                        Some(rows) => {
                            let row = rows.get(cell as usize).ok_or_else(|| {
                                Error::corrupt(format!(
                                    "the slabs table has no entry for cell {cell}"
                                ))
                            })?;
                            let key = keys::slab(&rev.gen, cell as usize, row.slab_rev);
                            let b = store
                                .get(&key, Some(ByteRange::new(0, row.scan_len)))
                                .await?
                                .ok_or_else(|| Error::not_found(format!("missing slab {key}")))?;
                            Ok((cell, b, key, row.slab_rev))
                        }
                    }
                }) as BoxFuture<'_, _>
            })
            .collect();
        Box::pin(try_join_all(futs))
    };

    // Without a slabs table (format 1), a slab is read whole: its payloads are in hand.
    let whole = rev.slabs.is_none();
    let scan_cell =
        |st: &mut Phase1, cell: u32, prefix: &[u8], key: String, slab_rev: u64| -> Result<()> {
            let view = SlabView::parse(prefix)?;
            if view.dim != dim {
                return Err(Error::corrupt(format!(
                    "slab dim {} != query dim {dim}",
                    view.dim
                )));
            }
            let skip = tombstones(tomb.map(|t| t.for_slab(slab_rev)).unwrap_or_default());
            let mut top = TopK::with_floor(t, st.global_floor);
            if view.is_v3() {
                let table = table.as_ref().ok_or_else(|| {
                    Error::corrupt(format!(
                        "slab {cell} is v3 but {} has no PQ codebook",
                        rev.gen
                    ))
                })?;
                scan_slab_pq(&view, table, &q, &mut top, skip.as_ref(), filter.as_ref())?;
            } else {
                scan_slab(&view, &q, &mut top, skip.as_ref(), filter.as_ref());
            }
            let h = view.header;
            if !st.versions.contains(&h.version) {
                st.versions.push(h.version);
            }
            let rerankable = do_rerank && h.version >= 2;
            if rerankable && h.rerank_record_len != 4 + dim {
                return Err(Error::corrupt(format!(
                    "slab {cell}: rerank record length {} != {}",
                    h.rerank_record_len,
                    4 + dim
                )));
            }
            // The layout is kept for phase 2 and for payloads.
            if rerankable || o.return_payload {
                st.slab_info.insert(
                    cell,
                    SlabInfo {
                        key,
                        rerankable,
                        centroid: view.centroid(),
                        rerank_off: h.rerank_off as u64,
                        rec_len: h.rerank_record_len as u64,
                        payload_off: h.payload_off as u64,
                    },
                );
            }
            for hit in top.into_sorted() {
                if st.cand.get(&hit.id).is_some_and(|p| hit.score <= p.score) {
                    continue;
                }
                if hit.idx as usize >= view.count {
                    return Err(Error::corrupt(format!(
                        "slab entry {} out of range",
                        hit.idx
                    )));
                }
                let e = view.entry(hit.idx as usize);
                let payload = if whole && o.return_payload {
                    Some(slab_payload(&view, &e, cell)?)
                } else {
                    None
                };
                st.cand.insert(
                    hit.id,
                    Cand {
                        cell,
                        idx: hit.idx,
                        score: hit.score,
                        attrs: e.attrs,
                        payload_off: e.payload_off,
                        payload_len: e.payload_len,
                        payload,
                    },
                );
                st.updates_since_floor += 1;
            }
            if st.cand.len() >= t
                && (st.global_floor == f32::NEG_INFINITY || st.updates_since_floor >= 8.max(t >> 2))
            {
                let mut scores: Vec<f32> = st.cand.values().map(|c| c.score).collect();
                scores.sort_by(f32::total_cmp);
                let floor = next_down(scores[scores.len() - t]);
                if floor > st.global_floor {
                    st.global_floor = floor;
                }
                st.updates_since_floor = 0;
            }
            Ok(())
        };

    // The first batch is read together with the delta segments.
    let first = (nprobe as usize).min(cells.len());
    let (batch, deltas) = join2(read_batch(cells[..first].to_vec()), deltas).await;
    for (cell, prefix, key, slab_rev) in batch? {
        scan_cell(&mut st, cell, &prefix, key, slab_rev)?;
    }
    let deltas = deltas?;
    let mut scanned = first;
    let step = 4usize.max((nprobe as usize).div_ceil(2));
    while filtered && st.cand.len() < t && scanned < cells.len() {
        let to = cells.len().min(scanned + step);
        for (cell, prefix, key, slab_rev) in read_batch(cells[scanned..to].to_vec()).await? {
            scan_cell(&mut st, cell, &prefix, key, slab_rev)?;
        }
        scanned = to;
    }

    // Delta segments: every entry scored with its int8 record against its cell's mean (final scores).
    struct DeltaHit {
        id: u32,
        score: f32,
        attrs: u32,
        payload: Option<Vec<u8>>,
    }
    let mut delta_hits: Vec<DeltaHit> = Vec::new();
    let dots = cell_dots.as_deref().unwrap_or(&[]);
    for (d, bytes) in rev.manifest.deltas.iter().zip(&deltas) {
        let view = DeltaView::parse(bytes)?;
        let skip = tombstones(tomb.map(|t| t.for_delta(d.added_rev)).unwrap_or_default());
        let mut top = TopK::with_floor(t, f32::NEG_INFINITY);
        scan_delta(&view, &q, dots, &mut top, skip.as_ref(), filter.as_ref())?;
        for h in top.into_sorted() {
            let e = view.entry(h.idx as usize);
            delta_hits.push(DeltaHit {
                id: h.id,
                score: h.score,
                attrs: e.attrs,
                payload: o
                    .return_payload
                    .then(|| view.payload(h.idx as usize).to_vec()),
            });
        }
    }

    let Phase1 {
        cand,
        slab_info,
        versions,
        ..
    } = st;
    let mut merged: Vec<(u32, Cand)> = cand.iter().map(|(id, c)| (*id, c.clone())).collect();
    merged.sort_by(|a, b| b.1.score.total_cmp(&a.1.score).then(a.0.cmp(&b.0)));
    merged.truncate(t);

    // Phase 2: the global top T re-scored with the int8 tier, one multi-range read per slab with winners.
    let slab_results: Vec<(u32, f32)> = if do_rerank && versions.iter().any(|&v| v == 2 || v == 3) {
        let mut by_cell: Vec<(u32, Vec<(u32, u32)>)> = Vec::new();
        for (id, c) in &merged {
            match by_cell.iter_mut().find(|(cell, _)| *cell == c.cell) {
                Some((_, l)) => l.push((*id, c.idx)),
                None => by_cell.push((c.cell, vec![(*id, c.idx)])),
            }
        }
        let futs: Vec<BoxFuture<'_, Result<Vec<(u32, f32)>>>> = by_cell
            .into_iter()
            .map(|(cell, mut ws)| {
                let si = slab_info.get(&cell).filter(|s| s.rerankable);
                let q = &q;
                Box::pin(async move {
                    let si = si.ok_or_else(|| {
                        Error::corrupt(format!(
                            "slab {cell} has no rerank tier but a rerank was planned"
                        ))
                    })?;
                    ws.sort_by_key(|w| w.1);
                    let idxs: Vec<u32> = ws.iter().map(|w| w.1).collect();
                    let runs = coalesce_runs(&idxs, si.rec_len, MULTI_COALESCE);
                    let ranges: Vec<ByteRange> = runs
                        .iter()
                        .map(|r| {
                            ByteRange::new(
                                si.rerank_off + r.0 as u64 * si.rec_len,
                                (r.1 - r.0 + 1) as u64 * si.rec_len,
                            )
                        })
                        .collect();
                    let got = read_ranges(store, &si.key, &ranges).await?;
                    let rl = si.rec_len as usize;
                    let mut records = Vec::with_capacity(ws.len() * rl);
                    for (run, bytes) in runs.iter().zip(&got) {
                        for &i in &run.2 {
                            let at = (i - run.0) as usize * rl;
                            records.extend_from_slice(&bytes[at..at + rl]);
                        }
                    }
                    let scores = rerank_records(q, &si.centroid, &records, ws.len())?;
                    Ok(ws.iter().zip(scores).map(|(w, s)| (w.0, s)).collect())
                }) as BoxFuture<'_, _>
            })
            .collect();
        try_join_all(futs).await?.into_iter().flatten().collect()
    } else {
        merged.iter().map(|(id, c)| (*id, c.score)).collect()
    };

    // The best copy per id over slab and delta hits; an id keeps the position of its first copy.
    let mut best: Vec<Hit> = Vec::new();
    let mut pos: HashMap<u32, usize> = HashMap::new();
    let mut put = |h: Hit| match pos.get(&h.id) {
        Some(&p) if h.score <= best[p].score => {}
        Some(&p) => best[p] = h,
        None => {
            pos.insert(h.id, best.len());
            best.push(h);
        }
    };
    for (id, score) in slab_results {
        put(Hit {
            id,
            score,
            attrs: cand[&id].attrs,
            source: HitSource::Slab,
            payload: None,
        });
    }
    for h in delta_hits {
        put(Hit {
            id: h.id,
            score: h.score,
            attrs: h.attrs,
            source: HitSource::Delta,
            payload: h.payload,
        });
    }
    best.sort_by(|a, b| b.score.total_cmp(&a.score));
    best.truncate(k as usize);
    if o.return_payload {
        fetch_payloads(store, &mut best, &cand, &slab_info).await?;
    }
    Ok(QueryResult {
        hits: best,
        params,
        cells: cells[..scanned].to_vec(),
        candidates: cand.len(),
    })
}

/// Reads the payloads of the slab hits: one multi-range request per slab (one `get` for a single payload).
async fn fetch_payloads(
    store: &dyn BlobStore,
    top: &mut [Hit],
    cand: &HashMap<u32, Cand>,
    slab_info: &HashMap<u32, SlabInfo>,
) -> Result<()> {
    let mut by_slab: Vec<(String, Vec<(usize, ByteRange)>)> = Vec::new();
    for (i, h) in top.iter_mut().enumerate() {
        if h.source != HitSource::Slab {
            continue;
        }
        let c = &cand[&h.id];
        if let Some(p) = &c.payload {
            h.payload = Some(p.clone());
            continue;
        }
        if c.payload_len == 0 {
            h.payload = Some(Vec::new());
            continue;
        }
        let si = slab_info.get(&c.cell).ok_or_else(|| {
            Error::corrupt(format!(
                "payload of id {}: slab {} was read without its layout",
                h.id, c.cell
            ))
        })?;
        let r = ByteRange::new(si.payload_off + c.payload_off as u64, c.payload_len as u64);
        match by_slab.iter_mut().find(|(k, _)| *k == si.key) {
            Some((_, l)) => l.push((i, r)),
            None => by_slab.push((si.key.clone(), vec![(i, r)])),
        }
    }
    let futs: Vec<BoxFuture<'_, Result<Vec<Vec<u8>>>>> = by_slab
        .iter()
        .map(|(key, items)| {
            let ranges: Vec<ByteRange> = items.iter().map(|i| i.1).collect();
            Box::pin(async move { read_ranges(store, key, &ranges).await }) as BoxFuture<'_, _>
        })
        .collect();
    for ((_, items), got) in by_slab.iter().zip(join_all(futs).await) {
        for ((i, _), b) in items.iter().zip(got?) {
            top[*i].payload = Some(b);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use thread_core::slab::{SlabBuilder, SlabBuilderV1};

    #[test]
    fn a_payload_past_its_section_is_corrupt_not_a_panic() {
        let mut b = SlabBuilderV1::new(2, 0, &[0.0, 0.0]);
        b.push(7, &[1, 2], 0.5, b"a", 0);
        b.push(8, &[3, 4], 0.5, b"bc", 0);
        let mut slab = b.finish();
        let view = SlabView::parse(&slab).unwrap();
        assert_eq!(slab_payload(&view, &view.entry(1), 0).unwrap(), b"bc");
        // Entry 1's payload length (entries at the offset in header bytes 24..28; [id, off, len, attrs]).
        let entries = u32::from_le_bytes(slab[24..28].try_into().unwrap()) as usize;
        slab[entries + 16 + 8..entries + 16 + 12].copy_from_slice(&5u32.to_le_bytes());
        let view = SlabView::parse(&slab).unwrap();
        let e = view.entry(1);
        assert_eq!(e.payload_len, 5);
        assert_eq!(
            slab_payload(&view, &e, 0).unwrap_err().kind,
            crate::error::ErrorKind::Corrupt
        );
    }

    #[test]
    fn a_slab_without_its_payload_section_is_corrupt_not_a_panic() {
        // A v2 slab cut to its scan prefix, where a whole slab was expected.
        let mut b = SlabBuilder::new(2, 0, &[0.0, 0.0]);
        b.push(7, &[0x12], 0.5, &[1, 2], 0.5, b"abc", 0);
        let scan = b.scan_len();
        let slab = b.finish();
        let view = SlabView::parse(&slab[..scan]).unwrap();
        assert!(!view.has_payload());
        let err = slab_payload(&view, &view.entry(0), 0).unwrap_err();
        assert_eq!(err.kind, crate::error::ErrorKind::Corrupt);
    }
}
