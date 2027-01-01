//! An open index: one revision of a generation, read through a [`BlobStore`].

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use thread_core::delta::DeltaView;
use thread_core::fusion::{self, FusionParams, RankedList, SearchInput, SearchMode};

use crate::attrs::{compile_filter, AttrSchema};
use crate::dense::{execute_query, load_base, Base, QueryOptions, QueryResult};
use crate::edges::{
    edge_counts, neighbors, traverse, EdgeCounts, NeighborPage, NeighborsOptions, TraverseOptions,
    TraverseResult,
};
use crate::error::{Error, Result};
use crate::join::{join2, try_join_all};
use crate::json::JsonValue;
use crate::lex::{
    open_segments, DocRecord, KeyPage, LexIndex, LexSearchOptions, LexSearchResult, LexSegment,
    DEFAULT_TRANSIENT_BYTES,
};
use crate::revision::{get_required, load_manifest, load_sets, resolve_target, RevState};
use crate::store::{BlobStore, BoxFuture};
use crate::wire::{CurrentPointer, Manifest, TombState};

/// Whether two revisions of a generation share the routing table and the PQ codebook.
fn same_base(a: &Manifest, b: &Manifest) -> bool {
    let (fa, fb) = (&a.files, &b.files);
    fa.coarse == fb.coarse
        && fa.fine == fb.fine
        && fa.pq == fb.pq
        && a.dim == b.dim
        && a.k1 == b.k1
        && a.k2 == b.k2
}

/// Delta segments of the open revision are kept in memory up to this total size.
const DELTA_CACHE_BYTES: u64 = 40 * 1024 * 1024;

/// Which revision to open, and memory bounds.
#[derive(Clone, Debug, Default)]
pub struct OpenOptions {
    /// The generation (default: the one `idx/current.json` names).
    pub gen: Option<String>,
    /// The revision (default: the head: `idx/current.json`'s when it names the generation, else the newest
    /// manifest the store lists).
    pub rev: Option<u64>,
    /// Bytes each lexical segment keeps beyond its headers and directories (default 8 MB).
    pub lex_transient_bytes: Option<u64>,
}

/// A record found by key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeyRecord {
    pub key: String,
    pub id: u32,
    /// The document's metadata ("" when it has no `docs` entry).
    pub meta: String,
    pub attrs: u32,
    pub text: Option<String>,
}

/// Options of [`Index::list_keys`].
#[derive(Clone, Debug, Default)]
pub struct ListKeysOptions {
    /// Keys starting with this (default: every key).
    pub prefix: Option<String>,
    /// Only keys after this one (the `next` of the previous page).
    pub after: Option<String>,
    /// Page size (default 100, at most 10,000).
    pub limit: Option<usize>,
}

/// Which documents a search returns with its hits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DocsOption {
    #[default]
    None,
    /// Metadata and attribute word.
    Meta,
    /// Metadata, attribute word and stored text.
    Text,
}

/// A unified search: a text (BM25), a vector (dense) or both (fused by reciprocal rank).
#[derive(Clone, Debug, Default)]
pub struct SearchRequest {
    pub text: Option<String>,
    /// The query vector: this crate does not embed texts.
    pub vector: Option<Vec<f32>>,
    /// Results (default 10).
    pub top_k: Option<u32>,
    /// Depth of each list of a hybrid search (default: the manifest's, else `max(top_k, 50)`).
    pub recall_k: Option<u32>,
    /// The RRF constant (default: the manifest's, else 60).
    pub rrf_k: Option<f64>,
    pub dense_weight: Option<f64>,
    pub lexical_weight: Option<f64>,
    /// Options of the dense list (`top_k` and `filter` are set by the search).
    pub dense: QueryOptions,
    /// An attribute filter expression applied to both lists.
    pub filter: Option<JsonValue>,
    /// Only these ids may be returned.
    pub ids: Option<Vec<u32>>,
    /// Drops hits found only by the dense list whose cosine is below this.
    pub min_dense_score: Option<f64>,
    pub docs: DocsOption,
}

/// A hit's position and score in one list.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ListRank {
    /// 1-based.
    pub rank: u32,
    pub score: f64,
}

/// One hit of a unified search.
#[derive(Clone, Debug, PartialEq)]
pub struct SearchHit {
    pub id: u32,
    /// The fused RRF score (hybrid), the cosine (dense only) or the BM25 score (lexical only).
    pub score: f64,
    pub dense: Option<ListRank>,
    pub lexical: Option<ListRank>,
    /// With `docs`: the document (`Some(None)` when the id has no `docs` entry).
    pub doc: Option<Option<DocRecord>>,
}

/// The parameters a search ran with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SearchParams {
    pub top_k: u32,
    pub recall_k: u32,
    pub rrf_k: f64,
    pub dense_weight: f64,
    pub lexical_weight: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SearchResult {
    pub hits: Vec<SearchHit>,
    /// `dense`, `lexical` or `hybrid`.
    pub mode: &'static str,
    pub params: SearchParams,
    pub dense: Option<QueryResult>,
    pub lexical: Option<LexSearchResult>,
}

/// One revision of an index, open for reading. Opening reads `idx/current.json`, the manifest (unless the
/// pointer carries it), the slabs table, the tombstone sets and, for a dense generation, the routing table and
/// PQ codebook. Lexical segments open on the first call that needs them; delta segments are read by the first
/// dense query.
pub struct Index {
    store: Arc<dyn BlobStore>,
    rev: RevState,
    base: Option<Arc<Base>>,
    tomb: Option<Arc<TombState>>,
    schema: Option<AttrSchema>,
    /// The generation asked for at open (refresh follows its head), and whether the revision was pinned too.
    gen_opt: Option<String>,
    pinned: bool,
    transient: u64,
    /// Shared with the copies of [`Index::share`].
    seg_cache: Arc<Mutex<HashMap<String, Arc<LexSegment>>>>,
    lex: Arc<Mutex<Option<Arc<LexIndex>>>>,
    delta_cache: Arc<Mutex<HashMap<String, Arc<Vec<u8>>>>>,
}

impl Index {
    /// Opens the revision `opts` names (by default the one `idx/current.json` points at).
    pub async fn open(store: Arc<dyn BlobStore>, opts: OpenOptions) -> Result<Index> {
        let target = resolve_target(store.as_ref(), opts.gen.as_deref(), opts.rev).await?;
        let pinned = opts.gen.is_some() && opts.rev.is_some();
        let transient = opts.lex_transient_bytes.unwrap_or(DEFAULT_TRANSIENT_BYTES);
        Index::load(store, target, opts.gen, pinned, transient, None).await
    }

    /// The same open revision, for a second owner: the two hold one copy of what they read.
    pub(crate) fn share(&self) -> Index {
        Index {
            store: self.store.clone(),
            rev: self.rev.clone(),
            base: self.base.clone(),
            tomb: self.tomb.clone(),
            schema: self.schema.clone(),
            gen_opt: self.gen_opt.clone(),
            pinned: self.pinned,
            transient: self.transient,
            seg_cache: self.seg_cache.clone(),
            lex: self.lex.clone(),
            delta_cache: self.delta_cache.clone(),
        }
    }

    /// The routing table and the PQ codebook, when they are those of `manifest`.
    pub(crate) fn base_of(&self, manifest: &Manifest) -> Option<Arc<Base>> {
        let same = self.rev.gen == manifest.gen && same_base(&self.rev.manifest, manifest);
        self.base.clone().filter(|_| same)
    }

    /// Opens the revision of a manifest the caller has read already (the writer's head), pinned. What `prev` holds of
    /// it is not read again.
    pub(crate) async fn open_manifest(
        store: Arc<dyn BlobStore>,
        manifest: Manifest,
        prev: Option<&Index>,
    ) -> Result<Index> {
        let gen = manifest.gen.clone();
        let target = CurrentPointer {
            gen: gen.clone(),
            rev: manifest.rev,
            manifest: Some(manifest),
        };
        Index::load(
            store,
            target,
            Some(gen),
            true,
            DEFAULT_TRANSIENT_BYTES,
            prev,
        )
        .await
    }

    async fn load(
        store: Arc<dyn BlobStore>,
        target: CurrentPointer,
        gen_opt: Option<String>,
        pinned: bool,
        transient: u64,
        prev: Option<&Index>,
    ) -> Result<Index> {
        let (gen, inline) = (&target.gen, target.manifest);
        let manifest = load_manifest(store.as_ref(), gen, target.rev, inline).await?;
        // The routing table is read with the slabs table and the tombstone sets, not after them: one wait less.
        let held = prev.and_then(|p| p.base_of(&manifest));
        let missing = (manifest.has_dense() && held.is_none()).then(|| manifest.clone());
        let base_f: BoxFuture<'_, Result<Option<Arc<Base>>>> = Box::pin(async {
            match &missing {
                Some(m) => Ok(Some(Arc::new(load_base(store.as_ref(), m).await?))),
                None => Ok(held),
            }
        });
        let rev_f = load_sets(store.as_ref(), manifest, prev.map(|p| &p.rev));
        let (rev, base) = join2(Box::pin(rev_f), base_f).await;
        let (rev, base) = (rev?, base?);
        let schema = rev
            .manifest
            .attrs
            .as_ref()
            .map(AttrSchema::from_json)
            .transpose()?;
        let tomb = rev.tomb.clone();
        // Segments and delta segments are immutable under their keys: keep those the new revision still lists.
        let mut segs = HashMap::new();
        let mut deltas = HashMap::new();
        if let Some(p) = prev {
            let keep: HashSet<&str> = rev
                .manifest
                .segments
                .iter()
                .map(|s| s.key.as_str())
                .collect();
            segs = p
                .seg_cache
                .lock()
                .unwrap()
                .iter()
                .filter(|(k, _)| keep.contains(k.as_str()))
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            let keep: HashSet<&str> = rev.manifest.deltas.iter().map(|d| d.key.as_str()).collect();
            deltas = p
                .delta_cache
                .lock()
                .unwrap()
                .iter()
                .filter(|(k, _)| keep.contains(k.as_str()))
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
        }
        Ok(Index {
            store,
            rev,
            base,
            tomb,
            schema,
            gen_opt,
            pinned,
            transient,
            seg_cache: Arc::new(Mutex::new(segs)),
            lex: Arc::default(),
            delta_cache: Arc::new(Mutex::new(deltas)),
        })
    }

    /// Reads `idx/current.json` (or, when the index was opened with a generation, that generation's head) and,
    /// when it names another revision, opens that revision. The new index reuses the routing table, the PQ codebook
    /// and the segments that did not change. `None`: the revision is the same, or the index is pinned (`gen` and
    /// `rev` given at open). The TypeScript SDK runs this every 30 seconds in the background; here the caller
    /// chooses when.
    pub async fn refresh(&self) -> Result<Option<Index>> {
        if self.pinned {
            return Ok(None);
        }
        let t = resolve_target(self.store.as_ref(), self.gen_opt.as_deref(), None).await?;
        if t.gen == self.rev.gen && t.rev == self.rev.rev {
            return Ok(None);
        }
        Ok(Some(
            Index::load(
                self.store.clone(),
                t,
                self.gen_opt.clone(),
                false,
                self.transient,
                Some(self),
            )
            .await?,
        ))
    }

    pub fn gen(&self) -> &str {
        &self.rev.gen
    }
    pub fn rev(&self) -> u64 {
        self.rev.rev
    }
    pub fn manifest(&self) -> &Manifest {
        &self.rev.manifest
    }
    /// The loaded revision: manifest, slabs table, tombstone sets.
    pub fn revision(&self) -> &RevState {
        &self.rev
    }
    /// Whether the generation has a dense index.
    pub fn has_dense(&self) -> bool {
        self.rev.manifest.has_dense()
    }

    /// Compiles a filter expression against the generation's attribute schema into the words
    /// [`QueryOptions::filter`] and [`LexSearchOptions::filter`] take.
    pub fn compile_filter(&self, expr: &JsonValue) -> Result<Vec<u32>> {
        compile_filter(self.schema.as_ref(), expr)
    }

    // ---- dense ----

    /// The delta segments of the revision, whole (from memory after the first query).
    fn deltas(&self) -> BoxFuture<'_, Result<Vec<Arc<Vec<u8>>>>> {
        let refs = &self.rev.manifest.deltas;
        let cache = refs.iter().map(|d| d.bytes).sum::<u64>() <= DELTA_CACHE_BYTES;
        let futs: Vec<BoxFuture<'_, Result<Arc<Vec<u8>>>>> = refs
            .iter()
            .map(|d| {
                Box::pin(async move {
                    if let Some(b) = self.delta_cache.lock().unwrap().get(&d.key).cloned() {
                        return Ok(b);
                    }
                    let b = Arc::new(self.store.get(&d.key, None).await?.ok_or_else(|| {
                        Error::not_found(format!("missing delta segment {}", d.key))
                    })?);
                    if cache {
                        self.delta_cache
                            .lock()
                            .unwrap()
                            .insert(d.key.clone(), b.clone());
                    }
                    Ok(b)
                }) as BoxFuture<'_, _>
            })
            .collect();
        Box::pin(try_join_all(futs))
    }

    /// The ids whose vector the deltas added after revision `rev` hold, without those that a later write replaced
    /// or deleted: what the writes since `rev` gave a vector. A compaction since then folded its deltas into the
    /// slabs, and their ids are not here. Reads the deltas after `rev`, whole.
    pub async fn vectors_since(&self, rev: u64) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        for d in (self.rev.manifest.deltas.iter()).filter(|d| d.added_rev > rev) {
            let bytes = get_required(self.store.as_ref(), &d.key).await?;
            let view = DeltaView::parse(&bytes)?;
            let hidden = self.tomb.as_ref().and_then(|t| t.for_delta(d.added_rev));
            ids.extend(
                (0..view.count)
                    .map(|i| view.id(i))
                    .filter(|&id| !hidden.as_ref().is_some_and(|h| h.contains(id))),
            );
        }
        Ok(ids)
    }

    /// The nearest vectors to `vector` (any norm; it is normalized).
    pub async fn query(&self, vector: &[f32], opts: &QueryOptions) -> Result<QueryResult> {
        let Some(base) = &self.base else {
            return Err(Error::invalid(
                "this generation has no dense index (lexical only): use search({text})",
            ));
        };
        execute_query(
            self.store.as_ref(),
            &self.rev,
            base,
            self.deltas(),
            vector,
            opts,
        )
        .await
    }

    // ---- lexical ----

    async fn lex(&self) -> Result<Arc<LexIndex>> {
        if let Some(l) = self.lex.lock().unwrap().clone() {
            return Ok(l);
        }
        let cfg = self.rev.manifest.lex.clone().ok_or_else(|| {
            Error::invalid("this generation has no lexical index (index.configureLexical first)")
        })?;
        let (segments, _) = open_segments(
            &self.store,
            &self.rev.manifest.segments,
            &self.seg_cache,
            self.transient,
        )
        .await?;
        let l = Arc::new(LexIndex::new(cfg, segments, self.tomb.clone())?);
        let mut slot = self.lex.lock().unwrap();
        Ok(slot.get_or_insert(l).clone())
    }

    /// The tokens of `text` under the index's tokenizer.
    pub async fn tokenize(&self, text: &str) -> Result<Vec<String>> {
        Ok(self.lex().await?.tokenize(text))
    }

    /// BM25 top `k` for `text` over every lexical segment.
    pub async fn lexical_search(
        &self,
        text: &str,
        k: usize,
        opts: &LexSearchOptions,
    ) -> Result<LexSearchResult> {
        self.lex().await?.search(text, k, opts).await
    }

    /// The `docs` entries of `ids` (the newest live copy of each); ids without one are absent.
    pub async fn docs(&self, ids: &[u32], with_text: bool) -> Result<HashMap<u32, DocRecord>> {
        if self.rev.manifest.lex.is_none() {
            return Ok(HashMap::new());
        }
        Ok(self.lex().await?.docs(ids, with_text, None).await?.0)
    }

    /// The ids of `keys`; keys without a live document are absent.
    pub async fn resolve_keys(&self, keys: &[String]) -> Result<HashMap<String, u32>> {
        if self.rev.manifest.lex.is_none() {
            return Ok(HashMap::new());
        }
        Ok(self.lex().await?.resolve_keys(keys, None).await?.0)
    }

    /// [`Self::resolve_keys`] from the oldest `before` segments only.
    pub(crate) async fn resolve_keys_before(
        &self,
        keys: &[String],
        before: usize,
    ) -> Result<HashMap<String, u32>> {
        let lex = self.lex().await?;
        Ok(lex.resolve_keys_before(keys, before, None).await?.0)
    }

    /// Documents by key: each key's id and its `docs` entry. Keys without a live document are absent.
    pub async fn get(
        &self,
        keys: &[String],
        with_text: bool,
    ) -> Result<HashMap<String, KeyRecord>> {
        let mut out = HashMap::new();
        if self.rev.manifest.lex.is_none() {
            return Ok(out);
        }
        let lex = self.lex().await?;
        let mut hints = HashMap::new();
        let (ids, _) = lex.resolve_keys(keys, Some(&mut hints)).await?;
        if ids.is_empty() {
            return Ok(out);
        }
        let mut wanted: Vec<u32> = Vec::new();
        for k in keys {
            if let Some(&id) = ids.get(k) {
                if !wanted.contains(&id) {
                    wanted.push(id);
                }
            }
        }
        let (docs, _) = lex.docs(&wanted, with_text, Some(&hints)).await?;
        for (key, id) in ids {
            let r = match docs.get(&id) {
                Some(d) => KeyRecord {
                    key: key.clone(),
                    id,
                    meta: d.meta.clone(),
                    attrs: d.attrs,
                    text: d.text.clone(),
                },
                None => KeyRecord {
                    key: key.clone(),
                    id,
                    meta: String::new(),
                    attrs: 0,
                    text: None,
                },
            };
            out.insert(key, r);
        }
        Ok(out)
    }

    /// Keys in key order, paged: continue with `after: page.next` while `page.more`.
    pub async fn list_keys(&self, opts: &ListKeysOptions) -> Result<KeyPage> {
        if self.rev.manifest.lex.is_none() {
            return Ok(KeyPage {
                entries: Vec::new(),
                more: false,
                next: None,
            });
        }
        let lex = self.lex().await?;
        Ok(lex
            .list_keys(
                opts.prefix.as_deref().unwrap_or(""),
                opts.after.as_deref(),
                opts.limit,
            )
            .await?
            .0)
    }

    // ---- edges ----

    /// The edges of each key: those that start at it, or those that point to it, by type and then by key. A key needs
    /// no document: the edges that point to any string are found by it.
    pub async fn neighbors(
        &self,
        keys: &[String],
        opts: &NeighborsOptions,
    ) -> Result<HashMap<String, NeighborPage>> {
        if self.rev.manifest.lex.is_none() {
            return Ok(keys.iter().map(|k| (k.clone(), <_>::default())).collect());
        }
        Ok(neighbors(self.lex().await?.as_ref(), keys, opts).await?.0)
    }

    /// How many edges each key has, by type and direction: one small read a key, also for a node with a million
    /// edges. With `exact` the edges of documents that were replaced or deleted are left out of the edges in.
    pub async fn edge_counts(
        &self,
        keys: &[String],
        exact: bool,
    ) -> Result<HashMap<String, EdgeCounts>> {
        if self.rev.manifest.lex.is_none() {
            return Ok(keys.iter().map(|k| (k.clone(), <_>::default())).collect());
        }
        let lex = self.lex().await?;
        Ok(edge_counts(lex.as_ref(), keys, exact).await?.0)
    }

    /// Follows edges from the keys, step by step: the nodes that each step reaches for the first time, those that
    /// most edges lead to first.
    pub async fn traverse(
        &self,
        keys: &[String],
        opts: &TraverseOptions,
    ) -> Result<TraverseResult> {
        self.traverse_with(&[], keys, opts).await
    }

    /// [`Index::traverse`] over this index and others together: a key names the same node in each of them, and the
    /// result is that of one index with the edges of all. Give each index once.
    pub async fn traverse_with(
        &self,
        others: &[&Index],
        keys: &[String],
        opts: &TraverseOptions,
    ) -> Result<TraverseResult> {
        let lex = std::iter::once(self)
            .chain(others.iter().copied())
            .filter(|ix| ix.rev.manifest.lex.is_some())
            .map(|ix| Box::pin(ix.lex()) as BoxFuture<'_, _>)
            .collect();
        traverse(&try_join_all(lex).await?, keys, opts).await
    }

    // ---- hybrid ----

    /// A unified search: the lists the request and the generation allow, fused by weighted reciprocal rank
    /// (`thread_core::fusion`), with the documents when asked.
    pub async fn search(&self, req: &SearchRequest) -> Result<SearchResult> {
        let has_text = req.text.as_deref().is_some_and(|t| !t.trim().is_empty());
        let has_dense = self.rev.manifest.has_dense();
        let has_vector = req.vector.is_some();
        let lex_cfg = self.rev.manifest.lex.as_ref();
        let lex_text = has_text && (lex_cfg.is_some() || !has_vector);
        if lex_text && lex_cfg.is_none() {
            return Err(Error::invalid(
                "this generation has no lexical index (index.configureLexical first)",
            ));
        }
        let md = lex_cfg.map(|c| c.defaults).unwrap_or_default();
        let input = SearchInput {
            top_k: req.top_k.map(f64::from),
            has_text: lex_text,
            has_vector,
            has_lexical: lex_cfg.is_some(),
            has_dense,
        };
        let request = FusionParams {
            rrf_k: req.rrf_k,
            recall_k: req.recall_k,
            dense_weight: req.dense_weight,
            lexical_weight: req.lexical_weight,
        };
        let manifest = FusionParams {
            rrf_k: md.rrf_k,
            recall_k: md.recall_k,
            dense_weight: md.dense_weight,
            lexical_weight: md.lexical_weight,
        };
        let plan = fusion::plan_search(&input, &request, &manifest).map_err(Error::invalid)?;
        let depth = plan.depth;
        let filter = match &req.filter {
            Some(f) => self.compile_filter(f)?,
            None => Vec::new(),
        };
        let dense_f: BoxFuture<'_, Result<Option<QueryResult>>> = match &req.vector {
            Some(v) => {
                let mut o = req.dense.clone();
                o.top_k = Some(depth);
                // The request's filter, when it has one, replaces a compiled filter in the dense options.
                if req.filter.is_some() {
                    o.filter = filter.clone();
                }
                Box::pin(async move {
                    let mut r = self.query(v, &o).await?;
                    if let Some(ids) = &req.ids {
                        r.hits.retain(|h| ids.contains(&h.id));
                    }
                    Ok(Some(r))
                })
            }
            None => Box::pin(async { Ok(None) }),
        };
        let lex_f: BoxFuture<'_, Result<Option<LexSearchResult>>> = if lex_text {
            let o = LexSearchOptions {
                filter: filter.clone(),
                ids: req.ids.clone(),
                ..Default::default()
            };
            let text = req.text.as_deref().unwrap_or_default();
            Box::pin(async move { Ok(Some(self.lexical_search(text, depth as usize, &o).await?)) })
        } else {
            Box::pin(async { Ok(None) })
        };
        let (dense, lexical) = join2(dense_f, lex_f).await;
        let (dense, lexical) = (dense?, lexical?);
        let d_ids: Vec<u32> = dense
            .iter()
            .flat_map(|d| d.hits.iter().map(|h| h.id))
            .collect();
        let d_scores: Vec<f64> = dense
            .iter()
            .flat_map(|d| d.hits.iter().map(|h| h.score as f64))
            .collect();
        let l_ids: Vec<u32> = lexical
            .iter()
            .flat_map(|l| l.hits.iter().map(|h| h.id))
            .collect();
        let l_scores: Vec<f64> = lexical
            .iter()
            .flat_map(|l| l.hits.iter().map(|h| h.score as f64))
            .collect();
        let fused = fusion::fuse_search(
            &plan,
            dense.as_ref().map(|_| RankedList {
                ids: &d_ids,
                scores: &d_scores,
            }),
            lexical.as_ref().map(|_| RankedList {
                ids: &l_ids,
                scores: &l_scores,
            }),
        )
        .map_err(Error::invalid)?;
        let mut hits: Vec<SearchHit> = Vec::new();
        for h in fused {
            if h.lexical.is_none() {
                if let (Some(d), Some(min)) = (h.dense, req.min_dense_score) {
                    if d.score < min {
                        continue;
                    }
                }
            }
            hits.push(SearchHit {
                id: h.id,
                score: h.score,
                dense: h.dense.map(|r| ListRank {
                    rank: r.rank,
                    score: r.score,
                }),
                lexical: h.lexical.map(|r| ListRank {
                    rank: r.rank,
                    score: r.score,
                }),
                doc: None,
            });
        }
        if req.docs != DocsOption::None && !hits.is_empty() && lex_cfg.is_some() {
            let lex = self.lex().await?;
            let ids: Vec<u32> = hits.iter().map(|h| h.id).collect();
            let hint = lexical.as_ref().map(|l| &l.seg_hint);
            let (docs, _) = lex.docs(&ids, req.docs == DocsOption::Text, hint).await?;
            for h in &mut hits {
                h.doc = Some(docs.get(&h.id).cloned());
            }
        } else if req.docs != DocsOption::None && !hits.is_empty() {
            for h in &mut hits {
                h.doc = Some(None);
            }
        }
        let mode = match plan.mode {
            SearchMode::Dense => "dense",
            SearchMode::Lexical => "lexical",
            SearchMode::Hybrid => "hybrid",
        };
        Ok(SearchResult {
            hits,
            mode,
            params: SearchParams {
                top_k: plan.top_k,
                recall_k: depth,
                rrf_k: plan.rrf_k,
                dense_weight: plan.dense_weight,
                lexical_weight: plan.lexical_weight,
            },
            dense,
            lexical,
        })
    }
}
