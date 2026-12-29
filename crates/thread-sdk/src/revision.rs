//! Which revision to read, and loading it: `idx/current.json` (or a generation's newest manifest) to (gen, rev),
//! then the manifest, the slabs table and the tombstone sets.

use std::collections::HashMap;
use std::sync::Arc;

use crate::error::{Error, Result};
use crate::join::try_join_all;
use crate::store::{BlobStore, BoxFuture};
use crate::wire::{
    keys, parse_current, parse_manifest, parse_slabs_table, CurrentPointer, Manifest, SlabRow,
    TombSet, TombState,
};

/// The object `key`, or a not-found error.
pub(crate) async fn get_required(store: &dyn BlobStore, key: &str) -> Result<Vec<u8>> {
    store
        .get(key, None)
        .await?
        .ok_or_else(|| Error::not_found(format!("missing object {key}")))
}

/// The newest manifest revision of `gen` in the store (needs `list`; 0 without it).
pub async fn head_revision(store: &dyn BlobStore, gen: &str) -> Result<u64> {
    let prefix = format!("idx/{gen}/manifest.");
    let Some(listing) = store.list(&prefix) else {
        return Ok(0);
    };
    let mut head: Option<u64> = None;
    for key in listing.await? {
        let Some(tail) = key.strip_prefix(&prefix) else {
            continue;
        };
        let rev = if tail == "json" {
            Some(0)
        } else {
            tail.strip_suffix(".json")
                .filter(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
                .and_then(|d| d.parse().ok())
        };
        if let Some(r) = rev {
            head = Some(head.map_or(r, |h: u64| h.max(r)));
        }
    }
    head.ok_or_else(|| Error::not_found(format!("no manifest for generation {gen}")))
}

/// The (gen, rev) to read: both given; `gen` alone at its head (current.json's rev when it names that generation,
/// else the newest manifest in the store); else `idx/current.json`.
pub async fn resolve_target(
    store: &dyn BlobStore,
    gen: Option<&str>,
    rev: Option<u64>,
) -> Result<CurrentPointer> {
    if let (Some(g), Some(r)) = (gen, rev) {
        return Ok(CurrentPointer {
            gen: g.to_string(),
            rev: r,
            manifest: None,
        });
    }
    let Some(cur) = store.get(&keys::current(), None).await? else {
        let Some(g) = gen else {
            return Err(Error::not_found(
                "no published index (idx/current.json missing)",
            ));
        };
        return Ok(CurrentPointer {
            gen: g.to_string(),
            rev: head_revision(store, g).await?,
            manifest: None,
        });
    };
    let c = parse_current(&cur)?;
    match gen {
        // A revision without a generation is a revision of the current generation.
        Some(g) if g != c.gen => Ok(CurrentPointer {
            gen: g.to_string(),
            rev: head_revision(store, g).await?,
            manifest: None,
        }),
        _ => match rev {
            Some(r) if r != c.rev => Ok(CurrentPointer {
                gen: c.gen,
                rev: r,
                manifest: None,
            }),
            _ => Ok(c),
        },
    }
}

/// One manifest revision, loaded.
#[derive(Clone, Debug)]
pub struct RevState {
    pub gen: String,
    pub rev: u64,
    pub manifest: Manifest,
    /// The slabs table (formats 2 and 3, and format 1 when there is one); `None` for a lexical-only generation.
    pub slabs: Option<Vec<SlabRow>>,
    /// `None` when the revision lists no tombstone set.
    pub tomb: Option<Arc<TombState>>,
}

impl RevState {
    pub fn format(&self) -> u32 {
        self.manifest.format
    }
}

/// Loads a revision: the manifest (`inline` when it is for (gen, rev)), then the slabs table and the tombstone
/// sets, read together.
pub async fn load_rev_state(
    store: &dyn BlobStore,
    gen: &str,
    rev: u64,
    inline: Option<Manifest>,
) -> Result<RevState> {
    let manifest = load_manifest(store, gen, rev, inline).await?;
    load_sets(store, manifest, None).await
}

/// The manifest of (gen, rev): `inline` when it is that one, else read.
pub(crate) async fn load_manifest(
    store: &dyn BlobStore,
    gen: &str,
    rev: u64,
    inline: Option<Manifest>,
) -> Result<Manifest> {
    if let Some(m) = inline.filter(|m| m.gen == gen && m.rev == rev) {
        return Ok(m);
    }
    let key = keys::manifest(gen, rev);
    let b = store
        .get(&key, None)
        .await?
        .ok_or_else(|| Error::not_found(format!("no manifest {key}")))?;
    parse_manifest(&b, gen, rev)
}

/// The revision of `manifest`: its slabs table and its tombstone sets, read together. Those that `prev` read under
/// the same names are not read again (an object of a generation is never written twice).
pub(crate) async fn load_sets(
    store: &dyn BlobStore,
    manifest: Manifest,
    prev: Option<&RevState>,
) -> Result<RevState> {
    let prev = prev.filter(|p| p.gen == manifest.gen);
    let format = manifest.format;
    let cells = manifest.cells();
    let slabs_key = manifest
        .files
        .slabs
        .clone()
        .filter(|_| manifest.has_dense());
    let may_lack = format < 2 && !manifest.has_files;
    let held_slabs = prev
        .filter(|p| p.manifest.files.slabs == slabs_key)
        .and_then(|p| p.slabs.clone())
        .filter(|s| s.len() == cells);
    let held_sets: HashMap<&str, &TombSet> = prev
        .and_then(|p| Some((p, p.tomb.as_ref()?.sets())))
        .filter(|(p, sets)| sets.len() == p.manifest.tombstones.len())
        .map(|(p, sets)| {
            let keys = p.manifest.tombstones.iter().map(|t| t.key.as_str());
            keys.zip(sets).collect()
        })
        .unwrap_or_default();
    let slabs_fut: BoxFuture<'_, Result<Option<Vec<SlabRow>>>> = Box::pin(async move {
        let Some(key) = slabs_key else {
            return Ok(None);
        };
        if held_slabs.is_some() {
            return Ok(held_slabs);
        }
        match store.get(&key, None).await? {
            Some(b) => Ok(Some(parse_slabs_table(&b, cells, &key)?)),
            // Format-1 generations may predate slabs tables: their slabs are read whole.
            None if may_lack => Ok(None),
            None => Err(Error::not_found(format!("missing {key}"))),
        }
    });
    let sets_fut: Vec<BoxFuture<'_, Result<TombSet>>> = manifest
        .tombstones
        .iter()
        .map(|t| {
            let t = t.clone();
            let held = held_sets.get(t.key.as_str()).map(|s| s.ids.clone());
            Box::pin(async move {
                if let Some(ids) = held {
                    return Ok(TombSet {
                        rev: t.rev,
                        ids,
                        scope: t.scope,
                    });
                }
                let b = get_required(store, &t.key).await?;
                if b.len() % 4 != 0 {
                    return Err(Error::corrupt(format!("{} is not u32-aligned", t.key)));
                }
                let ids = b
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                Ok(TombSet {
                    rev: t.rev,
                    ids,
                    scope: t.scope,
                })
            }) as BoxFuture<'_, Result<TombSet>>
        })
        .collect();
    let (slabs, sets) = crate::join::join2(slabs_fut, Box::pin(try_join_all(sets_fut))).await;
    let slabs = slabs?;
    let sets = sets?;
    if format >= 2 && slabs.is_none() && manifest.has_dense() {
        return Err(Error::corrupt(format!(
            "{} missing for format {format}",
            manifest.files.slabs.as_deref().unwrap_or("slabs table")
        )));
    }
    Ok(RevState {
        gen: manifest.gen.clone(),
        rev: manifest.rev,
        manifest,
        slabs,
        tomb: (!sets.is_empty()).then(|| Arc::new(TombState::new(sets))),
    })
}
