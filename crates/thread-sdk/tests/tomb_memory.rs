//! The memory that a snapshot keeps for its tombstone sets (a test of its own, because it counts the allocations of
//! the process).

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicIsize, Ordering};

use thread_core::tomb::Tombstones;
use thread_sdk::wire::{TombScope, TombSet, TombState};

struct Counting;

static HELD: AtomicIsize = AtomicIsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        HELD.fetch_add(l.size() as isize, Ordering::Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        HELD.fetch_sub(l.size() as isize, Ordering::Relaxed);
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

#[test]
fn the_unions_of_many_revisions_take_bounded_memory() {
    let (sets, ids) = (160u32, 1000u32);
    let state = TombState::new(
        (0..sets)
            .map(|s| TombSet {
                rev: s as u64 + 1,
                ids: (s * ids..(s + 1) * ids).collect(),
                scope: TombScope::Both,
            })
            .collect(),
    );
    let before = HELD.load(Ordering::Relaxed);
    // One segment, one delta and one slab per revision, as searches over all of them ask, twice.
    for rev in (0..=sets as u64).chain(0..=sets as u64) {
        let hidden = (sets * ids) as usize;
        let want = |from: u64| hidden.saturating_sub((from as u32 * ids) as usize);
        let len =
            |t: Option<std::sync::Arc<_>>| t.map_or(0, |t: std::sync::Arc<Tombstones>| t.len());
        assert_eq!(len(state.for_segment(rev)), want(rev));
        assert_eq!(len(state.for_delta(rev)), want(rev));
        assert_eq!(len(state.for_slab(rev)), want(rev.max(1) - 1));
    }
    let kept = HELD.load(Ordering::Relaxed) - before;
    // At most 16 MiB of unions and 12 bytes per id for each side. A union for every revision takes 103 MB.
    assert!(kept < 42_000_000, "{kept} bytes for {} ids", sets * ids);
}
