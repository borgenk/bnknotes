//! An allocation counter per thread for the performance harness, wrapping the
//! system allocator. The count is exact for a given code path and input, so the
//! gate compares it at equality.
//!
//! Only the perf-alloc feature installs it, since a global allocator taxes every
//! allocation in the process. Without the feature nothing writes the counter, and
//! ENABLED tells that zero from a measured one.
//!
//! FreeType and HarfBuzz allocate on the C side, which Rust's global allocator does
//! not see, so a scenario dominated by them shows few allocations.

use std::cell::Cell;

/// Whether the counting allocator is actually installed (the `perf-alloc`
/// feature is on). The harness uses this to tell a measured zero from an
/// unmeasured one.
#[cfg(feature = "perf-alloc")]
pub const ENABLED: bool = true;
#[cfg(not(feature = "perf-alloc"))]
pub const ENABLED: bool = false;

thread_local! {
    /// The allocations this thread made since the last reset. Const-initialized and
    /// without a destructor, so the allocator can touch it without allocating.
    static ALLOCS: Cell<u64> = const { Cell::new(0) };
}

/// The counts read out after a scenario: the number of allocation calls.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub allocs: u64,
}

/// Zero this thread's counter before measuring a scenario.
pub fn reset() {
    ALLOCS.set(0);
}

/// Read this thread's counter after a scenario.
pub fn snapshot() -> Stats {
    Stats {
        allocs: ALLOCS.get(),
    }
}

/// Count one allocation. A thread being torn down may have lost its counter, and
/// what it allocates then goes uncounted.
#[cfg(feature = "perf-alloc")]
fn bump() {
    let _ = ALLOCS.try_with(|count| count.set(count.get() + 1));
}

/// The allocator: delegate every call to the system allocator, counting on the
/// way through. Installed as the global allocator only under `perf-alloc`.
#[cfg(feature = "perf-alloc")]
pub struct Counting;

#[cfg(feature = "perf-alloc")]
unsafe impl std::alloc::GlobalAlloc for Counting {
    // SAFETY: every method passes its caller's arguments to the system allocator
    // unchanged, so the caller's `GlobalAlloc` contract carries over.
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        let ptr = unsafe { std::alloc::System.alloc(layout) };
        if !ptr.is_null() {
            bump();
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: std::alloc::Layout) {
        unsafe { std::alloc::System.dealloc(ptr, layout) };
    }

    unsafe fn alloc_zeroed(&self, layout: std::alloc::Layout) -> *mut u8 {
        let ptr = unsafe { std::alloc::System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            bump();
        }
        ptr
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: std::alloc::Layout, new_size: usize) -> *mut u8 {
        let new_ptr = unsafe { std::alloc::System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() {
            // A realloc that grows is a fresh allocation's worth of work; count it
            // so growing a Vec in a loop shows the churn it really is.
            bump();
        }
        new_ptr
    }
}

#[cfg(feature = "perf-alloc")]
#[global_allocator]
static GLOBAL: Counting = Counting;

#[cfg(all(test, feature = "perf-alloc"))]
mod tests {
    use crate::dev::alloc::*;
    use std::hint::black_box;
    use std::sync::Barrier;

    #[test]
    fn counts_only_the_calling_threads_allocations() {
        let (go, done) = (Barrier::new(2), Barrier::new(2));
        std::thread::scope(|s| {
            s.spawn(|| {
                go.wait();
                black_box(vec![0u8; 64]);
                done.wait();
            });
            reset();
            go.wait();
            done.wait();
            let from_sibling = snapshot().allocs;
            black_box(vec![0u8; 64]);
            assert_eq!((from_sibling, snapshot().allocs), (0, 1));
        });
    }
}
