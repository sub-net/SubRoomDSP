//! Failed GFDN delay-storage growth must leave the live engine usable.

#![cfg(feature = "alloc")]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use sub_roomdsp_core::{CoupledGfdn, MatrixKind, RoomError, MAX_ENGINE_DELAY_BUF};

struct FailLargeAlloc;
static FAIL_ABOVE: AtomicUsize = AtomicUsize::new(usize::MAX);
static FAIL_ENABLED: AtomicBool = AtomicBool::new(false);

unsafe impl GlobalAlloc for FailLargeAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if FAIL_ENABLED.load(Ordering::SeqCst) && layout.size() > FAIL_ABOVE.load(Ordering::SeqCst)
        {
            return core::ptr::null_mut();
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: FailLargeAlloc = FailLargeAlloc;

struct FailGuard;

impl Drop for FailGuard {
    fn drop(&mut self) {
        FAIL_ENABLED.store(false, Ordering::SeqCst);
        FAIL_ABOVE.store(usize::MAX, Ordering::SeqCst);
    }
}

#[test]
fn failed_gfdn_reconfigure_preserves_live_delay_storage() {
    let sr = 48_000.0;
    let short = [100usize, 101, 103, 107];
    let long = [50_000usize, 50_003, 50_009, 50_021];
    let mut gfdn = Box::new(CoupledGfdn::<4, MAX_ENGINE_DELAY_BUF>::new());
    gfdn.configure(sr, &short, MatrixKind::HouseholderCoupled)
        .unwrap();
    let delays_before = *gfdn.delays();
    let mut hoa = [0.0f32; 9];
    gfdn.process_into_hoa(1.0, &mut hoa);
    assert!(hoa.iter().all(|v| v.is_finite()));

    FAIL_ABOVE.store(100_000, Ordering::SeqCst);
    FAIL_ENABLED.store(true, Ordering::SeqCst);
    let _guard = FailGuard;
    let err = gfdn
        .configure(sr, &long, MatrixKind::HouseholderCoupled)
        .unwrap_err();
    assert_eq!(err, RoomError::BufferTooSmall);
    drop(_guard);

    assert_eq!(*gfdn.delays(), delays_before);
    let mut hoa_after = [0.0f32; 9];
    gfdn.process_into_hoa(0.5, &mut hoa_after);
    assert!(hoa_after.iter().all(|v| v.is_finite()));
}
