//! The title's variable-rate shading calls (`RSSetShadingRate`, list slot
//! 0x3e0, 0x3f0 on newer lists): not given to the host, so every pixel
//! shades at full rate as before, but counted, so that a run says whether
//! and how the title asks for coarser shading.
//!
//! The first calls are logged with their arguments (the base rate and the
//! two combiners, read only where the memory is there), then a count by
//! base rate each time the calls reach a power of two from 1024 on.
//! Rates are D3D12's: 0x0 1x1, 0x1 1x2, 0x4 2x1, 0x5 2x2, 0x6 2x4, 0x9 4x2,
//! 0xa 4x4; combiners 0 passthrough, 1 override, 2 min, 3 max, 4 sum.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

use crate::object::This;

static CALLS: AtomicU64 = AtomicU64::new(0);
/// Calls by base rate (its low four bits; others in the last).
static BY_RATE: [AtomicU64; 17] = [const { AtomicU64::new(0) }; 17];
/// Calls with combiners given.
static COMBINED: AtomicU64 = AtomicU64::new(0);
static LOGGED: AtomicU32 = AtomicU32::new(0);
/// Calls logged with their arguments.
const LOG_FIRST: u32 = 24;

/// Two combiners at `at`, if the memory is committed and readable.
fn combiners(at: *const u32) -> Option<[u32; 2]> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery,
    };
    if at.is_null() || !(at as usize).is_multiple_of(4) {
        return None;
    }
    // SAFETY: plain data filled in by the query.
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    if unsafe { VirtualQuery(at.cast(), &mut m, size_of_val(&m)) } == 0
        || m.State != MEM_COMMIT
        || m.Protect & (PAGE_NOACCESS | PAGE_GUARD) != 0
        || (m.BaseAddress as usize + m.RegionSize) < at as usize + 8
    {
        return None;
    }
    // SAFETY: eight committed, readable bytes (asked just above).
    Some(unsafe { [at.read_volatile(), at.add(1).read_volatile()] })
}

/// The list method: counts and logs, sets nothing on the host.
pub(crate) extern "system" fn shading_rate(_: This, base: u32, combiners_at: *const u32) {
    let n = CALLS.fetch_add(1, Relaxed) + 1;
    BY_RATE[if base < 16 { base as usize } else { 16 }].fetch_add(1, Relaxed);
    if !combiners_at.is_null() {
        COMBINED.fetch_add(1, Relaxed);
    }
    if LOGGED.load(Relaxed) < LOG_FIRST && LOGGED.fetch_add(1, Relaxed) < LOG_FIRST {
        tracing::info!(
            call = n,
            base = format_args!("{base:#x}"),
            combiners = ?combiners(combiners_at),
            combiners_at = format_args!("{:#x}", combiners_at as usize),
            "variable-rate shading: the title set a shading rate, not given to the host (every pixel shades)"
        );
    }
    if n >= 1024 && n.is_power_of_two() {
        log(n);
    }
}

fn log(n: u64) {
    const NAMES: [&str; 17] = [
        "1x1", "1x2", "0x2", "0x3", "2x1", "2x2", "2x4", "0x7", "0x8", "4x2", "4x4", "0xb", "0xc", "0xd", "0xe", "0xf",
        "other",
    ];
    let by: Vec<String> = BY_RATE
        .iter()
        .zip(NAMES)
        .filter_map(|(c, name)| {
            let c = c.load(Relaxed);
            (c > 0).then(|| format!("{name} {c}"))
        })
        .collect();
    tracing::info!(
        calls = n,
        with_combiners = COMBINED.load(Relaxed),
        by_base_rate = %by.join(", "),
        "variable-rate shading: the title's shading-rate calls so far (none given to the host)"
    );
}
