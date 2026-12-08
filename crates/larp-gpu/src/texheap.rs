//! Host textures for the textures the title places, cut from heaps that
//! stay.
//!
//! A committed texture is an allocation of the graphics kernel's on
//! Microsoft's runtime, and the title places textures by the thousand a
//! second while it streams: a capture of a drive had 171,774 of them in
//! 150 s at 0.31 ms each on the title's render thread, 72% of the time of
//! its long frames. A texture placed in a heap that
//! is there already asks the kernel for nothing.
//!
//! The heaps and their pieces are D3D12 Memory Allocator's (`d3d12ma/`,
//! built by `build.rs`), behind the functions here: heaps of [`BLOCK`]
//! bytes in two pools of the layer's, by what they may hold
//! (`d3d12ma/shim.cpp` has why the pools are the layer's and their heaps of
//! one size), and a piece taken back when the host destroys the texture
//! placed in it (the piece is the texture's private data).
//!
//! Whether a heap may be made for a texture is the budget's word
//! (`crate::cardmem::may_grow`): while the card's use with one more heap is
//! at or under the target, it may; from there a texture takes free space of
//! the heaps there are, which `crate::mips` holds free by dropping kept
//! textures. A texture that finds no room there has a heap made all the
//! same, counted: it is one the title shows. A texture larger than a heap
//! has a heap of its own, counted.
//!
//! A texture that takes 128 KiB or less at the default 64 KiB is placed
//! on 4 KiB instead where the host allows it and it then takes less
//! (`d3d12ma/shim.cpp` `on_4k`): the title streams tens of thousands of
//! textures smaller than 64 KiB, and at the default each takes that. They
//! have heaps of their own, so that their coming and going leaves the
//! larger textures' heaps whole spaces.
//! Counted with the budget's line (`crate::cardmem`).
//!
//! The layer lets a texture go only once the submissions that name
//! it have finished, so a piece is not taken again while the card may use
//! it. A piece holds what the texture before it held: the levels a
//! placement shows are uploaded before they are read
//! (`crate::texevents`).

use std::ffi::c_void;
use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_DESC, D3D12_RESOURCE_STATES, ID3D12Resource};
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4};
use windows::core::{HRESULT, Interface};

unsafe extern "C" {
    fn larp_d3d12ma_create(
        device: *mut c_void,
        adapter: *mut c_void,
        block: u64,
        residency_priority: i32,
        heaps: *mut *mut c_void,
    ) -> HRESULT;
    fn larp_d3d12ma_texture(
        heaps: *mut c_void,
        device: *mut c_void,
        desc: *const D3D12_RESOURCE_DESC,
        state: i32,
        grow: i32,
        texture: *mut *mut c_void,
        bytes: *mut u64,
        how: *mut u32,
        saved: *mut u64,
    ) -> HRESULT;
    fn larp_d3d12ma_bytes(heaps: *mut c_void, all: *mut u64, taken: *mut u64);
    fn larp_d3d12ma_blocks(heaps: *mut c_void, count: *mut u64, bytes: *mut u64);
    fn larp_d3d12ma_heap_of(texture: *mut c_void, heap: *mut *mut c_void, size: *mut u64, pooled: *mut i32);
    fn larp_d3d12ma_heaps(
        heap: *mut *mut c_void,
        size: *mut u64,
        taken: *mut u64,
        pool: *mut u32,
        most: u32,
        all: *mut u64,
        all_taken: *mut u64,
    ) -> u32;
    fn larp_d3d12ma_trim(heaps: *mut c_void) -> u64;
}

/// Default top-tier heap size on 12+ GB cards (16/32/32/64/64 MiB pools).
pub(crate) const BLOCK: u64 = 64 << 20;
/// Top-tier heap size on <= 8 GiB DXGI local budget cards (8/16/16/32/32 MiB pools).
const BLOCK_LOW_VRAM: u64 = 32 << 20;
/// DXGI local budget threshold below which smaller pools are used.
/// Conservative by design: DXGI budget can sit below physical VRAM when other
/// processes share the adapter, which is exactly when tighter blocks help most.
const LOW_VRAM_BUDGET: u64 = 8 << 30;

static ACTIVE_BLOCK: OnceLock<u64> = OnceLock::new();

fn select_block_size(override_mb: Option<&str>, budget: Option<u64>) -> u64 {
    if let Some(raw) = override_mb
        && let Ok(mb) = raw.trim().parse::<u64>()
        && (8..=256).contains(&mb)
    {
        return mb << 20;
    }
    if budget.is_some_and(|b| b <= LOW_VRAM_BUDGET) {
        BLOCK_LOW_VRAM
    } else {
        BLOCK
    }
}

pub(crate) fn block_size(host: &crate::host::Host) -> u64 {
    *ACTIVE_BLOCK.get_or_init(|| {
        let env = std::env::var("LARP_TEX_BLOCK_MB").ok();
        let budget = host.video_memory().map(|[b, ..]| b);
        select_block_size(env.as_deref(), budget)
    })
}

/// The allocator and its pools (the shim's `Heaps`), kept for the run.
struct Allocator(*mut c_void);
// SAFETY: D3D12 Memory Allocator's allocator is made for use from any
// thread (its own locks).
unsafe impl Send for Allocator {}
// SAFETY: as above.
unsafe impl Sync for Allocator {}

static ALLOCATOR: OnceLock<Option<Allocator>> = OnceLock::new();

fn allocator(host: &crate::host::Host) -> Option<&'static Allocator> {
    ALLOCATOR
        .get_or_init(|| {
            let block = block_size(host);
            // SAFETY: plain queries and object creation; the allocator
            // holds the device and the adapter it is given.
            let made = unsafe {
                (|| -> windows::core::Result<Allocator> {
                    let adapter: IDXGIAdapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))?
                        .EnumAdapterByLuid(host.device.GetAdapterLuid())?;
                    let mut allocator = std::ptr::null_mut();
                    let residency_priority = i32::from(crate::residency::enabled());
                    larp_d3d12ma_create(
                        host.device.as_raw(),
                        adapter.as_raw(),
                        block,
                        residency_priority,
                        &mut allocator,
                    )
                    .ok()?;
                    Ok(Allocator(allocator))
                })()
            };
            match made {
                Ok(allocator) => {
                    tracing::info!(
                        "placed textures: host textures cut from D3D12 Memory Allocator's size-segregated pools \
                         (top block {} MB, med {} MB, tiny {} MB), a heap made while the card's budget allows",
                        block >> 20,
                        (block / 2) >> 20,
                        (block / 4) >> 20
                    );
                    Some(allocator)
                }
                Err(e) => {
                    tracing::error!(error = %e, "placed textures: no allocator for their host textures: none is made");
                    None
                }
            }
        })
        .as_ref()
}

/// A host texture of `desc` (the host's layout) in `state`, placed in a
/// piece of a heap of the allocator's (module comment: whether one may be
/// made for it). `None`, said once, if the allocator or the host refuses
/// it.
#[track_caller]
pub(crate) fn texture(
    host: &crate::host::Host,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Option<ID3D12Resource> {
    let allocator = allocator(host)?;
    let mut texture = std::ptr::null_mut();
    let (mut bytes, mut how, mut saved) = (0u64, 0u32, 0u64);
    // 2: never a heap made (a move, [`never_grow`]).
    let grow: i32 = if NEVER_GROW.get() { 2 } else { crate::cardmem::may_grow(block_size(host)).into() };
    // SAFETY: the allocator and the device are live; `desc` is a whole
    // description the caller holds; the out pointers are ours.
    let made = unsafe {
        larp_d3d12ma_texture(
            allocator.0,
            host.device.as_raw(),
            desc,
            state.0,
            grow,
            &mut texture,
            &mut bytes,
            &mut how,
            &mut saved,
        )
    };
    if made.is_err() || texture.is_null() {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::error!(
                error = %windows::core::Error::from(made),
                bytes,
                "placed textures: a host texture could not be placed in a heap: none is made (said once)"
            );
        });
        return None;
    }
    match how & 3 {
        1 => crate::cardmem::add(crate::cardmem::PAST_TARGET, 1),
        2 => crate::cardmem::add(crate::cardmem::OWN_HEAP, 1),
        _ => {}
    }
    crate::cardmem::add(crate::cardmem::PLACED, 1);
    if how & 4 != 0 {
        crate::cardmem::add(crate::cardmem::PLACED_SMALL, 1);
        crate::cardmem::add(crate::cardmem::PLACED_SMALL_SAVED, saved);
    }
    crate::made::at("texture placed in a heap", bytes);
    // SAFETY: a reference the call gave us.
    Some(unsafe { ID3D12Resource::from_raw(texture) })
}

/// The bytes of the heaps on the card and, of them, those in pieces taken
/// (the allocator's own counts); `None` before the first texture. A piece
/// given back is free space of its heap, for the next texture: the heap
/// itself goes back to the system only when it is empty, so letting
/// textures go lowers the second figure and, as a rule, not the card's
/// memory in use.
pub(crate) fn bytes() -> Option<[u64; 2]> {
    let allocator = ALLOCATOR.get()?.as_ref()?;
    let (mut heaps, mut taken) = (0u64, 0u64);
    // SAFETY: the allocator is live for the run; the out pointers are ours.
    unsafe { larp_d3d12ma_bytes(allocator.0, &mut heaps, &mut taken) };
    Some([heaps, taken])
}

/// The pools' heaps, their count and bytes, and the bytes of all the
/// allocator's heaps (the rest are heaps of one texture); `None` before
/// the first texture. A pass over the heaps: for a line, not a frame.
pub(crate) fn blocks() -> Option<[u64; 3]> {
    let allocator = ALLOCATOR.get()?.as_ref()?;
    let (mut count, mut pooled, mut all, mut taken) = (0u64, 0u64, 0u64, 0u64);
    // SAFETY: the allocator is live for the run; the out pointers are ours.
    unsafe {
        larp_d3d12ma_blocks(allocator.0, &mut count, &mut pooled);
        larp_d3d12ma_bytes(allocator.0, &mut all, &mut taken);
    }
    Some([count, pooled, all])
}

std::thread_local! {
    /// On this thread a texture placed now takes free space of the heaps
    /// there are or none ([`never_grow`]).
    static NEVER_GROW: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with every texture it places taking free space of the heaps
/// there are, never a heap made for it (refused instead): a move that
/// compacts the heaps (`crate::mips` `compact`).
pub(crate) fn never_grow<R>(f: impl FnOnce() -> R) -> R {
    NEVER_GROW.set(true);
    let r = f();
    NEVER_GROW.set(false);
    r
}

/// The heap the piece of `texture` (placed here) lies in, as its pointer,
/// with the piece's bytes, if it is a heap of the pools (not one of its
/// own).
pub(crate) fn heap_of(texture: &ID3D12Resource) -> Option<(usize, u64)> {
    let (mut heap, mut size, mut pooled) = (std::ptr::null_mut(), 0u64, 0i32);
    // SAFETY: a live resource; the out pointers are ours.
    unsafe { larp_d3d12ma_heap_of(texture.as_raw(), &mut heap, &mut size, &mut pooled) };
    (!heap.is_null() && pooled != 0).then_some((heap as usize, size))
}

/// A pool heap that holds pieces ([`heaps`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HeapUse {
    pub(crate) heap: usize,
    pub(crate) size: u64,
    pub(crate) taken: u64,
    pub(crate) pool: u32,
}

/// The pool heaps that hold pieces, and the bytes of all of them and of
/// their pieces (what they hold free is stranded there). Empty if no
/// texture was placed yet.
pub(crate) fn heaps() -> (Vec<HeapUse>, u64, u64) {
    const MOST: usize = 1024;
    let mut heap = vec![std::ptr::null_mut(); MOST];
    let (mut size, mut taken, mut pool) = (vec![0u64; MOST], vec![0u64; MOST], vec![0u32; MOST]);
    let (mut all, mut all_taken) = (0u64, 0u64);
    if ALLOCATOR.get().and_then(Option::as_ref).is_none() {
        return (Vec::new(), 0, 0);
    }
    // SAFETY: arrays of `MOST` each; the out pointers are ours.
    let n = unsafe {
        larp_d3d12ma_heaps(
            heap.as_mut_ptr(),
            size.as_mut_ptr(),
            taken.as_mut_ptr(),
            pool.as_mut_ptr(),
            MOST as u32,
            &mut all,
            &mut all_taken,
        )
    } as usize;
    let list = (0..n.min(MOST))
        .map(|i| HeapUse { heap: heap[i] as usize, size: size[i], taken: taken[i], pool: pool[i] })
        .collect();
    (list, all, all_taken)
}

/// Gives back the empty heap each pool keeps for its next textures
/// (`d3d12ma/shim.cpp` `larp_d3d12ma_trim`): the bytes given back.
pub(crate) fn trim() -> u64 {
    let Some(allocator) = ALLOCATOR.get().and_then(Option::as_ref) else { return 0 };
    // SAFETY: the allocator is live for the run.
    unsafe { larp_d3d12ma_trim(allocator.0) }
}

#[cfg(test)]
mod tests {
    use super::{BLOCK, BLOCK_LOW_VRAM, LOW_VRAM_BUDGET, select_block_size};

    const SMALL_MOST: u64 = 128 << 10;
    const MEDIUM_MOST: u64 = 1 << 20;
    const LARGE_MOST: u64 = 4 << 20;
    const XLARGE_MOST: u64 = 16 << 20;

    /// Mirrors `d3d12ma/shim.cpp` pool block sizing (`[med, rt, tiny, large, xlarge]`).
    fn pool_blocks(block: u64) -> [u64; 5] {
        let tiny = if block >= (16 << 20) { block / 4 } else { block };
        let med = if block >= (16 << 20) { block / 2 } else { block };
        [med, block, tiny, med, block]
    }

    /// Mirrors `d3d12ma/shim.cpp` `place()` routing (`None` = committed heap).
    fn route(size: u64, is_target: bool, on_small: bool, block: u64) -> Option<usize> {
        let committed_over = if is_target { block } else { block.min(XLARGE_MOST) };
        if size > committed_over {
            return None;
        }
        Some(if is_target {
            1
        } else if on_small {
            2
        } else if size <= MEDIUM_MOST {
            0
        } else if size <= LARGE_MOST {
            3
        } else {
            4
        })
    }

    #[test]
    fn block_size_transitions_at_8gib_dxgi_budget() {
        assert_eq!(select_block_size(None, Some(6 << 30)), BLOCK_LOW_VRAM);
        assert_eq!(select_block_size(None, Some(LOW_VRAM_BUDGET)), BLOCK_LOW_VRAM);
        assert_eq!(select_block_size(None, Some(LOW_VRAM_BUDGET + 1)), BLOCK);
        assert_eq!(select_block_size(None, Some(12 << 30)), BLOCK);
        assert_eq!(select_block_size(None, None), BLOCK);
    }

    #[test]
    fn block_size_override_validates_8_to_256_mib() {
        assert_eq!(select_block_size(Some("8"), Some(16 << 30)), 8 << 20);
        assert_eq!(select_block_size(Some("256"), Some(6 << 30)), 256 << 20);
        assert_eq!(select_block_size(Some("7"), Some(6 << 30)), BLOCK_LOW_VRAM);
        assert_eq!(select_block_size(Some("257"), Some(16 << 30)), BLOCK);
        assert_eq!(select_block_size(Some("bad"), Some(6 << 30)), BLOCK_LOW_VRAM);
    }

    #[test]
    fn pool_routing_and_block_fit_at_all_boundaries() {
        for block in [8 << 20, BLOCK_LOW_VRAM, BLOCK] {
            let blocks = pool_blocks(block);
            // 128 KiB boundary: 4 KiB-aligned small pool vs 64 KiB-aligned medium pool.
            assert_eq!(route(SMALL_MOST, false, true, block), Some(2));
            assert!(SMALL_MOST <= blocks[2]);
            assert_eq!(route(SMALL_MOST + 1, false, false, block), Some(0));
            // 1 MiB boundary: medium [0] vs large [3].
            assert_eq!(route(MEDIUM_MOST, false, false, block), Some(0));
            assert!(MEDIUM_MOST <= blocks[0]);
            assert_eq!(route(MEDIUM_MOST + 1, false, false, block), Some(3));
            // 4 MiB boundary: large [3] vs xlarge [4].
            assert_eq!(route(LARGE_MOST, false, false, block), Some(3));
            assert!(LARGE_MOST <= blocks[3]);
            assert_eq!(route(LARGE_MOST + 1, false, false, block), Some(4));
            // 16 MiB boundary (or block when block < 16 MiB): xlarge [4] vs committed.
            let non_rt_cap = block.min(XLARGE_MOST);
            assert_eq!(route(non_rt_cap, false, false, block), Some(4));
            assert!(non_rt_cap <= blocks[4]);
            assert_eq!(route(non_rt_cap + 1, false, false, block), None);
            // RT/DS targets route to pool [1] up to `block`, committed above.
            assert_eq!(route(block, true, false, block), Some(1));
            assert_eq!(route(block + 1, true, false, block), None);
        }
        assert_eq!(pool_blocks(BLOCK_LOW_VRAM), [16 << 20, 32 << 20, 8 << 20, 16 << 20, 32 << 20]);
        assert_eq!(pool_blocks(BLOCK), [32 << 20, 64 << 20, 16 << 20, 32 << 20, 64 << 20]);
    }
}
