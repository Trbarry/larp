//! The title's alias pool on the host: its resources' host copies share
//! memory where the title has them share physical pages.
//!
//! The title's render targets, the other textures its passes write and its
//! pass-lifetime buffers lie in one reservation, the alias pool, whose
//! address pages show few physical pages: resources whose passes do not
//! overlap are given the same pages.
//! A drive as a Series S had 1,739 MiB of addresses over 360 MiB of pages.
//! A host copy of memory of its own for each resource holds what the
//! addresses come to, not what the pages do: 1,072 MiB for the 530
//! resources used in one run, 1,645 for all 644.
//!
//! Here the pool's resources are placed in one heap, and two of them
//! overlap in it only if the title has them share a physical page. That
//! restriction is what makes the title's own records enough: the title
//! takes a resource into use by a barrier from the undefined layout, with
//! the discard flag or a clear behind it for a texture, and at that barrier
//! puts every resource that shares a page with it back to undefined
//! (`crate::barriers` passes them unchanged), which is what D3D12 asks of
//! resources that share memory. Two resources the title does not have
//! share get no such barriers between them, however far apart their passes
//! are, so they never overlap here. The title's pages cannot be followed
//! page by page: it gives a resource pages that are not next to each
//! other, and a placed resource is one range of its heap. So the layer
//! packs them itself under the restriction, which came to 387 MiB for
//! those 530 resources and 476 for the 644.
//!
//! **The members** are the title's objects at addresses in the pool
//! ([`member`], at `crate::resource` `create_at_address`; [`gone`] at their
//! end). The title places the pool and creates every object of it before
//! any is used, at start-up and again at a frame reset, where it frees the
//! reservation and takes a new one.
//!
//! **The layout** of a reservation is made at the first host copy asked
//! for in it ([`texture`], [`buffer`]): each member's size and alignment
//! from the device, the physical pages under it from `larp_hle`
//! (`crate::regions::pool_pages`), the members packed largest first at the
//! lowest offset where everything they would overlap shares a page with
//! them, and a heap of what that comes to. A host whose heaps hold one kind
//! of resource gets a heap for targets, one for other textures and one for
//! buffers. A member made after the layout, or whose description is not
//! the one laid out, gets memory of its own as before (counted).
//!
//! A placed resource holds its heap (private data), so a layout whose
//! reservation the title freed is dropped here and its heap goes with the
//! last resource in it. At a frame reset that was never: title slots the
//! title did not write again kept resources of the old layout, and the
//! pool's heaps doubled for the rest of the run. So the next placement's
//! layout takes the dropped heaps ([`reuse_on`]; what does not fit goes to
//! a heap beside them, [`split`]), and a sweep ([`retire_on`], [`sweep`])
//! makes null the slots that still keep a resource of a heap no layout
//! took, once the dropped layout's objects are gone, and lets the heap go.
//!
//! Sharing is for a card that has no room for a host copy each
//! (`crate::cardmem::share_pool`); with room, nothing here is used.
//!
//! Lock order: [`STATE`] is taken under a texture's own lock
//! (`crate::resource` `hosted`); a buffer's copy asks for its place with no
//! lock of `crate::shadow`'s held. Under it only the reservations' lock
//! (`crate::regions`) is taken, and `larp_hle`'s table of pages is
//! asked without waiting for it. A place is fixed per member and nothing
//! is reserved by asking: a copy made and let go unused (another thread's
//! was stored first) leaves nothing behind.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_FEATURE_D3D12_OPTIONS, D3D12_FEATURE_DATA_D3D12_OPTIONS, D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES, D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES, D3D12_HEAP_FLAG_NONE,
    D3D12_HEAP_FLAGS, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESIDENCY_PRIORITY_HIGH, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_HEAP_TIER_2, ID3D12Device1, ID3D12Heap, ID3D12Pageable, ID3D12Resource,
};
use windows::core::Interface;

const PAGE: usize = 64 << 10;

/// A title object at an address of the pool.
struct Member {
    /// The object (several may be made at one address; the last is the
    /// member).
    object: usize,
    /// The end of its title memory.
    end: usize,
    /// Its host copy's description (a buffer's: its bytes on 64 KiB), and
    /// the formats a texture's host copy is made castable to
    /// (`crate::formatviews::casts_for`).
    desc: D3D12_RESOURCE_DESC,
    casts: Box<[u32]>,
}

/// Where a member's host copy lies.
struct Place {
    heap: usize,
    offset: u64,
    desc: D3D12_RESOURCE_DESC,
}

/// A reservation's layout.
struct Layout {
    range: (usize, usize),
    /// Which placement of the pool it is of
    /// (`crate::regions::pool_placements`).
    placement: u64,
    heaps: Vec<ID3D12Heap>,
    places: HashMap<usize, Place>,
    /// The title objects laid out that are not gone yet ([`gone`]).
    objects: HashSet<usize>,
}

#[derive(Default)]
struct State {
    /// By address.
    members: BTreeMap<usize, Member>,
    layouts: Vec<Layout>,
    /// Reservations (with their placement) no heap could be made for: not
    /// tried again.
    refused: Vec<(usize, usize, u64)>,
    /// The heaps of the layouts a new placement dropped ([`place`]): held
    /// for the next layout to take ([`reuse_on`]) until the sweep
    /// ([`retire_on`]) takes them to let them go.
    spare: Vec<ID3D12Heap>,
    /// The title objects of the layouts dropped that are not gone yet: the
    /// sweep waits for them.
    dropped_objects: HashSet<usize>,
    /// The frame the last layouts were dropped at.
    dropped_at: u64,
    /// A sweep's thread runs ([`sweep`]).
    sweeping: bool,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for State {}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

// Since the start.
const LAID_OUT: usize = 0;
const PLACED_TEXTURES: usize = 1;
const PLACED_BUFFERS: usize = 2;
/// A host copy asked for at a pool address that the layout does not have
/// (made after it), and one whose description is not the one laid out.
const LATE: usize = 3;
const UNLIKE: usize = 4;
/// The pages could not be asked without waiting; a heap was refused; a
/// placement was refused (the caller then makes the copy on its own).
const BUSY: usize = 5;
const NO_HEAP: usize = 6;
const REFUSED: usize = 7;
/// MB of heaps a new layout took from the one before ([`reuse_on`]).
const REUSED_MB: usize = 8;
/// MB of dropped heaps let go, and slots made null, by sweeps ([`sweep`]).
const RELEASED_MB: usize = 9;
const NULLED: usize = 10;
const COUNTS: usize = 11;
static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
/// Of the layout made last: members, the bytes of a host copy each, the
/// heaps' bytes.
static LAST: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The title made `object`, of host description `desc`, at `[address,
/// end)` (a buffer's: its bytes on 64 KiB): a member, if the address is in
/// the pool.
/// `casts`: the formats a texture's host copy is made castable to.
pub(crate) fn member(object: usize, address: usize, end: usize, desc: D3D12_RESOURCE_DESC, casts: Box<[u32]>) {
    if crate::regions::pool_range_of(address).is_none() {
        return;
    }
    state().get_or_insert_with(State::default).members.insert(address, Member { object, end, desc, casts });
}

/// `object` at `address` ended.
pub(crate) fn gone(object: usize, address: usize) {
    let mut g = state();
    let Some(s) = g.as_mut() else { return };
    if s.members.get(&address).is_some_and(|m| m.object == object) {
        s.members.remove(&address);
    }
    for layout in &mut s.layouts {
        layout.objects.remove(&object);
    }
    s.dropped_objects.remove(&object);
}

/// Where the host copy of the texture at `address`, of host description
/// `desc`, is placed: the heap and the offset. `None`: it is made with
/// memory of its own.
pub(crate) fn texture(address: usize, desc: &D3D12_RESOURCE_DESC) -> Option<(ID3D12Heap, u64)> {
    let found = place(address, desc);
    if found.is_some() {
        COUNT[PLACED_TEXTURES].fetch_add(1, Relaxed);
    }
    found
}

/// As [`texture`], for the host copy of the buffer at `address` of `size`
/// bytes (on 64 KiB).
pub(crate) fn buffer(address: usize, size: u64) -> Option<(ID3D12Heap, u64)> {
    let found = place(address, &buffer_desc(size));
    if found.is_some() {
        COUNT[PLACED_BUFFERS].fetch_add(1, Relaxed);
    }
    found
}

/// A placement the host refused: the caller made the copy on its own.
pub(crate) fn refused() {
    COUNT[REFUSED].fetch_add(1, Relaxed);
}

/// The key of the heap a resource placed in one holds ([`hold`]).
// {8E0B2F64-6C1D-4E57-9A33-51D0C7A4E2B9}
const KEY: windows::core::GUID = windows::core::GUID::from_u128(0x8e0b2f64_6c1d_4e57_9a33_51d0c7a4e2b9);

/// `resource`, placed in `heap`, holds it until the host destroys it.
/// `false` where it cannot be made to (said once): the caller lets the
/// resource go and makes the copy on its own.
pub(crate) fn hold(resource: &ID3D12Resource, heap: &ID3D12Heap) -> bool {
    // SAFETY: a plain call on a live object; the host takes a reference of
    // its own to the heap and releases it when it destroys the resource.
    match unsafe { resource.SetPrivateDataInterface(&KEY, heap) } {
        Ok(()) => true,
        Err(e) => {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::warn!(error = %e, "alias pool: a resource placed in its heap could not be made to hold the heap: made on its own (said once)"));
            false
        }
    }
}

/// The description of a host buffer of `size` bytes, as
/// `Host::uav_buffer_from` makes it.
pub(crate) fn buffer_desc(size: u64) -> D3D12_RESOURCE_DESC {
    use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_TEXTURE_LAYOUT_ROW_MAJOR};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    }
}

fn same(a: &D3D12_RESOURCE_DESC, b: &D3D12_RESOURCE_DESC) -> bool {
    (a.Dimension, a.Width, a.Height, a.DepthOrArraySize, a.MipLevels, a.Format, a.SampleDesc.Count, a.SampleDesc.Quality, a.Flags)
        == (b.Dimension, b.Width, b.Height, b.DepthOrArraySize, b.MipLevels, b.Format, b.SampleDesc.Count, b.SampleDesc.Quality, b.Flags)
}

fn place(address: usize, desc: &D3D12_RESOURCE_DESC) -> Option<(ID3D12Heap, u64)> {
    let range = crate::regions::pool_range_of(address)?;
    if !crate::cardmem::share_pool() {
        return None;
    }
    let placement = crate::regions::pool_placements();
    let mut g = state();
    let s = g.as_mut()?;
    if !s.layouts.iter().any(|l| l.range == range && l.placement == placement) {
        // The layouts of placements before this one go, and of reservations
        // the title freed: their heaps stay with what is still placed in
        // them.
        let live = crate::regions::pool_ranges();
        let (kept, dropped): (Vec<Layout>, Vec<Layout>) =
            std::mem::take(&mut s.layouts).into_iter().partition(|l| l.placement == placement && live.contains(&l.range));
        s.layouts = kept;
        let dropped_now = !dropped.is_empty();
        if dropped_now && (reuse_on() || retire_on() || stale_slots_on()) {
            // Held here for the new layout to take, then for the sweep to
            // let go (each heap goes with the last resource in it).
            for layout in dropped {
                s.spare.extend(layout.heaps);
                s.dropped_objects.extend(layout.objects);
            }
            s.dropped_at = crate::frame::current();
        }
        s.refused.retain(|r| r.2 == placement && live.contains(&(r.0, r.1)));
        let made = if s.refused.contains(&(range.0, range.1, placement)) {
            Err(Why::Refused)
        } else {
            let mut none = Vec::new();
            lay_out(&s.members, range, placement, if reuse_on() { &mut s.spare } else { &mut none })
        };
        if !retire_on() {
            s.spare.clear();
        }
        // A frame reset: the heaps no layout took, and the slots showing
        // what the title released with the pool, are swept.
        if (!s.spare.is_empty() || dropped_now && stale_slots_on()) && !s.sweeping {
            s.sweeping = sweep();
            if !s.sweeping {
                s.spare.clear();
            }
        }
        match made {
            Ok(layout) => s.layouts.push(layout),
            Err(Why::Refused) => return None,
            Err(Why::Busy) => {
                COUNT[BUSY].fetch_add(1, Relaxed);
                return None;
            }
            Err(Why::NoHeap) => {
                COUNT[NO_HEAP].fetch_add(1, Relaxed);
                s.refused.push((range.0, range.1, placement));
                return None;
            }
        }
    }
    let layout = s.layouts.iter().find(|l| l.range == range && l.placement == placement)?;
    let Some(place) = layout.places.get(&address) else {
        COUNT[LATE].fetch_add(1, Relaxed);
        return None;
    };
    if !same(&place.desc, desc) {
        COUNT[UNLIKE].fetch_add(1, Relaxed);
        return None;
    }
    Some((layout.heaps[place.heap].clone(), place.offset))
}

enum Why {
    Busy,
    NoHeap,
    /// No heap could be made for the reservation before: not tried again.
    Refused,
}

/// Which heap a resource of `desc` goes in on a host whose heaps hold one
/// kind: targets, other textures, buffers.
fn kind(desc: &D3D12_RESOURCE_DESC) -> usize {
    if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        2
    } else if (desc.Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)).0 != 0 {
        0
    } else {
        1
    }
}

/// The layout of reservation `range`, the pool's `placement`th, for
/// `members` (module comment).
fn lay_out(
    members: &BTreeMap<usize, Member>,
    range: (usize, usize),
    placement: u64,
    spare: &mut Vec<ID3D12Heap>,
) -> Result<Layout, Why> {
    let host = crate::host::host().ok_or(Why::NoHeap)?;
    let pages = crate::regions::pool_pages(range.0, range.1).ok_or(Why::Busy)?;
    // (The pages come in address order.)
    let under = |from: usize, to: usize| {
        let first = pages.partition_point(|p| p.0 < from & !(PAGE - 1));
        pages[first..].iter().take_while(move |p| p.0 < to).map(|p| p.1)
    };
    struct One {
        address: usize,
        object: usize,
        desc: D3D12_RESOURCE_DESC,
        size: u64,
        alignment: u64,
        heap: usize,
    }
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: a plain query into a structure of the size given.
    let one_heap = unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS,
            (&raw mut options).cast(),
            size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS>() as u32,
        )
    }
    .is_ok()
        && options.ResourceHeapTier.0 >= D3D12_RESOURCE_HEAP_TIER_2.0;
    let mut ones: Vec<One> = Vec::new();
    let mut by_page: HashMap<[usize; 2], Vec<usize>> = HashMap::new();
    for (&address, m) in members.range(range.0..range.1) {
        // One the title gave no pages has no memory of the pool's.
        let mut any = false;
        for page in under(address, m.end) {
            by_page.entry(page).or_default().push(ones.len());
            any = true;
        }
        if !any {
            continue;
        }
        let (size, alignment) = if m.desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
            (m.desc.Width.next_multiple_of(PAGE as u64), PAGE as u64)
        } else {
            // SAFETY: a plain query on a live device.
            let info = unsafe { host.device.GetResourceAllocationInfo(0, &[m.desc]) };
            if info.SizeInBytes == u64::MAX || info.Alignment == 0 {
                by_page.values_mut().for_each(|v| v.retain(|&i| i != ones.len()));
                continue;
            }
            // What it takes made castable, where the host says: no less
            // than that.
            let castable = castable_info(host, &m.desc, &m.casts);
            (
                info.SizeInBytes.max(castable.map_or(0, |c| c.0)),
                info.Alignment.max(castable.map_or(0, |c| c.1)).max(PAGE as u64),
            )
        };
        ones.push(One { address, object: m.object, desc: m.desc, size, alignment, heap: if one_heap { 0 } else { kind(&m.desc) } });
    }
    let mut shares: Vec<Vec<bool>> = vec![vec![false; ones.len()]; ones.len()];
    for there in by_page.values() {
        for &i in there {
            for &j in there {
                shares[i][j] = i != j;
            }
        }
    }
    // Largest first, each at the lowest offset (0, or the end of one
    // placed) where everything placed that it would overlap shares a page
    // with it.
    let mut order: Vec<usize> = (0..ones.len()).collect();
    order.sort_by_key(|&i| (std::cmp::Reverse(ones[i].size), ones[i].address));
    let heaps_n = if one_heap { 1 } else { 3 };
    let mut placed: Vec<Vec<(u64, u64, usize)>> = vec![Vec::new(); heaps_n];
    let mut ends: Vec<Vec<u64>> = vec![vec![0]; heaps_n];
    let mut offsets = vec![0u64; ones.len()];
    for &i in &order {
        let one = &ones[i];
        let there = &mut placed[one.heap];
        let at = ends[one.heap]
            .iter()
            .map(|&end| end.next_multiple_of(one.alignment))
            .find(|&at| there.iter().all(|&(from, to, j)| to <= at || from >= at + one.size || shares[i][j]))
            .unwrap_or(0);
        offsets[i] = at;
        there.push((at, at + one.size, i));
        let end = at + one.size;
        let ends = &mut ends[one.heap];
        if let Err(spot) = ends.binary_search(&end) {
            ends.insert(spot, end);
        }
    }
    let flags: [D3D12_HEAP_FLAGS; 3] = if one_heap {
        [D3D12_HEAP_FLAG_NONE; 3]
    } else {
        [D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES, D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS]
    };
    let mut heaps: Vec<ID3D12Heap> = Vec::new();
    // The heap each kind's members go in, and the members moved to another
    // (index in `ones`: heap, offset there).
    let mut of_kind = vec![0usize; placed.len()];
    let mut moved: HashMap<usize, (usize, u64)> = HashMap::new();
    let (mut held, mut reused) = (0u64, 0u64);
    for (n, there) in placed.iter().enumerate() {
        let top = there.iter().map(|p| p.1).max().unwrap_or(0).max(PAGE as u64).next_multiple_of(PAGE as u64);
        let alignment = there.iter().map(|p| ones[p.2].alignment).max().unwrap_or(PAGE as u64);
        let bytes = top.next_multiple_of(alignment);
        // A heap of the layouts the placement dropped, of this kind: the
        // largest that takes the alignment. Its members are gone (the title
        // frees the whole pool before it reserves the next); what of them
        // the host still holds (slots not written since) reads what the new
        // members leave there, as the console's freed pages would.
        let spare_at = spare
            .iter()
            .enumerate()
            // SAFETY: plain queries of live heaps.
            .map(|(k, h)| (k, unsafe { h.GetDesc() }))
            .filter(|(_, d)| d.Flags == flags[n] && d.Alignment >= alignment && d.Properties.Type == D3D12_HEAP_TYPE_DEFAULT)
            .max_by_key(|(_, d)| d.SizeInBytes);
        if let Some((k, d)) = spare_at {
            let heap = spare.swap_remove(k);
            of_kind[n] = heaps.len();
            heaps.push(heap);
            reused += d.SizeInBytes.min(bytes);
            held += d.SizeInBytes;
            let spans: Vec<(u64, u64, u64)> = there.iter().map(|p| (p.0, p.1, ones[p.2].alignment)).collect();
            let Some((base, extra)) = split(&spans, d.SizeInBytes) else { continue };
            let heap = make_heap(host, extra, spans.iter().filter(|p| p.1 > d.SizeInBytes).map(|p| p.2).max().unwrap_or(PAGE as u64), flags[n], || {
                format!("the alias pool {:#x}+{:#x}, heap {n}, past the heap reused", range.0, range.1 - range.0)
            })?;
            for p in there.iter().filter(|p| p.1 > d.SizeInBytes) {
                moved.insert(p.2, (heaps.len(), p.0 - base));
            }
            held += extra;
            heaps.push(heap);
            continue;
        }
        let heap = make_heap(host, bytes, alignment, flags[n], || {
            format!("the alias pool {:#x}+{:#x}, heap {n}", range.0, range.1 - range.0)
        })?;
        of_kind[n] = heaps.len();
        held += bytes;
        heaps.push(heap);
    }
    let own: u64 = ones.iter().map(|o| o.size).sum();
    COUNT[LAID_OUT].fetch_add(1, Relaxed);
    LAST[0].store(ones.len() as u64, Relaxed);
    LAST[1].store(own, Relaxed);
    LAST[2].store(held, Relaxed);
    tracing::debug!(
        "alias pool: {:#x}+{:#x} laid out on the host: {} members of {} with pages under them, {} MB with memory of its \
         own each, {} MB in {} heap(s), members overlapping only where the title has them share a page",
        range.0,
        range.1 - range.0,
        ones.len(),
        members.range(range.0..range.1).count(),
        own >> 20,
        held >> 20,
        heaps.len(),
    );
    if reused > 0 {
        COUNT[REUSED_MB].fetch_add(reused >> 20, Relaxed);
        tracing::info!(
            "alias pool: the new placement's layout takes the heap(s) of the one before ({} MB reused, {} MB made beside \
             them; {} MB in all) instead of new ones beside the old (LARP_ALIAS_REUSE=0 turns this off)",
            reused >> 20,
            held.saturating_sub(reused) >> 20,
            held >> 20,
        );
    }
    let places = ones
        .iter()
        .enumerate()
        .map(|(i, o)| {
            let (heap, offset) = moved.get(&i).copied().unwrap_or((of_kind[o.heap], offsets[i]));
            (o.address, Place { heap, offset, desc: o.desc })
        })
        .collect();
    Ok(Layout { range, placement, heaps, places, objects: ones.iter().map(|o| o.object).collect() })
}

/// Where the members of one heap of a layout go when a heap of `cap` bytes
/// is reused for them, each `(from, to, alignment)` as laid out: those
/// that end within it stay where they are, and the rest go to a heap of
/// their own at the same distances from each other (so the overlaps the
/// layout allows stay, and none other is made). That heap's start in the
/// layout's offsets and its bytes; `None` when every member fits.
/// Alignments are powers of two.
fn split(spans: &[(u64, u64, u64)], cap: u64) -> Option<(u64, u64)> {
    let over = || spans.iter().filter(|p| p.1 > cap);
    let most = over().map(|p| p.2).max()?;
    let base = over().map(|p| p.0).min()? / most * most;
    let top = over().map(|p| p.1).max()?;
    Some((base, (top - base).next_multiple_of(most).max(PAGE as u64)))
}

/// A heap of the alias pool of `bytes`, counted and named, its residency
/// high.
fn make_heap(
    host: &crate::host::Host,
    bytes: u64,
    alignment: u64,
    flags: D3D12_HEAP_FLAGS,
    name: impl FnOnce() -> String,
) -> Result<ID3D12Heap, Why> {
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: bytes.next_multiple_of(alignment),
        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        Alignment: alignment,
        Flags: flags,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    let made = unsafe { host.device.CreateHeap(&desc, &mut heap) };
    let Some(heap) = made.as_ref().ok().and(heap) else {
        tracing::warn!(
            error = ?made.err(),
            bytes = desc.SizeInBytes,
            "alias pool: no heap for its host copies: each gets memory of its own"
        );
        return Err(Why::NoHeap);
    };
    crate::hostmem::heap(crate::hostmem::Pool::AliasPool, &heap);
    crate::host::name(&heap, name);
    if let Ok(dev1) = host.device.cast::<ID3D12Device1>()
        && let Ok(pageable) = heap.cast::<ID3D12Pageable>()
    {
        let objects = [Some(pageable)];
        let priorities = [D3D12_RESIDENCY_PRIORITY_HIGH];
        // SAFETY: single valid heap pageable and matching priority pointer.
        let _ = unsafe { dev1.SetResidencyPriority(1, objects.as_ptr(), priorities.as_ptr()) };
    }
    Ok(heap)
}

/// The size and alignment of a texture of `desc` made castable to `casts`,
/// where there are any and the host has the call that says.
fn castable_info(host: &crate::host::Host, desc: &D3D12_RESOURCE_DESC, casts: &[u32]) -> Option<(u64, u64)> {
    use windows::Win32::Graphics::Direct3D12::{D3D12_MIP_REGION, D3D12_RESOURCE_DESC1, ID3D12Device12};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
    use windows::core::Interface;
    if casts.is_empty() {
        return None;
    }
    let device: ID3D12Device12 = host.device.cast().ok()?;
    let desc1 = D3D12_RESOURCE_DESC1 {
        Dimension: desc.Dimension,
        Alignment: desc.Alignment,
        Width: desc.Width,
        Height: desc.Height,
        DepthOrArraySize: desc.DepthOrArraySize,
        MipLevels: desc.MipLevels,
        Format: desc.Format,
        SampleDesc: desc.SampleDesc,
        Layout: desc.Layout,
        Flags: desc.Flags,
        SamplerFeedbackMipRegion: D3D12_MIP_REGION::default(),
    };
    let formats: Vec<DXGI_FORMAT> = casts.iter().map(|&f| DXGI_FORMAT(f as i32)).collect();
    let (count, list) = (formats.len() as u32, formats.as_ptr());
    // SAFETY: one description, its one list of `count` formats.
    let info = unsafe { device.GetResourceAllocationInfo3(0, 1, &desc1, Some(&count), Some(&list), None) };
    (info.SizeInBytes != u64::MAX && info.Alignment != 0).then_some((info.SizeInBytes, info.Alignment))
}

/// Whether a new placement's layout takes the heaps of the layouts it
/// dropped ([`lay_out`]) instead of making new ones beside them. A frame
/// reset (a live change of the decoration texture shift) placed the pool
/// again and its heaps doubled for the rest of the run, 508 to 1,028 MB:
/// what the title freed stayed held by host slots it never wrote again.
/// The members of a dropped layout are gone, so its memory is the new
/// one's as the console's freed pages are. On (`LARP_ALIAS_REUSE=0`
/// turns it off): no copy, no wait, one heap fewer to make.
fn reuse_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    crate::perf_flags::env_bool(&ON, "LARP_ALIAS_REUSE", "alias pool: a new placement reuses the dropped layout's heaps")
}

/// Whether the heaps a new placement's layout did not take are let go
/// ([`sweep`]): once the dropped layouts' title objects are gone, the
/// title slots that still keep a resource placed in them are made null and
/// the heaps go with the last such resource. On (`LARP_ALIAS_RETIRE=0`
/// turns it off: the heaps then stay as long as anything holds a resource
/// in them, as before).
fn retire_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    crate::perf_flags::env_bool(&ON, "LARP_ALIAS_RETIRE", "alias pool: dropped layouts' heaps let go after a frame reset")
}

/// Whether the sweep after a frame reset ([`sweep`]) also makes null the
/// title slots that keep the host copy of an object the title released
/// (a view it ended, `crate::descriptor::forget`): the texture objects of
/// a reset stayed 150 MB higher for the rest of the run. Such a slot shows
/// a resource the title freed, which no title read can expect; it is made
/// null only if unchanged over [`SETTLE`] frames. On
/// (`LARP_STALE_SLOTS=0` turns it off).
fn stale_slots_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    crate::perf_flags::env_bool(&ON, "LARP_STALE_SLOTS", "slots showing released objects made null after a frame reset")
}

/// Frames that pass between the dropped layouts' objects being gone and
/// the slots' search, and between the search and the nulls.
const SETTLE: u64 = 8;
/// How long the sweep waits for the dropped layouts' objects to go, and
/// then for the heaps to be let go by what held them.
const WAIT_GONE: std::time::Duration = std::time::Duration::from_secs(120);
const WAIT_HELD: std::time::Duration = std::time::Duration::from_secs(30);

/// Starts the sweep of a placement's dropped layouts on a thread of its
/// own (it waits for frames and walks every view slot; it holds no lock
/// of the caller's). `false` if no thread could be made.
fn sweep() -> bool {
    std::thread::Builder::new()
        .name("larp-poolsweep".into())
        .spawn(|| {
            loop {
                sweep_once();
                let mut g = state();
                let Some(s) = g.as_mut() else { return };
                if s.spare.is_empty() {
                    s.sweeping = false;
                    return;
                }
            }
        })
        .is_ok()
}

/// Waits until `frame` frames have begun, or `most` passed.
fn wait_frame(frame: u64, most: std::time::Duration) {
    let began = std::time::Instant::now();
    while crate::frame::current() < frame && began.elapsed() < most {
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
}

/// One sweep ([`sweep`]): waits for the dropped layouts' title objects to
/// be gone, takes the heaps no layout took, makes null the slots keeping a
/// resource in them (and, with [`stale_slots_on`], those showing an object
/// the title released), and lets the heaps go as what held them lets go.
fn sweep_once() {
    let began = std::time::Instant::now();
    loop {
        let (left, at) = match state().as_ref() {
            Some(s) => (s.dropped_objects.len(), s.dropped_at),
            None => return,
        };
        if left == 0 {
            wait_frame(at + SETTLE, std::time::Duration::from_secs(2));
            break;
        }
        if began.elapsed() > WAIT_GONE {
            let n = state().as_mut().map_or(0, |s| {
                s.dropped_objects.clear();
                std::mem::take(&mut s.spare).len()
            });
            tracing::info!(
                "alias pool: {left} title objects of the layout a frame reset dropped are still alive after {} s: its \
                 {n} heap(s) are let go to go with the last resource in them",
                WAIT_GONE.as_secs()
            );
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    let heaps: Vec<ID3D12Heap> = state().as_mut().map(|s| std::mem::take(&mut s.spare)).unwrap_or_default();
    let ids: Vec<usize> = heaps.iter().map(|h| h.as_raw() as usize).collect();
    // SAFETY: plain queries of live heaps.
    let bytes: u64 = heaps.iter().map(|h| unsafe { h.GetDesc() }.SizeInBytes).sum();
    let in_heaps = AtomicU64::new(0);
    let ended = stale_slots_on();
    let stale = crate::descriptor::find_stale(ended, &|r| {
        let found = !ids.is_empty() && heap_of(r).is_some_and(|h| ids.contains(&h));
        if found {
            in_heaps.fetch_add(1, Relaxed);
        }
        found
    });
    wait_frame(crate::frame::current() + SETTLE, std::time::Duration::from_secs(2));
    let nulled = if stale.len() > 0 { crate::descriptor::null_stale(&stale) } else { 0 };
    // What held the heaps lets go as the lists that may still read it
    // finish (`crate::host::retire`).
    let held_since = std::time::Instant::now();
    let mut left = heaps;
    let mut released = 0u64;
    loop {
        left.retain(|h| {
            if refs(h) > 1 {
                return true;
            }
            // SAFETY: a plain query of a live heap.
            released += unsafe { h.GetDesc() }.SizeInBytes;
            false
        });
        if left.is_empty() || held_since.elapsed() > WAIT_HELD {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(250));
    }
    COUNT[RELEASED_MB].fetch_add(released >> 20, Relaxed);
    COUNT[NULLED].fetch_add(nulled, Relaxed);
    tracing::info!(
        "memory after a frame reset: {} of {} MB of the alias pool's dropped heaps released; {nulled} of {} stale view \
         slots made null ({} keeping a resource in those heaps{}){} in {:.1} s (LARP_ALIAS_RETIRE=0, LARP_STALE_SLOTS=0 \
         turn these off)",
        released >> 20,
        bytes >> 20,
        stale.len(),
        in_heaps.load(Relaxed),
        if ended { ", the rest showing objects the title released" } else { "" },
        if left.is_empty() {
            String::new()
        } else {
            format!(
                "; {} heap(s) still held by something else ({} references), let go to go with it",
                left.len(),
                left.iter().map(|h| (refs(h) - 1).to_string()).collect::<Vec<_>>().join(", ")
            )
        },
        began.elapsed().as_secs_f64(),
    );
}

/// The heap `resource` is placed in, where it holds one ([`hold`]), as its
/// interface pointer.
fn heap_of(resource: &ID3D12Resource) -> Option<usize> {
    let mut unknown: *mut std::ffi::c_void = std::ptr::null_mut();
    let mut size = size_of::<*mut std::ffi::c_void>() as u32;
    // SAFETY: a plain query of a live resource into a pointer of the size
    // given; an interface comes back with a reference of ours.
    unsafe { resource.GetPrivateData(&KEY, &mut size, Some((&raw mut unknown).cast())) }.ok()?;
    if unknown.is_null() || size as usize != size_of::<*mut std::ffi::c_void>() {
        return None;
    }
    // SAFETY: the reference the query gave, released here.
    drop(unsafe { windows::core::IUnknown::from_raw(unknown) });
    Some(unknown as usize)
}

/// The references to `heap` now, this one included.
fn refs(heap: &ID3D12Heap) -> u32 {
    let raw = heap.as_raw();
    // SAFETY: a live COM object, its first field its method table, which
    // begins with `IUnknown`'s: one reference taken and given back.
    unsafe {
        let methods = &**raw.cast::<*const windows::core::IUnknown_Vtbl>();
        (methods.AddRef)(raw);
        (methods.Release)(raw)
    }
}

/// The diagnostics report's line.
#[cfg(feature = "diagnostics")]
pub(crate) fn report() {
    let c: [u64; COUNTS] = std::array::from_fn(|i| COUNT[i].load(Relaxed));
    let members = state().as_ref().map_or(0, |s| s.members.len());
    tracing::debug!(
        "memory of the alias pool, shared on the host (on: {}): {members} title objects in it now; layouts made {}, the last \
         of {} members, {} MB with memory of its own each, {} MB in its heaps; host copies placed in a heap since the start: \
         {} textures, {} buffers; made with memory of their own: {} not in the layout (made after it), {} of another \
         description than laid out, {} whose placement the host refused (each expected 0); layouts put off because the \
         pages' table was busy {}, heaps refused {}; at frame resets {} MB of heaps reused, {} MB let go, {} stale \
         slots made null",
        u8::from(crate::cardmem::share_pool()),
        c[LAID_OUT],
        LAST[0].load(Relaxed),
        LAST[1].load(Relaxed) >> 20,
        LAST[2].load(Relaxed) >> 20,
        c[PLACED_TEXTURES],
        c[PLACED_BUFFERS],
        c[LATE],
        c[UNLIKE],
        c[REFUSED],
        c[BUSY],
        c[NO_HEAP],
        c[REUSED_MB],
        c[RELEASED_MB],
        c[NULLED],
    );
}

#[cfg(test)]
mod tests {
    use super::{PAGE, split};

    const MB: u64 = 1 << 20;

    #[test]
    fn split_keeps_what_fits_and_moves_the_rest_at_the_same_distances() {
        let p = PAGE as u64;
        // All fit: nothing moves.
        assert_eq!(split(&[(0, 4 * MB, p), (4 * MB, 8 * MB, p)], 8 * MB), None);
        // The member that ends past the heap and the one after it move,
        // together, from the first one's start.
        let spans = [(0, 4 * MB, p), (4 * MB, 9 * MB, p), (9 * MB, 10 * MB, p)];
        assert_eq!(split(&spans, 8 * MB), Some((4 * MB, 6 * MB)));
        // Two members that share pages overlap past the end: they keep
        // their overlap in the new heap.
        let spans = [(0, 8 * MB, p), (8 * MB, 12 * MB, p), (10 * MB, 11 * MB, p)];
        let (base, bytes) = split(&spans, 8 * MB).unwrap();
        assert_eq!((base, bytes), (8 * MB, 4 * MB));
        // The heap's start is on the largest alignment of what moves: each
        // keeps its own alignment there.
        let four = 4 * MB;
        let spans = [(0, 9 * MB, p), (9 * MB, 9 * MB + p, p), (12 * MB, 16 * MB, four)];
        let (base, bytes) = split(&spans, 8 * MB).unwrap();
        assert_eq!(base % four, 0);
        for s in spans.iter().filter(|s| s.1 > 8 * MB) {
            assert!(s.0 >= base && (s.0 - base) % s.2 == 0 && s.1 - base <= bytes);
        }
        // Never under a page.
        assert_eq!(split(&[(0, 8 * MB + 1, p)], 8 * MB), Some((0, (8 * MB + 1).next_multiple_of(p))));
    }
}
