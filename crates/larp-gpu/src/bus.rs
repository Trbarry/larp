//! What the layer sends to the card over the bus, by where it comes from,
//! and where the card's idle time goes: one INFO line every 5 seconds,
//! in every build ([`line`]).
//!
//! The bus up (PC to card) is busy at 3-4 GB/s in play, 95-125 MB a title
//! frame, while the frame line's own "copies" count 0.2 MB: what the layer
//! puts on the bus by DMA was counted on lines of the debug level only, or
//! not at all. Each source counts its bytes where it records them
//! ([`up`]): a few relaxed atomic adds a submission. What these lines do
//! not count is what shaders read from the PC's memory themselves (host
//! copies left in the PC's memory, upload heaps): the bus's figure less
//! these is that.
//!
//! The card's idle time ([`idle`]): the card's clock (`crate::host`,
//! `CardClock`) ends a stretch with nothing of ours queued on either host
//! queue at the next send. Such a stretch is split here by what was under
//! way: the relay landing what the card had run before it told the title
//! (the title's render thread waits for the fence of the frame before;
//! until the relay sets it the title submits nothing), our submitting
//! thread preparing, and the rest (the title's own CPU time).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Where bytes going over the bus come from.
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum Src {
    /// The copy queue: the fed graphics heap (`crate::heapfeed`).
    CopyHeap = 0,
    /// The copy queue: buffer objects (`crate::bufobj`).
    CopyObject,
    /// The copy queue: taken buffers (`crate::wcheap`: initial data and
    /// the whole buffer at each write lock's close).
    CopyTaken,
    /// The copy queue: pieces (`crate::pieces`).
    CopyPieces,
    /// The fed heap through the scatter pass on the graphics queue.
    HeapScatter,
    /// Host copies in the card's memory brought up to date from the PC's
    /// side ahead of a submission (changed ranges).
    CardCopies,
    /// Uploads into the title's streamed textures (`crate::texevents`
    /// drains, graphics queue).
    TextureEvents,
    /// The mip handles' uploads (`crate::mips`, graphics queue).
    MipUploads,
    /// Uploads into title texture objects (video planes).
    ObjectTextures,
    /// Down: pieces of card copies taken from the flights' own fetches.
    DownInflight,
    /// Down: pieces of card copies fetched with a wait of their own (the
    /// relay's, or a submission's).
    DownFetched,
}

const SOURCES: usize = 11;
const NAMES: [&str; Src::DownInflight as usize] = [
    "copy queue: fed heap",
    "copy queue: buffer objects",
    "copy queue: taken buffers",
    "copy queue: pieces",
    "fed heap scatter (graphics)",
    "card copies brought up to date",
    "streamed texture uploads",
    "mip handles' uploads",
    "texture object uploads",
];

/// Since the last line: bytes per [`Src`].
static BYTES: [AtomicU64; SOURCES] = [const { AtomicU64::new(0) }; SOURCES];

/// `bytes` went (or are going) over the bus from `src`.
#[inline]
pub(crate) fn up(src: Src, bytes: u64) {
    if bytes != 0 {
        BYTES[src as usize].fetch_add(bytes, Relaxed);
    }
}

/// The bytes a placed footprint's copy moves: its rows (block rows for a
/// block-compressed format) times its row pitch, times its depth.
pub(crate) fn footprint_bytes(f: &windows::Win32::Graphics::Direct3D12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT) -> u64 {
    let rows = if block_compressed(f.Footprint.Format.0 as u32) {
        f.Footprint.Height.div_ceil(4)
    } else {
        f.Footprint.Height
    };
    u64::from(f.Footprint.RowPitch) * u64::from(rows) * u64::from(f.Footprint.Depth.max(1))
}

/// DXGI's block-compressed formats (BC1-BC7, 4x4 texel blocks).
fn block_compressed(format: u32) -> bool {
    matches!(format, 70..=84 | 94..=99)
}

/// Since the last line: the card's idle stretches ([`idle`]) in
/// microseconds: all of them, of them before the relay told the title what
/// had landed, of them our submitting thread worked; their count; the
/// longest.
static IDLE: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// When the relay last told the title something (a fence value, a
/// bottom-of-pipe write), in `crate::host::now_us`'s microseconds.
static TOLD_AT: AtomicU64 = AtomicU64::new(0);

/// Since the last line: waits for the copy queue put on a host queue (the
/// copy queue had not run everything sent to it when a submission went
/// behind it, `crate::host`'s `behind_copies`).
static COPY_WAITS: AtomicU64 = AtomicU64::new(0);

/// A host queue was told to wait for the copy queue.
pub(crate) fn copy_wait() {
    COPY_WAITS.fetch_add(1, Relaxed);
}

/// The relay has just told the title what landed (`crate::host`'s
/// `relay_land`).
pub(crate) fn told() {
    TOLD_AT.store(crate::host::now_us(), Relaxed);
}

/// A stretch of `us` microseconds with nothing of ours on the card ended
/// now (at `now`, `crate::host::now_us`); our submitting thread worked
/// `ours` of it.
pub(crate) fn idle(now: u64, us: u64, ours: u64) {
    let relay = relay_share(now, us, TOLD_AT.load(Relaxed));
    IDLE[0].fetch_add(us, Relaxed);
    IDLE[1].fetch_add(relay, Relaxed);
    IDLE[2].fetch_add(ours.min(us), Relaxed);
    IDLE[3].fetch_add(1, Relaxed);
    IDLE[4].fetch_max(us, Relaxed);
}

/// Of an idle stretch of `us` ending at `now`: the part before the relay
/// last told the title (at `told`), if it told it within the stretch.
fn relay_share(now: u64, us: u64, told: u64) -> u64 {
    let began = now.saturating_sub(us);
    if told > began && told <= now { told - began } else { 0 }
}

/// The 5-second line: per frame, over `frames` frames.
pub(crate) fn line(frames: f64) {
    if frames <= 0.0 {
        return;
    }
    let b: [u64; SOURCES] = std::array::from_fn(|i| BYTES[i].swap(0, Relaxed));
    let mb = |v: u64| v as f64 / 1e6 / frames;
    let up_total: u64 = b[..Src::DownInflight as usize].iter().sum();
    let mut parts = String::new();
    for (i, name) in NAMES.iter().enumerate() {
        if b[i] != 0 {
            parts.push_str(&format!("; {name} {:.2}", mb(b[i])));
        }
    }
    let [all, relay, ours, count, longest] = std::array::from_fn::<u64, 5, _>(|i| IDLE[i].swap(0, Relaxed));
    let ms = |v: u64| v as f64 / 1000.0 / frames;
    let title = all.saturating_sub(relay).saturating_sub(ours);
    tracing::info!(
        "the bus, MB per frame over {frames:.0} frames: up by the layer's copies {:.2}{parts}; down {:.2} (card copies' \
         pieces from the flights' fetches {:.2}, fetched with a wait {:.2}); the card with nothing of ours queued {:.2} ms \
         a frame in {:.1} stretches (the longest {:.1} ms): before the relay told the title what had landed {:.2}, our \
         submitting thread working {:.2}, the rest (the title's own time) {:.2}; host queues put behind a wait for the \
         copy queue {:.1} a frame; the relay's landings a frame: told ahead of later flights' copy-backs {:.2} \
         (LARP_RELAY_EARLY_TELL, LARP_RELAY_TELL_SPLIT), told behind a later flight's copy-back {:.2}",
        mb(up_total),
        mb(b[Src::DownInflight as usize] + b[Src::DownFetched as usize]),
        mb(b[Src::DownInflight as usize]),
        mb(b[Src::DownFetched as usize]),
        ms(all),
        count as f64 / frames,
        longest as f64 / 1000.0,
        ms(relay),
        ms(ours),
        ms(title),
        COPY_WAITS.swap(0, Relaxed) as f64 / frames,
        crate::host::RELAY_TELLS[0].swap(0, Relaxed) as f64 / frames,
        crate::host::RELAY_TELLS[1].swap(0, Relaxed) as f64 / frames,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D12::{D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_SUBRESOURCE_FOOTPRINT};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

    fn footprint(format: i32, height: u32, depth: u32, pitch: u32) -> D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT(format), Width: 64, Height: height, Depth: depth, RowPitch: pitch },
        }
    }

    #[test]
    fn footprint_bytes_counts_block_rows_for_compressed_formats() {
        // R8G8B8A8_UNORM (28): 64 rows of 256 bytes.
        assert_eq!(footprint_bytes(&footprint(28, 64, 1, 256)), 64 * 256);
        // BC1_UNORM (71): 64 texel rows are 16 block rows.
        assert_eq!(footprint_bytes(&footprint(71, 64, 1, 256)), 16 * 256);
        // BC7 (98), 2 rows of texels: one block row.
        assert_eq!(footprint_bytes(&footprint(98, 2, 1, 256)), 256);
        // A volume: times its depth.
        assert_eq!(footprint_bytes(&footprint(28, 4, 3, 256)), 4 * 256 * 3);
    }

    #[test]
    fn relay_share_is_the_part_of_the_stretch_before_the_relay_told() {
        // Stretch [1000, 1500]: told at 1200 -> 200 of it.
        assert_eq!(relay_share(1500, 500, 1200), 200);
        // Told before the stretch: none of it.
        assert_eq!(relay_share(1500, 500, 900), 0);
        assert_eq!(relay_share(1500, 500, 1000), 0);
        // Told at its end: all of it.
        assert_eq!(relay_share(1500, 500, 1500), 500);
        // A clock read after `now` (another thread): none.
        assert_eq!(relay_share(1500, 500, 1600), 0);
    }
}
