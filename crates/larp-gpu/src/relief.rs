//! The card's memory relieved before textures are: what the layer holds on
//! the card for speed alone goes to the PC's memory, or is let go, while
//! the card's use is past its target (`crate::cardmem::Figures::target`).
//!
//! The order of what gives way as the use climbs:
//! 1. caches: the kept mip textures (`crate::mips` `Store::trim`), the
//!    empty heaps of the streamed textures' pools (`LARP_TEX_TRIM`, on),
//!    their compaction (`LARP_TEX_DEFRAG`, off);
//! 2. with `LARP_VRAM_RELIEF` (off unless set), each second the use is past
//!    the target:
//!    - the lists' spare scratch chunks on the card past [`SPARE_TIGHT`]
//!      (`crate::host::trim_spare`): made again when a list needs one;
//!    - title buffers' copies whose card side nothing asked for in
//!      `LARP_VRAM_RELIEF_IDLE_S` seconds (30 by default) and 120 frames,
//!      the longest idle first, up to [`DEMOTE_MOST`] a second
//!      (`crate::shadow::demote_cold`): the next ask makes the copy again,
//!      in the PC's memory while the card is past 80 % of its budget, which
//!      the card then reads over the bus (the bus carried some 3.5 GB/s of
//!      the layer's in one run of an 8 GB laptop card);
//! 3. pipelines are not let go: a probe on the same card and driver found a
//!    pipeline's room in the driver's shader heap taken at its first draw
//!    and kept after its release (`crate::pipeline` `first_asked`);
//! 4. past the budget itself, the streamed textures are taken a level lower
//!    (`crate::cardmem` `AutoDrop`).
//!
//! In every build, a line at most once a minute says what could go (the
//! copies idle that long and their bytes, the spare scratch), and with the
//! relief on what went.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The lists' spare scratch kept on the card past the target.
const SPARE_TIGHT: u64 = 32 << 20;
/// The most bytes of copies let go from the card in a second.
const DEMOTE_MOST: u64 = 128 << 20;
/// The line's least interval.
const LINE_EVERY_MS: u64 = 60_000;

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::perf_flags::env_bool_opt_in(
        &ON,
        "LARP_VRAM_RELIEF",
        "card memory past its target: spare scratch trimmed and title buffers' copies idle on the card moved to the PC's memory",
    )
}

/// How long nothing may have asked for a copy before it leaves the card
/// (`LARP_VRAM_RELIEF_IDLE_S`, seconds, at least 2; 30 by default).
fn idle_ms() -> u64 {
    static MS: OnceLock<u64> = OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("LARP_VRAM_RELIEF_IDLE_S")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(30_000, |s| s.max(2) * 1000)
    })
}

/// Since the line: spare scratch freed, copies let go and their bytes,
/// seconds past the target.
static SINCE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static LINE_AT: AtomicU64 = AtomicU64::new(0);

/// Once a second, on the submitting thread (`crate::host`'s upkeep, after
/// `crate::shadow::let_go_idle`).
pub(crate) fn second() {
    let Some(f) = crate::cardmem::figures() else { return };
    let target = f.target();
    if f.used > target {
        SINCE[3].fetch_add(1, Relaxed);
        if on() {
            let mut want = f.used - target;
            let spare = crate::host::trim_spare(SPARE_TIGHT);
            SINCE[0].fetch_add(spare, Relaxed);
            want = want.saturating_sub(spare);
            if want > 0 {
                let [n, bytes] = crate::shadow::demote_cold(want.min(DEMOTE_MOST), idle_ms());
                SINCE[1].fetch_add(n, Relaxed);
                SINCE[2].fetch_add(bytes, Relaxed);
            }
        }
    }
    line(f);
}

fn line(f: crate::cardmem::Figures) {
    let now = crate::host::now_ms();
    let at = LINE_AT.load(Relaxed);
    if at != 0 && now < at + LINE_EVERY_MS {
        return;
    }
    let [copies, bytes, idle, idle_bytes] = crate::shadow::card_copies(idle_ms());
    if copies == 0 && at == 0 {
        return;
    }
    LINE_AT.store(now.max(1), Relaxed);
    let [spare, let_go, let_go_bytes, over_s] = std::array::from_fn(|i| SINCE[i].swap(0, Relaxed));
    let mb = |b: u64| b >> 20;
    tracing::info!(
        "card memory relief (LARP_VRAM_RELIEF {}): title buffers' copies on the card {copies} ({} MB), of them idle {} s \
         with nothing in the air {idle} ({} MB, what the relief may move to the PC's memory); the lists' spare scratch \
         {} MB; in the last minute {over_s} s past the target ({} of a budget of {} MB, {} MB in use now), {} MB of \
         spare scratch freed, {let_go} copies let go from the card ({} MB; {} since the start)",
        if on() { "on" } else { "off" },
        mb(bytes),
        idle_ms() / 1000,
        mb(idle_bytes),
        mb(crate::host::spare_bytes()),
        mb(f.target()),
        mb(f.budget),
        mb(f.used),
        mb(spare),
        mb(let_go_bytes),
        crate::shadow::DEMOTED[0].load(Relaxed),
    );
}
