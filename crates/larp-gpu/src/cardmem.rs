//! The card's memory as one budget for the whole layer: what the system
//! allows, what the layer aims to stay under, and what each pool may be
//! asked to give up for it.
//!
//! The system accounts a budget of the card's own memory to the process and
//! does not refuse what goes past it: it moves the excess to the PC's
//! memory, the card then reads it from there, and frames take seconds until
//! the device is removed (two release runs on a card with a budget of
//! 7.1 GB, as a Series S: 11.8 and 13.6 GB in use at the removal). Nothing
//! of the title's sizes itself by the host's card (its budgets are constants
//! by console), so the bound is the layer's to keep. `crate::hostmem` is
//! the account of what each pool holds; this module is what is done with it.
//!
//! **The figures.** The system's budget and use ([`figures`]) are asked once
//! a frame and held: every reader in a frame goes by the same figures, and
//! a copy made on a title thread costs no call into the system. The launch
//! may name a lower budget (`larp run --card-budget`, [`ask`]): for a
//! card other programs share, and for a run on a large card that is to
//! behave as a small one.
//!
//! **The target** is the budget less a margin ([`Figures::target`]): the
//! system's budget moves by hundreds of MB while a title runs, and what no
//! pool names (the runtime's and the driver's own) grows with it. The layer
//! aims to keep the use at or under the target.
//!
//! **The classes.** A pool is of one class ([`Class`]), which says what is
//! done with it when the use nears the target, in this order:
//! - a cache is dropped (the kept mip textures, `crate::mips` `Store::trim`;
//!   free space of the layer's heaps);
//! - what can be placed in the PC's memory instead is placed there
//!   ([`may_place`], asked when a copy is made);
//! - the title's own demand is left to the title, which bounds it by its
//!   stream budget: that budget stepped down while the world ran had the
//!   title retry refused loads tens of thousands of times a frame and shed
//!   slowly, so nothing here moves it; the player can ask for coarser
//!   streamed textures (the texture detail, [`ask_texture_drop`]), which the
//!   title then streams by its own level choice;
//! - the rest is required and is never refused.
//!
//! What was given up is counted in every build and said with the account's
//! line ([`line`]).

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use crate::hostmem::Pool;

/// What may be done with a pool's memory when the use nears the target
/// (module comment), in the order it is done.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Class {
    /// Held to save work, made again from what the title or the layer still
    /// has: dropped first.
    Cache = 0,
    /// On the card for speed, with a variant in the PC's memory.
    Placeable,
    /// What the title streams, bounded by its own stream budget.
    TitleDemand,
    /// What the title's frame cannot do without.
    Required,
}

/// Every class, in [`Class`]'s order, with its name in the line.
pub(crate) const CLASSES: [(Class, &str); 4] = [
    (Class::Cache, "cache"),
    (Class::Placeable, "placeable"),
    (Class::TitleDemand, "the title's streaming"),
    (Class::Required, "required"),
];

/// The class of `pool`'s memory on the card. The streamed textures are two
/// classes in one pool: the kept ones are a cache, counted apart by the
/// caller (`crate::mips::kept_bytes`).
pub(crate) fn class(pool: Pool) -> Class {
    match pool {
        Pool::Streamed | Pool::Geometry => Class::TitleDemand,
        Pool::Copies | Pool::Bind => Class::Placeable,
        Pool::Textures
        | Pool::FedHeap
        | Pool::RayTracing
        | Pool::FrameGen
        | Pool::Sharpen
        | Pool::Upload
        | Pool::ReadBack
        | Pool::Diagnostics
        | Pool::AliasPool => Class::Required,
    }
}

/// The budget the launch asked for, in bytes; 0: the system's.
static ASKED: AtomicU64 = AtomicU64::new(0);

/// The launch names a budget of the card's memory (`larp run
/// --card-budget`), in bytes: it takes the place of the system's where it
/// is lower. Call before the title runs.
pub fn ask(budget: Option<u64>) {
    ASKED.store(budget.unwrap_or(0), Relaxed);
    if let Some(b) = budget {
        tracing::info!("card memory: budget {} MB (--card-budget); the lower of it and the system's holds", b >> 20);
    }
}

/// The card's memory as the layer goes by it, in bytes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Figures {
    /// The budget: the system's, or the launch's where that is lower.
    pub(crate) budget: u64,
    /// The system's own budget.
    pub(crate) system: u64,
    /// The card's own memory in use, by the system's count.
    pub(crate) used: u64,
}

impl Figures {
    /// What the layer aims to stay under: the budget less a sixteenth of
    /// it, at least [`MARGIN_LEAST`].
    pub(crate) fn target(&self) -> u64 {
        self.budget.saturating_sub((self.budget / 16).max(MARGIN_LEAST))
    }

    /// The free space the streamed textures' heaps are held at while the
    /// use is near the target (`crate::mips` `Store::trim`): what the
    /// textures of the next frames take with no heap made. A sixteenth of
    /// the budget, between [`RESERVE_LEAST`] and [`RESERVE_MOST`].
    pub(crate) fn reserve(&self) -> u64 {
        (self.budget / 16).clamp(RESERVE_LEAST, RESERVE_MOST)
    }
}

/// The least margin between the budget and the target.
const MARGIN_LEAST: u64 = 256 << 20;
/// The bounds of [`Figures::reserve`].
const RESERVE_LEAST: u64 = 256 << 20;
const RESERVE_MOST: u64 = 1 << 30;

/// How long figures are held when no frame begins (a load).
const HELD: Duration = Duration::from_millis(50);

/// The last look at the system: the frame and the time of it, what it
/// gave, and the bytes of the streamed textures' heaps then.
struct Look {
    frame: u64,
    at: Option<Instant>,
    figures: Option<Figures>,
    heaps: u64,
}

static LOOK: Mutex<Look> = Mutex::new(Look { frame: 0, at: None, figures: None, heaps: 0 });

/// The card's room under the target at the last look, with the count of
/// looks it is from, in one word ([`room`]): the count in the high 32 bits,
/// the room in the low 32 in [`ROOM_UNIT`]s, [`NO_FIGURES`] where the system
/// reports none. One word, so a reader never pairs one look's count with
/// another look's room: two words, however ordered, let a reader take the
/// count of one look and the room of the next. Before a look: count 0, no
/// figures.
static ROOM_LOOK: AtomicU64 = AtomicU64::new(NO_FIGURES as u64);
/// The room's unit in [`ROOM_LOOK`]: the pager's own (it counts its use in
/// 64 KiB). A room is rounded down to it, never up past what the look gave.
const ROOM_UNIT: u64 = 64 << 10;
const NO_FIGURES: u32 = u32::MAX;

/// A look that gave `room` (`None`: no figures), published in `word` in one
/// store with the next count of looks (wrapping at 32 bits; a count is only
/// compared with another for change).
fn publish_room(word: &AtomicU64, room: Option<u64>) {
    let units = room.map_or(NO_FIGURES, |r| (r / ROOM_UNIT).min(u64::from(NO_FIGURES - 1)) as u32);
    let _ = word.fetch_update(std::sync::atomic::Ordering::Release, Relaxed, |w| {
        Some(((w >> 32).wrapping_add(1) & 0xFFFF_FFFF) << 32 | u64::from(units))
    });
}

/// The count of looks and the room (`None`: no figures) in `word`, both of
/// one look ([`publish_room`]).
fn read_room(word: &AtomicU64) -> (u64, Option<u64>) {
    let w = word.load(std::sync::atomic::Ordering::Acquire);
    let units = w as u32;
    (w >> 32, (units != NO_FIGURES).then(|| u64::from(units) * ROOM_UNIT))
}

/// The card's room under the target as of the last look ([`ROOM_LOOK`]),
/// `None` where the system reports no figures, with the count of looks it
/// is from: without a look, for a caller under a lock of the title's, which
/// a look (this module's lock, the system's figures, the heaps' count)
/// must not be taken under (`crate::pager`'s loan). The room is the card's
/// free memory under the target past everything on it now, whoever's.
pub(crate) fn room() -> (u64, Option<u64>) {
    read_room(&ROOM_LOOK)
}

/// A look at the card that gave `room` (`None`: no figures), for tests.
#[cfg(test)]
pub(crate) fn set_room(room: Option<u64>) {
    publish_room(&ROOM_LOOK, room);
}

/// The figures of this frame and the streamed textures' heaps' bytes at the
/// look that gave them; the system is asked at the first call of a frame
/// (and after [`HELD`] where none begins). `None`: the system reports none,
/// or no host is made yet (the frame line's telemetry asks too, and must
/// not make one).
fn look() -> (Option<Figures>, u64) {
    // Before the look is kept: a later caller with a host gets its own.
    let Some(host) = crate::host::host_if_initialized() else {
        return (None, 0);
    };
    let frame = crate::frame::current();
    let mut l = LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if l.at.is_some_and(|at| l.frame == frame && at.elapsed() < HELD) {
        return (l.figures, l.heaps);
    }
    let asked = ASKED.load(Relaxed);
    l.figures = host.video_memory().map(|[system, used, ..]| Figures {
        budget: if asked == 0 { system } else { system.min(asked) },
        system,
        used,
    });
    l.heaps = crate::texheap::bytes().map_or(0, |[heaps, _]| heaps);
    publish_room(&ROOM_LOOK, l.figures.map(|f| f.target().saturating_sub(f.used)));
    PLACED_SINCE.store(0, Relaxed);
    (l.frame, l.at) = (frame, Some(Instant::now()));
    add(LOOKS, 1);
    if l.figures.is_some_and(|f| f.used > f.target()) {
        add(LOOKS_OVER, 1);
    }
    if let Some(f) = l.figures {
        auto_drop_step(&f);
    }
    (l.figures, l.heaps)
}

/// Levels the layer itself takes off the streamed textures, on top of the
/// player's ([`TEXTURE_DROP`]), while the card's memory stays past its
/// budget (local build). Without it nothing ever lowers the use once the
/// system has moved memory to the PC's (the module comment: only caches
/// are dropped), and an 8 GB card that went past its budget - a live change
/// of the upscaler with frame generation on - stayed at a few frames a
/// second for the rest of the run. The title then sheds the levels through
/// its own band choice, as for the player's texture detail. Read by every
/// band choice; written by [`auto_drop_step`] from [`AutoDrop`].
static AUTO_DROP: AtomicU64 = AtomicU64::new(0);
/// Looks past the budget before a level is taken (about two seconds at
/// the title's usual rate), and comfortably under it before one is given
/// back (about half a minute).
const AUTO_DROP_AFTER: u64 = 45;
const AUTO_RAISE_AFTER: u64 = 900;
/// [`AutoDrop`]'s first wait before a level is tried back with the use
/// between the target and the budget, and the longest its doubling makes.
const RETRY_FIRST_MS: u64 = 120_000;
const RETRY_MOST_MS: u64 = 960_000;
/// Looks after a level is given back in which the use going past the
/// budget takes it again at once.
const PROBATION: u64 = 45;

/// Whether the automatic texture drop may act (`LARP_AUTO_TEXTURE_DROP=0`
/// turns it off).
fn auto_drop_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_AUTO_TEXTURE_DROP").ok().as_deref().map(str::trim),
            Some("0" | "off" | "false" | "no")
        )
    })
}

/// Whether the automatic texture drop comes back ([`AutoDrop::recover`]):
/// a run whose drop went to 1 and then 2 levels kept them for its last 20
/// minutes, the use between the target and the budget, every such look
/// starting the count of looks under the target anew. On
/// (`LARP_AUTO_DROP_RECOVER=0`: as before).
fn auto_drop_recover() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    crate::perf_flags::env_bool(
        &ON,
        "LARP_AUTO_DROP_RECOVER",
        "card memory: the automatic texture drop reclaims first, holds in the band, retries with backoff",
    )
}

/// What [`AutoDrop::look`] asks of its caller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Act {
    Nothing,
    /// Give back the free space stranded in the layer's heaps before a
    /// level is taken (`crate::texheap::reclaim`).
    Reclaim,
    /// A level was taken: the levels now; `quick`: the use went past the
    /// budget again just after a level was given back.
    Drop { levels: u32, quick: bool },
    /// A level was given back: the levels now; `comfortably`: after
    /// [`AUTO_RAISE_AFTER`] looks under the target, else a retry after the
    /// wait (`wait_ms`).
    Raise { levels: u32, comfortably: bool, wait_ms: u64 },
}

/// The automatic texture drop, one look at the card's memory at a time.
///
/// Past the budget for [`AUTO_DROP_AFTER`] looks (each look under it takes
/// one off), the stranded free space of the layer's heaps is reclaimed
/// first ([`Act::Reclaim`]); past it for as many looks again, a level is
/// taken. A level is given back after [`AUTO_RAISE_AFTER`] looks under the
/// target: looks between the target and the budget neither count nor start
/// the count anew. With the use held in that band the drop would stay for
/// good (texture heaps are given back only once empty), so a level is also
/// tried back after a wait ([`RETRY_FIRST_MS`]) with no look past the
/// budget pending; a drop that follows such a try before the use was
/// comfortably under the target doubles the wait (to [`RETRY_MOST_MS`]),
/// and the use going past the budget within [`PROBATION`] looks of a
/// level given back takes it again at once. Without `recover`, as before:
/// no reclaim, no retry, and a look in the band starts the count anew.
#[derive(Debug, Clone)]
pub(crate) struct AutoDrop {
    pub(crate) levels: u32,
    most: u32,
    recover: bool,
    over: u64,
    under: u64,
    reclaimed: bool,
    changed_at: u64,
    wait: u64,
    /// Looks since a level was given back, within [`PROBATION`].
    since_raise: Option<u64>,
    /// The last level given back was a retry, not yet confirmed by a
    /// stretch under the target.
    trial: bool,
}

impl AutoDrop {
    pub(crate) const fn new(most: u32, recover: bool) -> Self {
        AutoDrop {
            levels: 0,
            most,
            recover,
            over: 0,
            under: 0,
            reclaimed: false,
            changed_at: 0,
            wait: RETRY_FIRST_MS,
            since_raise: None,
            trial: false,
        }
    }

    /// One look: the use, the budget and the target, at `now_ms`.
    pub(crate) fn look(&mut self, used: u64, budget: u64, target: u64, now_ms: u64) -> Act {
        let probation = self.since_raise.take().filter(|&n| n < PROBATION);
        self.since_raise = probation.map(|n| n + 1);
        if used > budget {
            self.under = 0;
            self.over += 1;
            if self.recover && probation.is_some() && self.levels < self.most {
                return self.take_level(now_ms, true);
            }
            if self.recover && !self.reclaimed && self.over >= AUTO_DROP_AFTER {
                self.reclaimed = true;
                return Act::Reclaim;
            }
            let after = if self.recover { 2 * AUTO_DROP_AFTER } else { AUTO_DROP_AFTER };
            if self.over >= after {
                self.over = 0;
                self.reclaimed = false;
                if self.levels < self.most {
                    return self.take_level(now_ms, false);
                }
            }
            return Act::Nothing;
        }
        self.over = self.over.saturating_sub(1);
        if self.over == 0 {
            self.reclaimed = false;
        }
        if used < target {
            self.under += 1;
        } else if !self.recover {
            self.under = 0;
        }
        if self.levels == 0 {
            return Act::Nothing;
        }
        if self.under >= AUTO_RAISE_AFTER {
            self.trial = false;
            return self.give_level(now_ms, true);
        }
        if self.recover && self.over == 0 && now_ms.saturating_sub(self.changed_at) >= self.wait {
            self.trial = true;
            return self.give_level(now_ms, false);
        }
        Act::Nothing
    }

    fn take_level(&mut self, now_ms: u64, quick: bool) -> Act {
        if self.trial || quick {
            self.wait = (self.wait * 2).min(RETRY_MOST_MS);
        }
        self.trial = false;
        self.since_raise = None;
        self.levels += 1;
        (self.over, self.under, self.reclaimed, self.changed_at) = (0, 0, false, now_ms);
        Act::Drop { levels: self.levels, quick }
    }

    fn give_level(&mut self, now_ms: u64, comfortably: bool) -> Act {
        self.levels -= 1;
        if self.levels == 0 && comfortably {
            self.wait = RETRY_FIRST_MS;
        }
        (self.under, self.changed_at, self.since_raise) = (0, now_ms, Some(0));
        Act::Raise { levels: self.levels, comfortably, wait_ms: self.wait }
    }
}

/// The automatic drop's state, under [`LOOK`]'s lock in practice.
static AUTO: Mutex<Option<AutoDrop>> = Mutex::new(None);

/// Asked of [`look`]'s caller's caller: reclaim the stranded free space
/// of the layer's heaps (`crate::texheap::reclaim`, at the next
/// submission).
static RECLAIM: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether a reclaim was asked since the last call (taken).
pub(crate) fn take_reclaim() -> bool {
    RECLAIM.swap(false, Relaxed)
}

/// One look's step of [`AUTO_DROP`].
fn auto_drop_step(f: &Figures) {
    if !auto_drop_on() {
        return;
    }
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    let now_ms = START.get_or_init(Instant::now).elapsed().as_millis() as u64;
    let mut auto = AUTO.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let auto = auto.get_or_insert_with(|| AutoDrop::new(MOST_TEXTURE_DROP, auto_drop_recover()));
    let act = auto.look(f.used, f.budget, f.target(), now_ms);
    AUTO_DROP.store(u64::from(auto.levels), Relaxed);
    match act {
        Act::Nothing => {}
        Act::Reclaim => {
            RECLAIM.store(true, Relaxed);
            tracing::info!(
                used_mb = f.used >> 20,
                budget_mb = f.budget >> 20,
                "card memory: past the budget for {AUTO_DROP_AFTER} looks: the free space stranded in the layer's heaps \
                 is given back before the streamed textures are taken a level lower"
            );
        }
        Act::Drop { levels, quick } => tracing::warn!(
            used_mb = f.used >> 20,
            budget_mb = f.budget >> 20,
            levels,
            "card memory: past the budget{}, streamed textures taken {levels} level(s) lower by the layer until the \
             use is back under its target (LARP_AUTO_TEXTURE_DROP=0 turns this off)",
            if quick { " again just after a level was given back" } else { "" }
        ),
        Act::Raise { levels, comfortably: true, .. } => tracing::info!(
            used_mb = f.used >> 20,
            target_mb = f.target() >> 20,
            levels,
            "card memory: comfortably under the target again, the layer's texture drop is now {levels} level(s)"
        ),
        Act::Raise { levels, comfortably: false, wait_ms } => tracing::info!(
            used_mb = f.used >> 20,
            target_mb = f.target() >> 20,
            budget_mb = f.budget >> 20,
            levels,
            "card memory: under the budget for {} s, a level is tried back: the layer's texture drop is now \
             {levels} level(s) (a drop soon after doubles the wait)",
            wait_ms / 1000
        ),
    }
}

/// The card's memory as the layer goes by it this frame; `None`: the
/// system reports no figures.
pub(crate) fn figures() -> Option<Figures> {
    look().0
}

/// The texture detail the player asked for (`larp_game` `settings.rs`
/// `Target::TextureDetail`): how many levels below the title's choice every
/// streamed texture is asked for, 0 to 2. The title's own band choice is
/// replaced whole by one that takes this many bands off its answer
/// (`apps/larp` `hooks.rs` `stream_band`); the title then drops the
/// levels through its own jobs and sets its own views. Textures loaded
/// whole with their resource have no bands and keep every level.
static TEXTURE_DROP: AtomicU64 = AtomicU64::new(0);

/// Whether the title's band choice is the layer's (`stream_band` placed).
static TEXTURE_DROP_PLACED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The player's texture detail: `levels` below the title's choice.
pub fn ask_texture_drop(levels: u32) {
    let levels = levels.min(MOST_TEXTURE_DROP);
    if TEXTURE_DROP.swap(u64::from(levels), Relaxed) != u64::from(levels) {
        tracing::info!("card memory: streamed textures {levels} levels below the title's choice");
    }
}

/// The most levels [`ask_texture_drop`] takes: the bands are four, and the
/// coarsest stays.
const MOST_TEXTURE_DROP: u32 = 2;

/// The levels below the title's choice; read at every band the title
/// chooses.
pub fn texture_drop() -> u32 {
    (TEXTURE_DROP.load(Relaxed) + AUTO_DROP.load(Relaxed)).min(u64::from(MOST_TEXTURE_DROP)) as u32
}

/// The title's band choice is the layer's: [`ask_texture_drop`] reaches it.
pub fn texture_drop_placed() {
    TEXTURE_DROP_PLACED.store(true, Relaxed);
}

/// The texture detail's line for the menu: empty when it takes effect.
pub fn texture_drop_status() -> String {
    if TEXTURE_DROP_PLACED.load(Relaxed) {
        String::new()
    } else {
        larp_core::i18n::text("status.texture_drop_inactive").to_owned()
    }
}

/// Whether the streamed textures' heaps may grow by `bytes`: the use, with
/// what those heaps grew by since the frame's look, stays at or under the
/// target. With no figures, they may.
pub(crate) fn may_grow(bytes: u64) -> bool {
    let (Some(f), at_look) = look() else { return true };
    let grown = crate::texheap::bytes().map_or(0, |[heaps, _]| heaps.saturating_sub(at_look));
    f.used + grown + bytes <= f.target()
}

/// Whether a copy of title memory of `bytes` may be made in the card's
/// memory instead of the PC's (`crate::shadow`): with it the use stays
/// under four fifths of the budget. Copies are made as the world loads,
/// before its textures and targets are on the card: the fifth is theirs.
/// With no figures, it may. What was allowed since the frame's look is
/// counted with the use: a load makes many copies between two looks.
pub(crate) fn may_place(bytes: u64) -> bool {
    let Some(f) = figures() else { return true };
    let may = f.used + PLACED_SINCE.load(Relaxed) + bytes <= f.budget / 10 * 8;
    if may {
        PLACED_SINCE.fetch_add(bytes, Relaxed);
    }
    may
}

/// Local build, the VRAM part of PR #3320 (`LARP_LOW_VRAM_TRIM=1`, off by
/// default): on a card under [`SHARE_UNDER`] ([`share_pool`]) the card-side
/// shadow copies are capped at 512 MiB (1 GiB otherwise) and the mapped
/// windows at 1.5 GiB (4 GiB), and an empty 128 MiB buffer heap is given
/// back when the card is short of room instead of kept as a spare.
pub(crate) fn low_vram_trim() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = larp_core::switch::on("LARP_LOW_VRAM_TRIM");
        if on {
            tracing::info!("cardmem: low-VRAM trim on (LARP_LOW_VRAM_TRIM): smaller card shadow caps, spare heaps given back under pressure");
        }
        on
    })
}

/// Read-only headroom check against the 80% card budget without mutating `PLACED_SINCE`.
pub(crate) fn has_card_headroom(bytes: u64) -> bool {
    let Some(f) = figures() else { return true };
    f.used + PLACED_SINCE.load(Relaxed) + bytes <= f.budget / 10 * 8
}

/// Whether the host copies of the title's alias pool share memory as the
/// title's resources share pages (`crate::poolheap`): on a card whose
/// budget is under [`SHARE_UNDER`]. Sharing saves memory and nothing else,
/// so a card with room keeps a host copy of its own for each resource.
/// `LARP_ALIAS_SHARE=1` or `0` says it for the run, whatever the card.
pub(crate) fn share_pool() -> bool {
    static ASKED: std::sync::LazyLock<Option<bool>> =
        std::sync::LazyLock::new(|| match std::env::var("LARP_ALIAS_SHARE").as_deref() {
            Ok("1") => Some(true),
            Ok("0") => Some(false),
            _ => None,
        });
    // By the first figures there are, and then for the run: the budget
    // moves while the title runs, and a pool laid out is not taken apart.
    static BY_BUDGET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    ASKED.unwrap_or_else(|| match BY_BUDGET.get() {
        Some(&share) => share,
        None => figures().is_some_and(|f| *BY_BUDGET.get_or_init(|| f.budget < SHARE_UNDER)),
    })
}

/// The budget under which the alias pool's host copies share memory
/// ([`share_pool`]): as a Series S, with a host copy each, the layer held
/// 9.4 to 9.7 GB on the card. (The system's budget is under the card's
/// size: a card of 10 GB has about 9.)
const SHARE_UNDER: u64 = 10 << 30;

/// The bytes [`may_place`] allowed since the last look at the system.
static PLACED_SINCE: AtomicU64 = AtomicU64::new(0);

// What was given up and what went past the target, since the last line.
const LOOKS: usize = 0;
const LOOKS_OVER: usize = 1;
/// Kept textures dropped for the target, and their bytes.
pub(crate) const KEPT_DROPPED: usize = 2;
pub(crate) const KEPT_DROPPED_BYTES: usize = 3;
/// Textures placed in a heap made past the target (no room in the heaps
/// there were), and textures larger than a heap, given one of their own.
pub(crate) const PAST_TARGET: usize = 4;
pub(crate) const OWN_HEAP: usize = 5;
/// Streamed textures placed; those of them placed on 4 KiB, and the bytes
/// that took less than the default alignment would have
/// (`crate::texheap`).
pub(crate) const PLACED: usize = 6;
pub(crate) const PLACED_SMALL: usize = 7;
pub(crate) const PLACED_SMALL_SAVED: usize = 8;
const COUNTS: usize = 9;

static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

/// Counts `n` of `what` (one of the constants above).
pub(crate) fn add(what: usize, n: u64) {
    COUNT[what].fetch_add(n, Relaxed);
}

/// The budget's part of the account's line (`crate::hostmem` `line`), with
/// `kept` bytes of kept textures and the account `a`; the counts are since
/// the last call.
pub(crate) fn line(a: &crate::hostmem::Account, kept: u64) -> String {
    let c: [u64; COUNTS] = std::array::from_fn(|i| COUNT[i].swap(0, Relaxed));
    let mb = |b: u64| b >> 20;
    let Some(f) = figures() else {
        return "; the card's budget: the system reports no figures, so nothing is bounded".to_owned();
    };
    let mut by = [0u64; CLASSES.len()];
    for (pool, bytes) in a.largest(crate::hostmem::Place::Card) {
        by[class(pool) as usize] += bytes;
    }
    // The kept textures are the streamed pool's cache; the heaps' free
    // space is nobody's.
    let kept = kept.min(by[Class::TitleDemand as usize]);
    by[Class::TitleDemand as usize] -= kept;
    by[Class::Cache as usize] += kept + a.free[crate::hostmem::Place::Card as usize];
    let named: u64 = by.iter().sum();
    by[Class::Required as usize] += f.used.saturating_sub(named);
    let classes = CLASSES.iter().map(|&(class, name)| format!("{name} {}", mb(by[class as usize]))).collect::<Vec<_>>().join(", ");
    let heaps = crate::texheap::blocks().map_or(String::new(), |[blocks, pooled, all]| {
        format!(
            "; the streamed textures' heaps: {blocks} blocks ({} MB pooled), {} MB in heaps of one texture",
            mb(pooled),
            mb(all.saturating_sub(pooled))
        )
    });
    format!(
        "; the card's budget: target {} of a budget of {}{}, the use {} it by {}; by class: {classes} (what no pool names \
         is with the required){heaps}; since the last line: {} of {} looks over the target, {} kept textures dropped for \
         it ({} MB), {} textures placed in a heap made past it, {} given a heap of their own; of {} streamed textures \
         placed {} on 4 KiB, {} MB less than at 64 KiB",
        mb(f.target()),
        mb(f.budget),
        if f.budget < f.system { " (--card-budget)" } else { "" },
        if f.used > f.target() { "over" } else { "under" },
        mb(f.used.abs_diff(f.target())),
        c[LOOKS_OVER],
        c[LOOKS],
        c[KEPT_DROPPED],
        mb(c[KEPT_DROPPED_BYTES]),
        c[PAST_TARGET],
        c[OWN_HEAP],
        c[PLACED],
        c[PLACED_SMALL],
        mb(c[PLACED_SMALL_SAVED]),
    )
}

#[cfg(test)]
mod auto_drop_tests {
    use super::{AUTO_DROP_AFTER, AUTO_RAISE_AFTER, Act, AutoDrop, PROBATION, RETRY_FIRST_MS, RETRY_MOST_MS};

    const BUDGET: u64 = 6000;
    const TARGET: u64 = 5600;
    const OVER: u64 = 6200;
    const BAND: u64 = 5800;
    const UNDER: u64 = 5000;

    /// `n` looks at `used`, a millisecond apart from `*now`: the acts that
    /// were not [`Act::Nothing`].
    fn looks(d: &mut AutoDrop, used: u64, n: u64, now: &mut u64) -> Vec<Act> {
        let mut acts = Vec::new();
        for _ in 0..n {
            *now += 1;
            let act = d.look(used, BUDGET, TARGET, *now);
            if act != Act::Nothing {
                acts.push(act);
            }
        }
        acts
    }

    #[test]
    fn past_the_budget_reclaims_first_then_takes_a_level() {
        let mut d = AutoDrop::new(2, true);
        let mut now = 0;
        assert_eq!(looks(&mut d, OVER, AUTO_DROP_AFTER - 1, &mut now), vec![]);
        assert_eq!(looks(&mut d, OVER, 1, &mut now), vec![Act::Reclaim]);
        assert_eq!(looks(&mut d, OVER, AUTO_DROP_AFTER, &mut now), vec![Act::Drop { levels: 1, quick: false }]);
        // Each takes its reclaim first, and the drop stops at the most.
        let acts = looks(&mut d, OVER, 10 * AUTO_DROP_AFTER, &mut now);
        assert_eq!(acts[..2], [Act::Reclaim, Act::Drop { levels: 2, quick: false }]);
        assert!(acts[2..].iter().all(|a| *a == Act::Reclaim), "{acts:?}");
        assert_eq!(d.levels, 2);
    }

    #[test]
    fn without_recover_it_is_as_before() {
        let mut d = AutoDrop::new(2, false);
        let mut now = 0;
        assert_eq!(looks(&mut d, OVER, AUTO_DROP_AFTER, &mut now), vec![Act::Drop { levels: 1, quick: false }]);
        // A look in the band starts the count under the target anew, and
        // nothing is tried back however long it waits.
        assert_eq!(looks(&mut d, UNDER, AUTO_RAISE_AFTER - 1, &mut now), vec![]);
        assert_eq!(looks(&mut d, BAND, 1, &mut now), vec![]);
        assert_eq!(looks(&mut d, UNDER, AUTO_RAISE_AFTER - 1, &mut now), vec![]);
        now += 10 * RETRY_MOST_MS;
        assert_eq!(looks(&mut d, BAND, 10, &mut now), vec![]);
        assert_eq!(looks(&mut d, UNDER, AUTO_RAISE_AFTER - 1, &mut now), vec![]);
        assert_eq!(looks(&mut d, UNDER, 1, &mut now), vec![Act::Raise { levels: 0, comfortably: true, wait_ms: RETRY_FIRST_MS }]);
    }

    #[test]
    fn the_band_neither_counts_nor_starts_the_count_anew() {
        let mut d = AutoDrop::new(2, true);
        let mut now = 0;
        looks(&mut d, OVER, 2 * AUTO_DROP_AFTER, &mut now);
        assert_eq!(d.levels, 1);
        assert_eq!(looks(&mut d, UNDER, AUTO_RAISE_AFTER / 2, &mut now), vec![]);
        assert_eq!(looks(&mut d, BAND, AUTO_RAISE_AFTER, &mut now), vec![]);
        let acts = looks(&mut d, UNDER, AUTO_RAISE_AFTER / 2, &mut now);
        assert!(matches!(acts[..], [Act::Raise { levels: 0, comfortably: true, .. }]), "{acts:?}");
    }

    #[test]
    fn a_level_is_tried_back_after_the_wait_and_the_wait_doubles_when_it_fails() {
        let mut d = AutoDrop::new(2, true);
        let mut now = 0;
        looks(&mut d, OVER, 2 * AUTO_DROP_AFTER, &mut now);
        assert_eq!(d.levels, 1);
        // In the band: nothing until the wait has passed.
        assert_eq!(looks(&mut d, BAND, 100, &mut now), vec![]);
        now += RETRY_FIRST_MS;
        assert_eq!(looks(&mut d, BAND, 1, &mut now), vec![Act::Raise { levels: 0, comfortably: false, wait_ms: RETRY_FIRST_MS }]);
        // Past the budget a while later (out of probation): reclaim, then
        // the level again, and the next try waits twice as long.
        looks(&mut d, BAND, PROBATION, &mut now);
        let acts = looks(&mut d, OVER, 2 * AUTO_DROP_AFTER, &mut now);
        assert_eq!(acts, vec![Act::Reclaim, Act::Drop { levels: 1, quick: false }]);
        now += RETRY_FIRST_MS;
        assert_eq!(looks(&mut d, BAND, 10, &mut now), vec![]);
        now += RETRY_FIRST_MS;
        assert_eq!(looks(&mut d, BAND, 1, &mut now), vec![Act::Raise { levels: 0, comfortably: false, wait_ms: 2 * RETRY_FIRST_MS }]);
    }

    #[test]
    fn past_the_budget_in_probation_takes_the_level_back_at_once_and_doubles_the_wait() {
        let mut d = AutoDrop::new(2, true);
        let mut now = 0;
        looks(&mut d, OVER, 2 * AUTO_DROP_AFTER, &mut now);
        now += RETRY_FIRST_MS;
        looks(&mut d, BAND, 1, &mut now);
        assert_eq!(d.levels, 0);
        assert_eq!(looks(&mut d, BAND, PROBATION / 2, &mut now), vec![]);
        assert_eq!(looks(&mut d, OVER, 1, &mut now), vec![Act::Drop { levels: 1, quick: true }]);
        // The wait doubles each time, to its most.
        for _ in 0..10 {
            now += RETRY_MOST_MS;
            looks(&mut d, BAND, 1, &mut now);
            looks(&mut d, OVER, 1, &mut now);
        }
        assert_eq!(d.levels, 1);
        now += RETRY_MOST_MS;
        assert_eq!(looks(&mut d, BAND, 1, &mut now), vec![Act::Raise { levels: 0, comfortably: false, wait_ms: RETRY_MOST_MS }]);
    }

    #[test]
    fn hovering_about_the_budget_still_adds_up_to_a_drop() {
        let mut d = AutoDrop::new(2, true);
        let mut now = 0;
        let mut acts = Vec::new();
        for _ in 0..4 * AUTO_DROP_AFTER {
            acts.extend(looks(&mut d, OVER, 2, &mut now));
            acts.extend(looks(&mut d, BAND, 1, &mut now));
        }
        assert!(acts.contains(&Act::Reclaim), "{acts:?}");
        assert!(acts.contains(&Act::Drop { levels: 1, quick: false }), "{acts:?}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    #[test]
    fn a_look_is_read_with_its_own_room() {
        let word = AtomicU64::new(NO_FIGURES as u64);
        assert_eq!(read_room(&word), (0, None));
        publish_room(&word, Some(300 << 20));
        assert_eq!(read_room(&word), (1, Some(300 << 20)));
        // Rounded down to the pager's 64 KiB, never up past what was seen.
        publish_room(&word, Some((1 << 20) + 1));
        assert_eq!(read_room(&word), (2, Some(1 << 20)));
        publish_room(&word, None);
        assert_eq!(read_room(&word), (3, None));
        // More room than the word holds: the most it holds, still a room.
        publish_room(&word, Some(u64::MAX));
        assert_eq!(read_room(&word), (4, Some(u64::from(NO_FIGURES - 1) * ROOM_UNIT)));
        // The count wraps at 32 bits.
        word.store((0xFFFF_FFFF << 32) | u64::from(NO_FIGURES), Relaxed);
        publish_room(&word, Some(ROOM_UNIT));
        assert_eq!(read_room(&word), (0, Some(ROOM_UNIT)));
    }

    /// The room of the look with `count`, for the race test: a function of
    /// the count, so a read that pairs one look's count with another's room
    /// shows.
    fn room_of(count: u64) -> u64 {
        (count % 4093 + 1) * ROOM_UNIT
    }

    /// Review on #2203: a reader must never take one look's count with
    /// another look's room. A writer publishes looks whose room is a
    /// function of their count while readers on other threads check every
    /// read against it; one word leaves no state between a look's room and
    /// its count for a reader to fall into.
    #[test]
    fn a_reader_never_pairs_one_looks_count_with_anothers_room() {
        static WORD: AtomicU64 = AtomicU64::new(NO_FIGURES as u64);
        static DONE: AtomicBool = AtomicBool::new(false);
        let readers: Vec<_> = (0..3)
            .map(|_| {
                std::thread::spawn(|| {
                    let (mut reads, mut last) = (0u64, 0u64);
                    loop {
                        let (count, room) = read_room(&WORD);
                        if count == 0 {
                            assert_eq!(room, None, "before the first look");
                        } else {
                            assert_eq!(room, Some(room_of(count)), "look {count} read with another look's room");
                        }
                        assert!(count >= last, "a look read before one already read");
                        last = count;
                        reads += 1;
                        // Checked after a read: a reader scheduled only once the
                        // writer is done (a loaded machine) still reads once.
                        if DONE.load(Relaxed) {
                            break;
                        }
                    }
                    reads
                })
            })
            .collect();
        for count in 1..=200_000 {
            publish_room(&WORD, Some(room_of(count)));
        }
        DONE.store(true, Relaxed);
        let reads: u64 = readers.into_iter().map(|r| r.join().expect("a reader held")).sum();
        assert!(reads > 0);
        assert_eq!(read_room(&WORD), (200_000, Some(room_of(200_000))));
    }
}
