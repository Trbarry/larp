//! Where the title's frame stands in the layer, with the card's time
//! summed (`LARP_CARD_TIMES`; nothing otherwise): what the frame line
//! cannot say when no thread and not the card is at its limit.
//!
//! The title's frame is a chain of its own threads:
//! its update thread
//! waits for its render thread, which waits for its submit thread's
//! present and for the card's fence to reach the frame before's value,
//! while the submit thread runs the calls it is posted and waits for the
//! flip event before each present. The layer answers three of those: how
//! long each call of the title's takes ([`call`]), how long the wait for a
//! frame event sleeps ([`slept`]), and how long after the title's signal
//! of a fence the fence has its value ([`signalled`], [`reached`]), which
//! is what the render thread reads from the fence's memory.
//!
//! The title's own waits are semaphores between its threads, and polls
//! with `Sleep`: a spin with `Sleep(0)` on the fence's memory where its
//! render thread ends a frame, and `Sleep(1)` loops where a pool has run
//! out (its transient pages, its command lists, its job slots). A
//! `Sleep(0)` poll no yield answers parks in the layer after a few dozen
//! yields ([`Spin0`]): the fence lands milliseconds later, from the
//! relay thread, and the spinning thread's core is better given to the
//! threads still recording through the wait.
//! The `Sleep` calls are counted by the place in the
//! title that made them ([`title_sleep`]), with the time of the loop
//! around each: how long the render thread stands at the fence, and
//! whether a pool runs out in a frame at all.
//!
//! When in the frame its threads work is told by what they call: the draws
//! they record and the submissions they make, by the millisecond since the
//! present before ([`happened`]). A stretch of the frame with neither is
//! one in which the title records nothing and submits nothing. What its
//! threads do otherwise is theirs, and is in the sampled profile's shares
//! of a processor by thread.

use std::cell::Cell;
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// A call of the title's into the layer that its frame's threads make.
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum Call {
    /// `ExecuteCommandLists` of a queue.
    Execute,
    /// A queue's `Signal` of a fence.
    Signal,
    /// A queue's `Wait` for a fence.
    Wait,
    /// The present.
    Present,
    /// A wait for a frame event that may not block for a whole interval
    /// (the poll of the origin event that takes the frame's token).
    EventPoll,
    /// A wait for a frame event that blocks (the flip event before each
    /// present).
    EventWait,
}

const CALLS: usize = 6;
const NAMES: [&str; CALLS] = [
    "ExecuteCommandLists",
    "a queue's Signal",
    "a queue's Wait",
    "the present",
    "polls of a frame event",
    "blocking waits for a frame event",
];

/// Something the title's threads do in a frame, placed in the frame by
/// when it happens ([`happened`]).
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum Then {
    /// A draw or dispatch recorded.
    Draw,
    /// An `ExecuteCommandLists` begun.
    Execute,
}

/// The milliseconds after a present that have a count of their own; what
/// happens later is counted in the last.
const SLICES: usize = 48;

/// Per [`Then`] and per millisecond since the present before: how many
/// since the last report.
static AFTER_PRESENT: [[AtomicU64; SLICES]; 2] = [const { [const { AtomicU64::new(0) }; SLICES] }; 2];

/// When the title's last present began, in [`now`]'s nanoseconds.
static PRESENT_AT: AtomicU64 = AtomicU64::new(0);

/// Nanoseconds since the first look at the clock here.
fn now() -> u64 {
    static FIRST: OnceLock<Instant> = OnceLock::new();
    FIRST.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

/// `what` happens now.
pub(crate) fn happened(what: Then) {
    if !crate::cardzones::times() {
        return;
    }
    let ms = now().saturating_sub(PRESENT_AT.load(Relaxed)) / 1_000_000;
    AFTER_PRESENT[what as usize][(ms as usize).min(SLICES - 1)].fetch_add(1, Relaxed);
}

/// Per [`Call`] since the last report: calls, their microseconds, the
/// longest one's.
static IN: [[AtomicU64; 3]; CALLS] = [const { [const { AtomicU64::new(0) }; 3] }; CALLS];

/// Since the last report: waits for a frame event that slept, and their
/// microseconds asleep.
static SLEPT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

thread_local! {
    /// Whether this thread is inside a call counted here: a call of the
    /// title's that another one makes (the extended form of one) counts
    /// once.
    static INSIDE: Cell<bool> = const { Cell::new(false) };
}

/// A call being timed ([`call`]).
pub(crate) struct Timed(Option<(Call, Instant)>);

/// The title made the call `what` on this thread: timed until what this
/// returns is dropped.
pub(crate) fn call(what: Call) -> Timed {
    if !crate::cardzones::times() || INSIDE.replace(true) {
        return Timed(None);
    }
    match what {
        Call::Present => PRESENT_AT.store(now(), Relaxed),
        Call::Execute => happened(Then::Execute),
        _ => {}
    }
    Timed(Some((what, Instant::now())))
}

impl Drop for Timed {
    fn drop(&mut self) {
        let Some((what, since)) = self.0 else { return };
        INSIDE.set(false);
        let us = since.elapsed().as_micros() as u64;
        let sum = &IN[what as usize];
        sum[0].fetch_add(1, Relaxed);
        sum[1].fetch_add(us, Relaxed);
        sum[2].fetch_max(us, Relaxed);
    }
}

/// A wait for a frame event slept `us` microseconds.
pub(crate) fn slept(us: u64) {
    if us > 0 && crate::cardzones::times() {
        SLEPT[0].fetch_add(1, Relaxed);
        SLEPT[1].fetch_add(us, Relaxed);
    }
}

/// The title's signals of fences that have not reached their value, and
/// per fence (its address) since the last report: signals that reached
/// theirs, the microseconds from the signal's call to the value, the
/// longest.
struct Fences {
    pending: Vec<(usize, u64, Instant)>,
    sums: Vec<(usize, [u64; 3])>,
}

static FENCES: Mutex<Fences> = Mutex::new(Fences { pending: Vec::new(), sums: Vec::new() });

/// Signals kept at most: a fence that never takes a value signalled (one
/// released, or moved only by a list's write into its memory) is dropped
/// from the pending ones here.
const PENDING_MOST: usize = 4096;

/// The title called a queue's `Signal` of `fence` to `value`.
pub(crate) fn signalled(fence: usize, value: u64) {
    if !crate::cardzones::times() {
        return;
    }
    let mut fences = FENCES.lock().unwrap_or_else(|e| e.into_inner());
    if fences.pending.len() >= PENDING_MOST {
        fences.pending.clear();
    }
    fences.pending.push((fence, value, Instant::now()));
}

/// `fence` has taken `value`: the title's signals of it up to there have
/// what they asked for.
pub(crate) fn reached(fence: usize, value: u64) {
    if !crate::cardzones::times() {
        return;
    }
    let mut fences = FENCES.lock().unwrap_or_else(|e| e.into_inner());
    let Fences { pending, sums } = &mut *fences;
    pending.retain(|&(f, v, since)| {
        if f != fence || v > value {
            return true;
        }
        let us = since.elapsed().as_micros() as u64;
        let at = sums.iter().position(|s| s.0 == fence).unwrap_or_else(|| {
            sums.push((fence, [0; 3]));
            sums.len() - 1
        });
        let sum = &mut sums[at].1;
        (sum[0], sum[1], sum[2]) = (sum[0] + 1, sum[1] + us, sum[2].max(us));
        false
    });
}

/// The places in the title that call `Sleep`, at most, and one more that
/// sums the calls of any further place (its `at` stays 0).
const PLACES: usize = 256;

/// A place in the title that calls `Sleep` (its offset in the title's
/// image plus one; 0: none yet), and since the last report: its calls,
/// their nanoseconds asleep, the nanoseconds between one call's return
/// and the next from the same place where that was a loop ([`LOOP_GAP`]),
/// and the most milliseconds it asked for.
struct Place {
    at: AtomicUsize,
    sums: [AtomicU64; 4],
}

static SLEEPS: [Place; PLACES + 1] =
    [const { Place { at: AtomicUsize::new(0), sums: [const { AtomicU64::new(0) }; 4] } }; PLACES + 1];

/// The sums of the place `key`, which takes a free one the first time.
fn place(key: usize) -> &'static [AtomicU64; 4] {
    for place in &SLEEPS[..PLACES] {
        let at = match place.at.load(Relaxed) {
            0 => place.at.compare_exchange(0, key, Relaxed, Relaxed).err().unwrap_or(key),
            at => at,
        };
        if at == key {
            return &place.sums;
        }
    }
    &SLEEPS[PLACES].sums
}

/// Two `Sleep` calls from one place on one thread are passes of one loop
/// when the second comes this soon after the first returned: the title's
/// polls test a word and sleep again.
const LOOP_GAP: Duration = Duration::from_micros(100);

thread_local! {
    /// This thread's last `Sleep` counted: the place, and when it returned.
    static LAST_SLEEP: Cell<Option<(usize, Instant)>> = const { Cell::new(None) };
}

/// How many `Sleep(0)`s of one poll a thread makes before the poll parks
/// (see [`Spin0`]).
const SPIN0_FREE: u32 = 32;

/// The gap between a `Sleep(0)`'s return and this thread's next `Sleep(0)`
/// at which the thread did work between the two, so they are not one poll:
/// a poll tests a word and sleeps again, inside a microsecond.
const WORK_GAP: Duration = Duration::from_micros(10);

/// One thread's run of `Sleep(0)` polls: its consecutive calls with no
/// work between returns and recalls, and when the last returned.
///
/// A poll that is not met within [`SPIN0_FREE`] yields parks for 1 ms
/// instead: the fence it waits for lands from [`crate::host`]'s relay
/// thread, on the card's completion, milliseconds later, so a yield loop
/// only burns the logical core it runs on (and the physical core's other
/// half, where recording threads work) until the value is there. Thirty-two
/// yields are a few tens of microseconds — the poll answers a value that
/// lands that soon as it did — and a park is answered within a timer tick
/// of the value landing, as a `Sleep(1)` poll of the title's pools already
/// is. Work between yields resets the run, so a thread that yields to do
/// a piece of work is never parked for its next piece.
#[derive(Clone, Copy)]
struct Spin0 {
    streak: u32,
    returned: Option<Instant>,
}

impl Spin0 {
    /// Whether the `Sleep(0)` entered at `entry` parks.
    fn park(&mut self, entry: Instant) -> bool {
        let worked = self.returned.map_or(true, |returned| {
            entry.saturating_duration_since(returned) >= WORK_GAP
        });
        if worked {
            self.streak = 0;
        }
        self.streak += 1;
        self.streak > SPIN0_FREE
    }
}

thread_local! {
    /// This thread's run of `Sleep(0)` polls ([`Spin0`]).
    static SPIN0: Cell<Spin0> = const { Cell::new(Spin0 { streak: 0, returned: None }) };
}

/// How long a parked `Sleep(0)` poll waits (`LARP_SPIN0_PARK_US`, 250
/// unless given; `0`: a `Sleep(1)`, as before). Rust's sleep waits on a
/// high-resolution waitable timer, so a quarter millisecond is kept to: the
/// logical core is given up as with `Sleep(1)`, and the poll looks again
/// four to eight times sooner.
fn park_for() -> Option<Duration> {
    static PARK: std::sync::OnceLock<Option<Duration>> = std::sync::OnceLock::new();
    *PARK.get_or_init(|| {
        let us = std::env::var("LARP_SPIN0_PARK_US").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(250);
        let park = (us > 0).then(|| Duration::from_micros(us.min(1_000)));
        tracing::info!(us = park.map_or(0, |d| d.as_micros() as u64), "title Sleep(0) polls park for");
        park
    })
}

/// The title's `Sleep` calls of at least this many milliseconds are noted
/// while under way ([`sleeping_long`]), in every build: a hitch of a frame
/// says them (`crate::stall`, `LARP_HITCH_MS`). They are rare (a thread
/// that sleeps a second at a time), so the lock costs nothing.
const LONG_SLEEP_MS: u32 = 50;

/// The title's long `Sleep` calls under way: a number of their own, the
/// thread, the place, the milliseconds asked, since when.
static LONG_SLEEPS: Mutex<Vec<(u64, u32, usize, u32, Instant)>> = Mutex::new(Vec::new());

/// A long `Sleep` of the title's under way, noted in [`LONG_SLEEPS`] until
/// dropped.
struct LongSleep(u64);

impl LongSleep {
    fn begin(at: usize, ms: u32) -> LongSleep {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let n = NEXT.fetch_add(1, Relaxed);
        // SAFETY: a plain query.
        let thread = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
        LONG_SLEEPS.lock().unwrap_or_else(|e| e.into_inner()).push((n, thread, at, ms, Instant::now()));
        LongSleep(n)
    }
}

impl Drop for LongSleep {
    fn drop(&mut self) {
        LONG_SLEEPS.lock().unwrap_or_else(|e| e.into_inner()).retain(|s| s.0 != self.0);
    }
}

/// The title's `Sleep` calls of [`LONG_SLEEP_MS`] or more under way, said:
/// thread, place in the title's image, asked, slept so far.
pub(crate) fn sleeping_long() -> Vec<String> {
    LONG_SLEEPS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|&(_, thread, at, ms, since)| {
            format!("thread {thread} at +{at:#x} Sleep({ms}) for {} ms so far", since.elapsed().as_millis())
        })
        .collect()
}

/// The title called `Sleep(ms)` from `at` (the return address's offset in
/// its image; 0: from below it), and `sleep` makes the call for the
/// milliseconds asked for. A `Sleep(0)` poll that no yield answers parks
/// instead after [`SPIN0_FREE`] yields ([`Spin0`]); every other call is
/// made as asked.
pub fn title_sleep(at: usize, ms: u32, sleep: impl FnOnce(u32)) {
    let asked = if ms == 0 {
        let entry = Instant::now();
        let park = SPIN0.with(|cell| {
            let mut spin = cell.get();
            let park = spin.park(entry);
            cell.set(spin);
            park
        });
        if park { 1 } else { 0 }
    } else {
        ms
    };
    // A park is a short high-resolution wait, not `Sleep(1)`: with the timer
    // at 1 ms that slept 1-2 ms, past the fence it waits for, on every poll
    // of the title's that is not met in its first yields (job workers too).
    let park = ms == 0 && asked == 1;
    let sleep = |asked: u32| match park_for() {
        Some(d) if park => std::thread::sleep(d),
        _ if asked >= LONG_SLEEP_MS => {
            let _long = LongSleep::begin(at, asked);
            sleep(asked)
        }
        _ => sleep(asked),
    };
    let noted = |returned: Instant| {
        if ms == 0 {
            SPIN0.with(|cell| {
                let mut spin = cell.get();
                spin.returned = Some(returned);
                cell.set(spin);
            });
        }
    };
    if !crate::cardzones::times() {
        sleep(asked);
        noted(Instant::now());
        return;
    }
    let key = at + 1;
    let sums = place(key);
    let began = Instant::now();
    if let Some((last, returned)) = LAST_SLEEP.get()
        && last == key
    {
        let gap = began.duration_since(returned);
        if gap < LOOP_GAP {
            sums[2].fetch_add(gap.as_nanos() as u64, Relaxed);
        }
    }
    sleep(asked);
    let returned = Instant::now();
    noted(returned);
    sums[0].fetch_add(1, Relaxed);
    sums[1].fetch_add(returned.duration_since(began).as_nanos() as u64, Relaxed);
    sums[3].fetch_max(u64::from(ms), Relaxed);
    LAST_SLEEP.set(Some((key, returned)));
}

/// The report's line for the title's `Sleep` calls.
fn sleeps(frames: f64) {
    let mut places: Vec<(usize, [u64; 4])> = SLEEPS
        .iter()
        .filter_map(|p| {
            let sums = p.sums.each_ref().map(|c| c.swap(0, Relaxed));
            (sums[0] > 0).then(|| (p.at.load(Relaxed), sums))
        })
        .collect();
    if places.is_empty() {
        return;
    }
    places.sort_by_key(|p| std::cmp::Reverse(p.1[1] + p.1[2]));
    let ms = |ns: u64| ns as f64 / 1e6 / frames;
    let all: u64 = places.iter().map(|p| p.1[1] + p.1[2]).sum();
    let named: Vec<String> = places
        .iter()
        .take(12)
        .map(|&(at, [calls, asleep, between, most])| {
            let place = match at {
                0 => "further places".to_owned(),
                1 => "below the title's image".to_owned(),
                at => format!("+{:#x}", at - 1),
            };
            format!(
                "{place} Sleep({most}) {:.1} calls, {:.3} ms asleep, {:.3} ms between the calls of a loop",
                calls as f64 / frames,
                ms(asleep),
                ms(between)
            )
        })
        .collect();
    tracing::info!(
        "the title's own Sleep calls (LARP_CARD_TIMES), per frame over {frames:.0} frames, by the place in the title's image that called (the return address; the heaviest of {} places, {:.2} ms in all of them, threads added up): {}",
        places.len(),
        ms(all),
        named.join("; "),
    );
}

/// Behind the report of the card's time: the sums here since the last
/// report, `frames` being the frames of that time.
pub(crate) fn report(frames: f64) {
    sleeps(frames);
    // A frame's count in each millisecond, as far as the last that has one.
    let by_ms = |what: Then, decimals: usize| {
        let mut counts: Vec<u64> = AFTER_PRESENT[what as usize].iter().map(|c| c.swap(0, Relaxed)).collect();
        counts.truncate(counts.iter().rposition(|&n| n > 0).map_or(0, |last| last + 1));
        counts.iter().map(|&n| format!("{:.decimals$}", n as f64 / frames)).collect::<Vec<_>>().join(" ")
    };
    let (draws, executes) = (by_ms(Then::Draw, 0), by_ms(Then::Execute, 1));
    if !draws.is_empty() {
        tracing::info!(
            "the title's frame by the millisecond after its present (LARP_CARD_TIMES), per frame over {frames:.0} frames, \
             from the first millisecond on (the {SLICES}th has all that came later): draws and dispatches recorded: {draws}; \
             ExecuteCommandLists begun: {executes}",
        );
    }
    let calls: Vec<String> = IN
        .iter()
        .zip(NAMES)
        .filter_map(|(sum, name)| {
            let [n, us, longest] = sum.each_ref().map(|c| c.swap(0, Relaxed));
            (n > 0).then(|| {
                format!("{name} {:.2} ({:.1}, {:.2})", us as f64 / 1e3 / frames, n as f64 / frames, longest as f64 / 1e3)
            })
        })
        .collect();
    let [slept, slept_us] = SLEPT.each_ref().map(|c| c.swap(0, Relaxed));
    let mut sums = std::mem::take(&mut FENCES.lock().unwrap_or_else(|e| e.into_inner()).sums);
    sums.sort_by_key(|s| std::cmp::Reverse(s.1[0]));
    let fences: Vec<String> = sums
        .iter()
        .map(|&(fence, [n, us, longest])| {
            format!(
                "{fence:#x} {:.1} a frame, {:.2} ms on average, {:.2} at most",
                n as f64 / frames,
                us as f64 / 1e3 / n.max(1) as f64,
                longest as f64 / 1e3
            )
        })
        .collect();
    if calls.is_empty() && fences.is_empty() {
        return;
    }
    tracing::info!(
        "the title's frame in the layer (LARP_CARD_TIMES), per frame over {frames:.0} frames: its calls as ms inside (calls a \
         frame, the longest in ms): {}; of the waits for a frame event {:.1} a frame slept, {:.2} ms; from the title's signal \
         of a fence to the fence's value: {}",
        calls.join("; "),
        slept as f64 / frames,
        slept_us as f64 / 1e3 / frames,
        if fences.is_empty() { "none signalled".to_owned() } else { fences.join("; ") },
    );
}

#[cfg(test)]
mod tests {
    use super::{SPIN0_FREE, Spin0, WORK_GAP};
    use std::time::{Duration, Instant};

    #[test]
    fn spin0_yields_first_then_parks_for_the_rest_of_a_poll() {
        let mut spin = Spin0 {
            streak: 0,
            returned: None,
        };
        let mut entry = Instant::now();
        for _ in 0..SPIN0_FREE {
            assert!(!spin.park(entry));
            spin.returned = Some(entry);
            entry += Duration::from_micros(1);
        }
        // The poll is still unmet: it parks, and keeps parking while it
        // recalls at once after each return.
        for _ in 0..4 {
            assert!(spin.park(entry));
            spin.returned = Some(entry);
            entry += Duration::from_micros(1);
        }
    }

    #[test]
    fn spin0_starts_over_after_work_between_yields() {
        let mut spin = Spin0 {
            streak: SPIN0_FREE,
            returned: None,
        };
        let returned = Instant::now();
        spin.returned = Some(returned);
        assert!(!spin.park(returned + WORK_GAP));
        assert_eq!(spin.streak, 1);
    }
}
