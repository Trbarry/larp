//! Measuring a change while the title runs: switches that flip back and
//! forth in one run, so that both sides are measured in the same scene.
//!
//! `LARP_AB=<seconds>,<FLAG>[,<FLAG>..]` (the names of on/off flags read
//! through [`crate::perf_flags::env_bool`] that can be flipped, see
//! [`FLIPPABLE`]). Every
//! `<seconds>` the next phase begins, at a present: flag number `n` is on in
//! the phases whose number has bit `n`, so all combinations follow one
//! another, over and over. Each phase's frame times are logged at its end
//! (the frames of its first second left out), with the draws a frame and
//! the process's CPU time a frame. A flag named here does not go by its own
//! variable any more.
//!
//! Why: two runs of a title on a PC differ by 30 % or more in what they
//! draw and where they stand, so a change that is worth a few percent
//! cannot be told from one run to the next. Phases a few seconds apart in
//! one scene can: `tools/ab.py` pairs each phase with the one next to it
//! that differs by one flag only, and gives the median gain with a sign
//! test and a 95 % interval.
//!
//! A flag flips at a present, while the title's other threads go on, so only
//! a flag whose every read is a free choice between two paths that are both
//! right can be named: [`FLIPPABLE`] lists them. `LARP_OPT_COPY_BATCH` is
//! read twice in one submission (`pieces_send` is skipped at one read and
//! `small_and_heap_send` takes it over at the other), and
//! `LARP_OPT_LIST_REUSE` and `LARP_OPT_VIEW_MIRROR` keep what they decided
//! in a structure (`dirty`, `has_away`, `strides_held`): a flip between two
//! reads could skip or repeat an upload for a frame, so they are refused
//! until each is read once per operation.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// The flags that can be flipped while the title runs: `LARP_FAST_HEAP_TABLES`
/// only probes a cache (off, the probe is skipped), and each read of
/// `LARP_OPT_RELEASE_HELD` picks between two ways to release that are both
/// right at that moment (a recheck a caller left to the pass holding
/// `RELEASING` is honoured whatever the flag reads by then, so a flip cannot
/// lose it).
const FLIPPABLE: [&str; 2] = ["LARP_FAST_HEAP_TABLES", "LARP_OPT_RELEASE_HELD"];

struct Asked {
    seconds: f64,
    switches: Vec<String>,
}

/// Longest phase taken, in seconds: past it a run would never flip.
const SECONDS_MOST: f64 = 3600.0;

fn parse(text: &str) -> Option<Asked> {
    let mut parts = text.split(',').map(str::trim);
    // `inf` and `NaN` parse as numbers; a finite value is needed, or the phase
    // number would stay 0 and nothing would ever flip.
    let seconds = parts
        .next()?
        .parse::<f64>()
        .ok()
        .filter(|s| s.is_finite() && *s > 1.0 && *s <= SECONDS_MOST)?;
    let switches: Vec<String> = parts
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();
    // A name twice would be one bit read by `pick` (the first) and one never
    // read, so the phases would repeat for nothing: refused.
    let distinct = switches
        .iter()
        .enumerate()
        .all(|(at, s)| !switches[..at].contains(s));
    (!switches.is_empty() && distinct && switches.iter().all(|s| FLIPPABLE.contains(&s.as_str())))
        .then_some(Asked { seconds, switches })
}

fn asked() -> Option<&'static Asked> {
    #[cfg(test)]
    ASKS.with(|n| n.set(n.get() + 1));
    static ASKED: OnceLock<Option<Asked>> = OnceLock::new();
    ASKED
        .get_or_init(|| {
            let text = std::env::var("LARP_AB").ok()?;
            let asked = parse(&text);
            if asked.is_none() {
                tracing::warn!(
                    "LARP_AB={text:?} ignored: it is <seconds above 1, up to 3600>,<flag>[,<flag>] with flags among {FLIPPABLE:?}, each named once"
                );
            }
            asked
        })
        .as_ref()
}

#[cfg(test)]
thread_local! {
    /// How many times [`asked`] ran on this thread, for the tests.
    static ASKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Whether `LARP_AB` asked for phases: decided once by [`init`], before the
/// first present, so that a present with it unset costs one relaxed load.
static AB_ON: AtomicBool = AtomicBool::new(false);

/// Reads `LARP_AB` once, at startup before any present.
pub(crate) fn init() {
    AB_ON.store(asked().is_some(), Relaxed);
}

/// The switches that are on now, a bit each.
static BITS: AtomicU32 = AtomicU32::new(0);

/// Whether `switch` is on now, if it is one of those that flip.
pub(crate) fn pick(switch: &str) -> Option<bool> {
    let asked = asked()?;
    let bit = asked.switches.iter().position(|s| s == switch)?;
    Some(BITS.load(Relaxed) >> bit & 1 != 0)
}

/// What the run has seen of the phase under way.
struct Phase {
    started: std::time::Instant,
    number: u64,
    began: std::time::Instant,
    last: std::time::Instant,
    drawn: u64,
    frames: Vec<f32>,
    draws: u64,
    /// The process's CPU time (ms) and the time, when the first counted frame
    /// of the phase ended.
    cpu_from: Option<(f64, std::time::Instant)>,
}

/// The process's CPU time so far, user and kernel, all threads, in
/// milliseconds.
fn process_cpu_ms() -> f64 {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
    let zero = FILETIME {
        dwLowDateTime: 0,
        dwHighDateTime: 0,
    };
    let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
    // SAFETY: out parameters of a query on the current process.
    if unsafe {
        GetProcessTimes(
            GetCurrentProcess(),
            &mut created,
            &mut exited,
            &mut kernel,
            &mut user,
        )
    } == 0
    {
        return 0.0;
    }
    let ms = |t: FILETIME| {
        ((u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime)) as f64 / 1e4
    };
    ms(kernel) + ms(user)
}

#[cfg(test)]
thread_local! {
    /// How many times [`summary`] ran on this thread, for the tests.
    static SUMMARIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The frames' mean, median and ninth decile.
fn summary(frames: &mut [f32]) -> (f32, f32, f32) {
    #[cfg(test)]
    SUMMARIES.with(|n| n.set(n.get() + 1));
    if frames.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mean = frames.iter().sum::<f32>() / frames.len() as f32;
    frames.sort_by(f32::total_cmp);
    (
        mean,
        frames[frames.len() / 2],
        frames[frames.len() * 9 / 10],
    )
}

/// A phase that has just ended, as read at the present that ended it: all
/// the summing up (a sort of up to 3600 s of frames) is left to [`report`],
/// on another thread, so that it costs the present nothing and is not
/// counted in the phase's CPU time.
struct Ended {
    number: u64,
    was: u32,
    frames: Vec<f32>,
    draws: u64,
    /// The process's CPU time (ms) used from the end of the first counted
    /// frame to the end of the phase, and the time that took, if the phase
    /// counted more than one frame.
    cpu_used: Option<(f64, std::time::Duration)>,
    next_after: u64,
}

/// Counts the frame that ended at `now` in the phase under way and, when
/// the phase's time is over, begins the next and gives back the one that
/// ended. `cpu` (the process's CPU time) is read at the first counted frame
/// and, at the end of a phase, before anything else is done; the frames are
/// moved out, never sorted here.
fn step(
    p: &mut Phase,
    seconds: f64,
    switches: usize,
    now: std::time::Instant,
    drawn: u64,
    mut cpu: impl FnMut() -> f64,
    next_after: impl FnOnce() -> u64,
) -> Option<Ended> {
    if (now - p.began).as_secs_f64() > 1.0 {
        p.frames.push((now - p.last).as_secs_f32() * 1000.0);
        p.draws += drawn.saturating_sub(p.drawn);
        if p.cpu_from.is_none() {
            p.cpu_from = Some((cpu(), now));
        }
    }
    (p.last, p.drawn) = (now, drawn);
    let number = ((now - p.started).as_secs_f64() / seconds) as u64;
    if number == p.number {
        return None;
    }
    // The CPU reading comes first, so nothing done at the boundary is in it.
    let cpu_used = match p.cpu_from {
        Some((from, at)) if p.frames.len() > 1 => Some((cpu() - from, now - at)),
        _ => None,
    };
    let bits = |number: u64| (number % (1 << switches)) as u32;
    let was = bits(p.number);
    BITS.store(bits(number), Relaxed);
    // A move: the next phase gets a vector as large, whose pages are only
    // touched as its frames come.
    let room = p.frames.len();
    let frames = std::mem::replace(&mut p.frames, Vec::with_capacity(room));
    let ended = Ended {
        number: p.number,
        was,
        frames,
        draws: p.draws,
        cpu_used,
        next_after: next_after(),
    };
    (p.number, p.began, p.draws, p.cpu_from) = (number, now, 0, None);
    Some(ended)
}

/// Sums up a phase that ended and logs it; off the present thread.
fn report(switches: &[String], mut e: Ended) {
    let (mean, median, most) = summary(&mut e.frames);
    // The CPU a frame (the frames counted after the first one) and as cores.
    let (cpu_frame, cores) = match e.cpu_used {
        Some((used, took)) => (
            used / (e.frames.len() - 1) as f64,
            used / (took.as_secs_f64() * 1000.0).max(1.0),
        ),
        None => (0.0, 0.0),
    };
    let on: Vec<&str> = switches
        .iter()
        .enumerate()
        .filter(|(n, _)| e.was >> n & 1 != 0)
        .map(|(_, s)| s.as_str())
        .collect();
    tracing::info!(
        "A/B test: phase {} bits {} on [{}]: {} frames, mean {mean:.1} ms, median {median:.1}, p90 {most:.1}, {:.0} draws a frame, cpu {cpu_frame:.1} ms a frame ({cores:.2} cores of the process); the next begins after frame {}",
        e.number,
        e.was,
        on.join(" "),
        e.frames.len(),
        e.draws as f64 / e.frames.len().max(1) as f64,
        e.next_after
    );
}

/// The thread that sums up the phases that end, started with the first
/// phase (whose first second is not counted), so no present waits for it.
fn reporter(asked: &'static Asked) -> &'static Option<std::sync::mpsc::Sender<Ended>> {
    static TO: OnceLock<Option<std::sync::mpsc::Sender<Ended>>> = OnceLock::new();
    TO.get_or_init(|| {
        let (to, from) = std::sync::mpsc::channel::<Ended>();
        std::thread::Builder::new()
            .name("larp-ab-report".into())
            .spawn(move || from.into_iter().for_each(|e| report(&asked.switches, e)))
            .ok()
            .map(|_| to)
    })
}

/// The title's present ends on this thread: counts the frame in the phase
/// under way, and begins the next phase when its time has come. Only a move
/// and a send are done here at a phase's end; the summing up is on
/// [`reporter`]'s thread. With `LARP_AB` unset this is one relaxed load:
/// no `OnceLock`, lock or clock is touched.
#[inline]
pub(crate) fn presented() {
    if AB_ON.load(Relaxed) {
        phases();
    }
}

#[cold]
fn phases() {
    let Some(asked) = asked() else {
        return;
    };
    static PHASE: Mutex<Option<Phase>> = Mutex::new(None);
    let now = std::time::Instant::now();
    let drawn = crate::draw::drawn();
    let ended = {
        let mut phase = PHASE.lock().unwrap_or_else(|e| e.into_inner());
        let p = phase.get_or_insert_with(|| {
            reporter(asked);
            Phase {
                started: now,
                number: 0,
                began: now,
                last: now,
                drawn,
                frames: Vec::new(),
                draws: 0,
                cpu_from: None,
            }
        });
        step(
            p,
            asked.seconds,
            asked.switches.len(),
            now,
            drawn,
            process_cpu_ms,
            crate::queue::presented,
        )
    };
    if let Some(e) = ended {
        match reporter(asked) {
            Some(to) => {
                // The thread only ends with the process.
                let _ = to.send(e);
            }
            None => report(&asked.switches, e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_and_seconds_are_read_and_frames_summed_up() {
        let a = parse("10, LARP_FAST_HEAP_TABLES,LARP_OPT_RELEASE_HELD").unwrap();
        assert_eq!(
            (a.seconds, a.switches),
            (
                10.0,
                vec![
                    "LARP_FAST_HEAP_TABLES".to_string(),
                    "LARP_OPT_RELEASE_HELD".to_string()
                ]
            )
        );
        assert!(parse("10").is_none());
        assert!(parse("x,LARP_FAST_HEAP_TABLES").is_none());
        assert!(parse("0,LARP_FAST_HEAP_TABLES").is_none());
        // `inf`, `NaN` and a phase too long to ever end parse as f64 but would
        // never flip; a flag named twice would leave a bit unread.
        assert!(parse("inf,LARP_FAST_HEAP_TABLES").is_none());
        assert!(parse("NaN,LARP_FAST_HEAP_TABLES").is_none());
        assert!(parse("1e300,LARP_FAST_HEAP_TABLES").is_none());
        assert!(parse("3601,LARP_FAST_HEAP_TABLES").is_none());
        assert!(parse("3600,LARP_FAST_HEAP_TABLES").is_some());
        assert!(parse("6,LARP_FAST_HEAP_TABLES,LARP_FAST_HEAP_TABLES").is_none());
        assert!(
            parse("6,LARP_FAST_HEAP_TABLES,LARP_OPT_RELEASE_HELD,LARP_FAST_HEAP_TABLES").is_none()
        );
        // Read twice in one submission, or held in a structure: refused.
        assert!(parse("6,LARP_OPT_COPY_BATCH").is_none());
        assert!(parse("6,LARP_FAST_HEAP_TABLES,LARP_OPT_LIST_REUSE").is_none());
        assert_eq!(summary(&mut [30.0, 10.0, 20.0]), (20.0, 20.0, 30.0));
        assert_eq!(summary(&mut []), (0.0, 0.0, 0.0));
        assert_eq!(pick("LARP_NONE_SUCH"), None);
    }

    fn phase(at: std::time::Instant) -> Phase {
        Phase {
            started: at,
            number: 0,
            began: at,
            last: at,
            drawn: 0,
            frames: Vec::new(),
            draws: 0,
            cpu_from: None,
        }
    }

    /// The longest phase at 60 frames a second: 216 000 frames. Its end
    /// moves them out and sorts nothing on the present thread.
    #[test]
    fn a_phase_of_an_hour_ends_with_a_move_not_a_sort() {
        use std::time::Duration;
        let start = std::time::Instant::now();
        let mut p = phase(start);
        let (mut at, mut drawn, mut n) = (start, 0u64, 0u64);
        let before = SUMMARIES.with(std::cell::Cell::get);
        let ended = loop {
            // 15 and 18.333 ms in turn: 60 a second, never in order.
            n += 1;
            at += Duration::from_micros(if n % 2 == 0 { 15_000 } else { 18_333 });
            drawn += 10;
            let boundary = at.duration_since(start).as_secs_f64() >= 3600.0;
            let timed = std::time::Instant::now();
            let ended = step(&mut p, 3600.0, 1, at, drawn, || 0.0, || n);
            if boundary {
                // Generous: a move and an allocation, where a sort of
                // 216 000 frames takes far longer in a debug build.
                assert!(timed.elapsed() < Duration::from_millis(50));
            }
            if let Some(e) = ended {
                break e;
            }
            assert!(n < 300_000);
        };
        assert_eq!(SUMMARIES.with(std::cell::Cell::get), before);
        assert!(ended.frames.len() > 215_000, "{}", ended.frames.len());
        // In the order they came: not sorted.
        assert!(ended.frames.windows(2).any(|w| w[0] > w[1]));
        assert!(p.frames.is_empty() && p.frames.capacity() >= ended.frames.len());
        assert_eq!((ended.number, p.number, ended.next_after), (0, 1, n));
    }

    /// The process's CPU time at the end of a phase is read before any
    /// summing up, and the summing up is all in `report`.
    #[test]
    fn cpu_is_read_before_the_phase_is_summed_up() {
        use std::time::Duration;
        let start = std::time::Instant::now();
        let mut p = phase(start);
        let before = SUMMARIES.with(std::cell::Cell::get);
        let mut reads = Vec::new();
        let mut ended = None;
        for n in 1..=200u64 {
            let at = start + Duration::from_millis(16 * n);
            ended = step(
                &mut p,
                2.0,
                2,
                at,
                n,
                || {
                    reads.push(SUMMARIES.with(std::cell::Cell::get));
                    100.0 * reads.len() as f64
                },
                || n,
            );
            if ended.is_some() {
                break;
            }
        }
        let e = ended.unwrap();
        // Read at the first counted frame and at the end, no summary before.
        assert_eq!(reads, vec![before, before]);
        let (used, took) = e.cpu_used.unwrap();
        assert_eq!(used, 100.0);
        assert!(took > Duration::ZERO);
        assert_eq!(SUMMARIES.with(std::cell::Cell::get), before);
        report(&["LARP_FAST_HEAP_TABLES".to_string()], e);
        assert_eq!(SUMMARIES.with(std::cell::Cell::get), before + 1);
    }

    /// Off (nothing set `AB_ON`), a present does not read `LARP_AB`'s
    /// `OnceLock` at all.
    #[test]
    fn off_a_present_reads_no_once_lock() {
        assert!(!AB_ON.load(Relaxed));
        let before = ASKS.with(std::cell::Cell::get);
        for _ in 0..1000 {
            presented();
        }
        assert_eq!(ASKS.with(std::cell::Cell::get), before);
    }
}
