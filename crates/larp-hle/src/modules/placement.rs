//! Which of the host's processors the title runs on.
//!
//! The console is uniform: eight cores of one kind with two hardware
//! threads each, seven of them the title's, which are the fourteen
//! processors its masks count. The title places its threads by those
//! numbers with `SetThreadGroupAffinity`, its only placement call (the five
//! recording threads share 8 to 12). On the console that only keeps groups
//! of threads apart; it says nothing about which of a host's cores are the
//! better ones, and a host has kinds: cores with a larger shared cache, or
//! cores of a faster class.
//!
//! `LARP_CORES` says what is done:
//! - `fast`, the default: the threads that run the title are bound to the
//!   host's better cores ([`better`]), with the layer's threads that do a
//!   frame's work beside them, and the title's masks are not passed on: the
//!   host's scheduler spreads those threads over those cores. Every other
//!   thread runs on all the processors the process was started with, so
//!   that compiles and writes do not take processors from the title's
//!   threads while the others idle: the layer's pipeline workers, its
//!   writers and watchers, the emulated console units (storage, XMA), and
//!   the host libraries' threads (the host D3D12's, the card driver's, the
//!   host's thread pool). The process itself is not bound: a thread's mask
//!   must lie inside its process's. A new thread starts with its process's
//!   mask, not its creator's (on Windows; Wine's server does the same), so
//!   each thread is bound by itself, before it runs anything of its own:
//!   - the title's main thread first thing (`spawn_main`'s start, [`title_thread`]);
//!   - every thread a title image creates: the title's `CreateThread` is
//!     this module's, which creates it suspended and binds it ([`CreateThread`]);
//!   - the layer's threads that run title code (the task queues' workers,
//!     delayed deliveries and completions, input callbacks, suspend
//!     routines) as each starts ([`title_thread`]);
//!   - the layer's frame threads as each starts (`larp_gpu::on_frame_thread`).
//!
//!   A mask a title image gives a thread with `SetThreadAffinityMask` (the
//!   video library's, for its own threads: one console processor) is not
//!   passed on either ([`SetThreadAffinityMask`]): it would take the thread
//!   off those cores, or put it on one processor of them.
//!
//!   A thread the card driver starts from the host's own side under Proton
//!   is not a Windows thread: it takes its creator's mask (Linux), which is
//!   all of the process's processors unless a bound thread created it. A host
//!   whose cores are all alike to the process binds nothing.
//! - `title`: the process is not bound, and a mask of console processors is
//!   translated: each console processor is one host core, taken in the
//!   host's order, and the thread may run on every hardware thread of the
//!   cores its mask names. (The call as it was put the five recording
//!   threads on two cores and a half on Windows, which numbers a core's two
//!   hardware threads next to each other: the other hardware thread of a
//!   recording thread's core busy for 76 to 84% of its running time, kernel
//!   traces.) A host that cannot give each console processor
//!   a core of its own gets no placement.
//! - `free`: nothing is bound and no mask is passed on.
#![allow(non_snake_case)]
// Title code calls this through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Mutex, OnceLock};

use crate::modules::files::host;
use crate::{HleModule, hle_export};

/// `GROUP_AFFINITY`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GroupAffinity {
    mask: usize,
    group: u16,
    reserved: [u16; 3],
}

/// Processors the console gives a title, numbered from 0.
const CONSOLE_PROCESSORS: usize = 14;

/// Why the host has no core for each console processor.
#[derive(Clone, Copy)]
enum NoCores {
    /// The host would not describe its cores.
    NotTold,
    /// Its processors are in more than one group: a thread's mask names
    /// processors of one group only.
    Groups,
    /// It has this many cores of its fastest kind, fewer than the console
    /// has processors.
    Few(usize),
}

/// The host's cores of its fastest kind in the host's order, as the mask of
/// each core's processors: the first [`CONSOLE_PROCESSORS`] of them, one
/// for each console processor.
fn cores() -> &'static Result<[u64; CONSOLE_PROCESSORS], NoCores> {
    static CORES: OnceLock<Result<[u64; CONSOLE_PROCESSORS], NoCores>> = OnceLock::new();
    CORES.get_or_init(|| {
        let cores = host_cores();
        match &cores {
            Ok(cores) => tracing::info!(
                "thread placement: a console processor is a host core; console processors 0 to {} are the host's \
                 processors {}",
                CONSOLE_PROCESSORS - 1,
                cores.iter().map(|&core| listed(core)).collect::<Vec<_>>().join(", ")
            ),
            Err(why) => tracing::info!(
                "thread placement: the host has no core for each of the console's {CONSOLE_PROCESSORS} processors \
                 ({}); the title's placement of its threads is not passed on",
                match why {
                    NoCores::NotTold => "it would not describe its cores".to_owned(),
                    NoCores::Groups => "its processors are in more than one group".to_owned(),
                    NoCores::Few(cores) => format!("it has {cores} cores of its fastest kind"),
                }
            ),
        }
        cores
    })
}

/// `RelationProcessorCore`.
const CORE: u32 = 0;
/// `RelationCache`.
const CACHE: u32 = 2;

/// The host's description of itself by `relation`
/// (`GetLogicalProcessorInformationEx`): of each entry, its bytes.
fn described(relation: u32) -> Option<Vec<Vec<u8>>> {
    let describe = host!("kernel32.dll", "GetLogicalProcessorInformationEx": extern "system" fn(u32, *mut u8, *mut u32) -> i32);
    let mut len = 0u32;
    describe(relation, std::ptr::null_mut(), &mut len);
    // (In 8-byte words: the entries hold 8-byte masks.)
    let mut words = vec![0u64; (len as usize).div_ceil(8)];
    if len == 0 || describe(relation, words.as_mut_ptr().cast(), &mut len) == 0 {
        return None;
    }
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).take(len as usize).collect();
    let mut entries = Vec::new();
    let mut at = 0;
    while at + 8 <= bytes.len() {
        let size = word(&bytes, at + 4, 4) as usize;
        if size < 8 || at + size > bytes.len() {
            return None;
        }
        if word(&bytes, at, 4) as u32 == relation {
            entries.push(bytes[at..at + size].to_vec());
        }
        at += size;
    }
    Some(entries)
}

/// The `n` bytes of `bytes` at `at` as a number.
fn word(bytes: &[u8], at: usize, n: usize) -> u64 {
    bytes[at..at + n].iter().rev().fold(0u64, |v, &b| v << 8 | u64::from(b))
}

/// The host's cores: of each, its efficiency class and its processors.
fn classed_cores() -> Result<Vec<(u8, u64)>, NoCores> {
    /// A `SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX` of a core with one group:
    /// relationship and size, flags, efficiency class, 20 reserved bytes,
    /// the group count at 30, the group's mask at 32 and its number at 40.
    const ENTRY: usize = 48;
    let mut found = Vec::new();
    for entry in described(CORE).ok_or(NoCores::NotTold)? {
        if entry.len() < ENTRY {
            return Err(NoCores::NotTold);
        }
        if word(&entry, 30, 2) != 1 || word(&entry, 40, 2) != 0 {
            return Err(NoCores::Groups);
        }
        found.push((entry[9], word(&entry, 32, 8)));
    }
    Ok(found)
}

/// The processors under the largest L3 cache(s), restricted to the fastest core class.
///
/// On symmetric multi-CCD CPUs, equally sized L3 domains would otherwise be
/// unioned and disable `fast` placement. Pick the lowest-numbered domain only
/// when it can provide all console processors; otherwise preserve the union.
fn largest_cache_mask(caches: &[(u64, u64)], fast: u64) -> u64 {
    let largest = caches
        .iter()
        .filter(|(_, mask)| *mask & fast != 0)
        .map(|(size, _)| *size)
        .max();
    let Some(largest) = largest else {
        return 0;
    };
    let mut masks: Vec<u64> = caches
        .iter()
        .filter(|(size, mask)| *size == largest && *mask & fast != 0)
        .map(|(_, mask)| *mask & fast)
        .collect();
    masks.sort_unstable();
    masks.dedup();
    masks.sort_unstable_by_key(|mask| mask.trailing_zeros());
    if masks.len() > 1
        && let Some(mask) = masks
            .iter()
            .copied()
            .find(|mask| mask.count_ones() >= CONSOLE_PROCESSORS as u32)
    {
        return mask;
    }
    masks.into_iter().fold(0, |all, mask| all | mask)
}

/// Mask of processors whose `EfficiencyClass` is strictly lower than the host's
/// fastest core class (`0` on uniform-class CPUs such as dual-CCD Ryzen).
fn efficiency_cores_mask(cores: &[(u8, u64)]) -> u64 {
    let Some(fastest) = cores.iter().map(|core| core.0).max() else {
        return 0;
    };
    cores
        .iter()
        .filter(|core| core.0 < fastest)
        .fold(0, |all, core| all | core.1)
}

/// The host's foreground (`better`) and genuine lower-efficiency-class
/// (`efficiency`) processor masks:
/// - `better`: of cores in the fastest `EfficiencyClass`, those under the
///   largest L3 cache domain (or one console-sized CCD when equal-sized L3
///   domains exist); otherwise all of that class.
/// - `efficiency`: strictly cores with `EfficiencyClass < fastest` (`0` on
///   uniform-class CPUs, even with multiple L3 domains / CCDs).
/// `None` where the host does not describe its cores or has several groups.
fn topology_masks() -> Option<(u64, u64)> {
    /// A cache's entry: its level at 8, its size at 12, its processors'
    /// mask at 40 and their group at 48.
    const ENTRY: usize = 56;
    let cores = classed_cores().ok()?;
    let fastest = cores.iter().map(|core| core.0).max()?;
    let fast = cores.iter().filter(|core| core.0 == fastest).fold(0, |all, core| all | core.1);
    let efficiency = efficiency_cores_mask(&cores);
    // (size, the processors under it) of each third-level cache over them.
    let caches: Vec<(u64, u64)> = described(CACHE)
        .unwrap_or_default()
        .iter()
        .filter(|entry| entry.len() >= ENTRY && entry[8] == 3 && word(entry, 48, 2) == 0)
        .map(|entry| (word(entry, 12, 4), word(entry, 40, 8)))
        .filter(|cache| cache.1 & fast != 0)
        .collect();
    let under = largest_cache_mask(&caches, fast);
    let better = if under & fast != 0 { under & fast } else { fast };
    Some((better, efficiency))
}

/// Minimum logical processors in the fastest core class for automatic `fast`
/// pinning. Below this (e.g. 4P+8E mobile CPUs with 8 P-threads), the title's
/// 8 recording threads + render/submit/layer threads would oversubscribe the
/// P-cores, so automatic placement falls back to free scheduling unless
/// `LARP_CORES=fast` is explicitly set. 6P+4E (12 P-threads) and 8P+8E
/// (16 P-threads) stay pinned to P-cores so recording workers never spill onto
/// slower E-cores.
const AUTO_BIND_MIN_LOGICAL_CPUS: u32 = 10;

/// Minimum logical efficiency-core processors required to isolate non-blocking
/// background threads (COM reaper, blob/dstorage writers, dstorage workers)
/// strictly to E-cores on hybrid CPUs.
const AUTO_BG_MIN_LOGICAL_CPUS: u32 = 2;

/// What `LARP_CORES` asks for (the module's text).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Fast { explicit: bool },
    Title,
    Free,
}

/// The mode, read when first asked ([`start`]).
fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse_mode(std::env::var_os("LARP_CORES").as_deref());
        if mode == Mode::Free {
            tracing::info!("thread placement: LARP_CORES=free; nothing is bound");
        }
        mode
    })
}

/// `LARP_CORES` (`fast`, `title` or `free`), case and surrounding whitespace
/// ignored: anything else is [`Mode::Fast`] (`explicit: false`), with a
/// warning for a word that is none of the three. (perso: v1.2.3 has no
/// `larp_core::switch::word_in`, which the PR reads it with.)
fn parse_mode(value: Option<&std::ffi::OsStr>) -> Mode {
    let Some(value) = value else { return Mode::Fast { explicit: false } };
    let word = value.to_string_lossy().trim().to_ascii_lowercase();
    match word.as_str() {
        "title" => Mode::Title,
        "free" => Mode::Free,
        "fast" => Mode::Fast { explicit: true },
        "" => Mode::Fast { explicit: false },
        other => {
            tracing::warn!("thread placement: LARP_CORES={other} is none of fast, title and free; fast is used");
            Mode::Fast { explicit: false }
        }
    }
}

/// Whether `LARP_BG_CORES=free` disables E-core isolation for background threads.
fn bg_cores_free() -> bool {
    match std::env::var("LARP_BG_CORES").as_deref().map(str::trim) {
        Ok("free") | Ok("0") | Ok("off") => true,
        _ => false,
    }
}

/// Selected processor masks for a CPU topology:
/// - `fast`: preferred P-cores / L3 domain for title + frame threads
/// - `background`: genuine lower-`EfficiencyClass` E-cores for non-blocking
///   background workers (reaper, disk writers, dstorage); `None` on
///   uniform-class CPUs even when multiple L3 domains exist.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Masks {
    fast: Option<usize>,
    background: Option<usize>,
}

/// Pure topology selection helper (unit-tested across hybrid P/E and
/// uniform-class dual-CCD layouts).
fn select_masks(
    better: u64,
    efficiency: u64,
    allowed: u64,
    explicit_fast: bool,
    bg_free: bool,
) -> Masks {
    let wanted = better & allowed;
    if wanted == 0 || wanted == allowed {
        return Masks { fast: None, background: None };
    }
    if !explicit_fast && wanted.count_ones() < AUTO_BIND_MIN_LOGICAL_CPUS {
        return Masks { fast: None, background: None };
    }
    // Derive background isolation strictly from lower EfficiencyClass cores,
    // never from uniform-class sibling CCDs outside the preferred L3 domain.
    let e_cores = efficiency & allowed & !wanted;
    let background = if !bg_free && e_cores.count_ones() >= AUTO_BG_MIN_LOGICAL_CPUS {
        Some(e_cores as usize)
    } else {
        None
    };
    Masks { fast: Some(wanted as usize), background }
}
/// Reads the mode and, in [`Mode::Fast`], which processors threads are
/// bound to, and has the layer's frame and background threads bound as they
/// start. Called once, before any title code runs.
pub fn start() {
    let masks = selected();
    if masks.fast.is_some() {
        larp_gpu::on_frame_thread(frame_thread);
        #[cfg(feature = "diagnostics")]
        larp_gpu::on_report(report);
    }
    if let Some(mask) = masks.background {
        larp_gpu::on_background_thread(background_thread);
        start_driver_threads(mask);
    }
}

fn selected() -> Masks {
    static SELECTED: OnceLock<Masks> = OnceLock::new();
    *SELECTED.get_or_init(|| match mode() {
        Mode::Fast { explicit } => chosen(explicit),
        Mode::Title | Mode::Free => Masks { fast: None, background: None },
    })
}

/// The processors the title's threads and the layer's frame threads are
/// bound to (the module's text): in [`Mode::Fast`] the host's better cores
/// within the process's processors, where they are fewer than those;
/// otherwise none, and nothing is bound.
fn bound_to() -> Option<usize> {
    selected().fast
}

/// The processors non-blocking background threads are isolated to on hybrid
/// CPUs (efficiency cores), if available.
fn bg_bound_to() -> Option<usize> {
    selected().background
}

fn chosen(explicit_fast: bool) -> Masks {
    let process = host!("kernel32.dll", "GetCurrentProcess": extern "system" fn() -> *mut c_void)();
    let get = host!("kernel32.dll", "GetProcessAffinityMask": extern "system" fn(*mut c_void, *mut usize, *mut usize) -> i32);
    let (mut allowed, mut system) = (0usize, 0usize);
    if get(process, &mut allowed, &mut system) == 0 {
        tracing::warn!("thread placement: the host would not say the process's processors; nothing is bound");
        return Masks { fast: None, background: None };
    }
    let Some((better, efficiency)) = topology_masks() else {
        tracing::info!("thread placement: the host does not describe its cores in one group; nothing is bound");
        return Masks { fast: None, background: None };
    };
    let allowed_u64 = allowed as u64;
    let wanted = better & allowed_u64;
    if wanted == 0 || wanted == allowed_u64 {
        tracing::info!(
            processors = listed(allowed_u64),
            "thread placement: the host's cores are all alike to the process; nothing is bound"
        );
        return Masks { fast: None, background: None };
    }
    let masks = select_masks(better, efficiency, allowed_u64, explicit_fast, bg_cores_free());
    if masks.fast.is_none() {
        tracing::info!(
            better = listed(wanted),
            processors = listed(allowed_u64),
            min_logical = AUTO_BIND_MIN_LOGICAL_CPUS,
            "thread placement: fewer than {AUTO_BIND_MIN_LOGICAL_CPUS} logical processors in the fastest class; \
             leaving scheduling free so recording threads do not oversubscribe P-cores (LARP_CORES=fast forces pinning)"
        );
        return masks;
    }
    if let Some(bg) = masks.background {
        tracing::info!(
            bound = listed(wanted),
            background = listed(bg as u64),
            free = listed(allowed_u64),
            "thread placement: hybrid dual-cluster active — title and frame threads bound to P-cores, \
             non-blocking background workers (reaper, disk writers, dstorage) isolated to E-cores \
             (LARP_BG_CORES=free to disable E-core isolation)"
        );
    } else {
        tracing::info!(
            bound = listed(wanted),
            free = listed(allowed_u64),
            "thread placement: the title's threads and the layer's frame threads are bound to the host's better cores \
             as each starts; every other thread (pipeline compiles, the layer's writers, storage and XMA, the host \
             libraries' threads) runs on all of the process's processors"
        );
    }
    masks
}

/// Whose a bound thread is.
#[derive(Clone, Copy)]
enum Side {
    Title,
    Layer,
    Background,
}

/// Threads bound so far: the title's, the layer's frame threads, background
/// E-core threads; and binds the host refused.
static BOUND_THREADS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Sets Windows 11 Thread Director power-throttling QoS on `thread`:
/// - `eco = false` (P-core title/frame threads): High-Performance QoS (EcoQoS explicitly off)
///   so Windows never throttles or demotes frame-critical threads.
/// - `eco = true` (E-core background threads): EcoQoS on so background I/O, COM reaping, and
///   disk writes stay on efficiency cores without stealing P-core turbo headroom.
/// Silently ignored on older Windows or Wine where `ThreadPowerThrottling` is unsupported.
fn apply_qos(thread: *mut c_void, eco: bool) {
    #[cfg(windows)]
    unsafe {
        use windows::Win32::Foundation::HANDLE;
        use windows::Win32::System::Threading::{
            SetThreadInformation, THREAD_POWER_THROTTLING_CURRENT_VERSION,
            THREAD_POWER_THROTTLING_EXECUTION_SPEED, THREAD_POWER_THROTTLING_STATE,
            ThreadPowerThrottling,
        };
        let state = THREAD_POWER_THROTTLING_STATE {
            Version: THREAD_POWER_THROTTLING_CURRENT_VERSION,
            ControlMask: THREAD_POWER_THROTTLING_EXECUTION_SPEED,
            StateMask: if eco { THREAD_POWER_THROTTLING_EXECUTION_SPEED } else { 0 },
        };
        let _ = SetThreadInformation(
            HANDLE(thread),
            ThreadPowerThrottling,
            (&raw const state).cast(),
            std::mem::size_of::<THREAD_POWER_THROTTLING_STATE>() as u32,
        );
    }
    #[cfg(not(windows))]
    let _ = (thread, eco);
}

/// Binds `thread` to `mask`, applies Thread Director QoS, and records the side.
fn bind_mask(thread: *mut c_void, mask: usize, side: Side) {
    let set = host!("kernel32.dll", "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize);
    if set(thread, mask) == 0 {
        if BOUND_THREADS[3].fetch_add(1, Relaxed) == 0 {
            tracing::warn!(
                error = %std::io::Error::last_os_error(),
                "thread placement: the host refused to bind a thread; it runs on all of the process's processors"
            );
        }
        return;
    }
    apply_qos(thread, matches!(side, Side::Background));
    BOUND_THREADS[side as usize].fetch_add(1, Relaxed);
}

/// Binds `thread` to [`bound_to`]'s processors, if any.
fn bind(thread: *mut c_void, side: Side) {
    let Some(mask) = bound_to() else { return };
    bind_mask(thread, mask, side);
}

fn current_thread() -> *mut c_void {
    host!("kernel32.dll", "GetCurrentThread": extern "system" fn() -> *mut c_void)()
}

/// Binds the calling thread, one that runs title code, where the title's
/// threads run (the module's text). Called first by such a thread.
pub fn title_thread() {
    bind(current_thread(), Side::Title);
}

/// [`title_thread`] for a thread of the layer's that does a frame's work
/// (`larp_gpu::on_frame_thread`).
fn frame_thread() {
    bind(current_thread(), Side::Layer);
}

/// Isolates a non-blocking background worker thread (COM reaper, disk writers,
/// dstorage) to the host's efficiency cores on hybrid CPUs.
pub fn background_thread() {
    let Some(mask) = bg_bound_to() else { return };
    bind_mask(current_thread(), mask, Side::Background);
}

/// perso 2026-12-07: whether the graphics driver's own background threads
/// (`D3D Background Thread N`: the NVIDIA driver re-optimizing shaders,
/// ~3 cores, all on P-cores in the profiles) are moved to the E-cores with
/// EcoQoS and below-normal priority. `LARP_DRIVER_THREADS=free` (or `off`,
/// `0`) leaves them where the driver put them.
fn driver_threads_moved() -> bool {
    let word = std::env::var("LARP_DRIVER_THREADS").unwrap_or_default().trim().to_ascii_lowercase();
    !matches!(word.as_str(), "free" | "off" | "0")
}

/// The name the D3D12 runtime gives the driver's background threads.
const DRIVER_THREAD_PREFIX: &str = "D3D Background Thread";

/// `THREADENTRY32`.
#[repr(C)]
struct ThreadEntry {
    size: u32,
    usage: u32,
    thread: u32,
    process: u32,
    base_priority: i32,
    delta_priority: i32,
    flags: u32,
}

/// kernel32's functions that find this process's threads by name.
struct ThreadFinder {
    snap: extern "system" fn(u32, u32) -> *mut c_void,
    first: extern "system" fn(*mut c_void, *mut ThreadEntry) -> i32,
    next: extern "system" fn(*mut c_void, *mut ThreadEntry) -> i32,
    open: extern "system" fn(u32, i32, u32) -> *mut c_void,
    describe: extern "system" fn(*mut c_void, *mut *mut u16) -> i32,
    free: extern "system" fn(*mut c_void) -> *mut c_void,
    close: extern "system" fn(*mut c_void) -> i32,
    priority: extern "system" fn(*mut c_void, i32) -> i32,
}

/// What one pass of [`ThreadFinder::pass`] saw, for the log.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PassCount {
    /// This process's threads in the snapshot.
    threads: u32,
    /// Of them, threads not opened (refused).
    refused: u32,
    /// Of them, threads with a name.
    named: u32,
    /// Driver threads moved in this pass.
    moved: u32,
}

impl ThreadFinder {
    fn load() -> Option<Self> {
        let f = |name: &str| crate::host::function("kernel32.dll", name);
        let (Some(snap), Some(first), Some(next), Some(open), Some(describe), Some(free), Some(close), Some(priority)) = (
            f("CreateToolhelp32Snapshot"),
            f("Thread32First"),
            f("Thread32Next"),
            f("OpenThread"),
            f("GetThreadDescription"),
            f("LocalFree"),
            f("CloseHandle"),
            f("SetThreadPriority"),
        ) else {
            return None;
        };
        // SAFETY: kernel32's exports, with these signatures.
        unsafe {
            Some(Self {
                snap: std::mem::transmute::<usize, extern "system" fn(u32, u32) -> *mut c_void>(snap),
                first: std::mem::transmute::<usize, extern "system" fn(*mut c_void, *mut ThreadEntry) -> i32>(first),
                next: std::mem::transmute::<usize, extern "system" fn(*mut c_void, *mut ThreadEntry) -> i32>(next),
                open: std::mem::transmute::<usize, extern "system" fn(u32, i32, u32) -> *mut c_void>(open),
                describe: std::mem::transmute::<usize, extern "system" fn(*mut c_void, *mut *mut u16) -> i32>(describe),
                free: std::mem::transmute::<usize, extern "system" fn(*mut c_void) -> *mut c_void>(free),
                close: std::mem::transmute::<usize, extern "system" fn(*mut c_void) -> i32>(close),
                priority: std::mem::transmute::<usize, extern "system" fn(*mut c_void, i32) -> i32>(priority),
            })
        }
    }

    /// The name `thread` was given, or empty.
    fn name(&self, thread: *mut c_void) -> String {
        let mut text: *mut u16 = std::ptr::null_mut();
        // An HRESULT: negative is a failure.
        if (self.describe)(thread, &mut text) < 0 || text.is_null() {
            return String::new();
        }
        // SAFETY: a NUL-terminated string the host allocated, freed below.
        let name = unsafe {
            let len = (0..).take_while(|&i| *text.add(i) != 0).count();
            String::from_utf16_lossy(std::slice::from_raw_parts(text, len))
        };
        (self.free)(text.cast());
        name
    }

    /// One look at this process's threads: those named `prefix…` and not in
    /// `seen` are bound to `mask` (EcoQoS, below normal) and put in `seen`;
    /// `seen` forgets threads that ended. Threads named otherwise are looked
    /// at again next time: a thread may be renamed after it starts.
    fn pass(&self, prefix: &str, mask: usize, seen: &mut std::collections::HashSet<u32>) -> PassCount {
        // THREAD_SET_INFORMATION | THREAD_QUERY_INFORMATION (SetThreadAffinityMask
        // needs both) | THREAD_SET_LIMITED_INFORMATION | THREAD_QUERY_LIMITED_INFORMATION.
        const ACCESS: u32 = 0x0020 | 0x0040 | 0x0400 | 0x0800;
        const BELOW_NORMAL: i32 = -1;
        const TH32CS_SNAPTHREAD: u32 = 0x4;
        const INVALID: *mut c_void = -1isize as *mut c_void;
        let me = std::process::id();
        let mut count = PassCount::default();
        let snapshot = (self.snap)(TH32CS_SNAPTHREAD, 0);
        if snapshot.is_null() || snapshot == INVALID {
            return count;
        }
        let mut entry = ThreadEntry {
            size: std::mem::size_of::<ThreadEntry>() as u32,
            usage: 0,
            thread: 0,
            process: 0,
            base_priority: 0,
            delta_priority: 0,
            flags: 0,
        };
        let mut live = std::collections::HashSet::new();
        let mut ok = (self.first)(snapshot, &mut entry) != 0;
        while ok {
            if entry.process == me {
                count.threads += 1;
                live.insert(entry.thread);
                if !seen.contains(&entry.thread) {
                    let handle = (self.open)(ACCESS, 0, entry.thread);
                    if handle.is_null() {
                        count.refused += 1;
                    } else {
                        let name = self.name(handle);
                        if !name.is_empty() {
                            count.named += 1;
                            if name.starts_with(prefix) {
                                bind_mask(handle, mask, Side::Background);
                                (self.priority)(handle, BELOW_NORMAL);
                                count.moved += 1;
                                seen.insert(entry.thread);
                            }
                        }
                        (self.close)(handle);
                    }
                }
            }
            entry.size = std::mem::size_of::<ThreadEntry>() as u32;
            ok = (self.next)(snapshot, &mut entry) != 0;
        }
        (self.close)(snapshot);
        // Thread ids are reused: forget those that ended.
        seen.retain(|t| live.contains(t));
        count
    }
}

/// Starts a thread on the E-cores that moves this process's driver background
/// threads to the E-cores ([`driver_threads_moved`]): every 3 s for the first
/// 2 minutes, then every 10 s. The driver makes them lazily, so one pass at
/// start-up would miss them.
fn start_driver_threads(mask: usize) {
    if !driver_threads_moved() {
        tracing::info!("thread placement: LARP_DRIVER_THREADS=free; the driver's background threads are left as they are");
        return;
    }
    let spawned = std::thread::Builder::new().name("larp-driver-threads".into()).spawn(move || {
        background_thread();
        let Some(finder) = ThreadFinder::load() else {
            tracing::info!("thread placement: the host lacks what finds threads by name; driver threads left as they are");
            return;
        };
        let started = std::time::Instant::now();
        let mut seen = std::collections::HashSet::new();
        let mut moved_total = 0u64;
        let mut said_none = false;
        loop {
            let count = finder.pass(DRIVER_THREAD_PREFIX, mask, &mut seen);
            for _ in 0..count.moved {
                moved_total += 1;
                if moved_total == 1 || moved_total.is_power_of_two() {
                    tracing::info!(
                        moved = moved_total,
                        background = listed(mask as u64),
                        "thread placement: the driver's background threads ({DRIVER_THREAD_PREFIX} N) \
                         moved to the E-cores, EcoQoS, below normal (LARP_DRIVER_THREADS=free leaves them)"
                    );
                }
            }
            let elapsed = started.elapsed();
            if moved_total == 0 && !said_none && elapsed >= std::time::Duration::from_secs(60) {
                said_none = true;
                tracing::warn!(
                    threads = count.threads,
                    refused = count.refused,
                    named = count.named,
                    "thread placement: no driver background thread ({DRIVER_THREAD_PREFIX} N) found in a minute"
                );
            }
            let wait = if elapsed < std::time::Duration::from_secs(120) { 3 } else { 10 };
            std::thread::sleep(std::time::Duration::from_secs(wait));
        }
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "thread placement: could not start the thread that moves the driver's threads");
    }
}

/// The report's line, when threads were bound since the last one.
#[cfg(feature = "diagnostics")]
fn report() {
    static SAID: Mutex<[u64; 4]> = Mutex::new([0; 4]);
    let now: [u64; 4] = std::array::from_fn(|i| BOUND_THREADS[i].load(Relaxed));
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if *said == now {
        return;
    }
    *said = now;
    tracing::debug!(
        "thread placement: bound so far: {} title threads (P), {} layer frame threads (P), \
         {} background threads (E); {} binds refused",
        now[0],
        now[1],
        now[2],
        now[3]
    );
}

/// `CREATE_SUSPENDED`.
const CREATE_SUSPENDED: u32 = 4;

/// A title image's new thread, bound where the title's threads run (the
/// module's text) before it runs: created suspended, bound, then let go
/// unless the title asked for it suspended.
pub extern "system" fn CreateThread(
    attributes: *const c_void,
    stack: usize,
    start: *const c_void,
    parameter: *mut c_void,
    flags: u32,
    id: *mut u32,
) -> *mut c_void {
    let create = host!("kernel32.dll", "CreateThread": extern "system" fn(*const c_void, usize, *const c_void, *mut c_void, u32, *mut u32) -> *mut c_void);
    if bound_to().is_none() {
        return create(attributes, stack, start, parameter, flags, id);
    }
    let thread = create(attributes, stack, start, parameter, flags | CREATE_SUSPENDED, id);
    if thread.is_null() {
        return thread;
    }
    bind(thread, Side::Title);
    if flags & CREATE_SUSPENDED == 0 {
        host!("kernel32.dll", "ResumeThread": extern "system" fn(*mut c_void) -> u32)(thread);
    }
    thread
}

/// A title image's mask for a thread: in [`Mode::Fast`] not passed on (the
/// module's text; the answer is the mask the thread is taken to have, the
/// better cores); in the other modes the host's call as it is.
pub extern "system" fn SetThreadAffinityMask(thread: *mut c_void, mask: usize) -> usize {
    static SAID: std::sync::Once = std::sync::Once::new();
    match bound_to() {
        Some(bound) => {
            SAID.call_once(|| {
                tracing::debug!(
                    asked = listed(mask as u64),
                    "thread placement: a title image places a thread with SetThreadAffinityMask; not passed on"
                )
            });
            bound
        }
        None => host!("kernel32.dll", "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize)(thread, mask),
    }
}

fn host_cores() -> Result<[u64; CONSOLE_PROCESSORS], NoCores> {
    // (efficiency class, the core's processors)
    let found = classed_cores()?;
    // On a host with two kinds of core, the faster kind (the higher class).
    let fastest = found.iter().map(|core| core.0).max().ok_or(NoCores::NotTold)?;
    let mut masks: Vec<u64> = found.iter().filter(|core| core.0 == fastest && core.1 != 0).map(|core| core.1).collect();
    masks.sort_unstable_by_key(|mask| mask.trailing_zeros());
    if masks.len() < CONSOLE_PROCESSORS {
        return Err(NoCores::Few(masks.len()));
    }
    Ok(std::array::from_fn(|k| masks[k]))
}

/// The processors of `mask` as text: "8-12", "0-7, 13".
fn listed(mask: u64) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut n = 0;
    while n < 64 {
        if mask >> n & 1 == 0 {
            n += 1;
            continue;
        }
        let first = n;
        while n < 64 && mask >> n & 1 == 1 {
            n += 1;
        }
        out.push(if n - 1 == first { format!("{first}") } else { format!("{first}-{}", n - 1) });
    }
    out.join(", ")
}

/// What the layer does with a mask the title places a thread with, in
/// [`Mode::Title`].
enum Placed {
    /// A mask of console processors: these host processors.
    Host(u64),
    /// A mask of console processors on a host with no core for each: the
    /// thread is not placed.
    Dropped,
    /// Not console processors (no processor, or one past the console's:
    /// the title's mask of "all", which it makes from the host's own
    /// count): to the host as it is.
    AsItIs,
}

fn placed(mask: u64) -> Placed {
    if mask == 0 || mask >> CONSOLE_PROCESSORS != 0 {
        return Placed::AsItIs;
    }
    match cores() {
        Ok(cores) => Placed::Host(
            (0..CONSOLE_PROCESSORS).filter(|k| mask >> k & 1 == 1).fold(0, |host, k| host | cores[k]),
        ),
        Err(_) => Placed::Dropped,
    }
}

/// Says each mask of console processors the title places threads with once,
/// with what became of it.
fn said(mask: u64, host: Option<u64>, done: bool) {
    static SAID: Mutex<Vec<u64>> = Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.contains(&mask) {
        return;
    }
    said.push(mask);
    match host {
        Some(host) => tracing::debug!(
            console = listed(mask),
            host = listed(host),
            accepted = done,
            "thread placement: the title places a thread on console processors; it runs on the host's"
        ),
        None => tracing::debug!(console = listed(mask), "thread placement: the title places a thread on console processors; not passed on"),
    }
}

/// The title's placement of a thread: not passed on, or translated from the
/// console's processors to the host's, by the mode (the module's text).
pub extern "system" fn SetThreadGroupAffinity(
    thread: *mut c_void,
    affinity: *const GroupAffinity,
    previous: *mut GroupAffinity,
) -> i32 {
    let set = host!("kernel32.dll", "SetThreadGroupAffinity": extern "system" fn(*mut c_void, *const GroupAffinity, *mut GroupAffinity) -> i32);
    if affinity.is_null() {
        return set(thread, affinity, previous);
    }
    // SAFETY: the title passes a `GROUP_AFFINITY`.
    let asked = unsafe { affinity.read_unaligned() };
    let placed = if mode() == Mode::Title { placed(asked.mask as u64) } else { Placed::Dropped };
    match placed {
        Placed::AsItIs => set(thread, affinity, previous),
        Placed::Host(mask) => {
            // (The group as the title has it: it reads the thread's own
            // first, and the cores are all of group 0.)
            let host = GroupAffinity { mask: mask as usize, ..asked };
            let done = set(thread, &host, previous);
            said(asked.mask as u64, Some(mask), done != 0);
            done
        }
        Placed::Dropped => {
            said(asked.mask as u64, None, true);
            if previous.is_null() {
                return 1;
            }
            // What the thread has, as the call would have told it.
            let get = host!("kernel32.dll", "GetThreadGroupAffinity": extern "system" fn(*mut c_void, *mut GroupAffinity) -> i32);
            get(thread, previous)
        }
    }
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "placement",
        dlls: &[
            "kernel32.dll",
            "kernelbase.dll",
            "api-ms-win-core-processtopology-*",
            "api-ms-win-core-processthreads-*",
        ],
        exports: vec![hle_export!(SetThreadGroupAffinity), hle_export!(SetThreadAffinityMask), hle_export!(CreateThread)],
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CONSOLE_PROCESSORS, Masks, Mode, efficiency_cores_mask, largest_cache_mask, parse_mode,
        select_masks,
    };
    use std::ffi::OsStr;

    #[test]
    fn cores_mode_reads_each_word_whatever_its_case() {
        let mode = |v: &str| parse_mode(Some(OsStr::new(v)));
        assert_eq!(parse_mode(None), Mode::Fast { explicit: false }, "unset");
        assert_eq!(mode("fast"), Mode::Fast { explicit: true });
        assert_eq!(mode("title"), Mode::Title);
        assert_eq!(mode("free"), Mode::Free);
        assert_eq!(mode("FREE"), Mode::Free);
        assert_eq!(mode(" Title\r"), Mode::Title);
    }

    #[test]
    fn cores_mode_reads_empty_and_other_values_as_fast() {
        let mode = |v: &str| parse_mode(Some(OsStr::new(v)));
        for value in ["", " ", "fre", "freely", "1"] {
            assert_eq!(mode(value), Mode::Fast { explicit: false }, "{value:?}");
        }
    }

    /// perso 2026-12-07: a thread named like the driver's background threads
    /// is found and bound by one pass, also when it was named otherwise first.
    #[test]
    fn driver_threads_are_found_by_name_and_bound() {
        use std::sync::mpsc;
        type Describe = extern "system" fn(*mut std::ffi::c_void, *const u16) -> i32;
        type Current = extern "system" fn() -> *mut std::ffi::c_void;
        type Affinity = extern "system" fn(*mut std::ffi::c_void, usize) -> usize;
        let f = |name: &str| crate::host::function("kernel32.dll", name).expect(name);
        // SAFETY: kernel32's exports, with these signatures.
        let (describe, current, affinity) = unsafe {
            (
                std::mem::transmute::<usize, Describe>(f("SetThreadDescription")),
                std::mem::transmute::<usize, Current>(f("GetCurrentThread")),
                std::mem::transmute::<usize, Affinity>(f("SetThreadAffinityMask")),
            )
        };
        let wide = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
        let finder = super::ThreadFinder::load().expect("kernel32");
        let prefix = "larp test D3D Background Thread";
        // Rename: 0 = name otherwise, 1 = name as a driver thread, 2 = report the mask and end.
        let (to_thread, orders) = mpsc::channel::<u8>();
        let (to_test, answers) = mpsc::channel::<usize>();
        let worker = std::thread::spawn(move || {
            for order in orders {
                match order {
                    0 => describe(current(), wide("larp test, not yet").as_ptr()),
                    1 => describe(current(), wide("larp test D3D Background Thread 99").as_ptr()),
                    _ => {
                        // Gives back the mask the thread was bound to.
                        let was = affinity(current(), 1);
                        to_test.send(was).unwrap();
                        return;
                    }
                };
                to_test.send(0).unwrap();
            }
        });
        let mut seen = std::collections::HashSet::new();
        to_thread.send(0).unwrap();
        answers.recv().unwrap();
        let first = finder.pass(prefix, 1, &mut seen);
        assert_eq!(first.moved, 0, "named otherwise: {first:?}");
        assert!(first.threads >= 2 && first.named >= 1 && first.refused == 0, "{first:?}");
        to_thread.send(1).unwrap();
        answers.recv().unwrap();
        let second = finder.pass(prefix, 1, &mut seen);
        assert_eq!(second.moved, 1, "renamed as a driver thread: {second:?}");
        let third = finder.pass(prefix, 1, &mut seen);
        assert_eq!(third.moved, 0, "moved once: {third:?}");
        to_thread.send(2).unwrap();
        assert_eq!(answers.recv().unwrap(), 1, "bound to the mask");
        worker.join().unwrap();
    }
    #[test]
    fn symmetric_l3_domains_choose_one_console_sized_domain() {
        let first = 0xffff;
        let second = 0xffff_0000;
        assert_eq!(
            largest_cache_mask(&[(32, second), (32, first)], first | second),
            first
        );
    }

    #[test]
    fn symmetric_l3_domains_smaller_than_console_keep_the_union() {
        let first = 0x0fff;
        let second = 0x0fff_0000;
        assert_eq!(
            largest_cache_mask(&[(32, first), (32, second)], first | second),
            first | second
        );
    }

    #[test]
    fn symmetric_l3_tie_uses_the_exact_console_processor_threshold() {
        let fourteen = (1u64 << CONSOLE_PROCESSORS) - 1;
        let second_fourteen = fourteen << 16;
        assert_eq!(
            largest_cache_mask(
                &[(32, second_fourteen), (32, fourteen)],
                fourteen | second_fourteen
            ),
            fourteen
        );

        let thirteen = (1u64 << (CONSOLE_PROCESSORS - 1)) - 1;
        let second_thirteen = thirteen << 16;
        assert_eq!(
            largest_cache_mask(
                &[(32, second_thirteen), (32, thirteen)],
                thirteen | second_thirteen
            ),
            thirteen | second_thirteen
        );
    }

    #[test]
    fn unequal_l3_sizes_keep_the_largest_domain() {
        let first = 0xffff;
        let second = 0xffff_0000;
        assert_eq!(
            largest_cache_mask(&[(32, first), (96, second)], first | second),
            second
        );
    }

    #[test]
    fn a_single_largest_l3_domain_keeps_existing_selection() {
        let larger_cache = 0x0fff;
        let smaller_cache = 0xffff_0000;
        assert_eq!(
            largest_cache_mask(
                &[(96, larger_cache), (32, smaller_cache)],
                larger_cache | smaller_cache
            ),
            larger_cache
        );
    }

    #[test]
    fn selected_l3_mask_is_limited_to_the_fastest_class() {
        let first = 0xffff;
        let fastest = 0x00ff;
        assert_eq!(largest_cache_mask(&[(96, first)], fastest), fastest);
    }

    #[test]
    fn no_l3_cache_data_returns_an_empty_mask() {
        assert_eq!(largest_cache_mask(&[], u64::MAX), 0);
    }

    #[test]
    fn hybrid_dual_cluster_selects_p_and_e_masks_correctly() {
        // 4P+8E mobile (8 P-threads + 8 E-threads): auto-frees unless explicit fast
        let p4 = 0x00FFu64;
        let e8 = 0xFF00u64;
        let all_4p8e = p4 | e8;
        assert_eq!(
            select_masks(p4, e8, all_4p8e, false, false),
            Masks { fast: None, background: None }
        );
        assert_eq!(
            select_masks(p4, e8, all_4p8e, true, false),
            Masks { fast: Some(0x00FF), background: Some(0xFF00) }
        );

        // Exact boundary: 9 auto-frees, 10 binds P + E
        let p9 = (1u64 << 9) - 1;
        let all_9_4 = (1u64 << 13) - 1;
        let e_9_4 = all_9_4 & !p9;
        assert_eq!(
            select_masks(p9, e_9_4, all_9_4, false, false),
            Masks { fast: None, background: None }
        );
        assert_eq!(
            select_masks(p9, e_9_4, all_9_4, true, false),
            Masks { fast: Some(p9 as usize), background: Some(e_9_4 as usize) }
        );

        let p10 = (1u64 << 10) - 1;
        let all_10_4 = (1u64 << 14) - 1;
        let e_10_4 = all_10_4 & !p10;
        assert_eq!(
            select_masks(p10, e_10_4, all_10_4, false, false),
            Masks { fast: Some(p10 as usize), background: Some(e_10_4 as usize) }
        );

        // 6P+4E desktop (12 P-threads 0-11, 4 E-cores 12-15)
        let p6 = 0x0FFFu64;
        let e4 = 0xF000u64;
        let all_6p4e = p6 | e4;
        assert_eq!(
            select_masks(p6, e4, all_6p4e, false, false),
            Masks { fast: Some(0x0FFF), background: Some(0xF000) }
        );
        // LARP_BG_CORES=free keeps P-core pinning while leaving background free
        assert_eq!(
            select_masks(p6, e4, all_6p4e, false, true),
            Masks { fast: Some(0x0FFF), background: None }
        );

        // 8P+8E desktop (16 P-threads 0-15, 8 E-cores 16-23)
        let p8 = 0xFFFFu64;
        let e8_hi = 0x00FF_0000u64;
        let all_8p8e = p8 | e8_hi;
        assert_eq!(
            select_masks(p8, e8_hi, all_8p8e, false, false),
            Masks { fast: Some(0xFFFF), background: Some(0x00FF_0000) }
        );

        // Uniform CPU: nothing bound
        assert_eq!(
            select_masks(0xFFFF, 0, 0xFFFF, false, false),
            Masks { fast: None, background: None }
        );
    }

    #[test]
    fn uniform_class_dual_l3_domain_keeps_foreground_cache_preference_and_disables_ecore_isolation() {
        // One efficiency class (0) across two 8C/16T L3 domains (e.g. dual-CCD Ryzen):
        // no lower EfficiencyClass exists, so background/E-core isolation must stay None.
        let allowed = 0xFFFF_FFFFu64;
        let cores = [(0u8, 0x0000_FFFFu64), (0u8, 0xFFFF_0000u64)];
        let efficiency = efficiency_cores_mask(&cores);
        assert_eq!(efficiency, 0);

        let preferred = largest_cache_mask(&[(32, 0x0000_FFFF), (32, 0xFFFF_0000)], allowed);
        assert_eq!(preferred, 0x0000_FFFF);
        assert_eq!(
            select_masks(preferred, efficiency, allowed, false, false),
            Masks { fast: Some(0x0000_FFFF), background: None }
        );
    }
}
