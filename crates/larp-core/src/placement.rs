//! Pinning the layer's background pools to the host's lesser cores.
//!
//! On a hybrid host (performance and efficiency cores) the title's threads
//! and the layer's frame threads are bound to the better cores
//! (`larp_hle`'s placement module). Everything else the layer starts - the
//! pipeline workers, the shadow wide-refresh workers, the DirectStorage
//! workers, the reaper - normally runs on every processor the process was
//! started with, so on a sampler those pools are seen competing with the
//! title on the same few physical cores while the lesser cores idle.
//!
//! [`pin_current_thread_to_lesser_cores`] is called once, as each such
//! background thread starts, and binds that thread - only that thread - to
//! the processors of the host's cores below its fastest efficiency class
//! ([`lesser_cores_mask`]). It never touches a title thread or a frame
//! thread: those callers do not call it, and the shadow workers call it
//! after the frame-thread binding that runs first.
//!
//! Safety, in order:
//! - Not Windows, `LARP_WORKER_PLACEMENT=off`, a host whose cores are all
//!   one class, a host described in more than one processor group, or a
//!   failed topology query: nothing is pinned, ever. There is deliberately
//!   no fallback to guessing processor numbers: logical numbering is not
//!   guaranteed to put the lesser cores last, so a guess could pin workers
//!   onto the title's cores.
//! - A thread affinity mask must lie inside its process's mask. If the
//!   lesser cores are already inside the process mask (an all-cores
//!   launcher), the thread is bound straight to them.
//! - If a launcher started the process on the better cores only, the
//!   lesser mask lies wholly outside the process mask and the thread bind
//!   would be refused. Once per process the process mask is then widened
//!   to include the lesser cores (unless `LARP_CORES=free` was asked for),
//!   the widening is logged, and the calling thread is bound. Widening
//!   binds nothing: every already-bound thread keeps its mask, and threads
//!   a title image creates keep the placement module's own binding; it
//!   only makes the lesser cores available to the scheduler for threads
//!   nobody has placed.
//! - If the widening is refused (a job object, a host that will not), or
//!   the host will not say the process mask, the thread keeps the process
//!   mask: the pools run where they ran before this existed.

use std::sync::OnceLock;

/// The mask of the host's processors that are not of its fastest core
/// class, in processor group 0: on the i5-13400 this is `0xF000` (the four
/// efficiency cores, processors 12 to 15). `None` where there is no such
/// class, the host is not described in one group, the query fails, or
/// `LARP_WORKER_PLACEMENT=off` was asked for. Asked once, then kept.
pub fn lesser_cores_mask() -> Option<usize> {
    static LESSER: OnceLock<Option<usize>> = OnceLock::new();
    *LESSER.get_or_init(|| {
        if std::env::var("LARP_WORKER_PLACEMENT").ok().as_deref().map(str::trim) == Some("off") {
            None
        } else {
            imp::lesser()
        }
    })
}

/// Binds the calling thread to [`lesser_cores_mask`], widening the process
/// mask once if a launcher excluded those processors from it (the module's
/// text). A no-op where there is nothing to bind to or the host refuses;
/// never fails the caller.
pub fn pin_current_thread_to_lesser_cores() {
    imp::pin();
}

/// Puts the calling thread back on every processor of the process: for a
/// background thread bound by [`pin_current_thread_to_lesser_cores`] whose
/// next piece of work is urgent (a pipeline a draw waits for, or the
/// compile while the title is held at its menu and the better cores idle),
/// so the scheduler may run it on a faster core. A no-op where nothing was
/// ever bound or the host refuses; never fails the caller.
pub fn unpin_current_thread() {
    imp::unpin();
}

/// The lesser mask out of `(efficiency class, processors)` per core: every
/// class below the fastest, or `None` where the host has one class (or no
/// core names a processor).
fn mask_below_fastest(cores: &[(u8, usize)]) -> Option<usize> {
    let fastest = cores.iter().map(|core| core.0).max()?;
    let mask = cores
        .iter()
        .filter(|core| core.0 < fastest && core.1 != 0)
        .fold(0usize, |all, core| all | core.1);
    (mask != 0).then_some(mask)
}

#[cfg(windows)]
mod imp {
    use super::mask_below_fastest;
    use std::sync::OnceLock;
    use windows_sys::Win32::System::SystemInformation::{
        GetLogicalProcessorInformationEx, RelationProcessorCore, SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
    };
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetCurrentThread, GetProcessAffinityMask, SetProcessAffinityMask,
        SetThreadAffinityMask,
    };

    /// `RelationProcessorCore` entries, as `(efficiency class, mask)` per
    /// core in group 0; `None` where the host would not describe itself,
    /// or describes its processors in more than one group.
    fn classed_cores() -> Option<Vec<(u8, usize)>> {
        // SAFETY: plain queries on buffers this function owns. The size is
        // asked for first (it comes back in `len`), then the entries are
        // walked by each entry's own `size`, copying the fields this
        // module reads; a malformed walk gives up rather than guessing.
        unsafe {
            let mut len = 0u32;
            let _ = GetLogicalProcessorInformationEx(RelationProcessorCore, std::ptr::null_mut(), &mut len);
            if len == 0 {
                return None;
            }
            let mut words = vec![0u64; len.div_ceil(8) as usize];
            let buffer = words.as_mut_ptr().cast::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>();
            if GetLogicalProcessorInformationEx(RelationProcessorCore, buffer, &mut len) == 0 {
                return None;
            }
            let total = len as usize;
            let mut cores = Vec::new();
            let mut at = 0usize;
            while at + 8 <= total {
                let entry = buffer.byte_add(at);
                let size = (*entry).Size as usize;
                if size < 8 || at + size > total {
                    return None;
                }
                if (*entry).Relationship == RelationProcessorCore {
                    let processor = (*entry).Anonymous.Processor;
                    if processor.GroupCount != 1 || processor.GroupMask[0].Group != 0 {
                        return None;
                    }
                    if processor.GroupMask[0].Mask != 0 {
                        cores.push((processor.EfficiencyClass, processor.GroupMask[0].Mask));
                    }
                }
                at += size;
            }
            Some(cores)
        }
    }

    pub(super) fn lesser() -> Option<usize> {
        mask_below_fastest(&classed_cores()?)
    }

    /// Whether the process mask was widened to include the lesser cores,
    /// asked once: under `LARP_CORES=free` nothing is widened (the user
    /// asked for no placement), and a mask reaching outside the system
    /// mask is refused rather than handed to the host.
    fn widened(process_mask: usize, lesser: usize, system_mask: usize) -> bool {
        static WIDENED: OnceLock<bool> = OnceLock::new();
        *WIDENED.get_or_init(|| {
            if std::env::var("LARP_CORES").ok().as_deref().map(str::trim) == Some("free") {
                return false;
            }
            let widened = process_mask | lesser;
            // SAFETY: a plain call on our own process; the mask handed over
            // is the current one with the lesser cores added, none outside
            // the system's.
            let done = widened & !system_mask == 0
                && unsafe { SetProcessAffinityMask(GetCurrentProcess(), widened) } != 0;
            if done {
                tracing::info!(
                    from = format!("{process_mask:#x}"),
                    to = format!("{widened:#x}"),
                    "worker placement: the process was started without the host's lesser cores, so its \
                     processors were widened to include them; no thread is bound by this, the background \
                     pools bind themselves to the lesser cores as they start (LARP_WORKER_PLACEMENT=off \
                     turns this off)"
                );
            }
            done
        })
    }

    pub(super) fn pin() {
        let Some(lesser) = super::lesser_cores_mask() else { return };
        // SAFETY: plain queries and binds on this thread and the process.
        // Every refusal (a nonzero result is a previous mask, zero is a
        // refusal) leaves this thread on the process mask, as it was.
        unsafe {
            let (mut process_mask, mut system_mask) = (0usize, 0usize);
            if GetProcessAffinityMask(GetCurrentProcess(), &mut process_mask, &mut system_mask) == 0 {
                return;
            }
            let target = match lesser & process_mask {
                0 if widened(process_mask, lesser, system_mask) => lesser,
                0 => return,
                inside => inside,
            };
            if SetThreadAffinityMask(GetCurrentThread(), target) != 0 {
                static SAID: OnceLock<()> = OnceLock::new();
                let _ = SAID.get_or_init(|| {
                    tracing::info!(
                        mask = format!("{target:#x}"),
                        "worker placement: the layer's background pools are bound to the host's lesser cores as they start"
                    );
                });
            } else {
                static SAID: OnceLock<()> = OnceLock::new();
                let _ = SAID.get_or_init(|| {
                    tracing::warn!(
                        error = %std::io::Error::last_os_error(),
                        "worker placement: the host refused to bind a background pool thread to the lesser cores; it runs on the process's processors"
                    );
                });
            }
        }
    }

    pub(super) fn unpin() {
        if super::lesser_cores_mask().is_none() {
            return;
        }
        // SAFETY: plain queries and binds on this thread and the process; a
        // refusal leaves the thread's mask as it was.
        unsafe {
            let (mut process_mask, mut system_mask) = (0usize, 0usize);
            if GetProcessAffinityMask(GetCurrentProcess(), &mut process_mask, &mut system_mask) == 0 || process_mask == 0
            {
                return;
            }
            let _ = SetThreadAffinityMask(GetCurrentThread(), process_mask);
        }
    }
}

#[cfg(not(windows))]
mod imp {
    pub(super) fn lesser() -> Option<usize> {
        None
    }

    pub(super) fn pin() {}

    pub(super) fn unpin() {}
}

#[cfg(test)]
mod tests {
    use super::mask_below_fastest;

    #[test]
    fn hybrid_host() {
        // Efficiency class 2 (the better cores) and 1, as on an i5-13400:
        // six two-thread performance cores, four efficiency cores.
        let cores = [(2, 0x0FFF), (1, 0xF000)];
        assert_eq!(mask_below_fastest(&cores), Some(0xF000));
        // Per-core entries, in any order, union to the same mask.
        let each = [(1, 0x1000), (2, 0x0003), (1, 0x2000), (2, 0x000C), (1, 0x4000), (1, 0x8000)];
        assert_eq!(mask_below_fastest(&each), Some(0xF000));
    }

    #[test]
    fn uniform_or_empty_host() {
        assert_eq!(mask_below_fastest(&[(1, 0xFFFF)]), None);
        assert_eq!(mask_below_fastest(&[]), None);
        // A lesser class naming no processor binds nothing.
        assert_eq!(mask_below_fastest(&[(2, 0xFFFF), (1, 0)]), None);
    }

    #[test]
    fn every_class_below_the_fastest() {
        let cores = [(3, 0x003F), (2, 0x00C0), (1, 0xFF00)];
        assert_eq!(mask_below_fastest(&cores), Some(0xFFC0));
    }
}
