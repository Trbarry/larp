//! Environment-variable feature flags for GPU CPU-overhead optimizations.
//! Every optimization defaults to ON; set `<FLAG>=0` or `<FLAG>=off` to
//! disable it for A/B testing without rebuilding. To measure one in a single
//! run, name it in `LARP_AB` (see `crate::ab`): it then flips on and off
//! while the title runs.

use std::sync::OnceLock;

#[inline]
pub(crate) fn env_bool(cell: &OnceLock<bool>, var: &str, label: &str) -> bool {
    if let Some(on) = crate::ab::pick(var) {
        return on;
    }
    *cell.get_or_init(|| {
        let on = flag_on(std::env::var_os(var).as_deref());
        tracing::info!(on, "perf: {label} ({var})");
        on
    })
}

/// Whether a flag's value leaves its optimization on: unset, or anything but
/// `0` / `off`. The value is trimmed first: `set LARP_OPT_COPY_BATCH=0 ` in a
/// `.cmd` keeps the space, and the switch must still turn the path off.
fn flag_on(value: Option<&std::ffi::OsStr>) -> bool {
    value
        .and_then(|v| v.to_str())
        .map(str::trim)
        .is_none_or(|v| v != "0" && !v.eq_ignore_ascii_case("off"))
}

/// [`env_bool`] for an optimization that is off unless asked for: set and
/// not `0` / `off`.
#[inline]
pub(crate) fn env_bool_opt_in(cell: &OnceLock<bool>, var: &str, label: &str) -> bool {
    *cell.get_or_init(|| {
        let on = flag_opted_in(std::env::var_os(var).as_deref());
        tracing::info!(on, "perf: {label} ({var}, off unless set)");
        on
    })
}

/// Whether an opt-in flag's value turns its optimization on: set, not empty,
/// and not `0` / `off`.
fn flag_opted_in(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| flag_on(Some(v)) && !v.to_str().is_some_and(|v| v.trim().is_empty()))
}

/// Submissions, signals, waits and presents on the title's queues go to a
/// worker thread of their own (`larp-queue`, `crate::queue`), in the order
/// they were made, and the title's call returns at once: the submission's
/// preparing (`Host::submit`) no longer holds the title's submitting
/// thread. Off unless `LARP_ASYNC_SUBMIT` is set (and not 0).
#[inline]
pub(crate) fn opt_async_submit() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_opt_in(
        &ON,
        "LARP_ASYNC_SUBMIT",
        "async strict-FIFO larp-queue submission worker",
    )
}

#[inline]
pub(crate) fn fast_heap_tables() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_FAST_HEAP_TABLES", "fast heap table cache")
}

#[inline]
pub(crate) fn opt_copy_batch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_COPY_BATCH", "copy-upload batching & coalescing")
}

#[inline]
pub(crate) fn opt_view_mirror() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_VIEW_MIRROR", "descriptor view mirror fast path")
}

#[inline]
pub(crate) fn opt_list_reuse() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_LIST_REUSE", "command-list reset/recycle fast path")
}

#[inline]
pub(crate) fn opt_release_held() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_RELEASE_HELD",
        "non-blocking release_held + bounded COM reaper",
    )
}

/// The copy queue's uploads queued before a submission is prepared go to
/// the copy queue, signalled, at the start of its preparing
/// (`crate::host`, `Host::submit`), not only once it is prepared.
#[inline]
pub(crate) fn opt_early_copy_flush() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_EARLY_COPY_FLUSH",
        "early copy-queue submission & immediate copy_fence signal",
    )
}

/// An announcement's bytes are taken with the fed heap's lock let go
/// (`crate::heapfeed`, `Feed`), not under it.
#[inline]
pub(crate) fn opt_feed_unlocked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_FEED_UNLOCKED",
        "heap bytes taken with the feed's lock let go",
    )
}

/// The direct feed (`crate::heapfeed`, `LARP_FEED_DIRECT`) keeps writes
/// over the same bytes apart by their byte ranges, registered in flight
/// under short locks, and copies with no lock held: writes to different
/// bytes of the same 64 KB no longer wait for each other's copies (off: one
/// lock per 64 KB stripe held across each copy).
#[inline]
pub(crate) fn opt_feed_ranges() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_FEED_RANGES",
        "direct heap feed: writes kept apart by byte range, copied with no lock held",
    )
}

/// perso 2026-12-07: the bind fast path's key (`draw::BindCache`) reuses
/// its buffers from bind to bind instead of allocating two vectors (and
/// each root's constants) per draw.
#[inline]
pub(crate) fn opt_bind_reuse() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_BIND_REUSE", "bind cache key buffers reused")
}

/// perso 2026-12-07: a bind's root views (`draw::State::bind`) take no
/// count on the host copy they find (the memo's lent answer, as root
/// constant views already did: the fed heap's one copy is every recording
/// thread's), make no call into the host for a copy's GPU base (the copy
/// keeps it), and give a view in a block the list handed out without a
/// count on the block's buffer (one look through the blocks, not two).
#[inline]
pub(crate) fn opt_bind_refs() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_BIND_REFS", "bind root views: no copy counts, no host calls for bases")
}

/// perso 2026-12-07: a bind that sets a pipeline skips the list's lock
/// (`HostList::keep_pair`) when that list (by its number since its reset)
/// already keeps the pipeline and its root signature.
#[inline]
pub(crate) fn opt_bind_kept() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_BIND_KEPT", "bind: pipelines the list keeps already, no lock")
}

/// perso 2026-12-07: whether every persistent table list of a state is
/// settled (`draw::State::bind_builts_settled`) is kept up to date from
/// the lists a bind touched, not found by a walk of them all at every
/// bind; and a bind's eligibility for the fast path looks at its stages
/// before the lists.
#[inline]
pub(crate) fn opt_bind_settled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_BIND_SETTLED", "bind fast path: persistent lists' settledness tracked")
}

/// A table list's build reads each entry's record once for its two looks
/// (`crate::draw`'s `bytes_word` and `list_entry`), and takes whether a
/// staged view is of a texture from the key it was found by
/// (`crate::descriptor::stage::Taken::is_texture`) with no look at the view.
#[inline]
pub(crate) fn opt_list_one_look() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_LIST_ONE_LOOK",
        "table list entries: one record read, texture flag from the key",
    )
}

/// A table list's entry whose record names no staged view (a constant
/// view, a slot with no view, a view of another heap's) is looked up from
/// the words the build read of its record (`crate::descriptor::Look`), not
/// read again from its slot and stripe; so is an owed entry's at a later
/// bind (`crate::draw`'s `read_entry`). Used with
/// [`opt_list_one_look`] on only (off: the record read again, as before).
#[inline]
pub(crate) fn opt_record_once() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_RECORD_ONCE",
        "table list entries: a record naming no staged view looked up from the build's read",
    )
}

/// `crate::draw`'s `stage_lists` keeps the vectors of a table's entries
/// read through views of their bytes and of its unsigned twins' kinds from
/// bind to bind instead of allocating them where a table has any (port of
/// upstream PR #2606's stage_lists part).
#[inline]
pub(crate) fn opt_list_scratch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_LIST_SCRATCH", "table lists: per-table scratch vectors reused")
}

/// A bind whose pipeline, roots and heaps can never take the bind fast
/// path (`crate::draw`'s `BindCache`: a stage that reads title memory by
/// address, a sampler table, a half view's twin...) reads no key for it
/// and does not look over its table lists for one: those reads could only
/// miss, and nothing stored them (off: read at every bind, as before).
#[inline]
pub(crate) fn opt_bind_shape() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_BIND_SHAPE",
        "binds that can never take the fast path: no key read, no list scan",
    )
}

/// `crate::titleviews::shown` answers from the lock-free copy of the views'
/// spans before taking the views' lock (off: the lock every time).
#[inline]
pub(crate) fn opt_shown_cache() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_SHOWN_CACHE", "title views shown: lock-free span cache")
}

/// `crate::descriptor::stage` `changed` skips a frame's set whose range
/// filter says no range of it meets the change (off: every set looked in).
#[inline]
pub(crate) fn opt_stage_filter() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_STAGE_FILTER", "staged descriptor sets: range filter skips")
}

/// A title barrier call's textures are told to the list under one take of
/// its locks, and its global barriers recorded each once
/// (`crate::barriers` `title_groups`).
#[inline]
pub(crate) fn opt_barrier_batch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_BARRIER_BATCH",
        "title barrier calls: textures told in one batch, duplicate global barriers dropped",
    )
}

#[inline]
pub(crate) fn opt_skip_untouched_lists() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_SKIP_UNTOUCHED_LISTS",
        "skip submitting untouched title command lists",
    )
}

/// The layer's helper lists ahead of an asynchronous graphics submission
/// (`object_send`, `mips_send`, `texture_drain`, the readback objects' bytes
/// up) go to the card in the submission's own `ExecuteCommandLists`, in
/// front of its lists, not each in a call of its own
/// (`crate::host` `PreludeSends`; port of larpcity/larp#2581, its switch
/// name kept). Off unless `LARP_COALESCE_SENDS` is set: it moves those
/// copies later on the queue (behind the copy queue's wait, at the end of
/// the preparing) and puts barriers where the call boundary ordered them.
#[inline]
pub(crate) fn opt_coalesce_sends() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_opt_in(
        &ON,
        "LARP_COALESCE_SENDS",
        "helper lists ahead of a graphics submission sent in its ExecuteCommandLists",
    )
}

/// perso 2026-12-07: the relay (`crate::host` `relay_take`) lands the
/// first segment of what the card has run (flights, then the fence values
/// and bottom-of-pipe writes behind them) on its own when its flights copy
/// nothing back, so the title is told without waiting for the copy-backs
/// of flights the card ran after them.
#[inline]
pub(crate) fn opt_relay_early_tell() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_RELAY_EARLY_TELL",
        "relay: fences and writes behind flights with nothing to copy back told before later flights' copy-backs",
    )
}

/// perso 2026-12-07: the relay lands every segment on its own, copy-backs
/// included (`crate::host` `relay_take`): what is told behind a flight
/// never waits for a later flight's copy-back, at the cost of comparing
/// twice ranges two segments' flights both declared. Off unless set.
#[inline]
pub(crate) fn opt_relay_tell_split() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_opt_in(
        &ON,
        "LARP_RELAY_TELL_SPLIT",
        "relay: every segment of the line landed on its own, copy-backs included",
    )
}

/// Opt-in (`LARP_DEFER_RECORD`; port of upstream PR #2766): the title's
/// commands go through a queue on their list (`crate::list::with_state`)
/// before they reach the host list. `1`/`on`: the queue runs at once, on
/// the title's thread; `2`/`lazy`: it runs only when something reads the
/// host list (a barrier, a copy, the close), still on the title's thread;
/// `3`/`worker`: it runs on a pool of workers (`LARP_DEFER_WORKERS`, 4 by
/// default). Off (unset or any other value): every command is recorded on
/// the title's thread as it is called, exactly as before.
pub(crate) fn defer_mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = defer_mode_of(std::env::var("LARP_DEFER_RECORD").ok().as_deref());
        tracing::info!(
            on = mode != 0,
            mode,
            "perf: title commands through a queue on their list (LARP_DEFER_RECORD, off unless set; 1 at once, 2 lazy, 3 workers)"
        );
        mode
    })
}

/// `LARP_DEFER_RECORD`'s value as a mode: 0 off (unset or anything else),
/// 1 at once, 2 lazy, 3 workers; trimmed and case-blind like the other flags.
fn defer_mode_of(value: Option<&str>) -> u8 {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "on") => 1,
        Some("2" | "lazy") => 2,
        Some("3" | "worker") => 3,
        _ => 0,
    }
}

#[inline]
pub(crate) fn defer_record() -> bool {
    defer_mode() != 0
}

/// `worker`: the queues run on workers of their own (`crate::list`); the
/// title waits only where it reads a list (a barrier, a copy, the
/// submission).
#[inline]
pub(crate) fn defer_worker() -> bool {
    defer_mode() == 3
}

/// The title's frame interval set again at the value the clock has leaves
/// the clock's ticks where they are (`crate::frame`, `set_interval`)
/// instead of starting it anew from that moment.
#[inline]
pub(crate) fn keep_frame_clock() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_KEEP_FRAME_CLOCK", "frame clock kept when the title sets the same interval again")
}

#[cfg(test)]
mod tests {
    use super::{defer_mode_of, flag_on};
    use std::ffi::OsStr;

    #[test]
    fn defer_record_modes_and_off_by_default() {
        for (v, mode) in [
            (None, 0),
            (Some(""), 0),
            (Some("0"), 0),
            (Some("off"), 0),
            (Some("yes"), 0),
            (Some("1"), 1),
            (Some("on"), 1),
            (Some("2"), 2),
            (Some(" Lazy "), 2),
            (Some("3"), 3),
            (Some("WORKER\r\n"), 3),
        ] {
            assert_eq!(defer_mode_of(v), mode, "{v:?}");
        }
    }

    #[test]
    fn unset_or_other_values_leave_the_optimization_on() {
        assert!(flag_on(None));
        assert!(flag_on(Some(OsStr::new("1"))));
        assert!(flag_on(Some(OsStr::new("on"))));
        assert!(flag_on(Some(OsStr::new(""))));
    }

    #[test]
    fn zero_or_off_turn_it_off_even_with_spaces() {
        for v in ["0", "off", "OFF", "Off", "0 ", " 0", "off ", "\t0\r\n"] {
            assert!(
                !flag_on(Some(OsStr::new(v))),
                "{v:?} should turn the flag off"
            );
        }
    }

    #[test]
    fn opt_in_flags_are_off_unless_set_to_something_but_zero() {
        use super::flag_opted_in;
        assert!(!flag_opted_in(None));
        for v in ["", " ", "0", "off", " OFF "] {
            assert!(!flag_opted_in(Some(OsStr::new(v))), "{v:?} should leave it off");
        }
        for v in ["1", "on", "yes", " 1 "] {
            assert!(flag_opted_in(Some(OsStr::new(v))), "{v:?} should turn it on");
        }
    }
}
