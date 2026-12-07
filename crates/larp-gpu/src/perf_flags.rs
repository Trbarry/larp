//! Environment-variable feature flags for GPU CPU-overhead optimizations.
//! Every optimization defaults to ON; set `<FLAG>=0` or `<FLAG>=off` to
//! disable it for A/B testing without rebuilding.

use std::sync::OnceLock;

#[inline]
pub(crate) fn env_bool(cell: &OnceLock<bool>, var: &str, label: &str) -> bool {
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

/// perso 2026-12-07: the bind fast path's key (`draw::BindCache`) reuses
/// its buffers from bind to bind instead of allocating two vectors (and
/// each root's constants) per draw.
#[inline]
pub(crate) fn opt_bind_reuse() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_BIND_REUSE", "bind cache key buffers reused")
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

#[cfg(test)]
mod tests {
    use super::flag_on;
    use std::ffi::OsStr;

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
}
