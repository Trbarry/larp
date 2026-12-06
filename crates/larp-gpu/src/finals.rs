//! Final ranges of title memory: bytes the title said, through one of its
//! own calls, it will not write until a later call of its own says
//! otherwise. Host copies take them once per generation and then neither
//! ask the write watch or the guards about them nor copy them again.
//!
//! Each class of final range has its own title events (the front end's
//! detours) and its own counts; the mechanism is this one:
//!
//! - [`Class::Streamed`] (`crate::streamed`): a streamed resource's
//!   physical chunks, from their placement to their release.
//! - [`Class::WcHeap`] (`crate::wcheap`): a buffer of the title's
//!   write-combined heap, from the end of a write lock (or
//!   its creation with initial data) to the next lock, its release, or a
//!   fresh allocation over it.
//!
//! A final range has a generation no other range has had. A new event over
//! a final range replaces it; the class's own ends end it. A host copy of
//! title memory (`crate::shadow::Shadow`) takes the bytes of a final range
//! from title memory once per generation, and from then on neither asks the
//! write watch or the guards about them nor copies them again
//! ([`refresh`]). Outside final ranges, and for a range that stopped being
//! final, everything is as before.
//!
//! **The layer's own writes.** The title's statements are about its CPU.
//! The layer writes title memory too: a storage read it performs, a title
//! copy it carries out in title memory, what shaders wrote put back after a
//! submission. A final range such a write touches stops being final before
//! the write ([`written`]), and the write watch and the guards cover it as
//! before.
//!
//! Diagnostics builds count all of it per class in the frame lines
//! ([`report`]) and, with the class's check switch, check the title's
//! statement: a checksum of each final range's title bytes is taken at its
//! first copy, and each time a copy of it is passed over (once a frame per
//! range), and when a lock of the title's opens over it, the title's bytes
//! are checksummed again; a difference is counted and said once per range,
//! with the title's callers of the event that made the range final.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Arc, Mutex, RwLock};

/// The classes of final ranges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Class {
    /// A streamed resource's physical chunk (`crate::streamed`).
    Streamed = 0,
    /// A buffer of the write-combined heap (`crate::wcheap`).
    WcHeap = 1,
}

#[cfg(feature = "diagnostics")]
pub(crate) const CLASSES: usize = 2;

/// A final range: title addresses `[start, end)` (for a streamed chunk the
/// address the GPU is given).
pub(crate) struct Final {
    pub(crate) start: usize,
    pub(crate) end: usize,
    /// No other range has had it.
    pub(crate) generation: u64,
    pub(crate) class: Class,
    /// Where the class's title calls name it: a streamed chunk's address in
    /// window A; a write-combined buffer's memory (its allocation, which a
    /// release names).
    pub(crate) origin: usize,
    /// Which title event made it final (diagnostics: the check says it).
    #[cfg(feature = "diagnostics")]
    pub(crate) how: &'static str,
    /// The title's frames above that event (diagnostics, with the class's
    /// check switch: the check says them).
    #[cfg(feature = "diagnostics")]
    chain: [u64; crate::writers::DEPTH],
    #[cfg(feature = "diagnostics")]
    check: check::State,
}

/// Final ranges by start; they never overlap.
static FINALS: RwLock<BTreeMap<usize, Arc<Final>>> = RwLock::new(BTreeMap::new());
/// The lowest start and highest end any final range had (never narrowed):
/// most ranges asked about lie outside, and are answered without a lock.
///
/// Published under a conservative seqlock (`SPAN_SEQ`):
/// - Writers always hold `FINALS.write()`, serializing all `SPAN` updates.
/// - Before `make()` inserts into `FINALS`, [`widen_span`] bumps `SPAN_SEQ` to
///   odd, writes the widened `SPAN[0]`/`SPAN[1]` bounds (`Release`), and bumps
///   `SPAN_SEQ` to even (`Release`).
/// - [`touches`] reads `s1 = SPAN_SEQ.load(Acquire)`; if odd, it conservatively
///   returns `true` without spinning. Otherwise it loads `SPAN[0]` and `SPAN[1]`
///   (`Acquire`) and re-checks `s2 = SPAN_SEQ.load(Acquire)`; if `s1 != s2`, it
///   conservatively returns `true`. Thus a reader can never observe a torn
///   `(new_min, old_max)` pair and produce a false negative in `end()`/`in_class()`.
static SPAN_SEQ: AtomicU64 = AtomicU64::new(0);
static SPAN: [AtomicUsize; 2] = [AtomicUsize::new(usize::MAX), AtomicUsize::new(0)];
static GENERATION: AtomicU64 = AtomicU64::new(1);

fn finals() -> std::sync::RwLockReadGuard<'static, BTreeMap<usize, Arc<Final>>> {
    FINALS.read().unwrap_or_else(|e| e.into_inner())
}

fn finals_mut() -> std::sync::RwLockWriteGuard<'static, BTreeMap<usize, Arc<Final>>> {
    FINALS.write().unwrap_or_else(|e| e.into_inner())
}

/// Widens the monotone enclosing [`SPAN`] bounds to cover `[start, end)`.
/// Caller must hold `FINALS.write()` so all writers are serialized.
#[inline]
fn widen_span(start: usize, end: usize) {
    let cur_lo = SPAN[0].load(Relaxed);
    let cur_hi = SPAN[1].load(Relaxed);
    if start >= cur_lo && end <= cur_hi {
        return;
    }
    let seq = SPAN_SEQ.load(Relaxed);
    debug_assert_eq!(seq & 1, 0, "SPAN_SEQ must be even when FINALS.write() is held");
    // Odd version signals a widening in progress; concurrent `touches()` returns
    // `true` conservatively and synchronizes on `FINALS.read()`.
    SPAN_SEQ.store(seq.wrapping_add(1), Release);
    if start < cur_lo {
        SPAN[0].store(start, Release);
    }
    if end > cur_hi {
        SPAN[1].store(end, Release);
    }
    // Even version publishes both bounds atomically as a coherent snapshot.
    SPAN_SEQ.store(seq.wrapping_add(2), Release);
}

/// Whether `[from, to)` may share a byte with a final range. No lock.
/// Never produces a false negative: returns `true` conservatively if a writer
/// is concurrently widening [`SPAN`].
#[inline]
pub(crate) fn touches(from: usize, to: usize) -> bool {
    if from >= to {
        return false;
    }
    let s1 = SPAN_SEQ.load(Acquire);
    if s1 & 1 != 0 {
        return true;
    }
    let lo = SPAN[0].load(Acquire);
    let hi = SPAN[1].load(Acquire);
    if SPAN_SEQ.load(Acquire) != s1 {
        return true;
    }
    from < hi && to > lo
}

/// Whether any final range in `map` shares a byte with `[from, to)`.
/// Because ranges never overlap, their ends rise strictly with their starts,
/// so checking the last entry starting before `to` suffices in O(log N).
#[inline]
fn any_overlapping(map: &BTreeMap<usize, Arc<Final>>, from: usize, to: usize) -> bool {
    from < to && map.range(..to).next_back().is_some_and(|(_, f)| f.end > from)
}

/// The final ranges sharing a byte with `[from, to)`, in address order.
#[cfg(feature = "diagnostics")]
fn overlapping(map: &BTreeMap<usize, Arc<Final>>, from: usize, to: usize) -> Vec<Arc<Final>> {
    // Ranges do not overlap, so their ends rise with their starts.
    let mut v: Vec<Arc<Final>> =
        map.range(..to).rev().take_while(|(_, f)| f.end > from).map(|(_, f)| f.clone()).collect();
    v.reverse();
    v
}

/// Inline storage for 1 overlapping final range (the common case in
/// [`refresh`]) so steady-state refreshes allocate nothing on the heap.
enum SmallFinals {
    One(Arc<Final>),
    Many(Vec<Arc<Final>>),
}

impl SmallFinals {
    #[inline]
    fn as_slice(&self) -> &[Arc<Final>] {
        match self {
            SmallFinals::One(f) => std::slice::from_ref(f),
            SmallFinals::Many(v) => v.as_slice(),
        }
    }
}

/// Like [`overlapping`], avoiding heap allocation when 0 or 1 range overlaps.
fn overlapping_small(map: &BTreeMap<usize, Arc<Final>>, from: usize, to: usize) -> Option<SmallFinals> {
    if from >= to {
        return None;
    }
    let mut iter = map.range(..to).rev().take_while(|(_, f)| f.end > from);
    let first = iter.next()?.1.clone();
    let Some((_, second)) = iter.next() else {
        return Some(SmallFinals::One(first));
    };
    let mut v = Vec::with_capacity(4);
    v.push(first);
    v.push(second.clone());
    v.extend(iter.map(|(_, f)| f.clone()));
    v.reverse();
    Some(SmallFinals::Many(v))
}

/// Whether the byte at `at` lies in a final range of `class`.
pub(crate) fn in_class(class: Class, at: usize) -> bool {
    let end = at.saturating_add(1);
    if !touches(at, end) {
        return false;
    }
    finals()
        .range(..=at)
        .next_back()
        .is_some_and(|(_, f)| f.end > at && f.class == class)
}

/// The final ranges sharing a byte with `[from, to)`, in address order
/// (diagnostics: the write-combined heap's refreshes are classified by
/// them).
#[cfg(feature = "diagnostics")]
pub(crate) fn meeting(from: usize, to: usize) -> Vec<Arc<Final>> {
    if !touches(from, to) {
        return Vec::new();
    }
    overlapping(&finals(), from, to)
}

/// Why final ranges stopped being final.
#[derive(Clone, Copy)]
#[repr(u8)]
pub(crate) enum Ended {
    /// An event of the title's over them (counted only).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    Replaced,
    /// `xmem_stream_free_single_chunk_q`.
    Released,
    /// `xmem_resource_map_release_q`: a tiny chunk, or a map going back
    /// whole.
    ReleasedInMap,
    /// A write of ours that puts what shaders wrote back into title memory.
    CopiedBack,
    /// Any other write of ours: a storage read, a title copy carried out
    /// in title memory.
    Written,
    /// A write lock of the title's opened over them (`tex_lock`).
    LockOpened,
    /// The buffer's memory went back to the heap (`gbuf_release_parts`).
    BufferReleased,
    /// A buffer's fresh allocation over them (`gbuf_create_resource`
    /// without initial data).
    Allocated,
}

#[cfg(feature = "diagnostics")]
pub(crate) const ENDS: usize = 8;

/// Takes the final ranges sharing a byte with `[from, to)` out of the
/// registry and counts them under `why`.
fn end_in(map: &mut BTreeMap<usize, Arc<Final>>, from: usize, to: usize, why: Ended) {
    if from >= to {
        return;
    }
    let mut iter = map.range(..to).rev().take_while(|(_, f)| f.end > from);
    let Some((&first, _)) = iter.next() else {
        return;
    };
    let second = iter.next().map(|(&s, _)| s);
    if second.is_none() {
        if let Some(removed) = map.remove(&first) {
            gone_one(&removed, why);
        }
        return;
    }
    let mut starts = Vec::with_capacity(4);
    starts.push(first);
    starts.push(second.unwrap());
    starts.extend(iter.map(|(&s, _)| s));
    #[cfg(feature = "diagnostics")]
    starts.reverse();
    for s in starts {
        if let Some(removed) = map.remove(&s) {
            gone_one(&removed, why);
        }
    }
}

/// Diagnostics: `f` stopped being final for `why`.
#[inline]
fn gone_one(f: &Final, why: Ended) {
    #[cfg(feature = "diagnostics")]
    {
        counts::gone(f.class, f.end - f.start);
        counts::ended(f.class, why);
        if f.class == Class::WcHeap && matches!(why, Ended::CopiedBack | Ended::Written) {
            crate::wcheap::ended_by_us(f);
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = (f, why);
}

/// Ends the final ranges sharing a byte with `[from, to)`, counted under
/// `why`; the write lock only if there are any.
pub(crate) fn end(from: usize, to: usize, why: Ended) {
    if !touches(from, to) {
        return;
    }
    // A lock of the title's is open and its pointer not yet back with the
    // title: the last moment the range's bytes are as its event left them.
    #[cfg(feature = "diagnostics")]
    if matches!(why, Ended::LockOpened) {
        let over = overlapping(&finals(), from, to);
        if over.is_empty() {
            return;
        }
        for f in &over {
            check::again(f, "the next lock");
        }
        drop(over);
        end_in(&mut finals_mut(), from, to, why);
        return;
    }
    if !any_overlapping(&finals(), from, to) {
        return;
    }
    end_in(&mut finals_mut(), from, to, why);
}

/// Ends the final ranges of `class` whose origin is `origin`, from `origin`
/// on in address order (a buffer's: they lie in its allocation, which
/// starts at its origin and holds no other buffer's).
pub(crate) fn end_origin(class: Class, origin: usize, why: Ended) {
    if !touches(origin, usize::MAX) {
        return;
    }
    if !finals()
        .range(origin..)
        .next()
        .is_some_and(|(_, f)| f.class == class && f.origin == origin)
    {
        return;
    }
    let mut map = finals_mut();
    let mut iter = map
        .range(origin..)
        .take_while(|(_, f)| f.class == class && f.origin == origin);
    let Some((&first, _)) = iter.next() else {
        return;
    };
    let second = iter.next().map(|(&s, _)| s);
    if second.is_none() {
        let removed = map.remove(&first);
        drop(map);
        if let Some(f) = removed {
            gone_one(&f, why);
        }
        return;
    }
    let mut starts = Vec::with_capacity(4);
    starts.push(first);
    starts.push(second.unwrap());
    starts.extend(iter.map(|(&s, _)| s));
    #[cfg(feature = "diagnostics")]
    {
        let gone: Vec<Arc<Final>> = starts.iter().filter_map(|s| map.remove(s)).collect();
        drop(map);
        for f in &gone {
            gone_one(f, why);
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        for s in starts {
            map.remove(&s);
        }
        let _ = why;
    }
}

/// `[start, end)` is final from now on, of `class`, with a new generation,
/// in place of any final range it overlaps. `how` names the title event
/// (diagnostics). Returns the range's generation.
pub(crate) fn make(class: Class, start: usize, end: usize, origin: usize, how: &'static str) -> u64 {
    let generation = GENERATION.fetch_add(1, Relaxed);
    #[cfg(feature = "diagnostics")]
    let chain = if check::on(class) { crate::writers::title_chain() } else { Default::default() };
    let mut map = finals_mut();
    // Publish widened enclosing bounds under `SPAN_SEQ` before the range is
    // visible in `FINALS`, so no concurrent `end()`/`in_class()` can take a
    // false-negative fast-path exit.
    widen_span(start, end);
    end_in(&mut map, start, end, Ended::Replaced);
    #[cfg(feature = "diagnostics")]
    counts::made(class, end - start);
    #[cfg(not(feature = "diagnostics"))]
    let _ = how;
    map.insert(
        start,
        Arc::new(Final {
            start,
            end,
            generation,
            class,
            origin,
            #[cfg(feature = "diagnostics")]
            how,
            #[cfg(feature = "diagnostics")]
            chain,
            #[cfg(feature = "diagnostics")]
            check: Default::default(),
        }),
    );
    generation
}

/// A write of ours into title memory `[at, at + len)` is about to be made
/// (`crate::watch`: `writing`, `our_write`, `opening`; `crate::host`'s
/// title copies); `copy_back`: it puts what shaders wrote back. What is
/// final there stops being so: the write watch and the guards see the
/// write, as everywhere else. Addresses in the streaming pager's window A
/// are found at their window-B address too.
pub(crate) fn written(at: usize, len: usize, copy_back: bool) {
    if len == 0 {
        return;
    }
    let why = if copy_back { Ended::CopiedBack } else { Ended::Written };
    let to = at.saturating_add(len);
    end(at, to, why);
    if let Some(bound) = crate::streamed::alias(at) {
        end(bound, bound.saturating_add(len), why);
    }
}

/// The runtime changed what title memory `[at, at + len)` shows. The pager
/// unmaps a chunk's pages only after its release, and the runtime's own
/// remapping of a view maps the same pages again at the same addresses:
/// nothing final changes. Counted where it meets a final range (the
/// premise is that no new bytes come of it; the check would see them).
pub(crate) fn remapped(at: usize, len: usize) {
    #[cfg(feature = "diagnostics")]
    if touches(at, at.saturating_add(len)) {
        for f in overlapping(&finals(), at, at.saturating_add(len)) {
            counts::add(f.class, counts::REMAPS, 1);
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = (at, len);
}

/// What a host copy holds of final ranges: per range (by start), its
/// generation and the parts of it copied at that generation, in order and
/// apart.
#[derive(Default)]
pub(crate) struct Held(Mutex<BTreeMap<usize, (u64, Vec<(usize, usize)>)>>);

/// Inserts `[a, b)` into sorted, disjoint `parts` in place, coalescing any
/// touching or overlapping intervals without allocating a temporary `Vec`.
fn insert_merged(parts: &mut Vec<(usize, usize)>, a: usize, b: usize) {
    if a >= b {
        return;
    }
    if let Some(last) = parts.last_mut() {
        if a > last.1 {
            parts.push((a, b));
            return;
        }
        if a >= last.0 {
            last.1 = last.1.max(b);
            return;
        }
    } else {
        parts.push((a, b));
        return;
    }
    // First interval whose end reaches or passes `a`.
    let idx = parts.partition_point(|&(_, y)| y < a);
    let mut lo = a;
    let mut hi = b;
    let mut end_idx = idx;
    while end_idx < parts.len() && parts[end_idx].0 <= hi {
        lo = lo.min(parts[end_idx].0);
        hi = hi.max(parts[end_idx].1);
        end_idx += 1;
    }
    if end_idx == idx {
        parts.insert(idx, (lo, hi));
    } else {
        parts[idx] = (lo, hi);
        if end_idx > idx + 1 {
            parts.drain(idx + 1..end_idx);
        }
    }
}

/// Calls `emit(x, y)` for each sub-range of `[a, b)` not covered by sorted,
/// disjoint `parts`, without allocating.
#[inline]
fn for_each_missing(parts: &[(usize, usize)], a: usize, b: usize, mut emit: impl FnMut(usize, usize)) {
    if a >= b {
        return;
    }
    // Common steady-state hit: the single stored interval covers `[a, b)`.
    if let [(x, y)] = parts
        && *x <= a
        && b <= *y
    {
        return;
    }
    let mut at = a;
    for &(x, y) in parts {
        if y <= at {
            continue;
        }
        if x >= b {
            break;
        }
        if x > at {
            emit(at, x);
        }
        at = at.max(y);
        if at >= b {
            return;
        }
    }
    if at < b {
        emit(at, b);
    }
}

impl Held {
    fn lock(&self) -> std::sync::MutexGuard<'_, BTreeMap<usize, (u64, Vec<(usize, usize)>)>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Marks every uploaded `(a, b, f)` range as held at `f`'s generation under
    /// one lock acquisition, merging intervals in place.
    fn mark_batch(&self, uploaded: &[(usize, usize, &Arc<Final>)]) {
        let mut held = self.lock();
        for &(a, b, f) in uploaded {
            let entry = held.entry(f.start).or_insert_with(|| (f.generation, Vec::new()));
            if entry.0 != f.generation {
                // Another generation took the entry meanwhile: what was copied
                // here is not its bytes.
                continue;
            }
            insert_merged(&mut entry.1, a, b);
        }
    }

    /// Diagnostics: how many bytes of `[a, b)` of `f` the copy holds at
    /// `f`'s generation.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn holds(&self, f: &Final, a: usize, b: usize) -> usize {
        let held = self.lock();
        match held.get(&f.start) {
            Some((generation, parts)) if *generation == f.generation => {
                let mut absent = 0usize;
                for_each_missing(parts, a, b, |x, y| absent += y - x);
                (b - a) - absent
            }
            _ => 0,
        }
    }
}

/// Which reader brings a host copy up to date ([`refresh`]).
#[derive(Clone, Copy)]
pub(crate) enum Path {
    /// A refresh of a buffer's host copy at submission
    /// (`crate::shadow::Shadow::update`).
    Refresh,
    /// A root view taken by the engine's size
    /// (`crate::shadow::Shadow::take_exact`).
    BySize,
}

/// Brings `[from, to)` of a host copy up to date as far as final ranges
/// go: the parts of final ranges the copy does not hold at their current
/// generation are copied with `copy` (from title memory into the copy,
/// returning the bytes it counts) and noted in `held`; the parts it holds
/// are left alone, nothing asked. Returns the parts outside final ranges,
/// in order, for the caller to bring up to date as before, and what `copy`
/// returned in all. `None` if no final range meets `[from, to)`: nothing
/// was done.
pub(crate) fn refresh(
    held: &Held,
    from: usize,
    to: usize,
    path: Path,
    mut copy: impl FnMut(usize, usize) -> usize,
) -> Option<(Vec<(usize, usize)>, usize)> {
    if !touches(from, to) {
        return None;
    }
    let found = overlapping_small(&finals(), from, to)?;
    let finals = found.as_slice();
    let mut plain = Vec::new();
    let mut upload: Vec<(usize, usize, &Arc<Final>)> = Vec::new();
    #[cfg(feature = "diagnostics")]
    let mut passed: Vec<&Arc<Final>> = Vec::new();
    #[cfg(feature = "diagnostics")]
    let mut skipped = [0usize; CLASSES];
    {
        let mut h = held.lock();
        // Entries of ranges no longer final, inside what is asked: gone.
        // Scoped to `from..to` with binary search against sorted `finals`
        // instead of scanning the entire `Held` map.
        let mut stale_first: Option<usize> = None;
        let mut stale_rest: Vec<usize> = Vec::new();
        for (&start, &(generation, _)) in h.range(from..to) {
            let live = finals
                .binary_search_by_key(&start, |f| f.start)
                .is_ok_and(|idx| finals[idx].generation == generation);
            if !live {
                if stale_first.is_none() {
                    stale_first = Some(start);
                } else {
                    stale_rest.push(start);
                }
            }
        }
        if let Some(first) = stale_first {
            h.remove(&first);
            for start in stale_rest {
                h.remove(&start);
            }
        }

        let mut at = from;
        for f in finals {
            let (a, b) = (f.start.max(from), f.end.min(to));
            if at < a {
                plain.push((at, a));
            }
            let entry = h.entry(f.start).or_insert_with(|| (f.generation, Vec::new()));
            if entry.0 != f.generation {
                entry.0 = f.generation;
                entry.1.clear();
            }
            #[cfg(feature = "diagnostics")]
            let mut taking = 0usize;
            for_each_missing(&entry.1, a, b, |x, y| {
                #[cfg(feature = "diagnostics")]
                {
                    taking += y - x;
                }
                upload.push((x, y, f));
            });
            #[cfg(feature = "diagnostics")]
            if taking < b - a {
                skipped[f.class as usize] += b - a - taking;
                passed.push(f);
            }
            at = b;
        }
        if at < to {
            plain.push((at, to));
        }
    }
    let mut copied = 0;
    if !upload.is_empty() {
        for &(a, b, f) in &upload {
            copied += copy(a, b);
            #[cfg(feature = "diagnostics")]
            {
                counts::uploaded(f.class, path, b - a);
                check::taken(f);
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = f;
        }
        held.mark_batch(&upload);
    }
    #[cfg(feature = "diagnostics")]
    {
        let nothing_else = upload.is_empty() && plain.is_empty();
        let mut met = [false; CLASSES];
        for f in finals {
            met[f.class as usize] = true;
        }
        for class in [Class::Streamed, Class::WcHeap] {
            if met[class as usize] {
                counts::skipped(class, path, skipped[class as usize], nothing_else);
            }
        }
        for f in passed {
            check::passed(f);
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = path;
    Some((plain, copied))
}

/// Diagnostics: a root view bound with the engine's size, `[at, at +
/// len)`: counted as lying in one streamed chunk's final range, partly in
/// such ranges, or in none.
#[cfg(feature = "diagnostics")]
pub(crate) fn view_bound(at: usize, len: usize) {
    let end = at.saturating_add(len.max(1));
    let over: Vec<Arc<Final>> = if touches(at, end) {
        overlapping(&finals(), at, end).into_iter().filter(|f| f.class == Class::Streamed).collect()
    } else {
        Vec::new()
    };
    let which = match over.as_slice() {
        [] => counts::VIEWS_OUTSIDE,
        [f] if f.start <= at && end <= f.end => counts::VIEWS_INSIDE,
        _ => counts::VIEWS_PARTLY,
    };
    counts::add(Class::Streamed, which, 1);
}

/// Diagnostics: who reads title memory, as the reader says just before the
/// read ([`reading`]); the reads inside final ranges are counted by it
/// ([`read`]).
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Reader {
    /// Nothing said: fills of list memory, descriptors, compares and
    /// checks of ours.
    Other = 0,
    /// A buffer's refresh as before (pages never copied, said written, not
    /// watched).
    Refresh,
    /// A root view taken by the engine's size.
    BySize,
    /// A final range's one copy.
    Once,
    /// The check's checksums.
    Check,
}

#[cfg(feature = "diagnostics")]
pub(crate) const READERS: usize = 5;

#[cfg(feature = "diagnostics")]
thread_local! {
    static READING: std::cell::Cell<Reader> = const { std::cell::Cell::new(Reader::Other) };
}

/// Diagnostics: the next read of title memory on this thread is made by
/// `reader`.
#[cfg(feature = "diagnostics")]
pub(crate) fn reading(reader: Reader) {
    READING.set(reader);
}

/// Diagnostics: title memory `[from, from + len)` was read (the regions'
/// `read_any`, which every read goes through): the bytes of it inside
/// final ranges are counted by the reader, per class.
#[cfg(feature = "diagnostics")]
pub(crate) fn read(from: usize, len: usize) {
    let reader = READING.replace(Reader::Other);
    let to = from.saturating_add(len);
    if !touches(from, to) {
        return;
    }
    for f in overlapping(&finals(), from, to) {
        counts::add(f.class, counts::READ_INSIDE + reader as usize, (f.end.min(to) - f.start.max(from)) as u64);
    }
}

/// The counts per class, taken by the classes' reports.
#[cfg(feature = "diagnostics")]
pub(crate) mod counts {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use super::{CLASSES, Class, ENDS, Ended, Path, READERS};

    /// Final ranges now and their bytes.
    static NOW: [[AtomicU64; 2]; CLASSES] = [const { [const { AtomicU64::new(0) }; 2] }; CLASSES];

    /// Ranges made final, and their bytes.
    pub(crate) const MADE: usize = 0;
    pub(crate) const MADE_BYTES: usize = 1;
    /// By [`Ended`] ([`ENDS`]).
    pub(crate) const ENDED: usize = 2;
    pub(crate) const REMAPS: usize = ENDED + ENDS;
    /// By [`Path`] (two): pieces passed over, their bytes, refreshes
    /// passed over whole (nothing asked, nothing copied); uploads and
    /// their bytes.
    pub(crate) const SKIPS: usize = REMAPS + 1;
    pub(crate) const SKIP_BYTES: usize = SKIPS + 2;
    pub(crate) const SKIPPED_WHOLE: usize = SKIP_BYTES + 2;
    pub(crate) const UPLOADS: usize = SKIPPED_WHOLE + 2;
    pub(crate) const UPLOAD_BYTES: usize = UPLOADS + 2;
    pub(crate) const VIEWS_INSIDE: usize = UPLOAD_BYTES + 2;
    pub(crate) const VIEWS_PARTLY: usize = VIEWS_INSIDE + 1;
    pub(crate) const VIEWS_OUTSIDE: usize = VIEWS_PARTLY + 1;
    /// Bytes read inside final ranges, by `Reader` ([`READERS`]).
    pub(crate) const READ_INSIDE: usize = VIEWS_OUTSIDE + 1;
    pub(crate) const CHECKS: usize = READ_INSIDE + READERS;
    pub(crate) const CHECK_BYTES: usize = CHECKS + 1;
    pub(crate) const N: usize = CHECK_BYTES + 1;

    /// Per frame (taken at each report).
    static FRAME: [[AtomicU64; N]; CLASSES] = [const { [const { AtomicU64::new(0) }; N] }; CLASSES];
    /// Since the start: ranges ended by copy-backs (final ranges shaders
    /// wrote), checked ranges whose title bytes differed, ranges whose
    /// bytes could not be read for a checksum.
    static EVER: [[AtomicU64; 3]; CLASSES] = [const { [const { AtomicU64::new(0) }; 3] }; CLASSES];
    pub(crate) const EVER_COPIED_BACK: usize = 0;
    pub(crate) const EVER_CHANGED: usize = 1;
    pub(crate) const EVER_UNREADABLE: usize = 2;

    pub(crate) fn add(class: Class, what: usize, n: u64) {
        FRAME[class as usize][what].fetch_add(n, Relaxed);
    }

    /// The counts since the last take.
    pub(crate) fn take(class: Class) -> [u64; N] {
        std::array::from_fn(|i| FRAME[class as usize][i].swap(0, Relaxed))
    }

    /// Final ranges now and their bytes.
    pub(crate) fn now(class: Class) -> (u64, u64) {
        (NOW[class as usize][0].load(Relaxed), NOW[class as usize][1].load(Relaxed))
    }

    pub(crate) fn ever(class: Class, what: usize) -> u64 {
        EVER[class as usize][what].load(Relaxed)
    }

    pub(super) fn ever_add(class: Class, what: usize) -> u64 {
        EVER[class as usize][what].fetch_add(1, Relaxed) + 1
    }

    pub(super) fn made(class: Class, size: usize) {
        add(class, MADE, 1);
        add(class, MADE_BYTES, size as u64);
        NOW[class as usize][0].fetch_add(1, Relaxed);
        NOW[class as usize][1].fetch_add(size as u64, Relaxed);
    }

    pub(super) fn gone(class: Class, size: usize) {
        NOW[class as usize][0].fetch_sub(1, Relaxed);
        NOW[class as usize][1].fetch_sub(size as u64, Relaxed);
    }

    pub(super) fn ended(class: Class, why: Ended) {
        add(class, ENDED + why as usize, 1);
        if matches!(why, Ended::CopiedBack) {
            ever_add(class, EVER_COPIED_BACK);
        }
    }

    pub(super) fn skipped(class: Class, path: Path, bytes: usize, whole: bool) {
        if bytes > 0 {
            add(class, SKIPS + path as usize, 1);
            add(class, SKIP_BYTES + path as usize, bytes as u64);
        }
        if whole {
            add(class, SKIPPED_WHOLE + path as usize, 1);
        }
    }

    pub(super) fn uploaded(class: Class, path: Path, bytes: usize) {
        add(class, UPLOADS + path as usize, 1);
        add(class, UPLOAD_BYTES + path as usize, bytes as u64);
    }
}

/// The class's check switch (`LARP_STREAMED_FINAL_CHECK=1`,
/// `LARP_WCHEAP_FINAL_CHECK=1`): whether the title's bytes of final
/// ranges stay what their first copy took.
#[cfg(feature = "diagnostics")]
pub(crate) mod check {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
    use std::sync::{Mutex, OnceLock};

    use super::{CLASSES, Class, Final, Reader, counts};

    pub(crate) fn on(class: Class) -> bool {
        static ON: [OnceLock<bool>; CLASSES] = [const { OnceLock::new() }; CLASSES];
        *ON[class as usize].get_or_init(|| {
            let (variable, words) = match class {
                Class::Streamed => (
                    "LARP_STREAMED_FINAL_CHECK",
                    "streamed chunks checked (LARP_STREAMED_FINAL_CHECK=1): each final range's title bytes are \
                     checksummed at its first copy and again, once a frame, whenever a copy of it is passed over",
                ),
                Class::WcHeap => (
                    "LARP_WCHEAP_FINAL_CHECK",
                    "write-combined heap checked (LARP_WCHEAP_FINAL_CHECK=1): each final range's title bytes are \
                     checksummed at its first copy and again, once a frame, whenever a copy of it is passed over; no \
                     lock of the title's is open on a final range, so a change is a write outside every lock seen",
                ),
            };
            let on = std::env::var_os(variable).is_some_and(|v| v == "1");
            if on {
                tracing::debug!("{words}");
            }
            on
        })
    }

    /// A final range's checksum and what the check did with it.
    #[derive(Default)]
    pub(super) struct State {
        /// Taken at the range's first copy: `None` not yet, `Some(None)` its
        /// bytes could not be read.
        sum: Mutex<Option<Option<u64>>>,
        /// The frame (plus one) it was last checksummed again in.
        frame: AtomicU64,
        /// Its difference was said.
        said: AtomicBool,
    }

    /// The checksum of title memory `[start, end)`, read as a copy reads
    /// it; `None` if a page of it cannot be read.
    fn sum(class: Class, start: usize, end: usize) -> Option<u64> {
        thread_local! {
            static SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        SCRATCH.with(|s| {
            let mut s = s.borrow_mut();
            s.clear();
            s.resize(end - start, 0);
            super::reading(Reader::Check);
            if !crate::host::read_into(start as *const u8, &mut s) {
                return None;
            }
            counts::add(class, counts::CHECK_BYTES, (end - start) as u64);
            let hash = blake3::hash(&s);
            let mut first = [0u8; 8];
            first.copy_from_slice(&hash.as_bytes()[..8]);
            Some(u64::from_le_bytes(first))
        })
    }

    /// A copy took part of `f` from title memory: its checksum is taken
    /// if it has none.
    pub(super) fn taken(f: &Final) {
        if !on(f.class) {
            return;
        }
        let mut kept = f.check.sum.lock().unwrap_or_else(|e| e.into_inner());
        if kept.is_none() {
            let now = sum(f.class, f.start, f.end);
            if now.is_none() {
                counts::ever_add(f.class, counts::EVER_UNREADABLE);
            }
            *kept = Some(now);
        }
    }

    /// A copy passed over part of `f`: once a frame, its title bytes are
    /// checksummed again and held against the first.
    pub(super) fn passed(f: &Final) {
        if !on(f.class) {
            return;
        }
        let frame = crate::frame::current() + 1;
        if f.check.frame.swap(frame, Relaxed) == frame {
            return;
        }
        again(f, "a copy passing over it");
    }

    /// `f`'s title bytes are checksummed again and held against the first
    /// (`found`: at what).
    pub(super) fn again(f: &Final, found: &'static str) {
        if !on(f.class) {
            return;
        }
        let Some(Some(first)) = *f.check.sum.lock().unwrap_or_else(|e| e.into_inner()) else {
            return;
        };
        counts::add(f.class, counts::CHECKS, 1);
        let Some(now) = sum(f.class, f.start, f.end) else {
            return;
        };
        // The range ended while its bytes were read (a lock of the title's
        // opened, a release, a placement): what was read may be the next
        // write, which says nothing about this range.
        if now != first && !super::finals().get(&f.start).is_some_and(|g| g.generation == f.generation) {
            return;
        }
        // A write of ours ends the range before it is made
        // (`super::written`): a range still final whose bytes differ was
        // written by something else.
        if now != first && !f.check.said.swap(true, Relaxed) {
            let n = counts::ever_add(f.class, counts::EVER_CHANGED);
            match f.class {
                Class::Streamed => tracing::warn!(
                    address = format_args!("{:#x}", f.start),
                    title_address = format_args!("{:#x}", f.origin),
                    size = f.end - f.start,
                    generation = f.generation,
                    ranges_so_far = n,
                    "streamed chunks: a final range's title bytes changed after its placement \
                     (LARP_STREAMED_FINAL_CHECK; said once per range)"
                ),
                Class::WcHeap => tracing::warn!(
                    address = format_args!("{:#x}", f.start),
                    buffer = format_args!("{:#x}", f.origin),
                    size = f.end - f.start,
                    generation = f.generation,
                    made_final_by = f.how,
                    its_callers = crate::writers::chain_text(&f.chain),
                    found_at = found,
                    ranges_so_far = n,
                    "write-combined heap: a final range's title bytes changed with no lock of the title's open on it \
                     (LARP_WCHEAP_FINAL_CHECK; said once per range)"
                ),
            }
        }
    }
}

/// The frame lines of each class, with the regions' (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    crate::streamed::report(frames);
    crate::wcheap::report(frames);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Serializes tests that mutate global `FINALS` / `SPAN` state.
    static TEST_LOCK: Mutex<()> = Mutex::new(());

    fn reset_finals() {
        let mut map = finals_mut();
        map.clear();
        let seq = SPAN_SEQ.load(Relaxed);
        SPAN_SEQ.store(seq.wrapping_add(1), Release);
        SPAN[0].store(usize::MAX, Release);
        SPAN[1].store(0, Release);
        SPAN_SEQ.store(seq.wrapping_add(2), Release);
    }

    #[test]
    fn touches_is_conservative_while_span_seq_is_odd() {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_finals();
        assert!(!touches(0x1000, 0x2000));
        assert!(!touches(0x2000, 0x2000));

        // Simulate an in-flight `widen_span` (odd sequence number while SPAN is
        // still empty): `touches` must conservatively return `true` for any
        // non-empty interval, and `false` only for empty intervals.
        let seq = SPAN_SEQ.load(Relaxed);
        SPAN_SEQ.store(seq.wrapping_add(1), Release);
        assert!(touches(0x1000, 0x2000));
        assert!(!touches(0x2000, 0x2000));
        SPAN_SEQ.store(seq.wrapping_add(2), Release);
        assert!(!touches(0x1000, 0x2000));
    }

    #[test]
    fn span_widening_has_no_false_negatives_on_concurrent_touches_and_end() {
        use std::sync::Barrier;

        let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let center = 0x5000_0000usize;
        let stride = 0x4000usize;
        let steps = 16usize;
        let rounds = 64usize;

        for _ in 0..rounds {
            reset_finals();
            // Seed a narrow initial range so every subsequent step expands BOTH
            // `SPAN[0]` (lower) and `SPAN[1]` (higher) simultaneously.
            make(Class::WcHeap, center, center + 0x1000, center, "seed");

            let published = AtomicUsize::new(0);
            let done = std::sync::atomic::AtomicBool::new(false);
            let barrier = Barrier::new(5);

            std::thread::scope(|s| {
                let published_ref = &published;
                let done_ref = &done;
                let barrier_ref = &barrier;

                // Writer simultaneously expands both ends across `steps` ranges.
                s.spawn(move || {
                    barrier_ref.wait();
                    for k in 1..=steps {
                        let lo = center - k * stride;
                        let hi = center + (k + 1) * stride;
                        make(Class::WcHeap, lo, hi, lo, "expand-both");
                        published_ref.store(k, Release);
                    }
                    done_ref.store(true, Release);
                });

                // 4 readers continuously check the latest published bounds (both
                // the newly lowered start and newly raised end) ΓÇö `touches()`
                // must never return a false negative.
                for _ in 0..4 {
                    s.spawn(move || {
                        barrier_ref.wait();
                        loop {
                            let k = published_ref.load(Acquire);
                            if k > 0 {
                                let lo = center - k * stride;
                                let hi = center + (k + 1) * stride;
                                assert!(
                                    touches(lo, lo + 0x100),
                                    "false negative on newly lowered start edge at step {k}"
                                );
                                assert!(
                                    touches(hi - 0x100, hi),
                                    "false negative on newly raised end edge at step {k}"
                                );
                                assert!(
                                    touches(lo, hi),
                                    "false negative on full expanded interval at step {k}"
                                );
                            }
                            if done_ref.load(Acquire) {
                                break;
                            }
                            std::thread::yield_now();
                        }
                    });
                }
            });

            // Ending the full expanded range must never leave a stale final
            // range behind due to a missed `touches()` check.
            let full_lo = center - steps * stride;
            let full_hi = center + (steps + 1) * stride;
            end(full_lo, full_hi, Ended::Written);
            assert!(
                finals().is_empty(),
                "end() left stale final ranges registered after concurrent SPAN widening"
            );

            // Phase 2: cross-thread handoff where `make()` expands both ends and
            // another thread immediately calls `end()` targeting only the newly
            // raised upper edge `[hi - 0x100, hi)`. A false negative in `touches()`
            // would skip `end_in()` and leave the final range stale in `FINALS`.
            reset_finals();
            let step_state = AtomicUsize::new(0); // 2*k+1 = ready for end, 2*k+2 = ended
            let step_ref = &step_state;
            std::thread::scope(|s| {
                s.spawn(move || {
                    for k in 1..=steps {
                        let lo = center - k * stride;
                        let hi = center + (k + 1) * stride;
                        make(Class::WcHeap, lo, hi, lo, "handoff-both");
                        step_ref.store(2 * k - 1, Release);
                        while step_ref.load(Acquire) != 2 * k {
                            std::thread::yield_now();
                        }
                    }
                });
                s.spawn(move || {
                    for k in 1..=steps {
                        let hi = center + (k + 1) * stride;
                        while step_ref.load(Acquire) != 2 * k - 1 {
                            std::thread::yield_now();
                        }
                        end(hi - 0x100, hi, Ended::Written);
                        assert!(
                            finals().is_empty(),
                            "stale final range left after cross-thread end() on newly raised edge at step {k}"
                        );
                        step_ref.store(2 * k, Release);
                    }
                });
            });
        }
        reset_finals();
    }

    #[test]
    fn insert_merged_coalesces_all_interval_cases_in_place() {
        let mut parts = Vec::new();
        insert_merged(&mut parts, 100, 100);
        assert!(parts.is_empty());

        // Append disjoint
        insert_merged(&mut parts, 100, 200);
        insert_merged(&mut parts, 300, 400);
        assert_eq!(parts, vec![(100, 200), (300, 400)]);

        // Prepend disjoint
        insert_merged(&mut parts, 10, 50);
        assert_eq!(parts, vec![(10, 50), (100, 200), (300, 400)]);

        // Extend tail & touch
        insert_merged(&mut parts, 400, 450);
        assert_eq!(parts, vec![(10, 50), (100, 200), (300, 450)]);

        // Duplicate sub-range
        insert_merged(&mut parts, 120, 180);
        assert_eq!(parts, vec![(10, 50), (100, 200), (300, 450)]);

        // Bridge two middle/tail intervals with exact touch
        insert_merged(&mut parts, 200, 300);
        assert_eq!(parts, vec![(10, 50), (100, 450)]);

        // Supersede all existing intervals at once
        insert_merged(&mut parts, 0, 500);
        assert_eq!(parts, vec![(0, 500)]);

        // Disjoint middle insert
        let mut mid = vec![(10, 20), (50, 60)];
        insert_merged(&mut mid, 30, 40);
        assert_eq!(mid, vec![(10, 20), (30, 40), (50, 60)]);
    }

    #[test]
    fn for_each_missing_matches_reference_across_layouts() {
        fn collect_missing(parts: &[(usize, usize)], a: usize, b: usize) -> Vec<(usize, usize)> {
            let mut out = Vec::new();
            for_each_missing(parts, a, b, |x, y| out.push((x, y)));
            out
        }

        // Empty parts
        assert_eq!(collect_missing(&[], 10, 50), vec![(10, 50)]);
        // Full single-interval hit fast path
        assert_eq!(collect_missing(&[(0, 100)], 10, 50), vec![]);
        // Partial single-interval overlap
        assert_eq!(collect_missing(&[(20, 40)], 10, 50), vec![(10, 20), (40, 50)]);
        // Multiple intervals with gaps
        assert_eq!(
            collect_missing(&[(0, 5), (15, 25), (35, 45), (60, 70)], 10, 50),
            vec![(10, 15), (25, 35), (45, 50)]
        );
        // Contiguous intervals covering whole query
        assert_eq!(collect_missing(&[(10, 30), (30, 50)], 10, 50), vec![]);
    }

    #[test]
    fn refresh_in_class_end_and_end_origin_lifecycle() {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_finals();

        let base = 0x10_0000usize;
        let g1 = make(Class::WcHeap, base + 0x1000, base + 0x3000, base, "test1");
        let _g2 = make(Class::WcHeap, base + 0x5000, base + 0x7000, base, "test2");
        let _g3 = make(Class::Streamed, base + 0x9000, base + 0xB000, base + 0x9000, "streamed");

        // `in_class` exact boundaries + usize::MAX safety.
        assert!(!in_class(Class::WcHeap, base + 0x0FFF));
        assert!(in_class(Class::WcHeap, base + 0x1000));
        assert!(in_class(Class::WcHeap, base + 0x2FFF));
        assert!(!in_class(Class::WcHeap, base + 0x3000));
        assert!(!in_class(Class::Streamed, base + 0x1000));
        assert!(in_class(Class::Streamed, base + 0x9000));
        assert!(!in_class(Class::WcHeap, usize::MAX));

        // First refresh spanning plain gaps + two WcHeap finals copies both final ranges.
        let held = Held::default();
        let mut copied_ranges = Vec::new();
        let (plain, copied) = refresh(&held, base, base + 0x8000, Path::Refresh, |a, b| {
            copied_ranges.push((a, b));
            b - a
        })
        .expect("overlaps finals");
        assert_eq!(plain, vec![(base, base + 0x1000), (base + 0x3000, base + 0x5000), (base + 0x7000, base + 0x8000)]);
        assert_eq!(copied_ranges, vec![(base + 0x1000, base + 0x3000), (base + 0x5000, base + 0x7000)]);
        assert_eq!(copied, 0x4000);

        // Second refresh over the first final is a 100% cache hit (0 bytes copied).
        copied_ranges.clear();
        let (plain2, copied2) = refresh(&held, base + 0x1000, base + 0x3000, Path::Refresh, |a, b| {
            copied_ranges.push((a, b));
            b - a
        })
        .expect("hit");
        assert!(plain2.is_empty());
        assert!(copied_ranges.is_empty());
        assert_eq!(copied2, 0);

        // Replacing range 1 with a new generation forces re-copy of range 1 only, keeping range 2 cached.
        let g1_new = make(Class::WcHeap, base + 0x1000, base + 0x3000, base, "test1-new");
        assert_ne!(g1, g1_new);
        let (_, copied3) = refresh(&held, base + 0x1000, base + 0x7000, Path::Refresh, |a, b| {
            copied_ranges.push((a, b));
            b - a
        })
        .expect("gen refresh");
        assert_eq!(copied_ranges, vec![(base + 0x1000, base + 0x3000)]);
        assert_eq!(copied3, 0x2000);

        // Ending range 1 and refreshing across [base, base + 0x8000) prunes stale entry 1
        // from `held` while preserving entry 2.
        end(base + 0x1000, base + 0x3000, Ended::LockOpened);
        assert!(!in_class(Class::WcHeap, base + 0x1000));
        assert!(in_class(Class::WcHeap, base + 0x5000));
        copied_ranges.clear();
        let (plain4, copied4) = refresh(&held, base, base + 0x8000, Path::Refresh, |a, b| {
            copied_ranges.push((a, b));
            b - a
        })
        .expect("range 2 still final");
        assert_eq!(plain4, vec![(base, base + 0x5000), (base + 0x7000, base + 0x8000)]);
        assert_eq!(copied4, 0);
        assert!(!held.lock().contains_key(&(base + 0x1000)));
        assert!(held.lock().contains_key(&(base + 0x5000)));

        // `end_origin` removes remaining WcHeap ranges for `base` without touching Streamed.
        let _g4 = make(Class::WcHeap, base + 0x7000, base + 0x8000, base, "test4");
        end_origin(Class::WcHeap, base, Ended::BufferReleased);
        assert!(!in_class(Class::WcHeap, base + 0x5000));
        assert!(!in_class(Class::WcHeap, base + 0x7000));
        assert!(in_class(Class::Streamed, base + 0x9000));

        // Clean up.
        end(base + 0x9000, base + 0xB000, Ended::Released);
        assert!(refresh(&held, base, base + 0xC000, Path::Refresh, |_, _| 0).is_none());
    }

    #[test]
    fn concurrent_make_end_in_class_and_refresh_stress() {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_finals();

        let base = 0x2000_0000usize;
        let held = Held::default();
        let stop = std::sync::atomic::AtomicBool::new(false);
        let held_ref = &held;
        let stop_ref = &stop;

        std::thread::scope(|s| {
            // Writer thread churning make/end/end_origin across 32 slots.
            s.spawn(move || {
                for round in 0..200usize {
                    let slot = round % 32;
                    let a = base + slot * 0x2000;
                    let b = a + 0x1000;
                    make(Class::WcHeap, a, b, base + (slot / 4) * 0x8000, "stress");
                    if round % 3 == 0 {
                        end(a, b, Ended::LockOpened);
                    }
                    if round % 17 == 0 {
                        end_origin(Class::WcHeap, base + (slot / 4) * 0x8000, Ended::BufferReleased);
                    }
                }
                stop_ref.store(true, Release);
            });

            // Reader/refresh threads hammering `in_class` and `refresh` concurrently.
            for r in 0..4usize {
                s.spawn(move || {
                    let mut i = r;
                    while !stop_ref.load(Acquire) {
                        let slot = i % 32;
                        let a = base + slot * 0x2000;
                        let _ = in_class(Class::WcHeap, a + 0x100);
                        let _ = refresh(held_ref, a, a + 0x2000, Path::Refresh, |x, y| y - x);
                        i += 1;
                    }
                });
            }
        });
        reset_finals();
    }

    #[test]
    #[ignore = "benchmark"]
    fn benchmark_finals_refresh_and_queries() {
        use std::time::Instant;

        let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_finals();

        // Populate 2,000 final ranges (4 KiB each, 8 KiB stride) and warm `Held` with all 2,000.
        let base = 0x4000_0000usize;
        let count = 2_000usize;
        for i in 0..count {
            let a = base + i * 0x2000;
            make(Class::WcHeap, a, a + 0x1000, a, "bench");
        }
        let held_new = Held::default();
        let held_old = Held::default();
        for i in 0..count {
            let a = base + i * 0x2000;
            let _ = refresh(&held_new, a, a + 0x1000, Path::Refresh, |x, y| y - x);
            let _ = refresh(&held_old, a, a + 0x1000, Path::Refresh, |x, y| y - x);
        }

        // Old reference helpers mirroring the previous implementation.
        fn old_overlapping(map: &BTreeMap<usize, Arc<Final>>, from: usize, to: usize) -> Vec<Arc<Final>> {
            let mut v: Vec<Arc<Final>> =
                map.range(..to).rev().take_while(|(_, f)| f.end > from).map(|(_, f)| f.clone()).collect();
            v.reverse();
            v
        }
        fn old_missing(parts: &[(usize, usize)], a: usize, b: usize) -> Vec<(usize, usize)> {
            let mut out = Vec::new();
            let mut at = a;
            for &(x, y) in parts {
                if y <= at {
                    continue;
                }
                if x >= b {
                    break;
                }
                if x > at {
                    out.push((at, x));
                }
                at = at.max(y);
                if at >= b {
                    break;
                }
            }
            if at < b {
                out.push((at, b));
            }
            out
        }
        fn old_refresh_hit(held: &Held, from: usize, to: usize) -> usize {
            if !touches(from, to) {
                return 0;
            }
            let fs = old_overlapping(&finals(), from, to);
            if fs.is_empty() {
                return 0;
            }
            let mut plain = Vec::new();
            let mut upload = Vec::new();
            {
                let mut h = held.lock();
                h.retain(|&start, (generation, _)| {
                    !(from <= start && start < to)
                        || fs.iter().any(|f| f.start == start && f.generation == *generation)
                });
                let mut at = from;
                for f in &fs {
                    let (a, b) = (f.start.max(from), f.end.min(to));
                    if at < a {
                        plain.push((at, a));
                    }
                    let entry = h.entry(f.start).or_insert_with(|| (f.generation, Vec::new()));
                    if entry.0 != f.generation {
                        *entry = (f.generation, Vec::new());
                    }
                    let wanted = old_missing(&entry.1, a, b);
                    upload.extend(wanted.into_iter().map(|(x, y)| (x, y, f)));
                    at = b;
                }
                if at < to {
                    plain.push((at, to));
                }
            }
            plain.len() + upload.len()
        }

        // 1. Steady-state `refresh` hits on a 2,000-entry `Held` map (5,000 calls).
        let iters = 5_000usize;
        let t0 = Instant::now();
        let mut sink = 0usize;
        for i in 0..iters {
            let a = base + (i % count) * 0x2000;
            sink = sink.wrapping_add(old_refresh_hit(&held_old, a, a + 0x1000));
        }
        let old_ref_dt = t0.elapsed();

        let t1 = Instant::now();
        for i in 0..iters {
            let a = base + (i % count) * 0x2000;
            if let Some((plain, c)) = refresh(&held_new, a, a + 0x1000, Path::Refresh, |x, y| y - x) {
                sink = sink.wrapping_add(plain.len() + c);
            }
        }
        let new_ref_dt = t1.elapsed();

        // 2. `in_class` + `end` miss path inside SPAN (1T and 4T x 200,000 queries).
        let q_iters = 200_000usize;
        let t2_1t = Instant::now();
        {
            let mut hits = 0usize;
            for i in 0..q_iters {
                let a = base + (i % count) * 0x2000 + 0x100;
                let hit = touches(a, a + 1)
                    && old_overlapping(&finals(), a, a + 1).iter().any(|f| f.class == Class::WcHeap);
                let miss_end = !old_overlapping(&finals(), a + 0x1000, a + 0x1800).is_empty();
                hits += usize::from(hit) + usize::from(miss_end);
            }
            std::hint::black_box(hits);
        }
        let old_q1_dt = t2_1t.elapsed();

        let t3_1t = Instant::now();
        {
            let mut hits = 0usize;
            for i in 0..q_iters {
                let a = base + (i % count) * 0x2000 + 0x100;
                let hit = in_class(Class::WcHeap, a);
                end(a + 0x1000, a + 0x1800, Ended::Written);
                hits += usize::from(hit);
            }
            std::hint::black_box(hits);
        }
        let new_q1_dt = t3_1t.elapsed();

        let q_threads = 4usize;
        let t2 = Instant::now();
        std::thread::scope(|s| {
            for t in 0..q_threads {
                s.spawn(move || {
                    let mut hits = 0usize;
                    for i in 0..q_iters {
                        let a = base + ((i + t * 17) % count) * 0x2000 + 0x100;
                        let hit = touches(a, a + 1)
                            && old_overlapping(&finals(), a, a + 1).iter().any(|f| f.class == Class::WcHeap);
                        let miss_end = !old_overlapping(&finals(), a + 0x1000, a + 0x1800).is_empty();
                        hits += usize::from(hit) + usize::from(miss_end);
                    }
                    std::hint::black_box(hits);
                });
            }
        });
        let old_q_dt = t2.elapsed();

        let t3 = Instant::now();
        std::thread::scope(|s| {
            for t in 0..q_threads {
                s.spawn(move || {
                    let mut hits = 0usize;
                    for i in 0..q_iters {
                        let a = base + ((i + t * 17) % count) * 0x2000 + 0x100;
                        let hit = in_class(Class::WcHeap, a);
                        end(a + 0x1000, a + 0x1800, Ended::Written);
                        hits += usize::from(hit);
                    }
                    std::hint::black_box(hits);
                });
            }
        });
        let new_q_dt = t3.elapsed();

        // 3. `mark` in-place merge vs sort+joined Vec realloc (100,000 merges into 8-part interval list).
        let m_iters = 100_000usize;
        let t4 = Instant::now();
        for _ in 0..m_iters {
            let mut parts = vec![(0, 10), (20, 30), (40, 50), (60, 70), (80, 90), (100, 110)];
            parts.push((30, 65));
            parts.sort_unstable();
            let mut joined: Vec<(usize, usize)> = Vec::with_capacity(parts.len());
            for &(x, y) in parts.iter() {
                match joined.last_mut() {
                    Some(last) if x <= last.1 => last.1 = last.1.max(y),
                    _ => joined.push((x, y)),
                }
            }
            sink = sink.wrapping_add(joined.len());
        }
        let old_m_dt = t4.elapsed();

        let t5 = Instant::now();
        for _ in 0..m_iters {
            let mut parts = vec![(0, 10), (20, 30), (40, 50), (60, 70), (80, 90), (100, 110)];
            insert_merged(&mut parts, 30, 65);
            sink = sink.wrapping_add(parts.len());
        }
        let new_m_dt = t5.elapsed();

        std::hint::black_box(sink);
        eprintln!(
            "refresh hit (2000 Held entries, {iters} calls): old={:.2} ms -> new={:.2} ms, speedup={:.2}x\n\
             in_class + end-miss (1T x {q_iters}): old={:.2} ms -> new={:.2} ms, speedup={:.2}x\n\
             in_class + end-miss ({q_threads}T x {q_iters}): old={:.2} ms -> new={:.2} ms, speedup={:.2}x\n\
             interval merge ({m_iters} merges): old(sort+realloc)={:.2} ms -> new(insert_merged)={:.2} ms, speedup={:.2}x",
            old_ref_dt.as_secs_f64() * 1e3,
            new_ref_dt.as_secs_f64() * 1e3,
            old_ref_dt.as_secs_f64() / new_ref_dt.as_secs_f64(),
            old_q1_dt.as_secs_f64() * 1e3,
            new_q1_dt.as_secs_f64() * 1e3,
            old_q1_dt.as_secs_f64() / new_q1_dt.as_secs_f64(),
            old_q_dt.as_secs_f64() * 1e3,
            new_q_dt.as_secs_f64() * 1e3,
            old_q_dt.as_secs_f64() / new_q_dt.as_secs_f64(),
            old_m_dt.as_secs_f64() * 1e3,
            new_m_dt.as_secs_f64() * 1e3,
            old_m_dt.as_secs_f64() / new_m_dt.as_secs_f64(),
        );

        reset_finals();
    }
}
