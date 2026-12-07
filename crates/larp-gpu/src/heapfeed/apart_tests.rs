//! The direct feed's writes kept apart by byte range ([`super::direct_write_apart`],
//! `LARP_OPT_FEED_RANGES`) and under stripes ([`super::direct_write_striped`]).

use std::sync::Arc;
use std::sync::atomic::Ordering;

use super::*;

/// A way of writing heap offsets `[a, b)` of the mapping at `base`.
type Writer = fn(usize, usize, usize, &mut dyn FnMut(*mut u8));

fn striped(base: usize, a: usize, b: usize, write: &mut dyn FnMut(*mut u8)) {
    direct_write_striped(base, a, b, |dst| write(dst));
}

fn apart(base: usize, a: usize, b: usize, write: &mut dyn FnMut(*mut u8)) {
    direct_write_apart(base, a, b, |dst| write(dst));
}

/// Six writers over overlapping ranges that cross stripes of `s` bytes,
/// `count` of them, one range wrapping onto stripe 0 from the far end:
/// no two writes over the same bytes are ever under way together, each
/// range ends up whole from one writer, never a mix, and nothing
/// deadlocks.
fn never_interleave(write: Writer, s: usize, count: usize) {
    use std::sync::atomic::{AtomicU8, AtomicUsize};
    let ranges = [(s - 64, 2 * s + 64), (s / 2, s + s / 2), ((count - 1) * s + 8, (count + 1) * s)];
    let len = (count + 1) * s;
    let memory: Vec<AtomicU8> = (0..len).map(|_| AtomicU8::new(0)).collect();
    let memory = Arc::new(memory);
    let base = memory.as_ptr() as usize;
    // Writers under way over each range, and writes that found another
    // under way over the same bytes.
    let under_way: Arc<[AtomicUsize; 3]> = Arc::new(std::array::from_fn(|_| AtomicUsize::new(0)));
    let met = Arc::new(AtomicUsize::new(0));
    let threads: Vec<_> = (1..=6u8)
        .map(|t| {
            let (memory, under_way, met) = (memory.clone(), under_way.clone(), met.clone());
            std::thread::spawn(move || {
                let _keep = &memory;
                for round in 0..60 {
                    let r = (t as usize + round) % ranges.len();
                    let (a, b) = ranges[r];
                    write(base, a, b, &mut |dst| {
                        under_way[r].fetch_add(1, Ordering::SeqCst);
                        let meets = |q: usize| ranges[q].0 < b && a < ranges[q].1;
                        if (0..ranges.len()).any(|q| meets(q) && under_way[q].load(Ordering::SeqCst) > usize::from(q == r)) {
                            met.fetch_add(1, Ordering::Relaxed);
                        }
                        for i in 0..b - a {
                            // SAFETY: inside `memory`, of atomics.
                            let cell = unsafe { &*(dst.add(i) as *const AtomicU8) };
                            cell.store(t, Ordering::Relaxed);
                            if i % 4096 == 0 {
                                std::thread::yield_now();
                            }
                        }
                        under_way[r].fetch_sub(1, Ordering::SeqCst);
                    });
                }
            })
        })
        .collect();
    for t in threads {
        t.join().expect("a writer");
    }
    assert_eq!(met.load(Ordering::Relaxed), 0, "writes over the same bytes under way together");
    // Each range was last written whole by one writer; ranges that
    // overlap share the later writer's bytes where they meet, so check
    // the parts only one range covers, and the shared part is one value.
    let at = |i: usize| memory[i].load(Ordering::Relaxed);
    for &(a, b) in &ranges {
        let own: Vec<usize> =
            (a..b).filter(|&i| !ranges.iter().any(|&(c, d)| (c, d) != (a, b) && (c..d).contains(&i))).collect();
        let first = at(own[0]);
        assert_ne!(first, 0);
        assert!(own.iter().all(|&i| at(i) == first), "range {a:#x}..{b:#x} mixed writers");
    }
    // Where two ranges meet, one writer's bytes, whole.
    let (c, d) = (ranges[0].0.max(ranges[1].0), ranges[0].1.min(ranges[1].1));
    assert!((c..d).all(|i| at(i) == at(c)));
}

#[test]
fn striped_writes_over_the_same_bytes_never_interleave() {
    never_interleave(striped, STRIPE_BYTES, STRIPE_COUNT);
}

#[test]
fn direct_writes_apart_over_the_same_bytes_never_interleave() {
    never_interleave(apart, FLIGHT_BYTES, FLIGHT_COUNT);
}

/// Heap offsets in flight stripe `i` (of [`FLIGHTS`]) far from the
/// other tests' offsets: the lists are shared by every test.
fn far(i: usize, byte: usize) -> usize {
    (1usize << 40) + i * FLIGHT_BYTES + byte
}

#[test]
fn flight_stripes_cover_the_range_in_ascending_order() {
    let s = FLIGHT_BYTES;
    let listed = |a: usize, b: usize| -> Vec<usize> { stripe_order(stripe_set::<{ FLIGHT_COUNT / 64 }>(a, b, FLIGHT_SHIFT)).collect() };
    assert_eq!(listed(0, 1), [0]);
    assert_eq!(listed(s - 1, s + 1), [0, 1]);
    assert_eq!(listed(65 * s, 67 * s), [65, 66]);
    assert_eq!(listed((FLIGHT_COUNT - 1) * s, (FLIGHT_COUNT + 1) * s), [0, FLIGHT_COUNT - 1]);
    assert_eq!(listed(far(500, 8), far(500, 100)), [500]);
    assert_eq!(listed(3, 2 * FLIGHT_COUNT * s).len(), FLIGHT_COUNT);
}

#[test]
fn a_flight_list_keeps_meeting_ranges_out_and_has_room_for_so_many() {
    let mut f = Flight::new();
    assert!(f.clear_for(0, 10));
    f.push(0, 10);
    assert!(!f.clear_for(9, 20));
    assert!(!f.clear_for(0, 1));
    assert!(!f.clear_for(2, 3));
    // Touching is not meeting.
    assert!(f.clear_for(10, 20));
    for k in 1..FLIGHT_ROOM {
        f.push(10 * k, 10 * k + 10);
    }
    assert!(!f.clear_for(1000, 1010), "full");
    f.remove(20, 30);
    assert!(f.clear_for(1000, 1010));
    assert!(f.clear_for(20, 30));
    assert_eq!(f.in_flight().len(), FLIGHT_ROOM - 1);
    // A range not in flight: nothing removed.
    f.remove(25, 26);
    assert_eq!(f.in_flight().len(), FLIGHT_ROOM - 1);
}

/// Two writes over different bytes of one flight stripe are under way
/// together: each, inside its write, sees the other inside its own.
#[test]
fn writes_apart_over_different_bytes_of_one_stripe_go_together() {
    use std::sync::mpsc::channel;
    let wait = std::time::Duration::from_secs(10);
    let (to_b, from_a) = channel::<()>();
    let (to_a, from_b) = channel::<()>();
    let b = std::thread::spawn(move || {
        let mut together = false;
        direct_write_apart(0, far(600, 100), far(600, 200), |_| {
            to_a.send(()).expect("the other write");
            together = from_a.recv_timeout(wait).is_ok();
        });
        together
    });
    let mut together = false;
    direct_write_apart(0, far(600, 0), far(600, 100), |_| {
        to_b.send(()).expect("the other write");
        together = from_b.recv_timeout(wait).is_ok();
    });
    assert!(together, "the first write did not see the second under way");
    assert!(b.join().expect("the second write"), "the second write did not see the first under way");
}

/// A write over bytes in flight begins only once they have landed.
#[test]
fn a_write_apart_over_bytes_in_flight_waits_for_them() {
    use std::sync::atomic::AtomicBool;
    static INSIDE: AtomicBool = AtomicBool::new(false);
    let (started, began) = std::sync::mpsc::channel::<()>();
    let first = std::thread::spawn(move || {
        // Over two stripes; the second write meets it in the second.
        direct_write_apart(0, far(700, 64), far(701, 64), |_| {
            INSIDE.store(true, Ordering::SeqCst);
            started.send(()).expect("the second write");
            std::thread::sleep(std::time::Duration::from_millis(50));
            INSIDE.store(false, Ordering::SeqCst);
        });
    });
    began.recv().expect("the first write");
    let mut overlapped = true;
    direct_write_apart(0, far(701, 0), far(701, 128), |_| overlapped = INSIDE.load(Ordering::SeqCst));
    first.join().expect("the first write");
    assert!(!overlapped, "the second write began with the first still under way");
}

/// A write that unwinds leaves the lists: a later one over its bytes
/// goes ahead.
#[test]
fn a_write_apart_that_unwinds_leaves_its_stripes() {
    let unwound = std::panic::catch_unwind(|| {
        direct_write_apart(0, far(800, 0), far(802, 0), |_| panic!("a write that fails"));
    });
    assert!(unwound.is_err());
    let (done, landed) = std::sync::mpsc::channel::<()>();
    std::thread::spawn(move || {
        direct_write_apart(0, far(801, 0), far(801, 64), |_| {});
        let _ = done.send(());
    });
    assert!(landed.recv_timeout(std::time::Duration::from_secs(10)).is_ok(), "the later write never went ahead");
}

/// More writes in one flight stripe at once than its list holds: all
/// land, those past its room once some have.
#[test]
fn more_writes_than_a_stripe_holds_all_land() {
    let (done, landed) = std::sync::mpsc::channel::<()>();
    let writers = 3 * FLIGHT_ROOM;
    for k in 0..writers {
        let done = done.clone();
        std::thread::spawn(move || {
            direct_write_apart(0, far(900, 64 * k), far(900, 64 * k + 64), |_| {
                std::thread::sleep(std::time::Duration::from_millis(2));
            });
            let _ = done.send(());
        });
    }
    for _ in 0..writers {
        assert!(landed.recv_timeout(std::time::Duration::from_secs(10)).is_ok(), "a write never landed");
    }
}
