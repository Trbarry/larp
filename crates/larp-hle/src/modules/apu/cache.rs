//! Decoded Opus packets kept for sounds that are played again
//! (`LARP_OPUS_CACHE`, on by default; `LARP_OPUS_CACHE_MB`, 64).
//!
//! What an Opus decoder gives for a packet depends on every packet since the
//! decoder was made or reset, so samples are kept per *sequence* of packets:
//! a node per sequence, found by the node of the sequence one shorter (its
//! parent's id) and the bytes of its last packet. A sound started again on a
//! fresh or reset decoder (as the title does: activate or reset, then the
//! sound's packets from its first) walks the nodes of its first play, and
//! their samples are copied instead of decoded: the same bits.
//!
//! The decoder is then behind: the packets it skipped are kept, and decoded
//! (their output dropped) before the first packet that has no node, so from
//! there it decodes as if it had never skipped. A sound that goes on past
//! [`DEPTH`] packets marks the nodes of its first [`DEPTH`] as long, and a
//! long node is decoded, not copied: music and speech are decoded as before,
//! and a catch-up never decodes more than [`DEPTH`] packets.
//!
//! Memory: two generations of nodes of at most half the budget each. When
//! the young one is full the old one is dropped and the young one becomes
//! old; a node found in the old one moves back to the young one, so the
//! sounds heard often stay.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::Instant;

use opus_pure::OpusDecoder;

use super::MAX_FRAMES;

/// Packets from the decoder's reset that may come from the cache (32 packets
/// of 20 ms: 640 ms of sound).
pub(super) const DEPTH: usize = 32;
const DEFAULT_MB: usize = 64;
/// Long node ids remembered before the set starts over.
const LONG_KEPT: usize = 1 << 16;
/// Seconds between two lines of counts in the log.
const LOG_EVERY_S: u64 = 60;

static HITS: AtomicU64 = AtomicU64::new(0);
static DECODED: AtomicU64 = AtomicU64::new(0);
static CAUGHT_UP: AtomicU64 = AtomicU64::new(0);

/// The budget in bytes, `None` when the cache is off.
fn budget() -> Option<usize> {
    static BUDGET: OnceLock<Option<usize>> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let off = matches!(
            std::env::var("LARP_OPUS_CACHE").ok().as_deref().map(str::trim),
            Some("0" | "off" | "false" | "no")
        );
        let mb = std::env::var("LARP_OPUS_CACHE_MB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_MB);
        let on = !off && mb > 0;
        tracing::info!(on, mb, "Opus decoder: decoded packets kept for sounds played again (LARP_OPUS_CACHE, LARP_OPUS_CACHE_MB)");
        on.then_some(mb << 20)
    })
}

struct Node {
    id: u64,
    /// The packet's samples, interleaved.
    pcm: Arc<[f32]>,
}

struct Cache {
    /// Bytes per generation.
    budget: usize,
    young: HashMap<Box<[u8]>, Node>,
    young_bytes: usize,
    old: HashMap<Box<[u8]>, Node>,
    old_bytes: usize,
    /// Nodes a sound went on past [`DEPTH`] packets from.
    long: HashSet<u64>,
    next_id: u64,
    /// Key scratch: parent id, then the packet.
    key: Vec<u8>,
    logged: Instant,
}

static CACHE: Mutex<Option<Cache>> = Mutex::new(None);

fn cache() -> MutexGuard<'static, Option<Cache>> {
    CACHE.lock().unwrap_or_else(|e| e.into_inner())
}

/// The node of the empty sequence, per channel count.
fn root(channels: usize) -> u64 {
    channels as u64
}

fn node_bytes(key: usize, samples: usize) -> usize {
    key + samples * 4 + 64
}

impl Cache {
    fn new(budget: usize) -> Cache {
        Cache {
            budget: budget / 2,
            young: HashMap::new(),
            young_bytes: 0,
            old: HashMap::new(),
            old_bytes: 0,
            long: HashSet::new(),
            next_id: 16,
            key: Vec::new(),
            logged: Instant::now(),
        }
    }

    fn set_key(&mut self, parent: u64, packet: &[u8]) {
        self.key.clear();
        self.key.extend_from_slice(&parent.to_le_bytes());
        self.key.extend_from_slice(packet);
    }

    /// The node after `parent` for this packet, moved to the young
    /// generation if it was old.
    fn find(&mut self, parent: u64, packet: &[u8]) -> Option<(u64, Arc<[f32]>)> {
        self.set_key(parent, packet);
        if let Some(node) = self.young.get(self.key.as_slice()) {
            return Some((node.id, node.pcm.clone()));
        }
        let (key, node) = self.old.remove_entry(self.key.as_slice())?;
        self.old_bytes -= node_bytes(key.len(), node.pcm.len());
        let found = (node.id, node.pcm.clone());
        self.add(key, node);
        Some(found)
    }

    fn add(&mut self, key: Box<[u8]>, node: Node) {
        let bytes = node_bytes(key.len(), node.pcm.len());
        if self.young_bytes + bytes > self.budget {
            let dropped = std::mem::replace(&mut self.old, std::mem::take(&mut self.young));
            self.old_bytes = std::mem::replace(&mut self.young_bytes, 0);
            // Thousands of buffers: freed on a thread of their own, not on
            // the title's audio thread (inline if it does not start).
            if !dropped.is_empty() {
                let _ = std::thread::Builder::new().name("larp opus cache drop".into()).spawn(move || drop(dropped));
            }
        }
        self.young_bytes += bytes;
        self.young.insert(key, node);
    }

    /// A new node after `parent` for this packet and its samples.
    fn insert(&mut self, parent: u64, packet: &[u8], pcm: &[f32]) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.set_key(parent, packet);
        let key: Box<[u8]> = self.key.as_slice().into();
        self.add(key, Node { id, pcm: pcm.into() });
        id
    }

    fn mark_long(&mut self, path: &[u64]) {
        if self.long.len() + path.len() > LONG_KEPT {
            self.long.clear();
        }
        self.long.extend(path.iter().copied());
    }

    fn log(&mut self) {
        if self.logged.elapsed().as_secs() < LOG_EVERY_S {
            return;
        }
        self.logged = Instant::now();
        let (hits, decoded) = (HITS.load(Ordering::Relaxed), DECODED.load(Ordering::Relaxed));
        tracing::info!(
            from_cache = hits,
            decoded,
            caught_up = CAUGHT_UP.load(Ordering::Relaxed),
            percent_from_cache = format_args!("{:.1}", 100.0 * hits as f64 / (hits + decoded).max(1) as f64),
            mb = (self.young_bytes + self.old_bytes) >> 20,
            "Opus decoder: packets taken from the cache since the start (LARP_OPUS_CACHE)"
        );
    }
}

/// Where a stream's decoder is in the cache.
pub(super) struct Cursor {
    /// The node of the packets since the decoder's reset; `None`: not
    /// following the cache until the next reset.
    node: Option<u64>,
    /// Ids of the nodes walked, the first [`DEPTH`] packets.
    path: Vec<u64>,
    /// Packets copied from the cache that the decoder has not decoded:
    /// their bytes end to end, and their lengths.
    behind: Vec<u8>,
    behind_lengths: Vec<usize>,
}

impl Cursor {
    /// At the start of a fresh or reset decoder of `channels` channels.
    pub(super) fn new(channels: usize) -> Cursor {
        Cursor {
            node: budget().map(|_| root(channels)),
            path: Vec::new(),
            behind: Vec::new(),
            behind_lengths: Vec::new(),
        }
    }

    /// The decoder was reset: back to the start, nothing behind.
    pub(super) fn reset(&mut self, channels: usize) {
        self.node = budget().map(|_| root(channels));
        self.path.clear();
        self.behind.clear();
        self.behind_lengths.clear();
    }

    /// Decodes what the decoder skipped, so it is where the stream is.
    fn catch_up(&mut self, decoder: &mut OpusDecoder, pcm: &mut [f32]) {
        let mut at = 0;
        for &len in &self.behind_lengths {
            // The same packets from the same state decoded before.
            let _ = decoder.decode(&self.behind[at..at + len], MAX_FRAMES, pcm);
            at += len;
        }
        CAUGHT_UP.fetch_add(self.behind_lengths.len() as u64, Ordering::Relaxed);
        self.behind.clear();
        self.behind_lengths.clear();
    }

    /// Off the cache until the next reset; the decoder caught up.
    fn leave(&mut self, decoder: &mut OpusDecoder, pcm: &mut [f32]) {
        self.catch_up(decoder, pcm);
        self.node = None;
        self.path.clear();
    }

    /// The next packet's samples into `pcm` (room for [`MAX_FRAMES`]), as
    /// `decoder.decode` would give them: frames per channel, `None` for a
    /// packet that does not decode.
    pub(super) fn decode(&mut self, decoder: &mut OpusDecoder, packet: &[u8], pcm: &mut [f32]) -> Option<usize> {
        let Some(parent) = self.node else {
            return decoder.decode(packet, MAX_FRAMES, pcm).ok();
        };
        if self.path.len() >= DEPTH {
            // A long sound: its first nodes are decoded from now on.
            if let Some(cache) = cache().as_mut() {
                cache.mark_long(&self.path);
            }
            self.leave(decoder, pcm);
            return decoder.decode(packet, MAX_FRAMES, pcm).ok();
        }
        let channels = decoder.channels();
        let found = {
            let mut guard = cache();
            let cache = guard.get_or_insert_with(|| Cache::new(budget().unwrap_or(0)));
            cache.log();
            match cache.find(parent, packet) {
                Some((id, samples)) if !cache.long.contains(&id) && samples.len() <= pcm.len() => {
                    pcm[..samples.len()].copy_from_slice(&samples);
                    self.behind.extend_from_slice(packet);
                    self.behind_lengths.push(packet.len());
                    self.node = Some(id);
                    self.path.push(id);
                    HITS.fetch_add(1, Ordering::Relaxed);
                    return Some(samples.len() / channels);
                }
                found => found.map(|(id, _)| id),
            }
        };
        self.catch_up(decoder, pcm);
        DECODED.fetch_add(1, Ordering::Relaxed);
        let Ok(frames) = decoder.decode(packet, MAX_FRAMES, pcm) else {
            self.leave(decoder, pcm);
            return None;
        };
        let id = match found {
            Some(id) => id,
            None => match cache().as_mut() {
                Some(cache) => cache.insert(parent, packet, &pcm[..frames * channels]),
                None => {
                    self.leave(decoder, pcm);
                    return Some(frames);
                }
            },
        };
        self.node = Some(id);
        self.path.push(id);
        Some(frames)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use opus_pure::{Application, OpusEncoder};

    /// `count` 20 ms packets of a tone that changes with `seed`.
    fn packets(channels: usize, count: usize, seed: f32) -> Vec<Vec<u8>> {
        let mut encoder = OpusEncoder::new(48_000, channels, Application::Audio).unwrap();
        (0..count)
            .map(|p| {
                let pcm: Vec<f32> = (0..960 * channels)
                    .map(|i| {
                        let t = (p * 960 + i / channels) as f32 / 48_000.0;
                        ((t * (220.0 + 40.0 * seed)).sin() * 0.3 + (t * 3_100.0 * seed).sin() * 0.1) * if i % channels == 1 { 0.7 } else { 1.0 }
                    })
                    .collect();
                let mut out = [0u8; 1500];
                let n = encoder.encode(&pcm, 960, &mut out).unwrap();
                out[..n].to_vec()
            })
            .collect()
    }

    fn bits(pcm: &[f32]) -> Vec<u32> {
        pcm.iter().map(|s| s.to_bits()).collect()
    }

    /// Plays `sound` on a decoder through a cursor, returning each packet's
    /// samples.
    fn play(decoder: &mut OpusDecoder, cursor: &mut Cursor, sound: &[Vec<u8>]) -> Vec<Vec<u32>> {
        let mut pcm = vec![0.0f32; MAX_FRAMES * decoder.channels()];
        sound
            .iter()
            .map(|p| {
                let n = cursor.decode(decoder, p, &mut pcm).unwrap();
                bits(&pcm[..n * decoder.channels()])
            })
            .collect()
    }

    fn reference(channels: usize, sounds: &[&[Vec<u8>]]) -> Vec<Vec<Vec<u32>>> {
        sounds
            .iter()
            .map(|sound| {
                let mut decoder = OpusDecoder::new(48_000, channels).unwrap();
                let mut pcm = vec![0.0f32; MAX_FRAMES * channels];
                sound
                    .iter()
                    .map(|p| {
                        let n = decoder.decode(p, MAX_FRAMES, &mut pcm).unwrap();
                        bits(&pcm[..n * channels])
                    })
                    .collect()
            })
            .collect()
    }

    /// Short sounds played again come from the cache with the same bits; a
    /// sound sharing their start and going on, and a long one, decode the
    /// same as on a decoder of their own.
    #[test]
    fn sounds_from_the_cache_are_the_decoders_bits() {
        let _ = budget();
        for channels in [1usize, 2] {
            let short = packets(channels, 6, 1.0 + channels as f32);
            let other = packets(channels, 5, 7.0 + channels as f32);
            // Starts like `short`, then goes on its own way.
            let mut longer = short[..4].to_vec();
            longer.extend(packets(channels, 6, 3.0 + channels as f32));
            let long = packets(channels, DEPTH + 8, 11.0 + channels as f32);
            let want = reference(channels, &[&short, &other, &longer, &long]);

            let mut decoder = OpusDecoder::new(48_000, channels).unwrap();
            let mut cursor = Cursor::new(channels);
            let hits = HITS.load(Ordering::Relaxed);
            for round in 0..3 {
                for (sound, want) in [&short, &other, &longer, &long].into_iter().zip(&want) {
                    decoder.reset_state().unwrap();
                    cursor.reset(channels);
                    assert_eq!(&play(&mut decoder, &mut cursor, sound), want, "round {round}, {channels} channels");
                }
            }
            if budget().is_some() {
                // Other tests may decode at the same time: at least the
                // replays of `short` and `other` were copies.
                assert!(HITS.load(Ordering::Relaxed) - hits >= 2 * (6 + 5), "packets from the cache");
            }
        }
    }

    /// After a sound from the cache, the decoder goes on from where the
    /// sound is, not from where it stopped decoding.
    #[test]
    fn a_decoder_behind_catches_up() {
        let channels = 2;
        let start = packets(channels, 3, 21.0);
        let mut sound = start.clone();
        sound.extend(packets(channels, 4, 23.0));
        let want = reference(channels, &[&sound]);
        let mut decoder = OpusDecoder::new(48_000, channels).unwrap();
        let mut cursor = Cursor::new(channels);
        play(&mut decoder, &mut cursor, &start);
        decoder.reset_state().unwrap();
        cursor.reset(channels);
        assert_eq!(play(&mut decoder, &mut cursor, &sound), want[0]);
        assert!(cursor.behind_lengths.is_empty());
    }

    /// `cargo test --release -p larp-hle --lib -- opus_cache_throughput --ignored --nocapture`
    #[test]
    #[ignore]
    fn opus_cache_throughput() {
        let _ = budget();
        let channels = 2;
        let sound = packets(channels, 25, 5.5);
        let mut decoder = OpusDecoder::new(48_000, channels).unwrap();
        let mut pcm = vec![0.0f32; MAX_FRAMES * channels];
        let rounds = 40;
        let at = Instant::now();
        for _ in 0..rounds {
            decoder.reset_state().unwrap();
            for p in &sound {
                decoder.decode(p, MAX_FRAMES, &mut pcm).unwrap();
            }
        }
        let decoded = at.elapsed().as_secs_f64() * 1e6 / (rounds * sound.len()) as f64;
        let mut cursor = Cursor::new(channels);
        let at = Instant::now();
        for _ in 0..rounds {
            decoder.reset_state().unwrap();
            cursor.reset(channels);
            for p in &sound {
                cursor.decode(&mut decoder, p, &mut pcm).unwrap();
            }
        }
        let cached = at.elapsed().as_secs_f64() * 1e6 / (rounds * sound.len()) as f64;
        println!("stereo 20 ms packet: decoded {decoded:.1} us, through the cache {cached:.1} us");
    }

    #[test]
    fn generations_keep_what_is_used() {
        let mut cache = Cache::new(2 * node_bytes(8 + 3, 100) * 2);
        let pcm = vec![0.5f32; 100];
        let a = cache.insert(1, b"aaa", &pcm);
        let _ = cache.insert(1, b"bbb", &pcm);
        // Full: the next insert makes the young generation old.
        let _ = cache.insert(1, b"ccc", &pcm);
        assert_eq!(cache.find(1, b"aaa").map(|n| n.0), Some(a), "old, moved back");
        let _ = cache.insert(1, b"ddd", &pcm);
        let _ = cache.insert(1, b"eee", &pcm);
        assert!(cache.find(1, b"bbb").is_none(), "dropped with its generation");
        assert!(cache.young_bytes <= cache.budget);
    }
}
