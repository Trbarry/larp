//! Clean-up of a finished module before it is written: the lowering emits
//! one instruction after another as the console code names them, and
//! nothing stands between it and the driver's compiler. Every pass here is
//! exact: the module computes the same values and has the same effects for
//! every input.
//!
//! - [`DEAD`]: instructions without an effect whose result nothing reads
//!   are left out (the lowering computes every dword of every register a
//!   console instruction writes; a guarded write reads the register's old
//!   value whether anything reads the new one or not).
//! - [`FOLD`]: integer arithmetic on constants is done here, and identities
//!   (`x + 0`, `x & -1`, a select between a value and itself, a cast there
//!   and back, a join of one value) give their operand. Float arithmetic is
//!   left alone: `x + 0.0` and `x * 1.0` are not `x` for every `x`.
//! - [`REUSE`]: an instruction without an effect whose operands are those
//!   of an earlier one that every path to it has run gives that one's
//!   result (a descriptor handle made again in each block, an index clamped
//!   again, a register read as a float again).
//! - [`FACTS`]: in the blocks only one side of a branch leads to, the
//!   branch's condition is that side's constant, and so is what the
//!   condition was made of (both terms of an `and` that held, the opposite
//!   comparison). The lowering branches on a lane's condition and then
//!   guards each instruction behind the branch with the same condition.
//! - [`LOADS`]: within a block, a read of the same place as an earlier read
//!   gives that one's result while no store, atomic, barrier or other call
//!   with an effect stands between them (another thread's unsynchronised
//!   store may fall between any two reads or before both: the title's code
//!   cannot tell which).
//! - [`FIXED`]: a read of a buffer the program cannot change gives the
//!   result of the same read in a block above it (one every path to it has
//!   run), as a value without an effect does: in a program that stores to
//!   no buffer, every buffer read; in any program, the reads of the host's
//!   own tables (the lists of view slots, the views' shifts and strides).
//!   The handles and bounds made from a slot so read are then one value
//!   for [`REUSE`]. A read whose first place is inside a branch or a loop
//!   stays there. Not by the view's kind alone: a program can hold a
//!   writable view of memory its read-only views lie in (one of the whole
//!   graphics heap, where its constants are).
//! - [`LICM`]: pure, non-trapping loop-invariant operations (and constant
//!   constant-buffer rows when enabled) hoist out of natural loops into a
//!   dominating preheader.
//! - [`BARRIERS`]: redundant adjacent and read-after-read `dx.op.barrier`
//!   calls within a block are dropped when no intervening write, read-breaking
//!   load, resource call, or wave op stands between them.
//! - [`HOIST`]: uniform `dx.op.createHandleFromHeap` handles, their
//!   `dx.op.annotateHandle`, and pure non-trapping index chains hoist out
//!   of loops or to the nearest common dominator of sibling branches so
//!   [`REUSE`] collapses them.
//! - [`FINITE_MUL`]: drops `v_mul_legacy_f32` zero-guards
//!   (`select(a == 0 || b == 0, +0.0, a * b)`) whenever sound float interval
//!   analysis proves `0 * Inf` / `0 * NaN` cannot occur and `-0.0` is either
//!   impossible or unobservable at every use.
//! - [`COALESCE`]: merges contiguous provably non-wrapping intra-block scalar
//!   `rawBufferLoad.f32` calls (`mask = 1`, `align = 4`) on the same
//!   `(handle, base, shift)` into wide `mask = 3/7/15` loads, and folds
//!   `UMin` clamps a value's upper bound already meets.
//!
//! Which passes run is `emit::shader_opt()` (`LARP_SHADER_OPT` for default
//! passes, `LARP_SHADER_OPT_LICM` for [`LICM`], [`BARRIERS`], and [`HOIST`]),
//! part of the translation and so of the shader cache's key.

use std::collections::HashMap;
use std::collections::HashSet;
use std::hash::{Hash, Hasher};

use super::{
    Attr, Bin, Cast, Const, Func, FxHashMap, FxHasher, Inst, MdDef, Module, Op, Term, Ty, TypeDef,
    V, for_each_operand, pred, successors,
};
use crate::emit::shader::{
    CONSTANTS_REACH, ROOT_CBV_SPACE, SHIFT_STRUCTURE, SLOT_MEMORY, SLOT_SHIFTS, SLOT_STRIDES,
    SLOT_TABLES,
};

/// Dead-code elimination.
pub const DEAD: u32 = 1;
/// Constants folded, identities removed.
pub const FOLD: u32 = 2;
/// One instruction for one value.
pub const REUSE: u32 = 4;
/// What a branch taken says about its condition.
pub const FACTS: u32 = 8;
/// One read for one place within a block, while nothing is stored.
pub const LOADS: u32 = 16;
/// One read for one place of a buffer the program cannot change, over the
/// blocks above it.
pub const FIXED: u32 = 64;
/// Pure loop-invariant code motion to dominating loop preheaders.
pub const LICM: u32 = 128;
/// Redundant adjacent and read-after-read `dx.op.barrier(mode)` elimination within a block.
pub const BARRIERS: u32 = 256;
/// Uniform heap handles and their pure, non-trapping index operands, moved to a
/// dominating loop preheader or common dominator so [`REUSE`] collapses them.
pub const HOIST: u32 = 512;
/// Drops provably redundant `v_mul_legacy_f32` zero-guards
/// (`LARP_SHADER_OPT` bit; port of #1511, where it was 128).
pub const FINITE_MUL: u32 = 1024;
/// Merges contiguous provably non-wrapping scalar `rawBufferLoad.f32` calls
/// into wide loads, and folds bounded `UMin` clamps (`LARP_SHADER_OPT` bit;
/// port of #1509, where it was 128).
pub const COALESCE: u32 = 2048;
/// Not a pass over the module: the lowering of a first-lane read in a
/// wave64 program run as two host waves skips the exchange that asks which
/// half has a lane where every lane is in EXEC (`lower.rs`,
/// `v_readfirstlane_b32`).
pub const FIRST: u32 = 32;
/// Not a pass over the module: `v_rcp_f32` lowers to `fdiv arcp` (the host's
/// approximate reciprocal, as the console's own is: within 1 ULP) instead of
/// a correctly rounded division (`lower.rs`).
pub const RCP: u32 = 4096;
/// Drops the `-0 < +0` fix-up of a float max/min (`Lower::max_min`) where it
/// never fires, changes nothing, or no use sees the sign of the zero it picks.
pub const SIGNED_ZERO: u32 = 8192;
/// Not a pass over the module: `v_med3_f32` of two constants lowers to a max and a
/// min (`lower.rs` `med3`) instead of the general median and its NaN test.
pub const MED3: u32 = 16384;
/// Not a pass over the module: an `s_buffer_load_dwordx2..x16` through a raw view reads
/// up to four dwords a load (`lower.rs`, port of #2691), not one.
pub const WIDE_SMEM: u32 = 32768;
/// Not a pass over the module: a raw view read through a table's list takes its
/// alignment shift from bits 29..=30 of the list's word (`shader.rs` `TABLE_SLOT_MASK`)
/// where every leaf is such a word, not from `t<SLOT_SHIFTS>`; the host packs them
/// (`larp-gpu` `draw.rs`, port of #2692).
pub const PACKED_SHIFTS: u32 = 65536;
/// Not a pass over the module: a descriptor at a static, 32-byte aligned offset of a
/// `RootType::Table` list is read at `((user_data >> 5) << 2) + k`, the base made once in
/// the entry block (`lower.rs` `table_byte_base`, port of #2805).
pub const TABLE_BASE: u32 = 131072;
/// Not a pass over the module: a table's constant view read only at offsets fixed in
/// the code, from one fixed place of its table, is read through a root SRV of its own
/// (`t128`..`t143` space1, `shader.rs` `SLOT_DIRECT_BASE`) the host binds at its bytes,
/// not through the table's list and a heap handle (`lower.rs` `direct_candidates`,
/// `larp-gpu` `draw.rs` `direct_constants`; port of #3458).
pub const DIRECT_CONSTANTS: u32 = 262144;
/// The default passes over the module.
pub const MODULE: u32 = DEAD | FOLD | REUSE | FACTS | LOADS | FIXED | FINITE_MUL | COALESCE | SIGNED_ZERO;
/// Lowering choices (not passes over the module) made by default.
pub const LOWERING: u32 = FIRST | RCP | MED3 | WIDE_SMEM | PACKED_SHIFTS | TABLE_BASE | DIRECT_CONSTANTS;
/// Every default pass.
pub const ALL: u32 = MODULE | LOWERING;
/// Opt-in module passes enabled separately via `LARP_SHADER_OPT_LICM`.
pub const OPT_IN: u32 = LICM | BARRIERS | HOIST;
/// Every module pass, including opt-in passes.
pub const ALL_MODULE: u32 = MODULE | OPT_IN;

/// `LARP_LICM_CBUF`: which loop-invariant reads leave loops from blocks that run
/// conditionally (`Module::can_hoist`): 1 (the default) constant buffer rows at constant
/// indices, 2 also descriptor handles, 0 neither. Keyed by the shader cache.
fn licm_cbuf() -> u32 {
    static LEVEL: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| {
        std::env::var("LARP_LICM_CBUF")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(1)
    })
}

/// What the instructions a module writes use, of the features a shader
/// declares by flag (the validator's "flags must match usage").
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    /// A wave or quad operation.
    pub wave_ops: bool,
    /// A 64-bit integer, as a result or an operand.
    pub int64: bool,
    /// A typed load of several components from a UAV.
    pub typed_uav_loads: bool,
    /// A handle from the view heap.
    pub heap_views: bool,
    /// A handle from the sampler heap.
    pub heap_samplers: bool,
    /// A 64-bit atomic.
    pub atomic64: bool,
    /// A `half` or an `i16`, as a result or an operand (native 16-bit types).
    pub native16: bool,
}

const EMPTY_SLOT: u32 = u32::MAX;

/// Result of looking up (and inserting on miss) an instruction in [`InstSet`].
#[derive(Debug)]
enum Lookup {
    /// Identical earlier instruction already present in the set.
    Hit(V),
    /// Newly inserted with this hash (pass `(hash, inst_idx)` to [`InstSet::remove`]).
    Inserted(u64),
    /// Instruction kind is not value-numbered (Phi, Store, AtomicRmw, CmpXchg).
    Unkeyable,
}

/// Open-addressed hash set of instruction indices (`u32`) keyed by structural
/// value-numbering equality over `insts` and `types`, with backward-shift
/// deletion (zero tombstones, zero `Key`/`Vec<V>` heap allocations).
#[derive(Default)]
struct InstSet {
    slots: Vec<(u64, u32)>,
    len: usize,
}

#[inline]
fn inst_key_hash(insts: &[Inst], types: &[TypeDef], i: u32) -> Option<u64> {
    let inst = &insts[i as usize];
    let mut h = FxHasher::default();
    match &inst.op {
        Op::Bin(op, a, b) => {
            // Integer sums, products and bit operations whichever way round;
            // float ones as written (which NaN an operation of two NaNs gives
            // is the hardware's choice by operand).
            let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(types[inst.ty.0 as usize], TypeDef::Int(_));
            let (a, b) = if commutes && b < a { (*b, *a) } else { (*a, *b) };
            h.add(0);
            h.add(u64::from(*op as u8));
            a.hash(&mut h);
            b.hash(&mut h);
        }
        Op::Cast(op, v) => {
            h.add(1);
            h.add(u64::from(*op as u8));
            h.add(u64::from(inst.ty.0));
            v.hash(&mut h);
        }
        Op::Cmp(p, a, b) => {
            h.add(2);
            h.add(u64::from(*p));
            a.hash(&mut h);
            b.hash(&mut h);
        }
        Op::Select(c, t, f) => {
            h.add(3);
            c.hash(&mut h);
            t.hash(&mut h);
            f.hash(&mut h);
        }
        Op::Extract(a, n) => {
            h.add(4);
            a.hash(&mut h);
            h.add(u64::from(*n));
        }
        Op::Call(f, args) => {
            h.add(5);
            h.add(u64::from(*f));
            h.add(args.len() as u64);
            for a in args {
                a.hash(&mut h);
            }
        }
        Op::Gep(ty, p, idx) => {
            h.add(6);
            h.add(u64::from(ty.0));
            p.hash(&mut h);
            h.add(idx.len() as u64);
            for x in idx {
                x.hash(&mut h);
            }
        }
        Op::Load(p) => {
            h.add(7);
            p.hash(&mut h);
        }
        _ => return None,
    }
    Some(h.finish())
}

#[inline]
fn inst_key_eq(insts: &[Inst], types: &[TypeDef], a_idx: u32, b_idx: u32) -> bool {
    let ia = &insts[a_idx as usize];
    let ib = &insts[b_idx as usize];
    match (&ia.op, &ib.op) {
        (Op::Bin(op1, x1, y1), Op::Bin(op2, x2, y2)) => {
            if op1 != op2 {
                return false;
            }
            let c1 = matches!(op1, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(types[ia.ty.0 as usize], TypeDef::Int(_));
            let c2 = matches!(op2, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(types[ib.ty.0 as usize], TypeDef::Int(_));
            let (x1, y1) = if c1 && y1 < x1 { (*y1, *x1) } else { (*x1, *y1) };
            let (x2, y2) = if c2 && y2 < x2 { (*y2, *x2) } else { (*x2, *y2) };
            x1 == x2 && y1 == y2
        }
        (Op::Cast(op1, v1), Op::Cast(op2, v2)) => op1 == op2 && ia.ty == ib.ty && v1 == v2,
        (Op::Cmp(p1, x1, y1), Op::Cmp(p2, x2, y2)) => p1 == p2 && x1 == x2 && y1 == y2,
        (Op::Select(c1, t1, f1), Op::Select(c2, t2, f2)) => c1 == c2 && t1 == t2 && f1 == f2,
        (Op::Extract(x1, n1), Op::Extract(x2, n2)) => x1 == x2 && n1 == n2,
        (Op::Call(f1, args1), Op::Call(f2, args2)) => f1 == f2 && args1 == args2,
        (Op::Gep(ty1, p1, idx1), Op::Gep(ty2, p2, idx2)) => {
            ty1 == ty2 && p1 == p2 && idx1 == idx2
        }
        (Op::Load(p1), Op::Load(p2)) => p1 == p2,
        _ => false,
    }
}

impl InstSet {
    fn grow(&mut self) {
        let new_cap = (self.slots.len() * 2).max(16);
        let mask = new_cap - 1;
        let mut next = vec![(0u64, EMPTY_SLOT); new_cap];
        for &(h, cur) in &self.slots {
            if cur == EMPTY_SLOT {
                continue;
            }
            let mut idx = (h as usize) & mask;
            while next[idx].1 != EMPTY_SLOT {
                idx = (idx + 1) & mask;
            }
            next[idx] = (h, cur);
        }
        self.slots = next;
    }

    fn get_or_insert(&mut self, insts: &[Inst], types: &[TypeDef], i: u32) -> Lookup {
        let Some(hash) = inst_key_hash(insts, types, i) else {
            return Lookup::Unkeyable;
        };
        if !self.slots.is_empty() {
            let mask = self.slots.len() - 1;
            let mut idx = (hash as usize) & mask;
            loop {
                let (h, cur) = self.slots[idx];
                if cur == EMPTY_SLOT {
                    if (self.len + 1) * 10 < self.slots.len() * 7 {
                        self.slots[idx] = (hash, i);
                        self.len += 1;
                        return Lookup::Inserted(hash);
                    }
                    break;
                }
                if h == hash && inst_key_eq(insts, types, cur, i) {
                    return Lookup::Hit(V::Inst(cur));
                }
                idx = (idx + 1) & mask;
            }
        }
        self.grow();
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        while self.slots[idx].1 != EMPTY_SLOT {
            idx = (idx + 1) & mask;
        }
        self.slots[idx] = (hash, i);
        self.len += 1;
        Lookup::Inserted(hash)
    }

    fn remove(&mut self, hash: u64, i: u32) {
        if self.slots.is_empty() {
            return;
        }
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        loop {
            let cur = self.slots[idx].1;
            debug_assert_ne!(cur, EMPTY_SLOT, "InstSet::remove of absent entry");
            if cur == EMPTY_SLOT {
                return;
            }
            if cur == i {
                break;
            }
            idx = (idx + 1) & mask;
        }
        let mut hole = idx;
        let mut next = (hole + 1) & mask;
        loop {
            let (h, cur) = self.slots[next];
            if cur == EMPTY_SLOT {
                break;
            }
            let ideal = (h as usize) & mask;
            let dist_hole = hole.wrapping_sub(ideal) & mask;
            let dist_next = next.wrapping_sub(ideal) & mask;
            if dist_hole < dist_next {
                self.slots[hole] = (h, cur);
                hole = next;
            }
            next = (next + 1) & mask;
        }
        self.slots[hole] = (0, EMPTY_SLOT);
        self.len -= 1;
    }

    #[inline]
    fn clear(&mut self) {
        if self.len > 0 {
            self.slots.fill((0, EMPTY_SLOT));
            self.len = 0;
        }
    }
}

/// Precomputed per-function flags for [`Module::merge`]'s [`FIXED`] pass so
/// instruction loops compare integer IDs instead of matching `dx.op.` strings.
struct FixedFuncs {
    buf_load: Vec<bool>,
    annotate: Option<u32>,
    binding: Option<u32>,
}

/// Precomputed per-function category for [`Module::usage`].
#[derive(Clone, Copy)]
enum UsageCall {
    Other,
    Wave,
    Heap,
    Atomic64,
    TypedLoad,
}

/// The blocks reached from the entry, each after the blocks that dominate
/// it, and each block's children in the dominator tree.
struct Tree {
    order: Vec<usize>,
    children: Vec<Vec<usize>>,
    /// Per block: the reached blocks that branch to it, once per edge.
    preds: Vec<Vec<usize>>,
    /// Immediate dominator per block (`usize::MAX` if unreachable; `0` for entry).
    idom: Vec<usize>,
}

/// Whether block `a` dominates block `b` in the dominator tree `idom`.
fn dominates(idom: &[usize], a: usize, b: usize) -> bool {
    if a >= idom.len() || b >= idom.len() || idom[a] == usize::MAX || idom[b] == usize::MAX {
        return false;
    }
    let mut cur = b;
    loop {
        if cur == a {
            return true;
        }
        if cur == 0 {
            return false;
        }
        cur = idom[cur];
    }
}

/// The comparison that holds exactly when `p` does not (floats 0-15,
/// integers 32-41).
fn opposite(p: u8) -> u8 {
    match p {
        0..=15 => 15 - p,
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        pred::SGT => pred::SLE,
        pred::SLE => pred::SGT,
        pred::SGE => pred::SLT,
        _ => pred::SGE,
    }
}

/// What holds in the block being walked: values that are a known bit there
/// (direct-indexed by instruction ID: `0 = unknown, 1 = false, 2 = true`), and
/// comparisons (by their operands) with a known outcome, backed by flat undo
/// stacks to avoid per-block heap allocations during the dominator-tree walk.
struct Facts {
    bits: Vec<u8>,
    bits_undo: Vec<u32>,
    compares: FxHashMap<(u8, V, V), bool>,
    compares_undo: Vec<(u8, V, V)>,
}

impl Facts {
    fn new(num_insts: usize) -> Self {
        Self {
            bits: vec![0; num_insts],
            bits_undo: Vec::new(),
            compares: FxHashMap::default(),
            compares_undo: Vec::new(),
        }
    }
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1 << bits) - 1 }
}

/// `x` of `bits` bits as a signed number.
fn signed(bits: u32, x: u64) -> i64 {
    if bits < 64 && x >> (bits - 1) & 1 != 0 {
        (x | !mask(bits)) as i64
    } else {
        x as i64
    }
}

/// What `v` stands for after the replacements so far.
fn resolve(repl: &[Option<V>], mut v: V) -> V {
    while let V::Inst(i) = v {
        match repl[i as usize] {
            Some(r) => v = r,
            None => break,
        }
    }
    v
}

/// Replaces every value `op` reads by `f` of it.
fn map_operands(op: &mut Op, mut f: impl FnMut(V) -> V) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => *v = f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            *a = f(*a);
            *b = f(*b);
            *c = f(*c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(|a| *a = f(*a)),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| x.0 = f(x.0)),
        Op::Gep(_, p, idx) => {
            *p = f(*p);
            idx.iter_mut().for_each(|i| *i = f(*i));
        }
    }
}

/// What a call does besides returning its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Effect {
    /// Nothing, and the result depends on the arguments alone for the whole
    /// run of the shader (arithmetic, handles, inputs, constant buffers,
    /// resource sizes).
    Pure,
    /// Nothing, but the result depends on memory a store may change
    /// (buffer and texture reads).
    Reads,
    /// Nothing, but the result depends on which lanes run the instruction
    /// (wave and quad operations).
    Lanes,
    /// Stores, atomics, barriers, outputs, discards: always kept.
    Writes,
}

pub(super) fn effect(f: &Func) -> Effect {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    match f.attr {
        Some(Attr::ReadNone) => Effect::Pure,
        // A shader cannot write a constant buffer or resize a resource.
        Some(Attr::ReadOnly)
            if name.starts_with("cbufferLoadLegacy") || name.starts_with("getDimensions") =>
        {
            Effect::Pure
        }
        Some(Attr::ReadOnly) if name.starts_with("wave") => Effect::Lanes,
        Some(Attr::ReadOnly) => Effect::Reads,
        // Declared with the attribute of calls that have effects, and have
        // none: they read the other lanes' values.
        _ if name.starts_with("wave") || name.starts_with("quad") => Effect::Lanes,
        _ => Effect::Writes,
    }
}

/// Memory domain for a pointer traced through GEP chains.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum PtrRoot {
    /// Immutable constant global (`init.is_some()`).
    ConstGlobal(u32),
    /// Non-escaping thread-private global (`space == 0`, `init.is_none()`).
    PrivateGlobal(u32),
    /// Non-escaping thread-group shared global (`space == 3`, LDS).
    SharedGlobal(u32),
    /// Escaped global or non-global pointer.
    Unknown,
}

/// Constant canonical scalar-leaf vs dynamic GEP path from a [`PtrRoot`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum PtrPath {
    /// Canonical in-bounds root-to-scalar-leaf path with its exact leaf type.
    Const(Ty, Vec<u64>),
    Dynamic,
}

/// Classification of `Effect::Writes` `dx.op.*` calls for barrier and LICM analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WriteKind {
    /// Stage output sinks (`storeOutput*`, `emitIndices`, etc.).
    OutputOnly,
    /// Resource buffer/texture stores and atomics.
    ResourceMemory,
    /// `dx.op.barrier`.
    Barrier,
    /// `dx.op.discard` or any unrecognised side-effecting call.
    All,
}

fn write_kind(f: &Func) -> WriteKind {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    if name == "barrier" {
        WriteKind::Barrier
    } else if name.starts_with("storeOutput")
        || name.starts_with("storeVertexOutput")
        || name.starts_with("storePrimitiveOutput")
        || matches!(
            name,
            "emitIndices" | "setMeshOutputCounts" | "emitStream" | "cutStream"
        )
    {
        WriteKind::OutputOnly
    } else if name.starts_with("bufferStore")
        || name.starts_with("rawBufferStore")
        || name.starts_with("textureStore")
        || name.starts_with("atomicBinOp")
        || name.starts_with("atomicCompareExchange")
    {
        WriteKind::ResourceMemory
    } else {
        WriteKind::All
    }
}

/// Intra-block `dx.op.barrier` tracking for [`BARRIERS`].
#[derive(Default)]
struct BarrierState {
    /// Mode of the last barrier when no memory or lane op has run since it.
    adj: Option<u64>,
    rar: RarState,
}

#[derive(Default, Clone, Copy)]
enum RarState {
    #[default]
    None,
    /// Saw `B_anchor(anchor_mode)` with `(anchor_mode & 9) == 9`.
    AfterAnchor {
        anchor_mode: u64,
        saw_lds_load: bool,
    },
    /// Saw `B_anchor -> [>=1 LDS load] -> B_mid(mid_mode)` at `kept[mid_pos]`.
    AfterMid {
        anchor_mode: u64,
        mid_mode: u64,
        mid_pos: usize,
        saw_lds_load: bool,
    },
    /// Saw `B_anchor -> [>=1 LDS load] -> B_mid -> [>=1 LDS load]` where
    /// `(mid_mode & 1) != 0` and `mid_mode` has no UAV fence bits, followed
    /// only by non-atomic UAV or stage-output stores; drops `B_mid` on `Term::Ret`.
    TailBeforeRet {
        mid_pos: usize,
    },
}

impl BarrierState {
    fn reset(&mut self) {
        self.adj = None;
        self.rar = RarState::None;
    }

    fn on_load(&mut self, root: PtrRoot) {
        self.adj = None;
        match root {
            PtrRoot::ConstGlobal(_) | PtrRoot::PrivateGlobal(_) => {}
            PtrRoot::SharedGlobal(_) => match &mut self.rar {
                RarState::AfterAnchor { saw_lds_load, .. }
                | RarState::AfterMid { saw_lds_load, .. } => *saw_lds_load = true,
                RarState::TailBeforeRet { .. } | RarState::None => {}
            },
            PtrRoot::Unknown => self.rar = RarState::None,
        }
    }

    fn on_non_lds_sink_store(&mut self) {
        self.adj = None;
        self.rar = match self.rar {
            RarState::AfterMid {
                mid_mode,
                mid_pos,
                saw_lds_load: true,
                ..
            } if (mid_mode & 1) != 0 && mid_mode & !(1 | 8) == 0 => {
                RarState::TailBeforeRet { mid_pos }
            }
            RarState::TailBeforeRet { mid_pos } => RarState::TailBeforeRet { mid_pos },
            _ => RarState::None,
        };
    }
}

/// A natural loop detected via the dominator tree.
struct NaturalLoop {
    header: usize,
    in_loop: Vec<bool>,
    size: usize,
}

#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum HandleSig {
    Global(u32),
    Func(u32),
    Int(u32, u64),
    Const(u32),
    Inst(u32),
    Bin(u8, Ty, Box<HandleSig>, Box<HandleSig>),
    Cast(u8, Ty, Box<HandleSig>),
    Extract(Box<HandleSig>, u32),
    Call(u32, Vec<HandleSig>),
}

impl Module {
    /// Runs the clean-up passes named in `passes` ([`ALL`]: every one).
    pub(crate) fn optimise(&mut self, passes: u32) {
        if passes & (FOLD | REUSE | FACTS | LOADS | FIXED | LICM | BARRIERS | HOIST) != 0 {
            // Values merged in one round can make two joins the same in
            // the next (a loop's registers that only go round), a branch
            // that goes one way leaves blocks with one way in, and LICM
            // exposes hoisted pure values to REUSE/FOLD outside the loop.
            let mut licm_cheap: HashMap<usize, usize> = HashMap::new();
            let rounds = if passes & OPT_IN != 0 { 6 } else { 4 };
            for _ in 0..rounds {
                let mut changed = false;
                if passes & HOIST != 0 {
                    changed |= self.hoist_handles();
                }
                if passes & (FOLD | REUSE | FACTS | LOADS | FIXED | BARRIERS) != 0 {
                    changed |= self.merge(passes);
                }
                if passes & FOLD != 0 {
                    changed |= self.prune();
                }
                if passes & LICM != 0 {
                    changed |= self.licm(&mut licm_cheap);
                }
                if !changed {
                    break;
                }
            }
        }
        // FINITE_MUL asks of every use of a value whether it sees the sign of
        // a zero: a dead use (the integer view of a register nobody reads
        // as one) must not count.
        if passes & (FINITE_MUL | DEAD) == FINITE_MUL | DEAD {
            self.drop_dead();
        }
        if passes & FINITE_MUL != 0 && self.simplify_legacy_mul(false) {
            if passes & (FOLD | REUSE | FACTS | LOADS | FIXED) != 0 {
                self.merge(passes);
            }
        }
        // Apart from FINITE_MUL: each pass's proofs take the other's forms as
        // they stand (a guard testing a fix-up's value for zero, a fix-up's
        // bound under a guard).
        if passes & SIGNED_ZERO != 0 {
            if passes & DEAD != 0 {
                self.drop_dead();
            }
            if self.simplify_legacy_mul(true) && passes & (FOLD | REUSE | FACTS | LOADS | FIXED) != 0 {
                self.merge(passes);
            }
        }
        if passes & COALESCE != 0 && self.coalesce_raw_loads() {
            if passes & (FOLD | REUSE | FACTS | LOADS | FIXED) != 0 {
                self.merge(passes);
            }
        }
        if passes & DEAD != 0 {
            self.drop_dead();
        }
        if passes & BARRIERS != 0 {
            self.dedup_barriers();
        }
    }

    fn barrier_mode(&self, inst_idx: u32) -> Option<u32> {
        let Op::Call(f, args) = &self.insts[inst_idx as usize].op else {
            return None;
        };
        if self.funcs[*f as usize].name == "dx.op.barrier"
            && let Some(&mode) = args.get(1)
            && let Some((_, bits)) = self.int_k(mode)
        {
            return Some(bits as u32);
        }
        None
    }

    /// Drops redundant back-to-back `dx.op.barrier` calls within a block when no
    /// memory read or write stands between them and one barrier's fence flags cover the other.
    fn dedup_barriers(&mut self) {
        let effects = self.effects();
        for b in 0..self.blocks.len() {
            if self.blocks[b].body.len() < 2 {
                continue;
            }
            let mut body = std::mem::take(&mut self.blocks[b].body);
            let mut keep = vec![true; body.len()];
            let mut last: Option<(usize, u32)> = None;
            let mut changed = false;
            for (pos, &inst_idx) in body.iter().enumerate() {
                if let Some(mode) = self.barrier_mode(inst_idx) {
                    if let Some((prev_pos, prev_mode)) = last {
                        if (prev_mode & mode) == mode {
                            keep[pos] = false;
                            changed = true;
                        } else if (prev_mode & mode) == prev_mode {
                            keep[prev_pos] = false;
                            last = Some((pos, mode));
                            changed = true;
                        } else {
                            last = Some((pos, mode));
                        }
                    } else {
                        last = Some((pos, mode));
                    }
                } else {
                    let sync_break = match &self.insts[inst_idx as usize].op {
                        Op::Load(..)
                        | Op::Store(..)
                        | Op::AtomicRmw(..)
                        | Op::CmpXchg(..) => true,
                        Op::Call(f, _) => {
                            self.funcs[*f as usize].name == "dx.op.barrier"
                                || matches!(
                                    effects[*f as usize],
                                    Effect::Reads | Effect::Lanes | Effect::Writes
                                )
                        }
                        _ => false,
                    };
                    if sync_break {
                        last = None;
                    }
                }
            }
            if changed {
                let mut k = 0;
                body.retain(|_| {
                    let r = keep[k];
                    k += 1;
                    r
                });
            }
            self.blocks[b].body = body;
        }
    }

    /// Per function: what a call of it does.
    pub(super) fn effects(&self) -> Vec<Effect> {
        self.funcs.iter().map(effect).collect()
    }

    /// The blocks reached from the entry.
    pub(super) fn reached(&self) -> Vec<bool> {
        let mut seen = vec![false; self.blocks.len()];
        if self.blocks.is_empty() {
            return seen;
        }
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        seen
    }

    fn dominator_tree(&self) -> Tree {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
        // Reverse postorder, as `write` lays the blocks out.
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let order = post;
        let mut number = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            number[b] = k;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &order {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        // Immediate dominators (Cooper, Harvey and Kennedy's iteration).
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order[1..] {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while number[x] > number[y] {
                            x = idom[x];
                        }
                        while number[y] > number[x] {
                            y = idom[y];
                        }
                    }
                    new = x;
                }
                if idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let mut children = vec![Vec::new(); n];
        for &b in &order[1..] {
            children[idom[b]].push(b);
        }
        Tree {
            order,
            children,
            preds,
            idom,
        }
    }

    /// Notes that `v` (an i1) is `holds` in the block being walked, and what
    /// follows from it for the values `v` was made of.
    fn learn(&self, v: V, holds: bool, facts: &mut Facts, depth: u32) {
        let V::Inst(i) = v else { return };
        if facts.bits[i as usize] != 0 {
            return;
        }
        facts.bits[i as usize] = if holds { 2 } else { 1 };
        facts.bits_undo.push(i);
        if depth == 0 {
            return;
        }
        match self.insts[i as usize].op {
            // Both terms of an `and` that holds hold; neither of an `or`
            // that does not.
            Op::Bin(Bin::And, a, b) if holds => {
                self.learn(a, true, facts, depth - 1);
                self.learn(b, true, facts, depth - 1);
            }
            Op::Bin(Bin::Or, a, b) if !holds => {
                self.learn(a, false, facts, depth - 1);
                self.learn(b, false, facts, depth - 1);
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return,
                };
                self.learn(x, holds != (k != 0), facts, depth - 1);
            }
            // The opposite comparison of the same operands.
            Op::Cmp(p, a, b) => {
                let key = (opposite(p), a, b);
                if let std::collections::hash_map::Entry::Vacant(e) = facts.compares.entry(key) {
                    e.insert(!holds);
                    facts.compares_undo.push(key);
                }
            }
            _ => {}
        }
    }

    fn int_bits(&self, ty: Ty) -> Option<u32> {
        match self.types[ty.0 as usize] {
            TypeDef::Int(bits) => Some(bits),
            _ => None,
        }
    }

    /// An integer constant's width and value (the bits of that width).
    pub(crate) fn int_k(&self, v: V) -> Option<(u32, u64)> {
        let V::Const(i) = v else { return None };
        let (ty, Const::Int(x)) = &self.consts[i as usize] else {
            return None;
        };
        let bits = self.int_bits(*ty)?;
        Some((bits, *x as u64 & mask(bits)))
    }

    #[cfg(test)]
    pub(crate) fn bin_const_count(&self, target: Bin, rhs: u64) -> usize {
        self.blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter(|&&i| {
                matches!(
                    self.insts[i as usize].op,
                    Op::Bin(op, _, k) if op == target && self.int_k(k).is_some_and(|(_, v)| v == rhs)
                )
            })
            .count()
    }

    /// Returns `(entry_lshr5_for_base, load_offsets)` for a hoisted entry-block
    /// `base_byte = (user_data >> 5) << 2` in the post-optimisation IR:
    /// - `entry_lshr5_for_base`: `1` iff the entry block retains `base_byte = Shl(slot, 2)`
    ///   fed directly by `slot = LShr(_, 5)` in the entry block.
    /// - `load_offsets`: sorted, deduplicated constant byte offsets `k` observed on
    ///   actual `dx.op.rawBufferLoad.*` calls reading `table_handle` (`t<SLOT_TABLES>`)
    ///   whose byte-offset operand (unwrapping `Shader::op`'s `UMin(..., 0x7fff_ffc0)`
    ///   bounds clamp) is `base_byte` (`k = 0`) or `Add(base_byte, k)`.
    #[cfg(test)]
    pub(crate) fn entry_table_base_stats(
        &self,
        base_byte: V,
        table_handle: Option<V>,
    ) -> (usize, Vec<u32>) {
        let V::Inst(base_id) = base_byte else {
            return (0, Vec::new());
        };
        let entry = &self.blocks[0].body;
        let entry_lshr5 = if entry.contains(&base_id)
            && let Op::Bin(Bin::Shl, V::Inst(slot_id), k2) = self.insts[base_id as usize].op
            && self.int_k(k2).is_some_and(|(_, v)| v == 2)
            && entry.contains(&slot_id)
            && let Op::Bin(Bin::LShr, _, k5) = self.insts[slot_id as usize].op
            && self.int_k(k5).is_some_and(|(_, v)| v == 5)
        {
            1
        } else {
            0
        };
        let Some(handle) = table_handle else {
            return (entry_lshr5, Vec::new());
        };
        let mut offsets: Vec<u32> = self
            .blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter_map(|&i| {
                let Op::Call(f, args) = &self.insts[i as usize].op else {
                    return None;
                };
                if !self.funcs[*f as usize]
                    .name
                    .starts_with("dx.op.rawBufferLoad")
                    || args.get(1) != Some(&handle)
                {
                    return None;
                }
                let mut byte_arg = *args.get(2)?;
                // `Shader::op` wraps `rawBufferLoad` byte offsets in
                // `dx.op.binary.i32(40 /* UMin */, byte, 0x7fff_ffc0)`.
                if let V::Inst(clamp_id) = byte_arg
                    && let Op::Call(cf, cargs) = &self.insts[clamp_id as usize].op
                    && self.funcs[*cf as usize].name == "dx.op.binary.i32"
                    && cargs.len() == 3
                    && self.int_k(cargs[0]).is_some_and(|(_, op)| op == 40)
                    && self.int_k(cargs[2]).is_some_and(|(_, m)| m == 0x7fff_ffc0)
                {
                    byte_arg = cargs[1];
                }
                if byte_arg == base_byte {
                    return Some(0);
                }
                let V::Inst(add_id) = byte_arg else {
                    return None;
                };
                match self.insts[add_id as usize].op {
                    Op::Bin(Bin::Add, a, b) if a == base_byte => {
                        self.int_k(b).map(|(_, v)| v as u32)
                    }
                    Op::Bin(Bin::Add, a, b) if b == base_byte => {
                        self.int_k(a).map(|(_, v)| v as u32)
                    }
                    _ => None,
                }
            })
            .collect();
        offsets.sort_unstable();
        offsets.dedup();
        (entry_lshr5, offsets)
    }

    /// The constant `x` of the integer type `ty`, kept sign-extended as
    /// [`Module::i32`] and [`Module::bool`] keep theirs.
    fn k(&mut self, ty: Ty, bits: u32, x: u64) -> V {
        self.int_const(ty, signed(bits, x & mask(bits)))
    }

    /// The value instruction `i` is known to have without it, if any: a
    /// constant or an earlier value. May instead give `i` simpler operands
    /// (`changed` says so).
    fn simplify(&mut self, i: u32, changed: &mut bool, clamps: bool) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        match self.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                // Floats: `x + 0.0`, `x * 1.0` and the like are not `x` for
                // every `x` (a negative zero, a signalling NaN).
                let bits = self.int_bits(ty)?;
                let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
                let all = mask(bits);
                if let (Some(x), Some(y)) = (ka, kb) {
                    // A shift by the width or more and a division by zero
                    // have no defined result: left as they are.
                    let amount = u32::try_from(y).ok().filter(|&y| y < bits);
                    let r = match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        Bin::Shl => x << amount?,
                        Bin::LShr => x >> amount?,
                        Bin::AShr => (signed(bits, x) >> amount?) as u64,
                        Bin::UDiv if y != 0 => x / y,
                        Bin::URem if y != 0 => x % y,
                        _ => return None,
                    };
                    return Some(self.k(ty, bits, r));
                }
                match (op, ka, kb) {
                    (
                        Bin::Add | Bin::Sub | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr,
                        _,
                        Some(0),
                    ) => Some(a),
                    (Bin::Add | Bin::Or | Bin::Xor, Some(0), _) => Some(b),
                    (Bin::Mul | Bin::UDiv, _, Some(1)) => Some(a),
                    (Bin::Mul, Some(1), _) => Some(b),
                    (Bin::Mul | Bin::And, _, Some(0)) => Some(b),
                    (Bin::Mul | Bin::And, Some(0), _) => Some(a),
                    (Bin::And, _, Some(m)) if m == all => Some(a),
                    (Bin::And, Some(m), _) if m == all => Some(b),
                    (Bin::Or, _, Some(m)) if m == all => Some(b),
                    (Bin::Or, Some(m), _) if m == all => Some(a),
                    (Bin::And | Bin::Or, _, _) if a == b => Some(a),
                    _ => None,
                }
            }
            Op::Cmp(p, a, b) if p <= pred::TRUE => {
                // Two float constants compare one way (`v_mul_legacy` asks
                // whether its constant factor is zero).
                let (V::Const(x), V::Const(y)) = (a, b) else {
                    return None;
                };
                let (Const::Float(x), Const::Float(y)) =
                    (&self.consts[x as usize].1, &self.consts[y as usize].1)
                else {
                    return None;
                };
                let (x, y) = (f32::from_bits(*x), f32::from_bits(*y));
                let unordered = x.is_nan() || y.is_nan();
                // Bits 0-2 of a predicate: equal, greater, less; bit 3:
                // or unordered.
                let holds = if unordered {
                    p & 8 != 0
                } else {
                    (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
                };
                Some(self.bool(holds))
            }
            Op::Cmp(p, a, b) => {
                if !(pred::EQ..=pred::SLE).contains(&p) {
                    return None;
                }
                let holds = |x: u64, y: u64, bits: u32| {
                    let (sx, sy) = (signed(bits, x), signed(bits, y));
                    match p {
                        pred::EQ => x == y,
                        pred::NE => x != y,
                        pred::IUGT => x > y,
                        pred::IUGE => x >= y,
                        pred::IULT => x < y,
                        pred::IULE => x <= y,
                        pred::SGT => sx > sy,
                        pred::SGE => sx >= sy,
                        pred::SLT => sx < sy,
                        _ => sx <= sy,
                    }
                };
                if let (Some((bits, x)), Some((_, y))) = (self.int_k(a), self.int_k(b)) {
                    return Some(self.bool(holds(x, y, bits)));
                }
                if a == b {
                    return Some(self.bool(holds(0, 0, 32)));
                }
                // A bit widened and tested again is the bit.
                if p == pred::NE
                    && self.int_k(b).is_some_and(|k| k.1 == 0)
                    && let V::Inst(z) = a
                    && let Op::Cast(Cast::ZExt, x) = self.insts[z as usize].op
                    && self.type_of(x) == ty
                {
                    return Some(x);
                }
                None
            }
            Op::Select(c, mut t, mut f) => {
                if let Some((_, c)) = self.int_k(c) {
                    return Some(if c != 0 { t } else { f });
                }
                // Under the same condition an inner select is one of its
                // operands (two guarded writes of one register in a row).
                let mut inner = false;
                while let V::Inst(x) = t
                    && let Op::Select(c2, t2, _) = self.insts[x as usize].op
                    && c2 == c
                {
                    (t, inner) = (t2, true);
                }
                while let V::Inst(x) = f
                    && let Op::Select(c2, _, f2) = self.insts[x as usize].op
                    && c2 == c
                {
                    (f, inner) = (f2, true);
                }
                if t == f {
                    return Some(t);
                }
                if self.int_bits(ty) == Some(1)
                    && self.int_k(t).is_some_and(|k| k.1 == 1)
                    && self.int_k(f).is_some_and(|k| k.1 == 0)
                {
                    return Some(c);
                }
                if inner {
                    self.insts[i as usize].op = Op::Select(c, t, f);
                    *changed = true;
                }
                None
            }
            Op::Cast(op, x) => {
                let from = self.type_of(x);
                let through = match x {
                    V::Inst(y) => match self.insts[y as usize].op {
                        Op::Cast(op2, z) => Some((op2, z)),
                        _ => None,
                    },
                    _ => None,
                };
                match op {
                    Cast::Bitcast => {
                        if from == ty {
                            return Some(x);
                        }
                        // There and back: the bits are the same.
                        if let Some((Cast::Bitcast, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        let V::Const(c) = x else { return None };
                        let to_float = matches!(self.types[ty.0 as usize], TypeDef::Float);
                        match self.consts[c as usize].1 {
                            Const::Int(bits) if to_float && self.int_bits(from) == Some(32) => {
                                Some(self.f32(bits as u32))
                            }
                            Const::Float(bits) if self.int_bits(ty) == Some(32) => {
                                Some(self.int_const(ty, i64::from(bits as i32)))
                            }
                            _ => None,
                        }
                    }
                    Cast::ZExt | Cast::SExt | Cast::Trunc => {
                        let to = self.int_bits(ty)?;
                        if let Some((bits, k)) = self.int_k(x) {
                            let k = if op == Cast::SExt {
                                signed(bits, k) as u64
                            } else {
                                k
                            };
                            return Some(self.k(ty, to, k));
                        }
                        // Widened and narrowed again.
                        if op == Cast::Trunc
                            && let Some((Cast::ZExt | Cast::SExt, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        None
                    }
                    _ => None,
                }
            }
            Op::Call(f, ref args)
                if clamps && args.len() == 3 && self.funcs[f as usize].name == "dx.op.binary.i32" =>
            {
                let (a0, a1, a2) = (args[0], args[1], args[2]);
                let (_, code) = self.int_k(a0)?;
                let (ka, kb) = (
                    self.int_k(a1).map(|k| k.1 as u32),
                    self.int_k(a2).map(|k| k.1 as u32),
                );
                if let (Some(x), Some(y)) = (ka, kb) {
                    return match code {
                        39 => Some(self.i32(x.max(y))),
                        40 => Some(self.i32(x.min(y))),
                        _ => None,
                    };
                }
                if a1 == a2 && matches!(code, 39 | 40) {
                    return Some(a1);
                }
                let (dyn_v, k) = match (ka, kb) {
                    (Some(k), None) => (a2, k),
                    (None, Some(k)) => (a1, k),
                    _ => return None,
                };
                match (code, k) {
                    (39, 0) => Some(dyn_v),
                    (39, u32::MAX) => Some(self.i32(u32::MAX)),
                    (40, 0) => Some(self.i32(0)),
                    (40, u32::MAX) => Some(dyn_v),
                    (40, k) if self.max_u32_bound(dyn_v, 4) <= k => Some(dyn_v),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// If `v` is a dword read from one of the host's own root SRV tables
    /// (`SLOT_TABLES` or `SLOT_SHIFTS` in `ROOT_CBV_SPACE`, SRV class 0),
    /// returns that table's register slot.
    fn host_table_slot(&self, v: V) -> Option<u8> {
        let V::Inst(bc) = v else { return None };
        let Op::Cast(Cast::Bitcast, ext) = self.insts[bc as usize].op else {
            return None;
        };
        let V::Inst(ei) = ext else { return None };
        let Op::Extract(V::Inst(load), 0) = self.insts[ei as usize].op else {
            return None;
        };
        let Op::Call(f, args) = &self.insts[load as usize].op else {
            return None;
        };
        if !self.funcs[*f as usize].name.starts_with("dx.op.rawBufferLoad.") {
            return None;
        }
        let call = |val: V, want: &str| -> Option<&[V]> {
            let V::Inst(a) = val else { return None };
            let Op::Call(cf, cargs) = &self.insts[a as usize].op else {
                return None;
            };
            (self.funcs[*cf as usize].name == want).then_some(&cargs[..])
        };
        let annotated = call(*args.get(1)?, "dx.op.annotateHandle")?;
        let made = call(*annotated.get(1)?, "dx.op.createHandleFromBinding")?;
        let V::Const(bind) = *made.get(1)? else {
            return None;
        };
        let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
            return None;
        };
        let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
            Const::Int(x) => Some(x as u64 & 0xffff_ffff),
            _ => None,
        };
        if field(2)? != u64::from(ROOT_CBV_SPACE) || field(3)? != 0 {
            return None;
        }
        let slot = field(0)?;
        if slot == u64::from(SLOT_SHIFTS) {
            Some(SLOT_SHIFTS)
        } else if slot == u64::from(SLOT_TABLES) {
            Some(SLOT_TABLES)
        } else {
            None
        }
    }

    /// Upper bound on an unsigned 32-bit integer value (`u32::MAX` if unknown).
    fn max_u32_bound(&self, v: V, depth: u32) -> u32 {
        if let Some((_, k)) = self.int_k(v) {
            return k as u32;
        }
        if depth == 0 {
            return u32::MAX;
        }
        // A view shift is 0, 4, 8 or 12 bytes, or `SHIFT_STRUCTURE` at a slot
        // that shows a ray-tracing structure (no raw read goes through one,
        // but its dword is in the table; #1509 took 12).
        if self.host_table_slot(v) == Some(SLOT_SHIFTS) {
            return SHIFT_STRUCTURE;
        }
        let V::Inst(i) = v else {
            return u32::MAX;
        };
        match &self.insts[i as usize].op {
            Op::Bin(Bin::Add | Bin::Or, x, y) => self
                .max_u32_bound(*x, depth - 1)
                .checked_add(self.max_u32_bound(*y, depth - 1))
                .unwrap_or(u32::MAX),
            Op::Bin(Bin::And, x, y) => {
                self.max_u32_bound(*x, depth - 1).min(self.max_u32_bound(*y, depth - 1))
            }
            Op::Bin(Bin::LShr, x, s) => {
                if let Some((_, sh)) = self.int_k(*s)
                    && sh < 32
                {
                    self.max_u32_bound(*x, depth - 1) >> (sh as u32)
                } else {
                    u32::MAX
                }
            }
            Op::Bin(Bin::Shl, x, s) => {
                if let Some((_, sh)) = self.int_k(*s)
                    && sh < 32
                {
                    let mx = self.max_u32_bound(*x, depth - 1);
                    if mx <= (u32::MAX >> (sh as u32)) {
                        mx << (sh as u32)
                    } else {
                        u32::MAX
                    }
                } else {
                    u32::MAX
                }
            }
            Op::Cast(Cast::ZExt, x) => match self.int_bits(self.type_of(*x)) {
                Some(b) if b < 32 => (1u32 << b) - 1,
                _ => u32::MAX,
            },
            Op::Select(cond, t, f) => {
                let is_in_heap_offset = |c: V, arm: V| -> bool {
                    let V::Inst(ci) = c else { return false };
                    let Op::Cmp(pred::NE, lhs, rhs) = self.insts[ci as usize].op else {
                        return false;
                    };
                    let flag = if self.int_k(rhs) == Some((32, 0)) {
                        lhs
                    } else if self.int_k(lhs) == Some((32, 0)) {
                        rhs
                    } else {
                        return false;
                    };
                    let V::Inst(fi) = flag else { return false };
                    let Op::Bin(Bin::LShr, entry, top) = self.insts[fi as usize].op else {
                        return false;
                    };
                    if self.int_k(top) != Some((32, 31))
                        || self.host_table_slot(entry) != Some(SLOT_TABLES)
                    {
                        return false;
                    }
                    let V::Inst(ai) = arm else { return false };
                    matches!(
                        self.insts[ai as usize].op,
                        Op::Bin(Bin::Shl, e2, sh) if e2 == entry && self.int_k(sh) == Some((32, 4))
                    )
                };
                if is_in_heap_offset(*cond, *t) {
                    (CONSTANTS_REACH as u32).max(self.max_u32_bound(*f, depth - 1))
                } else {
                    self.max_u32_bound(*t, depth - 1)
                        .max(self.max_u32_bound(*f, depth - 1))
                }
            }
            Op::Call(f, args)
                if args.len() == 3
                    && self.funcs[*f as usize].name == "dx.op.binary.i32"
                    && self.int_k(args[0]) == Some((32, 40)) =>
            {
                self.max_u32_bound(args[1], depth - 1)
                    .min(self.max_u32_bound(args[2], depth - 1))
            }
            _ => u32::MAX,
        }
    }

    /// Whether `ty` is an indivisible scalar leaf (never a struct/array aggregate).
    fn is_scalar_ty(&self, ty: Ty) -> bool {
        matches!(
            self.types[ty.0 as usize],
            TypeDef::Int(_) | TypeDef::Float | TypeDef::Double | TypeDef::Ptr(..)
        )
    }

    /// Traces pointer `v` through arbitrarily deep GEP chains to its root
    /// global and canonical, provably in-bounds, non-overlapping scalar-leaf
    /// path (or [`PtrPath::Dynamic`] for any dynamic, out-of-bounds, negative,
    /// aggregate, or non-canonical pointer).
    fn trace_ptr(&self, mut v: V, escaped: &[bool]) -> (PtrRoot, PtrPath) {
        let mut hops: Vec<(Ty, Ty, Vec<V>)> = Vec::new();
        for _ in 0..=self.insts.len() {
            match v {
                V::Global(g) => {
                    let global = &self.globals[g as usize];
                    let root = if global.init.is_some() {
                        PtrRoot::ConstGlobal(g)
                    } else if escaped.get(g as usize).copied().unwrap_or(true) {
                        PtrRoot::Unknown
                    } else if global.space == 0 {
                        PtrRoot::PrivateGlobal(g)
                    } else if global.space == 3 {
                        PtrRoot::SharedGlobal(g)
                    } else {
                        PtrRoot::Unknown
                    };
                    let mut cur_ty = global.ty;
                    let g_space = global.space;
                    let mut path: Vec<u64> = Vec::new();
                    let mut parent_array_len: Option<u32> = None;
                    for (gep_ty, res_ty, idx) in hops.into_iter().rev() {
                        if gep_ty != cur_ty || idx.is_empty() {
                            return (root, PtrPath::Dynamic);
                        }
                        let mut consts = Vec::with_capacity(idx.len());
                        for ix in idx {
                            let Some((bits, k)) = self.int_k(ix) else {
                                return (root, PtrPath::Dynamic);
                            };
                            if bits == 0 {
                                return (root, PtrPath::Dynamic);
                            }
                            consts.push(signed(bits, k));
                        }
                        let s0 = consts[0];
                        if s0 != 0 {
                            let (Some(len), Some(last)) = (parent_array_len, path.last_mut())
                            else {
                                return (root, PtrPath::Dynamic);
                            };
                            let next = i128::from(*last) + i128::from(s0);
                            if next < 0 || next >= i128::from(len) {
                                return (root, PtrPath::Dynamic);
                            }
                            *last = next as u64;
                        }
                        for &s in &consts[1..] {
                            if s < 0 {
                                return (root, PtrPath::Dynamic);
                            }
                            match &self.types[cur_ty.0 as usize] {
                                TypeDef::Array(len, elem) if (s as u64) < u64::from(*len) => {
                                    path.push(s as u64);
                                    parent_array_len = Some(*len);
                                    cur_ty = *elem;
                                }
                                TypeDef::Struct(_, fields) if (s as u64) < fields.len() as u64 => {
                                    path.push(s as u64);
                                    parent_array_len = None;
                                    cur_ty = fields[s as usize];
                                }
                                _ => return (root, PtrPath::Dynamic),
                            }
                        }
                        if !matches!(
                            self.types[res_ty.0 as usize],
                            TypeDef::Ptr(pt, sp) if pt == cur_ty && sp == g_space
                        ) {
                            return (root, PtrPath::Dynamic);
                        }
                    }
                    if !self.is_scalar_ty(cur_ty) {
                        return (root, PtrPath::Dynamic);
                    }
                    return (root, PtrPath::Const(cur_ty, path));
                }
                V::Inst(id) => {
                    let inst = &self.insts[id as usize];
                    let Op::Gep(gep_ty, base, idx) = &inst.op else {
                        return (PtrRoot::Unknown, PtrPath::Dynamic);
                    };
                    hops.push((*gep_ty, inst.ty, idx.clone()));
                    v = *base;
                }
                _ => return (PtrRoot::Unknown, PtrPath::Dynamic),
            }
        }
        (PtrRoot::Unknown, PtrPath::Dynamic)
    }

    /// Per global: whether its address (or any GEP derived from it) escapes
    /// beyond direct `Gep`/`Load`/`Store`/`AtomicRmw`/`CmpXchg` pointer slots.
    fn escaped_globals(&self, order: &[usize]) -> Vec<bool> {
        let mut escaped = vec![false; self.globals.len()];
        if escaped.is_empty() {
            return escaped;
        }
        let mut gep_root: Vec<Option<u32>> = vec![None; self.insts.len()];
        let root_of = |gep_root: &[Option<u32>], v: V| match v {
            V::Global(g) => Some(g),
            V::Inst(i) => gep_root[i as usize],
            _ => None,
        };
        for &b in order {
            for &i in &self.blocks[b].body {
                if let Op::Gep(_, base, _) = self.insts[i as usize].op {
                    gep_root[i as usize] = root_of(&gep_root, base);
                }
            }
        }
        let mark = |escaped: &mut [bool], gep_root: &[Option<u32>], v: V| {
            if let Some(g) = root_of(gep_root, v) {
                escaped[g as usize] = true;
            }
        };
        for &b in order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                match &self.insts[i as usize].op {
                    Op::Gep(_, _, idx) => {
                        for &ix in idx {
                            mark(&mut escaped, &gep_root, ix);
                        }
                    }
                    Op::Load(_) => {}
                    Op::Store(_, val) | Op::AtomicRmw(_, _, val) => {
                        mark(&mut escaped, &gep_root, *val);
                    }
                    Op::CmpXchg(_, exp, new) => {
                        mark(&mut escaped, &gep_root, *exp);
                        mark(&mut escaped, &gep_root, *new);
                    }
                    other => {
                        for_each_operand(other, |v| mark(&mut escaped, &gep_root, v));
                    }
                }
            }
        }
        escaped
    }

    /// Whether `p` is a provably in-bounds constant pointer to a scalar of
    /// type `val_ty` inside an immutable constant global (safe to load
    /// speculatively during LICM).
    fn is_in_bounds_const_global_ptr(&self, p: V, val_ty: Ty) -> bool {
        matches!(
            self.trace_ptr(p, &[]),
            (PtrRoot::ConstGlobal(_), PtrPath::Const(leaf_ty, _)) if leaf_ty == val_ty
        )
    }

    /// What kind of instruction `i` is for merging.
    pub(super) fn class(&self, effects: &[Effect], i: u32, deep_const_loads: bool) -> Effect {
        match &self.insts[i as usize].op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => Effect::Pure,
            Op::Load(p) => {
                // A constant table reads the same whatever is stored; only
                // opt-in passes walk multi-hop GEP chains so default passes
                // stay identical to `main`.
                if deep_const_loads {
                    let mut cur = *p;
                    for _ in 0..=self.insts.len() {
                        match cur {
                            V::Global(g) if self.globals[g as usize].init.is_some() => {
                                return Effect::Pure;
                            }
                            V::Inst(g) => match &self.insts[g as usize].op {
                                Op::Gep(_, base, _) => cur = *base,
                                _ => break,
                            },
                            _ => break,
                        }
                    }
                    Effect::Reads
                } else {
                    let base = match *p {
                        V::Inst(g) => match &self.insts[g as usize].op {
                            Op::Gep(_, base, _) => *base,
                            _ => *p,
                        },
                        _ => *p,
                    };
                    match base {
                        V::Global(g) if self.globals[g as usize].init.is_some() => Effect::Pure,
                        _ => Effect::Reads,
                    }
                }
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Effect::Writes,
            Op::Phi(_) => Effect::Lanes,
            Op::Call(f, _) => effects[*f as usize],
        }
    }

    /// Whether instruction `i` is a pure operation whose value is the same
    /// wherever it runs, and which does not trap on a value a branch excluded.
    /// [`HOIST`] moves the instructions a handle's index is made from above the
    /// branches that make it, so they run on paths which never reached them.
    fn hoistable_index(&self, i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Bin(Bin::UDiv | Bin::SDiv | Bin::URem, _, _) => false,
            Op::Bin(Bin::Shl | Bin::LShr | Bin::AShr, _, amount) => self
                .int_k(*amount)
                .zip(self.int_bits(self.insts[i as usize].ty))
                .is_some_and(|((_, k), bits)| k < u64::from(bits)),
            Op::Bin(..) | Op::Cast(..) | Op::Extract(..) => true,
            Op::Call(f, args) => {
                let full = self.funcs[*f as usize].name.as_str();
                let name = full.strip_prefix("dx.op.").unwrap_or(full);
                match name {
                    // Only speculate `cbufferLoadLegacy*` when its row index is a constant.
                    name if name.starts_with("cbufferLoadLegacy") => {
                        args.get(2).is_some_and(|&ix| self.int_k(ix).is_some())
                    }
                    name if name.starts_with("createHandleForLib")
                        || name == "createHandleFromBinding" =>
                    {
                        true
                    }
                    // `dx.op.binary.i32`: only `IMax`/`IMin`/`UMax`/`UMin`
                    // (opcodes `37..=40`, used for heap index clamps).
                    "binary.i32" => args
                        .first()
                        .and_then(|&op| self.int_k(op))
                        .is_some_and(|(_, op)| matches!(op, 37..=40)),
                    _ => false,
                }
            }
            _ => false,
        }
    }

    fn handle_sig(
        &self,
        v: V,
        rem_depth: u8,
        memo: &mut [Option<HandleSig>],
    ) -> Option<HandleSig> {
        Some(match v {
            V::Global(g) => HandleSig::Global(g),
            V::Func(f) => HandleSig::Func(f),
            V::Const(c) => match self.int_k(v) {
                Some((bits, k)) => HandleSig::Int(bits, k),
                None => HandleSig::Const(c),
            },
            V::Inst(op) => {
                if rem_depth == 0 || !self.hoistable_index(op) {
                    return Some(HandleSig::Inst(op));
                }
                if let Some(cached) = &memo[op as usize] {
                    return Some(cached.clone());
                }
                let sig = self.inst_handle_sig(op, rem_depth - 1, memo)?;
                memo[op as usize] = Some(sig.clone());
                sig
            }
        })
    }

    fn inst_handle_sig(
        &self,
        i: u32,
        rem_depth: u8,
        memo: &mut [Option<HandleSig>],
    ) -> Option<HandleSig> {
        let inst = &self.insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                let mut sa = self.handle_sig(*a, rem_depth, memo)?;
                let mut sb = self.handle_sig(*b, rem_depth, memo)?;
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && self.int_bits(inst.ty).is_some();
                if commutes && sb < sa {
                    std::mem::swap(&mut sa, &mut sb);
                }
                HandleSig::Bin(*op as u8, inst.ty, Box::new(sa), Box::new(sb))
            }
            Op::Cast(op, a) => {
                let sa = self.handle_sig(*a, rem_depth, memo)?;
                HandleSig::Cast(*op as u8, inst.ty, Box::new(sa))
            }
            Op::Extract(a, n) => {
                let sa = self.handle_sig(*a, rem_depth, memo)?;
                HandleSig::Extract(Box::new(sa), *n)
            }
            Op::Call(f, args) => {
                let mut sargs = Vec::with_capacity(args.len());
                for &a in args {
                    sargs.push(self.handle_sig(a, rem_depth, memo)?);
                }
                HandleSig::Call(*f, sargs)
            }
            _ => return None,
        })
    }

    /// Maximum `depth[def_block]` across non-hoistable `V::Inst` leaves
    /// reachable from `v` through [`Self::hoistable_index`] chains.
    fn min_handle_depth(
        &self,
        v: V,
        rem_depth: u8,
        def_block: &[usize],
        depth: &[usize],
        memo: &mut [Option<Option<usize>>],
    ) -> Option<usize> {
        let V::Inst(op) = v else {
            return Some(0);
        };
        let b = def_block[op as usize];
        if b == usize::MAX {
            return None;
        }
        if rem_depth == 0 || !self.hoistable_index(op) {
            return Some(depth[b]);
        }
        if let Some(cached) = memo[op as usize] {
            return cached;
        }
        let mut need = Some(0usize);
        for_each_operand(&self.insts[op as usize].op, |child| {
            let Some(cur) = need else { return };
            match self.min_handle_depth(child, rem_depth - 1, def_block, depth, memo) {
                Some(d) => need = Some(cur.max(d)),
                None => need = None,
            }
        });
        memo[op as usize] = Some(need);
        need
    }

    /// [`HOIST`]: a uniform `dx.op.createHandleFromHeap`, its
    /// `dx.op.annotateHandle` and the pure, non-trapping instructions its index
    /// is made from move when profitable (out of natural loops or when identical
    /// across >= 2 blocks to their nearest common dominator).
    fn hoist_handles(&mut self) -> bool {
        let is_false = |m: &Self, v: V| m.int_k(v).is_some_and(|(_, k)| k == 0);
        let any_handle = self.blocks.iter().any(|b| {
            b.body.iter().any(|&i| {
                matches!(&self.insts[i as usize].op, Op::Call(f, args)
                    if self.funcs[*f as usize].name == "dx.op.createHandleFromHeap"
                        && args.len() >= 4
                        && is_false(self, args[3]))
            })
        });
        if !any_handle || self.blocks.len() <= 1 {
            return false;
        }
        let tree = self.dominator_tree();
        let n = self.blocks.len();
        let mut depth = vec![0usize; n];
        let mut stack = vec![0usize];
        while let Some(b) = stack.pop() {
            for &c in &tree.children[b] {
                depth[c] = depth[b] + 1;
                stack.push(c);
            }
        }
        let mut def_block = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                def_block[i as usize] = b;
            }
        }
        let mut loops: Vec<(usize, Vec<bool>)> = Vec::new();
        for &b in &tree.order {
            for &h in successors(self.blocks[b].term).iter() {
                if !dominates(&tree.idom, h, b) {
                    continue;
                }
                let at = match loops.iter().position(|l| l.0 == h) {
                    Some(at) => at,
                    None => {
                        let mut blocks = vec![false; n];
                        blocks[h] = true;
                        loops.push((h, blocks));
                        loops.len() - 1
                    }
                };
                let mut lstack = vec![b];
                while let Some(x) = lstack.pop() {
                    if !loops[at].1[x] {
                        loops[at].1[x] = true;
                        lstack.extend(tree.preds[x].iter().copied());
                    }
                }
            }
        }
        let common = |mut a: usize, mut b: usize| {
            while depth[a] > depth[b] {
                a = tree.idom[a];
            }
            while depth[b] > depth[a] {
                b = tree.idom[b];
            }
            while a != b {
                a = tree.idom[a];
                b = tree.idom[b];
            }
            a
        };

        let mut handles: Vec<(u32, usize, HandleSig)> = Vec::new();
        let mut groups: HashMap<HandleSig, Vec<(u32, usize)>> = HashMap::new();
        let mut sig_memo: Vec<Option<HandleSig>> = vec![None; self.insts.len()];
        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                if let Op::Call(f, args) = &self.insts[i as usize].op
                    && self.funcs[*f as usize].name == "dx.op.createHandleFromHeap"
                    && args.len() >= 4
                    && is_false(self, args[3])
                    && let Some(sig) = self.inst_handle_sig(i, 16, &mut sig_memo)
                {
                    groups.entry(sig.clone()).or_default().push((i, b));
                    handles.push((i, b, sig));
                }
            }
        }
        if handles.is_empty() {
            return false;
        }

        let mut depth_memo: Vec<Option<Option<usize>>> = vec![None; self.insts.len()];
        let handle_min_depth = |h: u32, memo: &mut [Option<Option<usize>>]| -> Option<usize> {
            let mut need = Some(0usize);
            for_each_operand(&self.insts[h as usize].op, |child| {
                let Some(cur) = need else { return };
                match self.min_handle_depth(child, 16, &def_block, &depth, memo) {
                    Some(d) => need = Some(cur.max(d)),
                    None => need = None,
                }
            });
            need
        };

        let mut goals: Vec<Option<usize>> = vec![None; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let tighten = |goals: &mut [Option<usize>], inst: u32, cand: usize| -> bool {
            match goals[inst as usize] {
                Some(old) if depth[cand] >= depth[old] => false,
                _ => {
                    goals[inst as usize] = Some(cand);
                    true
                }
            }
        };

        for (h, b, sig) in handles {
            let Some(min_d) = handle_min_depth(h, &mut depth_memo) else {
                continue;
            };
            let mut goal: Option<usize> = None;
            if let Some(group) = groups.get(&sig)
                && group.iter().any(|&(_, other)| other != b)
            {
                let mut lca = b;
                for &(_, other) in group {
                    lca = common(lca, other);
                }
                if min_d <= depth[lca] && lca != b && depth[lca] < depth[b] {
                    goal = Some(lca);
                }
            }
            for (header, in_loop) in &loops {
                if !in_loop[b] || *header == 0 {
                    continue;
                }
                let exit_dom = tree.idom[*header];
                if exit_dom != usize::MAX
                    && min_d <= depth[exit_dom]
                    && depth[exit_dom] < depth[b]
                    && goal.is_none_or(|g| depth[exit_dom] < depth[g])
                {
                    goal = Some(exit_dom);
                }
            }
            if let Some(g) = goal
                && tighten(&mut goals, h, g)
            {
                work.push(h);
            }
        }
        if work.is_empty() {
            return false;
        }
        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                if let Op::Call(f, args) = &self.insts[i as usize].op
                    && self.funcs[*f as usize].name == "dx.op.annotateHandle"
                    && let Some(&V::Inst(h)) = args.get(1)
                    && let Some(g) = goals[h as usize]
                {
                    tighten(&mut goals, i, g);
                }
            }
        }
        while let Some(i) = work.pop() {
            let Some(g) = goals[i as usize] else { continue };
            for_each_operand(&self.insts[i as usize].op, |v| {
                let V::Inst(op) = v else { return };
                if def_block[op as usize] == usize::MAX || !self.hoistable_index(op) {
                    return;
                }
                if tighten(&mut goals, op, g) {
                    work.push(op);
                }
            });
        }
        let mut moved = false;
        for &b in &tree.order {
            if b == 0 {
                continue;
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            for i in body {
                let Some(mut target) = goals[i as usize] else {
                    kept.push(i);
                    continue;
                };
                let mut ok = true;
                for_each_operand(&self.insts[i as usize].op, |v| {
                    let V::Inst(op) = v else { return };
                    match def_block[op as usize] {
                        usize::MAX => ok = false,
                        ob if depth[ob] > depth[target] => target = ob,
                        _ => {}
                    }
                });
                if !ok
                    || target == b
                    || depth[target] >= depth[b]
                    || !dominates(&tree.idom, target, b)
                {
                    kept.push(i);
                    continue;
                }
                self.blocks[target].body.push(i);
                def_block[i as usize] = target;
                moved = true;
            }
            self.blocks[b].body = kept;
        }
        moved
    }

    fn is_ro_handle(&self, h: V) -> bool {
        let V::Inst(id) = h else { return false };
        let Op::Call(f, args) = &self.insts[id as usize].op else {
            return false;
        };
        match self.funcs[*f as usize].name.as_str() {
            "dx.op.annotateHandle" => {
                let Some(&V::Const(props)) = args.get(2) else {
                    return false;
                };
                let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                    return false;
                };
                let Some(&kind_c) = fields.first() else {
                    return false;
                };
                if !matches!(
                    self.int_k(V::Const(kind_c)),
                    Some((32, k)) if (k & 0x7000) == 0 && (1..=13).contains(&(k & 0xff))
                ) {
                    return false;
                }
                if let Some(&V::Inst(inner)) = args.get(1)
                    && let Op::Call(inner_f, _) = &self.insts[inner as usize].op
                    && self.funcs[*inner_f as usize].name == "dx.op.createHandleFromBinding"
                {
                    return self.is_ro_handle(V::Inst(inner));
                }
                true
            }
            "dx.op.createHandleFromBinding" => {
                let Some(&V::Const(bind)) = args.get(1) else {
                    return false;
                };
                let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
                    return false;
                };
                let Some(&class_c) = fields.get(3) else {
                    return false;
                };
                if !matches!(self.int_k(V::Const(class_c)), Some((_, 0 | 2))) {
                    return false;
                }
                let is_slot_memory = matches!(
                    (
                        fields.first().and_then(|&c| self.int_k(V::Const(c))),
                        fields.get(1).and_then(|&c| self.int_k(V::Const(c))),
                        fields.get(2).and_then(|&c| self.int_k(V::Const(c))),
                    ),
                    (Some((_, lo)), Some((_, hi)), Some((_, space)))
                        if space == u64::from(ROOT_CBV_SPACE)
                            && lo <= u64::from(SLOT_MEMORY)
                            && u64::from(SLOT_MEMORY) <= hi
                );
                !is_slot_memory
            }
            _ => false,
        }
    }

    fn is_speculatable_pure_call(name: &str) -> bool {
        let base = name.split('.').next().unwrap_or(name);
        matches!(
            base,
            "unary"
                | "unaryBits"
                | "binary"
                | "tertiary"
                | "quaternary"
                | "isSpecialFloat"
                | "legacyF16ToF32"
                | "legacyF32ToF16"
                | "bitcastI16toF16"
                | "bitcastF16toI16"
                | "makeDouble"
                | "splitDouble"
                | "dot2AddHalf"
                | "dot2"
                | "dot3"
                | "dot4"
        )
    }

    fn natural_loops(&self, tree: &Tree) -> Vec<NaturalLoop> {
        let mut latches_by_header: HashMap<usize, Vec<usize>> = HashMap::new();
        for &b in &tree.order {
            for &s in successors(self.blocks[b].term).iter() {
                if dominates(&tree.idom, s, b) {
                    latches_by_header.entry(s).or_default().push(b);
                }
            }
        }
        let n_blocks = self.blocks.len();
        let mut loops: Vec<NaturalLoop> = Vec::with_capacity(latches_by_header.len());
        for (header, latches) in latches_by_header {
            if header == 0 {
                continue;
            }
            let mut in_loop = vec![false; n_blocks];
            in_loop[header] = true;
            let mut work = Vec::new();
            for latch in latches {
                if !in_loop[latch] {
                    in_loop[latch] = true;
                    work.push(latch);
                }
            }
            while let Some(b) = work.pop() {
                for &p in &tree.preds[b] {
                    if !in_loop[p] {
                        in_loop[p] = true;
                        work.push(p);
                    }
                }
            }
            let size = in_loop.iter().filter(|&&x| x).count();
            loops.push(NaturalLoop {
                header,
                in_loop,
                size,
            });
        }
        loops.sort_by_key(|l| (l.size, l.header));
        loops
    }

    fn can_hoist(
        &self,
        effects: &[Effect],
        i: u32,
        guaranteed: bool,
        loop_has_no_writes: bool,
    ) -> bool {
        match &self.insts[i as usize].op {
            Op::Bin(Bin::UDiv | Bin::URem, _, rhs) => {
                self.int_k(*rhs).is_some_and(|(_, k)| k != 0)
            }
            Op::Bin(Bin::SDiv, _, rhs) => self
                .int_k(*rhs)
                .is_some_and(|(bits, k)| k != 0 && signed(bits, k) != -1),
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => true,
            Op::Load(p) => {
                self.class(effects, i, true) == Effect::Pure
                    && (guaranteed
                        || self.is_in_bounds_const_global_ptr(*p, self.insts[i as usize].ty))
            }
            Op::Call(f, args) => {
                if effects[*f as usize] == Effect::Reads {
                    if !(loop_has_no_writes && guaranteed) {
                        return false;
                    }
                    let name = self.funcs[*f as usize].name.as_str();
                    let name = name.strip_prefix("dx.op.").unwrap_or(name);
                    if name.starts_with("cbufferLoad") {
                        return true;
                    }
                    if name.starts_with("rawBufferLoad")
                        || name.starts_with("bufferLoad")
                        || name.starts_with("textureLoad")
                    {
                        return args.get(1).is_some_and(|&h| self.is_ro_handle(h));
                    }
                    return false;
                }
                if effects[*f as usize] != Effect::Pure {
                    return false;
                }
                if guaranteed {
                    return true;
                }
                let name = self.funcs[*f as usize].name.as_str();
                let name = name.strip_prefix("dx.op.").unwrap_or(name);
                if Self::is_speculatable_pure_call(name) {
                    return true;
                }
                (licm_cbuf() >= 1
                    && name.starts_with("cbufferLoadLegacy")
                    && args.get(2).is_some_and(|&ix| self.int_k(ix).is_some()))
                    || (licm_cbuf() >= 2
                        && matches!(
                            name,
                            "createHandleFromHeap" | "createHandleFromBinding" | "annotateHandle"
                        ))
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) | Op::Phi(_) => false,
        }
    }

    fn operands_invariant(
        &self,
        i: u32,
        in_loop: &[bool],
        def_block: &[usize],
        idom: &[usize],
        dom_target: usize,
    ) -> bool {
        let mut ok = true;
        for_each_operand(&self.insts[i as usize].op, |v| {
            if let V::Inst(op) = v {
                let b = def_block[op as usize];
                if b == usize::MAX || in_loop[b] || !dominates(idom, b, dom_target) {
                    ok = false;
                }
            }
        });
        ok
    }

    fn split_preheader(
        &mut self,
        entry_pred: usize,
        header: usize,
        tree: &mut Tree,
        loops: &mut [NaturalLoop],
        cur_idx: usize,
    ) -> usize {
        let ph = self.new_block();
        self.blocks[ph].term = Some(Term::Br(header));
        match self.blocks[entry_pred].term {
            Some(Term::CondBr(c, t, f)) => {
                let t = if t == header { ph } else { t };
                let f = if f == header { ph } else { f };
                self.blocks[entry_pred].term = Some(Term::CondBr(c, t, f));
            }
            _ => unreachable!("split_preheader called on non-CondBr predecessor"),
        }
        for n in 0..self.blocks[header].phis.len() {
            let p = self.blocks[header].phis[n];
            if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                for (_, from) in incoming {
                    if *from == entry_pred {
                        *from = ph;
                    }
                }
            }
        }
        tree.idom.push(entry_pred);
        tree.idom[header] = ph;
        tree.preds.push(vec![entry_pred]);
        for p in &mut tree.preds[header] {
            if *p == entry_pred {
                *p = ph;
            }
        }
        tree.children.push(vec![header]);
        for c in &mut tree.children[entry_pred] {
            if *c == header {
                *c = ph;
            }
        }
        if let Some(pos) = tree.order.iter().position(|&b| b == header) {
            tree.order.insert(pos, ph);
        }
        for (k, lp) in loops.iter_mut().enumerate() {
            let in_outer = k != cur_idx && lp.in_loop[entry_pred] && lp.in_loop[header];
            lp.in_loop.push(in_outer);
            if in_outer {
                lp.size += 1;
            }
        }
        ph
    }

    /// [`LICM`]: hoists pure, non-trapping loop-invariant instructions out of
    /// natural loops (innermost first) to their dominating preheader.
    fn licm(&mut self, licm_cheap: &mut HashMap<usize, usize>) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let mut tree = self.dominator_tree();
        let mut loops = self.natural_loops(&tree);
        if loops.is_empty() {
            return false;
        }

        let mut def_block = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                def_block[i as usize] = b;
            }
        }

        let mut any_changed = false;
        for idx in 0..loops.len() {
            let header = loops[idx].header;
            let outside_preds: Vec<usize> = tree.preds[header]
                .iter()
                .copied()
                .filter(|&p| !loops[idx].in_loop[p])
                .collect();
            if outside_preds.len() != 1 {
                continue;
            }
            let entry_pred = outside_preds[0];
            let mut preheader = match self.blocks[entry_pred].term {
                Some(Term::Br(t)) if t == header => Some(entry_pred),
                Some(Term::CondBr(_, t, f)) if (t == header) != (f == header) => None,
                _ => continue,
            };

            let mut guaranteed_blocks = vec![false; self.blocks.len()];
            let mut cur = header;
            loop {
                if guaranteed_blocks[cur] {
                    break;
                }
                guaranteed_blocks[cur] = true;
                let has_barrier_exit = self.blocks[cur].body.iter().any(|&inst_id| {
                    matches!(self.insts[inst_id as usize].op, Op::Call(f, _)
                        if effects[f as usize] == Effect::Writes
                            && write_kind(&self.funcs[f as usize]) == WriteKind::All)
                });
                if has_barrier_exit {
                    break;
                }
                match self.blocks[cur].term {
                    Some(Term::Br(next))
                        if loops[idx].in_loop[next]
                            && next != header
                            && tree.preds[next].len() == 1
                            && tree.preds[next][0] == cur =>
                    {
                        cur = next;
                    }
                    _ => break,
                }
            }
            let loop_blocks: Vec<usize> = tree
                .order
                .iter()
                .copied()
                .filter(|&b| loops[idx].in_loop[b])
                .collect();
            let loop_has_no_writes = !loop_blocks.iter().any(|&lb| {
                self.blocks[lb].body.iter().any(|&inst_id| {
                    match &self.insts[inst_id as usize].op {
                        Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
                        Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
                        _ => false,
                    }
                })
            });

            const MAX_CHEAP_HOIST: usize = 32;
            let hoisted_cheap = licm_cheap.entry(header).or_insert(0);
            loop {
                let mut round_changed = false;
                for &b in &loop_blocks {
                    let mut guaranteed = guaranteed_blocks[b];
                    let body = std::mem::take(&mut self.blocks[b].body);
                    let mut kept = Vec::with_capacity(body.len());
                    for i in body {
                        if let Op::Call(f, _) = self.insts[i as usize].op
                            && effects[f as usize] == Effect::Writes
                            && write_kind(&self.funcs[f as usize]) == WriteKind::All
                        {
                            guaranteed = false;
                        }
                        let dom_target = preheader.unwrap_or(entry_pred);
                        let is_expensive =
                            matches!(self.insts[i as usize].op, Op::Call(..) | Op::Load(..));
                        let under_budget = is_expensive || *hoisted_cheap < MAX_CHEAP_HOIST;
                        if under_budget
                            && self.can_hoist(&effects, i, guaranteed, loop_has_no_writes)
                            && self.operands_invariant(
                                i,
                                &loops[idx].in_loop,
                                &def_block,
                                &tree.idom,
                                dom_target,
                            )
                        {
                            if !is_expensive {
                                *hoisted_cheap += 1;
                            }
                            let ph = match preheader {
                                Some(ph) => ph,
                                None => {
                                    let ph = self.split_preheader(
                                        entry_pred,
                                        header,
                                        &mut tree,
                                        &mut loops,
                                        idx,
                                    );
                                    preheader = Some(ph);
                                    ph
                                }
                            };
                            self.blocks[ph].body.push(i);
                            def_block[i as usize] = ph;
                            round_changed = true;
                            any_changed = true;
                        } else {
                            kept.push(i);
                        }
                    }
                    self.blocks[b].body = kept;
                }
                if !round_changed {
                    break;
                }
            }
        }
        any_changed
    }

    /// Whether the program holds a store to a buffer or an atomic (texture
    /// stores change no buffer).
    fn stores_to_buffers(&self) -> bool {
        let is_store: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| {
                let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
                name.starts_with("bufferStore")
                    || name.starts_with("rawBufferStore")
                    || name.starts_with("atomic")
            })
            .collect();
        if !is_store.iter().any(|&s| s) {
            return false;
        }
        self.blocks.iter().flat_map(|blk| &blk.body).any(|&i| {
            matches!(self.insts[i as usize].op, Op::Call(f, _) if is_store[f as usize])
        })
    }

    fn fixed_funcs(&self) -> FixedFuncs {
        let mut buf_load = Vec::with_capacity(self.funcs.len());
        let mut annotate = None;
        let mut binding = None;
        for (idx, f) in self.funcs.iter().enumerate() {
            let name = f.name.as_str();
            let short = name.strip_prefix("dx.op.").unwrap_or(name);
            buf_load.push(short.starts_with("rawBufferLoad") || short.starts_with("bufferLoad"));
            if name == "dx.op.annotateHandle" {
                annotate = Some(idx as u32);
            } else if name == "dx.op.createHandleFromBinding" {
                binding = Some(idx as u32);
            }
        }
        FixedFuncs { buf_load, annotate, binding }
    }

    /// [`FIXED`]: whether `i` reads a buffer the program cannot change:
    /// any buffer read where the program stores to none (`every`), else a
    /// read of one of the host's own tables, which no view of the title's
    /// lies in.
    fn fixed_read(&self, i: u32, every: bool, ff: &FixedFuncs) -> bool {
        let call = |v: V, expected_fn: Option<u32>| -> Option<&[V]> {
            let target = expected_fn?;
            let V::Inst(a) = v else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            (*f == target).then_some(&args[..])
        };
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return false;
        };
        if !ff.buf_load[*f as usize] {
            return false;
        }
        if every {
            return true;
        }
        // The handle's binding: (first, last, space, class), class 0 an SRV.
        let binding = || -> Option<bool> {
            let annotated = call(*args.get(1)?, ff.annotate)?;
            let made = call(*annotated.get(1)?, ff.binding)?;
            let V::Const(bind) = *made.get(1)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
                return None;
            };
            let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
                Const::Int(x) => Some(x as u64 & 0xffff_ffff),
                _ => None,
            };
            let tables = [SLOT_TABLES, SLOT_SHIFTS, SLOT_STRIDES].map(u64::from);
            Some(tables.contains(&field(0)?) && field(2)? == u64::from(ROOT_CBV_SPACE) && field(3)? == 0)
        };
        binding().unwrap_or(false)
    }

    /// [`FOLD`], [`REUSE`], [`FACTS`], [`LOADS`] and [`FIXED`]: one walk over the
    /// dominator tree. Returns whether anything changed.
    fn merge(&mut self, passes: u32) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        let fixed = (passes & FIXED != 0).then(|| (!self.stores_to_buffers(), self.fixed_funcs()));
        let deep_const_loads = passes & OPT_IN != 0;
        let escaped = if passes & BARRIERS != 0 {
            self.escaped_globals(&tree.order)
        } else {
            Vec::new()
        };
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut changed = false;
        // Joins of one value: until none is left (one gone can leave
        // another with one value).
        if passes & FOLD != 0 {
            let mut again = true;
            while again {
                again = false;
                for &b in &tree.order {
                    for &p in &self.blocks[b].phis {
                        if repl[p as usize].is_some() {
                            continue;
                        }
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            continue;
                        };
                        let mut one = None;
                        let mut same = true;
                        for &(v, _) in incoming {
                            let v = resolve(&repl, v);
                            if v == V::Inst(p) {
                                continue;
                            }
                            match one {
                                None => one = Some(v),
                                Some(o) if o == v => {}
                                Some(_) => same = false,
                            }
                        }
                        if let (true, Some(v)) = (same, one) {
                            repl[p as usize] = Some(v);
                            again = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        // The values every path to the block being walked has computed
        // (those of the blocks above it in the tree, and its own so far).
        let mut known = InstSet::default();
        let mut known_undo: Vec<(u64, u32)> = Vec::new();
        // The reads of the block being walked since its last store.
        let mut read = InstSet::default();
        let mut facts = Facts::new(self.insts.len());
        let mut joins: FxHashMap<Vec<(usize, V)>, V> = FxHashMap::default();
        let (yes, no) = (self.bool(true), self.bool(false));
        enum Step {
            Enter(usize),
            Leave(usize, usize, usize),
        }
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(known_mark, bits_mark, cmp_mark) => {
                    for (hash, idx) in known_undo.drain(known_mark..) {
                        known.remove(hash, idx);
                    }
                    for idx in facts.bits_undo.drain(bits_mark..) {
                        facts.bits[idx as usize] = 0;
                    }
                    for k in facts.compares_undo.drain(cmp_mark..) {
                        facts.compares.remove(&k);
                    }
                    continue;
                }
            };
            let known_mark = known_undo.len();
            let bits_mark = facts.bits_undo.len();
            let cmp_mark = facts.compares_undo.len();
            // Reached from one block alone, by one side of its branch: the
            // condition is that side's, here and in every block below.
            if passes & FACTS != 0
                && let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                self.learn(resolve(&repl, c), b == t, &mut facts, 8);
            }
            let has_bits = !facts.bits_undo.is_empty();
            let known_bit = |facts_bits: &[u8], v: V| match v {
                V::Inst(idx) => match facts_bits[idx as usize] {
                    2 => yes,
                    1 => no,
                    _ => v,
                },
                _ => v,
            };
            read.clear();
            // Two joins of the same values from the same blocks are one.
            if passes & REUSE != 0 && self.blocks[b].phis.len() > 1 {
                joins.clear();
                for &p in &self.blocks[b].phis {
                    if repl[p as usize].is_some() {
                        continue;
                    }
                    let ty = self.insts[p as usize].ty;
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        continue;
                    };
                    let mut key: Vec<(usize, V)> = Vec::with_capacity(incoming.len() + 1);
                    for &(v, from) in incoming {
                        key.push((from, resolve(&repl, v)));
                    }
                    key.sort_unstable();
                    // The type too: an undefined value of one type is not
                    // that of another.
                    key.push((ty.0 as usize, V::Global(u32::MAX)));
                    match joins.get(&key) {
                        Some(&first) => {
                            repl[p as usize] = Some(first);
                            changed = true;
                        }
                        None => {
                            joins.insert(key, V::Inst(p));
                        }
                    }
                }
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            let mut barriers = BarrierState::default();
            let mut dropped_kept = false;
            for i in body {
                map_operands(&mut self.insts[i as usize].op, |v| {
                    let v = resolve(&repl, v);
                    if !has_bits {
                        return v;
                    }
                    let bit = known_bit(&facts.bits, v);
                    changed |= bit != v;
                    bit
                });
                if !facts.compares.is_empty()
                    && let Op::Cmp(p, x, y) = self.insts[i as usize].op
                    && let Some(&holds) = facts.compares.get(&(p, x, y))
                {
                    repl[i as usize] = Some(if holds { yes } else { no });
                    changed = true;
                    continue;
                }
                if passes & FOLD != 0
                    && let Some(v) = self.simplify(i, &mut changed, passes & COALESCE != 0)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                let class = self.class(&effects, i, deep_const_loads);
                let unchanging = match class {
                    Effect::Pure => passes & REUSE != 0,
                    Effect::Reads => fixed
                        .as_ref()
                        .is_some_and(|(every, ff)| self.fixed_read(i, *every, ff)),
                    _ => false,
                };
                if unchanging {
                    match known.get_or_insert(&self.insts, &self.types, i) {
                        Lookup::Hit(first) => {
                            repl[i as usize] = Some(first);
                            changed = true;
                            continue;
                        }
                        Lookup::Inserted(hash) => known_undo.push((hash, i)),
                        Lookup::Unkeyable => {}
                    }
                }
                // Reads of memory, and wave operations (the same lanes run
                // the whole block): the block's own earlier one.
                if passes & LOADS != 0
                    && matches!(class, Effect::Reads | Effect::Lanes)
                    && let Lookup::Hit(first) = read.get_or_insert(&self.insts, &self.types, i)
                {
                    repl[i as usize] = Some(first);
                    changed = true;
                    continue;
                }
                if class == Effect::Writes {
                    read.clear();
                }
                if passes & BARRIERS != 0 {
                    match &self.insts[i as usize].op {
                        Op::Load(p) => {
                            let (root, _) = self.trace_ptr(*p, &escaped);
                            barriers.on_load(root);
                        }
                        Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) | Op::Phi(_) => {
                            barriers.reset();
                        }
                        Op::Call(f, args) => match class {
                            Effect::Reads | Effect::Lanes => barriers.reset(),
                            Effect::Pure => {
                                if self.funcs[*f as usize].attr != Some(Attr::ReadNone) {
                                    barriers.reset();
                                }
                            }
                            Effect::Writes => match write_kind(&self.funcs[*f as usize]) {
                                WriteKind::Barrier => {
                                    let mode = if args.len() == 2
                                        && self.int_k(args[0]).is_some_and(|(_, op)| op == 80)
                                    {
                                        self.int_k(args[1]).map(|(_, m)| m)
                                    } else {
                                        None
                                    };
                                    if self.is_void(self.insts[i as usize].ty) {
                                        if let (Some(prev), Some(m)) = (barriers.adj, mode)
                                            && (prev & m) == m
                                        {
                                            changed = true;
                                            continue;
                                        }
                                        if let Some(m) = mode {
                                            let next_pos = kept.len();
                                            barriers.rar = match barriers.rar {
                                                RarState::AfterAnchor {
                                                    anchor_mode,
                                                    saw_lds_load: true,
                                                } if (m & 9) != 0 && (anchor_mode & m) == m => {
                                                    RarState::AfterMid {
                                                        anchor_mode,
                                                        mid_mode: m,
                                                        mid_pos: next_pos,
                                                        saw_lds_load: false,
                                                    }
                                                }
                                                RarState::AfterMid {
                                                    anchor_mode,
                                                    mid_mode,
                                                    mid_pos,
                                                    saw_lds_load: true,
                                                } => {
                                                    if (m & 9) == 9
                                                        && (m & mid_mode) == mid_mode
                                                    {
                                                        kept[mid_pos] = u32::MAX;
                                                        dropped_kept = true;
                                                        changed = true;
                                                        if (anchor_mode & m) == m {
                                                            RarState::AfterMid {
                                                                anchor_mode,
                                                                mid_mode: m,
                                                                mid_pos: next_pos,
                                                                saw_lds_load: false,
                                                            }
                                                        } else {
                                                            RarState::AfterAnchor {
                                                                anchor_mode: m,
                                                                saw_lds_load: false,
                                                            }
                                                        }
                                                    } else if (mid_mode & 9) == 9
                                                        && (m & 9) != 0
                                                        && (mid_mode & m) == m
                                                    {
                                                        RarState::AfterMid {
                                                            anchor_mode: mid_mode,
                                                            mid_mode: m,
                                                            mid_pos: next_pos,
                                                            saw_lds_load: false,
                                                        }
                                                    } else if (m & 9) == 9 {
                                                        RarState::AfterAnchor {
                                                            anchor_mode: m,
                                                            saw_lds_load: false,
                                                        }
                                                    } else {
                                                        RarState::None
                                                    }
                                                }
                                                _ if (m & 9) == 9 => RarState::AfterAnchor {
                                                    anchor_mode: m,
                                                    saw_lds_load: false,
                                                },
                                                _ => RarState::None,
                                            };
                                            barriers.adj = Some(m);
                                        } else {
                                            barriers.reset();
                                        }
                                    } else {
                                        barriers.reset();
                                    }
                                }
                                WriteKind::OutputOnly => barriers.on_non_lds_sink_store(),
                                WriteKind::ResourceMemory => {
                                    let name = self.funcs[*f as usize].name.as_str();
                                    let name = name.strip_prefix("dx.op.").unwrap_or(name);
                                    if name.starts_with("atomic") {
                                        barriers.reset();
                                    } else {
                                        barriers.on_non_lds_sink_store();
                                    }
                                }
                                WriteKind::All => barriers.reset(),
                            },
                        },
                        _ => {}
                    }
                }
                kept.push(i);
            }
            if passes & BARRIERS != 0 && matches!(self.blocks[b].term, Some(Term::Ret)) {
                match barriers.rar {
                    RarState::AfterMid {
                        mid_mode,
                        mid_pos,
                        saw_lds_load: true,
                        ..
                    } if (mid_mode & 1) != 0 && mid_mode & !(1 | 8) == 0 => {
                        kept[mid_pos] = u32::MAX;
                        dropped_kept = true;
                        changed = true;
                    }
                    RarState::TailBeforeRet { mid_pos } => {
                        kept[mid_pos] = u32::MAX;
                        dropped_kept = true;
                        changed = true;
                    }
                    _ => {}
                }
            }
            if dropped_kept {
                kept.retain(|&id| id != u32::MAX);
            }
            self.blocks[b].body = kept;
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                let c = resolve(&repl, c);
                let c = if has_bits { known_bit(&facts.bits, c) } else { c };
                self.blocks[b].term = Some(Term::CondBr(c, t, f));
            }
            steps.push(Step::Leave(known_mark, bits_mark, cmp_mark));
            for &c in tree.children[b].iter().rev() {
                steps.push(Step::Enter(c));
            }
        }
        if !changed {
            return false;
        }
        // Everything that read a replaced value reads its replacement
        // (joins read values from blocks walked after them).
        for blk in &mut self.blocks {
            blk.phis.retain(|&p| repl[p as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// [`FOLD`]: a branch on a constant goes one way. The side not taken
    /// loses the branching block's values at its joins, and so do the joins
    /// of blocks that nothing reaches any more. Returns whether a branch
    /// changed.
    fn prune(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(c, t, f)) = self.blocks[b].term else {
                continue;
            };
            // Both sides one block: two edges into it, left as they are.
            if t == f {
                continue;
            }
            let Some((_, k)) = self.int_k(c) else {
                continue;
            };
            let (taken, not) = if k != 0 { (t, f) } else { (f, t) };
            self.blocks[b].term = Some(Term::Br(taken));
            changed = true;
            for n in 0..self.blocks[not].phis.len() {
                let p = self.blocks[not].phis[n];
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    incoming.retain(|&(_, from)| from != b);
                }
            }
        }
        if !changed {
            return false;
        }
        let reached = self.reached();
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for (_, blk) in blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &p in &blk.phis {
                if let Op::Phi(incoming) = &mut insts[p as usize].op {
                    incoming.retain(|&(_, from)| reached[from]);
                }
            }
        }
        true
    }

    /// Whether instruction `i` must stay whatever reads it.
    fn has_effect(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
            _ => false,
        }
    }

    /// [`DEAD`]: keeps the instructions with an effect, the branch
    /// conditions, and what they read, transitively; the rest leave their
    /// blocks. Blocks no branch reaches are emptied (they are not written).
    fn drop_dead(&mut self) {
        let effects = self.effects();
        let reached = self.reached();
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if self.has_effect(&effects, i) {
                    mark(&mut live, &mut work, V::Inst(i));
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if reached[b] {
                blk.body.retain(|&i| live[i as usize]);
                blk.phis.retain(|&i| live[i as usize]);
            } else {
                blk.body.clear();
                blk.phis.clear();
            }
        }
        self.drop_unused_functions();
        self.drop_unused_tables();
    }

    /// See [`Usage`]: over the blocks reached from the entry.
    pub(crate) fn usage(&self) -> Usage {
        let mut u = Usage::default();
        let reached = self.reached();
        let wide = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Int(64);
        let mut call_kind = Vec::with_capacity(self.funcs.len());
        let mut annotate_id = None;
        for (idx, f) in self.funcs.iter().enumerate() {
            let full = f.name.as_str();
            if full == "dx.op.annotateHandle" {
                annotate_id = Some(idx as u32);
            }
            let name = full.strip_prefix("dx.op.").unwrap_or(full);
            let kind = if name.starts_with("wave") || name.starts_with("quad") {
                UsageCall::Wave
            } else if name == "createHandleFromHeap" {
                UsageCall::Heap
            } else if name.starts_with("atomic") && name.ends_with(".i64") {
                UsageCall::Atomic64
            } else if name.starts_with("textureLoad") || name.starts_with("bufferLoad") {
                UsageCall::TypedLoad
            } else {
                UsageCall::Other
            };
            call_kind.push(kind);
        }
        let narrow = |ty: Ty| matches!(self.types[ty.0 as usize], TypeDef::Half | TypeDef::Int(16));
        // The first field of a handle's annotation: its kind, with the UAV
        // bit; the second: the component type and count.
        let annotation = |h: V| -> Option<(i64, i64)> {
            let target = annotate_id?;
            let V::Inst(a) = h else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            if *f != target {
                return None;
            }
            let V::Const(props) = *args.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            match (
                &self.consts[fields[0] as usize].1,
                &self.consts[fields[1] as usize].1,
            ) {
                (Const::Int(kind), Const::Int(components)) => Some((*kind, *components)),
                _ => None,
            }
        };
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[i as usize];
                u.int64 |= wide(inst.ty);
                u.native16 |= narrow(inst.ty);
                for_each_operand(&inst.op, |v| {
                    u.int64 |= wide(self.type_of(v));
                    u.native16 |= narrow(self.type_of(v));
                });
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
                match call_kind[*f as usize] {
                    UsageCall::Wave => u.wave_ops = true,
                    UsageCall::Heap => match args.get(2).and_then(|&s| self.int_k(s)) {
                        Some((_, 0)) => u.heap_views = true,
                        _ => u.heap_samplers = true,
                    },
                    UsageCall::Atomic64 => u.atomic64 = true,
                    UsageCall::TypedLoad => {
                        u.typed_uav_loads |= args.get(1).and_then(|&h| annotation(h)).is_none_or(
                            |(kind, components)| kind & 0x1000 != 0 && components >> 8 & 0xff > 1,
                        );
                    }
                    UsageCall::Other => {}
                }
            }
        }
        u
    }

    /// A constant table no remaining load reads leaves the module (the
    /// validator refuses an internal declaration nothing uses). Shared
    /// memory stays declared whether it is read or not.
    fn drop_unused_tables(&mut self) {
        let mut used: Vec<bool> = self.globals.iter().map(|g| g.init.is_none()).collect();
        if used.iter().all(|&u| u) {
            return;
        }
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Global(g) = v {
                        used[g as usize] = true;
                    }
                });
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Global(g)) = md {
                used[*g as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.globals.retain(|_| {
            old += 1;
            used[old - 1]
        });
        let renumber = |v: V| match v {
            V::Global(g) if used[g as usize] => V::Global(new[g as usize]),
            v => v,
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, renumber);
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, v) = md {
                *v = renumber(*v);
            }
        }
    }

    /// Declarations no remaining call names leave the module (the validator
    /// refuses an external function nothing uses); the others keep their
    /// order, so `main` stays function 0.
    fn drop_unused_functions(&mut self) {
        let mut used: Vec<bool> = self.funcs.iter().map(|f| f.body).collect();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = self.insts[i as usize].op {
                    used[f as usize] = true;
                }
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                used[*f as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.funcs.retain(|_| {
            old += 1;
            used[old - 1]
        });
        self.func_ids = self
            .funcs
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), i as u32))
            .collect();
        // Instructions that left their block keep a stale number: nothing
        // reads them again.
        for inst in &mut self.insts {
            if let Op::Call(f, _) = &mut inst.op
                && used[*f as usize]
            {
                *f = new[*f as usize];
            }
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                *f = new[*f as usize];
            }
        }
    }

    fn float_bits_k(&self, v: V) -> Option<u32> {
        let V::Const(i) = v else { return None };
        let (_, Const::Float(bits)) = &self.consts[i as usize] else {
            return None;
        };
        Some(*bits)
    }

    /// A literal f32 constant only (no bitcast unwrapping, unlike
    /// `Module::float_k`), as the legacy-mul pass was written against.
    fn float_lit_k(&self, v: V) -> Option<f32> {
        self.float_bits_k(v).map(f32::from_bits)
    }

    /// [`FINITE_MUL`]: eliminates or narrows `v_mul_legacy_f32` zero-guards
    /// (`select(a == 0 || b == 0, +0.0, a * b)`) whenever sound float interval
    /// analysis proves `0 * Inf` / `0 * NaN` cannot occur and `-0.0` is either
    /// impossible or unobservable at every use (accounting for host FTZ).
    fn simplify_legacy_mul(&mut self, zero_sign: bool) -> bool {
        if self.blocks.is_empty() {
            return false;
        }

        #[derive(Clone, Copy)]
        struct FBound {
            lo: f32,
            hi: f32,
            no_nan: bool,
            /// Guaranteed not to hold `-0.0` (including after host FTZ).
            no_neg_zero: bool,
        }
        impl FBound {
            const UNKNOWN: Self = Self {
                lo: f32::NEG_INFINITY,
                hi: f32::INFINITY,
                no_nan: false,
                no_neg_zero: false,
            };
            fn exact_bits(bits: u32) -> Self {
                let x = f32::from_bits(bits);
                if x.is_nan() {
                    Self {
                        lo: f32::NEG_INFINITY,
                        hi: f32::INFINITY,
                        no_nan: false,
                        no_neg_zero: true,
                    }
                } else {
                    // Under host FTZ, negative subnormals can flush to `-0.0`.
                    let no_neg_zero =
                        bits != 0x8000_0000 && !(x < 0.0 && x > -f32::MIN_POSITIVE);
                    Self {
                        lo: x,
                        hi: x,
                        no_nan: true,
                        no_neg_zero,
                    }
                }
            }
            fn is_finite(self) -> bool {
                self.no_nan && self.lo.is_finite() && self.hi.is_finite()
            }
            fn is_nonzero(self) -> bool {
                // Require normal magnitude (`>= f32::MIN_POSITIVE`) so host FTZ
                // cannot flush the value to zero.
                self.no_nan && (self.lo >= f32::MIN_POSITIVE || self.hi <= -f32::MIN_POSITIVE)
            }
            fn can_be_pos_zero(self) -> bool {
                // Treat any subnormal (`|x| < f32::MIN_POSITIVE`) as possibly zero under FTZ.
                !self.no_nan || (self.lo < f32::MIN_POSITIVE && self.hi > -f32::MIN_POSITIVE)
            }
            fn can_be_neg_zero(self) -> bool {
                !self.no_neg_zero
                    && (!self.no_nan
                        || (self.lo < f32::MIN_POSITIVE && self.hi > -f32::MIN_POSITIVE))
            }
            fn can_be_neg(self) -> bool {
                !self.no_nan || self.lo < 0.0 || self.can_be_neg_zero()
            }
            fn can_be_pos(self) -> bool {
                !self.no_nan || self.hi > 0.0 || self.can_be_pos_zero()
            }
            fn join(self, other: Self) -> Self {
                Self {
                    lo: self.lo.min(other.lo),
                    hi: self.hi.max(other.hi),
                    no_nan: self.no_nan && other.no_nan,
                    no_neg_zero: self.no_neg_zero && other.no_neg_zero,
                }
            }
        }

        /// The bound of the float whose bits `v`, a 32-bit integer, holds: an
        /// integer constant, the integer view (`bitcast`) of a float already
        /// bounded, or a join (`phi`, `select`) of those whose ways in are
        /// all bounded already (not a loop's way back).
        fn int_view_bound(m: &Module, bounds: &[FBound], computed: &[bool], v: V, depth: u32) -> FBound {
            if m.int_bits(m.type_of(v)) != Some(32) || depth > 6 {
                return FBound::UNKNOWN;
            }
            if let Some((32, k)) = m.int_k(v) {
                return FBound::exact_bits(k as u32);
            }
            let V::Inst(i) = v else { return FBound::UNKNOWN };
            if !computed[i as usize] {
                return FBound::UNKNOWN;
            }
            match &m.insts[i as usize].op {
                Op::Cast(Cast::Bitcast, f) => match *f {
                    V::Inst(fi) if matches!(m.types.get(m.insts[fi as usize].ty.0 as usize), Some(TypeDef::Float)) => {
                        bounds[fi as usize]
                    }
                    V::Const(c) => match m.consts.get(c as usize).map(|x| &x.1) {
                        Some(Const::Float(bits)) => FBound::exact_bits(*bits),
                        _ => FBound::UNKNOWN,
                    },
                    _ => FBound::UNKNOWN,
                },
                Op::Select(_, t, f) => int_view_bound(m, bounds, computed, *t, depth + 1)
                    .join(int_view_bound(m, bounds, computed, *f, depth + 1)),
                Op::Phi(inc) if !inc.is_empty() => {
                    let mut acc: Option<FBound> = None;
                    for &(w, _) in inc {
                        if let V::Inst(wi) = w
                            && !computed[wi as usize]
                        {
                            return FBound::UNKNOWN;
                        }
                        let wb = int_view_bound(m, bounds, computed, w, depth + 1);
                        acc = Some(acc.map_or(wb, |a| a.join(wb)));
                    }
                    acc.unwrap_or(FBound::UNKNOWN)
                }
                _ => FBound::UNKNOWN,
            }
        }

        let tree = self.dominator_tree();
        let n_insts = self.insts.len();
        let mut bounds = vec![FBound::UNKNOWN; n_insts];
        let mut computed = vec![false; n_insts];

        let is_float_ty = |m: &Self, ty: Ty| {
            matches!(m.types.get(ty.0 as usize), Some(TypeDef::Float))
        };
        let get_bound = |m: &Self, bounds: &[FBound], v: V| -> FBound {
            match v {
                V::Const(c) => match m.consts.get(c as usize).map(|x| &x.1) {
                    Some(Const::Float(bits)) => FBound::exact_bits(*bits),
                    _ => FBound::UNKNOWN,
                },
                V::Inst(i) => bounds[i as usize],
                _ => FBound::UNKNOWN,
            }
        };

        // Bounds are rounded outward (an f64 corner taken to the f32 at or
        // beyond it), so a bound holds whether the host rounds a product to
        // nearest or fuses it into an `FMad`'s add (porting fix: #1511 took
        // the nearest f32, one ulp inside a fused result at worst, which can
        // flip the sign a `-0.0` proof rests on). The host's approximate
        // operations (division, `exp2`, `log2`, `sqrt`, `rsqrt`) widen theirs
        // by `APPROX`, well beyond their error.
        fn down(x: f64) -> f32 {
            let f = x as f32;
            if f64::from(f) > x { f.next_down() } else { f }
        }
        fn up(x: f64) -> f32 {
            let f = x as f32;
            if f64::from(f) < x { f.next_up() } else { f }
        }
        const APPROX: f64 = 1.0 / (1u32 << 16) as f64;
        let widen = |lo: f64, hi: f64, abs: f64| -> (f32, f32) {
            (down(lo - lo.abs() * APPROX - abs), up(hi + hi.abs() * APPROX + abs))
        };

        let mul_bound = |a: FBound, b: FBound| -> FBound {
            if !(a.is_finite() && b.is_finite()) {
                return FBound::UNKNOWN;
            }
            let corners = [
                f64::from(a.lo) * f64::from(b.lo),
                f64::from(a.lo) * f64::from(b.hi),
                f64::from(a.hi) * f64::from(b.lo),
                f64::from(a.hi) * f64::from(b.hi),
            ];
            let lo = down(corners.iter().copied().fold(f64::INFINITY, f64::min));
            let hi = up(corners.iter().copied().fold(f64::NEG_INFINITY, f64::max));
            if lo.is_finite() && hi.is_finite() {
                let no_neg_zero = lo >= f32::MIN_POSITIVE
                    || hi <= -f32::MIN_POSITIVE
                    || (!a.can_be_neg() && !b.can_be_neg())
                    || (a.hi < 0.0 && b.hi < 0.0);
                FBound { lo, hi, no_nan: true, no_neg_zero }
            } else {
                FBound::UNKNOWN
            }
        };

        let add_bound = |a: FBound, b: FBound| -> FBound {
            if !(a.is_finite() && b.is_finite()) {
                return FBound::UNKNOWN;
            }
            let lo = down(f64::from(a.lo) + f64::from(b.lo));
            let hi = up(f64::from(a.hi) + f64::from(b.hi));
            if lo.is_finite() && hi.is_finite() {
                // Under FTZ, a negative subnormal sum flushes to `-0.0`, so
                // `a.no_neg_zero || b.no_neg_zero` only prevents `-0.0` when
                // the result cannot be a negative subnormal (`lo >= 0.0`) or
                // is guaranteed normal nonzero.
                let no_neg_zero = lo >= f32::MIN_POSITIVE
                    || hi <= -f32::MIN_POSITIVE
                    || (lo >= 0.0 && (a.no_neg_zero || b.no_neg_zero));
                FBound { lo, hi, no_nan: true, no_neg_zero }
            } else {
                FBound::UNKNOWN
            }
        };

        let is_max_min_zero_fixup = |m: &Self, cond: V, t: V, f: V| -> Option<(bool, V, V)> {
            let V::Inst(fi) = f else { return None };
            let Op::Call(ff, ref fargs) = m.insts[fi as usize].op else {
                return None;
            };
            if fargs.len() != 3 || m.funcs[ff as usize].name != "dx.op.binary.f32" {
                return None;
            }
            let is_max = match m.int_k(fargs[0]) {
                Some((_, 35)) => true,
                Some((_, 36)) => false,
                _ => return None,
            };
            let t_ok = match t {
                V::Inst(ti) => matches!(m.insts[ti as usize].op, Op::Cast(Cast::Bitcast, _)),
                _ => matches!(m.float_bits_k(t), Some(0 | 0x8000_0000)),
            };
            if !t_ok {
                return None;
            }
            let V::Inst(ci) = cond else { return None };
            let Op::Cmp(pred::EQ, lhs, rhs) = m.insts[ci as usize].op else {
                return None;
            };
            let masked = if m.int_k(rhs) == Some((32, 0)) {
                lhs
            } else if m.int_k(lhs) == Some((32, 0)) {
                rhs
            } else {
                return None;
            };
            let V::Inst(mi) = masked else { return None };
            let Op::Bin(Bin::And, m1, m2) = m.insts[mi as usize].op else {
                return None;
            };
            let inner = if m.int_k(m2) == Some((32, 0x7FFF_FFFF)) {
                m1
            } else if m.int_k(m1) == Some((32, 0x7FFF_FFFF)) {
                m2
            } else {
                return None;
            };
            let matches_arg = |iv: V, fv: V| -> bool {
                if let (Some((32, ibits)), Some(fbits)) = (m.int_k(iv), m.float_bits_k(fv)) {
                    return ibits as u32 == fbits;
                }
                // `iv` the integer view of `fv`, or `fv` the float view of `iv`.
                if let V::Inst(fi) = fv
                    && matches!(m.insts[fi as usize].op, Op::Cast(Cast::Bitcast, src) if src == iv)
                {
                    return true;
                }
                let V::Inst(bi) = iv else { return false };
                matches!(m.insts[bi as usize].op, Op::Cast(Cast::Bitcast, src) if src == fv)
            };
            let matched = if let V::Inst(oi) = inner
                && let Op::Bin(Bin::Or, ia, ib) = m.insts[oi as usize].op
            {
                (matches_arg(ia, fargs[1]) && matches_arg(ib, fargs[2]))
                    || (matches_arg(ia, fargs[2]) && matches_arg(ib, fargs[1]))
            } else {
                (matches_arg(inner, fargs[1]) && m.float_bits_k(fargs[2]) == Some(0))
                    || (matches_arg(inner, fargs[2]) && m.float_bits_k(fargs[1]) == Some(0))
            };
            if matched {
                Some((is_max, fargs[1], fargs[2]))
            } else {
                None
            }
        };

        for &b in &tree.order {
            for &p in &self.blocks[b].phis {
                let ty = self.insts[p as usize].ty;
                if is_float_ty(self, ty)
                    && let Op::Phi(ref inc) = self.insts[p as usize].op
                    && !inc.is_empty()
                {
                    let mut acc: Option<FBound> = None;
                    let mut all_ready = true;
                    for &(v, _) in inc {
                        if let V::Inst(vi) = v
                            && !computed[vi as usize]
                        {
                            all_ready = false;
                            break;
                        }
                        let vb = get_bound(self, &bounds, v);
                        acc = Some(match acc {
                            Some(cur) => cur.join(vb),
                            None => vb,
                        });
                    }
                    if all_ready && let Some(ab) = acc {
                        bounds[p as usize] = ab;
                    }
                }
                computed[p as usize] = true;
            }
            for &i in &self.blocks[b].body {
                let ty = self.insts[i as usize].ty;
                if is_float_ty(self, ty) {
                    let bnd = match &self.insts[i as usize].op {
                        // A register read back as a float: the integer view of
                        // floats (or integer constants), through the joins and
                        // selects of the register's paths.
                        Op::Cast(Cast::Bitcast, x) => int_view_bound(self, &bounds, &computed, *x, 0),
                        Op::Cast(Cast::UiToFp, x) => match self.int_bits(self.type_of(*x)) {
                            Some(bits) if bits <= 64 => {
                                let hi = if bits == 64 {
                                    u64::MAX as f32
                                } else {
                                    ((1u64 << bits) - 1) as f32
                                };
                                FBound { lo: 0.0, hi, no_nan: true, no_neg_zero: true }
                            }
                            _ => FBound::UNKNOWN,
                        },
                        Op::Cast(Cast::SiToFp, x) => match self.int_bits(self.type_of(*x)) {
                            Some(bits) if (1..=64).contains(&bits) => {
                                let (lo, hi) = if bits == 64 {
                                    (i64::MIN as f32, i64::MAX as f32)
                                } else {
                                    (-(1i64 << (bits - 1)) as f32, ((1i64 << (bits - 1)) - 1) as f32)
                                };
                                FBound { lo, hi, no_nan: true, no_neg_zero: true }
                            }
                            _ => FBound::UNKNOWN,
                        },
                        Op::Bin(Bin::Add, a, b) => {
                            add_bound(get_bound(self, &bounds, *a), get_bound(self, &bounds, *b))
                        }
                        Op::Bin(Bin::Sub, a, b) => {
                            let ba = get_bound(self, &bounds, *a);
                            let bb = get_bound(self, &bounds, *b);
                            let neg_b = FBound {
                                lo: -bb.hi,
                                hi: -bb.lo,
                                no_nan: bb.no_nan,
                                no_neg_zero: bb.is_nonzero(),
                            };
                            if self.float_bits_k(*a) == Some(0x8000_0000) {
                                neg_b
                            } else {
                                add_bound(ba, neg_b)
                            }
                        }
                        Op::Bin(Bin::Mul, a, b) => {
                            mul_bound(get_bound(self, &bounds, *a), get_bound(self, &bounds, *b))
                        }
                        Op::Bin(Bin::SDiv, a, b) => {
                            let ba = get_bound(self, &bounds, *a);
                            let bb = get_bound(self, &bounds, *b);
                            if ba.is_finite() && bb.is_finite() && bb.is_nonzero() {
                                let corners = [
                                    f64::from(ba.lo) / f64::from(bb.lo),
                                    f64::from(ba.lo) / f64::from(bb.hi),
                                    f64::from(ba.hi) / f64::from(bb.lo),
                                    f64::from(ba.hi) / f64::from(bb.hi),
                                ];
                                let (lo, hi) = widen(
                                    corners.iter().copied().fold(f64::INFINITY, f64::min),
                                    corners.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                                    0.0,
                                );
                                if lo.is_finite() && hi.is_finite() {
                                    let no_neg_zero = lo >= f32::MIN_POSITIVE
                                        || hi <= -f32::MIN_POSITIVE
                                        || (!ba.can_be_neg() && bb.lo > 0.0);
                                    FBound { lo, hi, no_nan: true, no_neg_zero }
                                } else {
                                    FBound::UNKNOWN
                                }
                            } else {
                                FBound::UNKNOWN
                            }
                        }
                        Op::Select(cond, t, f) => {
                            if let Some((is_max, a, b)) = is_max_min_zero_fixup(self, *cond, *t, *f) {
                                let mut rb = get_bound(self, &bounds, *f);
                                let ba = get_bound(self, &bounds, a);
                                let bb = get_bound(self, &bounds, b);
                                rb.no_neg_zero = if is_max {
                                    rb.lo >= f32::MIN_POSITIVE
                                        || (ba.no_neg_zero && bb.no_neg_zero)
                                        || (ba.no_neg_zero && ba.lo >= 0.0)
                                        || (bb.no_neg_zero && bb.lo >= 0.0)
                                } else {
                                    rb.hi <= -f32::MIN_POSITIVE || (ba.no_neg_zero && bb.no_neg_zero)
                                };
                                rb
                            } else {
                                get_bound(self, &bounds, *t).join(get_bound(self, &bounds, *f))
                            }
                        }
                        Op::Call(f, args) => {
                            let name = self.funcs[*f as usize].name.as_str();
                            let op = args.first().and_then(|&v| self.int_k(v)).map(|k| k.1);
                            match (name, op) {
                                ("dx.op.unary.f32", Some(7)) => {
                                    FBound { lo: 0.0, hi: 1.0, no_nan: true, no_neg_zero: true }
                                }
                                ("dx.op.unary.f32", Some(6)) if args.len() == 2 => {
                                    let a = get_bound(self, &bounds, args[1]);
                                    if !a.no_nan {
                                        FBound {
                                            lo: f32::NEG_INFINITY,
                                            hi: f32::INFINITY,
                                            no_nan: false,
                                            no_neg_zero: true,
                                        }
                                    } else if a.lo >= 0.0 {
                                        FBound { no_neg_zero: true, ..a }
                                    } else if a.hi <= 0.0 {
                                        FBound { lo: -a.hi, hi: -a.lo, no_nan: true, no_neg_zero: true }
                                    } else {
                                        FBound {
                                            lo: 0.0,
                                            hi: (-a.lo).max(a.hi),
                                            no_nan: true,
                                            no_neg_zero: true,
                                        }
                                    }
                                }
                                ("dx.op.unary.f32", Some(12 | 13)) if args.len() == 2 => {
                                    if get_bound(self, &bounds, args[1]).is_finite() {
                                        FBound { lo: -1.0, hi: 1.0, no_nan: true, no_neg_zero: false }
                                    } else {
                                        FBound::UNKNOWN
                                    }
                                }
                                ("dx.op.unary.f32", Some(21)) if args.len() == 2 => {
                                    let a = get_bound(self, &bounds, args[1]);
                                    if a.is_finite() && a.hi <= 126.0 {
                                        let (lo, hi) = widen(f64::from(a.lo).exp2(), f64::from(a.hi).exp2(), 0.0);
                                        if lo.is_finite() && hi.is_finite() {
                                            FBound { lo, hi, no_nan: true, no_neg_zero: true }
                                        } else {
                                            FBound::UNKNOWN
                                        }
                                    } else {
                                        FBound::UNKNOWN
                                    }
                                }
                                ("dx.op.unary.f32", Some(22)) if args.len() == 2 => {
                                    if get_bound(self, &bounds, args[1]).is_finite() {
                                        FBound { lo: 0.0, hi: 1.0, no_nan: true, no_neg_zero: true }
                                    } else {
                                        FBound::UNKNOWN
                                    }
                                }
                                ("dx.op.unary.f32", Some(23)) if args.len() == 2 => {
                                    let a = get_bound(self, &bounds, args[1]);
                                    if a.is_finite() && a.lo >= f32::MIN_POSITIVE {
                                        let (lo, hi) = widen(f64::from(a.lo).log2(), f64::from(a.hi).log2(), APPROX / 16.0);
                                        FBound {
                                            lo,
                                            hi,
                                            no_nan: true,
                                            no_neg_zero: lo >= f32::MIN_POSITIVE
                                                || hi <= -f32::MIN_POSITIVE,
                                        }
                                    } else {
                                        FBound::UNKNOWN
                                    }
                                }
                                ("dx.op.unary.f32", Some(24)) if args.len() == 2 => {
                                    let a = get_bound(self, &bounds, args[1]);
                                    if a.is_finite() && a.lo >= 0.0 {
                                        let (lo, hi) =
                                            widen(f64::from(a.lo).sqrt(), f64::from(a.hi).sqrt(), 0.0);
                                        FBound {
                                            lo,
                                            hi,
                                            no_nan: true,
                                            no_neg_zero: a.no_neg_zero,
                                        }
                                    } else {
                                        FBound::UNKNOWN
                                    }
                                }
                                ("dx.op.unary.f32", Some(25)) if args.len() == 2 => {
                                    let a = get_bound(self, &bounds, args[1]);
                                    if a.is_finite() && a.lo >= f32::MIN_POSITIVE {
                                        let (lo, hi) = widen(1.0 / f64::from(a.hi).sqrt(), 1.0 / f64::from(a.lo).sqrt(), 0.0);
                                        if lo.is_finite() && hi.is_finite() {
                                            FBound { lo, hi, no_nan: true, no_neg_zero: true }
                                        } else {
                                            FBound::UNKNOWN
                                        }
                                    } else {
                                        FBound::UNKNOWN
                                    }
                                }
                                ("dx.op.unary.f32", Some(code @ 26..=29)) if args.len() == 2 => {
                                    let a = get_bound(self, &bounds, args[1]);
                                    if a.is_finite() {
                                        let (lo, hi) = (a.lo.floor(), a.hi.ceil());
                                        if lo.is_finite() && hi.is_finite() {
                                            let no_neg_zero = lo >= f32::MIN_POSITIVE
                                                || hi <= -f32::MIN_POSITIVE
                                                || (a.no_neg_zero && (code == 27 || a.lo >= 0.0));
                                            FBound { lo, hi, no_nan: true, no_neg_zero }
                                        } else {
                                            FBound::UNKNOWN
                                        }
                                    } else {
                                        FBound::UNKNOWN
                                    }
                                }
                                ("dx.op.binary.f32", Some(35)) if args.len() == 3 => {
                                    let a = get_bound(self, &bounds, args[1]);
                                    let b = get_bound(self, &bounds, args[2]);
                                    let no_nan = a.no_nan || b.no_nan;
                                    let lo = match (a.no_nan, b.no_nan) {
                                        (true, true) => a.lo.max(b.lo),
                                        (true, false) => a.lo,
                                        (false, true) => b.lo,
                                        (false, false) => f32::NEG_INFINITY,
                                    };
                                    let hi = a.hi.max(b.hi);
                                    let no_neg_zero = lo >= f32::MIN_POSITIVE
                                        || (a.no_neg_zero && b.no_neg_zero);
                                    FBound { lo, hi, no_nan, no_neg_zero }
                                }
                                ("dx.op.binary.f32", Some(36)) if args.len() == 3 => {
                                    let a = get_bound(self, &bounds, args[1]);
                                    let b = get_bound(self, &bounds, args[2]);
                                    let no_nan = a.no_nan || b.no_nan;
                                    let hi = match (a.no_nan, b.no_nan) {
                                        (true, true) => a.hi.min(b.hi),
                                        (true, false) => a.hi,
                                        (false, true) => b.hi,
                                        (false, false) => f32::INFINITY,
                                    };
                                    let lo = a.lo.min(b.lo);
                                    let no_neg_zero = hi <= -f32::MIN_POSITIVE
                                        || (a.no_neg_zero && b.no_neg_zero);
                                    FBound { lo, hi, no_nan, no_neg_zero }
                                }
                                ("dx.op.tertiary.f32", Some(46)) if args.len() == 4 => {
                                    let a = get_bound(self, &bounds, args[1]);
                                    let b = get_bound(self, &bounds, args[2]);
                                    let c = get_bound(self, &bounds, args[3]);
                                    add_bound(mul_bound(a, b), c)
                                }
                                _ => FBound::UNKNOWN,
                            }
                        }
                        _ => FBound::UNKNOWN,
                    };
                    bounds[i as usize] = bnd;
                }
                computed[i as usize] = true;
            }
        }

        // A product whose every use is a legacy guard `select(.. x == 0 ..,
        // +0, x * y)` that tests operand `x` sees `-0.0` and `+0.0` in `x`
        // alike: `oeq` holds for both and the guard gives `+0.0`. Which of a
        // `Mul`'s operands all its guards test (bit 0: the first, bit 1: the
        // second), for products used by nothing but guards.
        let guarded_on: Vec<u8> = {
            let is_zero = |m: &Self, v: V| m.float_bits_k(v).is_some_and(|k| k & 0x7FFF_FFFF == 0);
            let tested = |m: &Self, c: V| -> Option<V> {
                let V::Inst(ci) = c else { return None };
                match m.insts[ci as usize].op {
                    Op::Cmp(pred::OEQ, x, y) if is_zero(m, y) => Some(x),
                    Op::Cmp(pred::OEQ, x, y) if is_zero(m, x) => Some(y),
                    _ => None,
                }
            };
            let mut uses = vec![0u32; n_insts];
            let mut guard_uses = vec![0u32; n_insts];
            let mut on = vec![3u8; n_insts];
            for blk in &self.blocks {
                for &p in &blk.phis {
                    for_each_operand(&self.insts[p as usize].op, |v| {
                        if let V::Inst(s) = v {
                            uses[s as usize] += 1;
                        }
                    });
                }
                for &j in &blk.body {
                    let op = &self.insts[j as usize].op;
                    for_each_operand(op, |v| {
                        if let V::Inst(s) = v {
                            uses[s as usize] += 1;
                        }
                    });
                    if let Op::Select(cond, t, V::Inst(mi)) = *op
                        && self.float_bits_k(t) == Some(0)
                        && cond != V::Inst(mi)
                        && let Op::Bin(Bin::Mul, x, y) = self.insts[mi as usize].op
                        && is_float_ty(self, self.insts[mi as usize].ty)
                    {
                        let mut seen = Vec::with_capacity(2);
                        if let Some(z) = tested(self, cond) {
                            seen.push(z);
                        } else if let V::Inst(oi) = cond
                            && let Op::Bin(Bin::Or, c1, c2) = self.insts[oi as usize].op
                        {
                            seen.extend(tested(self, c1));
                            seen.extend(tested(self, c2));
                        }
                        let bits = u8::from(seen.contains(&x)) | (u8::from(seen.contains(&y)) << 1);
                        guard_uses[mi as usize] += 1;
                        on[mi as usize] &= bits;
                    }
                }
                if let Some(Term::CondBr(V::Inst(s), _, _)) = blk.term {
                    uses[s as usize] += 1;
                }
            }
            (0..n_insts)
                .map(|i| if uses[i] > 0 && uses[i] == guard_uses[i] { on[i] } else { 0 })
                .collect()
        };

        let mut has_use = vec![false; n_insts];
        let mut all_nan_zero_sink = vec![true; n_insts];
        let mut all_neg_zero_insensitive = vec![true; n_insts];
        for b in 0..self.blocks.len() {
            for &p in &self.blocks[b].phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(s) = v {
                        has_use[s as usize] = true;
                        all_nan_zero_sink[s as usize] = false;
                        all_neg_zero_insensitive[s as usize] = false;
                    }
                });
            }
            for &j in &self.blocks[b].body {
                let op = &self.insts[j as usize].op;
                let check_use = |target: u32| -> (bool, bool) {
                    match op {
                        Op::Cmp(p, _, _) if *p <= pred::TRUE => (false, true),
                        Op::Bin(Bin::Add, x, y) if is_float_ty(self, self.insts[j as usize].ty) => {
                            let other = if *x == V::Inst(target) {
                                Some(*y)
                            } else if *y == V::Inst(target) {
                                Some(*x)
                            } else {
                                None
                            };
                            let nz = other.is_some_and(|o| {
                                o != V::Inst(target) && get_bound(self, &bounds, o).no_neg_zero
                            });
                            (false, nz)
                        }
                        Op::Bin(Bin::Sub, x, y) if is_float_ty(self, self.insts[j as usize].ty) => {
                            let nz = if *x == V::Inst(target) && *y != V::Inst(target) {
                                get_bound(self, &bounds, *y).is_nonzero()
                            } else if *y == V::Inst(target) && *x != V::Inst(target) {
                                get_bound(self, &bounds, *x).no_neg_zero
                            } else {
                                false
                            };
                            (false, nz)
                        }
                        // A product guarded on this operand (`guarded_on`).
                        Op::Bin(Bin::Mul, x, y) if is_float_ty(self, self.insts[j as usize].ty) => {
                            let on = guarded_on[j as usize];
                            let t = V::Inst(target);
                            let nz = (*x == t || *y == t)
                                && (*x != t || on & 1 != 0)
                                && (*y != t || on & 2 != 0);
                            (false, nz)
                        }
                        // An integer conversion gives 0 for either zero.
                        Op::Cast(Cast::FpToUi | Cast::FpToSi, _) => (false, true),
                        Op::Call(f, args) => {
                            let name = self.funcs[*f as usize].name.as_str();
                            let code = args.first().and_then(|&v| self.int_k(v)).map(|k| k.1);
                            match (name, code) {
                                ("dx.op.unary.f32", Some(7)) if args.len() == 2 => {
                                    let m = args[1] == V::Inst(target);
                                    (m, m)
                                }
                                // |x|, cos x, 2^x and log2 x are the same for either zero.
                                ("dx.op.unary.f32", Some(6 | 12 | 21 | 23)) if args.len() == 2 => {
                                    (false, args[1] == V::Inst(target))
                                }
                                // min(x, k) with k a normal negative is k for either zero
                                // and for a NaN (the minimum skips it).
                                ("dx.op.binary.f32", Some(36)) if args.len() == 3 => {
                                    let other = if args[1] == V::Inst(target) {
                                        Some(args[2])
                                    } else if args[2] == V::Inst(target) {
                                        Some(args[1])
                                    } else {
                                        None
                                    };
                                    let neg = other.is_some_and(|o| {
                                        self.float_k(o)
                                            .is_some_and(|k| k.is_finite() && k <= -f32::MIN_POSITIVE)
                                    });
                                    (neg, neg)
                                }
                                ("dx.op.binary.f32", Some(35)) if args.len() == 3 => {
                                    let other = if args[1] == V::Inst(target) {
                                        Some(args[2])
                                    } else if args[2] == V::Inst(target) {
                                        Some(args[1])
                                    } else {
                                        None
                                    };
                                    let pos = other.is_some_and(|o| {
                                        self.float_lit_k(o)
                                            .is_some_and(|k| k.is_finite() && k >= f32::MIN_POSITIVE)
                                    });
                                    (pos, pos)
                                }
                                ("dx.op.tertiary.f32", Some(46)) if args.len() == 4 => {
                                    let t = V::Inst(target);
                                    let addend = args[3] == t
                                        && args[1] != t
                                        && args[2] != t
                                        && mul_bound(
                                            get_bound(self, &bounds, args[1]),
                                            get_bound(self, &bounds, args[2]),
                                        )
                                        .no_neg_zero;
                                    // A zero factor makes the product an exact zero (or
                                    // NaN with an infinite or NaN other factor, for
                                    // either zero); added to an addend that is never
                                    // -0, the sum is the addend (+0 for +0) whatever
                                    // the zero's sign, fused or not.
                                    let factor = (args[1] == t || args[2] == t)
                                        && args[3] != t
                                        && get_bound(self, &bounds, args[3]).no_neg_zero;
                                    (false, addend || factor)
                                }
                                _ => (false, false),
                            }
                        }
                        _ => (false, false),
                    }
                };
                for_each_operand(op, |v| {
                    if let V::Inst(s) = v {
                        has_use[s as usize] = true;
                        let (nan_sink, nz_insens) = check_use(s);
                        if !nan_sink {
                            all_nan_zero_sink[s as usize] = false;
                        }
                        if !nz_insens {
                            all_neg_zero_insensitive[s as usize] = false;
                        }
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(s), _, _)) = self.blocks[b].term {
                has_use[s as usize] = true;
                all_nan_zero_sink[s as usize] = false;
                all_neg_zero_insensitive[s as usize] = false;
            }
        }

        let is_zero_f32 = |m: &Self, v: V| -> bool {
            m.float_lit_k(v).is_some_and(|k| k == 0.0 && !k.is_nan())
        };
        let oeq_zero_of = |m: &Self, v: V| -> Option<V> {
            let V::Inst(ci) = v else { return None };
            let Op::Cmp(p, x, y) = m.insts[ci as usize].op else {
                return None;
            };
            if p != pred::OEQ {
                return None;
            }
            if is_zero_f32(m, y) {
                Some(x)
            } else if is_zero_f32(m, x) {
                Some(y)
            } else {
                None
            }
        };

        // Not ported from #1511: narrowing `select(a == 0 || b == 0, 0, a * b)`
        // to one compare where the other zero is harmless. NVIDIA's driver
        // (RTX 5070 Laptop, `finite_mul_matches_baseline_bit_for_bit_on_gpu`)
        // folds the one-compare form `a == 0 ? 0 : a * b` to `a * b`, as D3D's
        // non-`precise` rules let it: `0 * inf` then gives NaN where the
        // console gives 0. The two-compare form is left alone.
        const NARROW: bool = false;
        let mut repl: Vec<Option<V>> = vec![None; n_insts];
        let mut changed = false;

        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                let Op::Select(cond, t_v, f_v) = self.insts[i as usize].op else {
                    continue;
                };
                if zero_sign {
                    // [`SIGNED_ZERO`]: a max/min zero fix-up (`Lower::max_min`) that never
                    // fires (an operand is never zero, its bits never 0 or 0x80000000), that
                    // gives what the host's max/min gives when it fires (both operands
                    // never -0: two +0), or whose zero's sign no use sees.
                    if let Some((_, a, b)) = is_max_min_zero_fixup(self, cond, t_v, f_v) {
                        let (ba, bb) = (get_bound(self, &bounds, a), get_bound(self, &bounds, b));
                        let unseen = has_use[i as usize] && all_neg_zero_insensitive[i as usize];
                        if ba.is_nonzero() || bb.is_nonzero() || (ba.no_neg_zero && bb.no_neg_zero) || unseen {
                            repl[i as usize] = Some(f_v);
                            changed = true;
                        }
                    }
                    continue;
                }
                if !is_float_ty(self, self.insts[i as usize].ty)
                    || self.float_bits_k(t_v) != Some(0)
                {
                    continue;
                }
                let V::Inst(mi) = f_v else { continue };
                let Op::Bin(Bin::Mul, a, b_op) = self.insts[mi as usize].op else {
                    continue;
                };

                enum GuardKind {
                    Both(V, V),
                    SingleA,
                    SingleB,
                }
                let guard = if let Some(x) = oeq_zero_of(self, cond) {
                    if x == a {
                        Some(GuardKind::SingleA)
                    } else if x == b_op {
                        Some(GuardKind::SingleB)
                    } else {
                        None
                    }
                } else if let V::Inst(oi) = cond
                    && let Op::Bin(Bin::Or, c1, c2) = self.insts[oi as usize].op
                    && let (Some(x1), Some(x2)) = (oeq_zero_of(self, c1), oeq_zero_of(self, c2))
                {
                    if x1 == a && x2 == b_op {
                        Some(GuardKind::Both(c1, c2))
                    } else if x1 == b_op && x2 == a {
                        Some(GuardKind::Both(c2, c1))
                    } else {
                        None
                    }
                } else {
                    None
                };

                let Some(guard) = guard else { continue };

                let ba = get_bound(self, &bounds, a);
                let bb = get_bound(self, &bounds, b_op);

                let nz_ok = has_use[i as usize] && all_neg_zero_insensitive[i as usize];
                let a_zero_neg_zero = !nz_ok
                    && ((ba.can_be_pos_zero() && bb.can_be_neg())
                        || (ba.can_be_neg_zero() && bb.can_be_pos()));
                let b_zero_neg_zero = !nz_ok
                    && ((bb.can_be_pos_zero() && ba.can_be_neg())
                        || (bb.can_be_neg_zero() && ba.can_be_pos()));

                let a_zero_danger = !ba.is_nonzero() && (!bb.is_finite() || a_zero_neg_zero);
                let b_zero_danger = !bb.is_nonzero() && (!ba.is_finite() || b_zero_neg_zero);
                let sink_safe = has_use[i as usize] && all_nan_zero_sink[i as usize];

                let fully_safe = sink_safe
                    || (!a_zero_danger && !b_zero_danger)
                    || matches!(guard, GuardKind::SingleA) && !a_zero_danger
                    || matches!(guard, GuardKind::SingleB) && !b_zero_danger;

                if fully_safe {
                    repl[i as usize] = Some(f_v);
                    changed = true;
                } else if let (true, GuardKind::Both(cmp_a, cmp_b)) = (NARROW, guard) {
                    if !a_zero_danger {
                        self.insts[i as usize].op = Op::Select(cmp_b, t_v, f_v);
                        changed = true;
                    } else if !b_zero_danger {
                        self.insts[i as usize].op = Op::Select(cmp_a, t_v, f_v);
                        changed = true;
                    }
                }
            }
        }

        if changed && repl.iter().any(Option::is_some) {
            for b in 0..self.blocks.len() {
                for &p in &self.blocks[b].phis {
                    map_operands(&mut self.insts[p as usize].op, |v| resolve(&repl, v));
                }
                for &i in &self.blocks[b].body {
                    map_operands(&mut self.insts[i as usize].op, |v| resolve(&repl, v));
                }
                if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                    self.blocks[b].term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
                self.blocks[b]
                    .body
                    .retain(|&i| repl[i as usize].is_none());
            }
        }

        changed
    }

    /// [`COALESCE`]: merges contiguous provably non-wrapping intra-block scalar
    /// `rawBufferLoad.f32` calls (`mask = 1`, `align = 4`) on the same
    /// `(handle, base, shift)` into wide `mask = 3/7/15` loads.
    fn coalesce_raw_loads(&mut self) -> bool {
        #[derive(Clone, Copy)]
        struct RawLoadInfo {
            inst: u32,
            pos: usize,
            handle: V,
            raw_addr: V,
            shift: Option<V>,
            base: Option<V>,
            offset: u32,
            clamped: bool,
        }

        let effects = self.effects();
        let n_insts = self.insts.len();
        let mut bad_use = vec![false; n_insts];
        let mut extract0_users: FxHashMap<u32, Vec<u32>> = FxHashMap::default();

        for b in 0..self.blocks.len() {
            for &p in &self.blocks[b].phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(s) = v {
                        bad_use[s as usize] = true;
                    }
                });
            }
            for &j in &self.blocks[b].body {
                if let Op::Extract(V::Inst(src), 0) = self.insts[j as usize].op {
                    extract0_users.entry(src).or_default().push(j);
                } else {
                    for_each_operand(&self.insts[j as usize].op, |v| {
                        if let V::Inst(s) = v {
                            bad_use[s as usize] = true;
                        }
                    });
                }
            }
            if let Some(Term::CondBr(V::Inst(s), _, _)) = self.blocks[b].term {
                bad_use[s as usize] = true;
            }
        }

        let parse_load = |m: &Self, inst_idx: u32, pos: usize| -> Option<RawLoadInfo> {
            let Op::Call(f, ref args) = m.insts[inst_idx as usize].op else {
                return None;
            };
            if args.len() != 6
                || m.funcs[f as usize].name != "dx.op.rawBufferLoad.f32"
                || m.int_k(args[0]) != Some((32, 139))
                || m.int_k(args[4]) != Some((8, 1))
                || m.int_k(args[5]) != Some((32, 4))
            {
                return None;
            }
            let V::Const(uc) = args[3] else { return None };
            if !matches!(m.consts[uc as usize].1, Const::Undef) {
                return None;
            }
            let handle = args[1];
            let raw_addr = args[2];
            let mut cur = raw_addr;

            let mut clamped = false;
            if let V::Inst(u) = cur
                && let Op::Call(uf, ref uargs) = m.insts[u as usize].op
                && uargs.len() == 3
                && m.funcs[uf as usize].name == "dx.op.binary.i32"
                && m.int_k(uargs[0]) == Some((32, 40))
            {
                if m.int_k(uargs[2]) == Some((32, 0x7fff_ffc0)) {
                    cur = uargs[1];
                    clamped = true;
                } else if m.int_k(uargs[1]) == Some((32, 0x7fff_ffc0)) {
                    cur = uargs[2];
                    clamped = true;
                }
            }

            let mut shift: Option<V> = None;
            if let V::Inst(sel_i) = cur
                && let Op::Select(cond, t_v, f_v) = m.insts[sel_i as usize].op
                && let V::Inst(add_i) = f_v
                && let Op::Bin(Bin::Add, a1, a2) = m.insts[add_i as usize].op
                && let V::Inst(cmp_i) = cond
                && let Op::Cmp(p, c1, c2) = m.insts[cmp_i as usize].op
            {
                let cand = if a1 == t_v {
                    Some(a2)
                } else if a2 == t_v {
                    Some(a1)
                } else {
                    None
                };
                if let Some(sh) = cand
                    && ((p == pred::IULT && c1 == f_v && c2 == sh)
                        || (p == pred::IUGT && c1 == sh && c2 == f_v))
                {
                    cur = t_v;
                    shift = Some(sh);
                }
            }

            let mut base_v = cur;
            let mut offset: u32 = 0;
            for _ in 0..4 {
                if let Some((32, k)) = m.int_k(base_v) {
                    let Some(total) = offset.checked_add(k as u32) else {
                        return None;
                    };
                    return Some(RawLoadInfo {
                        inst: inst_idx,
                        pos,
                        handle,
                        raw_addr,
                        shift,
                        base: None,
                        offset: total,
                        clamped,
                    });
                }
                if let V::Inst(bi) = base_v
                    && let Op::Bin(Bin::Add, x, y) = m.insts[bi as usize].op
                {
                    if let Some((32, k)) = m.int_k(y)
                        && let Some(total) = offset.checked_add(k as u32)
                    {
                        offset = total;
                        base_v = x;
                        continue;
                    } else if let Some((32, k)) = m.int_k(x)
                        && let Some(total) = offset.checked_add(k as u32)
                    {
                        offset = total;
                        base_v = y;
                        continue;
                    }
                }
                break;
            }
            Some(RawLoadInfo {
                inst: inst_idx,
                pos,
                handle,
                raw_addr,
                shift,
                base: Some(base_v),
                offset,
                clamped,
            })
        };

        let mut any_changed = false;
        let mask_vals = [self.i8(1), self.i8(3), self.i8(7), self.i8(15)];

        for b in 0..self.blocks.len() {
            if self.blocks[b].body.len() < 2 {
                continue;
            }
            let body = self.blocks[b].body.clone();
            let mut pos_in_block: FxHashMap<u32, usize> = FxHashMap::default();
            for (pos, &inst_id) in body.iter().enumerate() {
                pos_in_block.insert(inst_id, pos);
            }

            let mut deleted: HashSet<u32> = HashSet::new();
            let mut placed_before: FxHashMap<u32, usize> = FxHashMap::default();
            let mut block_changed = false;

            let mut seg_start = 0usize;
            while seg_start < body.len() {
                let mut seg_end = seg_start;
                while seg_end < body.len()
                    && self.class(&effects, body[seg_end], false) != Effect::Writes
                {
                    seg_end += 1;
                }

                let mut groups: FxHashMap<(V, Option<V>, Option<V>), Vec<RawLoadInfo>> =
                    FxHashMap::default();
                for pos in seg_start..seg_end {
                    let inst_id = body[pos];
                    if bad_use[inst_id as usize] || !extract0_users.contains_key(&inst_id) {
                        continue;
                    }
                    if let Some(info) = parse_load(self, inst_id, pos) {
                        groups
                            .entry((info.handle, info.base, info.shift))
                            .or_default()
                            .push(info);
                    }
                }

                for ((_, base, shift), mut loads) in groups {
                    if loads.len() < 2 {
                        continue;
                    }
                    loads.sort_by_key(|l| (l.offset, l.pos));

                    let base_max: u64 = base.map_or(0, |bv| u64::from(self.max_u32_bound(bv, 4)));
                    let shift_max: u64 = shift.map_or(0, |sv| u64::from(self.max_u32_bound(sv, 4)));

                    let mut entries: Vec<(u32, RawLoadInfo, Vec<u32>)> = Vec::new();
                    for l in loads {
                        if let Some(last) = entries.last_mut()
                            && last.0 == l.offset
                            && last.1.clamped == l.clamped
                        {
                            last.2.push(l.inst);
                        } else {
                            entries.push((l.offset, l, Vec::new()));
                        }
                    }

                    let mut idx = 0usize;
                    while idx < entries.len() {
                        let start_off = entries[idx].0;
                        let mut end = idx + 1;
                        let mut any_clamped = entries[idx].1.clamped;
                        while end < entries.len() && (end - idx) < 4 {
                            let step = 4 * (end - idx) as u32;
                            let Some(expected) = start_off.checked_add(step) else {
                                break;
                            };
                            if entries[end].0 != expected {
                                break;
                            }
                            let clamped_here = any_clamped || entries[end].1.clamped;
                            let limit: u64 = if clamped_here {
                                0x7fff_ffc0
                            } else {
                                u64::from(u32::MAX)
                            };
                            if base_max + u64::from(expected) + shift_max > limit {
                                break;
                            }
                            any_clamped = clamped_here;
                            end += 1;
                        }
                        let run_len = end - idx;
                        if run_len < 2 {
                            idx += 1;
                            continue;
                        }

                        let mut min_pos = usize::MAX;
                        for e in &entries[idx..end] {
                            min_pos = min_pos.min(e.1.pos);
                            for &dup in &e.2 {
                                if let Some(&dp) = pos_in_block.get(&dup) {
                                    min_pos = min_pos.min(dp);
                                }
                            }
                        }

                        let lead = entries[idx].1;
                        let mut deps: Vec<u32> = Vec::new();
                        let mut can_hoist = true;
                        if lead.pos > min_pos {
                            let mut seen_dep: HashSet<u32> = HashSet::new();
                            let mut work = vec![lead.handle, lead.raw_addr];
                            while let Some(v) = work.pop() {
                                let V::Inst(op) = v else { continue };
                                let Some(&op_pos) = pos_in_block.get(&op) else {
                                    continue;
                                };
                                if op_pos < min_pos || !seen_dep.insert(op) {
                                    continue;
                                }
                                if self.class(&effects, op, false) != Effect::Pure
                                    || matches!(self.insts[op as usize].op, Op::Phi(_))
                                {
                                    can_hoist = false;
                                    break;
                                }
                                deps.push(op);
                                for_each_operand(&self.insts[op as usize].op, |child| {
                                    work.push(child);
                                });
                            }
                        }

                        if !can_hoist {
                            idx += 1;
                            continue;
                        }

                        if let Op::Call(_, ref mut args) = self.insts[lead.inst as usize].op {
                            args[4] = mask_vals[run_len - 1];
                        }
                        if lead.pos > min_pos {
                            for d in deps {
                                placed_before
                                    .entry(d)
                                    .and_modify(|m| *m = (*m).min(min_pos))
                                    .or_insert(min_pos);
                            }
                            placed_before
                                .entry(lead.inst)
                                .and_modify(|m| *m = (*m).min(min_pos))
                                .or_insert(min_pos);
                        }

                        for (ch, e) in entries[idx..end].iter().enumerate() {
                            if ch > 0 {
                                if let Some(users) = extract0_users.get(&e.1.inst) {
                                    for &u in users {
                                        self.insts[u as usize].op =
                                            Op::Extract(V::Inst(lead.inst), ch as u32);
                                    }
                                }
                                deleted.insert(e.1.inst);
                            }
                            for &dup in &e.2 {
                                if let Some(users) = extract0_users.get(&dup) {
                                    for &u in users {
                                        self.insts[u as usize].op =
                                            Op::Extract(V::Inst(lead.inst), ch as u32);
                                    }
                                }
                                deleted.insert(dup);
                            }
                        }

                        block_changed = true;
                        any_changed = true;
                        idx = end;
                    }
                }

                seg_start = seg_end + 1;
            }

            if block_changed {
                let mut buckets: FxHashMap<usize, Vec<(usize, u32)>> = FxHashMap::default();
                for (&inst_id, &target_pos) in &placed_before {
                    if !deleted.contains(&inst_id)
                        && let Some(&orig_pos) = pos_in_block.get(&inst_id)
                    {
                        buckets
                            .entry(target_pos)
                            .or_default()
                            .push((orig_pos, inst_id));
                    }
                }
                for list in buckets.values_mut() {
                    list.sort_by_key(|&(orig, _)| orig);
                }

                let mut new_body = Vec::with_capacity(body.len());
                for (pos, &inst_id) in body.iter().enumerate() {
                    if let Some(moved) = buckets.get(&pos) {
                        for &(_, mid) in moved {
                            new_body.push(mid);
                        }
                    }
                    if !deleted.contains(&inst_id) && !placed_before.contains_key(&inst_id) {
                        new_body.push(inst_id);
                    }
                }
                self.blocks[b].body = new_body;
            }
        }

        any_changed
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    #[derive(Debug, Clone, PartialEq, Eq, Hash)]
    enum RefKey {
        Bin(u8, V, V),
        Cast(u8, Ty, V),
        Cmp(u8, V, V),
        Select(V, V, V),
        Extract(V, u32),
        Call(u32, Vec<V>),
        Gep(Ty, V, Vec<V>),
        Load(V),
    }

    fn ref_key(insts: &[Inst], types: &[TypeDef], i: u32) -> Option<RefKey> {
        let inst = &insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && matches!(types[inst.ty.0 as usize], TypeDef::Int(_));
                let (a, b) = if commutes && b < a { (*b, *a) } else { (*a, *b) };
                RefKey::Bin(*op as u8, a, b)
            }
            Op::Cast(op, v) => RefKey::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => RefKey::Cmp(*p, *a, *b),
            Op::Select(c, t, f) => RefKey::Select(*c, *t, *f),
            Op::Extract(a, n) => RefKey::Extract(*a, *n),
            Op::Call(f, args) => RefKey::Call(*f, args.clone()),
            Op::Gep(ty, p, idx) => RefKey::Gep(*ty, *p, idx.clone()),
            Op::Load(p) => RefKey::Load(*p),
            _ => return None,
        })
    }

    #[test]
    fn inst_set_backward_shift_matches_hashmap_across_stress_ops() {
        let types = vec![TypeDef::Int(32), TypeDef::Float, TypeDef::Int(1)];
        let (i32t, f32t, i1t) = (Ty(0), Ty(1), Ty(2));

        // Build a diverse pool of instructions covering all 8 keyable Op variants
        // (including commutative int vs non-commutative float Bin, duplicate Calls/Geps)
        // plus unkeyable Phi/Store.
        let mut insts = Vec::new();
        let vals = [V::Const(0), V::Const(1), V::Const(2), V::Const(3), V::Const(4), V::Const(5)];
        for round in 0..3 {
            for &a in &vals {
                for &b in &vals {
                    // Commutative int Add (reversed on round 1 -> must collide!)
                    let (x, y) = if round == 1 { (b, a) } else { (a, b) };
                    insts.push(Inst { ty: i32t, op: Op::Bin(Bin::Add, x, y) });
                    // Non-commutative float Add (reversed -> must NOT collide when a != b!)
                    insts.push(Inst { ty: f32t, op: Op::Bin(Bin::Add, x, y) });
                    // Non-commutative int Sub
                    insts.push(Inst { ty: i32t, op: Op::Bin(Bin::Sub, x, y) });
                }
            }
            for k in 0..16u32 {
                insts.push(Inst { ty: f32t, op: Op::Cast(Cast::Bitcast, vals[(k % 6) as usize]) });
                insts.push(Inst { ty: i1t, op: Op::Cmp(pred::EQ, vals[(k % 6) as usize], vals[((k + 1) % 6) as usize]) });
                insts.push(Inst { ty: i32t, op: Op::Select(vals[0], vals[(k % 6) as usize], vals[((k + 2) % 6) as usize]) });
                insts.push(Inst { ty: i32t, op: Op::Extract(vals[(k % 6) as usize], k % 4) });
                insts.push(Inst { ty: i32t, op: Op::Call(k % 3, vec![vals[0], vals[(k % 6) as usize], vals[((k + 3) % 6) as usize]]) });
                insts.push(Inst { ty: i32t, op: Op::Gep(i32t, V::Global(0), vec![vals[0], vals[(k % 6) as usize]]) });
                insts.push(Inst { ty: i32t, op: Op::Load(vals[(k % 6) as usize]) });
            }
            insts.push(Inst { ty: i32t, op: Op::Phi(vec![(vals[0], 0)]) });
            insts.push(Inst { ty: i32t, op: Op::Store(vals[0], vals[1]) });
        }

        let mut set = InstSet::default();
        let mut ref_map: HashMap<RefKey, V> = HashMap::new();
        let mut active: Vec<(u64, u32, RefKey)> = Vec::new();
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for step in 0..2_000 {
            let action = next() % 10;
            if action == 0 && !active.is_empty() && step % 37 == 0 {
                set.clear();
                ref_map.clear();
                active.clear();
                assert_eq!(set.len, 0);
            } else if action < 4 && !active.is_empty() {
                // Remove from arbitrary position to exercise backward-shift across wrap boundaries.
                let pos = (next() as usize) % active.len();
                let (hash, idx, key) = active.swap_remove(pos);
                set.remove(hash, idx);
                let removed = ref_map.remove(&key);
                assert_eq!(removed, Some(V::Inst(idx)));
                assert_eq!(set.len, ref_map.len());
            } else {
                let idx = (next() as usize % insts.len()) as u32;
                let rk = ref_key(&insts, &types, idx);
                match (set.get_or_insert(&insts, &types, idx), rk) {
                    (Lookup::Unkeyable, None) => {}
                    (Lookup::Hit(got), Some(key)) => {
                        assert_eq!(ref_map.get(&key).copied(), Some(got));
                    }
                    (Lookup::Inserted(hash), Some(key)) => {
                        assert!(ref_map.insert(key.clone(), V::Inst(idx)).is_none());
                        active.push((hash, idx, key));
                    }
                    other => panic!("InstSet/HashMap divergence at step {step}: {other:?}"),
                }
                assert_eq!(set.len, ref_map.len());
            }
        }
        // Drain everything in reverse (LIFO dominator-tree pattern).
        while let Some((hash, idx, key)) = active.pop() {
            set.remove(hash, idx);
            assert_eq!(ref_map.remove(&key), Some(V::Inst(idx)));
        }
        assert_eq!(set.len, 0);
        assert!(ref_map.is_empty());
    }

    fn build_random_module(seed: u64) -> Module {
        let mut rng = seed ^ 0x517c_c1b7_2722_0a95;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let f32t = m.float();
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ptr_i8 = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);

        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        let _main = m.function("main", main_ty, None, true);

        let f_bind_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        m.ptr(f_bind_ty);
        let f_bind = m.function("dx.op.createHandleFromBinding", f_bind_ty, Some(Attr::ReadNone), false);

        let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(f_ann_ty);
        let f_ann = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);

        let f_load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(f_load_ty);
        let f_load = m.function("dx.op.rawBufferLoad.i32", f_load_ty, Some(Attr::ReadOnly), false);

        let f_store_ty = m.func_ty(void, vec![i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(f_store_ty);
        let f_store = m.function("dx.op.rawBufferStore.i32", f_store_ty, Some(Attr::NoUnwind), false);

        let f_bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(f_bin_ty);
        let f_bin = m.function("dx.op.binary.i32", f_bin_ty, Some(Attr::ReadNone), false);

        let f_wave_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(f_wave_ty);
        let f_wave = m.function("dx.op.waveReadLaneFirst.i32", f_wave_ty, Some(Attr::ReadOnly), false);

        // Unused function + unused constant table to exercise DEAD cleanup.
        let f_dead_ty = m.func_ty(i32t, vec![i32t]);
        m.ptr(f_dead_ty);
        let _f_dead = m.function("dx.op.unusedHelper", f_dead_ty, Some(Attr::ReadNone), false);
        let arr_ty = m.array(4, i32t);
        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c2 = m.i32(2);
        let c3 = m.i32(3);
        let tbl_init = m.aggregate(arr_ty, &[c0, c1, c2, c3]);
        let live_tbl = m.constant_global("live_tbl", tbl_init);
        let _dead_tbl = m.constant_global("dead_tbl", tbl_init);
        let lds = m.global("lds", arr_ty, 3);

        let b_entry = m.new_block();
        let b_then = m.new_block();
        let b_else = m.new_block();
        let b_join = m.new_block();
        let b_loop = m.new_block();
        let b_exit = m.new_block();

        let slot = m.i32(u32::from(SLOT_TABLES));
        let space = m.i32(ROOT_CBV_SPACE);
        let srv_cls = m.i8(0);
        let uav_cls = m.i8(1);
        let bind_srv = m.aggregate(bind_ty, &[slot, slot, space, srv_cls]);
        let bind_uav = m.aggregate(bind_ty, &[c1, c1, space, uav_cls]);
        let c11 = m.i32(11);
        let c16 = m.i32(16);
        let op_bind = m.i32(217);
        let op_ann = m.i32(216);
        let op_load = m.i32(139);
        let op_store = m.i32(140);
        let op_bin = m.i32(40);
        let op_wave = m.i32(118);
        let b_false = m.bool(false);
        let props = m.aggregate(props_ty, &[c11, c0]);
        let h_raw = m.call(b_entry, f_bind, vec![op_bind, bind_srv, slot, b_false]);
        let h_srv = m.call(b_entry, f_ann, vec![op_ann, h_raw, props]);
        let h_uav_raw = m.call(b_entry, f_bind, vec![op_bind, bind_uav, c1, b_false]);
        let h_uav = m.call(b_entry, f_ann, vec![op_ann, h_uav_raw, props]);

        let undef = m.undef(i32t);
        let mask15 = m.i8(15);
        let four = m.i32(4);
        let mut pool: Vec<V> = vec![c0, c1, c2, c3];

        // Entry: fixed loads, ALU, branch facts (And / Cmp).
        for k in 0..8 {
            let off = m.i32(((next() % 4) as u32) * 4);
            let r = m.call(b_entry, f_load, vec![op_load, h_srv, off, undef, mask15, four]);
            let v = m.extract(b_entry, r, (k % 4) as u32);
            pool.push(v);
        }
        let cmp_a = m.cmp(b_entry, pred::IULT, pool[4], pool[5]);
        let cmp_b = m.cmp(b_entry, pred::NE, pool[6], c0);
        let cond = m.bin(b_entry, Bin::And, cmp_a, cmp_b);
        m.terminate(b_entry, Term::CondBr(cond, b_then, b_else));

        // Both branches emit redundant ALU, opposite compares, selects, casts, GEPs, loads, waves.
        let mut branch_out = [c0; 2];
        for (bi, &blk) in [b_then, b_else].iter().enumerate() {
            let mut local = pool.clone();
            for _ in 0..24 {
                let a = local[next() as usize % local.len()];
                let b = local[next() as usize % local.len()];
                let v = match next() % 8 {
                    0 => m.bin(blk, Bin::Add, a, b),
                    1 => m.bin(blk, Bin::Xor, a, b),
                    2 => m.bin(blk, Bin::And, a, b),
                    3 => {
                        let f = m.cast(blk, Cast::Bitcast, a, f32t);
                        m.cast(blk, Cast::Bitcast, f, i32t)
                    }
                    4 => {
                        let c = m.cmp(blk, pred::IUGE, pool[4], pool[5]);
                        m.select(blk, c, a, b)
                    }
                    5 => {
                        let off = m.i32(((next() % 4) as u32) * 4);
                        let r = m.call(blk, f_load, vec![op_load, h_srv, off, undef, mask15, four]);
                        m.extract(blk, r, 0)
                    }
                    6 => m.call(blk, f_bin, vec![op_bin, a, b]),
                    _ => {
                        let p = m.element(blk, live_tbl, c1);
                        m.load(blk, p)
                    }
                };
                local.push(v);
            }
            let last_v = *local.last().unwrap();
            let w1 = m.call(blk, f_wave, vec![op_wave, last_v]);
            let w2 = m.call(blk, f_wave, vec![op_wave, last_v]);
            let sum = m.bin(blk, Bin::Add, w1, w2);
            if bi == 0 && seed.is_multiple_of(2) {
                let p = m.element(blk, lds, c0);
                m.store(blk, p, sum);
            }
            branch_out[bi] = sum;
            m.terminate(blk, Term::Br(b_join));
        }

        // Duplicate phis in join block -> REUSE deduplicates them.
        let p1 = m.phi(b_join, i32t);
        let p2 = m.phi(b_join, i32t);
        m.set_phi(p1, vec![(branch_out[0], b_then), (branch_out[1], b_else)]);
        m.set_phi(p2, vec![(branch_out[1], b_else), (branch_out[0], b_then)]);
        let joined = m.bin(b_join, Bin::Add, p1, p2);
        // Constant branch on some seeds to exercise prune().
        if seed.is_multiple_of(3) {
            let always = m.bool(true);
            m.terminate(b_join, Term::CondBr(always, b_loop, b_exit));
        } else {
            m.terminate(b_join, Term::Br(b_loop));
        }

        // Loop with induction phi + invariant table read.
        let l_phi = m.phi(b_loop, i32t);
        let inv_r = m.call(b_loop, f_load, vec![op_load, h_srv, c0, undef, mask15, four]);
        let inv_v = m.extract(b_loop, inv_r, 0);
        let l_next = m.bin(b_loop, Bin::Add, l_phi, inv_v);
        let l_cmp = m.cmp(b_loop, pred::IULT, l_next, c16);
        m.set_phi(l_phi, vec![(joined, b_join), (l_next, b_loop)]);
        m.terminate(b_loop, Term::CondBr(l_cmp, b_loop, b_exit));

        let exit_phi = m.phi(b_exit, i32t);
        if seed.is_multiple_of(3) {
            m.set_phi(exit_phi, vec![(joined, b_join), (l_next, b_loop)]);
        } else {
            m.set_phi(exit_phi, vec![(l_next, b_loop)]);
        }
        m.call(
            b_exit,
            f_store,
            vec![op_store, h_uav, c0, undef, exit_phi, exit_phi, exit_phi, exit_phi, mask15, four],
        );
        m.terminate(b_exit, Term::Ret);
        m
    }

    #[test]
    fn optimise_usage_and_write_are_deterministic_across_random_modules() {
        for seed in 0..50u64 {
            let mut m1 = build_random_module(seed);
            let mut m2 = build_random_module(seed);
            m1.optimise(ALL);
            m2.optimise(ALL);
            assert_eq!(m1.usage(), m2.usage());
            m1.single_latches();
            m2.single_latches();
            let b1 = m1.write();
            let b2 = m2.write();
            assert_eq!(b1, b2, "non-deterministic output on seed {seed}");
            assert!(b1.starts_with(b"BC\xC0\xDE"));
            // Unused helper function & unused constant table must be dropped.
            assert!(!m1.funcs.iter().any(|f| f.name == "dx.op.unusedHelper"));
            assert!(!m1.globals.iter().any(|g| g.name == "dead_tbl"));
        }
    }

    struct Kit {
        m: Module,
        b: usize,
        pure: V,
        reads: V,
        writes: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let pure = m.function("dx.op.binary.i32", fty, Some(Attr::ReadNone), false);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        Kit {
            m,
            b,
            pure,
            reads,
            writes,
        }
    }

    fn body(m: &Module, b: usize) -> usize {
        m.blocks[b].body.len()
    }

    fn written(m: &Module) -> usize {
        m.blocks.iter().map(|b| b.body.len() + b.phis.len()).sum()
    }

    fn home(m: &Module, v: V) -> Option<usize> {
        let V::Inst(i) = v else { return None };
        (0..m.blocks.len()).find(|&b| m.blocks[b].body.contains(&i))
    }

    fn stores(m: &Module, b: usize) -> Vec<Vec<V>> {
        m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(g, args) if m.funcs[*g as usize].name.contains("Store") => {
                    Some(args.clone())
                }
                _ => None,
            })
            .collect()
    }

    fn inst_id(v: V) -> u32 {
        match v {
            V::Inst(i) => i,
            _ => panic!("expected V::Inst, got {v:?}"),
        }
    }

    struct Diamond {
        k: Kit,
        x: V,
        y: V,
        then: usize,
        other: usize,
    }

    fn diamond() -> Diamond {
        let mut k = kit();
        let (one, two) = (k.m.i32(1), k.m.i32(2));
        let x = k.m.call(k.b, k.reads, vec![one, one]);
        let y = k.m.call(k.b, k.reads, vec![two, two]);
        let c = k.m.cmp(k.b, pred::IULT, x, y);
        let (then, other, join) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(c, then, other));
        k.m.terminate(then, Term::Br(join));
        k.m.terminate(other, Term::Br(join));
        k.m.terminate(join, Term::Ret);
        Diamond {
            k,
            x,
            y,
            then,
            other,
        }
    }

    fn counted(m: &mut Module, b: usize) -> (usize, usize, V) {
        let i32t = m.int(32);
        let (zero, one) = (m.i32(0), m.i32(1));
        let (head, exit) = (m.new_block(), m.new_block());
        m.terminate(b, Term::Br(head));
        let count = m.phi(head, i32t);
        let next = m.bin(head, Bin::Add, count, one);
        let eight = m.i32(8);
        let more = m.cmp(head, pred::IULT, next, eight);
        m.terminate(head, Term::CondBr(more, head, exit));
        m.set_phi(count, vec![(zero, b), (next, head)]);
        m.terminate(exit, Term::Ret);
        (head, exit, count)
    }

    #[test]
    fn licm_hoists_pure_invariants_splits_cond_entry_and_respects_traps() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let cfty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let inp = k.m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let cb = k.m.function("dx.op.cbufferLoadLegacy.i32", cfty, Some(Attr::ReadOnly), false);
        let wave = k.m.function("dx.op.waveReadLaneFirst.i32", fty, Some(Attr::NoUnwind), false);
        let (k0, k1, k3, k7, k59, km1) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(3),
            k.m.i32(7),
            k.m.i32(59),
            k.m.i32(u32::MAX),
        );
        let n = k.m.call(k.b, inp, vec![k0, k0]);
        let a = k.m.call(k.b, inp, vec![k1, k0]);
        let d = k.m.call(k.b, inp, vec![k1, k1]); // potentially 0!
        let enter = k.m.cmp(k.b, pred::IUGT, n, k0);
        let (head, exit) = (k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(enter, head, exit));

        let idx = k.m.phi(head, i32t);
        let acc = k.m.phi(head, i32t);
        let inv1 = k.m.bin(head, Bin::Mul, a, k3);
        let inv2 = k.m.bin(head, Bin::Add, inv1, k7);
        let inv_div_safe = k.m.bin(head, Bin::UDiv, inv2, k3);
        let inv_cb = k.m.call(head, cb, vec![k59, k0, k1]);
        let unsafe_udiv = k.m.bin(head, Bin::UDiv, a, d);
        let unsafe_sdiv_m1 = k.m.bin(head, Bin::SDiv, a, km1);
        let mem_read = k.m.call(head, k.reads, vec![k0, k1]);
        let lane_op = k.m.call(head, wave, vec![a, k1]);
        let t0 = k.m.bin(head, Bin::Add, acc, inv_div_safe);
        let t1 = k.m.bin(head, Bin::Add, t0, inv_cb);
        let t2 = k.m.bin(head, Bin::Add, t1, mem_read);
        let t3 = k.m.bin(head, Bin::Add, t2, lane_op);
        let t4 = k.m.bin(head, Bin::Xor, t3, unsafe_udiv);
        let next_acc = k.m.bin(head, Bin::Xor, t4, unsafe_sdiv_m1);
        let next_idx = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next_idx, n);
        k.m.terminate(head, Term::CondBr(more, head, exit));
        k.m.set_phi(idx, vec![(k0, k.b), (next_idx, head)]);
        k.m.set_phi(acc, vec![(k0, k.b), (next_acc, head)]);

        let final_acc = k.m.phi(exit, i32t);
        k.m.set_phi(final_acc, vec![(k0, k.b), (next_acc, head)]);
        k.m.call(exit, k.writes, vec![k0, final_acc]);
        k.m.terminate(exit, Term::Ret);

        let entry = k.b;
        k.m.optimise(LICM);
        let Some(Term::CondBr(_, ph, _)) = k.m.blocks[entry].term else {
            panic!("entry should stay CondBr");
        };
        assert_ne!(ph, head, "conditional entry must split a dedicated preheader");
        assert!(matches!(k.m.blocks[ph].term, Some(Term::Br(h)) if h == head));
        for v in [inv1, inv2, inv_div_safe, inv_cb] {
            assert!(k.m.blocks[ph].body.contains(&inst_id(v)), "{v:?} should hoist");
            assert!(!k.m.blocks[head].body.contains(&inst_id(v)));
        }
        for v in [unsafe_udiv, unsafe_sdiv_m1, mem_read, lane_op] {
            assert!(k.m.blocks[head].body.contains(&inst_id(v)), "{v:?} must stay");
            assert!(!k.m.blocks[ph].body.contains(&inst_id(v)));
        }
        for &p in &k.m.blocks[head].phis {
            let Op::Phi(inc) = &k.m.insts[p as usize].op else { panic!() };
            assert!(inc.iter().any(|&(_, from)| from == ph));
            assert!(!inc.iter().any(|&(_, from)| from == entry));
        }
        k.m.write();
    }

    #[test]
    fn licm_hoists_const_cbuffer_from_conditional_and_rejects_dynamic_row_or_discard() {
        // Part 1: conditional block hoists constant-row `cbufferLoadLegacy`, rejects dynamic row.
        {
            let mut k = kit();
            let (i32t, i1t) = (k.m.int(32), k.m.int(1));
            let hty = k.m.func_ty(i32t, vec![i32t, i32t, i1t, i1t]);
            let fty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let heap = k.m.function("dx.op.createHandleFromHeap", hty, Some(Attr::ReadNone), false);
            let cb = k.m.function("dx.op.cbufferLoadLegacy.i32", fty, Some(Attr::ReadOnly), false);
            let (k0, k1, k3, k4, k59, k218) =
                (k.m.i32(0), k.m.i32(1), k.m.i32(3), k.m.i32(4), k.m.i32(59), k.m.i32(218));
            let no = k.m.bool(false);
            let cond_val = k.m.call(k.b, k.reads, vec![k1, k0]);
            let dyn_row = k.m.call(k.b, k.reads, vec![k3, k0]);
            let handle = k.m.call(k.b, heap, vec![k218, k0, no, no]);
            let (head, guarded, latch, exit) =
                (k.m.new_block(), k.m.new_block(), k.m.new_block(), k.m.new_block());
            k.m.terminate(k.b, Term::Br(head));
            let idx = k.m.phi(head, i32t);
            let has = k.m.cmp(head, pred::NE, cond_val, k0);
            k.m.terminate(head, Term::CondBr(has, guarded, latch));
            let const_row = k.m.call(guarded, cb, vec![k59, handle, k3]);
            let inv_dyn_row = k.m.call(guarded, cb, vec![k59, handle, dyn_row]);
            let loop_row = k.m.call(guarded, cb, vec![k59, handle, idx]);
            let s0 = k.m.bin(guarded, Bin::Add, const_row, inv_dyn_row);
            let s1 = k.m.bin(guarded, Bin::Add, s0, loop_row);
            k.m.call(guarded, k.writes, vec![idx, s1]);
            k.m.terminate(guarded, Term::Br(latch));
            let next = k.m.bin(latch, Bin::Add, idx, k1);
            let more = k.m.cmp(latch, pred::IULT, next, k4);
            k.m.terminate(latch, Term::CondBr(more, head, exit));
            k.m.set_phi(idx, vec![(k0, k.b), (next, latch)]);
            k.m.terminate(exit, Term::Ret);

            k.m.optimise(LICM);
            assert!(licm_cbuf() >= 1);
            assert!(!k.m.blocks[guarded].body.contains(&inst_id(const_row)));
            assert!(k.m.blocks[k.b].body.contains(&inst_id(const_row)));
            assert!(k.m.blocks[guarded].body.contains(&inst_id(inv_dyn_row)));
            assert!(k.m.blocks[guarded].body.contains(&inst_id(loop_row)));
            k.m.write();
        }

        // Part 2: `dx.op.discard` drops guaranteed status for subsequent cbuffer and dynamic loads.
        {
            let mut k = kit();
            let (i32t, i1t, void) = (k.m.int(32), k.m.int(1), k.m.void());
            let dty = k.m.func_ty(void, vec![i32t, i1t]);
            let fty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
            k.m.ptr(dty);
            let discard = k.m.function("dx.op.discard", dty, Some(Attr::NoUnwind), false);
            let cb = k.m.function("dx.op.cbufferLoadLegacy.i32", fty, Some(Attr::ReadOnly), false);
            let arr4 = k.m.array(4, i32t);
            let c_init = k.m.undef(arr4);
            let cg = k.m.constant_global("tbl_d", c_init);
            let (k0, k1, k4, k59, k82) =
                (k.m.i32(0), k.m.i32(1), k.m.i32(4), k.m.i32(59), k.m.i32(82));
            let dyn_idx = k.m.call(k.b, k.reads, vec![k0, k0]);
            let bad = k.m.cmp(k.b, pred::IUGE, dyn_idx, k4);
            let ptr_dyn = k.m.element(k.b, cg, dyn_idx);

            let (head, b1, exit) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
            k.m.terminate(k.b, Term::Br(head));
            let iter = k.m.phi(head, i32t);
            let cb_before = k.m.call(head, cb, vec![k59, k0, dyn_idx]);
            k.m.call(head, discard, vec![k82, bad]);
            let cb_after = k.m.call(head, cb, vec![k59, k0, dyn_idx]);
            let load_after = k.m.load(head, ptr_dyn);
            k.m.terminate(head, Term::Br(b1));

            let cb_in_b1 = k.m.call(b1, cb, vec![k59, k0, dyn_idx]);
            let s0 = k.m.bin(b1, Bin::Add, cb_before, cb_after);
            let s1 = k.m.bin(b1, Bin::Add, s0, load_after);
            let s2 = k.m.bin(b1, Bin::Add, s1, cb_in_b1);
            k.m.call(b1, k.writes, vec![iter, s2]);
            let next = k.m.bin(b1, Bin::Add, iter, k1);
            let more = k.m.cmp(b1, pred::IULT, next, k4);
            k.m.terminate(b1, Term::CondBr(more, head, exit));
            k.m.set_phi(iter, vec![(k0, k.b), (next, b1)]);
            k.m.terminate(exit, Term::Ret);

            k.m.optimise(LICM);
            assert!(k.m.blocks[k.b].body.contains(&inst_id(cb_before)));
            assert!(k.m.blocks[head].body.contains(&inst_id(cb_after)));
            assert!(k.m.blocks[head].body.contains(&inst_id(load_after)));
            assert!(k.m.blocks[b1].body.contains(&inst_id(cb_in_b1)));
            k.m.write();
        }
    }

    #[test]
    #[ignore = "release microbenchmark"]
    fn benchmark_bitcode_opt_and_write() {
        use std::hint::black_box;
        use std::time::Instant;

        // 1) Print combined digest of 50 seeded modules (for cross-branch bit-exact checks).
        let mut digest = blake3::Hasher::new();
        for seed in 0..50u64 {
            let mut m = build_random_module(seed);
            m.optimise(ALL);
            let u = m.usage();
            m.single_latches();
            let bytes = m.write();
            digest.update(&[
                u8::from(u.wave_ops),
                u8::from(u.int64),
                u8::from(u.typed_uav_loads),
                u8::from(u.heap_views),
                u8::from(u.heap_samplers),
                u8::from(u.atomic64),
            ]);
            digest.update(&(bytes.len() as u64).to_le_bytes());
            digest.update(&bytes);
        }
        println!("50-module blake3={}", digest.finalize().to_hex());

        // 2) Benchmark building + optimising + writing 2,000 complex modules.
        let t0 = Instant::now();
        let mut total_bytes = 0usize;
        for seed in 0..2_000u64 {
            let mut m = build_random_module(seed);
            m.optimise(ALL);
            let _ = black_box(m.usage());
            m.single_latches();
            total_bytes += black_box(m.write()).len();
        }
        let elapsed_mod = t0.elapsed();

        // 3) Benchmark large single-shader lowering + opt + write (200 shaders × 400 loop steps).
        let mut big_digest = blake3::Hasher::new();
        let t1 = Instant::now();
        let mut big_bytes = 0usize;
        for k in 0..200u32 {
            let mut s = crate::emit::shader::Shader::new(false);
            s.threads = Some([64, 1, 1]);
            let b = s.entry;
            let h_srv = s.root_srv_handle(0);
            let h_uav = s.root_uav_handle(1);
            let undef = s.m.undef(s.t.i32);
            let mask = s.m.i8(15);
            let four = s.m.i32(4);
            let mut acc = s.m.i32(k);
            for step in 0..400u32 {
                let off = s.m.i32((step % 32) * 4);
                let r = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, s.t.res_ret, 139, &[h_srv, off, undef, mask, four]);
                let v0 = s.m.extract(b, r, 0);
                let v1 = s.m.extract(b, r, 1);
                let m0 = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[v0, v1]);
                let m1 = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[v0, v1]);
                let sum = s.m.bin(b, Bin::Add, m0, m1);
                acc = s.m.bin(b, Bin::Xor, acc, sum);
            }
            let out_off = s.m.i32(0);
            s.op(b, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[h_uav, out_off, undef, acc, acc, acc, acc, mask, four]);
            s.m.terminate(b, Term::Ret);
            let dxil = black_box(s.finish());
            if k < 4 {
                big_digest.update(&dxil);
            }
            big_bytes += dxil.len();
        }
        let elapsed_big = t1.elapsed();
        println!("large-shader blake3={}", big_digest.finalize().to_hex());

        println!(
            "2000 complex modules (build+opt+usage+write): {:.2}ms ({total_bytes} bytes)",
            elapsed_mod.as_secs_f64() * 1e3
        );
        println!(
            "200 large shaders (Shader::op+opt+write+md5): {:.2}ms ({big_bytes} bytes)",
            elapsed_big.as_secs_f64() * 1e3
        );
    }

    #[test]
    fn licm_respects_loop_writes_and_readonly_handles() {
        let build = |ro: bool, with_uav_store: bool| {
            let mut k = kit();
            let (i32t, i1t) = (k.m.int(32), k.m.int(1));
            let bty = k.m.func_ty(i32t, vec![i32t, i32t, i1t]);
            let aty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let lds_arr = k.m.array(4, i32t);
            let props_ty = k.m.named_struct("dx.types.ResProps", vec![i32t, i32t]);
            let bind_ty = k.m.named_struct("dx.types.ResBind", vec![i32t; 4]);
            let bty_bind = k.m.func_ty(i32t, vec![i32t, bind_ty, i32t, i1t]);
            let _ = bty;
            let mk = k.m.function("dx.op.createHandleFromBinding", bty_bind, Some(Attr::ReadNone), false);
            let ann = k.m.function("dx.op.annotateHandle", aty, Some(Attr::ReadNone), false);
            let lds = k.m.global("lds_ro", lds_arr, 3);
            let (k0, k1, k4, k216, k217) =
                (k.m.i32(0), k.m.i32(1), k.m.i32(4), k.m.i32(216), k.m.i32(217));
            let no = k.m.bool(false);
            let class_srv = k.m.i32(0);
            let bind = k.m.aggregate(bind_ty, &[k0, k0, k0, class_srv]);
            let kind = k.m.i32(if ro { 11 } else { 0x100B }); // RawBuffer SRV vs UAV
            let props = k.m.aggregate(props_ty, &[kind, k0]);
            let h = k.m.call(k.b, mk, vec![k217, bind, k0, no]);
            let ah = k.m.call(k.b, ann, vec![k216, h, props]);
            let (head, exit) = (k.m.new_block(), k.m.new_block());
            k.m.terminate(k.b, Term::Br(head));
            let iter = k.m.phi(head, i32t);
            let buf_ld = k.m.call(head, k.reads, vec![k1, ah]);
            if with_uav_store {
                k.m.call(head, k.writes, vec![k0, buf_ld]);
            }
            let p0 = k.m.element(head, lds, k0);
            let _lds_use = k.m.load(head, p0);
            let next = k.m.bin(head, Bin::Add, iter, k1);
            let more = k.m.cmp(head, pred::IULT, next, k4);
            k.m.terminate(head, Term::CondBr(more, head, exit));
            k.m.set_phi(iter, vec![(k0, k.b), (next, head)]);
            k.m.call(exit, k.writes, vec![k0, buf_ld]);
            k.m.terminate(exit, Term::Ret);
            let entry = k.b;
            k.m.optimise(LICM);
            (k.m, entry, head, buf_ld)
        };

        // RO SRV handle in a write-free loop hoists.
        let (m, entry, head, buf_ld) = build(true, false);
        assert!(m.blocks[entry].body.contains(&inst_id(buf_ld)));
        assert!(!m.blocks[head].body.contains(&inst_id(buf_ld)));
        m.write();

        // RW/UAV handle OR loop containing writes must stay inside the loop.
        for (ro, has_write) in [(false, false), (true, true)] {
            let (m, entry, head, buf_ld) = build(ro, has_write);
            assert!(m.blocks[head].body.contains(&inst_id(buf_ld)));
            assert!(!m.blocks[entry].body.contains(&inst_id(buf_ld)));
            m.write();
        }
    }

    #[test]
    fn barriers_drop_adjacent_and_rar_lds_barriers_while_preserving_waw_war_and_side_effects() {
        let trace_ops = |m: &Module, b: usize| -> String {
            m.blocks[b]
                .body
                .iter()
                .filter_map(|&id| match &m.insts[id as usize].op {
                    Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.barrier" => Some('B'),
                    Op::Load(_) => Some('R'),
                    Op::Store(..) => Some('W'),
                    Op::AtomicRmw(..) | Op::CmpXchg(..) => Some('A'),
                    _ => None,
                })
                .collect()
        };

        // 1) Adjacent covering barrier collapse + WAW/WAR separation.
        {
            let mut k = kit();
            let (i32t, void) = (k.m.int(32), k.m.void());
            let bty = k.m.func_ty(void, vec![i32t, i32t]);
            k.m.ptr(bty);
            let barrier = k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
            let (op80, m9, m1, z) = (k.m.i32(80), k.m.i32(9), k.m.i32(1), k.m.i32(0));
            k.m.call(k.b, barrier, vec![op80, m1]);
            k.m.call(k.b, barrier, vec![op80, m9]);
            k.m.call(k.b, barrier, vec![op80, m9]);
            k.m.call(k.b, k.writes, vec![z, z]);
            k.m.call(k.b, barrier, vec![op80, m9]);
            k.m.terminate(k.b, Term::Ret);
            k.m.optimise(BARRIERS);
            let modes: Vec<u32> = k.m.blocks[k.b]
                .body
                .iter()
                .filter_map(|&idx| k.m.barrier_mode(idx))
                .collect();
            assert_eq!(modes, vec![9, 9]);
            k.m.write();
        }

        // 2) RAR LDS barrier coalescing: `BWBRBRBWBR` -> `BWBRRBWBR`, and Ret tail `BWBRBR` -> `BWBRR`.
        for passes in [BARRIERS, ALL_MODULE] {
            let mut k = kit();
            let (i32t, void) = (k.m.int(32), k.m.void());
            let bty = k.m.func_ty(void, vec![i32t, i32t]);
            k.m.ptr(bty);
            let barrier = k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
            let arr = k.m.array(8, i32t);
            let lds = k.m.global("lds", arr, 3);
            let (k0, k1, k9, k80) = (k.m.i32(0), k.m.i32(1), k.m.i32(9), k.m.i32(80));
            let v0 = k.m.call(k.b, k.reads, vec![k0, k1]);
            let p0 = k.m.element(k.b, lds, k0);
            let p1 = k.m.element(k.b, lds, k1);

            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.store(k.b, p0, v0);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r1 = k.m.load(k.b, p1);
            let pure_v = k.m.call(k.b, k.pure, vec![r1, k1]);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r2 = k.m.load(k.b, p0);
            let next_v = k.m.bin(k.b, Bin::Add, pure_v, k1);
            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.store(k.b, p0, next_v);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r3 = k.m.load(k.b, p1);
            k.m.call(k.b, k.writes, vec![r1, r2]);
            k.m.call(k.b, k.writes, vec![r3, k0]);
            k.m.terminate(k.b, Term::Ret);

            k.m.optimise(passes);
            assert_eq!(trace_ops(&k.m, k.b), "BWBRRBWBR");
            k.m.write();
        }

        // 2b) RAR tail before `Ret` across non-atomic UAV store (`BWBRBR` -> `BWBRR`).
        {
            let mut k = kit();
            let (i32t, void) = (k.m.int(32), k.m.void());
            let bty = k.m.func_ty(void, vec![i32t, i32t]);
            k.m.ptr(bty);
            let barrier = k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
            let arr = k.m.array(4, i32t);
            let lds = k.m.global("lds_tail", arr, 3);
            let (k0, k1, k9, k80) = (k.m.i32(0), k.m.i32(1), k.m.i32(9), k.m.i32(80));
            let v0 = k.m.call(k.b, k.reads, vec![k0, k1]);
            let p0 = k.m.element(k.b, lds, k0);
            let p1 = k.m.element(k.b, lds, k1);
            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.store(k.b, p0, v0);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r1 = k.m.load(k.b, p0);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r2 = k.m.load(k.b, p1);
            k.m.call(k.b, k.writes, vec![r1, r2]);
            k.m.terminate(k.b, Term::Ret);
            k.m.optimise(BARRIERS);
            assert_eq!(trace_ops(&k.m, k.b), "BWBRR");
            k.m.write();
        }

        // 3) Negative: `BWBRBWBR` and intervening atomics/reads/wave ops keep all 4 barriers.
        {
            let mut k = kit();
            let (i32t, void) = (k.m.int(32), k.m.void());
            let bty = k.m.func_ty(void, vec![i32t, i32t]);
            k.m.ptr(bty);
            let barrier = k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
            let arr = k.m.array(4, i32t);
            let lds = k.m.global("lds", arr, 3);
            let (k0, k1, k9, k80) = (k.m.i32(0), k.m.i32(1), k.m.i32(9), k.m.i32(80));
            let v0 = k.m.call(k.b, k.reads, vec![k0, k1]);
            let p0 = k.m.element(k.b, lds, k0);
            let p1 = k.m.element(k.b, lds, k1);

            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.store(k.b, p0, v0);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r1 = k.m.load(k.b, p1);
            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.store(k.b, p0, r1);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r2 = k.m.load(k.b, p1);
            k.m.call(k.b, k.writes, vec![r1, r2]);
            k.m.terminate(k.b, Term::Ret);
            k.m.optimise(ALL_MODULE);
            assert_eq!(trace_ops(&k.m, k.b), "BWBRBWBR");
            k.m.write();
        }
    }

    #[test]
    fn hoist_handles_moves_loop_and_sibling_handles_and_respects_traps_and_single_branch() {
        // 1) Sibling diamond handles with constant-row `cbufferLoadLegacy` hoist & deduplicate,
        //    while non-uniform handle and trapping `UDiv`/dynamic-row `cbufferLoadLegacy` stay.
        {
            let Diamond {
                k:
                    Kit {
                        mut m,
                        b: entry,
                        writes,
                        ..
                    },
                x,
                y,
                then,
                other,
            } = diamond();
            let (i32t, i1t) = (m.int(32), m.int(1));
            let cfty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let cb = m.function("dx.op.cbufferLoadLegacy.i32", cfty, Some(Attr::ReadOnly), false);
            let bty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let bin = m.function("dx.op.binary.i32", bty, Some(Attr::ReadNone), false);
            let hfty = m.func_ty(i32t, vec![i32t, i32t, i1t, i1t]);
            let heap = m.function("dx.op.createHandleFromHeap", hfty, Some(Attr::ReadNone), false);
            let afty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let ann = m.function("dx.op.annotateHandle", afty, Some(Attr::ReadNone), false);
            let (op_heap, op_ann, op_cb, op_umin) = (m.i32(218), m.i32(216), m.i32(59), m.i32(40));
            let (zero, slot, off, limit, props) =
                (m.i32(0), m.i32(0), m.i32(4), m.i32(63), m.i32(1));
            let (no, yes) = (m.bool(false), m.bool(true));

            let r1 = m.call(then, cb, vec![op_cb, slot, zero]);
            let add1 = m.bin(then, Bin::Add, r1, off);
            let idx1 = m.call(then, bin, vec![op_umin, add1, limit]);
            let h1 = m.call(then, heap, vec![op_heap, idx1, no, no]);
            let a1 = m.call(then, ann, vec![op_ann, h1, props]);
            m.call(then, writes, vec![a1, off]);

            let r2 = m.call(other, cb, vec![op_cb, slot, zero]);
            let add2 = m.bin(other, Bin::Add, r2, off);
            let idx2 = m.call(other, bin, vec![op_umin, add2, limit]);
            let h2 = m.call(other, heap, vec![op_heap, idx2, no, no]);
            let a2 = m.call(other, ann, vec![op_ann, h2, props]);
            m.call(other, writes, vec![a2, off]);

            let h_nu = m.call(then, heap, vec![op_heap, idx1, no, yes]);
            m.call(then, writes, vec![h_nu, off]);
            let dyn_r1 = m.call(then, cb, vec![op_cb, slot, x]);
            let h_dr1 = m.call(then, heap, vec![op_heap, dyn_r1, no, no]);
            m.call(then, writes, vec![h_dr1, off]);
            let q1 = m.bin(then, Bin::UDiv, x, y);
            let h_div1 = m.call(then, heap, vec![op_heap, q1, no, no]);
            m.call(then, writes, vec![h_div1, off]);

            let dyn_r2 = m.call(other, cb, vec![op_cb, slot, x]);
            let h_dr2 = m.call(other, heap, vec![op_heap, dyn_r2, no, no]);
            m.call(other, writes, vec![h_dr2, off]);
            let q2 = m.bin(other, Bin::UDiv, x, y);
            let h_div2 = m.call(other, heap, vec![op_heap, q2, no, no]);
            m.call(other, writes, vec![h_div2, off]);

            let before = written(&m);
            m.optimise(HOIST | REUSE | DEAD);
            let shared = stores(&m, then)[0][0];
            assert_eq!(shared, stores(&m, other)[0][0]);
            assert_eq!(home(&m, shared), Some(entry));
            assert_eq!(home(&m, h_nu), Some(then));
            assert_eq!(home(&m, dyn_r1), Some(then));
            assert_eq!(home(&m, h_dr1), Some(then));
            assert_eq!(home(&m, dyn_r2), Some(other));
            assert_eq!(home(&m, h_dr2), Some(other));
            assert_eq!(home(&m, q1), Some(then));
            assert_eq!(home(&m, h_div1), Some(then));
            assert_eq!(home(&m, q2), Some(other));
            assert_eq!(home(&m, h_div2), Some(other));
            assert_eq!(written(&m), before - 5);
            m.write();
        }

        // 2) Loop-invariant handle chain hoists to entry preheader.
        {
            let mut k = kit();
            let (head, _exit, _count) = counted(&mut k.m, k.b);
            let (i32t, i1t) = (k.m.int(32), k.m.int(1));
            let cfty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let cb = k.m.function("dx.op.cbufferLoadLegacy.i32", cfty, Some(Attr::ReadOnly), false);
            let hfty = k.m.func_ty(i32t, vec![i32t, i32t, i1t, i1t]);
            let heap = k.m.function("dx.op.createHandleFromHeap", hfty, Some(Attr::ReadNone), false);
            let afty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let ann = k.m.function("dx.op.annotateHandle", afty, Some(Attr::ReadNone), false);
            let (op_heap, op_ann, op_cb, slot, props, off) =
                (k.m.i32(218), k.m.i32(216), k.m.i32(59), k.m.i32(0), k.m.i32(1), k.m.i32(4));
            let no = k.m.bool(false);

            let cb_idx = k.m.call(head, cb, vec![op_cb, slot, off]);
            let idx = k.m.bin(head, Bin::Add, cb_idx, off);
            let h = k.m.call(head, heap, vec![op_heap, idx, no, no]);
            let a = k.m.call(head, ann, vec![op_ann, h, props]);
            k.m.call(head, k.writes, vec![a, off]);

            k.m.optimise(HOIST);
            assert_eq!(home(&k.m, cb_idx), Some(k.b));
            assert_eq!(home(&k.m, idx), Some(k.b));
            assert_eq!(home(&k.m, h), Some(k.b));
            assert_eq!(home(&k.m, a), Some(k.b));
            assert_eq!(body(&k.m, head), 3);
            k.m.write();
        }

        // 3) Single non-loop branch handle stays put.
        {
            let Diamond {
                k: Kit { mut m, writes, .. },
                then,
                ..
            } = diamond();
            let (i32t, i1t) = (m.int(32), m.int(1));
            let cfty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let cb = m.function("dx.op.cbufferLoadLegacy.i32", cfty, Some(Attr::ReadOnly), false);
            let hfty = m.func_ty(i32t, vec![i32t, i32t, i1t, i1t]);
            let heap = m.function("dx.op.createHandleFromHeap", hfty, Some(Attr::ReadNone), false);
            let afty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let ann = m.function("dx.op.annotateHandle", afty, Some(Attr::ReadNone), false);
            let (op_heap, op_ann, op_cb, slot, props, off) =
                (m.i32(218), m.i32(216), m.i32(59), m.i32(0), m.i32(1), m.i32(4));
            let no = m.bool(false);
            let r = m.call(then, cb, vec![op_cb, slot, off]);
            let h = m.call(then, heap, vec![op_heap, r, no, no]);
            let a = m.call(then, ann, vec![op_ann, h, props]);
            m.call(then, writes, vec![a, off]);

            m.optimise(HOIST | REUSE | DEAD);
            assert_eq!(home(&m, r), Some(then));
            assert_eq!(home(&m, h), Some(then));
            assert_eq!(home(&m, a), Some(then));
            m.write();
        }
    }

    #[test]
    fn deep_const_global_load_classification_is_gated_by_opt_in() {
        let build = || {
            let mut k = kit();
            let i32t = k.m.int(32);
            let (k0, k1, k10, k20, k30, k40) = (
                k.m.i32(0),
                k.m.i32(1),
                k.m.i32(10),
                k.m.i32(20),
                k.m.i32(30),
                k.m.i32(40),
            );
            let row_ty = k.m.array(2, i32t);
            let mat_ty = k.m.array(2, row_ty);
            let r0 = k.m.aggregate(row_ty, &[k10, k20]);
            let r1 = k.m.aggregate(row_ty, &[k30, k40]);
            let mat_init = k.m.aggregate(mat_ty, &[r0, r1]);
            let mat = k.m.constant_global("const_mat", mat_init);
            let vec_tbl = k.m.constant_global("const_vec", r0);

            let entry = k.b;
            let next_blk = k.m.new_block();
            let dyn_i = k.m.call(entry, k.reads, vec![k0, k0]);
            let dyn_j = k.m.call(entry, k.reads, vec![k1, k1]);

            let p_1hop = k.m.element(entry, vec_tbl, dyn_i);
            let ld_1hop = k.m.load(entry, p_1hop);

            let row_p1 = k.m.element(entry, mat, dyn_i);
            let elem_p1 = k.m.element(entry, row_p1, dyn_j);
            let ld_2hop_first = k.m.load(entry, elem_p1);
            k.m.call(entry, k.writes, vec![ld_1hop, ld_2hop_first]);
            k.m.terminate(entry, Term::Br(next_blk));

            let row_p2 = k.m.element(next_blk, mat, dyn_i);
            let elem_p2 = k.m.element(next_blk, row_p2, dyn_j);
            let ld_2hop_second = k.m.load(next_blk, elem_p2);
            k.m.call(next_blk, k.writes, vec![k1, ld_2hop_second]);
            k.m.terminate(next_blk, Term::Ret);

            (k.m, entry, next_blk, ld_1hop, ld_2hop_first, ld_2hop_second)
        };

        let (m, _, _, ld_1hop, ld_2hop_first, _) = build();
        let effects = m.effects();
        assert_eq!(m.class(&effects, inst_id(ld_1hop), false), Effect::Pure);
        assert_eq!(m.class(&effects, inst_id(ld_1hop), true), Effect::Pure);
        assert_eq!(m.class(&effects, inst_id(ld_2hop_first), false), Effect::Reads);
        assert_eq!(m.class(&effects, inst_id(ld_2hop_first), true), Effect::Pure);

        // With `OPT_IN` disabled (`MODULE` / `ALL`), the 2-hop constant-global load stays
        // `Effect::Reads` (identical to `main`) and does not merge across blocks/writes.
        for passes in [MODULE, ALL] {
            let (mut m, entry, next_blk, _, ld_first, ld_second) = build();
            m.optimise(passes);
            assert_eq!(home(&m, ld_first), Some(entry));
            assert_eq!(home(&m, ld_second), Some(next_blk));
            assert_eq!(stores(&m, next_blk)[0][1], ld_second);
            m.write();
        }

        // With any `OPT_IN` pass enabled, the 2-hop constant-global load classifies as
        // `Effect::Pure` and deduplicates across dominated blocks and intervening writes.
        for passes in [MODULE | LICM, MODULE | BARRIERS, MODULE | HOIST, MODULE | OPT_IN] {
            let (mut m, entry, next_blk, _, ld_first, ld_second) = build();
            m.optimise(passes);
            assert_eq!(home(&m, ld_first), Some(entry));
            assert_eq!(home(&m, ld_second), None);
            assert_eq!(stores(&m, next_blk)[0][1], ld_first);
            m.write();
        }
    }

    fn mk_fm_module() -> (Module, usize, Ty, Ty) {
        let mut m = Module::default();
        let f32t = m.float();
        let i32t = m.int(32);
        let void = m.void();
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        m.blocks[b].term = Some(Term::Ret);
        (m, b, f32t, i32t)
    }

    fn emit_legacy_mul(m: &mut Module, b: usize, a: V, bb: V) -> V {
        let mul = m.bin(b, Bin::Mul, a, bb);
        let zero = m.f32(0);
        let az = m.cmp(b, pred::OEQ, a, zero);
        let bz = m.cmp(b, pred::OEQ, bb, zero);
        let z = m.bin(b, Bin::Or, az, bz);
        m.select(b, z, zero, mul)
    }

    fn emit_unary_f32(m: &mut Module, b: usize, f32t: Ty, i32t: Ty, code: u32, x: V) -> V {
        let ft = m.func_ty(f32t, vec![i32t, f32t]);
        let fid = m.function("dx.op.unary.f32", ft, Some(Attr::ReadNone), false);
        let op = m.i32(code);
        m.call(b, fid, vec![op, x])
    }

    fn emit_sink(m: &mut Module, b: usize, f32t: Ty, v: V) {
        let void = m.void();
        let ft = m.func_ty(void, vec![f32t]);
        let fid = m.function("sink", ft, None, false);
        m.call(b, fid, vec![v]);
    }

    fn emit_unknown_f32(m: &mut Module, b: usize, f32t: Ty, name: &str) -> V {
        let ft = m.func_ty(f32t, vec![]);
        let fid = m.function(name, ft, Some(Attr::ReadOnly), false);
        m.call(b, fid, vec![])
    }

    fn count_selects(m: &Module) -> usize {
        m.blocks
            .iter()
            .flat_map(|blk| &blk.body)
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
            .count()
    }

    #[test]
    fn finite_mul_drops_guard_for_nonneg_finite_operands() {
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let u1 = emit_unknown_f32(&mut m, b, f32t, "u1");
        let a = emit_unary_f32(&mut m, b, f32t, i32t, 7, u0);
        let bb = emit_unary_f32(&mut m, b, f32t, i32t, 7, u1);
        let res = emit_legacy_mul(&mut m, b, a, bb);
        emit_sink(&mut m, b, f32t, res);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 0);
    }

    #[test]
    fn finite_mul_keeps_guard_when_neg_zero_observable() {
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let a = emit_unary_f32(&mut m, b, f32t, i32t, 7, u0);
        let neg2 = m.f32((-2.0f32).to_bits());
        let res = emit_legacy_mul(&mut m, b, a, neg2);
        emit_sink(&mut m, b, f32t, res);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 1);
    }

    /// `sat(u0) *legacy -2`: finite, but its `-0.0` (u0 = 0) shows where
    /// it is stored. Its uses, and whether they see the sign of its zero.
    fn neg_zero_inner(m: &mut Module, b: usize, f32t: Ty, i32t: Ty) -> V {
        let u0 = emit_unknown_f32(m, b, f32t, "u0");
        let a = emit_unary_f32(m, b, f32t, i32t, 7, u0);
        let neg2 = m.f32((-2.0f32).to_bits());
        emit_legacy_mul(m, b, a, neg2)
    }

    #[test]
    fn finite_mul_drops_guard_whose_neg_zero_feeds_a_legacy_product() {
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let inner = neg_zero_inner(&mut m, b, f32t, i32t);
        let u1 = emit_unknown_f32(&mut m, b, f32t, "u1");
        let outer = emit_legacy_mul(&mut m, b, inner, u1);
        emit_sink(&mut m, b, f32t, outer);
        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 1, "the outer guard alone");
    }

    #[test]
    fn finite_mul_keeps_guard_whose_neg_zero_feeds_a_product_guarded_on_the_other_side() {
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let inner = neg_zero_inner(&mut m, b, f32t, i32t);
        let u1 = emit_unknown_f32(&mut m, b, f32t, "u1");
        // select(u1 == 0, 0, inner * u1): -0 * 2 shows.
        let mul = m.bin(b, Bin::Mul, inner, u1);
        let zero = m.f32(0);
        let z = m.cmp(b, pred::OEQ, u1, zero);
        let outer = m.select(b, z, zero, mul);
        emit_sink(&mut m, b, f32t, outer);
        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 2);

        // A product used beside its guard is not covered by it.
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let inner = neg_zero_inner(&mut m, b, f32t, i32t);
        let u1 = emit_unknown_f32(&mut m, b, f32t, "u1");
        let mul = m.bin(b, Bin::Mul, inner, u1);
        let zero = m.f32(0);
        let az = m.cmp(b, pred::OEQ, inner, zero);
        let bz = m.cmp(b, pred::OEQ, u1, zero);
        let z = m.bin(b, Bin::Or, az, bz);
        let outer = m.select(b, z, zero, mul);
        emit_sink(&mut m, b, f32t, outer);
        emit_sink(&mut m, b, f32t, mul);
        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 2);
    }

    #[test]
    fn finite_mul_drops_guard_whose_neg_zero_is_unseen_by_min_fmad_log_and_conversion() {
        let fmad = |m: &mut Module, b: usize, f32t: Ty, i32t: Ty, x: V, y: V, z: V| {
            let ft = m.func_ty(f32t, vec![i32t, f32t, f32t, f32t]);
            let f = m.function("dx.op.tertiary.f32", ft, Some(Attr::ReadNone), false);
            let op = m.i32(46);
            m.call(b, f, vec![op, x, y, z])
        };
        let min = |m: &mut Module, b: usize, f32t: Ty, i32t: Ty, x: V, y: V| {
            let ft = m.func_ty(f32t, vec![i32t, f32t, f32t]);
            let f = m.function("dx.op.binary.f32", ft, Some(Attr::ReadNone), false);
            let op = m.i32(36);
            m.call(b, f, vec![op, x, y])
        };
        for case in 0..6 {
            let (mut m, b, f32t, i32t) = mk_fm_module();
            let inner = neg_zero_inner(&mut m, b, f32t, i32t);
            let u1 = emit_unknown_f32(&mut m, b, f32t, "u1");
            let one = m.f32(1.0f32.to_bits());
            let neg1 = m.f32((-1.0f32).to_bits());
            let (out, unseen) = match case {
                0 => (fmad(&mut m, b, f32t, i32t, inner, u1, one), true),
                // An addend that may be -0: -0 * 1 + -0 is -0, +0 * 1 + -0 is +0.
                1 => {
                    let nz = m.f32(0x8000_0000);
                    let addend = m.bin(b, Bin::Mul, u1, nz);
                    (fmad(&mut m, b, f32t, i32t, inner, one, addend), false)
                }
                2 => (min(&mut m, b, f32t, i32t, inner, neg1), true),
                3 => (min(&mut m, b, f32t, i32t, inner, one), false),
                4 => (emit_unary_f32(&mut m, b, f32t, i32t, 23, inner), true),
                _ => {
                    let i = m.cast(b, Cast::FpToSi, inner, i32t);
                    (m.cast(b, Cast::SiToFp, i, f32t), true)
                }
            };
            emit_sink(&mut m, b, f32t, out);
            m.optimise(DEAD | FOLD | FINITE_MUL);
            assert_eq!(count_selects(&m), usize::from(!unseen), "case {case}");
        }
    }

    #[test]
    fn finite_mul_drops_guard_when_neg_zero_unobservable_in_fadd() {
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let a = emit_unary_f32(&mut m, b, f32t, i32t, 7, u0);
        let neg2 = m.f32((-2.0f32).to_bits());
        let prod = emit_legacy_mul(&mut m, b, a, neg2);
        let one = m.f32(1.0f32.to_bits());
        let sum = m.bin(b, Bin::Add, prod, one);
        emit_sink(&mut m, b, f32t, sum);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 0);
    }

    #[test]
    fn finite_mul_keeps_both_compares_of_a_guard_it_cannot_drop() {
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let u1 = emit_unknown_f32(&mut m, b, f32t, "u1");
        let a = emit_unary_f32(&mut m, b, f32t, i32t, 7, u0);
        let prod = emit_legacy_mul(&mut m, b, a, u1);
        let one = m.f32(1.0f32.to_bits());
        let sum = m.bin(b, Bin::Add, prod, one);
        emit_sink(&mut m, b, f32t, sum);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 1);
        let or_count = m
            .blocks
            .iter()
            .flat_map(|blk| &blk.body)
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Bin(Bin::Or, ..)))
            .count();
        // Not narrowed to the one compare that matters (`NARROW`): the
        // driver may fold that form away.
        assert_eq!(or_count, 1);
        let kept: Vec<V> = m
            .blocks
            .iter()
            .flat_map(|blk| &blk.body)
            .filter_map(|&i| match m.insts[i as usize].op {
                Op::Cmp(pred::OEQ, x, _) => Some(x),
                _ => None,
            })
            .collect();
        assert_eq!(kept.len(), 2);
    }

    /// `fmad(1 + 2^-23, 1.5, -(1.5 + 2^-22))`: the product rounds up to the
    /// addend, so an unfused host gives +0 but a fused one gives -2^-24.
    /// Its bounds must reach below zero (outward rounding), so a legacy
    /// product of it with a saturated value keeps the guard of the zero
    /// that would show the fused result's sign.
    #[test]
    fn finite_mul_bounds_hold_for_a_fused_fmad() {
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let ft = m.func_ty(f32t, vec![i32t, f32t, f32t, f32t]);
        let fmad = m.function("dx.op.tertiary.f32", ft, Some(Attr::ReadNone), false);
        let op = m.i32(46);
        let k1 = m.f32(0x3F80_0001);
        let k2 = m.f32(0x3FC0_0000);
        let k3 = m.f32(0xBFC0_0002);
        let x = m.call(b, fmad, vec![op, k1, k2, k3]);
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let s = emit_unary_f32(&mut m, b, f32t, i32t, 7, u0);
        let res = emit_legacy_mul(&mut m, b, x, s);
        emit_sink(&mut m, b, f32t, res);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 1);
    }

    #[test]
    fn finite_mul_preserves_guard_for_unknown_times_unknown() {
        let (mut m, b, f32t, _i32t) = mk_fm_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let u1 = emit_unknown_f32(&mut m, b, f32t, "u1");
        let prod = emit_legacy_mul(&mut m, b, u0, u1);
        emit_sink(&mut m, b, f32t, prod);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 1);
    }

    #[test]
    fn finite_mul_drops_guard_feeding_saturate_sink() {
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let u1 = emit_unknown_f32(&mut m, b, f32t, "u1");
        let prod = emit_legacy_mul(&mut m, b, u0, u1);
        let sat = emit_unary_f32(&mut m, b, f32t, i32t, 7, prod);
        emit_sink(&mut m, b, f32t, sat);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 0);
    }

    #[test]
    fn finite_mul_tracks_max_min_zero_fixup_bounds() {
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let bin_ty = m.func_ty(f32t, vec![i32t, f32t, f32t]);
        let bin_fn = m.function("dx.op.binary.f32", bin_ty, Some(Attr::ReadNone), false);
        let emit_max_min = |m: &mut Module, is_max: bool, a: V, bb: V| -> V {
            let op = m.i32(if is_max { 35 } else { 36 });
            let r = m.call(b, bin_fn, vec![op, a, bb]);
            let ia = m.cast(b, Cast::Bitcast, a, i32t);
            let ib = m.cast(b, Cast::Bitcast, bb, i32t);
            let either = m.bin(b, Bin::Or, ia, ib);
            let mag = m.i32(0x7FFF_FFFF);
            let either = m.bin(b, Bin::And, either, mag);
            let iz = m.i32(0);
            let zeros = m.cmp(b, pred::EQ, either, iz);
            let sign = m.bin(b, if is_max { Bin::And } else { Bin::Or }, ia, ib);
            let signed = m.cast(b, Cast::Bitcast, sign, f32t);
            m.select(b, zeros, signed, r)
        };
        let zero = m.f32(0);
        let one = m.f32(1.0f32.to_bits());
        let clamped_lo = emit_max_min(&mut m, true, u0, zero);
        let clamped = emit_max_min(&mut m, false, clamped_lo, one);
        let two = m.f32(2.0f32.to_bits());
        let res = emit_legacy_mul(&mut m, b, clamped, two);
        emit_sink(&mut m, b, f32t, res);

        assert_eq!(count_selects(&m), 3);
        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 2);
    }

    /// `Lower::max_min`'s form: the host's max/min, and for two zeros the
    /// console's (-0 below +0).
    fn emit_fixed_max_min(m: &mut Module, b: usize, f32t: Ty, i32t: Ty, is_max: bool, a: V, bb: V) -> V {
        let bin_ty = m.func_ty(f32t, vec![i32t, f32t, f32t]);
        let bin_fn = m.function("dx.op.binary.f32", bin_ty, Some(Attr::ReadNone), false);
        let op = m.i32(if is_max { 35 } else { 36 });
        let r = m.call(b, bin_fn, vec![op, a, bb]);
        let ia = m.cast(b, Cast::Bitcast, a, i32t);
        let ib = m.cast(b, Cast::Bitcast, bb, i32t);
        let either = m.bin(b, Bin::Or, ia, ib);
        let mag = m.i32(0x7FFF_FFFF);
        let either = m.bin(b, Bin::And, either, mag);
        let iz = m.i32(0);
        let zeros = m.cmp(b, pred::EQ, either, iz);
        let sign = m.bin(b, if is_max { Bin::And } else { Bin::Or }, ia, ib);
        let signed = m.cast(b, Cast::Bitcast, sign, f32t);
        m.select(b, zeros, signed, r)
    }

    #[test]
    fn signed_zero_drops_max_min_fixups_only_where_they_change_nothing_seen() {
        // (operands, use): whether the fix-up goes.
        for case in 0..7 {
            let (mut m, b, f32t, i32t) = mk_fm_module();
            let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
            let u1 = emit_unknown_f32(&mut m, b, f32t, "u1");
            let s0 = emit_unary_f32(&mut m, b, f32t, i32t, 7, u0);
            let s1 = emit_unary_f32(&mut m, b, f32t, i32t, 7, u1);
            let half = m.f32(0.5f32.to_bits());
            let k = m.f32(0x3F80_0000);
            let (r, gone) = match case {
                // Unknowns, stored: the sign of a zero shows.
                0 => (emit_fixed_max_min(&mut m, b, f32t, i32t, true, u0, u1), false),
                // Two saturated values are never -0: two zeros are two +0.
                1 => (emit_fixed_max_min(&mut m, b, f32t, i32t, false, s0, s1), true),
                // One operand at least 0.5 is never zero.
                2 => {
                    let p = m.bin(b, Bin::Add, s1, half);
                    (emit_fixed_max_min(&mut m, b, f32t, i32t, true, u0, p), true)
                }
                // Compared: the sign of a zero does not show.
                3 => {
                    let r = emit_fixed_max_min(&mut m, b, f32t, i32t, true, u0, u1);
                    let c = m.cmp(b, pred::OLT, r, k);
                    (m.select(b, c, k, half), true)
                }
                // Added to 1.
                4 => {
                    let r = emit_fixed_max_min(&mut m, b, f32t, i32t, false, u0, u1);
                    (m.bin(b, Bin::Add, r, k), true)
                }
                // Used by a legacy product guarded on it.
                5 => {
                    let r = emit_fixed_max_min(&mut m, b, f32t, i32t, true, u0, u1);
                    (emit_legacy_mul(&mut m, b, r, u1), true)
                }
                // Multiplied by an unknown: -0 * 2 shows.
                _ => {
                    let r = emit_fixed_max_min(&mut m, b, f32t, i32t, true, u0, u1);
                    (m.bin(b, Bin::Mul, r, u1), false)
                }
            };
            emit_sink(&mut m, b, f32t, r);
            let before = count_selects(&m);
            m.optimise(DEAD | FOLD | SIGNED_ZERO);
            assert_eq!(count_selects(&m), before - usize::from(gone), "case {case}");
        }
    }

    #[test]
    fn finite_mul_keeps_guard_when_max_min_neg_const_can_return_neg_zero() {
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let x = emit_unknown_f32(&mut m, b, f32t, "x");
        let y = emit_unknown_f32(&mut m, b, f32t, "y");
        let u = emit_unknown_f32(&mut m, b, f32t, "u");
        let bin_ty = m.func_ty(f32t, vec![i32t, f32t, f32t]);
        let bin_fn = m.function("dx.op.binary.f32", bin_ty, Some(Attr::ReadNone), false);
        let neg1 = m.f32((-1.0f32).to_bits());
        let op = m.i32(35);
        let r = m.call(b, bin_fn, vec![op, u, neg1]);
        let ia = m.cast(b, Cast::Bitcast, u, i32t);
        let ib = m.cast(b, Cast::Bitcast, neg1, i32t);
        let either = m.bin(b, Bin::Or, ia, ib);
        let mag = m.i32(0x7FFF_FFFF);
        let either = m.bin(b, Bin::And, either, mag);
        let iz = m.i32(0);
        let zeros = m.cmp(b, pred::EQ, either, iz);
        let sign = m.bin(b, Bin::And, ia, ib);
        let signed = m.cast(b, Cast::Bitcast, sign, f32t);
        let max_neg1 = m.select(b, zeros, signed, r);

        let sx = emit_unary_f32(&mut m, b, f32t, i32t, 7, x);
        let sy = emit_unary_f32(&mut m, b, f32t, i32t, 7, y);
        let sin_y = emit_unary_f32(&mut m, b, f32t, i32t, 13, sy);
        let t = emit_legacy_mul(&mut m, b, sx, sin_y);
        let sum = m.bin(b, Bin::Add, t, max_neg1);
        emit_sink(&mut m, b, f32t, sum);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 2);
    }

    #[test]
    fn finite_mul_keeps_guard_when_rounding_can_create_neg_zero() {
        for code in [26u32, 28, 29] {
            let (mut m, b, f32t, i32t) = mk_fm_module();
            let x = emit_unknown_f32(&mut m, b, f32t, "x");
            let u = emit_unknown_f32(&mut m, b, f32t, "u");
            let sx = emit_unary_f32(&mut m, b, f32t, i32t, 7, x);
            let neg2 = m.f32((-2.0f32).to_bits());
            let t = emit_legacy_mul(&mut m, b, sx, neg2);

            let su = emit_unary_f32(&mut m, b, f32t, i32t, 7, u);
            let fr = emit_unary_f32(&mut m, b, f32t, i32t, 22, su);
            let half = m.f32(0.5f32.to_bits());
            let centered = m.bin(b, Bin::Sub, fr, half);
            let rounded = emit_unary_f32(&mut m, b, f32t, i32t, code, centered);
            let sum = m.bin(b, Bin::Add, t, rounded);
            emit_sink(&mut m, b, f32t, sum);

            m.optimise(DEAD | FOLD | FINITE_MUL);
            assert_eq!(count_selects(&m), 1);
        }
    }

    #[test]
    fn finite_mul_keeps_guard_when_nonzero_bound_is_subnormal() {
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let u1 = emit_unknown_f32(&mut m, b, f32t, "u1");
        let sat = emit_unary_f32(&mut m, b, f32t, i32t, 7, u0);
        let c140 = m.f32(140.0f32.to_bits());
        let exp_in = m.bin(b, Bin::Sub, sat, c140);
        let subnorm = emit_unary_f32(&mut m, b, f32t, i32t, 21, exp_in);
        let prod = emit_legacy_mul(&mut m, b, subnorm, u1);
        let one = m.f32(1.0f32.to_bits());
        let sum = m.bin(b, Bin::Add, prod, one);
        emit_sink(&mut m, b, f32t, sum);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 1);
    }

    #[test]
    fn finite_mul_keeps_guard_for_ftz_subnormal_exp_times_negative() {
        // `x in [-140, 0]` -> `a = exp2(x) in [7.2e-43, 1.0]`: `a.lo` is a
        // positive subnormal that an FTZ host flushes to `+0.0`. Multiplying by
        // `-1.5` produces `-0.0` under plain `fmul` vs `+0.0` under legacy_mul.
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let sat = emit_unary_f32(&mut m, b, f32t, i32t, 7, u0); // [0, 1]
        let c140 = m.f32(140.0f32.to_bits());
        let scaled = m.bin(b, Bin::Mul, sat, c140); // [0, 140]
        let x = m.bin(b, Bin::Sub, scaled, c140); // [-140, 0]
        let a = emit_unary_f32(&mut m, b, f32t, i32t, 21, x); // [exp2(-140), 1.0]
        let neg = m.f32((-1.5f32).to_bits());
        let prod = emit_legacy_mul(&mut m, b, a, neg);
        emit_sink(&mut m, b, f32t, prod);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(
            count_selects(&m),
            1,
            "subnormal lower bound can FTZ to +0.0 so multiplying by negative must keep guard"
        );
    }

    #[test]
    fn finite_mul_keeps_guard_for_ftz_negative_subnormal_product_in_fadd() {
        // Negative subnormal product in `[-3e-41, -3.6e-43]` flushes to `-0.0`
        // under FTZ, so `fadd` with it must NOT claim `no_neg_zero`.
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let u1 = emit_unknown_f32(&mut m, b, f32t, "u1");
        let sx = emit_unary_f32(&mut m, b, f32t, i32t, 7, u0);
        let neg2 = m.f32((-2.0f32).to_bits());
        let t = emit_legacy_mul(&mut m, b, sx, neg2);

        let su = emit_unary_f32(&mut m, b, f32t, i32t, 7, u1); // [0, 1]
        let c140 = m.f32(140.0f32.to_bits());
        let exp_in = m.bin(b, Bin::Sub, su, c140); // [-140, -139]
        let pos_sub = emit_unary_f32(&mut m, b, f32t, i32t, 21, exp_in); // positive subnormal
        let neg_half = m.f32((-0.5f32).to_bits());
        let neg_sub = m.bin(b, Bin::Mul, pos_sub, neg_half); // negative subnormal -> FTZ -0.0
        let sum = m.bin(b, Bin::Add, t, neg_sub);
        emit_sink(&mut m, b, f32t, sum);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 1);
    }

    #[test]
    fn finite_mul_preserves_guard_for_zero_times_inf_and_nan() {
        for bits in [0x7F80_0000u32, 0xFF80_0000, 0x7FC0_0000] {
            let (mut m, b, f32t, i32t) = mk_fm_module();
            let u = emit_unknown_f32(&mut m, b, f32t, "u");
            let a = emit_unary_f32(&mut m, b, f32t, i32t, 7, u);
            let non_finite = m.f32(bits);
            let prod = emit_legacy_mul(&mut m, b, a, non_finite);
            let one = m.f32(1.0f32.to_bits());
            let sum = m.bin(b, Bin::Add, prod, one);
            emit_sink(&mut m, b, f32t, sum);

            m.optimise(DEAD | FOLD | FINITE_MUL);
            assert_eq!(count_selects(&m), 1);
        }
    }

    #[test]
    fn finite_mul_keeps_guard_when_neg_zero_consumed_by_sign_sensitive_ops() {
        {
            let (mut m, b, f32t, i32t) = mk_fm_module();
            let u = emit_unknown_f32(&mut m, b, f32t, "u");
            let a = emit_unary_f32(&mut m, b, f32t, i32t, 7, u);
            let neg2 = m.f32((-2.0f32).to_bits());
            let prod = emit_legacy_mul(&mut m, b, a, neg2);
            let bits = m.cast(b, Cast::Bitcast, prod, i32t);
            let void = m.void();
            let st = m.func_ty(void, vec![i32t]);
            let sf = m.function("sink_i32", st, None, false);
            m.call(b, sf, vec![bits]);

            m.optimise(DEAD | FOLD | FINITE_MUL);
            assert_eq!(count_selects(&m), 1);
        }
        {
            let (mut m, b, f32t, i32t) = mk_fm_module();
            let u = emit_unknown_f32(&mut m, b, f32t, "u");
            let a = emit_unary_f32(&mut m, b, f32t, i32t, 7, u);
            let neg2 = m.f32((-2.0f32).to_bits());
            let prod = emit_legacy_mul(&mut m, b, a, neg2);
            let one = m.f32(1.0f32.to_bits());
            let inv = m.bin(b, Bin::SDiv, one, prod);
            emit_sink(&mut m, b, f32t, inv);

            m.optimise(DEAD | FOLD | FINITE_MUL);
            assert_eq!(count_selects(&m), 1);
        }
        {
            let (mut m, b, f32t, i32t) = mk_fm_module();
            let u = emit_unknown_f32(&mut m, b, f32t, "u");
            let a = emit_unary_f32(&mut m, b, f32t, i32t, 7, u);
            let neg2 = m.f32((-2.0f32).to_bits());
            let prod = emit_legacy_mul(&mut m, b, a, neg2);
            let rsq = emit_unary_f32(&mut m, b, f32t, i32t, 25, prod);
            emit_sink(&mut m, b, f32t, rsq);

            m.optimise(DEAD | FOLD | FINITE_MUL);
            assert_eq!(count_selects(&m), 1);
        }
    }

    #[test]
    fn finite_mul_tracks_bounds_through_integer_views_of_registers() {
        // A register merged as an i32 (`phi`) and read back as a float.
        let build = |right_k: u32| -> Module {
            let mut m = Module::default();
            let f32t = m.float();
            let i32t = m.int(32);
            let i1t = m.int(1);
            let void = m.void();
            let main_ty = m.func_ty(void, vec![]);
            m.function("main", main_ty, None, true);
            let (entry, left, right, merge) = (m.new_block(), m.new_block(), m.new_block(), m.new_block());
            let cond_ty = m.func_ty(i1t, vec![]);
            let cond_fn = m.function("cond", cond_ty, Some(Attr::ReadOnly), false);
            let c = m.call(entry, cond_fn, vec![]);
            let u0 = emit_unknown_f32(&mut m, entry, f32t, "u0");
            let u1 = emit_unknown_f32(&mut m, entry, f32t, "u1");
            m.blocks[entry].term = Some(Term::CondBr(c, left, right));
            let vl = emit_unary_f32(&mut m, left, f32t, i32t, 7, u0);
            let il = m.cast(left, Cast::Bitcast, vl, i32t);
            m.blocks[left].term = Some(Term::Br(merge));
            let ir = m.i32(right_k);
            m.blocks[right].term = Some(Term::Br(merge));
            let phi = m.phi(merge, i32t);
            m.set_phi(phi, vec![(il, left), (ir, right)]);
            let sel = m.select(merge, c, phi, ir);
            let f = m.cast(merge, Cast::Bitcast, sel, f32t);
            let s1 = emit_unary_f32(&mut m, merge, f32t, i32t, 7, u1);
            let prod = emit_legacy_mul(&mut m, merge, f, s1);
            emit_sink(&mut m, merge, f32t, prod);
            m.blocks[merge].term = Some(Term::Ret);
            m
        };
        let mut m = build(0.5f32.to_bits());
        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 1, "the register's select alone");
        // -0.5 one way: -0.5 * +0 shows.
        let mut m = build((-0.5f32).to_bits());
        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 2);
        // An infinity one way: inf * 0.
        let mut m = build(0x7F80_0000);
        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 2);
    }

    #[test]
    fn finite_mul_tracks_and_preserves_guards_across_phi_merges() {
        let build_diamond = |both_finite: bool| -> Module {
            let mut m = Module::default();
            let f32t = m.float();
            let i32t = m.int(32);
            let i1t = m.int(1);
            let void = m.void();
            let main_ty = m.func_ty(void, vec![]);
            m.function("main", main_ty, None, true);
            let entry = m.new_block();
            let left = m.new_block();
            let right = m.new_block();
            let merge = m.new_block();
            let cond_ty = m.func_ty(i1t, vec![]);
            let cond_fn = m.function("cond", cond_ty, Some(Attr::ReadOnly), false);
            let c = m.call(entry, cond_fn, vec![]);
            let u0 = emit_unknown_f32(&mut m, entry, f32t, "u0");
            let u1 = emit_unknown_f32(&mut m, entry, f32t, "u1");
            m.blocks[entry].term = Some(Term::CondBr(c, left, right));

            let vl = emit_unary_f32(&mut m, left, f32t, i32t, 7, u0);
            m.blocks[left].term = Some(Term::Br(merge));

            let vr = if both_finite {
                emit_unary_f32(&mut m, right, f32t, i32t, 7, u1)
            } else {
                u1
            };
            m.blocks[right].term = Some(Term::Br(merge));

            let phi = m.phi(merge, f32t);
            m.set_phi(phi, vec![(vl, left), (vr, right)]);
            let two = m.f32(2.0f32.to_bits());
            let prod = emit_legacy_mul(&mut m, merge, phi, two);
            let sat_u0 = emit_unary_f32(&mut m, merge, f32t, i32t, 7, u0);
            let prod2 = emit_legacy_mul(&mut m, merge, prod, sat_u0);
            emit_sink(&mut m, merge, f32t, prod2);
            m.blocks[merge].term = Some(Term::Ret);
            m
        };

        let mut m_safe = build_diamond(true);
        m_safe.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m_safe), 0);

        let mut m_unsafe = build_diamond(false);
        m_unsafe.optimise(DEAD | FOLD | FINITE_MUL);
        assert!(count_selects(&m_unsafe) >= 1);

        let mut ml = Module::default();
        let f32t = ml.float();
        let i32t = ml.int(32);
        let i1t = ml.int(1);
        let void = ml.void();
        let main_ty = ml.func_ty(void, vec![]);
        ml.function("main", main_ty, None, true);
        let entry = ml.new_block();
        let header = ml.new_block();
        let exit = ml.new_block();
        let u0 = emit_unknown_f32(&mut ml, entry, f32t, "u0");
        let init = emit_unary_f32(&mut ml, entry, f32t, i32t, 7, u0);
        ml.blocks[entry].term = Some(Term::Br(header));
        let loop_phi = ml.phi(header, f32t);
        let u1 = emit_unknown_f32(&mut ml, header, f32t, "u1");
        let next = ml.bin(header, Bin::Add, loop_phi, u1);
        ml.set_phi(loop_phi, vec![(init, entry), (next, header)]);
        let cond_ty = ml.func_ty(i1t, vec![]);
        let cond_fn = ml.function("cond", cond_ty, Some(Attr::ReadOnly), false);
        let c = ml.call(header, cond_fn, vec![]);
        ml.blocks[header].term = Some(Term::CondBr(c, header, exit));
        let sat_u0 = emit_unary_f32(&mut ml, exit, f32t, i32t, 7, u0);
        let prod = emit_legacy_mul(&mut ml, exit, loop_phi, sat_u0);
        emit_sink(&mut ml, exit, f32t, prod);
        ml.blocks[exit].term = Some(Term::Ret);

        ml.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&ml), 1);
    }

    #[test]
    fn finite_mul_is_conservative_on_bitcast_and_unsupported_opcodes() {
        {
            let (mut m, b, f32t, i32t) = mk_fm_module();
            let it = m.func_ty(i32t, vec![]);
            let ifn = m.function("raw_u32", it, Some(Attr::ReadOnly), false);
            let raw = m.call(b, ifn, vec![]);
            let f = m.cast(b, Cast::Bitcast, raw, f32t);
            let sat = emit_unary_f32(&mut m, b, f32t, i32t, 7, f);
            let prod = emit_legacy_mul(&mut m, b, sat, f);
            emit_sink(&mut m, b, f32t, prod);

            m.optimise(DEAD | FOLD | FINITE_MUL);
            assert_eq!(count_selects(&m), 1);
        }
        {
            let (mut m, b, f32t, i32t) = mk_fm_module();
            let u = emit_unknown_f32(&mut m, b, f32t, "u");
            let sat = emit_unary_f32(&mut m, b, f32t, i32t, 7, u);
            let ft = m.func_ty(f32t, vec![i32t, f32t]);
            let unk_fn = m.function("dx.op.unknown.f32", ft, Some(Attr::ReadNone), false);
            let op = m.i32(999);
            let unk = m.call(b, unk_fn, vec![op, sat]);
            let prod = emit_legacy_mul(&mut m, b, sat, unk);
            emit_sink(&mut m, b, f32t, prod);

            m.optimise(DEAD | FOLD | FINITE_MUL);
            assert_eq!(count_selects(&m), 1);
        }
    }

    struct RawHarness {
        m: Module,
        b: usize,
        i32t: Ty,
        handle: V,
        raw_load_fn: V,
        bin_i32_fn: V,
        sink_fn: V,
        write_fn: V,
        undef_i32: V,
    }

    fn mk_raw_harness() -> RawHarness {
        let mut m = Module::default();
        let void = m.void();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let f32t = m.float();
        let i8p = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![i8p]);
        let res_ret_ty = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);

        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        m.blocks[b].term = Some(Term::Ret);

        let mk_h_ty = m.func_ty(handle_ty, vec![]);
        let mk_h_fn = m.function("mk_handle", mk_h_ty, Some(Attr::ReadNone), false);
        let handle = m.call(b, mk_h_fn, vec![]);

        let raw_load_ty = m.func_ty(res_ret_ty, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        let raw_load_fn =
            m.function("dx.op.rawBufferLoad.f32", raw_load_ty, Some(Attr::ReadOnly), false);

        let bin_i32_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let bin_i32_fn = m.function("dx.op.binary.i32", bin_i32_ty, Some(Attr::ReadNone), false);

        let sink_ty = m.func_ty(void, vec![f32t]);
        let sink_fn = m.function("sink", sink_ty, None, false);

        let write_ty = m.func_ty(void, vec![]);
        let write_fn = m.function("barrier_or_store", write_ty, None, false);

        let undef_i32 = m.undef(i32t);

        RawHarness {
            m,
            b,
            i32t,
            handle,
            raw_load_fn,
            bin_i32_fn,
            sink_fn,
            write_fn,
            undef_i32,
        }
    }

    impl RawHarness {
        fn raw_load(&mut self, addr: V) -> (V, V) {
            let op = self.m.i32(139);
            let mask = self.m.i8(1);
            let align = self.m.i32(4);
            let call = self.m.call(
                self.b,
                self.raw_load_fn,
                vec![op, self.handle, addr, self.undef_i32, mask, align],
            );
            let val = self.m.extract(self.b, call, 0);
            (call, val)
        }

        fn umin(&mut self, a: V, b: V) -> V {
            let op = self.m.i32(40);
            self.m.call(self.b, self.bin_i32_fn, vec![op, a, b])
        }

        fn sink(&mut self, v: V) {
            self.m.call(self.b, self.sink_fn, vec![v]);
        }

        fn unknown_i32(&mut self, name: &str) -> V {
            let ft = self.m.func_ty(self.i32t, vec![]);
            let f = self.m.function(name, ft, Some(Attr::ReadOnly), false);
            self.m.call(self.b, f, vec![])
        }

        fn count_raw_loads(&self) -> Vec<u8> {
            self.m.blocks[self.b]
                .body
                .iter()
                .filter_map(|&i| {
                    let Op::Call(f, ref args) = self.m.insts[i as usize].op else {
                        return None;
                    };
                    (self.m.funcs[f as usize].name == "dx.op.rawBufferLoad.f32")
                        .then(|| self.m.int_k(args[4]).unwrap().1 as u8)
                })
                .collect()
        }
    }

    #[test]
    fn coalesce_merges_out_of_order_bounded_loads_into_load4() {
        let mut h = mk_raw_harness();
        let raw_base = h.unknown_i32("base");
        let mask = h.m.i32(0xFFFF);
        let base = h.m.bin(h.b, Bin::And, raw_base, mask);
        let clamp = h.m.i32(0x7FFF_FFC0);
        let mut vals = Vec::new();
        for off in [8u32, 0, 12, 4] {
            let k = h.m.i32(off);
            let addr = h.m.bin(h.b, Bin::Add, base, k);
            let clamped = h.umin(addr, clamp);
            let (_, v) = h.raw_load(clamped);
            vals.push(v);
        }
        for v in vals {
            h.sink(v);
        }

        assert_eq!(h.count_raw_loads(), vec![1, 1, 1, 1]);
        h.m.optimise(DEAD | FOLD | REUSE | COALESCE);
        assert_eq!(h.count_raw_loads(), vec![15]);
    }

    #[test]
    fn coalesce_skips_unbounded_dynamic_base_that_can_wrap() {
        let mut h = mk_raw_harness();
        let base = h.unknown_i32("base");
        let k0 = h.m.i32(0);
        let k4 = h.m.i32(4);
        let a0 = h.m.bin(h.b, Bin::Add, base, k0);
        let a4 = h.m.bin(h.b, Bin::Add, base, k4);
        let (_, v0) = h.raw_load(a0);
        let (_, v4) = h.raw_load(a4);
        h.sink(v0);
        h.sink(v4);

        h.m.optimise(DEAD | FOLD | REUSE | COALESCE);
        assert_eq!(h.count_raw_loads(), vec![1, 1]);
    }

    #[test]
    fn coalesce_skips_shifted_run_when_later_offset_can_overflow() {
        let mut h = mk_raw_harness();
        let shift = h.m.i32(0xFFFF_FFFE);
        let emit_shifted = |h: &mut RawHarness, off: u32| -> V {
            let off_v = h.m.i32(off);
            let sum = h.m.bin(h.b, Bin::Add, off_v, shift);
            let ovf = h.m.cmp(h.b, pred::IULT, sum, shift);
            h.m.select(h.b, ovf, off_v, sum)
        };
        let a0 = emit_shifted(&mut h, 0);
        let a4 = emit_shifted(&mut h, 4);
        let (_, v0) = h.raw_load(a0);
        let (_, v4) = h.raw_load(a4);
        h.sink(v0);
        h.sink(v4);

        h.m.optimise(DEAD | COALESCE);
        assert_eq!(h.count_raw_loads(), vec![1, 1]);
    }

    #[test]
    fn coalesce_merges_bounded_shifted_run() {
        let mut h = mk_raw_harness();
        let raw_base = h.unknown_i32("base");
        let raw_shift = h.unknown_i32("shift");
        let m16 = h.m.i32(0xFFFF);
        let base = h.m.bin(h.b, Bin::And, raw_base, m16);
        let shift = h.m.bin(h.b, Bin::And, raw_shift, m16);
        let emit_shifted = |h: &mut RawHarness, off: u32| -> V {
            let k = h.m.i32(off);
            let off_v = h.m.bin(h.b, Bin::Add, base, k);
            let sum = h.m.bin(h.b, Bin::Add, off_v, shift);
            let ovf = h.m.cmp(h.b, pred::IULT, sum, shift);
            h.m.select(h.b, ovf, off_v, sum)
        };
        let a0 = emit_shifted(&mut h, 0);
        let a4 = emit_shifted(&mut h, 4);
        let (_, v0) = h.raw_load(a0);
        let (_, v4) = h.raw_load(a4);
        h.sink(v0);
        h.sink(v4);

        h.m.optimise(DEAD | FOLD | REUSE | COALESCE);
        assert_eq!(h.count_raw_loads(), vec![3]);
    }

    #[test]
    fn coalesce_does_not_cross_write_barrier() {
        let mut h = mk_raw_harness();
        let raw_base = h.unknown_i32("base");
        let mask = h.m.i32(0xFFFF);
        let base = h.m.bin(h.b, Bin::And, raw_base, mask);
        let k0 = h.m.i32(0);
        let k4 = h.m.i32(4);
        let a0 = h.m.bin(h.b, Bin::Add, base, k0);
        let (_, v0) = h.raw_load(a0);
        h.m.call(h.b, h.write_fn, vec![]);
        let a4 = h.m.bin(h.b, Bin::Add, base, k4);
        let (_, v4) = h.raw_load(a4);
        h.sink(v0);
        h.sink(v4);

        h.m.optimise(DEAD | FOLD | COALESCE);
        assert_eq!(h.count_raw_loads(), vec![1, 1]);
    }

    #[test]
    fn umin_folds_when_upper_bound_proves_clamp_redundant() {
        let mut h = mk_raw_harness();
        let x = h.unknown_i32("x");
        let mask = h.m.i32(0xFFFF);
        let masked = h.m.bin(h.b, Bin::And, x, mask);
        let sh = h.m.i32(4);
        let shifted = h.m.bin(h.b, Bin::Shl, masked, sh);
        let clamp = h.m.i32(0x7FFF_FFC0);
        let clamped = h.umin(shifted, clamp);
        let (_, v) = h.raw_load(clamped);
        h.sink(v);

        h.m.optimise(DEAD | FOLD | COALESCE);
        let umin_count = h.m.blocks[h.b]
            .body
            .iter()
            .filter(|&&i| {
                matches!(
                    &h.m.insts[i as usize].op,
                    Op::Call(f, _) if h.m.funcs[*f as usize].name == "dx.op.binary.i32"
                )
            })
            .count();
        assert_eq!(umin_count, 0);
    }

    #[test]
    fn umin_preserved_when_value_can_exceed_bound() {
        let mut h = mk_raw_harness();
        let x = h.unknown_i32("x");
        let clamp = h.m.i32(0x7FFF_FFC0);
        let clamped = h.umin(x, clamp);
        let (_, v) = h.raw_load(clamped);
        h.sink(v);

        h.m.optimise(DEAD | FOLD | COALESCE);
        let umin_count = h.m.blocks[h.b]
            .body
            .iter()
            .filter(|&&i| {
                matches!(
                    &h.m.insts[i as usize].op,
                    Op::Call(f, _) if h.m.funcs[*f as usize].name == "dx.op.binary.i32"
                )
            })
            .count();
        assert_eq!(umin_count, 1);
    }
}
