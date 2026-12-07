//! Instructions of the console's processor that the host's may lack, done in
//! software.
//!
//! The title was compiled for the console's processor (Zen 2) and uses some
//! of its instructions that other processors do not have: `clzero`, `rdpru`,
//! `monitorx` and `mwaitx`, SSE4a's `extrq` and `insertq`, and `rdpid` and
//! `clwb`, which older processors lack. On a host without one, the
//! instruction raises an illegal-instruction exception; [`emulate`], called
//! by the crate's vectored handler on the faulting thread, does its work on
//! the thread's context and steps over it. Everything else is left to the
//! caller (`ud2`, the title's own trap, among it).
//!
//! The handler runs very often: the title zeroes memory with a `clzero` loop
//! all through a frame, one exception per 64-byte line. So that loop is
//! recognised and done whole in one exception, and Windows is asked as little
//! as possible. Whether memory may be written is asked once per region and
//! remembered per thread ([`Regions`]): a `VirtualQuery` walks the pages of
//! the region it answers for and takes milliseconds in the title's large
//! heaps. Whether the page after the faulting instruction's may be read, once
//! per instruction address ([`Answers`]). Nothing on the path of every
//! exception allocates or blocks.
//!
//! The decoding, the bit-field arithmetic and the loop's arithmetic touch no
//! Windows interface; the rest is compiled for Windows only.

use iced_x86::{Code, Decoder, DecoderError, DecoderOptions, OpKind, Register};
#[cfg(windows)]
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
#[cfg(windows)]
use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, FlushInstructionCache, M128A};
#[cfg(windows)]
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_FREE, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ,
    PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_NOCACHE, PAGE_READONLY,
    PAGE_READWRITE, PAGE_WRITECOMBINE, PAGE_WRITECOPY, VirtualAlloc, VirtualFree, VirtualProtect,
    VirtualQuery,
};
#[cfg(windows)]
use windows_sys::Win32::System::Performance::QueryPerformanceCounter;
#[cfg(windows)]
use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentProcessorNumber};

/// The host's page size: the faulting instruction's page is readable, the
/// next one need not be.
const PAGE: u64 = 0x1000;
/// The line `clzero` zeroes.
const LINE: u64 = 64;
/// The bytes decoded at `Rip`: the zeroing loop's four instructions at their
/// longest (15 bytes each).
const WINDOW: usize = 64;
/// The most bytes one exception zeroes in a loop; the loop resumes with the
/// next exception.
const ZERO_BUDGET: u64 = 1 << 30;
/// The answers a remembered region gives before it is forgotten, so that a
/// region freed or protected meanwhile does not stay writable for long.
const REGION_USES: u32 = 4096;
/// The lengths a `clwb` with a memory operand can have.
const CLWB_LEN: std::ops::RangeInclusive<u64> = 4..=15;
/// The bytes left in the faulting instruction's page from which the caller
/// tells a `clwb` (it reads no further than the page).
const CALLER_READS: u64 = 15;
/// The emulated count from which every power of two is reported.
const REPORT_FROM: u64 = 1 << 16;

/// The arithmetic flags in RFLAGS.
const CF: u32 = 1 << 0;
const PF: u32 = 1 << 2;
const AF: u32 = 1 << 4;
const ZF: u32 = 1 << 6;
const SF: u32 = 1 << 7;
const OF: u32 = 1 << 11;
const ARITHMETIC: u32 = CF | PF | AF | ZF | SF | OF;

/// The instructions handled, by what they do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Op {
    /// `clzero`; with an address-size prefix the address is EAX.
    Clzero {
        addr32: bool,
    },
    /// The title's zeroing loop at `Rip`: `clzero` (64-bit address), `add rax,
    /// 40h`, `cmp rax, limit`, `jb` back to the `clzero`. `limit` is a general
    /// register's number.
    ZeroLoop {
        limit: usize,
    },
    Rdpru,
    /// `rdpid`, into the general register of this number.
    Rdpid {
        reg: usize,
    },
    Monitorx,
    Mwaitx,
    /// `clwb`. `plain`: encoded as the caller's own handling knows it (`66`,
    /// a REX prefix or none, `0F AE`).
    Clwb {
        plain: bool,
    },
    /// SSE4a `extrq` on XMM register `dst`.
    Extrq {
        dst: usize,
        field: Field,
    },
    /// SSE4a `insertq` of XMM register `src`'s low bits into `dst`.
    Insertq {
        dst: usize,
        src: usize,
        field: Field,
    },
    /// A short jump, near jump to one of our stubs, or wait-nop where an
    /// instruction faulted: another thread replaced the instruction after this
    /// one faulted on it, so the thread resumes at the same address.
    Replaced,
}

/// Where an `extrq` or `insertq` takes its field's length and index from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Field {
    /// The two immediates, length first.
    Immediate { len: u8, index: u8 },
    /// The source register: its low quadword for `extrq`, its high one for
    /// `insertq` (see [`field_of`]).
    Register(usize),
}

impl Op {
    /// The name in the log, and the bit that says it was logged once.
    fn kind(self) -> (&'static str, u32) {
        match self {
            Op::Clzero { .. } => ("clzero", 1 << 0),
            Op::ZeroLoop { .. } => ("clzero loop", 1 << 1),
            Op::Rdpru => ("rdpru", 1 << 2),
            Op::Rdpid { .. } => ("rdpid", 1 << 3),
            Op::Monitorx => ("monitorx", 1 << 4),
            Op::Mwaitx => ("mwaitx", 1 << 5),
            Op::Clwb { .. } => ("clwb", 1 << 6),
            Op::Extrq { .. } => ("extrq", 1 << 7),
            Op::Insertq { .. } => ("insertq", 1 << 8),
            Op::Replaced => ("replaced instruction", 1 << 9),
        }
    }
}

/// What the bytes at an address are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Decoded {
    /// None: nothing of this module's.
    op: Option<Op>,
    /// The address after the instruction, or after the loop's `jb`.
    next: u64,
    /// The bytes ended before the answer was certain: the instruction at
    /// the address, or the loop that may follow a `clzero`, runs past them.
    short: bool,
}

/// What the bytes at `ip` are, decoded in 64-bit mode.
fn classify(bytes: &[u8], ip: u64) -> Decoded {
    let mut decoder = Decoder::with_ip(64, bytes, ip, DecoderOptions::NONE);
    let ins = decoder.decode();
    let short = decoder.last_error() == DecoderError::NoMoreBytes;
    let next = ins.next_ip();
    let xmm = |i: u32| xmm_number(ins.op_register(i));
    let op = match ins.code() {
        Code::Clzeroq => match zero_loop(&mut decoder, ip) {
            Tail::Loop { limit, end } => {
                return Decoded {
                    op: Some(Op::ZeroLoop { limit }),
                    next: end,
                    short: false,
                };
            }
            Tail::Not => Some(Op::Clzero { addr32: false }),
            Tail::Short => {
                return Decoded {
                    op: Some(Op::Clzero { addr32: false }),
                    next,
                    short: true,
                };
            }
        },
        Code::Clzerod => Some(Op::Clzero { addr32: true }),
        Code::Rdpru => Some(Op::Rdpru),
        Code::Rdpid_r64 => gpr_number(ins.op0_register()).map(|reg| Op::Rdpid { reg }),
        Code::Monitorxq | Code::Monitorxd => Some(Op::Monitorx),
        Code::Mwaitx => Some(Op::Mwaitx),
        Code::Clwb_m8 if ins.op0_kind() == OpKind::Memory => Some(Op::Clwb {
            plain: matches!(
                bytes,
                [0x66, 0x0f, 0xae, ..] | [0x66, 0x40..=0x4f, 0x0f, 0xae, ..]
            ),
        }),
        Code::Extrq_xmm_imm8_imm8 => xmm(0).map(|dst| Op::Extrq {
            dst,
            field: Field::Immediate {
                len: ins.immediate8(),
                index: ins.immediate8_2nd(),
            },
        }),
        Code::Extrq_xmm_xmm => match (xmm(0), xmm(1)) {
            (Some(dst), Some(src)) => Some(Op::Extrq {
                dst,
                field: Field::Register(src),
            }),
            _ => None,
        },
        Code::Insertq_xmm_xmm_imm8_imm8 => match (xmm(0), xmm(1)) {
            (Some(dst), Some(src)) => Some(Op::Insertq {
                dst,
                src,
                field: Field::Immediate {
                    len: ins.immediate8(),
                    index: ins.immediate8_2nd(),
                },
            }),
            _ => None,
        },
        Code::Insertq_xmm_xmm => match (xmm(0), xmm(1)) {
            (Some(dst), Some(src)) => Some(Op::Insertq {
                dst,
                src,
                field: Field::Register(src),
            }),
            _ => None,
        },
        Code::Jmp_rel8_64
            if ins.len() == 2 && CLWB_LEN.contains(&ins.near_branch_target().wrapping_sub(ip)) =>
        {
            Some(Op::Replaced)
        }
        Code::Jmp_rel32_64 if ins.len() == 5 && in_stubs(ins.near_branch_target()) => {
            Some(Op::Replaced)
        }
        _ if bytes.starts_with(&[0x0f, 0x1f, 0x00]) || bytes.starts_with(&[0xf3, 0x90, 0x90]) => {
            Some(Op::Replaced)
        }
        _ => None,
    };
    Decoded { op, next, short }
}

/// What follows a `clzero`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tail {
    /// The zeroing loop, with its limit register's number and the address
    /// after its `jb`.
    Loop {
        limit: usize,
        end: u64,
    },
    Not,
    /// The bytes end before the loop could be told from other code.
    Short,
}

/// Whether the instructions after the `clzero` at `at` (the decoder is past
/// it) are the rest of the zeroing loop.
fn zero_loop(decoder: &mut Decoder<'_>, at: u64) -> Tail {
    // Each step decodes one instruction and checks it; the bytes running out
    // at any step leave the answer open.
    let mut next = || {
        let ins = decoder.decode();
        (decoder.last_error() != DecoderError::NoMoreBytes).then_some(ins)
    };
    let Some(add) = next() else {
        return Tail::Short;
    };
    let adds = matches!(
        add.code(),
        Code::Add_rm64_imm8 | Code::Add_rm64_imm32 | Code::Add_RAX_imm32
    ) && add.op0_kind() == OpKind::Register
        && add.op0_register() == Register::RAX
        && add.try_immediate(1).is_ok_and(|v| v == LINE);
    if !adds {
        return Tail::Not;
    }
    let Some(cmp) = next() else {
        return Tail::Short;
    };
    let limit = match cmp.code() {
        Code::Cmp_rm64_r64 | Code::Cmp_r64_rm64
            if cmp.op0_kind() == OpKind::Register
                && cmp.op1_kind() == OpKind::Register
                && cmp.op0_register() == Register::RAX
                && cmp.op1_register() != Register::RAX =>
        {
            gpr_number(cmp.op1_register())
        }
        _ => None,
    };
    let Some(limit) = limit else { return Tail::Not };
    let Some(jb) = next() else { return Tail::Short };
    if matches!(jb.code(), Code::Jb_rel8_64 | Code::Jb_rel32_64) && jb.near_branch_target() == at {
        Tail::Loop {
            limit,
            end: jb.next_ip(),
        }
    } else {
        Tail::Not
    }
}

/// A 64-bit general register's number in the encoding (RAX 0 to R15 15).
fn gpr_number(reg: Register) -> Option<usize> {
    reg.is_gpr64().then(|| reg.number())
}

/// An XMM register's number, for the 16 a context holds.
fn xmm_number(reg: Register) -> Option<usize> {
    (reg.is_xmm() && reg.number() < 16).then(|| reg.number())
}

/// The mask of a field of this length (six bits; 0 means 64).
fn field_mask(len: u8) -> u64 {
    match len & 63 {
        0 => u64::MAX,
        n => (1 << n) - 1,
    }
}

/// `extrq`: the field of `value` at `index`, moved down to bit 0 and
/// zero-extended. A field that runs past bit 63 gives the bits up to 63.
fn extrq(value: u64, len: u8, index: u8) -> u64 {
    (value >> (index & 63)) & field_mask(len)
}

/// `insertq`: `dst` with its field at `index` replaced by the low bits of
/// `src`. The bits of a field that would run past bit 63 are dropped.
fn insertq(dst: u64, src: u64, len: u8, index: u8) -> u64 {
    let mask = field_mask(len);
    let at = index & 63;
    (dst & !(mask << at)) | ((src & mask) << at)
}

/// A field's length and index as a register holds them: bits 5:0 and 13:8
/// of the quadword (`extrq`'s source's low one, `insertq`'s source's high
/// one).
fn field_of(control: u64) -> (u8, u8) {
    ((control & 63) as u8, ((control >> 8) & 63) as u8)
}

/// The arithmetic flags of `cmp a, b` (of `a - b`).
fn cmp_flags(a: u64, b: u64) -> u32 {
    let r = a.wrapping_sub(b);
    let mut flags = 0;
    if a < b {
        flags |= CF;
    }
    if (r as u8).count_ones().is_multiple_of(2) {
        flags |= PF;
    }
    if (a ^ b ^ r) & 0x10 != 0 {
        flags |= AF;
    }
    if r == 0 {
        flags |= ZF;
    }
    if r >> 63 != 0 {
        flags |= SF;
    }
    if ((a ^ b) & (a ^ r)) >> 63 != 0 {
        flags |= OF;
    }
    flags
}

/// A stretch of the zeroing loop's iterations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Run {
    /// Iterations run, 1 or more.
    iterations: u64,
    /// RAX after them.
    rax: u64,
    /// The arithmetic flags of the last one's `cmp`.
    flags: u32,
    /// That `cmp` found RAX below the limit: the loop goes on.
    more: bool,
}

/// The loop's next iterations from `rax`, `max` (1 or more) at most, as the
/// processor runs them: iteration k zeroes the line of `rax + 64k`, then
/// compares `rax + 64(k + 1)` with `limit`, going on while it is below. The
/// lines zeroed are the `iterations` lines from `rax`'s.
fn zero_loop_run(rax: u64, limit: u64, max: u64) -> Run {
    let start = u128::from(rax);
    let line = u128::from(LINE);
    // The iteration whose `cmp` first finds RAX not below, counted without
    // wrapping. RAX cannot wrap before it (a wrap passes every limit), only
    // at it: then the wrapped value is compared, as the processor does, and
    // the loop may go on from there.
    let until_end = (u128::from(limit).saturating_sub(start))
        .div_ceil(line)
        .max(1);
    let iterations = until_end.min(u128::from(max.max(1)));
    let after = (start + line * iterations) as u64;
    Run {
        iterations: iterations as u64,
        rax: after,
        flags: cmp_flags(after, limit),
        more: after < limit,
    }
}

/// Writable regions Windows named, remembered by a thread.
#[derive(Debug, Clone, Copy)]
struct Regions {
    /// Start, end, answers left (0: the slot is empty).
    slots: [(u64, u64, u32); 4],
    /// The slot the next region takes.
    next: usize,
}

impl Regions {
    const EMPTY: Regions = Regions {
        slots: [(0, 0, 0); 4],
        next: 0,
    };

    /// The end of a remembered region that holds `at`; each answer is one of
    /// the region's [`REGION_USES`].
    fn find(&mut self, at: u64) -> Option<u64> {
        let slot = self
            .slots
            .iter_mut()
            .find(|(start, end, uses)| *uses > 0 && *start <= at && at < *end)?;
        slot.2 -= 1;
        Some(slot.1)
    }

    fn remember(&mut self, start: u64, end: u64) {
        let i = self
            .slots
            .iter()
            .position(|s| s.2 == 0)
            .unwrap_or(self.next % self.slots.len());
        if let Some(slot) = self.slots.get_mut(i) {
            *slot = (start, end, REGION_USES);
        }
        self.next = (i + 1) % self.slots.len();
    }
}

/// Answers Windows gave a thread about the page after an instruction's: the
/// instruction's address, and whether that page is readable.
#[derive(Debug, Clone, Copy)]
struct Answers {
    slots: [Option<(u64, bool)>; 4],
    next: usize,
}

impl Answers {
    const EMPTY: Answers = Answers {
        slots: [None; 4],
        next: 0,
    };

    fn get(&self, at: u64) -> Option<bool> {
        self.slots
            .iter()
            .flatten()
            .find(|(a, _)| *a == at)
            .map(|(_, readable)| *readable)
    }

    fn put(&mut self, at: u64, readable: bool) {
        let i = self.next % self.slots.len();
        if let Some(slot) = self.slots.get_mut(i) {
            *slot = Some((at, readable));
        }
        self.next = (i + 1) % self.slots.len();
    }
}

#[cfg(windows)]
thread_local! {
    static REGIONS: std::cell::Cell<Regions> = const { std::cell::Cell::new(Regions::EMPTY) };
    static ANSWERS: std::cell::Cell<Answers> = const { std::cell::Cell::new(Answers::EMPTY) };
}

/// Exceptions handled (diagnostics).
#[cfg(windows)]
static EMULATED: AtomicU64 = AtomicU64::new(0);
/// Questions to Windows about memory (diagnostics).
#[cfg(windows)]
static QUERIES: AtomicU64 = AtomicU64::new(0);
/// Bytes the zeroing loops zeroed (diagnostics).
#[cfg(windows)]
static ZEROED: AtomicU64 = AtomicU64::new(0);
/// The kinds of [`Op`] logged once, by [`Op::kind`]'s bits.
#[cfg(windows)]
static LOGGED: AtomicU32 = AtomicU32::new(0);
/// A thread is replacing an instruction in place (see [`replace_within_word`]).
#[cfg(windows)]
static REPLACING: AtomicBool = AtomicBool::new(false);

/// Executable stub pools (`(base, used)`) and built per-site stubs (`(at, stub)`)
/// allocated within `jmp rel32` reach of patched `clzero` loops.
#[cfg(windows)]
struct StubStore {
    pools: Vec<(usize, usize)>,
    sites: Vec<(u64, u64)>,
}

#[cfg(windows)]
impl StubStore {
    const fn new() -> Self {
        Self {
            pools: Vec::new(),
            sites: Vec::new(),
        }
    }
}

#[cfg(windows)]
static STUBS: std::sync::Mutex<StubStore> = std::sync::Mutex::new(StubStore::new());
#[cfg(windows)]
const STUBS_LEN: usize = 64 << 10;
#[cfg(windows)]
const MAX_STUB_RESERVE: usize = 256;

/// Reads a default-enabled switch using [`larp_core::switch::on`] semantics
/// when the variable is set (`0`/`off`/`false`/`no`/empty turn it off; unset
/// stays on).
fn default_on(var: &str) -> bool {
    std::env::var_os(var).is_none_or(|_| larp_core::switch::on(var))
}

/// Whether `monitorx` and `mwaitx` are replaced with wait-free NOP/`pause`
/// sequences (`LARP_PATCH_WAITS=0` keeps emulating every execution).
pub fn patches_waits() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| default_on("LARP_PATCH_WAITS"))
}

/// Whether `clzero` zeroing loops are replaced with native plain stores
/// (`LARP_PATCH_CLZERO=0` keeps emulating).
pub fn patches_clzero() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| default_on("LARP_PATCH_CLZERO"))
}

/// True if `addr` lies inside one of our allocated stub pools.
/// Uses a blocking lock (nothing held under `STUBS` allocates or faults) so a
/// concurrent late-faulting thread never misses a valid stub due to contention.
#[cfg(any(windows, test))]
fn in_stubs(addr: u64) -> bool {
    #[cfg(windows)]
    {
        let store = STUBS.lock().unwrap_or_else(|e| e.into_inner());
        in_stubs_store(&store, addr)
    }
    #[cfg(not(windows))]
    {
        let _ = addr;
        false
    }
}

#[cfg(windows)]
fn in_stubs_store(store: &StubStore, addr: u64) -> bool {
    let addr = addr as usize;
    store
        .pools
        .iter()
        .any(|&(base, used)| addr >= base && addr < base + used)
}

#[cfg(not(any(windows, test)))]
fn in_stubs(_addr: u64) -> bool {
    false
}

/// `jmp rel32` from `at` to `to`, if reachable within signed 32-bit displacement.
#[cfg(any(windows, test))]
fn jmp_rel32(at: u64, to: u64) -> Option<[u8; 5]> {
    let rel = i32::try_from((to as i128) - (at as i128 + 5)).ok()?;
    let [a, b, c, d] = rel.to_le_bytes();
    Some([0xe9, a, b, c, d])
}

/// Builds a plain-store replacement stub at `stub` for a 12-byte `clzero` loop
/// at `at` (`clzero; add rax, 0x40; cmp rax, limit; jb at`), preserving every
/// register and arithmetic flag, then jumping back to `at + 12`.
/// Supports any GPR `limit` in `1..=15` except `4` (`RSP`, shifted by `push rcx`)
/// and both `0x39`/`0x3B` original comparison encodings.
#[cfg(any(windows, test))]
fn clzero_stub(at: u64, stub: u64, limit: usize) -> Option<Vec<u8>> {
    if limit == 0 || limit == 4 || limit >= 16 {
        return None;
    }
    let ext = u8::from(limit >= 8);
    let low = (limit & 7) as u8;
    let cmp = [0x48 | (ext << 2), 0x39, 0xc0 | (low << 3)];
    let mut code = vec![
        0x51, // push rcx
        0x48, 0x89, 0xc1, // mov rcx, rax
        0x48, 0x83, 0xe1, 0xc0, // and rcx, -64
    ];
    for k in 0u8..8 {
        code.extend([0x48, 0xc7, 0x41, k * 8, 0, 0, 0, 0]); // mov qword [rcx + 8*k], 0
    }
    code.push(0x59); // pop rcx
    code.extend([0x48, 0x83, 0xc0, 0x40]); // add rax, 0x40
    code.extend(cmp);
    let back = -(code.len() as i64 + 2);
    code.extend([0x72, i8::try_from(back).ok()? as u8]); // jb start
    let end = stub + code.len() as u64;
    code.extend(jmp_rel32(end, at + 12)?);
    Some(code)
}

/// Does the work of the instruction at `ctx.Rip` if it is one the console's
/// processor has and this one may lack. Returns -1
/// (`EXCEPTION_CONTINUE_EXECUTION`) when it did, `ctx` then holding the
/// state the instruction would have left; 0 when it did not, `ctx`
/// unchanged.
///
/// # Safety
/// `ctx` is the faulting thread's context, from the exception being dispatched.
#[cfg(windows)]
pub(crate) unsafe fn emulate(ctx: &mut CONTEXT) -> i32 {
    let rip = ctx.Rip;
    let mut bytes = [0u8; WINDOW];
    let room = (PAGE - (rip & (PAGE - 1))).min(WINDOW as u64) as usize;
    // SAFETY: `room` bytes from `Rip` stay inside its page, which the
    // processor fetched the instruction from.
    unsafe { std::ptr::copy_nonoverlapping(rip as *const u8, bytes.as_mut_ptr(), room) };
    let mut decoded = classify(bytes.get(..room).unwrap_or(&[]), rip);
    if decoded.short && room < WINDOW && next_page_readable(rip) {
        // SAFETY: the rest of the window lies in the page after `Rip`'s,
        // which Windows said is readable.
        unsafe { std::ptr::copy_nonoverlapping(rip as *const u8, bytes.as_mut_ptr(), WINDOW) };
        decoded = classify(&bytes, rip);
    }
    let Some(op) = decoded.op else { return 0 };
    // SAFETY: forwarded from the caller.
    if !unsafe { apply(ctx, op, decoded.next) } {
        return 0;
    }
    let (name, bit) = op.kind();
    if LOGGED.fetch_or(bit, Relaxed) & bit == 0 {
        tracing::debug!(
            at = format_args!("{rip:#x}"),
            "console instruction: emulating {name}"
        );
    }
    let count = EMULATED.fetch_add(1, Relaxed) + 1;
    if count >= REPORT_FROM && count.is_power_of_two() {
        tracing::debug!(
            emulated = count,
            memory_queries = QUERIES.load(Relaxed),
            zeroed_mib = ZEROED.load(Relaxed) >> 20,
            "console instructions"
        );
    }
    -1
}

/// Does `op`'s work on `ctx`, `next` the address after it. False when it
/// cannot be done (memory that may not be written), `ctx` then unchanged.
///
/// # Safety
/// As [`emulate`].
#[cfg(windows)]
unsafe fn apply(ctx: &mut CONTEXT, op: Op, next: u64) -> bool {
    match op {
        Op::Clzero { addr32 } => {
            let address = if addr32 {
                ctx.Rax & 0xffff_ffff
            } else {
                ctx.Rax
            };
            let line = address & !(LINE - 1);
            if writable_end(line).is_some() {
                // SAFETY: the line lies in a region Windows said is writable
                // (lines are aligned, regions are whole pages).
                unsafe { std::ptr::write_bytes(line as *mut u8, 0, LINE as usize) };
            } else if !unsafe { zero_through_fault(line) } {
                return false;
            }
        }
        Op::ZeroLoop { limit } => {
            let Some(limit_val) = gpr(ctx, limit).map(|r| *r) else {
                return false;
            };
            let rip = ctx.Rip;
            // SAFETY: forwarded from the caller.
            if !unsafe { zero(ctx, limit_val, next) } {
                return false;
            }
            if patches_clzero() && next.wrapping_sub(rip) == 12 {
                // SAFETY: `rip` is the 12-byte loop we just decoded and emulated.
                unsafe { patch_clzero_loop(rip, limit) };
            }
            return true;
        }
        Op::Rdpru => {
            // MPERF and APERF; any other register reads as zero.
            let value = if ctx.Rcx as u32 <= 1 {
                let mut count = 0i64;
                // SAFETY: writes the counter to a local.
                unsafe { QueryPerformanceCounter(&mut count) };
                count as u64
            } else {
                0
            };
            ctx.Rax = value & 0xffff_ffff;
            ctx.Rdx = value >> 32;
        }
        Op::Rdpid { reg } => {
            // SAFETY: no arguments; reads the thread's processor number.
            let processor = unsafe { GetCurrentProcessorNumber() };
            let Some(r) = gpr(ctx, reg) else { return false };
            *r = u64::from(processor);
        }
        Op::Monitorx => {
            if patches_waits() && next.wrapping_sub(ctx.Rip) == 3 {
                // SAFETY: 3-byte `monitorx` replaced atomically by a 3-byte NOP.
                let _ = unsafe { replace_within_word(ctx.Rip, &[0x0f, 0x1f, 0x00]) };
            }
        }
        Op::Mwaitx => {
            if patches_waits() && next.wrapping_sub(ctx.Rip) == 3 {
                // SAFETY: 3-byte `mwaitx` replaced atomically by `pause; nop`.
                let _ = unsafe { replace_within_word(ctx.Rip, &[0xf3, 0x90, 0x90]) };
            }
            std::hint::spin_loop();
        }
        Op::Clwb { plain } => {
            let len = next.saturating_sub(ctx.Rip) as usize;
            // SAFETY: the instruction's bytes, which the processor fetched.
            let replaced = unsafe { jump_over(ctx.Rip, len) };
            // One that stays faults at every execution, and the title
            // writes whole buffers back with a loop of them: the caller
            // does such a loop in one exception, so it is left to the
            // caller wherever the caller knows it: in its plain encoding,
            // with enough of the page left for the caller to read.
            if !replaced && plain && PAGE - (ctx.Rip & (PAGE - 1)) >= CALLER_READS {
                return false;
            }
        }
        Op::Extrq { dst, field } => {
            // SAFETY: an exception's context carries the XMM registers.
            let xmm = unsafe { &mut ctx.Anonymous.FltSave.XmmRegisters };
            let (len, index) = match field {
                Field::Immediate { len, index } => (len, index),
                Field::Register(src) => match xmm.get(src) {
                    Some(s) => field_of(s.Low),
                    None => return false,
                },
            };
            let Some(d) = xmm.get_mut(dst) else {
                return false;
            };
            *d = M128A {
                Low: extrq(d.Low, len, index),
                High: 0,
            };
        }
        Op::Insertq { dst, src, field } => {
            // SAFETY: as above.
            let xmm = unsafe { &mut ctx.Anonymous.FltSave.XmmRegisters };
            let Some(&s) = xmm.get(src) else { return false };
            let (len, index) = match field {
                Field::Immediate { len, index } => (len, index),
                Field::Register(_) => field_of(s.High as u64),
            };
            let Some(d) = xmm.get_mut(dst) else {
                return false;
            };
            *d = M128A {
                Low: insertq(d.Low, s.Low, len, index),
                High: 0,
            };
        }
        Op::Replaced => return true,
    }
    ctx.Rip = next;
    true
}

/// The zeroing loop at `ctx.Rip`, `end` the address after its `jb`: runs
/// it to its end, region by region, or until a line that may not be written
/// or [`ZERO_BUDGET`]; then `Rip` stays at the `clzero` and the loop goes on
/// from there (with a fault of the processor's own at a line it may not
/// write). False when not even the first line may be written.
///
/// # Safety
/// As [`emulate`].
#[cfg(windows)]
unsafe fn zero(ctx: &mut CONTEXT, limit: u64, end: u64) -> bool {
    let mut rax = ctx.Rax;
    let mut flags = None;
    let mut zeroed = 0u64;
    let mut done = false;
    while zeroed < ZERO_BUDGET {
        let line = rax & !(LINE - 1);
        let Some(region_end) = writable_end(line) else {
            // Committed `PAGE_READONLY` page (e.g., write-watch guard): zero one
            // line with a volatile store so the guard's VEH unprotects it.
            if !unsafe { zero_through_fault(line) } {
                break;
            }
            let run = zero_loop_run(rax, limit, 1);
            zeroed += LINE;
            rax = run.rax;
            flags = Some(run.flags);
            if !run.more {
                done = true;
                break;
            }
            continue;
        };
        let fits = region_end.saturating_sub(line) / LINE;
        let run = zero_loop_run(rax, limit, fits.min((ZERO_BUDGET - zeroed) / LINE));
        let bytes = run.iterations * LINE;
        // SAFETY: `run.iterations` lines from `line`'s, which fit in the
        // writable region that holds it.
        unsafe { std::ptr::write_bytes(line as *mut u8, 0, bytes as usize) };
        zeroed += bytes;
        rax = run.rax;
        flags = Some(run.flags);
        if !run.more {
            done = true;
            break;
        }
    }
    let Some(flags) = flags else { return false };
    ZEROED.fetch_add(zeroed, Relaxed);
    ctx.Rax = rax;
    ctx.EFlags = (ctx.EFlags & !ARITHMETIC) | flags;
    if done {
        ctx.Rip = end;
    }
    true
}

/// The general register of this number in `ctx`.
#[cfg(windows)]
fn gpr(ctx: &mut CONTEXT, number: usize) -> Option<&mut u64> {
    Some(match number {
        0 => &mut ctx.Rax,
        1 => &mut ctx.Rcx,
        2 => &mut ctx.Rdx,
        3 => &mut ctx.Rbx,
        4 => &mut ctx.Rsp,
        5 => &mut ctx.Rbp,
        6 => &mut ctx.Rsi,
        7 => &mut ctx.Rdi,
        8 => &mut ctx.R8,
        9 => &mut ctx.R9,
        10 => &mut ctx.R10,
        11 => &mut ctx.R11,
        12 => &mut ctx.R12,
        13 => &mut ctx.R13,
        14 => &mut ctx.R14,
        15 => &mut ctx.R15,
        _ => return None,
    })
}

/// What Windows says of the region that holds `at`.
#[cfg(windows)]
fn query(at: u64) -> Option<MEMORY_BASIC_INFORMATION> {
    QUERIES.fetch_add(1, Relaxed);
    // SAFETY: the structure is plain data, which VirtualQuery fills.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let size = std::mem::size_of::<MEMORY_BASIC_INFORMATION>();
    // SAFETY: asks about an address, any address, into a local.
    (unsafe { VirtualQuery(at as *const _, &mut info, size) } != 0).then_some(info)
}

/// The end of the writable region that holds `at`, or None if `at` may not
/// be written. Writable: committed, read-write or execute-read-write (a
/// caching modifier aside; a guard page is not). Asks Windows only when the
/// thread remembers no such region.
#[cfg(windows)]
fn writable_end(at: u64) -> Option<u64> {
    let remembered = REGIONS.try_with(|r| {
        let mut regions = r.get();
        let end = regions.find(at);
        r.set(regions);
        end
    });
    if let Ok(Some(end)) = remembered {
        return Some(end);
    }
    let info = query(at)?;
    let protect = info.Protect & !(PAGE_NOCACHE | PAGE_WRITECOMBINE);
    if info.State != MEM_COMMIT || (protect != PAGE_READWRITE && protect != PAGE_EXECUTE_READWRITE)
    {
        return None;
    }
    let start = info.BaseAddress as u64;
    let end = start.saturating_add(info.RegionSize as u64);
    let _ = REGIONS.try_with(|r| {
        let mut regions = r.get();
        regions.remember(start, end);
        r.set(regions);
    });
    Some(end)
}

/// Whether the page after the one holding `rip` is readable, asked once per
/// address and thread.
#[cfg(windows)]
fn next_page_readable(rip: u64) -> bool {
    if let Ok(Some(readable)) = ANSWERS.try_with(|a| a.get().get(rip)) {
        return readable;
    }
    let page = (rip & !(PAGE - 1)).wrapping_add(PAGE);
    let readable = query(page).is_some_and(|info| {
        let readable = [
            PAGE_READONLY,
            PAGE_READWRITE,
            PAGE_WRITECOPY,
            PAGE_EXECUTE_READ,
            PAGE_EXECUTE_READWRITE,
            PAGE_EXECUTE_WRITECOPY,
        ];
        info.State == MEM_COMMIT
            && info.Protect & PAGE_GUARD == 0
            && readable.contains(&(info.Protect & 0xff))
    });
    let _ = ANSWERS.try_with(|a| {
        let mut answers = a.get();
        answers.put(rip, readable);
        a.set(answers);
    });
    readable
}

/// Zeroes one 64-byte line with volatile stores when `writable_end` refused
/// a committed `PAGE_READONLY` page (e.g., `larp-gpu::watch`'s write-watch
/// guard, where the plain store raises an access violation for the guard's VEH
/// to handle and unprotect). Returns `false` without writing for `MEM_FREE`,
/// `MEM_RESERVE`, `PAGE_GUARD`, `PAGE_NOACCESS`, or execute-protected pages so
/// those remain unhandled faults at the title's address.
///
/// # Safety
/// `line` is 64-byte aligned and came from a faulting `clzero` instruction.
#[cfg(windows)]
unsafe fn zero_through_fault(line: u64) -> bool {
    let Some(info) = query(line) else {
        return false;
    };
    let base_protect = info.Protect & !(PAGE_NOCACHE | PAGE_WRITECOMBINE);
    if info.State != MEM_COMMIT
        || (info.Protect & PAGE_GUARD) != 0
        || base_protect != PAGE_READONLY
    {
        return false;
    }
    let ptr = line as *mut u64;
    // SAFETY: committed, non-guard `PAGE_READONLY` page; write-watch VEH handles
    // its watched blocks, and genuine read-only faults trigger an AV as hardware
    // `clzero` would.
    for i in 0..8 {
        unsafe { ptr.add(i).write_volatile(0) };
    }
    true
}

/// Releases an unused outside-the-lock stub pool reservation on drop.
#[cfg(windows)]
struct PoolGuard {
    base: Option<usize>,
    release: unsafe fn(usize),
}

#[cfg(windows)]
impl PoolGuard {
    fn new(base: usize, release: unsafe fn(usize)) -> Self {
        Self {
            base: Some(base),
            release,
        }
    }

    fn take(&mut self) -> Option<usize> {
        self.base.take()
    }
}

#[cfg(windows)]
impl Drop for PoolGuard {
    fn drop(&mut self) {
        if let Some(base) = self.base.take() {
            // SAFETY: `base` was reserved by the caller's allocator and never stored.
            unsafe { (self.release)(base) };
        }
    }
}

#[cfg(windows)]
unsafe fn virtual_free_pool(base: usize) {
    // SAFETY: `base` came from `VirtualAlloc(..., MEM_COMMIT | MEM_RESERVE, ...)`.
    let _ = unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
}

/// Walks `VirtualQuery` over `MEM_FREE` regions within `jmp rel32` reach of
/// `at` and allocates a 64 KiB `PAGE_EXECUTE_READ` stub pool (W^X at rest).
/// Runs outside the `STUBS` mutex so `in_stubs()` never blocks behind allocation.
#[cfg(windows)]
fn alloc_near(at: u64) -> Option<usize> {
    const GRAN: usize = 64 << 10;
    const SPAN: usize = 0x7000_0000;
    let base = (at as usize) & !(GRAN - 1);
    let min_addr = base.saturating_sub(SPAN).max(GRAN);
    let max_addr = base.saturating_add(SPAN);
    let try_alloc = |candidate: usize| -> Option<usize> {
        let aligned = candidate.next_multiple_of(GRAN);
        if aligned < min_addr || aligned.saturating_add(STUBS_LEN) > max_addr {
            return None;
        }
        // SAFETY: reserves and commits free virtual memory at an aligned free slot.
        let got = unsafe {
            VirtualAlloc(
                aligned as *const _,
                STUBS_LEN,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READ,
            )
        } as usize;
        (got != 0).then_some(got)
    };
    let mut cursor = base;
    while cursor < max_addr {
        let Some(info) = query(cursor as u64) else {
            break;
        };
        let region_end = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if info.State == MEM_FREE {
            let start = cursor.max(info.BaseAddress as usize).next_multiple_of(GRAN);
            if start.saturating_add(STUBS_LEN) <= region_end
                && let Some(got) = try_alloc(start)
            {
                return Some(got);
            }
        }
        if region_end <= cursor {
            break;
        }
        cursor = region_end;
    }
    let mut cursor = base;
    while cursor > min_addr {
        let probe = cursor.saturating_sub(GRAN);
        let Some(info) = query(probe as u64) else {
            break;
        };
        let region_base = info.BaseAddress as usize;
        let region_end = region_base.saturating_add(info.RegionSize);
        if info.State == MEM_FREE {
            let top = region_end.min(cursor) & !(GRAN - 1);
            if let Some(start) = top.checked_sub(STUBS_LEN)
                && start >= region_base
                && let Some(got) = try_alloc(start)
            {
                return Some(got);
            }
        }
        if region_base >= cursor {
            break;
        }
        cursor = region_base;
    }
    None
}

/// Temporarily makes only the new stub range RWX while copying, flushes the
/// instruction cache, and restores `PAGE_EXECUTE_READ` (W^X at rest).
///
/// # Safety
/// `stub..stub + code.len()` lies inside a `PAGE_EXECUTE_READ` stub pool.
#[cfg(windows)]
unsafe fn install_stub_code(stub: u64, code: &[u8]) -> bool {
    let mut old = 0;
    // SAFETY: unexecuted range inside our allocated stub pool.
    unsafe {
        if VirtualProtect(stub as *const _, code.len(), PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return false;
        }
        std::ptr::copy_nonoverlapping(code.as_ptr(), stub as *mut u8, code.len());
        let flushed = FlushInstructionCache(GetCurrentProcess(), stub as *const _, code.len()) != 0;
        let _ = VirtualProtect(stub as *const _, code.len(), PAGE_EXECUTE_READ, &mut old);
        flushed
    }
}

/// Core stub-pool allocator with injectable lock, allocator, and installer so
/// concurrent same-site and cross-site pool races are unit-testable.
#[cfg(windows)]
fn put_stub_in(
    mutex: &std::sync::Mutex<StubStore>,
    alloc: impl FnOnce(u64) -> Option<usize>,
    release: unsafe fn(usize),
    install: unsafe fn(u64, &[u8]) -> bool,
    at: u64,
    body: impl FnOnce(u64) -> Option<Vec<u8>>,
) -> Option<u64> {
    let reach = |place: usize| {
        jmp_rel32(at, place as u64).is_some()
            && jmp_rel32(at, (place + STUBS_LEN) as u64).is_some()
    };
    let needs_pool = {
        let store = mutex.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&(_, stub)) = store.sites.iter().find(|&&(site, _)| site == at) {
            return Some(stub);
        }
        !store
            .pools
            .iter()
            .any(|&(place, used)| reach(place) && used + MAX_STUB_RESERVE <= STUBS_LEN)
    };
    // Keep `PoolGuard` declared before `store` so any early return unlocks
    // `STUBS` before freeing an unused reservation.
    let mut fresh_pool = if needs_pool {
        Some(PoolGuard::new(alloc(at)?, release))
    } else {
        None
    };
    let mut store = mutex.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(_, stub)) = store.sites.iter().find(|&&(site, _)| site == at) {
        return Some(stub);
    }
    let existing_room = store
        .pools
        .iter()
        .position(|&(place, used)| reach(place) && used + MAX_STUB_RESERVE <= STUBS_LEN);
    let (room, pushed_fresh) = if let Some(room) = existing_room {
        (room, false)
    } else {
        let pool = fresh_pool.as_mut().and_then(PoolGuard::take)?;
        if !reach(pool) {
            // SAFETY: `pool` was just taken from `fresh_pool` and never stored.
            unsafe { release(pool) };
            return None;
        }
        store.pools.push((pool, 0));
        (store.pools.len() - 1, true)
    };
    let (place, used) = store.pools[room];
    let stub = (place + used) as u64;
    let rollback = |store: &mut StubStore| {
        if pushed_fresh
            && let Some((empty, _)) = store.pools.pop()
        {
            // SAFETY: empty newly pushed pool owned exclusively by this failed attempt.
            unsafe { release(empty) };
        }
    };
    let Some(code) = body(stub) else {
        rollback(&mut store);
        return None;
    };
    if used + code.len() > STUBS_LEN {
        rollback(&mut store);
        return None;
    }
    // SAFETY: `stub..stub + code.len()` lies in unused space of our stub pool.
    if !unsafe { install(stub, &code) } {
        rollback(&mut store);
        return None;
    }
    store.pools[room].1 = used + code.len().next_multiple_of(16);
    store.sites.push((at, stub));
    Some(stub)
}

/// Writes `body` into a `PAGE_EXECUTE_READ` stub pool reachable by `jmp rel32`
/// from `at`, reusing an already-built stub for `at` if one exists.
#[cfg(windows)]
fn put_stub(at: u64, body: impl FnOnce(u64) -> Option<Vec<u8>>) -> Option<u64> {
    put_stub_in(
        &STUBS,
        alloc_near,
        virtual_free_pool,
        install_stub_code,
        at,
        body,
    )
}

/// Replaces a 12-byte `clzero` loop at `at` with a 5-byte `jmp rel32` to a
/// plain-store stub when the jump fits inside a single aligned 8-byte word.
///
/// # Safety
/// `at` points to a live 12-byte `clzero` loop.
#[cfg(windows)]
unsafe fn patch_clzero_loop(at: u64, limit: usize) -> bool {
    if (at & 7) > 3
        || limit == 0
        || limit == 4
        || limit >= 16
        || REPLACING.load(std::sync::atomic::Ordering::Acquire)
    {
        return false;
    }
    // Skip allocation if another thread already patched `at` while we ran `zero()`.
    // SAFETY: `at` is the faulting `clzero` address (12-byte loop).
    if unsafe { std::slice::from_raw_parts(at as *const u8, 3) } != [0x0f, 0x01, 0xfc] {
        return false;
    }
    let Some(stub) = put_stub(at, |s| clzero_stub(at, s, limit)) else {
        return false;
    };
    let Some(jump) = jmp_rel32(at, stub) else {
        return false;
    };
    // SAFETY: 5-byte `jmp rel32` fits inside one aligned 8-byte word (`(at & 7) <= 3`).
    unsafe { replace_within_word(at, &jump) }
}

/// Atomically replaces `replacement.len()` bytes (1..=8) at `at` when they lie
/// within a single aligned 8-byte word, so concurrent threads see either the
/// old instruction or the new bytes whole, never a torn instruction.
///
/// # Safety
/// `replacement.len()` bytes at `at` are executable code of this process.
#[cfg(windows)]
unsafe fn replace_within_word(at: u64, replacement: &[u8]) -> bool {
    if replacement.is_empty() || replacement.len() > 8 {
        return false;
    }
    let word = at & !7;
    let offset = (at - word) as usize;
    if offset + replacement.len() > 8 {
        return false;
    }
    let shift = 8 * offset;
    let mut value = 0u64;
    let mut mask = 0u64;
    for (i, &b) in replacement.iter().enumerate() {
        value |= u64::from(b) << (shift + 8 * i);
        mask |= 0xffu64 << (shift + 8 * i);
    }
    if REPLACING.swap(true, std::sync::atomic::Ordering::Acquire) {
        return false;
    }
    let mut old = 0;
    // SAFETY: an aligned 8-byte word of code, temporarily made RWX for a single
    // atomic read-modify-write, then restored and flushed.
    let replaced = unsafe {
        let writable = VirtualProtect(word as *const _, 8, PAGE_EXECUTE_READWRITE, &mut old) != 0;
        if writable {
            let cell = AtomicU64::from_ptr(word as *mut u64);
            let mut prev = cell.load(Relaxed);
            while let Err(cur) = cell.compare_exchange_weak(
                prev,
                (prev & !mask) | value,
                Relaxed,
                Relaxed,
            ) {
                prev = cur;
            }
            VirtualProtect(word as *const _, 8, old, &mut old);
            FlushInstructionCache(GetCurrentProcess(), at as *const _, replacement.len());
        }
        writable
    };
    REPLACING.store(false, std::sync::atomic::Ordering::Release);
    replaced
}

/// Puts a short jump to the next instruction over the first two bytes of
/// the `len`-byte instruction at `at`, so that a `clwb` there does not fault
/// again. Another thread may be running the same code, so the two bytes
/// change in one atomic store, which it sees whole or not at all (one that
/// faulted before it finds the jump and resumes: [`Op::Replaced`]); that
/// needs them inside one aligned 8-byte word, as they are at seven addresses
/// of eight.
///
/// # Safety
/// `len` bytes at `at` are code of the process.
#[cfg(windows)]
unsafe fn jump_over(at: u64, len: usize) -> bool {
    // `EB rel8`: the displacement counts from the jump's end.
    let Some(Ok(displacement)) = len.checked_sub(2).map(i8::try_from) else {
        return false;
    };
    // SAFETY: forwarded from caller.
    unsafe { replace_within_word(at, &[0xeb, displacement as u8]) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clzero_stub_decodes_cleanly_and_jumps_past_loop() {
        let at = 0x1_4000_1000u64;
        let stub = 0x1_4010_0000u64;
        // `rcx` (1), `rdx` (2), `r8` (8), `r10` (10), `r15` (15).
        for limit in [1usize, 2, 8, 10, 15] {
            let code = clzero_stub(at, stub, limit).expect("valid limit register");
            let mut decoder = Decoder::with_ip(64, &code, stub, DecoderOptions::NONE);
            let mut last = iced_x86::Instruction::default();
            let mut count = 0;
            while decoder.can_decode() {
                last = decoder.decode();
                assert_eq!(decoder.last_error(), DecoderError::None);
                count += 1;
            }
            assert!(count >= 14);
            assert_eq!(last.code(), Code::Jmp_rel32_64);
            assert_eq!(last.near_branch_target(), at + 12);
        }
        // `RAX` (0), `RSP` (4), and out-of-range indices are rejected.
        assert!(clzero_stub(at, stub, 0).is_none());
        assert!(clzero_stub(at, stub, 4).is_none());
        assert!(clzero_stub(at, stub, 16).is_none());
    }

    #[test]
    fn classify_recognizes_zero_loop_both_cmp_opcodes_and_replaced_waits() {
        // `clzero; add rax, 0x40; cmp rax, rdx (39 / 3B); jb -12`
        let cmp_39 = [0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x48, 0x39, 0xd0, 0x72, 0xf4];
        let cmp_3b = [0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x48, 0x3b, 0xc2, 0x72, 0xf4];
        assert_eq!(
            classify(&cmp_39, 0x1000).op,
            Some(Op::ZeroLoop { limit: 2 })
        );
        assert_eq!(
            classify(&cmp_3b, 0x1000).op,
            Some(Op::ZeroLoop { limit: 2 })
        );
        let nop3 = [0x0f, 0x1f, 0x00, 0x90];
        let pause_nop = [0xf3, 0x90, 0x90, 0x90];
        assert_eq!(classify(&nop3, 0x1000).op, Some(Op::Replaced));
        assert_eq!(classify(&pause_nop, 0x1000).op, Some(Op::Replaced));
    }

    #[cfg(windows)]
    #[test]
    fn replace_within_word_rejects_cross_boundary_writes() {
        let mut buf = [0x90u8; 16];
        let base = buf.as_mut_ptr() as u64;
        let aligned = (base + 7) & !7;
        // 5 bytes starting at offset 4 would cross the 8-byte boundary.
        assert!(!unsafe { replace_within_word(aligned + 4, &[0xe9, 0, 0, 0, 0]) });
        // 3 bytes starting at offset 6 would cross the 8-byte boundary.
        assert!(!unsafe { replace_within_word(aligned + 6, &[0x0f, 0x1f, 0x00]) });
    }

    #[cfg(windows)]
    #[test]
    fn put_stub_reuses_site_sets_rx_protection_and_patch_executes_live() {
        let page = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4096,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            )
        } as *mut u8;
        assert!(!page.is_null());
        // Prefix 5 NOPs before aligned offset 8 holding the 12-byte loop using 0x3B cmp encoding:
        //   mov rax, rcx        (48 89 C8)
        //   5x nop              (90...)
        //   clzero              (0F 01 FC)
        //   add rax, 0x40       (48 83 C0 40)
        //   cmp rax, rdx (3B)   (48 3B C2)
        //   jb -12              (72 F4)
        //   ret                 (C3)
        let code: [u8; 21] = [
            0x48, 0x89, 0xc8, 0x90, 0x90, 0x90, 0x90, 0x90, 0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0,
            0x40, 0x48, 0x3b, 0xc2, 0x72, 0xf4, 0xc3,
        ];
        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), page, code.len());
            FlushInstructionCache(GetCurrentProcess(), page as *const _, code.len());
        }
        let loop_at = page as u64 + 8;
        assert!(unsafe { patch_clzero_loop(loop_at, 2) });
        let stub1 = put_stub(loop_at, |_| None).expect("reused stub");
        let stub2 = put_stub(loop_at, |_| None).expect("reused stub");
        assert_eq!(stub1, stub2);
        assert!(in_stubs(stub1));
        let info = query(stub1).expect("query stub");
        assert_eq!(info.Protect & 0xff, PAGE_EXECUTE_READ);
        let patched = unsafe { std::slice::from_raw_parts(loop_at as *const u8, 12) };
        assert_eq!(classify(patched, loop_at).op, Some(Op::Replaced));

        #[repr(align(64))]
        struct AlignedBuf([u8; 256]);
        let mut buf = AlignedBuf([0xAAu8; 256]);
        let start = buf.0.as_mut_ptr() as u64;
        let limit = start + 256;
        let f: extern "C" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(page) };
        let end_rax = f(start, limit);
        assert_eq!(end_rax, limit);
        assert!(buf.0.iter().all(|&b| b == 0));

        unsafe {
            VirtualFree(page as *mut _, 0, MEM_RELEASE);
        }
    }

    #[cfg(windows)]
    #[test]
    fn put_stub_releases_unused_pools_under_same_site_and_capacity_races() {
        use std::sync::{Barrier, Mutex};

        let target = (&STUBS as *const _ as usize) as u64;
        static RELEASES_LOG: Mutex<Vec<usize>> = Mutex::new(Vec::new());
        unsafe fn tracked_release(base: usize) {
            RELEASES_LOG.lock().unwrap().push(base);
            unsafe { virtual_free_pool(base) };
        }

        // 1. Same-site race: two threads both pass initial miss, allocate two pools,
        //    synchronize on a barrier, then race for `store`; loser must free its pool.
        let mutex = Mutex::new(StubStore::new());
        let allocated = Mutex::new(Vec::<usize>::new());
        let barrier = Barrier::new(2);
        RELEASES_LOG.lock().unwrap().clear();

        let (s1, s2) = std::thread::scope(|s| {
            let worker = || {
                put_stub_in(
                    &mutex,
                    |at| {
                        let p = alloc_near(at)?;
                        allocated.lock().unwrap().push(p);
                        barrier.wait();
                        Some(p)
                    },
                    tracked_release,
                    install_stub_code,
                    target,
                    |stub| clzero_stub(target, stub, 2),
                )
            };
            let h1 = s.spawn(worker);
            let h2 = s.spawn(worker);
            (h1.join().unwrap(), h2.join().unwrap())
        });
        assert_eq!(s1, s2);
        let s1 = s1.unwrap();
        let allocs = allocated.lock().unwrap();
        assert_eq!(allocs.len(), 2);
        let store = mutex.lock().unwrap();
        assert_eq!(store.pools.len(), 1, "winning pool only; duplicate pool released");
        assert_eq!(store.sites.len(), 1);
        let winner = store.pools[0].0;
        let loser = allocs.iter().copied().find(|&p| p != winner).unwrap();
        assert!(RELEASES_LOG.lock().unwrap().contains(&loser));
        let loser_info = query(loser as u64).expect("query released pool");
        assert_eq!(loser_info.State, MEM_FREE);
        assert!(in_stubs_store(&store, s1));
        drop(store);

        // 2. Cross-site race: two different nearby sites race when no pool exists;
        //    second entrant must reuse winner's new pool and release its own pool.
        RELEASES_LOG.lock().unwrap().clear();
        let mutex2 = Mutex::new(StubStore::new());
        let allocs2 = Mutex::new(Vec::<usize>::new());
        let barrier2 = Barrier::new(2);
        let (a1, a2) = std::thread::scope(|s| {
            let spawn_site = |site: u64| {
                put_stub_in(
                    &mutex2,
                    |at| {
                        let p = alloc_near(at)?;
                        allocs2.lock().unwrap().push(p);
                        barrier2.wait();
                        Some(p)
                    },
                    tracked_release,
                    install_stub_code,
                    site,
                    |stub| clzero_stub(site, stub, 2),
                )
            };
            let h1 = s.spawn(move || spawn_site(target));
            let h2 = s.spawn(move || spawn_site(target + 32));
            (h1.join().unwrap(), h2.join().unwrap())
        });
        assert!(a1.is_some() && a2.is_some() && a1 != a2);
        let store2 = mutex2.lock().unwrap();
        assert_eq!(store2.pools.len(), 1, "second site must reuse first thread's new pool");
        assert_eq!(store2.sites.len(), 2);
        let winner2 = store2.pools[0].0;
        let loser2 = allocs2.lock().unwrap().iter().copied().find(|&p| p != winner2).unwrap();
        assert_eq!(query(loser2 as u64).expect("query released").State, MEM_FREE);
        drop(store2);

        // 3. Installer failure rollback: brand-new empty pool is released instead of stranded.
        unsafe fn fail_install(_: u64, _: &[u8]) -> bool {
            false
        }
        let mutex3 = Mutex::new(StubStore::new());
        let mut p3 = 0usize;
        RELEASES_LOG.lock().unwrap().clear();
        let res3 = put_stub_in(
            &mutex3,
            |at| {
                p3 = alloc_near(at)?;
                Some(p3)
            },
            tracked_release,
            fail_install,
            target,
            |stub| clzero_stub(target, stub, 2),
        );
        assert!(res3.is_none());
        assert_eq!(mutex3.lock().unwrap().pools.len(), 0);
        assert_eq!(query(p3 as u64).expect("query rolled back pool").State, MEM_FREE);

        for &(base, _) in &mutex.lock().unwrap().pools {
            unsafe { virtual_free_pool(base) };
        }
        for &(base, _) in &mutex2.lock().unwrap().pools {
            unsafe { virtual_free_pool(base) };
        }
    }

    #[cfg(windows)]
    #[test]
    fn zero_through_fault_handles_guard_and_rejects_exec_and_noaccess() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use windows_sys::Win32::System::Memory::PAGE_NOACCESS;
        static GUARDED_PAGE: AtomicUsize = AtomicUsize::new(0);

        let mem = unsafe {
            VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
        } as *mut u8;
        assert!(!mem.is_null());

        let mut old = 0;
        assert_ne!(unsafe { VirtualProtect(mem as *const _, 4096, PAGE_NOACCESS, &mut old) }, 0);
        assert!(!unsafe { zero_through_fault(mem as u64) });

        assert_ne!(unsafe { VirtualProtect(mem as *const _, 4096, PAGE_EXECUTE_READ, &mut old) }, 0);
        assert!(!unsafe { zero_through_fault(mem as u64) });

        assert_ne!(
            unsafe { VirtualProtect(mem as *const _, 4096, PAGE_READONLY | PAGE_GUARD, &mut old) },
            0
        );
        assert!(!unsafe { zero_through_fault(mem as u64) });

        unsafe {
            assert_ne!(VirtualProtect(mem as *const _, 4096, PAGE_READWRITE, &mut old), 0);
            std::ptr::write_bytes(mem, 0xCC, 64);
            assert_ne!(VirtualProtect(mem as *const _, 4096, PAGE_READONLY, &mut old), 0);
        }
        GUARDED_PAGE.store(mem as usize, Ordering::Release);
        unsafe extern "system" fn unprotect_readonly(
            info: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS,
        ) -> i32 {
            let r = unsafe { &*(*info).ExceptionRecord };
            let page = GUARDED_PAGE.load(Ordering::Acquire);
            if r.ExceptionCode == windows_sys::Win32::Foundation::EXCEPTION_ACCESS_VIOLATION
                && r.NumberParameters >= 2
                && page != 0
                && (page..page + 4096).contains(&r.ExceptionInformation[1])
            {
                let mut prev = 0;
                if unsafe { VirtualProtect(page as *const _, 4096, PAGE_READWRITE, &mut prev) } != 0 {
                    return -1;
                }
            }
            0
        }
        let veh = unsafe {
            windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler(
                1,
                Some(unprotect_readonly),
            )
        };
        assert!(!veh.is_null());
        let ok = unsafe { zero_through_fault(mem as u64) };
        GUARDED_PAGE.store(0, Ordering::Release);
        unsafe {
            windows_sys::Win32::System::Diagnostics::Debug::RemoveVectoredExceptionHandler(veh);
        }
        assert!(ok);
        assert!(unsafe { std::slice::from_raw_parts(mem, 64) }.iter().all(|&b| b == 0));

        unsafe {
            VirtualFree(mem as *mut _, 0, MEM_RELEASE);
        }
    }
}
