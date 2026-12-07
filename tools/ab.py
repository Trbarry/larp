#!/usr/bin/env python3
"""Reads the A/B phases a run logged (LARP_AB, see crates/larp-gpu/src/ab.rs) and
says what each flag gained.

Usage: python3 -I tools/ab.py LOG [MIN_DRAWS_A_FRAME]

Each phase "bits B" is paired with the phase of the same cycle whose bits differ
by that flag only (the one next to it, a few seconds away, in the same scene).
For every flag, over the pairs:
  - the median ratio of the frame time with the flag on to the frame time with it
    off (gain in frames a second = 1 / ratio - 1), with a sign test and a 95 %
    interval (bootstrap over the pairs);
  - the same for the process's CPU time a frame.
Pairs whose draws a frame differ by more than 15 % (the scene moved) or that hold
fewer than 5 frames are left out. MIN_DRAWS_A_FRAME keeps the heavy scenes only.

A state that lasts longer than a phase (caches, residency) can run over into the
next phase: that brings the two sides closer (the gain is under-stated), it does
not make one up. For such a flag use phases of 10 to 12 s.
"""
import math
import random
import re
import statistics
import sys

LINE = re.compile(
    r"A/B test: phase (\d+) bits (\d+) on \[([^\]]*)\]: (\d+) frames, mean ([0-9.]+) ms, median ([0-9.]+), "
    r"p90 ([0-9.]+), ([0-9.]+) draws a frame(?:, cpu ([0-9.]+) ms a frame)?"
)


def read(path):
    phases = {}
    with open(path, errors="replace") as log:
        for raw in log:
            if "A/B test: phase" not in raw:
                continue
            m = LINE.search(re.sub(r"\x1b\[[0-9;]*m", "", raw))
            if m:
                phases[int(m.group(1))] = dict(
                    bits=int(m.group(2)),
                    on=m.group(3).split(),
                    frames=int(m.group(4)),
                    image=float(m.group(5)),
                    draws=float(m.group(8)),
                    cpu=float(m.group(9)) if m.group(9) else None,
                )
    return phases


def sign_test(n, fewer):
    """Two-sided sign test: p of a split at least as lopsided as `fewer` of `n`."""
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(max(fewer, n - fewer), n + 1)) / 2**n)


def interval(ratios, rng):
    """95 % interval of the median ratio, by resampling the pairs."""
    n = len(ratios)
    boot = sorted(statistics.median(rng.choices(ratios, k=n)) for _ in range(5000))
    return boot[125], boot[4874]


def main():
    path = sys.argv[1]
    least = float(sys.argv[2]) if len(sys.argv) > 2 else 0
    phases = read(path)
    names = {}
    for p in phases.values():
        b = p["bits"]
        if b and b & (b - 1) == 0 and len(p["on"]) == 1:
            names[b.bit_length() - 1] = p["on"][0]
    print("%d phases; flags: %s" % (len(phases), ", ".join("%d=%s" % kv for kv in sorted(names.items()))))
    rng = random.Random(1)
    for bit in range(max(names) + 1 if names else 0):
        image, cpu = [], []
        for n, p in phases.items():
            if p["bits"] >> bit & 1 == 0 or p["frames"] < 5 or p["draws"] < least:
                continue
            q = phases.get(n - (1 << bit))
            if not q or q["bits"] != p["bits"] ^ (1 << bit) or q["frames"] < 5 or q["draws"] < least:
                continue
            if min(p["draws"], q["draws"]) / max(p["draws"], q["draws"], 1) < 0.85:
                continue
            image.append(p["image"] / q["image"])
            if p["cpu"] and q["cpu"]:
                cpu.append(p["cpu"] / q["cpu"])
        name = names.get(bit, str(bit))
        if not image:
            print("%-28s no usable pair" % name)
            continue
        median = statistics.median(image)
        low, high = interval(image, rng)
        faster = sum(1 for x in image if x < 1)
        print(
            "%-28s %3d pairs; frames a second %+.1f %% (95 %% interval %+.1f to %+.1f %%); on faster in %d of %d, sign test p = %.4f"
            % (name, len(image), (1 / median - 1) * 100, (1 / high - 1) * 100, (1 / low - 1) * 100,
               faster, len(image), sign_test(len(image), faster))
        )
        if len(cpu) >= 5:
            low, high = interval(cpu, rng)
            lower = sum(1 for x in cpu if x < 1)
            print(
                "%-28s     CPU a frame %+.1f %% (95 %% interval %+.1f to %+.1f %%); on uses less in %d of %d, sign test p = %.4f"
                % ("", (statistics.median(cpu) - 1) * 100, (low - 1) * 100, (high - 1) * 100,
                   lower, len(cpu), sign_test(len(cpu), lower))
            )


if __name__ == "__main__":
    main()
