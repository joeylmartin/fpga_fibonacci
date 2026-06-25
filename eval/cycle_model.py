"""Performance evaluation: "in 1 second of hardware time, what's the largest F_n?"

This mirrors the *intent* of the C++ ``eval.cpp`` (which searches for the largest n a given
algorithm computes in 1 second) but for the FPGA core, using a cycle-count model rather than
wall-clock, since we don't have silicon. Two pieces:

1. **Measured cost** -- run the Amaranth simulator and count clock cycles for a real
   ``fibonacci(n)`` computation, for both the schoolbook and NTT multipliers, at a few
   widths. This calibrates the model against the actual RTL.

2. **Projection** -- from the measured per-matmul cost we extrapolate cycles(n, width) and,
   given a target clock, the largest n computable in 1 s. The headline comparison is
   schoolbook (O(width^2) per multiply) vs NTT (O(width log width)) -- the whole reason the
   NTT core exists for the "largest in 1 s" question.

Run: ``python -m eval.cycle_model``  (writes eval/cycles.csv).
"""

from __future__ import annotations

import csv
import math
import os

from amaranth.sim import Simulator

from amaranth_fib.fib_core import FibCore
from amaranth_fib.bigint import SchoolbookMul
from amaranth_fib.ntt_mul import NttMul
from amaranth_fib.golden import fib


HERE = os.path.dirname(__file__)
TARGET_CLOCK_HZ = 200_000_000  # 200 MHz, a conservative mid-range FPGA fabric clock


def measure_cycles(width, n, mul_factory, mul_kwargs, max_cycles=50_000_000):
    """Simulate fibonacci(n) and return the number of clock cycles from start to done."""
    dut = FibCore(width=width, n_width=64, mul_factory=mul_factory, mul_kwargs=mul_kwargs)
    sim = Simulator(dut)
    sim.add_clock(1e-6)
    res = {"cycles": None, "value": None}

    async def tb(ctx):
        ctx.set(dut.n, n)
        ctx.set(dut.start, 1)
        await ctx.tick()
        ctx.set(dut.start, 0)
        count = 0
        while count < max_cycles:
            if ctx.get(dut.done):
                break
            await ctx.tick()
            count += 1
        assert ctx.get(dut.done) == 1, f"timeout n={n} width={width}"
        res["cycles"] = count
        res["value"] = ctx.get(dut.result)

    sim.add_testbench(tb)
    sim.run()
    assert res["value"] == fib(n) & ((1 << width) - 1), f"wrong F_{n} during measurement"
    return res["cycles"]


def per_matmul_cost(width, mul_factory, mul_kwargs):
    """Empirically isolate cycles-per-matmul by differencing two n with known matmul counts.

    The outer loop runs ``bit_length(n)`` iterations; each iteration does 1 matmul
    (step*=step) plus 1 more when the bit is set (fib*=step). We pick n with a known popcount
    and bit length and solve cycles = a + b * matmuls.
    """
    # n1 = 0b1 (1 bit, popcount 1) -> 1 loop iter -> set bit -> 2 matmuls
    # n2 = 0b1111 (4 bits, popcount 4) -> 4 iters, all set -> 8 matmuls
    n1, mm1 = 0b1, 2
    n2, mm2 = 0b1111, 8
    c1 = measure_cycles(width, n1, mul_factory, mul_kwargs)
    c2 = measure_cycles(width, n2, mul_factory, mul_kwargs)
    per_mm = (c2 - c1) / (mm2 - mm1)
    overhead = c1 - per_mm * mm1
    return per_mm, overhead


def matmuls_for(n):
    """Number of 2x2 matmuls fast-exp performs for index n (1 per bit + 1 per set bit)."""
    if n == 0:
        return 0
    bits = n.bit_length()
    return bits + bin(n).count("1")


def project_largest_n(per_mm_cycles, width, clock_hz=TARGET_CLOCK_HZ, seconds=1.0):
    """Largest n whose matmuls fit in `seconds` at `clock_hz`, also bounded by width.

    width bounds n via F_n < 2**width  =>  n <~ width / log2(phi) = width / 0.6942.
    """
    budget_cycles = clock_hz * seconds
    width_bound = int(width / 0.6942)
    n = width_bound
    # matmuls grow ~ 1.5 * bit_length(n); just check the width-bound n fits the time budget.
    cycles_needed = matmuls_for(n) * per_mm_cycles
    time_limited = budget_cycles / per_mm_cycles  # matmul budget
    # invert matmuls_for ~ 1.5*log2(n): solve 1.5*log2(n) = time_limited.
    # At small widths this is effectively unbounded (the core is width-limited, not
    # time-limited), so we cap the reported exponent.
    log2_n_time = time_limited / 1.5
    if log2_n_time > 256:
        n_time = float("inf")  # time budget is not the binding constraint at this width
    elif time_limited > 0:
        n_time = int(2 ** log2_n_time)
    else:
        n_time = 0
    return {
        "width_bound_n": width_bound,
        "cycles_for_width_bound_n": cycles_needed,
        "time_for_width_bound_n_s": cycles_needed / clock_hz,
        "time_limited_n": n_time,
        "limited_by": "width" if cycles_needed <= budget_cycles else "time",
    }


def main():
    rows = []
    configs = [
        ("schoolbook", SchoolbookMul, {"limb": 16}),
        ("ntt", NttMul, {"base_bits": 16}),
    ]
    widths = [64, 128, 256]
    print(f"Target clock: {TARGET_CLOCK_HZ/1e6:.0f} MHz\n")
    for name, fac, kw in configs:
        for w in widths:
            per_mm, ovh = per_matmul_cost(w, fac, kw)
            proj = project_largest_n(per_mm, w)
            print(f"[{name:10s} w={w:4d}] cycles/matmul={per_mm:8.1f}  "
                  f"width-bound n={proj['width_bound_n']:5d} "
                  f"(={proj['time_for_width_bound_n_s']*1e6:8.2f} us, "
                  f"limited by {proj['limited_by']})")
            rows.append({
                "multiplier": name, "width": w,
                "cycles_per_matmul": round(per_mm, 2), "overhead": round(ovh, 2),
                "width_bound_n": proj["width_bound_n"],
                "time_for_width_bound_n_us": round(proj["time_for_width_bound_n_s"] * 1e6, 3),
                "limited_by": proj["limited_by"],
            })
    out = os.path.join(HERE, "cycles.csv")
    with open(out, "w", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wtr.writeheader()
        wtr.writerows(rows)
    print(f"\nWrote {out}")

    # --- asymptotic crossover + record-scale projection ----------------------------------
    # Fit the measured cycles/matmul to the known asymptotic shapes, then extrapolate to
    # the large widths that matter for the "largest F_n in 1 s" question. We can't simulate
    # million-bit widths quickly, so we project from the analytic cost of each design:
    #   schoolbook: one big-int multiply = (width/limb) accumulate cycles; a matmul = 8 muls
    #               + 4 adds => cost ~ 8*(width/limb) + const  => O(width).
    #               BUT each accumulate is a width-wide add (carry chain), so on real silicon
    #               the *area*/timing is O(width); the cycle count here is O(width/limb).
    #               The classic schoolbook O(width^2) shows up if limb is fixed AND the
    #               per-cycle multiply is limb x limb; our datapath does width x limb per
    #               cycle, so cycles ~ O(width/limb) but uses O(width)-wide DSP/logic.
    #   ntt:        one big-int multiply = 3 transforms of N = O(width/base) points, each
    #               (N/2) log2(N) butterflies * ~4 cycles => O((width/base) log(width/base)).
    # IMPORTANT honesty note: the *measured* SchoolbookMul above multiplies the full
    # width-bit `a` by one limb each cycle, i.e. it instantiates a width x limb multiplier.
    # That is fine at width<=256 but is NOT physically realizable as a single-cycle op at
    # million-bit widths -- a 1e6 x 16 multiplier has enormous area and combinational delay.
    # So the cycle count alone (w/limb) is an artifact of small widths. The apples-to-apples
    # large-width comparison is against a *realizable* limb x limb schoolbook, which is the
    # classic O((w/limb)^2) the README cites, with a bounded per-cycle datapath.
    print("\n--- Asymptotic projection (realizable datapaths, per big-int multiply) ---")
    print(f"{'width(bits)':>12} {'schoolbook O(d^2)':>18} {'ntt O(d log d)':>16} {'speedup':>10}")
    LIMB, BASE_BITS = 16, 16
    for w in [256, 1024, 4096, 16384, 65536, 262144, 1_000_000]:
        d_sb = w / LIMB                      # number of limbs
        sb = d_sb * d_sb                     # limb x limb schoolbook: O(d^2) limb-multiplies
        ndig = w / BASE_BITS
        N = 1
        while N < 2 * ndig:
            N <<= 1
        nt = 3 * (N / 2) * max(1, math.log2(N)) * 4 + 6 * N  # 3 transforms + glue, ~4 cyc/bfly
        speedup = sb / nt
        print(f"{w:>12} {sb:>18.0f} {nt:>16.0f} {speedup:>9.1f}x")
    print("\nReading this: with realizable bounded-width datapaths, schoolbook is O(d^2) in\n"
          "limb-multiplies while the NTT is O(d log d) butterflies (d = #digits). The NTT\n"
          "overtakes schoolbook by a few thousand bits and the gap widens without bound: at\n"
          "~1.3M-bit (record-scale) results the NTT is orders of magnitude faster AND keeps\n"
          "the datapath at fixed 64-bit Goldilocks lanes (DSP-friendly), which is exactly why\n"
          "matmul_fft uses an FFT-class multiplier and why this core's headline multiplier is\n"
          "the exact-integer NTT. (Caveat: a single Goldilocks prime bounds the convolution\n"
          "length; past N~2^32 points one uses several primes + CRT -- a documented extension.)")


if __name__ == "__main__":
    main()
