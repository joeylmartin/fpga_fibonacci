"""Verify the NTT bignum multiplier (NttMul) vs Python golden — value and digit-exact."""

import random

import pytest

from amaranth.sim import Simulator

from amaranth_fib.ntt_mul import NttMul
from amaranth_fib.golden import ntt_mul as golden_ntt_mul


def run_mul(width, base_bits, a, b, timeout=200_000):
    dut = NttMul(width, base_bits=base_bits)
    sim = Simulator(dut)
    sim.add_clock(1e-6)
    out = {}

    async def tb(ctx):
        ctx.set(dut.a, a)
        ctx.set(dut.b, b)
        ctx.set(dut.start, 1)
        await ctx.tick()
        ctx.set(dut.start, 0)
        for _ in range(timeout):
            if ctx.get(dut.done):
                break
            await ctx.tick()
        assert ctx.get(dut.done) == 1, f"timeout a={a} b={b}"
        out["r"] = ctx.get(dut.result)

    sim.add_testbench(tb)
    sim.run()
    return out["r"]


@pytest.mark.parametrize("width,base_bits", [(64, 16), (128, 16), (128, 8)])
def test_ntt_mul_random(width, base_bits):
    mask = (1 << width) - 1
    rng = random.Random(width * 31 + base_bits)
    # keep products within width so truncation doesn't hide errors
    half = width // 2
    cases = [(0, 0), (1, 1), (1, 0), ((1 << half) - 1, (1 << half) - 1)]
    cases += [(rng.randrange(1 << half), rng.randrange(1 << half)) for _ in range(20)]
    for a, b in cases:
        got = run_mul(width, base_bits, a, b)
        assert got == ((a * b) & mask), (a, b, got, (a * b) & mask)
        # golden agreement at the chosen base
        g = golden_ntt_mul(a, b, base=1 << base_bits).product
        assert (g & mask) == got, (a, b, g & mask, got)


def test_ntt_mul_full_width_no_overflow():
    # operands whose product just fits in width
    width, base_bits = 128, 16
    a = (1 << 64) - 1
    b = (1 << 60) - 1
    got = run_mul(width, base_bits, a, b)
    assert got == (a * b) & ((1 << width) - 1)
