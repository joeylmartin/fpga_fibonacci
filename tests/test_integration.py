"""Stage-3 integration: FibCore driven by the NTT multiplier, vs the golden Fibonacci."""

import pytest

from amaranth.sim import Simulator

from amaranth_fib.fib_core import FibCore
from amaranth_fib.ntt_mul import NttMul
from amaranth_fib.golden import fib


def run_ntt_core(width, n, base_bits=16, timeout=8_000_000):
    dut = FibCore(width=width, n_width=64, mul_factory=NttMul,
                  mul_kwargs={"base_bits": base_bits})
    sim = Simulator(dut)
    sim.add_clock(1e-6)
    out = {}

    async def tb(ctx):
        ctx.set(dut.n, n)
        ctx.set(dut.start, 1)
        await ctx.tick()
        ctx.set(dut.start, 0)
        for _ in range(timeout):
            if ctx.get(dut.done):
                break
            await ctx.tick()
        assert ctx.get(dut.done) == 1, f"timeout n={n}"
        out["r"] = ctx.get(dut.result)

    sim.add_testbench(tb)
    sim.run()
    return out["r"]


@pytest.mark.parametrize("n", [0, 1, 2, 3, 7, 10, 20, 50, 90, 92, 128, 180, 184])
def test_ntt_core_matches_golden(n):
    got = run_ntt_core(128, n)
    assert got == fib(n) & ((1 << 128) - 1), f"F_{n}"


def test_ntt_core_wide():
    # width 256 holds F_n up to ~369; check a value past the 128-bit boundary
    got = run_ntt_core(256, 300)
    assert got == fib(300)
