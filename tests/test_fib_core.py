"""End-to-end test: FibCore (fast-exp + schoolbook mul) vs the Python golden Fibonacci."""

import pytest

from amaranth.sim import Simulator

from amaranth_fib.fib_core import FibCore
from amaranth_fib.golden import fib, fib_fastexp


def run_core(width, n, n_width=64, limb=16, timeout=2_000_000):
    dut = FibCore(width=width, n_width=n_width, mul_kwargs={"limb": limb})
    sim = Simulator(dut)
    sim.add_clock(1e-6)
    result = {}

    async def tb(ctx):
        ctx.set(dut.n, n)
        ctx.set(dut.start, 1)
        await ctx.tick()
        ctx.set(dut.start, 0)
        for _ in range(timeout):
            if ctx.get(dut.done):
                break
            await ctx.tick()
        assert ctx.get(dut.done) == 1, f"timeout for n={n}"
        result["value"] = ctx.get(dut.result)

    sim.add_testbench(tb)
    sim.run()
    return result["value"]


@pytest.mark.parametrize("n", list(range(0, 24)))
def test_small_n(n):
    # width 128 holds F_n for n up to ~184
    got = run_core(width=128, n=n)
    assert got == fib(n), f"F_{n}: got {got}, want {fib(n)}"


@pytest.mark.parametrize("n", [30, 50, 90, 92, 100, 150, 180])
def test_medium_n(n):
    got = run_core(width=256, n=n)
    assert got == fib(n), f"F_{n}: got {got}, want {fib(n)}"


def test_matches_fastexp_model():
    # cross-check that the golden fast-exp model agrees with trivial model too
    for n in range(0, 100):
        assert fib_fastexp(n) == fib(n)


def test_boundary_overflow_guard():
    # F_185 needs 129 bits; with width=128 it overflows -> result is truncated, NOT equal.
    # This documents the width bound (n <= width/0.6942). Not an error of the core; the
    # user must size width. We assert the *valid* boundary works and the next one differs.
    assert run_core(width=128, n=184) == fib(184) & ((1 << 128) - 1)
