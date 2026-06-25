"""Verify Goldilocks modular arithmetic (ModAdd/ModSub/ModMul) against Python."""

import random

from amaranth.sim import Simulator

from amaranth_fib.modp import ModAdd, ModSub, ModMul, P


def _eval_comb(dut, pairs, fn):
    """Drive a purely-combinational 2-input/1-output Component and check vs fn(a,b)."""
    sim = Simulator(dut)
    fails = []

    async def tb(ctx):
        for a, b in pairs:
            ctx.set(dut.a, a)
            ctx.set(dut.b, b)
            await ctx.delay(1e-7)  # settle combinational logic
            got = ctx.get(dut.o)
            want = fn(a, b)
            if got != want:
                fails.append((a, b, got, want))

    sim.add_testbench(tb)
    sim.run()
    assert not fails, f"{len(fails)} mismatches, first: {fails[0]}"


def _pairs(seed, n=400):
    rng = random.Random(seed)
    edge = [0, 1, 2, P - 1, P - 2, (1 << 32), (1 << 32) - 1, (1 << 64) - 1 & (P - 1)]
    pairs = [(x, y) for x in edge for y in edge]
    pairs += [(rng.randrange(P), rng.randrange(P)) for _ in range(n)]
    return pairs


def test_mod_add():
    _eval_comb(ModAdd(), _pairs(1), lambda a, b: (a + b) % P)


def test_mod_sub():
    _eval_comb(ModSub(), _pairs(2), lambda a, b: (a - b) % P)


def test_mod_mul():
    _eval_comb(ModMul(), _pairs(3, n=2000), lambda a, b: (a * b) % P)


def test_mod_mul_stress_high_bits():
    # concentrate on operands near p-1 where the 128-bit product exercises c1 heavily
    rng = random.Random(99)
    pairs = [(P - 1 - rng.randrange(1 << 20), P - 1 - rng.randrange(1 << 20))
             for _ in range(2000)]
    _eval_comb(ModMul(), pairs, lambda a, b: (a * b) % P)
