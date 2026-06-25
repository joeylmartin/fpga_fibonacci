"""Unit tests for the big-integer primitives (BigAdd, SchoolbookMul) vs Python golden."""

import random

import pytest

from amaranth.sim import Simulator

from amaranth_fib.bigint import BigAdd, SchoolbookMul


def _run(dut, tb):
    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()


@pytest.mark.parametrize("width", [16, 32, 64, 128])
def test_bigadd(width):
    dut = BigAdd(width)
    mask = (1 << width) - 1
    rng = random.Random(width)
    cases = [(0, 0), (1, 0), (mask, 1), (mask, mask)]
    cases += [(rng.randrange(1 << width), rng.randrange(1 << width)) for _ in range(40)]

    async def tb(ctx):
        for a, b in cases:
            ctx.set(dut.a, a)
            ctx.set(dut.b, b)
            ctx.set(dut.start, 1)
            await ctx.tick()
            ctx.set(dut.start, 0)
            # output registered: valid on the tick after start
            assert ctx.get(dut.done) == 1
            got = ctx.get(dut.sum_o)
            carry = ctx.get(dut.carry)
            assert got == ((a + b) & mask), (a, b, got)
            assert carry == ((a + b) >> width), (a, b, carry)

    _run(dut, tb)


@pytest.mark.parametrize("width,limb", [(16, 8), (32, 16), (64, 16), (128, 16)])
def test_schoolbook_mul(width, limb):
    dut = SchoolbookMul(width, limb=limb)
    mask = (1 << width) - 1
    rng = random.Random(width * 7 + limb)
    cases = [(0, 0), (1, 1), (mask, 1), (mask, mask), (mask, 0)]
    cases += [(rng.randrange(1 << width), rng.randrange(1 << width)) for _ in range(30)]

    async def tb(ctx):
        for a, b in cases:
            ctx.set(dut.a, a)
            ctx.set(dut.b, b)
            ctx.set(dut.start, 1)
            await ctx.tick()
            ctx.set(dut.start, 0)
            # wait for done (bounded)
            for _ in range(width // limb + 8):
                if ctx.get(dut.done):
                    break
                await ctx.tick()
            assert ctx.get(dut.done) == 1, (a, b, "no done")
            got = ctx.get(dut.result)
            assert got == ((a * b) & mask), (a, b, got, (a * b) & mask)
            await ctx.tick()  # let done fall

    _run(dut, tb)
