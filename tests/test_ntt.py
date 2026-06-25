"""Verify the hardware NTT unit against the golden model.

The hardware NTT runs the iterative Cooley-Tukey *stages* on whatever order the data is
loaded in. The golden ``ntt`` bit-reverses internally first. So to compare, we load the
hardware RAM in bit-reversed order and expect the same output the golden produces (which is
in natural order after its internal bit-reversal). We verify:

  * forward transform matches golden ntt(x, inverse=False)
  * inverse transform matches golden ntt(x, inverse=True)
  * forward then inverse roundtrips to the original (identity)
"""

import random

from amaranth.sim import Simulator

from amaranth_fib.ntt import NTT, _bit_reverse_table
from amaranth_fib.golden import ntt as golden_ntt, GOLDILOCKS


def _run_ntt(n, inverse, data_natural):
    """Load data (given in natural order) bit-reversed, run, read back natural order."""
    dut = NTT(n, inverse=inverse)
    sim = Simulator(dut)
    sim.add_clock(1e-6)
    brt = _bit_reverse_table(n)
    out = [None] * n

    async def tb(ctx):
        # load: hardware addr brt[i] gets data_natural[i]  -> RAM is bit-reversed order
        for i in range(n):
            ctx.set(dut.wr_en, 1)
            ctx.set(dut.wr_addr, brt[i])
            ctx.set(dut.wr_data, data_natural[i])
            await ctx.tick()
        ctx.set(dut.wr_en, 0)
        # run
        ctx.set(dut.start, 1)
        await ctx.tick()
        ctx.set(dut.start, 0)
        for _ in range(n * n * 8 + 1000):
            if ctx.get(dut.done):
                break
            await ctx.tick()
        assert ctx.get(dut.done) == 1, "NTT timeout"
        # read back natural order
        for i in range(n):
            ctx.set(dut.rd_addr, i)
            await ctx.tick()
            out[i] = ctx.get(dut.rd_data)

    sim.add_testbench(tb)
    sim.run()
    return out


def test_forward_small():
    for n in (2, 4, 8, 16):
        rng = random.Random(n)
        data = [rng.randrange(GOLDILOCKS) for _ in range(n)]
        got = _run_ntt(n, False, data)
        want = golden_ntt(data, inverse=False)
        assert got == want, (n, got, want)


def test_inverse_small():
    for n in (2, 4, 8, 16):
        rng = random.Random(n + 100)
        data = [rng.randrange(GOLDILOCKS) for _ in range(n)]
        got = _run_ntt(n, True, data)
        want = golden_ntt(data, inverse=True)
        assert got == want, (n, got, want)


def test_roundtrip_identity():
    for n in (4, 8, 16, 32):
        rng = random.Random(n + 7)
        data = [rng.randrange(GOLDILOCKS) for _ in range(n)]
        fwd = _run_ntt(n, False, data)
        # feed forward output (natural order) back through inverse
        back = _run_ntt(n, True, fwd)
        assert back == data, (n, data, back)
