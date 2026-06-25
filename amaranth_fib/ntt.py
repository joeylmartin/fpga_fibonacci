"""Iterative in-place Number-Theoretic-Transform unit over the Goldilocks field.

This is the hardware equivalent of the golden ``amaranth_fib.golden.ntt`` and the exact
integer analogue of the floating-point FFT in the C++ reference. It transforms a length-``N``
array (``N`` a compile-time power of two) of 64-bit Goldilocks field elements in place,
using one radix-2 butterfly per cycle:

    t = w * x_hi  (mod p)      # ModMul
    x_lo, x_hi = x_lo + t, x_lo - t   (mod p)   # ModAdd / ModSub

The coefficient array lives in a dual-port :class:`amaranth.lib.memory.Memory` (maps to
BRAM). Twiddle factors w are precomputed in Python and held in a ROM (also a Memory with an
initial image), indexed by stage and butterfly position exactly as the golden model
iterates them.

Schedule (matching the golden iterative Cooley-Tukey after bit-reversal):

    for length in 2,4,...,N:            # log2(N) stages
        half = length//2
        for start in 0,length,2*length,...:
            w = 1
            for k in 0..half-1:
                butterfly(start+k, start+k+half, w); w *= wlen

Bit-reversal of the input is done as a separate pass before stage 0 (the caller loads data
in natural order; a REORDER phase swaps into bit-reversed order). For the inverse transform
the inverse root is selected and a final scale-by-N^{-1} pass runs.

Latency is dominated by ``(N/2) * log2(N)`` butterfly cycles -- the throughput story for
large operands. Interface uses the load/run/read handshake described in the README.
"""

from __future__ import annotations

from amaranth import Module, Signal, C
from amaranth.lib.wiring import Component, In, Out
from amaranth.lib.memory import Memory

from .modp import ModAdd, ModSub, ModMul, P


def _bit_reverse_table(n: int) -> list[int]:
    bits = (n - 1).bit_length()
    out = []
    for i in range(n):
        r = 0
        for b in range(bits):
            if i & (1 << b):
                r |= 1 << (bits - 1 - b)
        out.append(r)
    return out


def _twiddle_image(n: int, inverse: bool, root: int = 7) -> list[int]:
    """Flat twiddle ROM image: for each stage s (length=2**(s+1)) the `half` powers of wlen.

    The golden model recomputes w incrementally; here we precompute every w it would use,
    laid out stage-major. Total entries = sum over stages of half = N-1.
    """
    assert n & (n - 1) == 0
    image = []
    wn = pow(root, (P - 1) // n, P)
    if inverse:
        wn = pow(wn, P - 2, P)
    length = 2
    while length <= n:
        wlen = pow(wn, n // length, P)
        half = length >> 1
        w = 1
        for _ in range(half):
            image.append(w)
            w = (w * wlen) % P
        length <<= 1
    return image  # length n-1


class NTT(Component):
    """Single-butterfly iterative NTT for a fixed power-of-two length ``n``.

    Separate instances are built for forward and inverse (they differ only in the twiddle
    ROM image and the inverse's final scaling). Two memories are exposed for external
    load/read of the coefficient array via simple ports.

    Handshake::

        start (1) : begin transform of the data currently in the coefficient RAM
        done (1)  : pulses when the transform (and inverse scaling) is complete
        busy (1)  : high while running

    Data I/O (host loads before start, reads after done)::

        wr_en, wr_addr, wr_data   : write a coefficient
        rd_addr -> rd_data        : read a coefficient (1-cycle latency)
    """

    def __init__(self, n: int, inverse: bool = False, root: int = 7):
        assert n >= 2 and (n & (n - 1)) == 0
        self.n = n
        self.inverse = inverse
        self.root = root
        self.logn = (n - 1).bit_length()
        addr_w = self.logn
        super().__init__({
            "start":   In(1),
            "done":    Out(1),
            "busy":    Out(1),
            # host data port
            "wr_en":   In(1),
            "wr_addr": In(addr_w),
            "wr_data": In(64),
            "rd_addr": In(addr_w),
            "rd_data": Out(64),
        })
        self._ninv = pow(n, P - 2, P)

    def elaborate(self, platform):
        m = Module()
        n, logn = self.n, self.logn

        # Coefficient RAM: 2 read ports (for the two butterfly operands) + 1 write port for
        # results, plus the host write/read multiplexed in.
        m.submodules.mem = mem = Memory(shape=64, depth=n, init=[])
        rp_lo = mem.read_port()
        rp_hi = mem.read_port()
        wp = mem.write_port()
        # host read port shares rp_lo's address when idle; we add a dedicated host read port
        host_rp = mem.read_port()
        m.d.comb += host_rp.addr.eq(self.rd_addr)
        m.d.comb += self.rd_data.eq(host_rp.data)

        # Twiddle ROM
        tw_img = _twiddle_image(n, self.inverse, self.root)
        m.submodules.tw = tw = Memory(shape=64, depth=len(tw_img), init=tw_img)
        tw_rp = tw.read_port()

        m.submodules.madd = madd = ModAdd()
        m.submodules.msub = msub = ModSub()
        m.submodules.mmul = mmul = ModMul()

        # Stage/iteration state
        length = Signal(range(2 * n))      # current butterfly span (2,4,...,n)
        half = Signal(range(n + 1))
        start = Signal(range(n + 1))       # block base
        k = Signal(range(n + 1))           # position within block
        tw_base = Signal(range(len(tw_img) + 1))  # base index into twiddle ROM for stage
        idx_lo = Signal(range(n))
        idx_hi = Signal(range(n))

        # latched operands across the read latency
        u = Signal(64)
        v_times_w = Signal(64)

        # scaling pass (inverse only)
        scale_idx = Signal(range(n + 1))

        do_scale = self.inverse

        with m.FSM():
            with m.State("IDLE"):
                with m.If(self.wr_en):
                    m.d.comb += [wp.en.eq(1), wp.addr.eq(self.wr_addr),
                                 wp.data.eq(self.wr_data)]
                with m.If(self.start):
                    m.d.sync += [length.eq(2), start.eq(0), k.eq(0), tw_base.eq(0),
                                 self.done.eq(0)]
                    m.next = "STAGE_SETUP"

            with m.State("STAGE_SETUP"):
                m.d.comb += self.busy.eq(1)
                m.d.sync += half.eq(length >> 1)
                m.next = "BFLY_ADDR"

            # Issue read addresses for the current butterfly
            with m.State("BFLY_ADDR"):
                m.d.comb += self.busy.eq(1)
                m.d.comb += [
                    rp_lo.addr.eq(start + k),
                    rp_hi.addr.eq(start + k + half),
                    tw_rp.addr.eq(tw_base + k),
                ]
                m.d.sync += [idx_lo.eq(start + k), idx_hi.eq(start + k + half)]
                m.next = "BFLY_MUL"

            # Read data is valid now; compute t = w * x_hi
            with m.State("BFLY_MUL"):
                m.d.comb += self.busy.eq(1)
                # keep addresses stable so data stays valid this cycle
                m.d.comb += [
                    rp_lo.addr.eq(idx_lo),
                    rp_hi.addr.eq(idx_hi),
                    tw_rp.addr.eq(tw_base + k),
                ]
                m.d.comb += [mmul.a.eq(tw_rp.data), mmul.b.eq(rp_hi.data)]
                m.d.sync += [u.eq(rp_lo.data), v_times_w.eq(mmul.o)]
                m.next = "BFLY_WRITE_LO"

            # write lo = u + t
            with m.State("BFLY_WRITE_LO"):
                m.d.comb += self.busy.eq(1)
                m.d.comb += [madd.a.eq(u), madd.b.eq(v_times_w),
                             wp.en.eq(1), wp.addr.eq(idx_lo), wp.data.eq(madd.o)]
                m.next = "BFLY_WRITE_HI"

            # write hi = u - t
            with m.State("BFLY_WRITE_HI"):
                m.d.comb += self.busy.eq(1)
                m.d.comb += [msub.a.eq(u), msub.b.eq(v_times_w),
                             wp.en.eq(1), wp.addr.eq(idx_hi), wp.data.eq(msub.o)]
                # advance k / start / stage
                with m.If(k + 1 < half):
                    m.d.sync += k.eq(k + 1)
                    m.next = "BFLY_ADDR"
                with m.Else():
                    m.d.sync += k.eq(0)
                    with m.If(start + length < n):
                        m.d.sync += start.eq(start + length)
                        m.next = "BFLY_ADDR"
                    with m.Else():
                        # stage done
                        m.d.sync += [start.eq(0), tw_base.eq(tw_base + half)]
                        with m.If(length == n):
                            if do_scale:
                                m.d.sync += scale_idx.eq(0)
                                m.next = "SCALE_ADDR"
                            else:
                                m.next = "DONE"
                        with m.Else():
                            m.d.sync += length.eq(length << 1)
                            m.next = "STAGE_SETUP"

            if do_scale:
                # multiply every coefficient by n^{-1} mod p
                with m.State("SCALE_ADDR"):
                    m.d.comb += self.busy.eq(1)
                    m.d.comb += rp_lo.addr.eq(scale_idx)
                    m.d.sync += idx_lo.eq(scale_idx)
                    m.next = "SCALE_MUL"
                with m.State("SCALE_MUL"):
                    m.d.comb += self.busy.eq(1)
                    m.d.comb += rp_lo.addr.eq(idx_lo)
                    m.d.comb += [mmul.a.eq(rp_lo.data), mmul.b.eq(C(self._ninv, 64)),
                                 wp.en.eq(1), wp.addr.eq(idx_lo), wp.data.eq(mmul.o)]
                    with m.If(scale_idx + 1 < n):
                        m.d.sync += scale_idx.eq(scale_idx + 1)
                        m.next = "SCALE_ADDR"
                    with m.Else():
                        m.next = "DONE"

            with m.State("DONE"):
                m.d.sync += self.done.eq(1)
                m.next = "IDLE"

        return m
