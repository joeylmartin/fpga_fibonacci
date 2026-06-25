"""NTT-based big-integer multiplier with the shared start/done handshake.

Drop-in replacement for :class:`amaranth_fib.bigint.SchoolbookMul`: same ports
``(start, a, b -> busy, done, result)``, but O(width log width) instead of O(width**2) by
multiplying via Number-Theoretic-Transform convolution of the operands' base-``B`` digits.

Pipeline (mirrors the golden ``amaranth_fib.golden.ntt_mul`` exactly):

  1. Split ``a`` and ``b`` into ``n_digits`` little-endian base-``B`` digits.
  2. Forward-NTT each digit array (zero-padded to length ``N``, a power of two).
  3. Pointwise multiply the two transforms mod p (Goldilocks).
  4. Inverse-NTT the products -> the (integer) convolution coefficients.
  5. Carry-propagate the coefficients back into base-``B`` digits; recompose to ``width`` bits.

Length/base bound: every convolution coefficient is at most ``N*(B-1)**2``; this must stay
below the Goldilocks prime so the integer result is recovered exactly. With ``B = 2**16``
that allows ``N`` up to ~2**32. ``N`` is chosen here as the smallest power of two >=
``2 * n_digits`` (room for the full linear convolution).

This module instantiates two forward :class:`NTT` units (for a and b) and one inverse NTT,
plus a :class:`ModMul` for the pointwise stage, and small FSM glue for loading digits,
running the transforms, and folding carries. The forward units load operands in
bit-reversed order (the NTT runs stages on the loaded order); a precomputed table handles
the permutation.
"""

from __future__ import annotations

from amaranth import Module, Signal, C
from amaranth.lib.wiring import Component, In, Out
from amaranth.lib.memory import Memory

from .ntt import NTT, _bit_reverse_table
from .modp import ModMul, P


def _plan(width: int, base_bits: int):
    """Return (base_bits, n_digits, N) for a width-bit operand in base 2**base_bits."""
    assert width % base_bits == 0, "width must be a multiple of base_bits"
    n_digits = width // base_bits
    conv_len = 2 * n_digits
    N = 1
    while N < conv_len:
        N <<= 1
    base = 1 << base_bits
    max_coeff = N * (base - 1) * (base - 1)
    assert max_coeff < P, (
        f"base 2**{base_bits} with N={N} overflows Goldilocks: {max_coeff} >= {P}")
    return n_digits, N


class NttMul(Component):
    """NTT convolution multiplier. Same handshake as SchoolbookMul (drop-in)."""

    def __init__(self, width: int, base_bits: int = 16):
        self.width = width
        self.base_bits = base_bits
        self.n_digits, self.N = _plan(width, base_bits)
        super().__init__({
            "start":  In(1),
            "a":      In(width),
            "b":      In(width),
            "done":   Out(1),
            "busy":   Out(1),
            "result": Out(width),
        })

    def elaborate(self, platform):
        m = Module()
        width, bb, nd, N = self.width, self.base_bits, self.n_digits, self.N
        base = 1 << bb

        m.submodules.fa = fa = NTT(N, inverse=False)
        m.submodules.fb = fb = NTT(N, inverse=False)
        m.submodules.inv = inv = NTT(N, inverse=True)
        m.submodules.pm = pm = ModMul()

        brt = _bit_reverse_table(N)
        m.submodules.brt_rom = brt_rom = Memory(shape=max(1, (N - 1).bit_length()),
                                                depth=N, init=brt)
        brt_rp = brt_rom.read_port()

        i = Signal(range(N + 1))          # generic loop counter
        carry = Signal(64)                # carry during fold (coeff up to N*(B-1)^2 < 2^64)
        res_acc = Signal(2 * width + 64)  # recomposition accumulator
        digit_idx = Signal(range(N + 1))

        # latches
        a_reg = Signal(width)
        b_reg = Signal(width)

        def digit(reg, k):
            # k-th base-2**bb digit of reg (0 if beyond width)
            return reg.bit_select(k * bb, bb)

        with m.FSM():
            with m.State("IDLE"):
                m.d.comb += self.busy.eq(0)
                with m.If(self.start):
                    m.d.sync += [a_reg.eq(self.a), b_reg.eq(self.b), i.eq(0),
                                 self.done.eq(0)]
                    m.next = "LOAD"

            # Load digits of a and b into the forward NTT RAMs, in bit-reversed addresses.
            with m.State("LOAD"):
                m.d.comb += self.busy.eq(1)
                m.d.comb += brt_rp.addr.eq(i)
                m.next = "LOAD_WR"
            with m.State("LOAD_WR"):
                m.d.comb += self.busy.eq(1)
                m.d.comb += brt_rp.addr.eq(i)
                # digit value (0 when i >= nd) loaded to bit-reversed address brt[i]
                a_dig = Signal(bb)
                b_dig = Signal(bb)
                with m.If(i < nd):
                    m.d.comb += [a_dig.eq(digit(a_reg, i)), b_dig.eq(digit(b_reg, i))]
                m.d.comb += [
                    fa.wr_en.eq(1), fa.wr_addr.eq(brt_rp.data), fa.wr_data.eq(a_dig),
                    fb.wr_en.eq(1), fb.wr_addr.eq(brt_rp.data), fb.wr_data.eq(b_dig),
                ]
                with m.If(i + 1 < N):
                    m.d.sync += i.eq(i + 1)
                    m.next = "LOAD"
                with m.Else():
                    m.next = "FWD_START"

            with m.State("FWD_START"):
                m.d.comb += self.busy.eq(1)
                m.d.comb += [fa.start.eq(1), fb.start.eq(1)]
                m.next = "FWD_WAIT"
            with m.State("FWD_WAIT"):
                m.d.comb += self.busy.eq(1)
                with m.If(fa.done & fb.done):
                    m.d.sync += i.eq(0)
                    m.next = "PW_ADDR"

            # Pointwise multiply: read fa[i], fb[i] (natural order), write product to inv[i]
            # in bit-reversed order (so inv's stages run correctly on the loaded order).
            with m.State("PW_ADDR"):
                m.d.comb += self.busy.eq(1)
                m.d.comb += [fa.rd_addr.eq(i), fb.rd_addr.eq(i), brt_rp.addr.eq(i)]
                m.next = "PW_WR"
            with m.State("PW_WR"):
                m.d.comb += self.busy.eq(1)
                m.d.comb += [fa.rd_addr.eq(i), fb.rd_addr.eq(i), brt_rp.addr.eq(i)]
                m.d.comb += [pm.a.eq(fa.rd_data), pm.b.eq(fb.rd_data)]
                m.d.comb += [inv.wr_en.eq(1), inv.wr_addr.eq(brt_rp.data),
                             inv.wr_data.eq(pm.o)]
                with m.If(i + 1 < N):
                    m.d.sync += i.eq(i + 1)
                    m.next = "PW_ADDR"
                with m.Else():
                    m.next = "INV_START"

            with m.State("INV_START"):
                m.d.comb += self.busy.eq(1)
                m.d.comb += inv.start.eq(1)
                m.next = "INV_WAIT"
            with m.State("INV_WAIT"):
                m.d.comb += self.busy.eq(1)
                with m.If(inv.done):
                    m.d.sync += [i.eq(0), carry.eq(0), res_acc.eq(0)]
                    m.next = "FOLD_ADDR"

            # Carry-fold: read inv[i] (a convolution coefficient), add carry, emit base-B
            # digit, accumulate into res_acc at position i*bb.
            with m.State("FOLD_ADDR"):
                m.d.comb += self.busy.eq(1)
                m.d.comb += inv.rd_addr.eq(i)
                m.next = "FOLD_DO"
            with m.State("FOLD_DO"):
                m.d.comb += self.busy.eq(1)
                m.d.comb += inv.rd_addr.eq(i)
                cur = Signal(65)
                m.d.comb += cur.eq(inv.rd_data + carry)
                digit_val = Signal(bb)
                m.d.comb += digit_val.eq(cur[:bb])
                m.d.sync += [
                    carry.eq(cur >> bb),
                    res_acc.eq(res_acc | (digit_val.as_unsigned() << (i * bb))),
                ]
                with m.If(i + 1 < N):
                    m.d.sync += i.eq(i + 1)
                    m.next = "FOLD_ADDR"
                with m.Else():
                    # any remaining carry spills above the top digit, but for valid inputs
                    # (product < 2**width) it is zero; we drop it (result is truncated to
                    # width, matching SchoolbookMul semantics).
                    m.next = "DONE"

            with m.State("DONE"):
                m.d.comb += self.busy.eq(1)
                m.d.sync += [self.result.eq(res_acc[:width]), self.done.eq(1)]
                m.next = "IDLE"

        return m
