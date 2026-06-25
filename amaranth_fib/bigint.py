"""Parameterizable big-integer datapath primitives for the Fibonacci core.

A "big integer" here is a single unsigned value of ``width`` bits. ``width`` is a generic
that scales from a handful of bits (fast simulation) up to whatever the target FPGA can
hold. F_n needs about ``0.6942 * n`` bits, so a ``width``-bit core is valid up to roughly
``n <= width / 0.6942`` before the result would overflow (the top module guards against
silently returning a truncated answer).

This module provides the combinational/registered building blocks shared by the control
core:

* :class:`BigAdd`     -- a single-cycle (combinational-in, registered-out) width-bit adder.
* :class:`SchoolbookMul` -- a multi-cycle limb-by-limb (schoolbook) multiplier with the
  standard start/done handshake, used in Stage 1. It is a drop-in for the NTT multiplier
  (same handshake) so the control core never needs to know which one it is driving.

Handshake contract (shared by every multiplier, schoolbook or NTT)::

    inputs : start (1), a (width), b (width)
    outputs: done (1), result (width), busy (1)

  Pulse ``start`` high for one cycle with ``a``/``b`` valid. ``busy`` goes high while the
  unit computes. ``done`` pulses high for one cycle when ``result`` is valid. The product
  is truncated to ``width`` bits (the caller guarantees no meaningful overflow).
"""

from __future__ import annotations

from amaranth import Module, Signal, Cat, C
from amaranth.lib.wiring import Component, In, Out


class BigAdd(Component):
    """Registered width-bit adder: ``sum_o = (a + b) mod 2**width`` one cycle after start.

    Addition of big integers is cheap (a single wide adder; the synthesiser/Vivado infers
    carry-chain logic), so this is intentionally trivial. We register the output so the
    control FSM sees a clean one-cycle latency and a ``done`` pulse, matching the
    multiplier handshake style.
    """

    def __init__(self, width: int):
        self.width = width
        super().__init__({
            "start":  In(1),
            "a":      In(width),
            "b":      In(width),
            "done":   Out(1),
            "sum_o":  Out(width),
            "carry":  Out(1),   # the bit that fell off the top, for overflow detection
        })

    def elaborate(self, platform):
        m = Module()
        full = Signal(self.width + 1)
        m.d.comb += full.eq(self.a + self.b)
        with m.If(self.start):
            m.d.sync += [
                self.sum_o.eq(full[:self.width]),
                self.carry.eq(full[self.width]),
                self.done.eq(1),
            ]
        with m.Else():
            m.d.sync += self.done.eq(0)
        return m


class SchoolbookMul(Component):
    """Multi-cycle schoolbook multiplier over ``limb``-bit limbs (Stage 1 reference mul).

    The two width-bit operands are viewed as ``n_limbs`` little-endian limbs of ``limb``
    bits. Each cycle we multiply one limb of ``b`` by the whole of ``a`` (a width x limb
    product, which Vivado maps onto DSP48 slices), shift it into place, and accumulate.
    After ``n_limbs`` cycles the low ``width`` bits of the accumulator are the (truncated)
    product. Latency is ``n_limbs + 1`` cycles -- O(width) -- which is fine for small
    widths and for validating the control core, and is the piece the NTT multiplier later
    replaces to get O(width log width).

    This deliberately uses the *same* handshake as the NTT multiplier so it is a literal
    drop-in.
    """

    def __init__(self, width: int, limb: int = 16):
        assert width % limb == 0, "width must be a multiple of limb"
        self.width = width
        self.limb = limb
        self.n_limbs = width // limb
        super().__init__({
            "start":   In(1),
            "a":       In(width),
            "b":       In(width),
            "done":    Out(1),
            "busy":    Out(1),
            "result":  Out(width),
        })

    def elaborate(self, platform):
        m = Module()
        width, limb, n_limbs = self.width, self.limb, self.n_limbs

        a_reg = Signal(width)
        b_reg = Signal(width)
        # The accumulator can hold the full 2*width product; we only output the low width.
        acc = Signal(2 * width)
        idx = Signal(range(n_limbs + 1))

        # Current limb of b (LSB-first) and its partial product with all of a.
        cur_limb = Signal(limb)
        m.d.comb += cur_limb.eq(b_reg.bit_select(idx * limb, limb))
        partial = Signal(width + limb)
        m.d.comb += partial.eq(a_reg * cur_limb)

        with m.FSM():
            with m.State("IDLE"):
                m.d.comb += self.busy.eq(0)
                with m.If(self.start):
                    m.d.sync += [
                        a_reg.eq(self.a),
                        b_reg.eq(self.b),
                        acc.eq(0),
                        idx.eq(0),
                    ]
                    m.next = "RUN"
            with m.State("RUN"):
                m.d.comb += self.busy.eq(1)
                with m.If(idx == n_limbs):
                    m.d.sync += [
                        self.result.eq(acc[:width]),
                        self.done.eq(1),
                    ]
                    m.next = "FINISH"
                with m.Else():
                    # acc += partial << (idx*limb)
                    shifted = Signal(2 * width)
                    m.d.comb += shifted.eq(partial.as_unsigned() << (idx * limb))
                    m.d.sync += [
                        acc.eq(acc + shifted),
                        idx.eq(idx + 1),
                    ]
            with m.State("FINISH"):
                m.d.comb += self.busy.eq(1)
                m.d.sync += self.done.eq(0)
                m.next = "IDLE"
        return m
