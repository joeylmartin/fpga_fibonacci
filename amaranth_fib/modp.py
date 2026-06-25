"""Goldilocks-prime (p = 2**64 - 2**32 + 1) modular arithmetic for the NTT multiplier.

p = 2**64 - 2**32 + 1 is the "Goldilocks" prime. Two properties make it ideal hardware:

* **NTT-friendly:** p - 1 = 2**32 * 3 * 5 * 17 * 257 * 65537, so there exist roots of unity
  of every power-of-two order up to 2**32 -- transforms up to a billion points.
* **Cheap reduction:** a 128-bit product can be reduced mod p using only additions and
  subtractions of 64-bit words, no division. The identity used is, writing the product as
  ``x = c1*2**96 + c0*2**64 + lo`` (with lo the low 64 bits, and c0,c1 the next two 32-bit
  groups -- i.e. the high 64 bits split as hi = c1*2**32 + c0)::

      2**64 ≡ 2**32 - 1            (mod p)
      2**96 ≡ -1                   (mod p)

  giving ``x ≡ lo + c0*(2**32 - 1) - c1   (mod p)``. This needs a couple of conditional
  ``+p`` / ``-p`` corrections to land in [0, p). The implementation below performs exactly
  these steps with explicit width-tracking signals.

All three blocks (:class:`ModAdd`, :class:`ModSub`, :class:`ModMul`) are *combinational*
(registered only where a handshake is convenient). The golden reference is
``amaranth_fib.golden`` (Python big-int modular arithmetic with the same prime).
"""

from __future__ import annotations

from amaranth import Module, Signal, Cat, C, Mux
from amaranth.lib.wiring import Component, In, Out

P = (1 << 64) - (1 << 32) + 1   # Goldilocks prime


class ModAdd(Component):
    """Combinational ``(a + b) mod p`` for 64-bit inputs already in [0, p)."""

    def __init__(self):
        super().__init__({"a": In(64), "b": In(64), "o": Out(64)})

    def elaborate(self, platform):
        m = Module()
        s = Signal(65)
        m.d.comb += s.eq(self.a + self.b)
        # one correction suffices since a,b < p < 2**64 so a+b < 2*p < 2**65
        with m.If(s >= P):
            m.d.comb += self.o.eq(s - P)
        with m.Else():
            m.d.comb += self.o.eq(s)
        return m


class ModSub(Component):
    """Combinational ``(a - b) mod p`` for 64-bit inputs already in [0, p)."""

    def __init__(self):
        super().__init__({"a": In(64), "b": In(64), "o": Out(64)})

    def elaborate(self, platform):
        m = Module()
        with m.If(self.a >= self.b):
            m.d.comb += self.o.eq(self.a - self.b)
        with m.Else():
            m.d.comb += self.o.eq(self.a + P - self.b)
        return m


class ModMul(Component):
    """Combinational ``(a * b) mod p`` via Goldilocks reduction of the 128-bit product.

    Inputs must be < p. The output is in [0, p). The whole thing is combinational; wrap it
    in a register stage outside if timing requires it (the NTT butterfly does).
    """

    def __init__(self):
        super().__init__({"a": In(64), "b": In(64), "o": Out(64)})

    def elaborate(self, platform):
        m = Module()
        prod = Signal(128)
        m.d.comb += prod.eq(self.a * self.b)

        lo = prod[0:64]          # low 64 bits
        c0 = prod[64:96]         # bits 64..95  (a 32-bit chunk)
        c1 = prod[96:128]        # bits 96..127 (a 32-bit chunk)

        # x ≡ lo + c0*(2**32 - 1) - c1   (mod p)
        # Build the positive part first: pos = lo + c0*(2**32 - 1) = lo + (c0<<32) - c0.
        # Both lo and (c0<<32) are >= c0, and we keep generous width so nothing wraps.
        pos = Signal(98)
        m.d.comb += pos.eq(lo + (c0 << 32) - c0)   # always >= 0: (c0<<32) >= c0, lo >= 0

        # Subtract c1 modularly. pos can be < c1 (when lo and c0 are tiny), so add p if so.
        # pos < 2**64 + 2**64 < 4*p, and c1 < 2**32 < p, so after the borrow-correct add of
        # p, the value is still < 4*p; fold with up to three -p.
        red = Signal(99)
        with m.If(pos >= c1):
            m.d.comb += red.eq(pos - c1)
        with m.Else():
            m.d.comb += red.eq(pos + P - c1)

        r = Signal(99)
        with m.If(red >= 3 * P):
            m.d.comb += r.eq(red - 3 * P)
        with m.Elif(red >= 2 * P):
            m.d.comb += r.eq(red - 2 * P)
        with m.Elif(red >= P):
            m.d.comb += r.eq(red - P)
        with m.Else():
            m.d.comb += r.eq(red)
        m.d.comb += self.o.eq(r[:64])
        return m
