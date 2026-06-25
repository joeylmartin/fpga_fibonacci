"""Fast-matrix-exponentiation Fibonacci core (control + datapath).

Computes F_n by repeated squaring of the matrix M = [[0,1],[1,1]], exactly mirroring the
C++ reference ``matmul_fft.cpp``::

    M2x2 step(0,1,1,1); M2x2 fib(step);
    while (n > 0) { if (n & 1) fib *= step; step *= step; n >>= 1; }
    return fib.e00;

The two matrices ``fib`` and ``step`` are held as four width-bit registers each. Every 2x2
matrix multiply is 8 big-int multiplies + 4 big-int adds; we sequence all of them through a
*single shared* multiplier and a *single shared* adder to keep area dominated by one
multiplier instance (the expensive resource). The multiplier is whatever is wired in as
long as it honours the start/done handshake -- a :class:`SchoolbookMul` in Stage 1, the NTT
multiplier in Stage 3. The swap requires no change to this file.

Interface (a wiring.Component)::

    inputs : start (1), n (n_width)
    outputs: busy (1), done (1), result (width)   # result = F_n, low `width` bits

The result is exposed as a flat width-bit port here (fine for the widths used in
simulation/demo). For very large widths a streaming read-out port is added in Stage 3; the
internal storage is already digit-addressable to make that change local.
"""

from __future__ import annotations

from amaranth import Module, Signal, Array
from amaranth.lib.wiring import Component, In, Out

from .bigint import BigAdd, SchoolbookMul


# Index of the four entries of a 2x2 matrix stored as a flat 4-element array.
E00, E01, E10, E11 = 0, 1, 2, 3

# The 8 (dst, lhs_entry, rhs_entry) multiplies and how they pair into the 4 result entries.
# result[E00] = A[E00]*B[E00] + A[E01]*B[E10]
# result[E01] = A[E00]*B[E01] + A[E01]*B[E11]
# result[E10] = A[E10]*B[E00] + A[E11]*B[E10]
# result[E11] = A[E10]*B[E01] + A[E11]*B[E11]
# Encoded as 4 entries, each a pair of (lhsA, rhsB) products to multiply then add.
MATMUL_TERMS = [
    (E00, (E00, E00), (E01, E10)),
    (E01, (E00, E01), (E01, E11)),
    (E10, (E10, E00), (E11, E10)),
    (E11, (E10, E01), (E11, E11)),
]


class FibCore(Component):
    """Fast-exponentiation Fibonacci core with one shared multiplier and adder."""

    def __init__(self, width: int = 256, n_width: int = 64, *, mul_factory=None,
                 mul_kwargs=None):
        """``mul_factory(width, **mul_kwargs)`` builds the shared multiplier submodule.

        Defaults to :class:`SchoolbookMul`. Pass the NTT multiplier factory in Stage 3.
        The factory's product must honour the (start, a, b -> busy, done, result) handshake.
        """
        self.width = width
        self.n_width = n_width
        self._mul_factory = mul_factory or SchoolbookMul
        self._mul_kwargs = mul_kwargs or {}
        super().__init__({
            "start":  In(1),
            "n":      In(n_width),
            "busy":   Out(1),
            "done":   Out(1),
            "result": Out(width),
        })

    def elaborate(self, platform):
        m = Module()
        width = self.width

        m.submodules.mul = mul = self._mul_factory(width, **self._mul_kwargs)
        m.submodules.add = add = BigAdd(width)

        # Matrix storage: fib[0..3], step[0..3]; plus a scratch destination for the matmul
        # being computed (so a matrix can be both source and destination, e.g. step*=step).
        fib = Array([Signal(width, name=f"fib{i}") for i in range(4)])
        step = Array([Signal(width, name=f"step{i}") for i in range(4)])
        dst = Array([Signal(width, name=f"dst{i}") for i in range(4)])

        n_reg = Signal(self.n_width)

        # Which matmul we're doing: 0 => fib = fib*step ; 1 => step = step*step.
        which = Signal(1)
        # Term index 0..3 within MATMUL_TERMS, and a 0/1 product index within a term.
        term = Signal(range(4))
        prod = Signal(1)
        # Holds the first product so we can add the second to it.
        prod0 = Signal(width)

        # Source operand selection for the current (term, prod) multiply. A is the left
        # matrix (fib or step), B is always step (both matmuls multiply *by step* on the
        # right: fib*step and step*step).
        def entry(matrix_is_step, e):
            return step[e] if matrix_is_step else fib[e]

        # Combinationally pick the operands for the active term/prod.
        a_sel = Signal(width)
        b_sel = Signal(width)
        # left matrix is `step` when which==1 (step*step) else `fib` (fib*step).
        with m.Switch(term):
            for ti, (_dste, p0, p1) in enumerate(MATMUL_TERMS):
                with m.Case(ti):
                    (la0, rb0) = p0
                    (la1, rb1) = p1
                    with m.If(prod == 0):
                        with m.If(which == 1):
                            m.d.comb += [a_sel.eq(step[la0]), b_sel.eq(step[rb0])]
                        with m.Else():
                            m.d.comb += [a_sel.eq(fib[la0]), b_sel.eq(step[rb0])]
                    with m.Else():
                        with m.If(which == 1):
                            m.d.comb += [a_sel.eq(step[la1]), b_sel.eq(step[rb1])]
                        with m.Else():
                            m.d.comb += [a_sel.eq(fib[la1]), b_sel.eq(step[rb1])]

        dst_entry = Signal(range(4))
        with m.Switch(term):
            for ti, (dste, _p0, _p1) in enumerate(MATMUL_TERMS):
                with m.Case(ti):
                    m.d.comb += dst_entry.eq(dste)

        with m.FSM():
            with m.State("IDLE"):
                with m.If(self.start):
                    # step = fib = [[0,1],[1,1]]
                    m.d.sync += [
                        step[E00].eq(0), step[E01].eq(1),
                        step[E10].eq(1), step[E11].eq(1),
                        fib[E00].eq(0), fib[E01].eq(1),
                        fib[E10].eq(1), fib[E11].eq(1),
                        n_reg.eq(self.n),
                        self.done.eq(0),
                    ]
                    m.next = "LOOP"

            with m.State("LOOP"):
                m.d.comb += self.busy.eq(1)
                with m.If(n_reg == 0):
                    m.d.sync += [self.result.eq(fib[E00]), self.done.eq(1)]
                    m.next = "IDLE"
                with m.Elif(n_reg[0]):
                    # need fib = fib * step first
                    m.d.sync += [which.eq(0), term.eq(0), prod.eq(0)]
                    m.next = "MM_START"
                with m.Else():
                    # odd bit clear: skip straight to step = step*step
                    m.d.sync += [which.eq(1), term.eq(0), prod.eq(0)]
                    m.next = "MM_START"

            # ---- shared 2x2 matmul micro-sequencer ----
            with m.State("MM_START"):
                m.d.comb += self.busy.eq(1)
                m.d.comb += [mul.a.eq(a_sel), mul.b.eq(b_sel), mul.start.eq(1)]
                m.next = "MM_WAIT"

            with m.State("MM_WAIT"):
                m.d.comb += self.busy.eq(1)
                with m.If(mul.done):
                    with m.If(prod == 0):
                        m.d.sync += [prod0.eq(mul.result), prod.eq(1)]
                        m.next = "MM_START"
                    with m.Else():
                        # add the two products: dst_entry = prod0 + mul.result
                        m.d.sync += [add.a.eq(prod0), add.b.eq(mul.result)]
                        m.next = "MM_ADD"

            with m.State("MM_ADD"):
                m.d.comb += self.busy.eq(1)
                m.d.comb += add.start.eq(1)
                m.next = "MM_ADD_WAIT"

            with m.State("MM_ADD_WAIT"):
                m.d.comb += self.busy.eq(1)
                with m.If(add.done):
                    m.d.sync += dst[dst_entry].eq(add.sum_o)
                    with m.If(term == 3):
                        m.next = "MM_DONE"
                    with m.Else():
                        m.d.sync += [term.eq(term + 1), prod.eq(0)]
                        m.next = "MM_START"

            with m.State("MM_DONE"):
                m.d.comb += self.busy.eq(1)
                # Commit dst into the right matrix, then advance the outer loop.
                with m.If(which == 0):
                    # fib = fib*step done. Now we still need step = step*step this iteration.
                    m.d.sync += [
                        fib[E00].eq(dst[E00]), fib[E01].eq(dst[E01]),
                        fib[E10].eq(dst[E10]), fib[E11].eq(dst[E11]),
                        which.eq(1), term.eq(0), prod.eq(0),
                    ]
                    m.next = "MM_START"
                with m.Else():
                    # step = step*step done; finish the loop iteration.
                    m.d.sync += [
                        step[E00].eq(dst[E00]), step[E01].eq(dst[E01]),
                        step[E10].eq(dst[E10]), step[E11].eq(dst[E11]),
                        n_reg.eq(n_reg >> 1),
                    ]
                    m.next = "LOOP"

        return m
