"""Smoke-test that every top-level Component converts to Verilog and RTLIL without error.

This catches elaboration regressions (undriven ports, shape mismatches) that don't show up
in simulation. It does NOT run a full synthesis (no external toolchain assumed), but the
amaranth verilog backend internally runs yosys' RTLIL->Verilog, so a clean convert means the
design is structurally sound.
"""

import pytest

from amaranth.back import verilog, rtlil

from amaranth_fib.bigint import BigAdd, SchoolbookMul
from amaranth_fib.modp import ModAdd, ModSub, ModMul
from amaranth_fib.ntt import NTT
from amaranth_fib.ntt_mul import NttMul
from amaranth_fib.fib_core import FibCore


def _factories():
    yield "big_add", lambda: BigAdd(64)
    yield "schoolbook_mul", lambda: SchoolbookMul(64, limb=16)
    yield "mod_add", ModAdd
    yield "mod_sub", ModSub
    yield "mod_mul", ModMul
    yield "ntt_fwd", lambda: NTT(8, inverse=False)
    yield "ntt_inv", lambda: NTT(8, inverse=True)
    yield "ntt_mul", lambda: NttMul(64, base_bits=16)
    yield "fib_core_sb", lambda: FibCore(width=64)
    yield "fib_core_ntt", lambda: FibCore(width=64, mul_factory=NttMul,
                                          mul_kwargs={"base_bits": 16})


@pytest.mark.parametrize("name,factory", list(_factories()), ids=lambda x: x if isinstance(x, str) else "")
def test_verilog_convert(name, factory):
    v = verilog.convert(factory(), name=name)
    assert f"module {name}" in v, f"{name}: module not found in Verilog"
    assert len(v) > 100


@pytest.mark.parametrize("name,factory", list(_factories()), ids=lambda x: x if isinstance(x, str) else "")
def test_rtlil_convert(name, factory):
    r = rtlil.convert(factory(), name=name)
    assert len(r) > 100
