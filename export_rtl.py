"""Export the Amaranth design to Verilog (and RTLIL) for Vivado.

Generates one Verilog file per top-level Component under ``export/``. The Verilog is
plain RTL that Vivado synthesises directly; the wide multiplies (in SchoolbookMul and the
Goldilocks ModMul) infer DSP48 slices, and the coefficient/twiddle memories infer BRAM.

Usage:
    python export_rtl.py            # export default configuration
    python export_rtl.py --width 256 --base-bits 16

Each exported module keeps the same port names as the Amaranth Component, so it can be
instantiated as-is or wrapped by a Vivado block design. Memory initial contents (twiddle
ROMs, bit-reverse table) are emitted inline so no external .coe/.mem files are needed.
"""

from __future__ import annotations

import argparse
import os

from amaranth.back import verilog, rtlil

from amaranth_fib.bigint import BigAdd, SchoolbookMul
from amaranth_fib.modp import ModAdd, ModSub, ModMul
from amaranth_fib.ntt import NTT
from amaranth_fib.ntt_mul import NttMul
from amaranth_fib.fib_core import FibCore

EXPORT_DIR = os.path.join(os.path.dirname(__file__), "export")


def _write(name, elaboratable, also_rtlil=True):
    os.makedirs(EXPORT_DIR, exist_ok=True)
    v = verilog.convert(elaboratable, name=name)
    vpath = os.path.join(EXPORT_DIR, f"{name}.v")
    with open(vpath, "w") as f:
        f.write(v)
    line = f"  {name+'.v':30s} {v.count(chr(10)):6d} lines"
    if also_rtlil:
        r = rtlil.convert(elaboratable, name=name)
        with open(os.path.join(EXPORT_DIR, f"{name}.il"), "w") as f:
            f.write(r)
    print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--n-width", type=int, default=64)
    ap.add_argument("--base-bits", type=int, default=16)
    ap.add_argument("--ntt-len", type=int, default=16,
                    help="standalone NTT unit length to export (power of two)")
    args = ap.parse_args()

    w, nb = args.width, args.base_bits
    print(f"Exporting to {EXPORT_DIR}/ (width={w}, base_bits={nb})\n")

    # Building blocks. New Component instance per convert (convert consumes the fragment).
    _write("big_add", BigAdd(w))
    _write("schoolbook_mul", SchoolbookMul(w, limb=16))
    _write("mod_add", ModAdd())
    _write("mod_sub", ModSub())
    _write("mod_mul", ModMul())
    _write(f"ntt_fwd_{args.ntt_len}", NTT(args.ntt_len, inverse=False))
    _write(f"ntt_inv_{args.ntt_len}", NTT(args.ntt_len, inverse=True))
    _write("ntt_mul", NttMul(w, base_bits=nb))

    # The headline cores: Fibonacci with each multiplier backend.
    _write("fib_core_schoolbook", FibCore(width=w, n_width=args.n_width,
                                          mul_factory=SchoolbookMul, mul_kwargs={"limb": 16}))
    _write("fib_core_ntt", FibCore(width=w, n_width=args.n_width,
                                   mul_factory=NttMul, mul_kwargs={"base_bits": nb}))
    print(f"\nDone. {len(os.listdir(EXPORT_DIR))} files in {EXPORT_DIR}/")


if __name__ == "__main__":
    main()
