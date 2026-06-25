"""CLI entry point for the Amaranth FPGA Fibonacci core (matmul_fft equivalent).

Examples:
    python main.py fib 100                  # golden F_100 (pure Python reference)
    python main.py sim 100 --width 256      # run the RTL in simulation, print F_100
    python main.py sim 100 --mul ntt        # use the NTT multiplier backend
    python main.py export --width 256       # emit Verilog/RTLIL into export/
    python main.py eval                     # cycle-count performance model

The 'sim' path actually elaborates and runs the Amaranth hardware in amaranth.sim, so it is
a true RTL result, not the golden model. It is checked against the golden answer and the CLI
prints whether they match.
"""

from __future__ import annotations

import argparse
import sys


def cmd_fib(args):
    from amaranth_fib.golden import fib
    print(fib(args.n))


def cmd_sim(args):
    from amaranth.sim import Simulator
    from amaranth_fib.fib_core import FibCore
    from amaranth_fib.bigint import SchoolbookMul
    from amaranth_fib.ntt_mul import NttMul
    from amaranth_fib.golden import fib

    if args.mul == "ntt":
        factory, kwargs = NttMul, {"base_bits": args.base_bits}
    else:
        factory, kwargs = SchoolbookMul, {"limb": 16}

    dut = FibCore(width=args.width, n_width=64, mul_factory=factory, mul_kwargs=kwargs)
    sim = Simulator(dut)
    sim.add_clock(1e-6)
    result = {}

    async def tb(ctx):
        ctx.set(dut.n, args.n)
        ctx.set(dut.start, 1)
        await ctx.tick()
        ctx.set(dut.start, 0)
        for _ in range(args.timeout):
            if ctx.get(dut.done):
                break
            await ctx.tick()
        if not ctx.get(dut.done):
            print(f"ERROR: simulation timed out after {args.timeout} cycles", file=sys.stderr)
            sys.exit(2)
        result["v"] = ctx.get(dut.result)

    sim.add_testbench(tb)
    sim.run()

    rtl = result["v"]
    golden = fib(args.n) & ((1 << args.width) - 1)
    ok = rtl == golden
    print(f"F_{args.n} (RTL, {args.mul}, width={args.width}) = {rtl}")
    if (fib(args.n) >> args.width) != 0:
        print(f"  WARNING: F_{args.n} exceeds width={args.width} bits; result is truncated. "
              f"Need width >= {fib(args.n).bit_length()}.")
    print(f"  matches golden: {ok}")
    if not ok:
        sys.exit(1)


def cmd_export(args):
    sys.argv = ["export_rtl.py", "--width", str(args.width), "--base-bits", str(args.base_bits)]
    import export_rtl
    export_rtl.main()


def cmd_eval(args):
    from eval.cycle_model import main as eval_main
    eval_main()


def build_parser():
    ap = argparse.ArgumentParser(description="Amaranth FPGA Fibonacci (matmul_fft equivalent)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("fib", help="golden (pure-Python) F_n")
    p.add_argument("n", type=int)
    p.set_defaults(func=cmd_fib)

    p = sub.add_parser("sim", help="run the RTL in simulation and print F_n")
    p.add_argument("n", type=int)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--mul", choices=["schoolbook", "ntt"], default="schoolbook")
    p.add_argument("--base-bits", type=int, default=16)
    p.add_argument("--timeout", type=int, default=20_000_000)
    p.set_defaults(func=cmd_sim)

    p = sub.add_parser("export", help="emit Verilog/RTLIL into export/")
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--base-bits", type=int, default=16)
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("eval", help="cycle-count performance model")
    p.set_defaults(func=cmd_eval)

    return ap


if __name__ == "__main__":
    args = build_parser().parse_args()
    args.func(args)
