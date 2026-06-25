# FPGA Fibonacci — an Amaranth HDL equivalent of `matmul_fft`

A synthesizable FPGA core that computes the *n*-th Fibonacci number the way the C++
[`Fibsonicci-main/impl/matmul_fft.cpp`](Fibsonicci-main/impl/matmul_fft.cpp) does:
**fast matrix exponentiation** of `M = [[0,1],[1,1]]`, with the big-integer multiply done by
an **FFT-class convolution** of the operands' digits.

Algorithm and inspiration taken from [this video](https://www.youtube.com/watch?v=KzT9I1d-LlQ&t=1198s)!

The crucial difference from the C++: where the reference uses a *lossy double-precision FFT*
(its author notes it fails past `n ≈ 2^23` due to floating-point rounding), this core uses an
**exact integer NTT** (Number Theoretic Transform) over the Goldilocks prime
`p = 2^64 − 2^32 + 1`. It is bit-exact for arbitrarily large operands — the *provably
correct* hardware analogue of the FP-FFT, which is what makes it suitable for the
"in 1 second, what's the largest Fibonacci number you can compute?" question.

Everything is written in **Amaranth 0.5.8**, simulated against a Python golden model, and
exported to **Verilog + RTLIL for Vivado**.

---

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate     # (already set up in .venv)
pip install -r requirements.txt

make golden     # Python golden-model self-checks
make test       # full simulation suite (66+ tests across all stages)
make export     # Verilog + RTLIL for every module -> export/
make eval       # cycle-count performance model -> eval/cycles.csv
make lint       # yosys structural synth-check on exported RTLIL
```

CLI:

```bash
python main.py fib 100                  # golden F_100 (pure Python reference)
python main.py sim 100 --width 256 --mul ntt   # run the actual RTL, print + check F_100
python main.py export --width 256       # emit Verilog/RTLIL
python main.py eval                     # performance model
```

---

## Algorithm

```
M2x2 step(0,1,1,1); M2x2 fib(step);
while (n > 0) { if (n & 1) fib *= step; step *= step; n >>= 1; }
return fib.e00;            //  == F_n
```

Fast exponentiation runs **`bit_length(n)`** loop iterations (O(log n) matrix multiplies),
each a 2×2 matmul = **8 big-integer multiplies + 4 big-integer adds**. The expensive
resource is the big-int multiplier, so the core sequences all 8 muls + 4 adds of every
matmul through **one shared multiplier** and **one shared adder**.

The "fft" in `matmul_fft` is purely *how the big-int multiply is implemented*. The
fast-exp control structure is identical to the simpler `matmul_fastexp`; only the multiplier
differs.

---

## Architecture

```
            ┌───────────────────────────── FibCore (fib_core.py) ─────────────────────────────┐
            │  FSM: fast matrix exponentiation of [[0,1],[1,1]]                                │
            │  holds fib[4], step[4] (each WIDTH-bit);  8 muls + 4 adds per matmul             │
 n ─────────►  sequenced through ONE shared multiplier + ONE shared BigAdd                     │
 start ─────►                                                                                  │
 result ◄───┤        shared handshake:  start / a / b  ->  busy / done / result                │
 done  ◄────┤             ┌──────────────┴───────────────┐                                     │
            │   ┌──────────▼─────────┐         ┌──────────▼──────────┐                          │
            │   │ SchoolbookMul       │   OR    │ NttMul (ntt_mul.py) │   ← drop-in swap        │
            │   │ (bigint.py, Stage1) │         │  exact NTT multiply │                          │
            │   └─────────────────────┘         └──┬───────────┬──────┘                          │
            │                                       │           │                               │
            │        ┌──────────────────────────────▼──┐   ┌────▼──────────────┐                │
            │        │ NTT forward ×2, inverse ×1       │   │ ModMul (pointwise)│                │
            │        │ (ntt.py): butterfly + twiddle ROM│   │ Goldilocks reduce │                │
            │        │ + ModAdd/ModSub/ModMul (modp.py) │   └───────────────────┘                │
            │        └──────────────────────────────────┘                                       │
            └─────────────────────────────────────────────────────────────────────────────────┘
```

`SchoolbookMul` and `NttMul` expose the **identical** `start/a/b → busy/done/result`
handshake, so swapping multipliers is a one-line `mul_factory=` change in `FibCore` — no
control-logic edits. Stage 1 validates the whole pipeline with the simple multiplier; Stage 3
swaps in the NTT one with zero changes to the fast-exp FSM.

### Files

| File | What |
|---|---|
| [`amaranth_fib/golden.py`](amaranth_fib/golden.py)   | Python golden: `fib`, `fib_fastexp`, exact `ntt`, `ntt_mul` (with full intermediate trace) |
| [`amaranth_fib/bigint.py`](amaranth_fib/bigint.py)   | `BigAdd` (registered WIDTH-bit adder), `SchoolbookMul` (Stage-1 multiplier) |
| [`amaranth_fib/modp.py`](amaranth_fib/modp.py)       | Goldilocks field ops: `ModAdd`, `ModSub`, `ModMul` (128-bit→64-bit reduce) |
| [`amaranth_fib/ntt.py`](amaranth_fib/ntt.py)         | `NTT` — iterative in-place Cooley–Tukey, one butterfly/cycle, BRAM + twiddle ROM |
| [`amaranth_fib/ntt_mul.py`](amaranth_fib/ntt_mul.py) | `NttMul` — full NTT convolution big-int multiplier (drop-in for SchoolbookMul) |
| [`amaranth_fib/fib_core.py`](amaranth_fib/fib_core.py) | `FibCore` — fast-exp FSM + shared mul/add scheduler (the top core) |
| [`tests/`](tests/)            | pytest cosimulation suite, each DUT vs the Python golden |
| [`eval/cycle_model.py`](eval/cycle_model.py) | cycle-count perf model + "largest F_n in 1 s" projection |
| [`export_rtl.py`](export_rtl.py) | Verilog/RTLIL export of every module |
| [`main.py`](main.py)          | CLI (`fib` / `sim` / `export` / `eval`) |

---

## Why the Goldilocks prime `p = 2^64 − 2^32 + 1`

* **NTT-friendly.** `p − 1 = 2^32 · 3 · 5 · 17 · 257 · 65537`, so roots of unity of every
  power-of-two order up to `2^32` exist → transforms up to ~10^9 points. Primitive root `7`.
* **Multiplier-free reduction.** A 128-bit product `x = c1·2^96 + c0·2^64 + lo` reduces using
  only adds/subtracts/shifts, because `2^64 ≡ 2^32 − 1` and `2^96 ≡ −1 (mod p)`:

  ```
  x ≡ lo + c0·(2^32 − 1) − c1   (mod p)
  ```

  followed by a couple of conditional `± p` corrections. This is exactly what
  `ModMul` in [`modp.py`](amaranth_fib/modp.py) implements and what `make test` verifies over
  thousands of random + adversarial operands.
* **Exact integer convolution.** Each convolution coefficient is at most `N·(B−1)^2` for
  digit base `B` and transform length `N`. As long as that stays below `p`, the integer
  product is recovered exactly. With `B = 2^16` this allows `N` up to ~`2^32` — i.e. operands
  up to ~64 Gbit before a single prime runs out (beyond that: multi-prime + CRT, see *Scaling*).

---

## Verification (staged, gated)

Every layer is checked against the Python golden in `amaranth.sim` cosimulation before the
next is built:

| Stage | DUT | Test | Checks |
|---|---|---|---|
| 0 | golden model | `test_golden.py` | `fib == fib_fastexp`; NTT roundtrip = identity; `ntt_mul` exact |
| 1 | `BigAdd`, `SchoolbookMul` | `test_bigint.py` | vs Python across widths, with carry/overflow |
| 1 | `FibCore` (schoolbook) | `test_fib_core.py` | F_n for n = 0…23, 30…180; width-boundary guard |
| 2 | `ModAdd/Sub/Mul` | `test_modp.py` | vs Python mod-p over 2000+ random + high-bit-stress pairs |
| 2 | `NTT` | `test_ntt.py` | forward/inverse match golden; roundtrip identity (n ≤ 32) |
| 2 | `NttMul` | `test_ntt_mul.py` | value-exact + golden-exact, bases 2^8/2^16, no-overflow |
| 3 | `FibCore` (NTT) | `test_integration.py` | F_n (incl. width-256, n=300) with the NTT backend |
| — | all modules | `test_export.py` | Verilog + RTLIL convert cleanly |

```
$ make test
.................................................................. 66 passed
```

---

## Performance — "largest F_n in 1 second"

`make eval` calibrates a cycle model against the actual RTL (measuring real simulated cycles
per matmul), then projects to large widths. The headline is the **asymptotic crossover**
between the two multipliers (per big-integer multiply, in cycles, `d = #digits`):

| result width | schoolbook `O(d²)` | NTT `O(d log d)` | NTT speedup |
|---:|---:|---:|---:|
| 256 b      | 256          | 1 152        | 0.2× |
| 4 096 b    | 65 536       | 30 720       | 2.1× |
| 65 536 b   | 16 777 216   | 688 128      | 24× |
| 262 144 b  | 268 435 456  | 3 145 728    | 85× |
| 1 000 000 b | 3 906 250 000 | 14 155 776  | **276×** |

The NTT overtakes the schoolbook by a few thousand bits, and the gap widens without bound.
At the record scale of the C++ video (~10^400000 ≈ 1.3 Mbit results) only the NTT path is
viable — it keeps the datapath at fixed 64-bit Goldilocks lanes (DSP48-friendly) and pays
only `O(d log d)` butterfly cycles. **That is precisely why the reference is called
`matmul_fft`, and why this core's headline multiplier is the exact-integer NTT.**

> Width bound: F_n needs ≈ `0.6942·n` bits, so a `WIDTH`-bit core is valid up to
> `n ≈ WIDTH / 0.6942`. The core flags truncation if you exceed it. To go bigger, raise
> `WIDTH` (and the NTT length scales automatically).

---

## Export to Vivado

```bash
make export                       # or: python main.py export --width 256 --base-bits 16
ls export/                        # *.v (Verilog) and *.il (RTLIL) per module
```

* Each module keeps its Amaranth port names; instantiate `fib_core_ntt.v` directly or wrap it
  in a Vivado block design.
* Twiddle ROMs, the bit-reverse table, and coefficient RAM are emitted inline — **no external
  `.coe`/`.mem` files needed**. The coefficient/twiddle memories infer **BRAM**; the
  64×64 Goldilocks multiply and the schoolbook partial products infer **DSP48** slices.
* `make lint` runs a yosys structural synth-check (`hierarchy -check; proc; opt; flatten`) on
  the exported RTLIL for `mod_mul`, `ntt_mul`, `fib_core_schoolbook`, `fib_core_ntt`.

In Vivado you would add `export/fib_core_ntt.v` as a design source, set the clock constraint,
and (optionally) replace the generic memories/multipliers with **Block Memory Generator** and
**Multiplier / Floating-Point-free integer DSP** IP for better mapping — the generic RTL maps
fine as-is, and these IP swaps are area/Fmax tuning, not correctness changes.

---

## Scaling beyond a single prime (future work)

A single Goldilocks prime caps the convolution length at `N ~ 2^32` points. For results
beyond ~64 Gbit, the standard extension is **multi-prime NTT + CRT** (run the convolution
mod 2–3 NTT-friendly primes and recombine), which the `ModMul`/`NTT` units are structured to
support by replicating per-prime lanes. Other natural next steps: pipelining the butterfly
(multiple in flight), a streaming result read-out port for million-bit outputs, and the
matmul symmetry optimization (the matrices are symmetric, so 8 muls/matmul can be reduced).
