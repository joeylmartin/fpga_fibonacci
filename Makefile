# FPGA Fibonacci (matmul_fft equivalent) — Amaranth HDL
#
# Uses the project virtualenv at .venv. Targets:
#   make golden   - run the Python golden-model self-checks
#   make test     - run the full pytest simulation suite (all stages)
#   make quick     - run fast tests only (skip the slow NTT-core sims)
#   make export   - emit Verilog + RTLIL for every module into export/
#   make eval     - run the cycle-count performance model ("largest F_n in 1 s")
#   make lint     - structural yosys synth-check on the exported RTLIL
#   make clean    - remove generated artifacts

PY := .venv/bin/python
PYTEST := .venv/bin/python -m pytest
WIDTH ?= 256
BASE_BITS ?= 16

.PHONY: all golden test quick export eval lint clean

all: test export eval

golden:
	$(PY) -m amaranth_fib.golden
	$(PYTEST) tests/test_golden.py -q

test:
	$(PYTEST) tests/ -q

quick:
	$(PYTEST) tests/ -q -k "not test_ntt_core_wide and not full_width"

export:
	$(PY) export_rtl.py --width $(WIDTH) --base-bits $(BASE_BITS)

eval:
	$(PY) -m eval.cycle_model

lint: export
	$(PY) -c "from amaranth._toolchain.yosys import find_yosys; ys=find_yosys(lambda v: v>=(0,40)); \
[ys.run(['-q','-p', f'read_rtlil export/{m}.il; hierarchy -check -top {m}; proc; opt; flatten; opt']) or print(m, 'synthesizable') \
for m in ['mod_mul','ntt_mul','fib_core_schoolbook','fib_core_ntt']]"

clean:
	rm -rf export/*.v export/*.il eval/cycles.csv
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	find . -name '*.pyc' -delete
