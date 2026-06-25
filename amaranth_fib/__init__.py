"""Amaranth HDL FPGA Fibonacci core — an exact-integer equivalent of C++ matmul_fft.

Public Components:
    BigAdd, SchoolbookMul         -- big-int adder and Stage-1 multiplier
    ModAdd, ModSub, ModMul        -- Goldilocks-prime field arithmetic
    NTT                           -- iterative in-place Number Theoretic Transform unit
    NttMul                        -- exact NTT convolution big-int multiplier (drop-in)
    FibCore                       -- top: F_n by fast matrix exponentiation

Golden reference models live in amaranth_fib.golden.
"""

from .bigint import BigAdd, SchoolbookMul
from .modp import ModAdd, ModSub, ModMul, P
from .ntt import NTT
from .ntt_mul import NttMul
from .fib_core import FibCore

__all__ = [
    "BigAdd", "SchoolbookMul",
    "ModAdd", "ModSub", "ModMul", "P",
    "NTT", "NttMul", "FibCore",
]
