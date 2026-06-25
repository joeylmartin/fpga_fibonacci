"""Pure-Python golden models for verifying the FPGA Fibonacci core.

These models are the *reference truth* the Amaranth hardware is checked against in
simulation. There are two layers:

1. ``fib`` / ``fib_fastexp`` — Fibonacci numbers themselves. ``fib`` is the trivial,
   obviously-correct iterative model (a,b = b,a+b). ``fib_fastexp`` reproduces the exact
   fast-matrix-exponentiation control flow of the C++ ``matmul_fft.cpp`` so we can check
   the hardware's *structure*, not just its final answer.

2. The NTT (Number Theoretic Transform) big-integer multiplier, modelled bit-exactly so
   the hardware's *intermediate* arrays (forward transform, pointwise product, inverse
   transform, carry-folded digits) can each be checked, not only the final product.

The NTT here is the exact-integer hardware equivalent of the lossy double-precision FFT
convolution multiplier in ``Fibsonicci-main/num/mulnum_fft.h``. Python's arbitrary-precision
ints make all of this trivially exact, which is exactly what we want from a golden model.
"""

from __future__ import annotations

from dataclasses import dataclass, field


# --------------------------------------------------------------------------------------
# Fibonacci reference models
# --------------------------------------------------------------------------------------

def fib(n: int) -> int:
    """The unimpeachable reference: F_0 = 0, F_1 = 1, F_{k} = F_{k-1} + F_{k-2}."""
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def _mat2x2_mul(A, B):
    """Multiply two 2x2 matrices of (big) ints. Layout: (e00, e01, e10, e11)."""
    a00, a01, a10, a11 = A
    b00, b01, b10, b11 = B
    return (
        a00 * b00 + a01 * b10,
        a00 * b01 + a01 * b11,
        a10 * b00 + a11 * b10,
        a10 * b01 + a11 * b11,
    )


def fib_fastexp(n: int) -> int:
    """Fibonacci via fast matrix exponentiation, mirroring matmul_fft.cpp exactly.

        M2x2 step(0,1,1,1); M2x2 fib(step);
        while (n > 0) { if (n & 1) fib *= step; step *= step; n >>= 1; }
        return fib.e00;

    Note the C++ returns fib.e00. Because fib is initialised to the step matrix
    [[0,1],[1,1]] (= M^1) rather than the identity, the running product equals M^(n+...)
    in a way that, for the e00 entry, yields F_n exactly for n >= 1, and the loop body is
    skipped for n == 0 leaving e00 == 0 == F_0. This function reproduces that bit-for-bit.
    """
    step = (0, 1, 1, 1)
    f = step
    while n > 0:
        if n & 1:
            f = _mat2x2_mul(f, step)
        step = _mat2x2_mul(step, step)
        n >>= 1
    return f[0]  # e00


# --------------------------------------------------------------------------------------
# Goldilocks-prime modular arithmetic (matches the hardware exactly)
# --------------------------------------------------------------------------------------

# p = 2^64 - 2^32 + 1.  This is the "Goldilocks" prime. It is NTT-friendly: p-1 has
# 2-adicity 32 (p - 1 = 2^32 * 3 * 5 * 17 * 257 * 65537), so transforms of length up to
# 2^32 exist, and reduction mod p needs only adds/subtracts/shifts (see GOLDILOCKS notes
# in the README). A known primitive root is 7.
GOLDILOCKS = (1 << 64) - (1 << 32) + 1
PRIMITIVE_ROOT = 7


def _bit_reverse_permute(a: list[int]) -> None:
    """In-place bit-reversal permutation; n = len(a) must be a power of two."""
    n = len(a)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j |= bit
        if i < j:
            a[i], a[j] = a[j], a[i]


def ntt(a: list[int], inverse: bool, p: int = GOLDILOCKS, root: int = PRIMITIVE_ROOT) -> list[int]:
    """Iterative in-place Cooley-Tukey NTT mod p. Length must be a power of two.

    Mirrors the hardware butterfly schedule: bit-reverse, then log2(n) stages of
    (u+t, u-t) butterflies with t = w * x mod p. For the inverse transform the conjugate
    root is used and the result is scaled by n^{-1} mod p. Returns a new list (the input
    is not mutated).
    """
    a = list(a)
    n = len(a)
    assert n & (n - 1) == 0, "length must be a power of two"
    if n == 1:
        return a
    _bit_reverse_permute(a)

    # w_n = primitive n-th root of unity. p-1 is divisible by n for any power-of-two
    # n <= 2^32, so g^((p-1)/n) has order exactly n.
    assert (p - 1) % n == 0, "transform length does not divide p-1"
    wn = pow(root, (p - 1) // n, p)
    if inverse:
        wn = pow(wn, p - 2, p)  # modular inverse via Fermat

    length = 2
    while length <= n:
        wlen = pow(wn, n // length, p)
        for start in range(0, n, length):
            w = 1
            half = length >> 1
            for k in range(half):
                u = a[start + k]
                t = (w * a[start + k + half]) % p
                a[start + k] = (u + t) % p
                a[start + k + half] = (u - t) % p
                w = (w * wlen) % p
        length <<= 1

    if inverse:
        ninv = pow(n, p - 2, p)
        a = [(x * ninv) % p for x in a]
    return a


@dataclass
class NttMulTrace:
    """All intermediate arrays of one NTT multiply, for hardware co-simulation checks."""

    base: int
    length: int
    a_digits: list[int]
    b_digits: list[int]
    a_ntt: list[int]
    b_ntt: list[int]
    pointwise: list[int]
    inv_ntt: list[int]          # convolution coefficients (pre-carry), as field elements
    result_digits: list[int]    # after carry propagation, in base `base`
    product: int = field(default=0)


def to_digits(x: int, base: int) -> list[int]:
    """Little-endian base-`base` digits of a non-negative int (empty list for 0)."""
    assert x >= 0
    out = []
    while x:
        out.append(x % base)
        x //= base
    return out


def from_digits(digits: list[int], base: int) -> int:
    acc = 0
    for d in reversed(digits):
        acc = acc * base + d
    return acc


def next_pow2(x: int) -> int:
    n = 1
    while n < x:
        n <<= 1
    return n


def ntt_mul(a: int, b: int, base: int = 256, p: int = GOLDILOCKS,
            root: int = PRIMITIVE_ROOT) -> NttMulTrace:
    """Multiply two non-negative ints via NTT convolution of their base-`base` digits.

    Returns a full trace so unit tests can check each hardware stage. The transform length
    is the next power of two >= len(a)+len(b), bounded by the requirement that every
    convolution coefficient (worst case ~ length*(base-1)^2) stays below p so no wraparound
    corrupts the integer result.
    """
    ad = to_digits(a, base)
    bd = to_digits(b, base)
    conv_len = len(ad) + len(bd)
    length = max(1, next_pow2(conv_len))

    # Guard the no-wraparound condition the hardware also depends on.
    max_coeff = length * (base - 1) * (base - 1)
    assert max_coeff < p, (
        f"NTT length {length} with base {base} can overflow prime {p}: "
        f"max coeff {max_coeff} >= p")

    ax = ad + [0] * (length - len(ad))
    bx = bd + [0] * (length - len(bd))

    a_ntt = ntt(ax, inverse=False, p=p, root=root)
    b_ntt = ntt(bx, inverse=False, p=p, root=root)
    pointwise = [(x * y) % p for x, y in zip(a_ntt, b_ntt)]
    conv = ntt(pointwise, inverse=True, p=p, root=root)

    # Carry-propagate the convolution coefficients into clean base-`base` digits.
    result_digits = []
    carry = 0
    for c in conv:
        cur = c + carry
        result_digits.append(cur % base)
        carry = cur // base
    while carry:
        result_digits.append(carry % base)
        carry //= base

    trace = NttMulTrace(
        base=base, length=length,
        a_digits=ax, b_digits=bx,
        a_ntt=a_ntt, b_ntt=b_ntt,
        pointwise=pointwise, inv_ntt=conv,
        result_digits=result_digits,
        product=from_digits(result_digits, base),
    )
    return trace


def ntt_mul_value(a: int, b: int, base: int = 256) -> int:
    """Convenience: just the product via NTT (asserts it equals a*b)."""
    t = ntt_mul(a, b, base=base)
    assert t.product == a * b, f"NTT multiply wrong: {t.product} != {a*b}"
    return t.product


if __name__ == "__main__":
    # Tiny self-check so `python -m amaranth_fib.golden` is a sanity gate.
    assert [fib(i) for i in range(11)] == [0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55]
    for i in range(0, 200):
        assert fib_fastexp(i) == fib(i), i
    for a, b in [(0, 0), (1, 1), (255, 255), (123456789, 987654321),
                 (fib(300), fib(301)), ((1 << 500) - 1, (1 << 400) - 1)]:
        assert ntt_mul_value(a, b) == a * b, (a, b)
    # forward/inverse roundtrip is identity
    import random
    rng = random.Random(0)
    for _ in range(50):
        n = 1 << rng.randint(0, 6)
        v = [rng.randrange(GOLDILOCKS) for _ in range(n)]
        assert ntt(ntt(v, False), True) == v
    print("golden.py self-check OK")
