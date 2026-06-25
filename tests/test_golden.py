"""Self-consistency of the Python golden models (the reference the hardware is checked on)."""

import random

from amaranth_fib.golden import (
    fib, fib_fastexp, ntt, ntt_mul, ntt_mul_value, to_digits, from_digits, GOLDILOCKS,
)


def test_fib_base_cases():
    assert [fib(i) for i in range(11)] == [0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55]


def test_fastexp_matches_trivial():
    for n in range(0, 300):
        assert fib_fastexp(n) == fib(n), n


def test_digits_roundtrip():
    rng = random.Random(0)
    for base in (256, 1 << 16):
        for _ in range(100):
            x = rng.randrange(0, 1 << rng.randint(0, 200))
            assert from_digits(to_digits(x, base), base) == x


def test_ntt_roundtrip_identity():
    rng = random.Random(1)
    for _ in range(50):
        n = 1 << rng.randint(0, 7)
        v = [rng.randrange(GOLDILOCKS) for _ in range(n)]
        assert ntt(ntt(v, False), True) == v


def test_ntt_mul_exact():
    rng = random.Random(2)
    cases = [(0, 0), (1, 1), (fib(300), fib(301)),
             ((1 << 500) - 1, (1 << 400) - 1)]
    cases += [(rng.randrange(1 << 256), rng.randrange(1 << 256)) for _ in range(50)]
    for a, b in cases:
        for base in (256, 1 << 16):
            assert ntt_mul_value(a, b, base=base) == a * b, (a, b, base)


def test_ntt_mul_trace_fields():
    t = ntt_mul(123456789, 987654321, base=256)
    assert t.product == 123456789 * 987654321
    # forward transforms have length == t.length and pointwise == a_ntt*b_ntt mod p
    assert len(t.a_ntt) == t.length
    assert all(p == (a * b) % GOLDILOCKS for p, a, b in zip(t.pointwise, t.a_ntt, t.b_ntt))
