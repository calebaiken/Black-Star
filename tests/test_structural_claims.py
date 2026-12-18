from collections import Counter

from examples.structural_claims import cases, interpolate


def test_independent_forward_difference_oracle():
    values = [(i - 2) ** 3 * (i * i + 3 * i + 1) for i in range(6)]
    coeff = interpolate(values)
    assert coeff == [-8, -12, 22, -5, -3, 1]
    for x in range(-5, 6):
        expected = (x - 2) ** 2 * (3 * (x * x + 3 * x + 1) + (x - 2) * (2 * x + 3))
        assert sum(i * c * x ** (i - 1) for i, c in enumerate(coeff) if i) == expected


def test_synthetic_structural_key():
    items = cases(175, groups=4)
    assert Counter(r.valid for r in items) == {True: 64, False: 64, None: 8}
    assert all(len(r.claim.get("candidate", "")) <= 256 for r in items)
