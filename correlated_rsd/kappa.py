"""Proposition 2: kappa, the probability under impartial culture that the front order and the
comparison order leave different houses, computed exactly by enumerating all fronts.

The front has m-1 agents with independent uniform rankings and a uniform order. Prints kappa
for the swap and the reversal for m = 3, 4, and the total gains
G = (m!)^n (m+1)/12 kappa at (4,3) for last-pair RSD (72) and at (5,4) for reverse RSD
(1,036,800).
"""
import itertools
from fractions import Fraction
from math import factorial


def leftover(front_rankings, m):
    avail = set(range(m))
    for r in front_rankings:
        avail.discard(next(h for h in r if h in avail))
    (left,) = avail
    return left


def kappa(m, perm):
    R = list(itertools.permutations(range(m)))
    orders = list(itertools.permutations(range(m - 1)))
    diff = total = 0
    for prof in itertools.product(R, repeat=m - 1):
        for F in orders:
            Ft = tuple(F[perm[t]] for t in range(m - 1))
            diff += leftover([prof[a] for a in F], m) != leftover([prof[a] for a in Ft], m)
            total += 1
    return Fraction(diff, total)


for m in (3, 4):
    k = m - 1
    swap = list(range(k - 2)) + [k - 1, k - 2]
    rev = list(range(k))[::-1]
    print(f"m={m}: kappa(swap) = {kappa(m, swap)}, kappa(reversal) = {kappa(m, rev)}")
G = lambda n, m, kap: factorial(m) ** n * Fraction(m + 1, 12) * kap
print("G(last-pair RSD) at (4,3):", G(4, 3, kappa(3, [1, 0])))
print("G(reverse RSD) at (5,4):", G(5, 4, kappa(4, [2, 1, 0])))
