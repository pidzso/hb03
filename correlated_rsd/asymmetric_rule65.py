"""Remark 1: a comparison rule that is not symmetric can make an agent worse off than RSD.

(n, m) = (6, 5), houses a b c v e, and the rule that always compares the front order F with
F tau for the cyclic permutation tau = (1 2 4) of the four front positions
((F tau)_t = F_{tau(t)}). Exact computation over all 720 orders.
"""
import itertools
from fractions import Fraction

H = "abcve"
prof = ["abcve", "avbce", "abecv", "abcve", "abcve", "evcba"]   # agents 1..6
tau = {1: 2, 2: 4, 3: 3, 4: 1}


def leftover(front):
    avail = set(H)
    for a in front:
        avail.discard(next(h for h in prof[a] if h in avail))
    (left,) = avail
    return left


def prefers(a, x, y):
    return prof[a].index(x) < prof[a].index(y)


def house_prob(compare):
    got = [Fraction(0)] * 6
    orders = list(itertools.permutations(range(6)))
    for d in orders:
        front, i, j = d[:4], d[4], d[5]
        L = leftover(front)
        L2 = leftover(tuple(front[tau[t] - 1] for t in range(1, 5))) if compare else L
        win = i
        if L != L2 and prefers(i, L, L2) != prefers(j, L, L2):
            win = i if prefers(i, L, L2) else j
        for a in list(front) + [win]:
            got[a] += Fraction(1, len(orders))
    return got


rsd, cor = house_prob(False), house_prob(True)
for a in range(6):
    print(f"agent {a + 1}: P(house) RSD {rsd[a]}, asymmetric rule {cor[a]}")
