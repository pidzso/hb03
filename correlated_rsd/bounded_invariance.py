"""Check bounded invariance (Bogomolnaia and Heo 2012; Basteck and Ehlers 2025) of correlated RSD.

A mechanism is boundedly invariant if, whenever agent k changes his ranking only below a house a
(the two rankings agree from the top down to a), every agent's probability of every house that k
ranks at least as high as a stays the same.

usage: python3 bounded_invariance.py n m rule [samples]
  rule: swap (last-pair RSD) or reversal (reverse RSD)
  samples: number of random (profile, agent, a, new ranking) tests; 0 = exhaustive (small cases)
Prints the number of violations and the first violation found, in exact rational arithmetic.
"""
import itertools, random, sys
from fractions import Fraction
from math import factorial


def correlated_rsd(P, m, tau):
    """Random assignment of f_rho at profile P (list of rankings, best first) for the point mass on
    the permutation tau of front positions (tau[t] = position compared with t)."""
    n = len(P)
    pos = [{h: r for r, h in enumerate(rk)} for rk in P]
    x = [[Fraction(0)] * (m + 1) for _ in range(n)]
    w = Fraction(1, factorial(n))

    def run(F):
        taken, got = set(), {}
        for ag in F:
            h = next(h for h in P[ag] if h not in taken)
            got[ag] = h
            taken.add(h)
        return got, next(h for h in range(m) if h not in taken)

    for d in itertools.permutations(range(n)):
        F = d[:m - 1]
        got, L = run(F)
        _, L2 = run(tuple(F[tau[t]] for t in range(m - 1)))
        i, j = d[m - 1], d[m]
        win = j if (L != L2 and pos[i][L2] < pos[i][L] and pos[j][L] < pos[j][L2]) else i
        for ag, h in got.items():
            x[ag][h] += w
        x[win][L] += w
        for ag in d[m - 1:]:
            if ag != win:
                x[ag][m] += w
    return x


def tests(n, m, samples, rng):
    rankings = list(itertools.permutations(range(m)))
    if samples == 0:
        for P in itertools.product(rankings, repeat=n):
            for k in range(n):
                for t in range(1, m - 1):          # a = P[k][t-1]; something below a can change
                    for tail in itertools.permutations(P[k][t:]):
                        if tail != P[k][t:]:
                            yield list(P), k, t, P[k][:t] + tail
    else:
        for _ in range(samples):
            P = [rng.choice(rankings) for _ in range(n)]
            k = rng.randrange(n)
            t = rng.randrange(1, m - 1)
            tail = list(P[k][t:])
            while tuple(tail) == P[k][t:]:
                rng.shuffle(tail)
            yield P, k, t, P[k][:t] + tuple(tail)


if __name__ == '__main__':
    n, m, rule = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    samples = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    if rule == 'swap':
        tau = list(range(m - 1)); tau[m - 3], tau[m - 2] = tau[m - 2], tau[m - 3]
    else:
        tau = list(range(m - 2, -1, -1))
    rng = random.Random(1)
    cache = {}
    def X(P):
        key = tuple(P)
        if key not in cache:
            cache[key] = correlated_rsd(P, m, tau)
        return cache[key]
    count = viol = 0
    first = None
    for P, k, t, new in tests(n, m, samples, rng):
        count += 1
        Q = list(P); Q[k] = tuple(new)
        x, y = X(P), X(Q)
        U = P[k][:t]
        bad = [(j, h, x[j][h], y[j][h]) for j in range(n) for h in U if x[j][h] != y[j][h]]
        if bad:
            viol += 1
            if first is None:
                first = (P, k, new, bad)
        if len(cache) > 200000:
            cache.clear()
    print(f'n={n} m={m} rule={rule}: {count} tests, {viol} violations')
    if first:
        P, k, new, bad = first
        name = lambda r: ''.join('abcdefgh'[h] for h in r)
        print('profile', [name(r) for r in P], 'agent', k + 1, 'changes to', name(new))
        for j, h, a, b in bad:
            print(f'  agent {j + 1}, house {"abcdefgh"[h]}: {a} -> {b}')
