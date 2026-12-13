"""(n, m) = (4, 3): exact check of last-pair RSD on all 6^4 = 1296 profiles.

Checks in rational arithmetic that last-pair RSD (Definition 1 with the swap) treats equals
equally, is strategy-proof against every misreport and is at least as good as RSD for every
agent at every profile; counts the profiles at which it differs from RSD and the agents who
are strictly better off; and computes its total gain G (Definition 2), which should be 72.
Ex-post efficiency holds by construction (every outcome is a serial dictatorship outcome).
"""
import itertools
from fractions import Fraction

n, m = 4, 3
R = list(itertools.permutations(range(m)))          # rankings, best first
ORD = list(itertools.permutations(range(n)))


def lottery(prof, correlated):
    """n x (m+1) matrix of probabilities; column m is 'nothing'."""
    X = [[Fraction(0)] * (m + 1) for _ in range(n)]
    for d in ORD:
        front, i, j = d[:m - 1], d[m - 1], d[m]
        avail = set(range(m))
        for a in front:
            h = next(h for h in R[prof[a]] if h in avail)
            avail.discard(h); X[a][h] += 1
        (L,) = avail
        win, lose = i, j
        if correlated:
            sw = front[:-2] + (front[-1], front[-2])
            av2 = set(range(m))
            for a in sw:
                av2.discard(next(h for h in R[prof[a]] if h in av2))
            (L2,) = av2
            if L != L2:
                pi = R[prof[i]].index(L) < R[prof[i]].index(L2)
                pj = R[prof[j]].index(L) < R[prof[j]].index(L2)
                if pi != pj:
                    win, lose = (i, j) if pi else (j, i)
        X[win][L] += 1; X[lose][m] += 1
        for a in d[m + 1:]:
            X[a][m] += 1
    return [[x / len(ORD) for x in row] for row in X]


def cum(row, r, k):
    return sum(row[h] for h in R[r][:k])


profiles = list(itertools.product(range(len(R)), repeat=n))
F = {p: lottery(p, True) for p in profiles}
B = {p: lottery(p, False) for p in profiles}
sp = ete = worse = changed = better = 0
G = Fraction(0)
for p in profiles:
    X, Y = F[p], B[p]
    if X != Y:
        changed += 1
    for k in range(n):
        d = [cum(X[k], p[k], t) - cum(Y[k], p[k], t) for t in range(1, m + 1)]
        G += sum(d)
        worse += min(d) < 0
        better += min(d) >= 0 and max(d) > 0
        for k2 in range(n):
            ete += p[k2] == p[k] and X[k2] != X[k]
        for r2 in range(len(R)):
            q = list(p); q[k] = r2; Z = F[tuple(q)]
            sp += any(cum(Z[k], p[k], t) > cum(X[k], p[k], t) for t in range(1, m + 1))
print("profiles", len(profiles), "| SP violations", sp, "| ETE violations", ete,
      "| worse than RSD", worse)
print("profiles changed", changed, "| (profile, agent) pairs strictly better", better,
      "| total gain G =", G)
