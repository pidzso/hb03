"""Exact check of the dual certificates of Proposition 3 (shares no code with make_cert.py).

usage: python3 check_cert.py n m cert_<n><m>.json[.gz]

The certificate lists nonnegative rational multipliers for orbits (under renaming agents and houses) of
  dominance inequalities   D(P,i,k):   x_i(P, U_k(>_i)) - RSD_i(P, U_k(>_i)) >= 0,
  adjacent-swap inequalities S(P,i,t,k): x_i(P, U_k(>_i)) - x_i(P^(i,t), U_k(>_i)) >= 0,
where P^(i,t) is P with the houses in positions t and t+1 of agent i's ranking exchanged (t = 1..m-1) and
U_k(>) is the set of the k best houses. Every labelled inequality gets the multiplier of its orbit (0 if
the orbit is not listed). For any x that is a mixture of efficient assignments at every profile,
  G(x) + sum mult * D(x) + sum mult * S(x) = const + sum_P sum_i sum_h c_{P,i,h} x_{ih}(P)
                                          <= const + sum_P max_{a efficient at P} sum_i c_{P,i,a(i)} =: B,
so every ex-post efficient mechanism that satisfies all D and S has total gain G <= B. Because the
multipliers depend only on orbits, c is invariant under renaming, and the sum over all (m!)^n profiles
is computed over orbit representatives weighted by orbit sizes. Everything below is exact (Fractions).
The script also computes, exactly, the total gain of reverse RSD (= last-pair RSD when m = 3), which
satisfies all D and S by Theorem 1; B equal to it shows that the bound is attained.
"""
import gzip, itertools, json, sys
from functools import lru_cache
from fractions import Fraction as Q
from math import factorial

n, m = int(sys.argv[1]), int(sys.argv[2])
cert = json.load((gzip.open if sys.argv[3].endswith('.gz') else open)(sys.argv[3], 'rt'))
assert (cert['n'], cert['m']) == (n, m)
letters = 'abcdefgh'[:m]
rankings = [''.join(p) for p in itertools.permutations(letters)]
renamings = [dict(zip(letters, p)) for p in itertools.permutations(letters)]


def rename(s, r):
    return ''.join(r[c] for c in s)


@lru_cache(maxsize=None)
def orbit_key(own, others):
    """canonical form of (one agent's ranking, multiset of the other agents' rankings)"""
    return min((rename(own, r), tuple(sorted(rename(o, r) for o in others))) for r in renamings)


def swapped(s, t):          # exchange positions t and t+1 (1-based t)
    l = list(s); l[t - 1], l[t] = l[t], l[t - 1]
    return ''.join(l)


# ---- read the multipliers, canonicalizing every key ourselves
mD, mS = {}, {}
for own, others, k, q in cert['dominance']:
    key = (orbit_key(own, tuple(others)), k)
    assert key not in mD and Q(q) > 0 and 1 <= k <= m
    mD[key] = Q(q)
for own, others, t, k, q in cert['swap']:
    key = (orbit_key(own, tuple(others)), t, k)
    assert key not in mS and Q(q) > 0 and 1 <= t <= m - 1 and 1 <= k <= m
    mS[key] = Q(q)

# ---- orbit representatives of profiles (multisets of rankings up to renaming houses) with sizes
def count_labelled(ms):
    c = factorial(n)
    for x in set(ms):
        c //= factorial(ms.count(x))
    return c

orbits = {}
for ms in itertools.combinations_with_replacement(rankings, n):
    rep = min(tuple(sorted(rename(x, r) for x in ms)) for r in renamings)
    orbits[rep] = orbits.get(rep, 0) + count_labelled(ms)
assert sum(orbits.values()) == factorial(m) ** n


def serial_dictatorship(P, order):
    left, out = set(letters), [None] * n
    for i in order:
        for h in P[i]:
            if h in left:
                out[i] = h; left.discard(h); break
    return tuple(out)


def leftover(P, front):
    left = set(letters)
    for i in front:
        left.discard(next(h for h in P[i] if h in left))
    (h,) = left
    return h


B = Q(0)
G_rev = Q(0)
for P, size in orbits.items():
    outcomes = {}
    for order in itertools.permutations(range(n)):
        a = serial_dictatorship(P, order)
        outcomes[a] = outcomes.get(a, 0) + 1
    rsd = [{h: Q(0) for h in letters} for _ in range(n)]
    for a, c in outcomes.items():
        for i in range(n):
            if a[i] is not None:
                rsd[i][a[i]] += Q(c, factorial(n))
    # reverse RSD: the leftover of the front goes to the second contender iff the reversed front leaves a
    # different house and the two contenders disagree on the two houses
    rev = [{h: Q(0) for h in letters} for _ in range(n)]
    for order in itertools.permutations(range(n)):
        front, i, j = order[:m - 1], order[m - 1], order[m]
        L, L2 = leftover(P, front), leftover(P, front[::-1])
        a = serial_dictatorship(P, front)
        win = j if (L != L2 and P[i].index(L2) < P[i].index(L) and P[j].index(L) < P[j].index(L2)) else i
        for f in front:
            rev[f][a[f]] += Q(1, factorial(n))
        rev[win][L] += Q(1, factorial(n))
    const = Q(0)
    c = [{} for _ in range(n)]
    for i in range(n):
        own, others = P[i], P[:i] + P[i + 1:]
        key = orbit_key(own, others)
        for k in range(1, m + 1):
            r = sum(rsd[i][h] for h in own[:k])
            const -= r * (1 + mD.get((key, k), 0))
        for h in letters:
            rank = own.index(h) + 1
            v = Q(m + 1 - rank)                                   # objective G
            for k in range(rank, m + 1):
                v += mD.get((key, k), 0)                          # D(P,i,k)
                for t in range(1, m):
                    v += mS.get((key, t, k), 0)                   # S(P,i,t,k), P truthful
            for t in range(1, m):                                 # S(P',i,t,k) with P'^(i,t) = P
                own2 = swapped(own, t)
                key2 = orbit_key(own2, others)
                for k in range(own2.index(h) + 1, m + 1):
                    v -= mS.get((key2, t, k), 0)
            c[i][h] = v
        G_rev += size * sum(Q(m + 1 - own.index(h) - 1) * (rev[i][h] - rsd[i][h]) for h in letters)
    best = max(sum(c[i][a[i]] for i in range(n) if a[i] is not None) for a in outcomes)
    B += size * (best + const)

print(f'(n,m)=({n},{m}): {len(orbits)} profile orbits ({factorial(m) ** n} profiles); certificate with '
      f'{len(mD)} dominance and {len(mS)} adjacent-swap multipliers, all positive rationals')
show = lambda q: str(q) if q.denominator == 1 else f'{float(q):.9f} (not an integer)'
print(f'certified upper bound on G for ex-post efficient mechanisms satisfying all D and S: B = {show(B)}')
print(f'total gain of reverse RSD (exact): {show(G_rev)}')
print('CERTIFICATE VALID: bound attained' if B == G_rev else f'CERTIFICATE DOES NOT MATCH: B - G = {float(B - G_rev):.3e}')
