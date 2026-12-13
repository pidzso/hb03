"""Find the dual certificate of Proposition 3 through the top-set formulation (faster than make_cert.py at (5,4)).

usage: PYTHONPATH=../colgen python3 make_cert_from_topsets.py n m

1. Solve (LP), restricted to anonymous and neutral mechanisms, in the top-set formulation of ../colgen/cg.py with
   all columns (the same program as ../colgen/full_only.py), and compute the duals of its optimal basis exactly
   (topset_duals.py: iterative refinement in rational arithmetic). The duals of the linking rows give, for each
   orbit representative P, agent i and house h, a coefficient y(P,i,h) with sum_i y(P,i,a(i)) <= z(P) for every
   efficient assignment a at P (dual feasibility of the columns).
2. Average y over the symmetries of P and divide by the orbit size of P; call the result target(P,i,h).
3. For each orbit of (agent i, rankings of the others) solve a small linear program over the m! rankings of i:
   find nonnegative multipliers for the dominance and adjacent-swap inequalities of this group (one variable per
   orbit of inequalities) such that the coefficient c_{P,i,h} of x_{ih}(P) in G + alpha.D + beta.S equals
   target(P,i,h) for every ranking of i and house h, maximizing the RSD-weighted sum of the dominance multipliers.
   The groups are independent because an adjacent-swap inequality only involves profiles that differ in the
   ranking of one agent.
   Each local program is solved in floating point and then re-solved exactly, in rational arithmetic, on the
   support of its floating-point solution.
4. Write cert_<n><m>.json.gz (gzipped JSON in the format of make_cert.py); check it with check_cert.py.
"""
import itertools, json, sys, time
from fractions import Fraction
from math import factorial
from collections import Counter, defaultdict
import numpy as np
from scipy.optimize import linprog
from cg import Market, build
from topset_duals import solve_topset_exact

n, m = int(sys.argv[1]), int(sys.argv[2])
t0 = time.time()
market = Market(n, m)
data = build(market)
reps, link_id = data[0], data[8]
G, yq, ynorm = solve_topset_exact(market, data, basis_file=f'basis_{n}{m}.bas')   # exact duals of linking rows
print(f'(n,m)=({n},{m}): G* = {G:.6f} ({time.time() - t0:.0f}s)', flush=True)
R, act = market.R, market.ract
rid = market.rid

# orbit sizes of the representatives
size = Counter()
for M in itertools.combinations_with_replacement(range(len(R)), n):
    c = factorial(n)
    for v in Counter(M).values():
        c //= factorial(v)
    size[market.canon_profile(M)] += c
assert sum(size.values()) == factorial(m) ** n

# 2. symmetrize y at each representative and divide by the orbit size
target = {}
for p, P in enumerate(reps):
    parent = {(i, h): (i, h) for i in range(n) for h in range(m)}
    def find(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]; u = parent[u]
        return u
    def union(u, v):
        parent[find(u)] = find(v)
    for si, s in enumerate(market.S):
        a = act[si]
        if tuple(sorted(int(a[x]) for x in P)) != P:
            continue
        for i in range(n):
            for j in range(n):
                if P[j] == int(a[P[i]]):
                    for h in range(m):
                        union((i, h), (j, s[h]))
    groups = defaultdict(list)
    for u in parent:
        groups[find(u)].append(u)
    for g in groups.values():
        v = sum(yq[link_id[(p, i, h)]] for i, h in g) / len(g)
        for u in g:
            target[(P, u[0], u[1])] = v / size[P]

# 3. local programs, one per orbit of (agent's ranking ignored, multiset of the others' rankings)
swp = [[rid[r[:t] + (r[t + 1], r[t]) + r[t + 2:]] for t in range(m - 1)] for r in R]
pos = [{h: q for q, h in enumerate(r)} for r in R]
_kc = {}
def key_pi(own, others):
    k = (own, others)
    if k not in _kc:
        _kc[k] = min((int(a[own]), tuple(sorted(int(a[x]) for x in others))) for a in act)
    return _kc[k]

def solve_exact(rows, rhs, cols):
    """exact solution of sum_c rows[q][c] x_c = rhs[q] with x supported on cols (Gaussian elimination)"""
    M = [[Fraction(r.get(c, 0)) for c in cols] + [b] for r, b in zip(rows, rhs)]
    piv, rnk = [], 0
    for c in range(len(cols)):
        pr = next((q for q in range(rnk, len(M)) if M[q][c] != 0), None)
        if pr is None:
            continue
        M[rnk], M[pr] = M[pr], M[rnk]
        inv = 1 / M[rnk][c]
        M[rnk] = [v * inv for v in M[rnk]]
        for q in range(len(M)):
            if q != rnk and M[q][c] != 0:
                f = M[q][c]
                M[q] = [a - f * b for a, b in zip(M[q], M[rnk])]
        piv.append(c); rnk += 1
    if any(all(v == 0 for v in row[:-1]) and row[-1] != 0 for row in M):
        return None                                    # inconsistent
    x = {cols[c]: Fraction(0) for c in range(len(cols))}
    for q, c in enumerate(piv):
        x[cols[c]] = M[q][-1]
    return x


def rsd_top(own, others):
    """RSD's probability that an agent with ranking own gets one of his k best houses, k = 1..m"""
    prof = (own,) + others
    cnt = np.zeros(m + 1)
    for order in itertools.permutations(range(n)):
        taken = set()
        for i in order:
            h = next((h for h in R[prof[i]] if h not in taken), None)
            if h is not None:
                taken.add(h)
            if i == 0:
                if h is not None:
                    cnt[pos[own][h] + 1:] += 1
                break
    return cnt[1:] / factorial(n)

others_reps = sorted({tuple(sorted(int(act[si][x]) for x in M)) for M in
                      itertools.combinations_with_replacement(range(len(R)), n - 1)
                      for si in [0]})
others_reps = sorted({min(tuple(sorted(int(a[x]) for x in M)) for a in act) for M in others_reps})
alpha, beta = {}, {}
worst = 0.0
for M in others_reps:
    avar, bvar = {}, {}
    rows, rhs, robj = [], [], defaultdict(float)
    for own in range(len(R)):
        kp = key_pi(own, M)
        # target coefficients: map the labelled profile (own, M) to its representative
        prof = (own,) + M
        for si, a in enumerate(act):
            img = tuple(sorted(int(a[x]) for x in prof))
            if img in size:
                break
        s = market.S[si]
        j = img.index(int(a[own]))
        r = rsd_top(own, M)
        for k in range(1, m + 1):
            avar.setdefault((kp, k), len(avar))
            robj[('a', avar[(kp, k)])] += r[k - 1]
        for h in range(m):
            rank = pos[own][h] + 1
            row = defaultdict(float)
            for k in range(rank, m + 1):
                row[('a', avar.setdefault((kp, k), len(avar)))] += 1
                for t in range(m - 1):
                    row[('b', bvar.setdefault((kp, t, k), len(bvar)))] += 1
            for t in range(m - 1):
                own2 = swp[own][t]
                kp2 = key_pi(own2, M)
                for k in range(pos[own2][h] + 1, m + 1):
                    row[('b', bvar.setdefault((kp2, t, k), len(bvar)))] -= 1
            rows.append(row)
            rhs.append(target[(img, j, s[h])] - (m + 1 - rank))
    na, nb = len(avar), len(bvar)
    A = np.zeros((len(rows), na + nb))
    for q, row in enumerate(rows):
        for (kind, v), c in row.items():
            A[q, v if kind == 'a' else na + v] += c
    cost = np.zeros(na + nb)
    for (kind, v), c in robj.items():
        cost[v] -= c                      # maximize the RSD-weighted dominance multipliers
    sol = linprog(cost, A_eq=A, b_eq=np.array([float(b) for b in rhs]), bounds=[(0, None)] * (na + nb),
                  method='highs')
    assert sol.status == 0, (M, sol.message)
    worst = max(worst, float(np.abs(A @ sol.x - np.array([float(b) for b in rhs])).max()))
    exrows = [{(v if kind == 'a' else na + v): c for (kind, v), c in row.items()} for row in rows]
    supp_ = [v for v in range(na + nb) if sol.x[v] > 1e-9]
    x = solve_exact(exrows, rhs, supp_)
    assert x is not None and all(val >= 0 for val in x.values()), ('exact solve failed', M)
    for key, v in avar.items():
        alpha[key] = x.get(v, Fraction(0))
    for key, v in bvar.items():
        beta[key] = x.get(na + v, Fraction(0))
print(f'local programs solved for {len(others_reps)} orbits of the others\' rankings; max residual {worst:.2e} '
      f'({time.time() - t0:.0f}s)', flush=True)

L = 'abcdefgh'
name = lambda ri: ''.join(L[h] for h in R[ri])
cert = {'n': n, 'm': m, 'dominance': [], 'swap': []}
for (kp, k), q in alpha.items():
    if q > 0:
        cert['dominance'].append([name(kp[0]), [name(y) for y in kp[1]], k, str(q)])
for (kp, t, k), q in beta.items():
    if q > 0:
        cert['swap'].append([name(kp[0]), [name(y) for y in kp[1]], t + 1, k, str(q)])
cert['dominance'].sort(); cert['swap'].sort()
import gzip
with gzip.open(f'cert_{n}{m}.json.gz', 'wt') as f:
    json.dump(cert, f, separators=(',', ':'))
print(f"wrote cert_{n}{m}.json.gz: {len(cert['dominance'])} positive dominance and {len(cert['swap'])} positive swap "
      f"multipliers (exact); total time {time.time() - t0:.0f}s")
