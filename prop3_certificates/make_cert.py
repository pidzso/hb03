"""Find the dual certificate of Proposition 3: nonnegative multipliers, constant on renaming orbits, for
  (D) the dominance inequalities   x_i(P, U_k(>_i)) - x^RSD_i(P, U_k(>_i)) >= 0       (all P, i, k), and
  (S) the strategy-proofness inequalities for adjacent swaps
                                   x_i(P, U_k(>_i)) - x_i(P^(i,t), U_k(>_i)) >= 0      (all P, i, t, k),
      where P^(i,t) is P with the houses in positions t, t+1 of agent i's ranking exchanged,
such that for EVERY assignment matrix x that is a mixture of efficient assignments at each profile,
  G(x) + sum_D alpha * D(x) + sum_S beta * S(x)  <=  B.
Then every ex-post efficient mechanism that satisfies (D) and (S) has G <= B (weak duality).

The multipliers minimizing B solve the linear program
  minimize   sum_P [ max_{a in E(P)} sum_i c_{P,i,a(i)} ]  -  sum_{P,i,k} r_{P,i,k} (1 + alpha_{P,i,k})
where c_{P,i,h} is the coefficient of x_{ih}(P) in G + alpha.D + beta.S and r is RSD's value. With
orbit-constant multipliers, c is invariant under renaming, so the sums over all (m!)^n profiles reduce to
sums over orbit representatives weighted by orbit sizes. This script solves that program with HiGHS,
rounds the multipliers to rationals and writes them to cert_<n><m>.json, keyed by canonical orbit
representatives. The certificate is then checked by check_cert.py, which shares no code with this file.

usage: python3 make_cert.py n m [max_denominator] [highs|highs-ipm|highs-ds] [--support FILE]
  --support FILE: only use the multipliers listed (with any value) in the certificate FILE, e.g. the one written by
  make_cert_from_topsets.py; all other multipliers are fixed to 0. This makes the program much smaller.
  --elim: substitute the coefficients c(P,i,h) into the assignment rows instead of keeping them as variables.
"""
import itertools, json, sys, time
from fractions import Fraction
from math import factorial
from collections import Counter
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

n, m = int(sys.argv[1]), int(sys.argv[2])
elim = '--elim' in sys.argv
if elim:
    sys.argv.remove('--elim')
support_file = None
if '--support' in sys.argv:
    q = sys.argv.index('--support'); support_file = sys.argv[q + 1]; del sys.argv[q:q + 2]
maxden = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
method = sys.argv[4] if len(sys.argv) > 4 else 'highs'
outname = f'cert_{n}{m}.json' if method == 'highs' else f'cert_{n}{m}_{method}.json'
t0 = time.time()
R = list(itertools.permutations(range(m)))                     # rankings, best first
rid = {r: k for k, r in enumerate(R)}
SIG = list(itertools.permutations(range(m)))                   # house renamings h -> s[h]
act = [[rid[tuple(s[h] for h in r)] for r in R] for s in SIG]
swp = [[rid[r[:t] + (r[t + 1], r[t]) + r[t + 2:]] for t in range(m - 1)] for r in R]
pos = [{h: p for p, h in enumerate(r)} for r in R]


def canon_profile(M):
    return min(tuple(sorted(a[x] for x in M)) for a in act)


_kc = {}
def key_pi(own, others):
    """canonical representative of the orbit of (agent's ranking, multiset of the others' rankings)"""
    k = (own, others)
    if k not in _kc:
        _kc[k] = min((a[own], tuple(sorted(a[x] for x in others))) for a in act)
    return _kc[k]


def multinom(M):
    c = factorial(len(M))
    for v in Counter(M).values():
        c //= factorial(v)
    return c


# orbit representatives of profiles and orbit sizes (labelled profiles per orbit)
size = Counter()
for M in itertools.combinations_with_replacement(range(len(R)), n):
    size[canon_profile(M)] += multinom(M)
reps = sorted(size)
assert sum(size.values()) == factorial(m) ** n
orders = list(itertools.permutations(range(n)))


def sd(prof, order):
    taken, a = set(), [m] * n
    for i in order:
        for h in R[prof[i]]:
            if h not in taken:
                a[i] = h; taken.add(h); break
    return tuple(a)


allowed = None
if support_file:
    _cs = json.load(open(support_file))
    _r = {''.join('abcdefgh'[h] for h in r): k for k, r in enumerate(R)}
    _k = lambda own, others: key_pi(_r[own], tuple(_r[o] for o in others))
    allowed = {('D', _k(e[0], e[1]), e[2]) for e in _cs['dominance']} | \
              {('S', _k(e[0], e[1]), e[2] - 1, e[3]) for e in _cs['swap']}
alpha, beta = {}, {}            # orbit key -> variable index
def var(d, key):
    if key not in d:
        d[key] = len(d)
    return d[key]

C_rows = []                     # (rep index, i, h, [(kind, key, coef)], const)
E_all, rconst = [], []          # efficient assignments per rep; RSD terms per rep: [(alpha key, r)]
for p, P in enumerate(reps):
    outs = Counter(sd(P, o) for o in orders)
    E_all.append(sorted(outs))
    xr = np.zeros((n, m + 1))
    for a, c in outs.items():
        for i in range(n):
            xr[i, a[i]] += c
    xr /= factorial(n)
    terms = []
    for i in range(n):
        own, others = P[i], P[:i] + P[i + 1:]
        kp = key_pi(own, others)
        for k in range(1, m + 1):
            r = xr[i, list(R[own][:k])].sum()
            terms.append((('D', kp, k), r))
        for h in range(m):
            rank = pos[own][h] + 1
            entries = []
            for k in range(rank, m + 1):
                entries.append(('D', kp, k, 1))
                for t in range(m - 1):
                    entries.append(('S', kp, t, k, 1))
            for t in range(m - 1):
                own2 = swp[own][t]
                kp2 = key_pi(own2, others)
                for k in range(pos[own2][h] + 1, m + 1):
                    entries.append(('S', kp2, t, k, -1))
            C_rows.append((p, i, h, entries, m + 1 - rank))
    rconst.append(terms)

if allowed is not None:
    C_rows = [(p, i, h, [e for e in entries if e[:-1] in allowed], w) for (p, i, h, entries, w) in C_rows]
for (_, _, _, entries, _) in C_rows:
    for e in entries:
        if e[0] == 'D':
            var(alpha, (e[1], e[2]))
        else:
            var(beta, (e[1], e[2], e[3]))
nA, nB = len(alpha), len(beta)
nC = len(C_rows)
nU = len(reps)
cidx = {(p, i, h): nA + nB + j for j, (p, i, h, _, _) in enumerate(C_rows)}
uoff = nA + nB + nC
nv = uoff + nU
print(f'(n,m)=({n},{m}): {len(reps)} profile orbits, {sum(len(e) for e in E_all)} efficient assignments, '
      f'{nA} dominance and {nB} swap multipliers; built in {time.time() - t0:.1f}s', flush=True)

if elim:
    # variables: alpha, beta, u; one row per efficient assignment: sum_i c_{p,i,a(i)} - u_p <= 0
    nv = nA + nB + nU
    uoff = nA + nB
    coef = {}
    for (p, i, h, entries, w) in C_rows:
        agg = Counter()
        for e in entries:
            j = alpha[(e[1], e[2])] if e[0] == 'D' else nA + beta[(e[1], e[2], e[3])]
            agg[j] += e[-1]
        coef[(p, i, h)] = ({j: v for j, v in agg.items() if v}, w)
    r_, c_, v_, bub = [], [], [], []
    row = 0
    for p, E in enumerate(E_all):
        for a in E:
            agg, const_a = Counter(), 0
            for i in range(n):
                if a[i] < m:
                    d, w = coef[(p, i, a[i])]
                    const_a += w
                    for j, v in d.items():
                        agg[j] += v
            for j, v in agg.items():
                if v:
                    r_.append(row); c_.append(j); v_.append(float(v))
            r_.append(row); c_.append(uoff + p); v_.append(-1.0)
            bub.append(-float(const_a))
            row += 1
    Aub = coo_matrix((v_, (r_, c_)), shape=(row, nv)).tocsr()
    Aeq, beq_arr = None, None
    b_ub = np.array(bub)
    bounds = [(0, None)] * (nA + nB) + [(None, None)] * nU
else:
    b_ub = None
# equality rows: C_{p,i,h} - sum(alpha/beta coefficients) = objective weight
if not elim:
  r_, c_, v_, beq = [], [], [], []
  for row, (p, i, h, entries, w) in enumerate(C_rows):
      r_.append(row); c_.append(cidx[(p, i, h)]); v_.append(1.0)
      agg = Counter()
      for e in entries:
          j = alpha[(e[1], e[2])] if e[0] == 'D' else nA + beta[(e[1], e[2], e[3])]
          agg[j] += e[-1]
      for j, v in agg.items():
          if v:
              r_.append(row); c_.append(j); v_.append(-float(v))
      beq.append(float(w))
  Aeq = coo_matrix((v_, (r_, c_)), shape=(nC, nv)).tocsr()
  # inequality rows: sum_i C_{p,i,a(i)} - u_p <= 0 for every efficient assignment a
  r_, c_, v_ = [], [], []
  row = 0
  for p, E in enumerate(E_all):
      for a in E:
          for i in range(n):
              if a[i] < m:
                  r_.append(row); c_.append(cidx[(p, i, a[i])]); v_.append(1.0)
          r_.append(row); c_.append(uoff + p); v_.append(-1.0)
          row += 1
  Aub = coo_matrix((v_, (r_, c_)), shape=(row, nv)).tocsr()
cost = np.zeros(nv)
const = 0.0
for p, terms in enumerate(rconst):
    cost[uoff + p] += size[reps[p]]
    for (kind, kp, k), r in terms:
        if (kp, k) in alpha:
            cost[alpha[(kp, k)]] -= size[reps[p]] * r
        const -= size[reps[p]] * r
if not elim:
    bounds = [(0, None)] * (nA + nB) + [(None, None)] * (nC + nU)
    b_ub = np.zeros(row)
    beq_arr = np.array(beq)
t1 = time.time()
res = linprog(cost, A_ub=Aub, b_ub=b_ub, A_eq=Aeq, b_eq=beq_arr, bounds=bounds, method=method)
assert res.status == 0, res.message
print(f'LP solved in {time.time() - t1:.1f}s: bound B = {res.fun + const:.6f}', flush=True)

# round to rationals and write the certificate (canonical orbit keys, rankings written as strings)
L = 'abcdefgh'
name = lambda ri: ''.join(L[h] for h in R[ri])
cert = {'n': n, 'm': m, 'dominance': [], 'swap': []}
for (kp, k), j in alpha.items():
    q = Fraction(res.x[j]).limit_denominator(maxden)
    if q > 0:
        cert['dominance'].append([name(kp[0]), [name(x) for x in kp[1]], k, str(q)])
for (kp, t, k), j in beta.items():
    q = Fraction(res.x[nA + j]).limit_denominator(maxden)
    if q > 0:
        cert['swap'].append([name(kp[0]), [name(x) for x in kp[1]], t + 1, k, str(q)])
cert['dominance'].sort(); cert['swap'].sort()
with open(outname, 'w') as f:
    json.dump(cert, f, separators=(',', ':'))
print(f"wrote {outname}: {len(cert['dominance'])} positive dominance and {len(cert['swap'])} positive "
      f"swap multipliers (max denominator {maxden}); total time {time.time() - t0:.1f}s")
