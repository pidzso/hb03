"""Column generation for the program (LP) of Theorem 2: the largest total gain over RSD of a
mechanism that is ex-post efficient, strategy-proof, anonymous and neutral (hence treats equals
equally) and weakly dominates RSD.

Formulation (Section 4.3 of the paper)
  * Profiles are represented by one profile per orbit of the renaming group S_n x S_m.
  * Top-set variables f_K, one per orbit K of triples (i, P_{-i}, T): the probability that agent i
    receives a house in T when he reports any ranking with top set T (well defined by Lemma 2).
    Strategy-proofness is equivalent to submodularity of T -> f(i, P_{-i}, T) (adjacent swaps).
    Dominance of RSD is the bound f_K >= b_K, b_K = RSD's value.
  * Columns are pairs (profile orbit P, efficient assignment a at P), weight lambda_{P,a} >= 0:
        sum_a lambda_{P,a} = 1,
        sum_a lambda_{P,a} [a(i) = h] = f(i, P_{-i}, U_i(h) + h) - f(i, P_{-i}, U_i(h))  (link rows),
    where U_i(h) is the set of houses that i ranks above h.
  * Objective: sum_K W_K f_K, W_K = (number of labelled triples in K) * |T|! (m-|T|)!; the total
    gain is the objective minus its value at f = b.
Restricted master: Phase I minimizes artificial deviations in the link rows, starting from one
column per profile; Phase II maximizes the gain. Pricing: for each profile, the efficient
assignment with the largest dual weight (all efficient assignments of a profile are precomputed by
a memoized recursion over (remaining agents, remaining houses)); every profile with positive
reduced profit receives its best column. LPs are solved by HiGHS through scipy.

usage: python3 cg.py n m [--full] [--k K]   (--full also solves the master with all columns at once;
       --k K adds up to K profitable columns per profile and iteration, default 1)
"""
import itertools, math, sys, time
from collections import defaultdict
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

TOL = 1e-9


class Market:
    def __init__(self, n, m):
        self.n, self.m = n, m
        self.R = list(itertools.permutations(range(m)))
        self.rid = {r: k for k, r in enumerate(self.R)}
        self.S = list(itertools.permutations(range(m)))           # house relabelings
        # action of sigma on ranking indices and on subsets (bitmasks)
        self.ract = [np.array([self.rid[tuple(s[h] for h in r)] for r in self.R]) for s in self.S]
        self.mact = [[sum(1 << s[h] for h in range(m) if T >> h & 1) for T in range(1 << m)] for s in self.S]
        self._key = {}

    def canon_profile(self, M):
        return min(tuple(sorted(int(a[r]) for r in M)) for a in self.ract)

    def key(self, M, T):
        """Canonical key of the orbit of (multiset M of the others' rankings, set T)."""
        k = (M, T)
        if k not in self._key:
            best = None
            for a, ma in zip(self.ract, self.mact):
                cand = (tuple(sorted(int(a[r]) for r in M)), ma[T])
                if best is None or cand < best:
                    best = cand
            self._key[k] = best
        return self._key[k]

    def profile_reps(self):
        reps = []
        for M in itertools.combinations_with_replacement(range(len(self.R)), self.n):
            if self.canon_profile(M) == M:
                reps.append(M)
        return reps


def efficient_assignments(market, prof):
    """All Pareto efficient assignments (serial dictatorship outcomes) at profile prof, as arrays
    a[i] in {0..m-1} or m (nothing)."""
    n, m, R = market.n, market.m, market.R
    memo = {}

    def rec(A, S):  # A: remaining agents (mask), S: available houses (mask)
        if (A, S) in memo:
            return memo[(A, S)]
        if A == 0:
            res = {()}
        elif S == 0:
            res = {tuple((i, m) for i in range(n) if A >> i & 1)}
        else:
            res = set()
            for i in range(n):
                if A >> i & 1:
                    h = next(h for h in R[prof[i]] if S >> h & 1)
                    for rest in rec(A & ~(1 << i), S & ~(1 << h)):
                        res.add(tuple(sorted(rest + ((i, h),))))
        memo[(A, S)] = res
        return res

    out = []
    for asg in rec((1 << n) - 1, (1 << m) - 1):
        a = [m] * n
        for i, h in asg:
            a[i] = h
        out.append(a)
    return np.array(sorted(out), dtype=np.int64)


def rsd_topset_probs(market, M):
    """For the others' rankings M (n-1 agents), return b[T] for all T: RSD's probability that an
    agent who ranks T on top receives a house in T."""
    n, m, R = market.n, market.m, market.R
    k_others = len(M)
    dist = {(0, 0): 1.0}            # (chosen mask, taken mask) -> probability, after k steps
    avail_prob = np.zeros(1 << m)   # sum over k of P(T not exhausted after k others chose)
    for step in range(k_others + 1):
        taken = defaultdict(float)
        for (cm, tm), p in dist.items():
            taken[tm] += p
        for T in range(1 << m):
            avail_prob[T] += sum(p for tm, p in taken.items() if (T & ~tm) != 0)
        if step == k_others:
            break
        nd = defaultdict(float)
        rem = k_others - step
        for (cm, tm), p in dist.items():
            for a in range(k_others):
                if cm >> a & 1:
                    continue
                h = next((h for h in R[M[a]] if not tm >> h & 1), None)
                nd[(cm | 1 << a, tm | (1 << h if h is not None else 0))] += p / rem
        dist = nd
    return avail_prob / (k_others + 1)


def build(market):
    n, m, R = market.n, market.m, market.R
    t0 = time.time()
    reps = market.profile_reps()
    E = [efficient_assignments(market, P) for P in reps]
    # f variables
    fidx = {}
    def fvar(M, T):
        if T == 0:
            return None                      # f = 0
        if T == (1 << m) - 1 and n <= m:
            return None                      # f = 1 (constant)
        k = market.key(M, T)
        if k not in fidx:
            fidx[k] = len(fidx)
        return fidx[k]
    const = lambda T: 1.0 if (T == (1 << m) - 1 and n <= m) else 0.0
    # link rows: (profile p, agent i, house h)
    link = []      # list of (row id) ; for each: f+ index, f- index, constant rhs
    rows_f = []; rhs = []
    link_id = {}
    for p, P in enumerate(reps):
        for i in range(n):
            M = tuple(P[:i] + P[i + 1:])
            U = 0
            for h in R[P[i]]:
                T = U | 1 << h
                a, b = fvar(M, T), fvar(M, U)
                link_id[(p, i, h)] = len(rows_f)
                rows_f.append((a, b))
                rhs.append(const(T) - const(U))   # moved to the right-hand side with sign
                U = T
    # submodularity rows for each canonical multiset of n-1 rankings appearing
    Ms = sorted({k[0] for k in list(fidx)})
    sub = []
    for M in Ms:
        for U in range(1 << m):
            free = [h for h in range(m) if not U >> h & 1]
            for a, b in itertools.combinations(free, 2):
                terms = [(U | 1 << a, 1), (U | 1 << b, 1), (U, -1), (U | 1 << a | 1 << b, -1)]
                row = defaultdict(float); c = 0.0
                for T, sg in terms:
                    v = fvar(M, T)
                    if v is None:
                        c += sg * const(T)
                    else:
                        row[v] += sg
                row = {k: v for k, v in row.items() if v != 0}
                if row:
                    sub.append((row, c))
    nf = len(fidx)
    # objective weights and RSD bounds
    W = np.zeros(nf); b = np.zeros(nf)
    from math import factorial
    bcache = {}
    for (M, T), v in fidx.items():
        imgs = set()
        for a, ma in zip(market.ract, market.mact):
            imgs.add((tuple(sorted(int(a[r]) for r in M)), ma[T]))
        cnt = 0
        for Mi, _ in imgs:
            mult = defaultdict(int)
            for r in Mi:
                mult[r] += 1
            c = factorial(n - 1)
            for x in mult.values():
                c //= factorial(x)
            cnt += c
        t = bin(T).count('1')
        W[v] = n * cnt * factorial(t) * factorial(m - t)
        if M not in bcache:
            bcache[M] = rsd_topset_probs(market, M)
        b[v] = bcache[M][T]
    info = dict(reps=len(reps), all_columns=int(sum(len(e) for e in E)), fvars=nf,
                link_rows=len(rows_f), sub_rows=len(sub), build_time=time.time() - t0)
    return reps, E, fidx, rows_f, np.array(rhs), sub, W, b, link_id, info


class Master:
    def __init__(self, market, data):
        self.market = market
        (self.reps, self.E, self.fidx, self.rows_f, self.rhs, self.sub, self.W, self.b,
         self.link_id, self.info) = data
        self.cols = []        # (profile index, assignment array)
        self.colset = set()

    def add(self, p, a):
        k = (p, tuple(a))
        if k in self.colset:
            return False
        self.colset.add(k)
        self.cols.append((p, np.asarray(a)))
        return True

    def solve(self, phase):
        n, m = self.market.n, self.market.m
        nf, nl, nc, npf = len(self.W), len(self.rows_f), len(self.cols), len(self.reps)
        nart = 2 * nl if phase == 1 else 0
        nv = nf + nc + nart
        # equality rows: link rows (nl), normalization rows (npf)
        r, c, v = [], [], []
        for row, (fa, fb) in enumerate(self.rows_f):
            if fa is not None:
                r.append(row); c.append(fa); v.append(-1.0)
            if fb is not None:
                r.append(row); c.append(fb); v.append(1.0)
        for j, (p, a) in enumerate(self.cols):
            col = nf + j
            r.append(nl + p); c.append(col); v.append(1.0)
            for i in range(n):
                if a[i] < m:
                    r.append(self.link_id[(p, i, int(a[i]))]); c.append(col); v.append(1.0)
        if phase == 1:
            for row in range(nl):
                r += [row, row]; c += [nf + nc + 2 * row, nf + nc + 2 * row + 1]; v += [1.0, -1.0]
        Aeq = coo_matrix((v, (r, c)), shape=(nl + npf, nv)).tocsr()
        beq = np.concatenate([self.rhs, np.ones(npf)])
        # inequality rows: submodularity  -(f(Ua)+f(Ub)-f(U)-f(Uab)) <= c
        r, c, v, bub = [], [], [], []
        for k, (row, cst) in enumerate(self.sub):
            for var, coef in row.items():
                r.append(k); c.append(var); v.append(-coef)
            bub.append(cst)
        Aub = coo_matrix((v, (r, c)), shape=(len(self.sub), nv)).tocsr()
        cost = np.zeros(nv)
        if phase == 1:
            cost[nf + nc:] = 1.0
        else:
            cost[:nf] = -self.W
        bounds = [(self.b[k], 1.0) for k in range(nf)] + [(0, None)] * (nc + nart)
        res = linprog(cost, A_ub=Aub, b_ub=np.array(bub), A_eq=Aeq, b_eq=beq, bounds=bounds,
                      method='highs')
        assert res.status == 0, res.message
        y = res.eqlin.marginals
        return res, y[:nl], y[nl:]

    def price(self, ylink, ynorm, k_best=1):
        """Add, for every profile, up to k_best efficient assignments with positive reduced profit
        (the most profitable ones)."""
        n, m = self.market.n, self.market.m
        added = 0
        for p, Ep in enumerate(self.E):
            w = np.zeros((n, m + 1))
            for i in range(n):
                for h in range(m):
                    w[i, h] = ylink[self.link_id[(p, i, h)]]
            vals = w[np.arange(n)[None, :], Ep].sum(axis=1) + ynorm[p]
            order = np.argsort(-vals)[:k_best]
            for k in order:
                if vals[k] > TOL:
                    added += self.add(p, Ep[k])
        return added


def column_generation(n, m, full=False, verbose=True, k_best=1):
    market = Market(n, m)
    data = build(market)
    ms = Master(market, data)
    info = dict(ms.info)
    # initial columns: serial dictatorship with the identity order
    for p, P in enumerate(ms.reps):
        ms.add(p, ms.E[p][0])
    t0 = time.time(); it1 = it2 = 0; lp_time = 0.0
    while True:                                   # Phase I
        t = time.time(); res, yl, yn = ms.solve(1); lp_time += time.time() - t
        it1 += 1
        if res.fun < 1e-9:
            break
        # a column enters if its reduced cost c_j - y^T A_j < 0, i.e. y^T A_j > 0 (c_j = 0)
        if ms.price(yl, yn, k_best) == 0:
            raise RuntimeError('Phase I stalled at %g' % res.fun)
    while True:                                   # Phase II
        t = time.time(); res, yl, yn = ms.solve(2); lp_time += time.time() - t
        it2 += 1
        if ms.price(yl, yn, k_best) == 0:
            break
    total = time.time() - t0
    obj = -res.fun
    G = obj - float(ms.W @ ms.b)
    info.update(k_best=k_best, G=G, phase1_iters=it1, phase2_iters=it2, generated_columns=len(ms.cols),
                cg_time=total, lp_time=lp_time)
    if full:
        mf = Master(market, data)
        for p, Ep in enumerate(mf.E):
            for a in Ep:
                mf.add(p, a)
        t = time.time(); resf, _, _ = mf.solve(2); info['full_time'] = time.time() - t
        info['G_full'] = -resf.fun - float(mf.W @ mf.b)
    import resource
    info['peak_memory_MB'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    if verbose:
        print(info)
    return info


if __name__ == '__main__':
    n, m = int(sys.argv[1]), int(sys.argv[2])
    k = int(sys.argv[sys.argv.index('--k') + 1]) if '--k' in sys.argv else 1
    column_generation(n, m, full='--full' in sys.argv, k_best=k)
