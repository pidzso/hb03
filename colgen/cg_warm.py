"""Time-limited column generation started from reverse RSD (Section 4.3 of the paper).

usage: python3 cg_warm.py n m [--time SECONDS] [--k K] [--mode ipmx|ipm|primal]

Builds the top-set formulation of the program (LP), restricted to anonymous and neutral mechanisms,
with cg.build. The restricted master starts from one column per representative profile: the random
assignment of reverse RSD at that profile, which is a convex combination of efficient assignments,
so the start is feasible and its total gain is that of reverse RSD. Phase II column generation then
adds, in each iteration, up to K efficient assignments with positive reduced profit per profile, and
re-optimizes with the primal simplex method of HiGHS from the previous basis.

After each iteration the script prints
  lower  the total gain of the restricted optimum: a mechanism that is ex-post efficient,
         strategy-proof, anonymous and neutral and weakly dominates RSD; so lower <= G*;
  upper  lower + sum over profiles of max(0, largest reduced profit at the profile): the
         Lagrangian bound, valid because the weights at each profile sum to one; so G* <= upper.
Both are in the units of the paper (sum over all labelled profiles). The run stops when no column
is profitable (lower = upper = G*) or when the time budget is used up.
"""
import itertools, math, sys, time
from collections import defaultdict
import numpy as np
import highspy
from cg import Market, build

TOL = 1e-9


def reverse_rsd_assignment(market, P):
    """Random assignment x[i, h] (h = m is 'nothing') of reverse RSD at profile P."""
    n, m, R = market.n, market.m, market.R
    pos = [{h: k for k, h in enumerate(R[r])} for r in P]
    x = np.zeros((n, m + 1))
    full = (1 << m) - 1

    def leftover(F):
        taken, got = 0, {}
        for ag in F:
            h = next(h for h in R[P[ag]] if not taken >> h & 1)
            got[ag] = h
            taken |= 1 << h
        return got, (full & ~taken).bit_length() - 1

    w = math.factorial(n - m - 1) / math.factorial(n)   # orders with a given front order and contenders
    for F in itertools.permutations(range(n), m - 1):
        got, L = leftover(F)
        _, L2 = leftover(F[::-1])
        rest = [a for a in range(n) if a not in F]
        for i in rest:
            for j in rest:
                if i == j:
                    continue
                win = j if (L != L2 and pos[i][L2] < pos[i][L] and pos[j][L] < pos[j][L2]) else i
                for ag, h in got.items():
                    x[ag, h] += w
                x[win, L] += w
                for a in rest:
                    if a != win:
                        x[a, m] += w
    return x


def run(n, m, budget=300.0, k_best=5, verbose=True, mode='primal'):
    t_start = time.time()
    market = Market(n, m)
    reps, E, fidx, rows_f, rhs, sub, W, b, link_id, info = build(market)
    nf, nl, npf = len(W), len(rows_f), len(reps)
    info['build_time'] = time.time() - t_start
    if verbose:
        print({k: info[k] for k in ('reps', 'all_columns', 'fvars', 'link_rows', 'sub_rows', 'build_time')}, flush=True)

    # link-row index of (profile, agent, house) as an array, -1 for 'nothing'
    LID = np.full((npf, n, m + 1), -1, dtype=np.int64)
    for (p, i, h), r in link_id.items():
        LID[p, i, h] = r
    # all efficient assignments as one array with their profile index
    colprof = np.concatenate([np.full(len(e), p) for p, e in enumerate(E)])
    colasg = np.concatenate(E)                                   # (ncols, n), entries in 0..m
    colrows = LID[colprof[:, None], np.arange(n)[None, :], colasg]  # (ncols, n), -1 for nothing
    offs = np.concatenate([[0], np.cumsum([len(e) for e in E])])

    h = highspy.Highs()
    h.setOptionValue('output_flag', False)
    if mode == 'primal':
        h.setOptionValue('presolve', 'off')
        h.setOptionValue('solver', 'simplex')
        h.setOptionValue('simplex_strategy', 1)          # dual simplex for the first solve
    elif mode == 'ipm':
        h.setOptionValue('solver', 'ipm')
        h.setOptionValue('run_crossover', 'off')
    elif mode == 'ipmx':                                   # interior point with crossover: basic duals
        h.setOptionValue('solver', 'ipm')
        h.setOptionValue('run_crossover', 'on')
    inf = highspy.kHighsInf
    # top-set variables f (minimize -W.f / scale; scaling avoids huge dual values in the simplex method)
    scale = float(W.max())
    h.addCols(nf, -W / scale, b, np.ones(nf), 0, np.zeros(nf, dtype=np.int32), np.array([], dtype=np.int32), np.array([]))
    # equality rows: link rows, then one normalization row per profile
    starts, idx, val = [], [], []
    for fa, fb in rows_f:
        starts.append(len(idx))
        if fa is not None:
            idx.append(fa); val.append(-1.0)
        if fb is not None:
            idx.append(fb); val.append(1.0)
    h.addRows(nl, rhs, rhs, len(idx), np.array(starts, dtype=np.int32), np.array(idx, dtype=np.int32), np.array(val))
    h.addRows(npf, np.ones(npf), np.ones(npf), 0, np.zeros(npf, dtype=np.int32), np.array([], dtype=np.int32), np.array([]))
    # submodularity rows: -(f(Ua)+f(Ub)-f(U)-f(Uab)) <= c
    starts, idx, val, ub = [], [], [], []
    for row, cst in sub:
        starts.append(len(idx))
        for var, coef in row.items():
            idx.append(var); val.append(-coef)
        ub.append(cst)
    h.addRows(len(sub), np.full(len(sub), -inf), np.array(ub), len(idx), np.array(starts, dtype=np.int32),
              np.array(idx, dtype=np.int32), np.array(val))

    def add_columns(cols):
        """cols: list of (profile, dict row->coef) with zero cost and bounds [0, inf)."""
        starts, idx, val = [], [], []
        for p, entries in cols:
            starts.append(len(idx))
            idx.append(nl + p); val.append(1.0)
            for r, c in entries.items():
                idx.append(r); val.append(c)
        k = len(cols)
        status = h.addCols(k, np.zeros(k), np.zeros(k), np.full(k, inf), len(idx), np.array(starts, dtype=np.int32),
                           np.array(idx, dtype=np.int32), np.array(val, dtype=np.float64))
        assert status == highspy.HighsStatus.kOk, status

    # start: the random assignment of reverse RSD at each representative profile
    t = time.time()
    start = []
    for p, P in enumerate(reps):
        x = reverse_rsd_assignment(market, P)
        entries = {int(LID[p, i, hh]): x[i, hh] for i in range(n) for hh in range(m) if x[i, hh] > 0}
        start.append((p, entries))
    add_columns(start)
    info['start_time'] = time.time() - t
    in_master = set()
    Wb = float(W @ b)

    log = []
    it, added = 0, 0
    while True:
        remaining = budget - (time.time() - t_start)
        if remaining <= 0:
            break
        h.setOptionValue('time_limit', float(h.getRunTime() + remaining))   # HiGHS's clock accumulates over runs
        if it == 1 and mode == 'primal':
            h.setOptionValue('simplex_strategy', 4)   # primal simplex: added columns keep the basis primal feasible
        if it >= 1 and mode != 'primal':
            h.clearSolver()                           # solve the enlarged master from scratch
        t = time.time()
        run_status = h.run()
        st = h.getModelStatus()
        if run_status == highspy.HighsStatus.kError and mode != 'primal':
            # numerical failure of interior point + crossover: retry this master with the simplex method
            h.clearSolver()
            h.setOptionValue('solver', 'simplex')
            run_status = h.run()
            st = h.getModelStatus()
            h.setOptionValue('solver', 'ipm')
        lp_time = time.time() - t
        if st not in (highspy.HighsModelStatus.kOptimal,) :
            log.append(dict(iter=it, status=str(st), run_status=str(run_status), lp_time=lp_time,
                            elapsed=time.time() - t_start))
            if verbose:
                print(log[-1], flush=True)
            break
        obj = h.getInfo().objective_function_value * scale
        lower = -obj - Wb
        y = np.array(h.getSolution().row_dual)
        # reduced profit y^T A_j of every efficient assignment (cost 0): enters if positive
        ylink = np.append(y[:nl], 0.0)                     # index -1 -> 0 ('nothing')
        prof = ylink[colrows].sum(axis=1) + y[nl + colprof]
        best = np.maximum.reduceat(prof, offs[:-1])
        upper = lower + scale * float(np.maximum(best, 0).sum())
        log.append(dict(iter=it, lower=lower, upper=upper, columns=h.getNumCol() - nf, lp_time=lp_time,
                        elapsed=time.time() - t_start))
        if verbose:
            print(log[-1], flush=True)
        # add up to k_best most profitable new columns per profile
        new = []
        cand = np.nonzero(prof > TOL)[0]
        if len(cand):
            order = np.lexsort((-prof[cand], colprof[cand]))
            cand = cand[order]
            cnt = defaultdict(int)
            for j in cand:
                p = int(colprof[j])
                if cnt[p] >= k_best or j in in_master:
                    continue
                cnt[p] += 1
                in_master.add(int(j))
                new.append((p, {int(r): 1.0 for r in colrows[j] if r >= 0}))
        if not new:
            break
        add_columns(new)
        added += len(new)
        it += 1
    info.update(log=log, total_time=time.time() - t_start, k_best=k_best, budget=budget, mode=mode)
    import resource
    info['peak_memory_MB'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return info


if __name__ == '__main__':
    n, m = int(sys.argv[1]), int(sys.argv[2])
    budget = float(sys.argv[sys.argv.index('--time') + 1]) if '--time' in sys.argv else 300.0
    k = int(sys.argv[sys.argv.index('--k') + 1]) if '--k' in sys.argv else 5
    mode = sys.argv[sys.argv.index('--mode') + 1] if '--mode' in sys.argv else 'ipmx'
    res = run(n, m, budget, k, mode=mode)
    print({k: v for k, v in res.items() if k != 'log'})
