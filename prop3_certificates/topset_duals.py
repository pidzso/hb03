"""Exact optimal duals of the top-set program of ../colgen/cg.py (used by make_cert_from_topsets.py).

The program (all columns, restricted to anonymous and neutral mechanisms) is solved with the simplex method of
HiGHS. Its duals y satisfy B^T y = c_B for the optimal basis B. Starting from the floating-point solution, we
refine y in exact rational arithmetic (iterative refinement: exact residual, floating-point correction with the
factorized basis) until the residual is tiny, then reconstruct each entry as a fraction with a bounded
denominator and verify B^T y = c_B exactly.
"""
import time
from fractions import Fraction
import numpy as np
import highspy
from scipy.sparse import coo_matrix


def solve_topset_exact(market, data, verbose=True, max_iter=120, basis_file=None):
    reps, E, fidx, rows_f, rhs, sub, W, b, link_id, info = data
    n, m = market.n, market.m
    nf, nl, npf, ns = len(W), len(rows_f), len(reps), len(sub)
    cols = [(p, a) for p, Ep in enumerate(E) for a in Ep]
    nc = len(cols)
    nrow = nl + npf + ns
    r_, c_, v_ = [], [], []
    for row, (fa, fb) in enumerate(rows_f):
        if fa is not None:
            r_.append(row); c_.append(fa); v_.append(-1)
        if fb is not None:
            r_.append(row); c_.append(fb); v_.append(1)
    for j, (p, a) in enumerate(cols):
        r_.append(nl + p); c_.append(nf + j); v_.append(1)
        for i in range(n):
            if a[i] < m:
                r_.append(link_id[(p, i, int(a[i]))]); c_.append(nf + j); v_.append(1)
    for k, (row, cst) in enumerate(sub):
        for var, coef in row.items():
            r_.append(nl + npf + k); c_.append(var); v_.append(-coef)
    A = coo_matrix((np.array(v_, dtype=float), (r_, c_)), shape=(nrow, nf + nc)).tocsc()
    A.sum_duplicates()
    Wmax = int(round(float(W.max())))
    cost_exact = [-Fraction(int(round(float(w))), Wmax) for w in W] + [Fraction(0)] * nc
    inf = highspy.kHighsInf
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = nf + nc, nrow
    lp.col_cost_ = np.array([float(c) for c in cost_exact])
    lp.col_lower_ = np.concatenate([b, np.zeros(nc)])
    lp.col_upper_ = np.concatenate([np.ones(nf), np.full(nc, inf)])
    lp.row_lower_ = np.concatenate([rhs, np.ones(npf), np.full(ns, -inf)])
    lp.row_upper_ = np.concatenate([rhs, np.ones(npf), np.array([c for _, c in sub], dtype=float)])
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = A.indptr.astype(np.int32)
    lp.a_matrix_.index_ = A.indices.astype(np.int32)
    lp.a_matrix_.value_ = A.data
    h = highspy.Highs()
    h.setOptionValue('output_flag', False)
    h.setOptionValue('solver', 'simplex')
    h.passModel(lp)
    import os
    if basis_file and os.path.exists(basis_file):
        h.readBasis(basis_file)          # optimal basis of an earlier run: the solve finishes at once
    t0 = time.time()
    h.run()
    if basis_file:
        h.writeBasis(basis_file)
    assert h.getModelStatus() == highspy.HighsModelStatus.kOptimal
    G = -h.getInfo().objective_function_value * Wmax - float(W @ b)
    if verbose:
        print(f'top-set program solved by the simplex method in {time.time() - t0:.0f}s: G* = {G:.6f}', flush=True)
    st, basic = h.getBasicVariables()
    basic = list(map(int, basic))
    # sign of a basic row (logical) column in HiGHS's basis matrix
    kpos = next((k for k, v in enumerate(basic) if v < 0), None)
    sgn = 1
    if kpos is not None:
        e = np.zeros(nrow); e[kpos] = 1.0
        _, x = h.getBasisTransposeSolve(e)
        sgn = int(round(x[-basic[kpos] - 1]))
    # exact columns of A
    Acols = [[(int(A.indices[q]), Fraction(int(A.data[q]))) for q in range(A.indptr[j], A.indptr[j + 1])]
             for j in range(nf + nc)]
    cB = [cost_exact[v] if v >= 0 else Fraction(0) for v in basic]

    def residual(y):
        res = []
        for k, v in enumerate(basic):
            if v >= 0:
                res.append(cB[k] - sum(a * y[i] for i, a in Acols[v]))
            else:
                res.append(-sgn * y[-v - 1])
        return res

    _, y0 = h.getBasisTransposeSolve(np.array([float(c) for c in cB]))
    y = [Fraction(float(v)) for v in y0]
    for it in range(max_iter):
        res = residual(y)
        err = max(abs(r) for r in res)
        bits = err.denominator.bit_length() - err.numerator.bit_length() if err else 10 ** 9
        if verbose:
            print(f'  refinement {it}: max residual 2^-{bits}', flush=True)
        if err == 0:
            break
        if bits > 200 and it % 2 == 0:
            # rational reconstruction: denominators well below 2^(bits/2)
            den = 2 ** (bits // 2 - 40)
            yr = [v.limit_denominator(den) for v in y]
            if all(r == 0 for r in residual(yr)):
                y = yr
                if verbose:
                    print(f'  exact duals reconstructed and verified: B^T y = c_B '
                          f'(largest denominator {max(v.denominator for v in y).bit_length()} bits)', flush=True)
                break
        _, d = h.getBasisTransposeSolve(np.array([float(r / err) for r in res]))
        grid = 2 ** (bits + 60)          # keep y on a dyadic grid finer than the current error
        y = [Fraction(round((yi + Fraction(float(di)) * err) * grid), grid) for yi, di in zip(y, d)]
    else:
        raise RuntimeError('refinement did not converge to an exact dual')
    assert all(r == 0 for r in residual(y))
    # duals of the linking and normalization rows, in the units of the objective (undo the scaling)
    ylink = [v * Wmax for v in y[:nl]]
    ynorm = [v * Wmax for v in y[nl:nl + npf]]
    return G, ylink, ynorm
