"""Solve the program (LP) with all columns at once (no column generation)."""
import sys, time, resource
from cg import Market, Master, build
n, m = int(sys.argv[1]), int(sys.argv[2])
t0 = time.time(); market = Market(n, m); data = build(market); tb = time.time() - t0
mf = Master(market, data)
for p, Ep in enumerate(mf.E):
    for a in Ep:
        mf.add(p, a)
t = time.time(); res, _, _ = mf.solve(2); ts = time.time() - t
print({'n': n, 'm': m, 'reps': data[-1]['reps'], 'all_columns': data[-1]['all_columns'], 'build_time': tb,
       'full_time': ts, 'G_full': -res.fun - float(mf.W @ mf.b),
       'peak_memory_MB': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024})
