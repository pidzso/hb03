"""(5,4): reverse RSD is at least as good as last-pair RSD for every agent at every profile.

Needs reps54.pkl (orbit representatives), base54.pkl (last-pair RSD, f#, RSD) and fopt54.pkl
(reverse RSD; equal to f_opt by frev_cmp.py), as produced by check54.py and test_opt54.py.
Prints the number of (profile, agent) pairs, over all 24^5 labelled profiles, at which
reverse RSD is strictly better, and the number at which it is worse (must be 0).
"""
import pickle
import numpy as np
from fulllp import Market

M = Market(5, 4); n, m = 5, 4
reps = pickle.load(open('reps54.pkl', 'rb'))
FS, FH, RS = pickle.load(open('base54.pkl', 'rb'))
FO = pickle.load(open('fopt54.pkl', 'rb'))
worse = strict = 0
for ri, r in enumerate(reps):
    w = M.orbit_size(r)
    for k in range(n):
        Rk = M.R[r[k]]
        d = [sum(FO[ri][k, h] - FS[ri][k, h] for h in Rk[:lev]) for lev in range(1, m + 1)]
        if min(d) < -1e-12:
            worse += w
        elif max(d) > 1e-12:
            strict += w
print('(profile, agent) pairs: reverse RSD worse than last-pair RSD:', worse,
      '; strictly better:', strict, 'of', 24 ** 5 * n)
