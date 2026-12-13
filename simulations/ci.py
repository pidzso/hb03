"""95% confidence intervals for Table 1 and the large-market figures quoted in Section 6.

Reads the per-profile output (perprofile/*.dump, written by sim with DUMP=1, see run_ci.sh) and
the mechanism order from the matching .csv. Profiles are independent draws, so for a mean over
profiles we use the t interval mean +- t_{0.975, P-1} s / sqrt(P); for the share of the RSD-PS
gap closed (a ratio of two means over the same profiles) we use a percentile bootstrap over
profiles with 20,000 resamples. Writes ci.csv.
"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
D = HERE / 'perprofile'
rng = np.random.default_rng(2026)


def load(tag):
    names = [row[4] for row in csv.reader(open(D / f'{tag}.csv'))]
    exact = tag.startswith('x')
    rows = [line.strip().split(',') for line in open(D / f'{tag}.dump') if line.startswith('P,')]
    rsd = np.array([float(r[2]) for r in rows]); ps = np.array([float(r[3]) for r in rows])
    vals = {}
    for q, name in enumerate(names):
        if exact:
            vals[name] = np.array([float(r[4 + 2 * q]) for r in rows])
            vals[name + ':better'] = np.array([float(r[5 + 2 * q]) for r in rows])
        else:
            vals[name] = np.array([float(r[4 + q]) for r in rows])
    return names, rsd - ps, vals


def tci(x):
    P = len(x); mu = x.mean(); h = stats.t.ppf(0.975, P - 1) * x.std(ddof=1) / np.sqrt(P)
    return mu, mu - h, mu + h


def boot_ratio(num, den, B=20000):
    P = len(num); idx = rng.integers(0, P, size=(B, P))
    r = num[idx].mean(axis=1) / den[idx].mean(axis=1)
    return num.mean() / den.mean(), np.percentile(r, 2.5), np.percentile(r, 97.5)


out = []
for tag, m in [('x43', 3), ('x54', 4), ('x65', 5), ('x76', 6), ('x87', 7), ('mc20', 20), ('mc50', 50), ('mc100', 100)]:
    names, gap, vals = load(tag)
    rev = 'swap' if m == 3 else f'rev{m - 1}'
    P = len(gap)
    rec = {'tag': tag, 'm': m, 'profiles': P}
    for lab, key in [('lastpair', 'swap'), ('reverse', rev), ('reshuffle', 'rand')]:
        rec[lab], rec[lab + '_lo'], rec[lab + '_hi'] = tci(vals[key])
    rec['gap'], rec['gap_lo'], rec['gap_hi'] = tci(gap)
    rec['closed'], rec['closed_lo'], rec['closed_hi'] = boot_ratio(vals[rev], gap)
    if tag.startswith('x'):
        rec['better'], rec['better_lo'], rec['better_hi'] = tci(vals[rev + ':better'])
    out.append(rec)
    print(tag, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in rec.items()})

keys = sorted({k for r in out for k in r}, key=lambda k: (k not in ('tag', 'm', 'profiles'), k))
with open(HERE / 'ci.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); [w.writerow(r) for r in out]
