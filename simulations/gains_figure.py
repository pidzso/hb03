"""Figure 3: Monte Carlo gain per agent of last-pair RSD, reverse RSD and the reshuffle.

Reads E2.csv (written by run_exp.sh) from this script's folder and writes gains.pdf there.
Left: impartial culture against the number of houses (n = m+1). Right: m = 20 against the
Mallows dispersion phi. Bars are 95% t confidence intervals over profiles. Plain matplotlib.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

HERE = Path(__file__).resolve().parent
cols = ['mode', 'n', 'm', 'phi', 'mech', 'gain', 'se', 'better', 'differ', 'rsdrank', 'psrank']
E2 = [dict(zip(cols, r)) for r in csv.reader(open(HERE / 'E2.csv'))]


def get(m, phi, mech):
    r = [r for r in E2 if int(r['m']) == m and abs(float(r['phi']) - phi) < 1e-9 and r['mech'] == mech]
    P = 300 if m <= 30 else 80                      # sampled profiles (run_exp.sh)
    return (float(r[0]['gain']), stats.t.ppf(0.975, P - 1) * float(r[0]['se'])) if r else None


plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9, 'legend.fontsize': 8,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.spines.top': False,
                     'axes.spines.right': False, 'legend.frameon': False, 'axes.titlelocation': 'left',
                     'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.dpi': 400})
C = {'reverse RSD': '#257de0', 'reshuffle': '#00a383', 'last-pair RSD': '#f47230'}
MK = {'reverse RSD': 'o', 'reshuffle': 's', 'last-pair RSD': '^'}
ms = [4, 6, 8, 10, 15, 20, 30, 50, 100]
phis = [0.2, 0.4, 0.6, 0.8, 0.9, 1.0]

fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.45, 2.45))
for lab, key in [('reverse RSD', None), ('reshuffle', 'rand'), ('last-pair RSD', 'swap')]:
    xs, ys, es = [], [], []
    for m in ms:
        g = get(m, 1.0, key if key else 'rev%d' % (m - 1))
        if g:
            xs.append(m); ys.append(g[0]); es.append(g[1])
    a1.errorbar(xs, ys, yerr=es, marker=MK[lab], ms=3, lw=1.3, color=C[lab], capsize=1.5,
                elinewidth=0.8, label=lab)
    g2 = [get(20, p, key if key else 'rev19') for p in phis]
    a2.errorbar(phis, [g[0] for g in g2], yerr=[g[1] for g in g2], marker=MK[lab], ms=3, lw=1.3,
                color=C[lab], capsize=1.5, elinewidth=0.8)
a1.set_xscale('log'); a1.set_xticks(ms); a1.set_xticklabels([str(m) for m in ms]); a1.minorticks_off()
a1.set_xlabel('number of houses $m$ ($n=m+1$)'); a1.set_ylabel('gain per agent\n(expected rank)')
a1.set_title('Gain grows with market size')
a2.set_xlabel(r'Mallows dispersion $\phi$ (1 = uniform)')
a2.set_title('Similar rankings leave less to trade')
a2.text(0.03, 0.97, '$m=20$, $n=21$', transform=a2.transAxes, ha='left', va='top', fontsize=8)
for ax in (a1, a2):
    ax.set_ylim(0, 0.09); ax.margins(x=0.04)
a1.legend(loc='lower right', bbox_to_anchor=(1.0, 0.22), handlelength=1.6)
for ax, letter, dx in ((a1, 'a', -0.24), (a2, 'b', -0.12)):
    ax.text(dx, 1.02, letter, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom')
fig.tight_layout(w_pad=2.5)
fig.savefig(HERE / 'gains.pdf')
