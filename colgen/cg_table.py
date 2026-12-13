"""Table 2: parse the logs of cg.py and print the LaTeX rows."""
import ast
import math
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
# kappa of the reversal (equal to the swap for m = 3), Proposition 2 and kappa.py
KAPPA = {3: Fraction(1, 6), 4: Fraction(5, 16)}

rows = []
for log in ('run_small.log', 'run_mid.log', 'run_big.log'):  # k = 1 runs
    f = HERE / log
    if not f.exists():
        continue
    nm = None
    for line in open(f):
        if line.startswith('=='):
            nm = tuple(map(int, line.split()[1:3]))
        elif line.startswith('{') and nm:
            rows.append((nm, ast.literal_eval(line.strip())))
# full-program solve at (5,4) (full_only.py), merged into its row
full54 = HERE / 'full54.log'
if full54.exists():
    d54 = ast.literal_eval(open(full54).read().strip().splitlines()[-1])
    found = [r for r in rows if r[0] == (5, 4)]
    if found:
        found[0][1]['full_time'] = d54['full_time']
    else:
        rows.append(((5, 4), {'reps': d54['reps'], 'all_columns': d54['all_columns'], 'G': d54['G_full'],
                              'full_time': d54['full_time']}))
rows.sort(key=lambda r: (r[0][1], r[0][0]))
for (n, m), d in rows:
    G = d['G']
    if n > m:
        Grev = math.factorial(m) ** n * Fraction(m + 1, 12) * KAPPA[m]
        ratio = '%.2f' % (G / float(Grev))
    else:
        ratio = '--'
    per_agent = G / (math.factorial(m) ** n * n)
    full = '%.1f' % d['full_time'] if 'full_time' in d else '--'
    th = lambda x: '{:,}'.format(x).replace(',', '{,}')
    Gs = '{:,.1f}'.format(G) if abs(G - round(G)) > 1e-6 else '{:,}'.format(int(round(G)))
    Gs = Gs.replace(',', '{,}')
    if 'generated_columns' in d:
        cg = f"{th(d['generated_columns'])} & {d['phase1_iters'] + d['phase2_iters']} & {d['cg_time']:.1f}"
    else:
        cg = "-- & -- & --"
    G = round(G, 3)
    Gs = '{:,.1f}'.format(G) if abs(G - round(G)) > 1e-6 else '{:,}'.format(int(round(G)))
    Gs = Gs.replace(',', '{,}')
    print(f"$({n},{m})$ & {th(d['reps'])} & {th(d['all_columns'])} & {cg} & {full} & {Gs} & {ratio} & "
          f"{per_agent:.4f}\\\\")
