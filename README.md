# Code and certificates for "Improving Random Serial Dictatorship through Correlated Lotteries"

This repository accompanies the paper "Improving Random Serial Dictatorship through Correlated Lotteries" by Gergely Csaji and Balazs Pejo (`correlated_rsd_final.tex`, `correlated_rsd_final.pdf`, figure in `fig/`). It contains the programs, the exact certificates and the simulation outputs behind its computational results.

Requirements: Python 3 with numpy, scipy (HiGHS via scipy.optimize.linprog), matplotlib; gcc; highspy only for
colgen/cg_warm.py and prop3_certificates/make_cert_from_topsets.py (the certificate checker needs only Python).
Run commands from the directory containing the named script unless otherwise stated. For scripts importing
common modules, add common/ to PYTHONPATH (e.g. `PYTHONPATH=../common python3 verify54.py` from n5m4/).
To compile the manuscript, run pdflatex on `correlated_rsd_final.tex` (Elsevier class `elsarticle`); the figure `fig/gains.pdf` is a copy of `simulations/gains.pdf`.
The numbering below follows the revised manuscript. The former prop2_certificates/ directory is now
prop3_certificates/; all numerical data and certificate files are unchanged.
Profiles and cases are counted up to renaming agents and houses (see the proofs of Proposition 3 and Theorem 3).

## Correlated RSD (Section 3, Propositions 1 and 2) -- correlated_rsd/
- lastpair43.py (~1 s): (4,3), all 1296 profiles, exact arithmetic: last-pair RSD has no strategy-proofness,
  equal-treatment or dominance violations; it changes the outcome at 450 profiles; G = 72. Output in lastpair43.out.
- kappa.py (~1 s): kappa of Proposition 2 by enumerating all fronts: swap 1/6 (m = 3, 4), reversal 5/16 (m = 4);
  G(last-pair RSD) = 72 at (4,3), G(reverse RSD) = 1,036,800 at (5,4). Output in kappa.out.
- asymmetric_rule65.py: Remark 1, (6,5) with tau = (1 2 4): agents 1, 4, 5 get a house with probability 299/360 < 5/6.
  Output in asymmetric_rule65.out.
- bounded_invariance.py n m swap|reversal [samples] (Proposition 1, Section 3.1): tests bounded invariance in exact
  rational arithmetic, exhaustively (samples = 0) or on random (profile, agent, house a, new ranking below a).
  Output in bounded_invariance.out: no violation for last-pair RSD at (4,3) (all 5,184 tests), (5,4) and (6,5);
  none for reverse RSD at (5,4); 104 of 2,000 random tests violated for reverse RSD at (6,5), with the first one
  printed (agent 6 changes b c d a e to b c d e a; agent 2's probability of d changes from 1/720 to 1/360).

## Small markets: optimal mechanisms (Proposition 3) -- n5m4/ and common/
- common/fulllp.py n m: the linear program of Theorem 2 (maximum total gain over RSD subject to ex-post efficiency,
  equal treatment, strategy-proofness and dominance of RSD), restricted w.l.o.g. to anonymous and neutral mechanisms.
  `python3 fulllp.py 4 3` gives 72 in under a second. At (5,4) the program has 1.7M rows and 54M nonzeros
  and did not fit in 7 GB of memory in our last run; colgen/full_only.py 5 4 solves an equivalent top-set
  formulation (see colgen/) and gives 1,036,800 numerically. These numerical runs are not needed for the proof
  of Proposition 3; its exact upper bounds are established by the dual certificates below.
- The exact rational dual certificates that prove the upper bounds 72 and 1,036,800 are in prop3_certificates/
  (next section).
- Run check54.py first (~15 s): it writes reps54.pkl and base54.pkl, which verify54.py, test_opt54.py,
  frev_cmp.py, reverse_vs_lastpair54.py, exact54.py and cert_opt54.py read.
- check54.py, verify54.py, test_opt54.py: last-pair RSD and reverse RSD at (5,4) on all 4,095 profile orbits
  (axioms, dominance of RSD, G). frev_cmp.py: reverse RSD coincides with the mechanism f_opt of mechs.py at (5,4).
- reverse_vs_lastpair54.py: reverse RSD is at least as good as last-pair RSD everywhere, strictly for 12,254,400 of
  39,813,120 (profile, agent) pairs.
- Independent check of undominatedness with the counting certificates of Section 5.2 (not used in the paper):
  certify_f.py 4 3 fstar : last-pair RSD at (4,3), 66/66 cases.
  exact54.py (+ exact_certs54.pkl), cert_opt54.py : reverse RSD (= f_opt) at (5,4), all 11,136 cases, exact rationals.
- certify.py 3 / certify.py 4 : RSD at n=m=3,4. certify_gen.py 4 3 : at (4,3) RSD gets only 59/66 cases.

## Dual certificates of Proposition 3 -- prop3_certificates/
A certificate is a list of nonnegative rational multipliers, one per orbit (under renaming agents and houses)
of the inequalities
  D(P,i,k):   x_i(P, U_k) - RSD_i(P, U_k) >= 0                          (weak dominance of RSD),
  S(P,i,t,k): x_i(P, U_k) - x_i(P with positions t, t+1 of i's ranking exchanged, U_k) >= 0
                                                                         (strategy-proofness, adjacent swaps),
where U_k is the set of the k best houses of agent i at P. Every labelled inequality gets the multiplier of its
orbit. For every x that is a mixture of efficient assignments at every profile, G(x) plus the weighted sum of the
inequalities is at most B = const + sum over profiles of the maximum, over the efficient assignments a, of
sum_i c(P,i,a(i)); so every ex-post efficient mechanism that satisfies all D and S has G <= B. No symmetry of the
mechanism and no equal treatment is used.
- check_cert.py n m CERT (about 15 s for both certificates): shares no code with the generators below. It
  canonicalizes the keys itself, enumerates the profile orbits (checking that their sizes add up to (m!)^n),
  lists the efficient assignments and RSD's lotteries from all n! orders, and computes B in exact rational
  arithmetic; it also computes the total gain of reverse RSD exactly.
    python3 check_cert.py 4 3 cert_43.json      -> B = 72 = G(reverse RSD)        (check_cert43.out)
    python3 check_cert.py 5 4 cert_54.json.gz   -> B = 1036800 = G(reverse RSD)   (check_cert54.out)
- cert_43.json: 81 multipliers, all on adjacent-swap inequalities; only 3 of them on inequalities with k = t (where
  the top set changes), the others on inequalities between two rankings with the same top set U_k (equalities for
  a strategy-proof mechanism, Lemma 2). sha256 649632c3...b1eab80.
- cert_54.json.gz (gzipped JSON, 30.7 MB uncompressed): 463 dominance and 59,031 adjacent-swap multipliers, 15 of
  them with k = t; the multipliers are exact rationals with denominators of up to 1,162 bits. sha256 bfd64759...d0749d.
- Format: "dominance": [own ranking, others' rankings, k, multiplier], "swap": [own ranking, others' rankings, t, k,
  multiplier]; rankings are strings, best house first; t = 1..m-1 means that positions t and t+1 are exchanged;
  multipliers are fractions "p/q". Each entry stands for its whole orbit.
How the certificates were found (not needed to check them):
- make_cert.py n m: minimizes B over the multipliers directly (a linear program solved with HiGHS) and rounds to
  rationals with small denominators. Used for (4,3) (make_cert43.out, under a second). At (5,4) this program has
  280,800 multipliers and 123,606 assignment rows, and HiGHS did not finish within 50 minutes.
- make_cert_from_topsets.py n m (PYTHONPATH=../colgen, needs highspy): used for (5,4) (make_cert54.out, about 12
  minutes). It solves (LP) in the top-set formulation of colgen/ by the simplex method (basis_54.bas caches the
  optimal basis), computes the duals of the optimal basis exactly by iterative refinement in rational arithmetic
  (topset_duals.py), averages the duals of the linking rows over the symmetries of each profile, and then, for each
  of the 762 orbits of the other agents' rankings, solves a small program over the 24 rankings of the remaining
  agent that finds dominance and adjacent-swap multipliers reproducing these duals as the coefficients c(P,i,h),
  exactly, on the support of a floating-point solution. The groups are independent because an adjacent-swap
  inequality involves only profiles that differ in one agent's ranking. Rounding floating-point multipliers
  instead gives B = 1,036,800.011 at (5,4), which is why the exact route is needed.

## n = m = 5: RSD is undominated (Theorem 3) -- n5_balanced/
1. gcc -O2 -o cert55 cert55.c && ./cert55      (~4 min) profile orbits (1,876,255; sizes sum to 120^5),
   efficient assignments, all 0/1 counting certificates: 2,162,280 of 2,273,180 cases.
2. gcc -O2 -o dump55 dump55.c && ./dump55      profiles still containing an unsettled case (483,690).
3. `python3 verify_balanced55.py` (after steps 1 and 2): verifies the supplied ordered log
   `exact_certs55.pkl` without an LP solver or the propagation code. Starting from the 2,162,280
   settled case keys produced in step 1, it checks that each certificate is constant over the efficient
   assignments of its profile, that each negative coefficient belongs to an already settled case, and
   that the target case has a positive coefficient. The final set must contain all 2,273,180 nontrivial
   case orbits. The checker uses only Python's standard library. Run on a little-endian platform
   with 32-bit C int (the C programs write native binary data), without `python -O`.
4. Optional regeneration: `python3 exact55.py` (~4 min) searches for propagation certificates using LPs
   and checks them exactly: remaining 110,900 cases settled (110,874 + 26), 0 failures. It overwrites
   `exact_certs55.pkl`, so preserve the supplied log if you want to compare it.

   Certificate format: the ordered log contains (profile index, case key, [(column, exact weight)]).
   Column `4*i + (k-1)` represents the indicator for agent `i` (zero-based) receiving a top-`k`
   house, `k = 1,...,4`. The generalized counting certificate of Lemma 4 explicitly permits
   multiple top sets of the same agent in one weighted sum. Empty and full top sets are automatically
   settled in balanced markets and are not included in the case-orbit count.
- sample_nm.py: exploratory single-profile certificates on random cases at n = m = 5, 6 (not used in Theorem 3).

## Numerical optimal values beyond Proposition 3 and exploratory column generation (Section 4.3) -- colgen/
These programs use an equivalent formulation of (LP): for each orbit of (agent i, rankings of the others, set T)
a variable Phi = probability that i gets a house in T when he reports a ranking with top set T (well defined by
Lemma 2); strategy-proofness is equivalent to submodularity of Phi along adjacent swaps; dominance of RSD is the
bound Phi >= Phi_RSD; one column per efficient assignment at an orbit representative links the assignment
probabilities to Phi. Run with PYTHONPATH=. so that cg.py is found.
- cg.py n m [--full] [--k K]: two-phase column generation from scratch; with --full it also solves the program with
  all columns. Logs: run_small.log, run_mid.log (values of G* quoted at the end of Section 4.3), run_k.log;
  run_big.log, run_big_k5.log: (5,4) not finished. cg_table.py summarizes the logs.
- full_only.py n m: the program with all columns (full54.log: (5,4), 123,606 columns, G* = 1,036,800, 0.6 GB).
  Numerically computed optimal values (exact dual certificates supplied for (4,3) and (5,4)): (3,3) 0, (4,3) 72, (4,4) 0, (5,3) 1296, (6,3) 15552, (7,3) 108504, (8,3) 733099.5,
  (5,4) 1036800.
- cg_warm.py n m --time T [--k K] [--mode ipmx|primal]: column generation started from reverse RSD (one column per
  profile: its random assignment), re-optimized with highspy (pip install highspy), stopping after T seconds.
  Every restricted optimum is a mechanism that satisfies the axioms and weakly dominates RSD, so its total gain
  ("lower") is a lower bound on G*. It reproduces (4,3) 72, (5,3) 1296, (6,3) 15552 and (7,3) 108504
  within seconds, with lower = upper at the end (run_warm_small.log).
  run_warm64_ipmx.log: (6,4), 19,941 profile orbits, 1,805,826 efficient assignments, G(reverse RSD) = 24,883,200;
  three restricted programs (19,941, 106,183 and 187,802 columns) all have the value of reverse RSD, and the fourth
  ends with a HiGHS error after 666 s (12 minutes in total). run_warm64_primal.log: the same with simplex re-solves;
  the first solve takes 258 s and the first re-solve ends with a HiGHS error. The "upper" column (Lagrangian bound)
  is uninformative here because the duals of these degenerate programs are far from optimal for the full program.
  These unfinished experiments are retained for transparency; no optimality claim for (6,4) is made in the manuscript.

## Simulations (Section 6) -- simulations/
- sim.c: exact (n=m+1<=8) and Monte Carlo evaluation of the swap (last-pair RSD), depth-k reversals (revK; the full
  reversal is rev(m-1)), the reshuffle (rand), and two further rules not discussed in the paper (opt, rev+K);
  also RSD and PS expected ranks. usage: ./sim exact|mc n m phi profiles samples seed [K] [reps]
- run_exp.sh: the full grid (E1.csv exact, E2.csv size x phi, E3.csv n>m+1, E4.csv further runs).
- gains_figure.py: Figure 3 from E2.csv (bars: 95% t confidence intervals over profiles).
- run_ci.sh: re-runs the phi = 1 cases of Table 1 with DUMP=1, which makes sim write one line per profile to stderr
  (perprofile/*.dump; same seeds, hence the same averages as E1.csv and E2.csv), then ci.py computes the 95% confidence
  intervals of Table 1 (t intervals over profiles; percentile bootstrap for the share of the gap closed) into ci.csv.
CSV columns: mode, n, m, phi, mechanism, gain per agent, s.e., share of agents strictly better (exact only),
share of profiles changed (exact only), RSD expected rank, PS expected rank.

## Economic implications (Sections 3 and 7)
The access-preservation and equal-division properties follow analytically from Lemma 3 and Theorem 1.
The fixed-seed manipulation in Section 7.2 is derived directly from Figure 1. The ceiling of 1/12 ranks
per agent for n=m+1 under impartial culture follows from Proposition 2; no additional simulation is required.
