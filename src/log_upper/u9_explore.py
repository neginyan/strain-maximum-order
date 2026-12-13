"""Exploration (numerical evidence): the first parameter choice of the construction (amplitude 1/2, e^Lambda = L0/r) and the optimized choice, sigma = 1e-2 ... 1e-12."""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'out'); os.makedirs(OUT, exist_ok=True); sys.path.insert(0, HERE)
from mpmath import mp, mpf, sqrt, exp, log, pi, nstr
import u9_state as S
mp.dps = 60
L = pi; L0 = L / sqrt(2)
Cn = {'pendulum': mpf(1), 'flat': mpf(3) / 4 * mpf(4) ** (mpf(1) / 3), 'order6': None}
rows = []
for pot in ('pendulum', 'flat', 'order6'):
    n = S.POTS[pot]['n']; c = S.POTS[pot]['c']; be = S.beta7(pot)
    CnG = 2 * (1 + mpf(2) / n) * (n * be / 8) ** (mpf(2) / (n + 2))
    p = mpf(n - 2) / (n + 2); qq = mpf(n) / (n + 2)
    print(f'== {pot} (n={n})  Gaussian-state constant C_n = {nstr(CnG, 6)}')
    print(' sigma | fam | Lam    rho/L0   eps0  | B/est   A/est   | G/(sJ)  /lead  | g(def)  rem      | g*ln^q/s^p  g/(C_n s^p) | J')
    for e in ((2, 4, 6, 8, 10, 12) if 'quick' in sys.argv else range(2, 13)):
        sig = mpf(10) ** (-e); ell = log(1 / sig)
        for fam in ('gemini', 'best'):
            if fam == 'gemini':
                h = mpf(1) / 2; r, Lam = S.gemini_params(pot, sig, L0, h)
            else:
                h = mpf(1); bp = S.best_params(pot, sig, L0, mpf(1), h)
                if bp is None: continue
                r, Lam, _ = bp
            k = sqrt(Lam) / sig; kz, kp = S.tilted(sig, L0, r, k)
            q = S.quantities(pot, sig, L0, r, kz, kp, h)
            Best = (r / L0) * Lam * exp(-Lam); Aest = sig ** 2 / L0 ** 2 + sig ** 2 * exp(-Lam) / (r * L0)
            lead, kap = S.leading(pot, sig, q['rho'], Lam, L0, h)
            row = dict(pot=pot, sigma=float(sig), family=fam, Lambda=float(Lam), rho_over_L0=float(q['rho'] / L0), eps0=float(q['eps0']),
                       B_over_est=float(q['B'] / Best), A_over_est=float(q['A'] / Aest), ratio=float(q['ratio']), ratio_over_leading=float(q['ratio'] / lead),
                       g=float(q['g']), rem=float(q['rem']), g_norm_log=float(q['g'] * ell ** qq / sig ** p), g_over_gauss=float(q['g'] / (CnG * sig ** p)), J=float(q['J']), kappa=float(kap))
            rows.append(row)
            print(f" 1e-{e:<2d} | {fam[:4]} | {row['Lambda']:.3f} {row['rho_over_L0']:.2e} {row['eps0']:.3f} | {row['B_over_est']:.4f} {row['A_over_est']:.4f} | {row['ratio']:.3e} {row['ratio_over_leading']:.4f} | {row['g']:.3e} {row['rem']:+.1e} | {row['g_norm_log']:.4f}  {row['g_over_gauss']:.4f} | {row['J']:.2e}")
json.dump(rows, open(OUT + '/u9_explore' + ('_quick' if 'quick' in sys.argv else '') + '.json', 'w'), indent=1)
