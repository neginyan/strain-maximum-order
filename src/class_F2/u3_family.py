"""Stage U3, break attempt (A): does the constant of the law follow the curvature of the top?

Family V_b = (1-4b) cos z + b cos 2z (c4 = 1 + 12b).  For each b and sigma: the Gaussian floor (closed form, Lemma G of stage U2) and the smallest gap over
two-scale comb windows (u2comb.comb_eval, evaluated from the definitions; optimiser = the one of stage U2's k6_comb.py, copied), compared with
  (i)  the proved lower bound of Theorem E (outside part: g >= omega_o c_X/sqrt(Lambda)) and
  (ii) sqrt(c4) times the pendulum's value at the same sigma (prediction written in PLAN_U3.md: the ratio tends to 1).
Power check: the same optimiser must reproduce the pendulum values of stage U2 (0.75337, 0.51975, 0.39776 at sigma = 1e-4, 1e-6, 1e-8).
python3 u3_family.py [quick]      writes out/u3_family.json"""
import json, math, sys
import numpy as np
from scipy.optimize import minimize, minimize_scalar
import u2core as C
import u2comb as B
import u3pots as P3
from u3pots import consts

QUICK = len(sys.argv) > 1 and sys.argv[1] == 'quick'
BS = [0.25, 0.0, -1 / 16] if QUICK else [0.25, 1 / 12, 0.0, -1 / 24, -1 / 16]
SIGS = [1e-6] if QUICK else [1e-4, 1e-6, 1e-8]
MAXFEV = 120 if QUICK else 250
U2_PEND = {1e-4: 0.75337, 1e-6: 0.51975, 1e-8: 0.39776}


def gauss_floor(pot, sigma, vmax):
    f = lambda lb: C.g_aligned(0.0, math.exp(lb), sigma, C.mean_phi(pot, math.exp(lb) / 2))
    r = minimize_scalar(f, bounds=(math.log(sigma ** 2), math.log(2 * vmax)), method='bounded', options={'xatol': 1e-10}); return r.fun


def lo_opt(sigma, cn, vmax, n=2):
    def f(x):
        k0, ell, M, eta = np.exp(x)
        if not (0.5 < k0 < 5 and 1.5 < M < 1e9 and 1e-2 < eta < 5) or 0.5 * (M * ell) ** 2 * (1 + (eta / M) ** 2) > vmax or eta * ell < 4 * sigma: return 1e9
        v = sum(B.lo_parts(sigma, k0, ell, M, eta, 2.0, n, cn)); return v if (np.isfinite(v) and v > 0) else 1e9
    best = None; ex = 2.0 / (n + 2)
    for k0 in (0.9, 1.3, 1.8):
        M0 = 3 * math.exp(k0 * k0); l0 = min(2 * sigma ** ex * cn ** (-1 / (n + 2)), 0.6 * math.sqrt(2 * vmax) / M0); x0 = np.log([k0, l0, M0, max(0.4, 6 * sigma / l0)])
        for it in range(6):
            r = minimize(f, x0, method='Nelder-Mead', options={'maxfev': 4000, 'xatol': 1e-10, 'fatol': 1e-14, 'adaptive': True}); x0 = r.x
        if best is None or r.fun < best.fun: best = r
    return best.fun, best.x


def comb_opt(pot, sigma, vmax, x0, maxfev):
    def f(x):
        k0, ell, M, eta = np.exp(x)
        if not (0.5 < k0 < 5 and 1.5 < M < 1e9 and 1e-2 < eta < 5) or 0.5 * (M * ell) ** 2 * (1 + (eta / M) ** 2) > vmax: return 1e3
        try: r = B.comb_eval(sigma, pot, k0, ell, M, eta, nv=16, nth=12, nq=6, ngl=8)
        except FloatingPointError: return 1e3
        return r['g'] if (np.isfinite(r['g']) and r['g'] > 0 and abs(r['mass'] - 1) < 1e-6 and r['J'] > 1e-200) else 1e3
    best = None
    for d in (np.zeros(4), np.array([0.15, -0.1, -0.4, 0.2]), np.array([-0.15, -0.2, 0.5, -0.2])):
        r = minimize(f, x0 + d, method='Nelder-Mead', options={'maxfev': maxfev, 'xatol': 1e-6, 'fatol': 1e-10, 'adaptive': True})
        if best is None or r.fun < best.fun: best = r
    best = minimize(f, best.x, method='Nelder-Mead', options={'maxfev': maxfev, 'xatol': 1e-7, 'fatol': 1e-11, 'adaptive': True})
    k0, ell, M, eta = np.exp(best.x); return B.comb_eval(sigma, pot, k0, ell, M, eta, fine=True)


if __name__ == '__main__':
    np.seterr(over='raise', invalid='raise'); out = {}; pend = {}
    order = [0.0] + [b for b in BS if b != 0.0]
    for b in order:
        pot = C.pendulum() if b == 0.0 else P3.family(b); T = P3.terrain(P3.family(b)); k = consts(T); c4 = 1 + 12 * b; rows = []
        vmax = (math.pi / 2) ** 2 if b == 0.25 else math.pi ** 2; Ko = 100.0; om_o = 1 - math.sqrt(k['e3'] / Ko) - math.sqrt(30) / (6 * Ko)
        for sg in SIGS:
            l = math.log(1 / sg); gG = gauss_floor(pot, sg, vmax); _, x0 = lo_opt(sg, c4, vmax); r = comb_opt(pot, sg, vmax, x0, MAXFEV)
            if b == 0.0: pend[sg] = r['g']
            Lam = (2 * l + math.log(2 * (vmax + sg ** 2)) + math.log(10)) / 0.9; proved = om_o * k['cX'] / math.sqrt(Lam)
            row = dict(b=b, c4=c4, sigma=sg, g_gauss=gG, g_comb=r['g'], k0=r['k0'], M=r['M'], J=r['J'], Gamma_over_sJ=r['Gamma'] / (sg * r['J']), rem_over_Gamma=r['rem'] / r['Gamma'],
                       outside=bool(r['Gamma'] >= Ko * k['M4'] * sg ** 2), Gamma_over_M4_sigma2=r['Gamma'] / (k['M4'] * sg ** 2), var_z=r['var_z'], Lambda=Lam, c_X=k['cX'], omega_o=om_o, proved_bound=proved,
                       comb_over_proved=r['g'] / proved, main_term_ratio=r['Gamma'] / (sg * r['J']) * math.sqrt(Lam) / k['cX'], normalised=r['g'] * math.sqrt(l) / math.sqrt(c4),
                       ratio_to_sqrtc4_pendulum=r['g'] / (math.sqrt(c4) * pend[sg]), g_m_over_g_c=r['g_m'] / r['g_c'])
            rows.append(row)
            print('b=%+.4f c4=%.3g sig=%.0e  Gauss %.5f  comb %.5f  comb/(sqrt(c4) pendulum) %.4f  g sqrt(l)/sqrt(c4) %.3f | proved %.5f  comb/proved %.1f  main-term ratio %.1f  rem/Gamma %.1e  Gamma/(M4 sig^2) %.2e'
                  % (b, c4, sg, gG, r['g'], row['ratio_to_sqrtc4_pendulum'], row['normalised'], proved, row['comb_over_proved'], row['main_term_ratio'], row['rem_over_Gamma'], row['Gamma_over_M4_sigma2']), flush=True)
        out['b=%.6g' % b] = rows; json.dump(out, open('out/u3_family%s.json' % ('_quick' if QUICK else ''), 'w'), indent=1)
    if not QUICK:
        dev = max(abs(pend[s] / U2_PEND[s] - 1) for s in SIGS); print('power check: pendulum values of stage U2 reproduced within %.1e (relative)' % dev); out['power_check_pendulum_rel_dev'] = dev
        json.dump(out, open('out/u3_family.json', 'w'), indent=1)
