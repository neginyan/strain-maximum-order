"""Stage U5: break attempts against the all-state lower bound for a flat top (n = 4), with the signed combs D2s of stage U4 (tooth width free).

Potentials: the flat-top pendulum (c6 = 4; in class (F_4): the theorem applies) and the sextic V = -z^2/2 + c6 z^6/720, c6 = 1, 30 (not in the class:
phi is unbounded; states are confined to z-std <= basin/5 as in stage U2, and only the shape of the law is compared).
For each sigma: the Gaussian floor (closed form), stage U2's harmonic comb (rebuilt exactly: the D2s comb with s = 1, tv = sigma/k0^3), and the smallest
gap found over D2s (Nelder-Mead from stage U2's optimum, from a sharpened version of it, and from the previous sigma's optimum).
Judged against:  Theorem 5 of U5, last sentence (outside states: g >= omega_o c_4 sigma^(1/3)/Lambda^(2/3), Lambda with L^2 = Var X_z of the state),
the main-term inequality (Theorem 13 of U3) and the outside inequality sigma J g >= omega_o Gamma (Theorem 5 of U3).
Also: (P) power check: a restricted search (one tooth = an aligned Gaussian) must come down to the closed-form Gaussian floor;
      (I3) the inside information bound J < J_max(sigma) on states with Gamma < G sigma^2 (maximise J/J_max; sigma = 1e-8, 1e-10).
python3 u5_search.py [quick] [flat|sextic]      writes out/u5_search_<part>.json"""
import json, math, sys, time
import numpy as np
from scipy.optimize import minimize
import u5comb as C

QUICK = 'quick' in sys.argv[1:]
PART = [a for a in sys.argv[1:] if a in ('flat', 'inside', 'sextic')]
# stage U2's optimal harmonic combs (out/k6_comb.json of stage U2): sigma -> (k0, ell, M, eta, g)
U2PAR = {'flat': {1e-2: (1.31164, 0.4960638, 1.503207, 0.2937349, 0.31343319), 1e-3: (1.333985, 0.1995681, 2.7693, 0.3169737, 0.11190205),
                  1e-4: (1.366555, 0.08600827, 4.731234, 0.3011019, 0.039613662), 1e-5: (1.411645, 0.03794748, 7.904667, 0.276854, 0.014366226),
                  1e-6: (1.470321, 0.01692937, 13.08371, 0.2515664, 0.0053712462), 1e-8: (1.623533, 0.003423391, 35.61113, 0.2084059, 0.00081770174),
                  1e-10: (1.8182, 0.00070024, 95.99, 0.1738, None)},      # (1e-10: stage U2's value 0.000135819 was accurate to 3-4 digits only)
         'sextic1': {1e-3: (1.3368, 0.2490216, 2.903242, 0.3102899, 0.068486458), 1e-4: (1.371261, 0.1076366, 5.018664, 0.294892, 0.024138043),
                     1e-6: (1.479923, 0.02122156, 14.03723, 0.2473261, 0.0032879312)},
         'sextic30': {1e-3: (1.326435, 0.1467259, 2.333887, 0.3087752, 0.23683561), 1e-4: (1.357313, 0.06245711, 4.121742, 0.3027029, 0.082770961),
                      1e-6: (1.455776, 0.0122043, 11.64166, 0.2560692, 0.01101202)}}
# constants of Theorem 5 of U5 for the flat-top pendulum, psi = -V' (certified in u5_constants.py; float copies for the comparison)
CST = dict(c4=0.05678, omega_o=0.7909, G=100 * 8 / 3, K=4000.0, nu=2 / 3, asym=0.03937, tau=0.1, delta=0.25, sigma0=7.9e-10)
SEARCH = dict(q=4.0, hdiv=3.0, Q=6, maxgrid=600000); FINE = dict(q=12.0, hdiv=6.0, Q=9)


def u2_params(key, sg):
    """stage U2's parameters, geometrically interpolated in sigma where stage U2 has no entry; for the sextics at 1e-2: the flat-top values rescaled"""
    tab = U2PAR[key]
    if sg in tab: return tab[sg][:4], tab[sg][4]
    ss = sorted(tab)
    if sg > ss[-1]:
        k0, ell, M, eta, _ = U2PAR['flat'][sg]; c6 = 1.0 if key == 'sextic1' else 30.0; return (k0, ell * (4 / c6) ** (1 / 6), M, eta), None
    lo = max(s for s in ss if s < sg); hi = min(s for s in ss if s > sg); t = (math.log(sg) - math.log(lo)) / (math.log(hi) - math.log(lo))
    return tuple(math.exp((1 - t) * math.log(a) + t * math.log(b)) for a, b in zip(tab[lo][:4], tab[hi][:4])), None


def valid(q, L2max):
    return np.isfinite(q['g']) and q['g'] > 0 and abs(q['mass_ratio'] - 1) < 1e-6 and q['min_rho'] >= 0 and q['var_z'] <= L2max


def in_box(x):
    return math.log(1.2) <= x[0] <= math.log(80) and math.log(0.01) <= x[1] <= x[0] + 0.5 and -3 <= x[2] <= 40 and -12 <= x[3] <= 12 and x[4] >= x[2] - 3 and -8 <= x[5] <= 12


def minimise(fun, starts, maxfev):
    best = None
    for x0 in starts:
        r = minimize(fun, np.array(x0, float), method='Nelder-Mead', options={'maxfev': maxfev, 'xatol': 1e-5, 'fatol': 1e-10, 'adaptive': True})
        if best is None or r.fun < best.fun: best = r
    r = minimize(fun, best.x, method='Nelder-Mead', options={'maxfev': maxfev, 'xatol': 1e-6, 'fatol': 1e-11, 'adaptive': True})
    return r if r.fun < best.fun else best


def Lam(sg, L2): return (2 * math.log(1 / sg) + math.log(2 * (L2 + sg * sg)) + math.log(1 / CST['tau'])) / (1 - CST['tau'])


def judge(q, sg):
    L = Lam(sg, q['var_z']); main = q['Gamma'] / (sg * q['J']) * L ** (2 / 3) / (CST['c4'] * sg ** (1 / 3)); outside = q['Gamma'] >= CST['G'] * sg * sg
    proved = CST['omega_o'] * CST['c4'] * sg ** (1 / 3) / L ** (2 / 3)
    Lpi = Lam(sg, math.pi ** 2); allb = (1 - CST['delta']) * CST['c4'] * sg ** (1 / 3) / Lpi ** (2 / 3)       # Theorem 5 of U5 (class constant L = pi), claimed for sigma <= sigma0
    return dict(in_range_of_theorem5=bool(sg <= CST['sigma0']), all_state_bound=allb, g_over_all_state_bound=q['g'] / allb, remainder_over_Gamma=(q['sJg'] - q['Gamma']) / q['Gamma'],
                Lambda=L, outside=bool(outside), Gamma_over_Gsigma2=q['Gamma'] / (CST['G'] * sg * sg), proved_outside=proved, g_over_proved=q['g'] / proved, main_ratio=main,
                outside_ratio=q['sJg'] / (CST['omega_o'] * q['Gamma']) if outside else None, asym_ref=CST['asym'] * sg ** (1 / 3) / math.log(1 / sg) ** (2 / 3))


def run_potential(key, pot, sigmas, L2max, maxfev, is_class):
    rows = []; prev = None
    for sg in sigmas:
        t0 = time.time(); floor, bG = C.gauss_floor(pot, sg, L2max)
        (k0, ell, M, eta), gU2 = u2_params(key, sg); xu = C.u2_comb_x(k0, ell, M, eta, sg); qu = C.comb_eval(xu, sg, pot, **FINE)

        def f(x):
            if not in_box(x): return 1e3
            try: q = C.comb_eval(x, sg, pot, **SEARCH)
            except (ValueError, FloatingPointError, OverflowError, MemoryError): return 1e3
            return q['g'] if valid(q, L2max) else 1e3
        starts = [xu[:5] + [6.0], [xu[0] + 0.1, math.log(0.15), xu[2], xu[3], xu[4], 3.5]]
        if prev is not None:                                    # continuation: the previous optimum with the lengths rescaled like stage U2's
            (k0p, ellp, Mp, etap), _ = u2_params(key, prev[0]); xp = C.u2_comb_x(k0p, ellp, Mp, etap, prev[0]); starts.append([prev[1][i] + (xu[i] - xp[i] if i in (2, 3, 4) else 0.0) for i in range(6)])
        if QUICK: starts = starts[1:2] if prev is None else starts[2:3]
        r = minimise(f, starts, maxfev); x = r.x; q = C.comb_eval(x, sg, pot, **FINE); qs = C.comb_eval(x, sg, pot, **SEARCH); prev = (sg, list(x))
        row = dict(potential=key, sigma=sg, gauss_floor=floor, g_U2_comb_here=qu['g'], g_U2_comb_stageU2=gU2, g=q['g'], x=list(map(float, x)), rel_dev_search_vs_fine=abs(qs['g'] / q['g'] - 1),
                   J=q['J'], A=q['A'], B=q['B'], Gamma=q['Gamma'], N0=q['N0'], sJg=q['sJg'], var_z=q['var_z'], g_m_over_g_c=q['g_m'] / q['g_c'],
                   shape=dict(d=q['d'], tv=q['tv'], Lv=q['Lv'], Lt=q['Lt'], Lw=q['Lw'], s=q['s']), remainder_over_Gamma=(q['sJg'] - q['Gamma']) / q['Gamma'])
        l = math.log(1 / sg); row['normalised'] = q['g'] * l ** (2 / 3) / (pot.c_top * sg) ** (1 / 3)
        if is_class: row['judge'] = judge(q, sg); row['judge_U2_comb'] = judge(qu, sg)
        rows.append(row)
        print('%-9s sigma=%.0e  floor %.6g  U2 comb %.6g%s  D2s %.6g (%.3f of U2 comb, %.3f of floor; quad %.0e)  norm %.3f  shape d %.2f tv %.3f Lv %.0f Lt %.0f Lw %.0f s %.4f%s  (%.0f s)'
              % (key, sg, floor, qu['g'], '' if gU2 is None else ' [stage U2: %.6g]' % gU2, q['g'], q['g'] / qu['g'], q['g'] / floor, row['rel_dev_search_vs_fine'], row['normalised'],
                 q['d'], q['tv'], q['Lv'], q['Lt'], q['Lw'], q['s'],
                 '' if not is_class else '  | %s  g/proved %.1f  main %.1f%s' % ('outside' if row['judge']['outside'] else 'inside', row['judge']['g_over_proved'], row['judge']['main_ratio'],
                                                                              '' if row['judge']['outside_ratio'] is None else '  out-ineq %.3f' % row['judge']['outside_ratio']), time.time() - t0), flush=True)
    return rows


def power_check(pot, sg, L2max):
    """one tooth (d = 40 sigma, Lv = tv, s = 1, Lt = Lw): an aligned Gaussian with variances (tv^2/2, Lw^2).  The search over (tv, Lw) from a bad start must find the floor."""
    floor, bG = C.gauss_floor(pot, sg, L2max)

    def f(y):
        if not (math.log(0.011) <= y[0] <= math.log(20) and 0 <= y[1] <= 40): return 1e3
        q = C.comb_eval([math.log(40.0), y[0], y[0], 30.0, y[1], 30.0], sg, pot, **SEARCH); return q['g'] if valid(q, L2max) else 1e3
    y0 = [math.log(3.0), math.log(10.0)]; g0 = f(y0); r = minimize(f, y0, method='Nelder-Mead', options={'maxfev': 400, 'xatol': 1e-7, 'fatol': 1e-13});
    # the floor has a = 0; the box stops at tv = 0.011 sigma (a = 6e-5 sigma^2): compare with the closed form at that a as well
    a = (math.exp(r.x[0]) * sg) ** 2 / 2; b = (math.exp(r.x[1]) * sg) ** 2
    return dict(sigma=sg, start_g=g0, found=r.fun, floor=floor, rel_to_floor=r.fun / floor - 1, closed_form_at_found_state=C.gauss_gap(pot, sg, a, b), b_found_over_b_floor=b / bG)


def inside_attack(pot, sg, maxfev):
    """maximise J/J_max(sigma) over D2s states with Gamma < G sigma^2  (Remark 6 of U5: J < J_max = max{(K + 1/nu) G sigma^2, (G/c_4) sigma^(2/3) Lambda^(2/3)})"""
    Gs = CST['G'] * sg * sg

    def score(q):
        Jm = max((CST['K'] + 1 / CST['nu']) * Gs, CST['G'] / CST['c4'] * sg ** (2 / 3) * Lam(sg, q['var_z']) ** (2 / 3)); return q['J'] / Jm, Jm

    def f(x):
        if not in_box(x): return 1e3
        try: q = C.comb_eval(x, sg, pot, **SEARCH)
        except (ValueError, FloatingPointError, OverflowError, MemoryError): return 1e3
        if not valid(q, math.pi ** 2): return 1e3
        pen = max(0.0, math.log(q['Gamma'] / Gs)); return -score(q)[0] + 10 * pen
    (k0, ell, M, eta), _ = u2_params('flat', 1e-8); xu = C.u2_comb_x(k0, ell, M, eta, 1e-8); best = None
    # starts: the optimal comb's teeth with a small weight (c = Lt/Lw small) on a broad pedestal, three pedestal sizes
    for Lw_abs, tvv in ((0.3, 0.3), (1.0, 0.15), (2.5, 0.5)):
        Lw = Lw_abs / sg; Lt = math.exp(xu[4]) * math.exp(xu[3]) / (1 + math.exp(xu[3])) * (1e-8 / sg) ** (2 / 3) * 1.0; r_ = min(Lt / Lw, 0.5)
        x0 = [xu[0], math.log(tvv), xu[2] + (2 / 3) * math.log(1e-8 / sg), math.log(r_ / (1 - r_)), math.log(Lw), 0.0]
        r = minimize(f, x0, method='Nelder-Mead', options={'maxfev': maxfev, 'xatol': 1e-5, 'fatol': 1e-12, 'adaptive': True})
        if best is None or r.fun < best.fun: best = r
    q = C.comb_eval(best.x, sg, pot, **FINE); sc, Jm = score(q)
    return dict(sigma=sg, inside=bool(q['Gamma'] < Gs), Gamma_over_Gsigma2=q['Gamma'] / Gs, J=q['J'], J_max=Jm, J_over_Jmax=sc, x=list(map(float, best.x)),
                main_ratio=q['Gamma'] / (sg * q['J']) * Lam(sg, q['var_z']) ** (2 / 3) / (CST['c4'] * sg ** (1 / 3)))


if __name__ == '__main__':
    t0 = time.time(); parts = PART or ['flat', 'inside', 'sextic']
    if 'flat' in parts:
        out = {}; pot = C.flat(); L2 = math.pi ** 2
        out['power_check'] = [power_check(pot, sg, L2) for sg in ((1e-3,) if QUICK else (1e-2, 1e-4, 1e-6))]
        for r in out['power_check']: print('power check sigma=%.0e: one-tooth search from g = %.4f came down to %.8f; closed-form Gaussian floor %.8f (rel %.1e: the box stops the tooth at tv = 0.011 sigma; closed form at the found state %.8f)' % (r['sigma'], r['start_g'], r['found'], r['floor'], r['rel_to_floor'], r['closed_form_at_found_state']), flush=True)
        out['rows'] = run_potential('flat', pot, [1e-3, 1e-5] if QUICK else [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8, 1e-10], L2, 120 if QUICK else 300, True)
        json.dump(out, open('out/u5_search_flat%s.json' % ('_quick' if QUICK else ''), 'w'), indent=1)
    if 'inside' in parts:
        pot = C.flat(); out = {}
        out['inside_attack'] = [inside_attack(pot, sg, 100 if QUICK else 250) for sg in ((1e-8,) if QUICK else (1e-8, 1e-10))]
        for r in out['inside_attack']: print('inside attack sigma=%.0e: Gamma/(G sigma^2) = %.3f, J = %.3e, J_max = %.3e, J/J_max = %.4f (must be < 1), main-term ratio %.1f' % (r['sigma'], r['Gamma_over_Gsigma2'], r['J'], r['J_max'], r['J_over_Jmax'], r['main_ratio']), flush=True)
        json.dump(out, open('out/u5_search_inside%s.json' % ('_quick' if QUICK else ''), 'w'), indent=1)
    if 'sextic' in parts:
        out = {}
        for key, c6 in ((('sextic1', 1.0),) if QUICK else (('sextic1', 1.0), ('sextic30', 30.0))):
            pot = C.PolyPot(c6, 4, 'sextic c6=%g' % c6); L2 = ((96 / c6) ** 0.25 / 5) ** 2
            out[key] = run_potential(key, pot, [1e-4] if QUICK else [1e-3, 1e-4, 1e-5, 1e-6], L2, 120 if QUICK else 300, False)   # (stage U2's confinement z-std <= basin/5 leaves no room for combs at 1e-2)
        json.dump(out, open('out/u5_search_sextic%s.json' % ('_quick' if QUICK else ''), 'w'), indent=1)
    print('U5 SEARCH DONE (%.0f s)' % (time.time() - t0))
