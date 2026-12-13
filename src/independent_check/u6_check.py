"""Stage U6: the lines of Lemma 4 and the conclusion of Theorem 5 (stage U5) on many states, with a new evaluator (u6eval.py).

1. cross-check of u6eval against U4's evaluator u4eval.Eval (independent code) on random states
2. random sweep: random mixtures (positive and signed), one cluster per state, centred anywhere in [0, pi] (top, slopes, well),
   at several sigma for the pendulum and the flat-top pendulum: every line of Lemma 4 (ratios must be <= 1), the wrong versions,
   and, for sigma <= sigma0, the conclusion  sigma J g >= (1 - delta) Gamma  and  g >= the lower bound of Theorem 5
3. family J: states whose information J lies just above J0 (a broad Gaussian plus a small narrow part)

python3 u6_check.py [quick]      writes out/u6_check.json; ends with ALL U6 CHECKS PASS"""
import json, math, sys, time
import numpy as np
import u4eval as U
import u6eval as E

QUICK = len(sys.argv) > 1 and sys.argv[1] == 'quick'
FAIL = []
TW = 1 / 13; DELTA = 0.25
# the constants of Theorem 5 (recomputed in u6_constants.py): pendulum with c_X of U3 (n = 2), flat-top pendulum (n = 4)
CASES = {'pendulum': dict(pot=E.pendulum, n=2, cn=0.1362949, J0=1.1e-4, sigma0=4.1e-5),
         'flat': dict(pot=E.flat, n=4, cn=0.0567781, J0=1.01e-5, sigma0=7.9e-10)}


def check(ok, label):
    print(('PASS  ' if ok else 'FAIL  ') + label, flush=True)
    if not ok: FAIL.append(label)


def Lam(s, L2=math.pi ** 2, tau=0.1): return (2 * math.log(1 / s) + math.log(2 * (L2 + s * s)) + math.log(1 / tau)) / (1 - tau)
def thm5_bound(case, s): n = case['n']; return (1 - DELTA) * case['cn'] * s ** ((n - 2) / (n + 2)) / Lam(s) ** (n / (n + 2))


def rand_cov(rng, sigma, lo, hi):
    a, b = sigma * 10 ** rng.uniform(lo, hi, 2); th = rng.uniform(0, math.pi); R = E.rot(th); return R @ np.diag([a * a, b * b]) @ R.T


def random_state(rng, sigma, signed=False):
    """one cluster: 1-5 components within ~ 20 sigma of a centre z0 in [0, pi] (p0 ~ sigma);  signed: a wide Gaussian minus a narrower one plus extras"""
    z0 = rng.choice([0.0, rng.uniform(0, math.pi), math.pi, rng.uniform(0, 0.3)]); c0 = np.array([z0 + rng.normal() * 3 * sigma, rng.normal() * 3 * sigma])
    comps = []
    if signed:
        C1 = rand_cov(rng, sigma, 0.3, 1.3); r = rng.uniform(0.2, 0.8); C2 = r * r * C1 + 1e-6 * sigma * sigma * np.eye(2)
        f = math.sqrt(np.linalg.det(C2) / np.linalg.det(C1)) * rng.uniform(0.3, 0.98); comps += [(1.0, c0, C1), (-f, c0, C2)]
    for _ in range(int(rng.integers(1, 5)) if not signed else int(rng.integers(0, 3))):
        comps.append((rng.uniform(0.1, 1.0), c0 + rng.normal(size=2) * 6 * sigma, rand_cov(rng, sigma, -0.5, 1.0)))
    return comps


def arrays(comps): return np.array([c[0] for c in comps]), np.array([c[1] for c in comps]), np.array([c[2] for c in comps])


def evaluate(comps, sigma, pot, h=None, theta=math.pi / 4, mp=6e7):
    w, mu, C = arrays(comps); return E.evaluate(w, mu, C, sigma, pot, theta=theta, h=h or (sigma / 3, sigma / 3), max_points=mp)


def run():
    out = {}; t0 = time.time()
    # 1. cross-check against u4eval.Eval
    rng = np.random.default_rng(11); dev = 0.0
    for i in range(4 if QUICK else 12):
        sg = 0.03; pot6 = E.pendulum() if i % 2 == 0 else E.flat(); pot4 = U.pendulum() if i % 2 == 0 else U.flat()
        comps = random_state(rng, sg, signed=(i % 3 == 0)); st = U.State(comps)
        a = U.Eval(st, sg, pot4, h=(sg / 7, sg / 7)).quantities(); b = evaluate(comps, sg, pot6, h=(sg / 5, sg / 5))
        for k4, k6 in (('J', 'J'), ('Gamma', 'Gamma'), ('E2', 'E2'), ('Xi2', 'Xi2'), ('Iz', 'Iz'), ('sJg', 'sJg'), ('sJg_direct', 'sJg'), ('Ephi_p', 'Ephip')):
            dev = max(dev, abs(b[k6] / a[k4] - 1))
    check(dev < 1e-8, 'u6eval against u4eval.Eval (independent code, different grids) on %d random states: max rel. difference %.1e (J, Gamma, E2, Xi^2, I_z, sigma J g two ways, E[phi st_p^2])' % (4 if QUICK else 12, dev))
    out['crosscheck_u4eval'] = dev
    # 2. random sweep
    sweep = {'pendulum': [1e-2, 1e-3, 4.1e-5, 1e-6], 'flat': [1e-2, 1e-4, 7.9e-10]}
    nst = 25 if QUICK else 120
    lines = ('CS', 'glaeser_E3', 'L10', 'Iz_le_J', 'Jp_le_J', 'J_le_2', 'lemma4_first', 'Rprime', 'E3', 'lemma4_second')
    res = {}
    for name, sigmas in sweep.items():
        case = CASES[name]; pot = case['pot']()
        for sg in sigmas:
            rng = np.random.default_rng(100 + int(-math.log10(sg) * 10)); mx = dict.fromkeys(lines + ('wrong_nolog', 'wrong_no_e3', 'wrong_J0LW', 'rem_over_Gamma', 'quad'), 0.0)
            worst_concl = math.inf; worst_g = math.inf; nJ0 = 0; n = 0
            for i in range(nst):
                comps = random_state(rng, sg, signed=(i % 4 == 0))
                try: q = evaluate(comps, sg, pot)
                except ValueError: continue
                if q['neg_density']: continue
                r = E.lemma4_lines(q, sg, pot, tW=TW, J0=case['J0']); n += 1
                for k in mx:
                    if k == 'quad': mx[k] = max(mx[k], abs(q['quad_first']), abs(q['quad_second']))
                    elif k in r: mx[k] = max(mx[k], r[k])
                if q['J'] <= case['J0']: nJ0 += 1
                if sg <= case['sigma0']:
                    worst_concl = min(worst_concl, q['sJg'] / ((1 - DELTA) * q['Gamma'])); worst_g = min(worst_g, q['g'] / thm5_bound(case, sg))
            res['%s %.1e' % (name, sg)] = dict(states=n, max=mx, J_le_J0=nJ0, worst_conclusion=worst_concl, worst_g_over_bound=worst_g)
            print('  %-9s sigma=%.1e  %3d states: ' % (name, sg, n) + '  '.join('%s %.2g' % (k, v) for k, v in mx.items()) +
                  ('   | sJg/((1-delta)Gamma) >= %.4f, g/bound >= %.1f' % (worst_concl, worst_g) if sg <= case['sigma0'] else '   | (sigma > sigma0: no claim)'), flush=True)
    for key, r in res.items():
        m = r['max']
        check(all(m[k] <= 1 for k in lines if k != 'lemma4_second') and m['lemma4_second'] <= 1, '%s: all lines of Lemma 4 hold on %d states (largest ratio %.3g, at %s)' % (key, r['states'], max(m[k] for k in lines), max(lines, key=lambda k: m[k])))
        if math.isfinite(r['worst_conclusion']):
            check(r['worst_conclusion'] >= 1 and r['worst_g_over_bound'] >= 1, '%s: Theorem 5 conclusion on %d states: sigma J g/((1-delta) Gamma) >= %.5f, g/bound >= %.1f' % (key, r['states'], r['worst_conclusion'], r['worst_g_over_bound']))
    # wrong versions must break somewhere in the sweep
    check(max(r['max']['wrong_nolog'] for r in res.values()) > 1, 'power: Lemma 10 of L without the logarithm (Xi^2 <= I_z) is broken in the sweep (largest ratio %.3f)' % max(r['max']['wrong_nolog'] for r in res.values()))
    out['sweep'] = res
    # 3. family J: J just above J0
    famJ = {}
    JLIST = ((('pendulum', 4.1e-5, (1.05,)), ('flat', 7.9e-10, (1.05,))) if QUICK else
             (('pendulum', 4.1e-5, (1.05, 1.3, 2.0, 4.0)), ('pendulum', 1e-2, (1.05, 2.0)), ('flat', 7.9e-10, (1.05, 2.0, 4.0)), ('flat', 1e-2, (2.0,))))
    for name, sg, targets in JLIST:
        case = CASES[name]; pot = case['pot'](); J0 = case['J0']; rows = []
        for tgt in targets:
            for kind in (('comb at the top', 'blob on the slope') if QUICK else ('blob at the top', 'comb at the top', 'blob on the slope')):
                Jt = tgt * J0; eps = 0.6 * Jt                                   # weight of the narrow part (its own J is ~ 0.3)
                c0 = np.array([0.0, 0.0]) if kind != 'blob on the slope' else np.array([1.0, 0.0]); T = np.stack([E.EV, E.EW], 1)

                def build(b):
                    comps = [(1 - eps, c0, T @ np.diag([b * b, b * b]) @ T.T)]
                    if kind == 'comb at the top':
                        for j in range(-4, 5): comps.append((eps / 9, c0 + T @ np.array([j * 3 * sg, 0.0]), T @ np.diag([(2 * sg) ** 2, (8 * sg) ** 2]) @ T.T))
                    else: comps.append((eps, c0 + np.array([0.0, 2 * sg]), np.diag([(2 * sg) ** 2, (3 * sg) ** 2])))
                    return comps
                hh = sg / 0.9; Jb = lambda b: (1 - eps) * 2 * sg * sg / (b * b + sg * sg)
                b = sg * math.sqrt(2 / (0.6 * Jt))
                try:
                    for _ in range(2):                                         # two passes: put J at the target
                        q = evaluate(build(b), sg, pot, h=(hh, hh), mp=1.2e8); extra = q['J'] - Jb(b); need = Jt - extra
                        if need <= 0.05 * Jt: break
                        b = math.sqrt(max((1 - eps) * 2 * sg * sg / need - sg * sg, sg * sg))
                    q = evaluate(build(b), sg, pot, h=(hh, hh), mp=1.2e8)
                except ValueError as e_: print('   (skip: %s)' % e_); continue
                r = E.lemma4_lines(q, sg, pot, tW=TW, J0=J0)
                rows.append(dict(kind=kind, target=tgt, J_over_J0=q['J'] / J0, rem=r['rem_over_Gamma'], lemma4_first=r['lemma4_first'], lemma4_second=r.get('lemma4_second', float('nan')),
                                 L10=r['L10'], concl=q['sJg'] / ((1 - DELTA) * q['Gamma']), g_over_bound=q['g'] / thm5_bound(case, sg), grid=q['grid']))
                print('  J-family %-9s sigma=%.1e %-18s J/J0 = %6.3f  |E2+R\'|/Gamma = %.2e  lemma4 (first, second) = (%.2e, %.2e)  L10 %.2f  sJg/((1-d)Gamma) = %.5f  g/bound = %.1f'
                      % (name, sg, kind, q['J'] / J0, r['rem_over_Gamma'], r['lemma4_first'], rows[-1]['lemma4_second'], r['L10'], rows[-1]['concl'], rows[-1]['g_over_bound']), flush=True)
        famJ['%s %.1e' % (name, sg)] = rows
        if not rows: check(False, 'family J %s sigma=%.1e: no state evaluated' % (name, sg)); continue
        ok = all(rr['lemma4_first'] <= 1 and (not (rr['J_over_J0'] >= 1) or rr['lemma4_second'] <= 1) and rr['L10'] <= 1 for rr in rows)
        if sg <= case['sigma0']: ok = ok and all(rr['concl'] >= 1 and rr['g_over_bound'] >= 1 for rr in rows)
        check(ok, 'family J (J just above J0) %s sigma=%.1e: %d states, J/J0 in [%.2f, %.2f], lines of Lemma 4%s hold' % (name, sg, len(rows), min(rr['J_over_J0'] for rr in rows), max(rr['J_over_J0'] for rr in rows), ' and Theorem 5' if sg <= case['sigma0'] else ''))
    out['family_J'] = famJ
    json.dump(out, open('out/u6_check%s.json' % ('_quick' if QUICK else ''), 'w'), indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else (bool(o) if isinstance(o, np.bool_) else str(o)))
    print('ALL U6 CHECKS PASS (%.0f s)' % (time.time() - t0) if not FAIL else 'SOME CHECKS FAIL (%.0f s): %s' % (time.time() - t0, FAIL))


if __name__ == '__main__':
    run(); sys.exit(1 if FAIL else 0)
