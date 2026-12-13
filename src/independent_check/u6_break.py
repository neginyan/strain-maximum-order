"""Stage U6: break attempts against Lemma 4 and Theorem 5 of stage U5, with state families that stage U5 did not use.

Families (all built here, except D, which is U4's signed comb D2s_comb from u4_break.py):
  T  tilted combs: a row of thin teeth along a free direction, each tooth long along another free direction, under a Gaussian envelope,
     plus a broad background; free centre z_c (top, slope or well)
  S  states across the top and the well: a comb at the top, a blob at the well z = pi and (for sigma = 1e-2) a long piece along z between them;
     at sigma0 the top and the well are evaluated on separate grids (they do not interact: e^-(pi/sigma)^2) and combined with their weights
  P  states with structure along p: a lattice of blobs in (z, p) with rows stacked along p
  D  U4's signed comb (D2s), the family of U5's minimisers
Objectives:  'lemma4' maximise the ratio of the first statement of Lemma 4;  'rem' maximise |E2 + R'|/Gamma (Theorem 5 claims <= 1/4 for sigma <= sigma0);
             'gap' minimise g / (the lower bound of Theorem 5);  power checks: 'nolog' (Lemma 10 of L without its logarithm) and the Gaussian floor.
python3 u6_break.py [quick] [part]      writes out/u6_break[_part][_quick].json"""
import json, math, sys, time
import numpy as np
from scipy.optimize import minimize
import u6eval as E
import u4_break as UB

QUICK = 'quick' in sys.argv[1:]
PART = [a for a in sys.argv[1:] if a != 'quick']
TW = 1 / 13; DELTA = 0.25
CASES = {'pendulum': dict(pot=E.pendulum, n=2, cn=0.1362949, J0=1.1e-4, sigma0=4.1e-5),
         'flat': dict(pot=E.flat, n=4, cn=0.0567781, J0=1.01e-5, sigma0=7.9e-10)}
T2 = np.stack([E.EV, E.EW], 1)


def Lam(s, L2=math.pi ** 2, tau=0.1): return (2 * math.log(1 / s) + math.log(2 * (L2 + s * s)) + math.log(1 / tau)) / (1 - tau)
def thm5_bound(case, s): n = case['n']; return (1 - DELTA) * case['cn'] * s ** ((n - 2) / (n + 2)) / Lam(s) ** (n / (n + 2))
def sig(x): return 1 / (1 + math.exp(-x))
def unit(a): return np.array([math.cos(a), math.sin(a)])


# ------------------------------------------------------------------ families: each returns a list of clusters [(weight, comps, theta, h)]
def fam_T(x, sg):
    d, t, Lr, Lt, Lb = (sg * math.exp(min(max(v, -3.5), 4.0)) for v in (x[0], x[1], x[2], x[3], x[6]))
    ar, at = x[4], x[4] + x[5]; wb = 3 * sig(x[7]); zc = x[8]
    er = unit(ar); et = unit(at); Rt = np.stack([et, unit(at + math.pi / 2)], 1)
    nmax = max(1, min(int(3 * Lr / d), 25)); comps = []
    for j in range(-nmax, nmax + 1):
        comps.append((math.exp(-(j * d) ** 2 / (2 * Lr * Lr)), np.array([zc, 0.0]) + j * d * er, Rt @ np.diag([Lt * Lt, t * t]) @ Rt.T))
    tot = sum(c[0] for c in comps); Rr = np.stack([er, unit(ar + math.pi / 2)], 1)
    comps.append((wb * tot, np.array([zc, 0.0]), Rr @ np.diag([(1.5 * Lr) ** 2, Lb * Lb]) @ Rr.T))
    return [(1.0, comps, ar, (sg / 1.6, sg / 1.6))]


def fam_P(x, sg):
    dz, dp, tz, tp, Lz, Lp = (sg * math.exp(min(max(v, -3.5), 3.5)) for v in x[:6]); zc = x[6]; tilt = x[7]
    nz = max(0, min(int(2.5 * Lz / dz), 8)); np_ = max(1, min(int(2.5 * Lp / dp), 8)); comps = []; R = E.rot(tilt)
    for i in range(-nz, nz + 1):
        for j in range(-np_, np_ + 1):
            comps.append((math.exp(-(i * dz) ** 2 / (2 * Lz * Lz) - (j * dp) ** 2 / (2 * Lp * Lp)), np.array([zc + i * dz, j * dp]), R @ np.diag([tz * tz, tp * tp]) @ R.T))
    return [(1.0, comps, 0.0, (sg / 1.6, sg / 1.6))]


def fam_S(x, sg, joint):
    """comb at the top (aligned with v, w) + blob at the well;  joint: one grid with a long piece along z (only for moderate sigma)"""
    d, t, Lr, Lt = (sg * math.exp(min(max(v, -3.0), 3.5)) for v in x[:4]); a = 0.9 * sig(x[4]); bw1, bw2 = (sg * math.exp(min(max(v, -2.0), 3.0)) for v in x[5:7])
    nmax = max(1, min(int(3 * Lr / d), 20)); top = []
    for j in range(-nmax, nmax + 1):
        top.append((math.exp(-(j * d) ** 2 / (2 * Lr * Lr)), T2 @ np.array([j * d, 0.0]), T2 @ np.diag([t * t, Lt * Lt]) @ T2.T))
    tt = sum(c[0] for c in top); top = [(c[0] / tt, c[1], c[2]) for c in top]
    well = [(1.0, np.array([math.pi, 0.0]), np.diag([bw1 ** 2, bw2 ** 2]))]
    if not joint: return [(1 - a, top, math.pi / 4, (sg / 1.6, sg / 1.6)), (a, well, 0.0, (sg / 1.6, sg / 1.6))]
    lz = min(math.exp(x[7]), 1.2); lw = 0.5 * sig(x[8]); lp = sg * math.exp(min(max(x[9] if len(x) > 9 else 0.0, -1.0), 2.0))
    comps = [((1 - a) * (1 - lw) * c[0], c[1], c[2]) for c in top] + [(a * (1 - lw), well[0][1], well[0][2]), (lw, np.array([math.pi / 2, 0.0]), np.diag([lz * lz, lp * lp]))]
    return [(1.0, comps, 0.0, (sg / 1.6, sg / 1.6))]


def fam_D(x, sg):
    st = UB.D2s_comb(x, sg, tmax=7.0); Lt = math.exp(x[4]) * sg / (1 + math.exp(-x[3]))
    return [(1.0, [(w, m, c) for w, m, c in zip(st.w, st.mu, st.C)], math.pi / 4, (sg / 1.8, math.sqrt(Lt * Lt + sg * sg) / 2.0))]


def evaluate_clusters(clusters, sg, pot):
    """combine independent clusters: expectations add with the cluster weights (the clusters are > 1e4 sigma apart)"""
    tot = None; wsum = 0.0; mus = []
    for wc, comps, th, h in clusters:
        w = np.array([c[0] for c in comps]); mu = np.array([c[1] for c in comps]); C = np.array([c[2] for c in comps])
        q = E.evaluate(w, mu, C, sg, pot, theta=th, h=h, max_points=8e6)
        if q['neg_density']: raise ValueError('negative density')
        mz = float(w @ mu[:, 0] / w.sum()); mus.append((wc, mz, q['var_z']))
        if tot is None: tot = {k: wc * q[k] for k in q if isinstance(q[k], float)}
        else:
            for k in tot: tot[k] += wc * q[k]
        wsum += wc
    q = {k: v / wsum for k, v in tot.items()}
    q['J'] = q['A'] + q['B']; q['sJg'] = 2 * q['A'] + q['N']; q['g'] = q['sJg'] / (sg * q['J'])
    m = sum(wc * mz for wc, mz, _ in mus) / wsum; q['var_z'] = sum(wc * (vz + (mz - m) ** 2) for wc, mz, vz in mus) / wsum
    return q


def fam_G(x, sg):
    """three free Gaussians (offsets in units of sigma, log standard deviations, angle, log weight) around (z_c, 0)"""
    zc = x[0]; comps = []
    for k in range(3):
        mz, mp, l1, l2, an, lw = x[1 + 6 * k: 7 + 6 * k]; R = E.rot(an); s1, s2 = (sg * math.exp(min(max(v, -2.5), 3.2)) for v in (l1, l2))
        comps.append((math.exp(min(max(lw, -6), 6)), np.array([zc + mz * sg, mp * sg]), R @ np.diag([s1 * s1, s2 * s2]) @ R.T))
    return [(1.0, comps, 0.0, (sg / 1.6, sg / 1.6))]


def g_starts(name, sg, kind, nrand, keep, seed=7):
    """pre-screen: the best 'keep' of 'nrand' random parameter vectors of family G (zc at the top, near it, or anywhere in [0, pi])"""
    rng = np.random.default_rng(seed); case = CASES[name]; pot = case['pot'](); cand = []
    for i in range(nrand):
        zc = [0.0, rng.uniform(0, 0.3), rng.uniform(0, math.pi)][i % 3]
        x = [zc] + sum(([rng.normal() * 4, rng.normal() * 4, rng.uniform(-2, 2.5), rng.uniform(-2, 2.5), rng.uniform(0, math.pi), rng.normal()] for _ in range(3)), [])
        try:
            q = evaluate_clusters(fam_G(x, sg), sg, pot); v, _ = objective(kind, q, sg, case, pot)
        except (ValueError, np.linalg.LinAlgError, ZeroDivisionError): continue
        if np.isfinite(v): cand.append((v, x))
    cand.sort(key=lambda t: t[0]); return [c[1] for c in cand[:keep]], (cand[0][0] if cand else float('nan'))


BUILD = {'T': fam_T, 'P': fam_P, 'D': fam_D, 'G': fam_G}


def objective(kind, q, sg, case, pot):
    r = E.lemma4_lines(q, sg, pot, tW=TW, J0=case['J0'])
    if kind == 'lemma4': return -r['lemma4_first'], r
    if kind == 'rem': return -r['rem_over_Gamma'], r
    if kind == 'nolog': return -r['wrong_nolog'], r
    if kind == 'gap': return q['g'] / thm5_bound(case, sg), r
    raise KeyError(kind)


def run(fam, kind, name, sg, starts, maxfev, joint=False):
    case = CASES[name]; pot = case['pot'](); best = dict(f=math.inf); t0 = time.time(); nev = [0]
    build = (lambda x: fam_S(x, sg, joint)) if fam == 'S' else (lambda x: BUILD[fam](x, sg))

    def f(x):
        nev[0] += 1
        try:
            q = evaluate_clusters(build(x), sg, pot)
            if q['var_z'] > math.pi ** 2 or not all(np.isfinite([q['J'], q['Gamma'], q['g']])) or q['Gamma'] <= 0: return 1e3
            val, r = objective(kind, q, sg, case, pot)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError, OverflowError, ZeroDivisionError): return 1e3
        if val < best['f']: best.update(f=val, x=list(map(float, x)), q=q, r=r)
        return val
    for x0 in starts:
        minimize(f, np.array(x0, float), method='Nelder-Mead', options=dict(maxfev=maxfev, xatol=1e-4, fatol=1e-10, adaptive=True))
    if 'q' not in best: return dict(family=fam, objective=kind, potential=name, sigma=sg, failed=True)
    q, r = best['q'], best['r']
    out = dict(family=fam, objective=kind, potential=name, sigma=sg, evals=nev[0], seconds=time.time() - t0, x=best['x'], value=best['f'],
               J=q['J'], J_over_J0=q['J'] / case['J0'], Gamma=q['Gamma'], inside=bool(q['Gamma'] < 100 * pot.M4 * sg * sg), g=q['g'], g_over_bound=q['g'] / thm5_bound(case, sg),
               concl=q['sJg'] / ((1 - DELTA) * q['Gamma']), lines={k: float(v) for k, v in r.items()}, var_z=q['var_z'])
    print('%-2s %-7s %-9s sigma=%.1e  %4d evals %5.0f s | lemma4 %.3g  CS %.2f  L10 %.2f  R\' %.2f  |E2+R\'|/Gamma %.3g  J/J0 %.3g  %s  g/bound %.4g  sJg/((1-d)Gamma) %.5f'
          % (fam, kind, name, sg, nev[0], time.time() - t0, r['lemma4_first'], r['CS'], r['L10'], r['Rprime'], r['rem_over_Gamma'], out['J_over_J0'],
             'inside ' if out['inside'] else 'outside', out['g_over_bound'], out['concl']), flush=True)
    return out


def starts_for(fam, name, sg):
    zc_top = 0.0
    if fam == 'T':
        return [[math.log(3), math.log(0.3), math.log(5), math.log(8), 0.3, 0.6, math.log(6), -1.0, zc_top],
                [math.log(4), math.log(0.2), math.log(4), math.log(15), 1.2, -0.4, math.log(10), 0.0, 0.8]]
    if fam == 'P':
        return [[math.log(3), math.log(3), math.log(0.3), math.log(0.3), math.log(6), math.log(6), zc_top, 0.0],
                [math.log(6), math.log(2), math.log(2), math.log(0.2), math.log(4), math.log(8), 0.8, 0.3]]
    if fam == 'S':
        return [[math.log(3), math.log(0.3), math.log(5), math.log(10), 0.0, math.log(2), math.log(2), math.log(0.3), 0.0, 0.0],
                [math.log(5), math.log(0.5), math.log(3), math.log(20), -1.0, math.log(1), math.log(5), math.log(0.8), -1.0, 0.5]]
    if fam == 'Tin':                                                             # minimiser-like: a row along v of very thin teeth long along w
        return [[math.log(5), math.log(0.05), math.log(8), math.log(25), math.pi / 4, math.pi / 2, math.log(30), -2.0, zc] for zc in (0.0, 0.05, 0.3)]
    if fam == 'D':
        if name == 'pendulum' and sg < 1e-3:                                     # U2's optimal comb at 1e-4 (stage U4's start), lengths rescaled to sigma
            x = UB.u2_comb_x(1.3781787503556664, 0.02130488122420722 * (sg / 1e-4) ** 0.55, 6.156721969071009, 0.35197119715476904, sg)
        else:
            x = UB.u2_comb_x(1.31652031299209, 0.27816342446083614 * (sg / 1e-2) ** 0.55, 1.6917200330892208, 0.3272090406078295, sg)
        return [x[:5] + [3.0], [math.log(5.3), math.log(0.15)] + x[2:5] + [3.9]]
    raise KeyError(fam)


def gauss_power(name, sg):
    """power check: the search restricted to one aligned Gaussian (log variances along v, w) must come down to the closed-form floor"""
    case = CASES[name]; pot = case['pot'](); pot4 = UB.U.pendulum() if name == 'pendulum' else UB.U.flat(); best = [math.inf]

    def f(x):
        a, b = math.exp(x[0]) * sg * sg, math.exp(x[1]) * sg * sg
        try: q = E.evaluate([1.0], [[0.0, 0.0]], [T2 @ np.diag([a, b]) @ T2.T], sg, pot, h=(math.sqrt(a + sg * sg) / 4, math.sqrt(b + sg * sg) / 4))
        except ValueError: return 1e3
        best[0] = min(best[0], q['g']); return q['g']
    minimize(f, np.array([3.0, 6.0]), method='Nelder-Mead', options=dict(maxfev=200, xatol=1e-7, fatol=1e-14))
    floor, _ = UB.gauss_floor(pot4, sg)
    print('power check (%s, sigma=%.1e): one-Gaussian search from g = %.4f down to %.8f; closed-form Gaussian floor (Lemma G of U2) %.8f, rel. %.1e'
          % (name, sg, f(np.array([3.0, 6.0])), best[0], floor, best[0] / floor - 1), flush=True)
    return dict(potential=name, sigma=sg, found=best[0], floor=floor, rel=best[0] / floor - 1)


PLAN = {
    'pend0': [('T', 'rem', 'pendulum', 4.1e-5), ('T', 'gap', 'pendulum', 4.1e-5), ('T', 'lemma4', 'pendulum', 4.1e-5),
              ('S', 'rem', 'pendulum', 4.1e-5), ('P', 'rem', 'pendulum', 4.1e-5), ('P', 'gap', 'pendulum', 4.1e-5),
              ('D', 'rem', 'pendulum', 4.1e-5), ('D', 'gap', 'pendulum', 4.1e-5)],
    'pend2': [('T', 'lemma4', 'pendulum', 1e-2), ('T', 'rem', 'pendulum', 1e-2), ('S', 'rem', 'pendulum', 1e-2), ('P', 'lemma4', 'pendulum', 1e-2),
              ('P', 'rem', 'pendulum', 1e-2), ('D', 'rem', 'pendulum', 1e-2), ('T', 'nolog', 'pendulum', 1e-2)],
    'flat0': [('T', 'rem', 'flat', 7.9e-10), ('T', 'gap', 'flat', 7.9e-10), ('T', 'lemma4', 'flat', 7.9e-10), ('S', 'rem', 'flat', 7.9e-10),
              ('P', 'rem', 'flat', 7.9e-10), ('P', 'gap', 'flat', 7.9e-10)],
    'flat2': [('T', 'lemma4', 'flat', 1e-2), ('T', 'rem', 'flat', 1e-2), ('S', 'rem', 'flat', 1e-2), ('P', 'rem', 'flat', 1e-2)],
}
QPLAN = {'pend0': [('T', 'rem', 'pendulum', 4.1e-5), ('D', 'gap', 'pendulum', 4.1e-5)], 'pend2': [('T', 'rem', 'pendulum', 1e-2), ('T', 'nolog', 'pendulum', 1e-2)],
         'flat0': [('T', 'rem', 'flat', 7.9e-10)], 'flat2': [('P', 'rem', 'flat', 1e-2)], 'extra': [('G', 'lemma4', 'pendulum', 1e-2)]}
PLAN['extra'] = [('G', 'lemma4', 'pendulum', 1e-2), ('G', 'rem', 'pendulum', 4.1e-5), ('Tin', 'rem', 'pendulum', 4.1e-5), ('G', 'lemma4', 'flat', 1e-2),
                 ('G', 'rem', 'flat', 7.9e-10), ('G', 'nolog', 'pendulum', 1e-2), ('G', 'rem', 'pendulum', 1e-2)]


if __name__ == '__main__':
    t0 = time.time(); parts = PART or list(PLAN); res = {}
    for part in parts:
        rows = []
        for fam, kind, name, sg in (QPLAN if QUICK else PLAN)[part]:
            joint = (fam == 'S' and sg >= 1e-3)
            if fam == 'G':
                st, pre = g_starts(name, sg, kind, 40 if QUICK else 300, 1 if QUICK else 3); print('   (G: best of the random pre-screen %.4g)' % (-pre if kind != 'gap' else pre), flush=True)
                rows.append(run(fam, kind, name, sg, st, 25 if QUICK else 150))
            else:
                st = starts_for(fam, name, sg); fam_b = 'T' if fam == 'Tin' else fam
                r_ = run(fam_b, kind, name, sg, st[:1] if QUICK else st, 25 if QUICK else 110, joint=joint); r_['family'] = fam; rows.append(r_)
        if part == 'pend0': rows.append(dict(power_gauss=gauss_power('pendulum', 4.1e-5)))
        res[part] = rows
        json.dump(rows, open('out/u6_break_%s%s.json' % (part, '_quick' if QUICK else ''), 'w'), indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else (bool(o) if isinstance(o, np.bool_) else str(o)))
    print('U6 BREAK DONE (%.0f s)' % (time.time() - t0))
