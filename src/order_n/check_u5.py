"""Stage U5: the lines of the proofs of U5_theorems.tex on numbers, each with a deliberately wrong version that must fail (not a substitute for the proofs).

Evaluators: u4eval.py (stage U4's mixture evaluator, copied unchanged) for Gaussian mixtures, u5comb.py (this stage) for signed combs and line Gaussians.
Potentials: the flat-top pendulum (n = 4), the order-6 pendulum (n = 6), the pendulum (n = 2).
python3 check_u5.py [quick]      writes out/check_u5.json; ends with ALL U5 CHECKS PASS"""
import json, math, sys
import numpy as np
import u4eval as U
import u5comb as C

QUICK = len(sys.argv) > 1 and sys.argv[1] == 'quick'
S2 = math.sqrt(2.0); res = {}; ok_all = True
np.seterr(divide='ignore', invalid='ignore')


def rec(name, ok, **kw):
    global ok_all
    ok_all &= bool(ok); res[name] = dict(ok=bool(ok), **{k: float(v) for k, v in kw.items()})
    print(('PASS  ' if ok else 'FAIL  ') + name + '  ' + '  '.join(f'{k}={v:.4g}' for k, v in kw.items()), flush=True)


# terrain constants (float copies; the certified enclosures are in u5_constants.py) and parameters
FLAT = dict(pot=U.Pot([(1, 4 / 3), (2, -1 / 12)], name='flat-top pendulum'), n=4, C2=2.5216, G1=1.3732, c1=1.0, phi_max=8 / 3, M4=8 / 3, G3=1.7338, K=4000.0, J0=1.01e-5, s0=7.9e-10, comb=C.flat())
ORD6 = dict(pot=U.Pot([(1, 1.5), (2, -0.15), (3, 1 / 90)], name='order-6 pendulum'), n=6, C2=2.9811, G1=1.5873, c1=1.0, phi_max=3.2, M4=4.8, G3=2.4883, K=4000.0, J0=1.32e-6, s0=1.3e-15, comb=C.order6())
PEND = dict(pot=U.pendulum(), n=2, C2=2.0, G1=1.0, c1=1.0, phi_max=2.0, M4=1.0, G3=1.0, K=400.0, J0=1.10e-4, s0=4.1e-5, comb=C.pendulum())
TAU, TW, DL, L2 = 0.1, 1 / 13, 0.25, math.pi ** 2


def consts(T):
    n = T['n']; nu = 2 - T['phi_max'] / 2; e3 = max(2.0, T['phi_max'] / nu); K = T['K']; lam = 0.5 * (1 - (nu * K) ** -0.5) ** 2 - T['c1'] * e3 / K
    if n == 2:
        Pn = T['C2'] ** 2 / (2 * T['C2'] * nu - T['G1'] ** 2); cn = lam / ((1 + 1 / (nu * K)) * math.sqrt(8 * Pn))
    else:
        qn = n / (n + 2) * (2 / (n + 2)) ** (2 / n); Pn = 2 ** (2 / n) * qn * T['C2'] / nu + T['G1'] ** 2 / (nu ** 2 * K ** (1 - 2 / n)); cn = (lam ** 2 / (8 * Pn)) ** (n / (n + 2)) / (1 + 1 / (nu * K))
    return dict(nu=nu, e3=e3, cn=cn, pw=(n - 2) / (n + 2), ex=n / (n + 2))


def Lam(sg, var): return (2 * math.log(1 / sg) + math.log(2 * (var + sg * sg)) + math.log(1 / TAU)) / (1 - TAU)
def hW(x): return x * (math.log(1 / (TW * x)) / (1 - TW) + 1)


def states(rng, sigma, n_each):
    out = []
    for centre in ((0.0, 0.0), (0.7, 0.1), (1.7, -0.2), (math.pi, 0.0)):
        for _ in range(n_each): out.append(U.random_state(rng, sigma, center=centre))
    out.append(U.State([(1.0, np.zeros(2), U.cov_vw(1e-3 * sigma ** 2, 30 * sigma ** 2))]))
    out.append(U.State([(1.0, np.array([math.pi, 0.0]), np.diag([(2 * sigma) ** 2, (0.05 * sigma) ** 2]))]))
    for dz, dp in ((2.5, 0.0), (1.5, 1.5), (1.0, -2.0)):
        out.append(U.State([(0.75, np.array([math.pi / 2, 0.0]), np.diag([(0.3 * sigma) ** 2, (1.5 * sigma) ** 2])), (0.25, np.array([math.pi / 2 + dz * sigma, dp * sigma]), np.diag([(0.3 * sigma) ** 2, (1.5 * sigma) ** 2]))]))
    sk = [(0.835, (1.4942, 0.1348), ((0.154, -0.137), (-0.137, 1.724))), (0.522, (1.5567, 0.0073), ((0.248, -0.061), (-0.061, 0.957))), (0.636, (1.4074, -0.059), ((5.824, -0.071), (-0.071, 5.017)))]
    out.append(U.State([(w, np.array(m), np.array(Cm) * sigma ** 2) for w, m, Cm in sk]))
    return out


def broad_states(rng, K=None):
    """smooth states much wider than the eye (sizes 0.25 - 1.3, anywhere on the terrain; Var X_z <= pi^2): the small-information regime"""
    K = K or int(rng.integers(1, 4)); comps = []
    for _ in range(K):
        s1, s2 = 10 ** rng.uniform(math.log10(0.25), math.log10(1.3), 2); R = U.rot(rng.uniform(0, math.pi))
        comps.append((float(rng.uniform(0.2, 1.0)), np.array([rng.uniform(-1.2, 1.2), rng.uniform(-0.5, 0.5)]), R @ np.diag([s1 * s1, s2 * s2]) @ R.T))
    return U.State(comps)


rng = np.random.default_rng(20261213); sigma = 0.05; n_each = 1 if QUICK else 4

# ================================================================== 0. the parts taken from U3 use neither n nor a weight: Theorems A (outside), B (small information), Lemma 10 of L, on flat tops
for T in (FLAT, ORD6):
    k = consts(T); pot = T['pot']; a = dict(UR=0.0, T7=0.0, L10=0.0, L10nolog=0.0, LR=0.0, E3=0.0, main=np.inf, n=0)
    for st in states(rng, sigma, n_each):
        ev = U.Eval(st, sigma, pot, h=(sigma / 8, sigma / 8)); q = ev.quantities(); a['n'] += 1
        rem = abs(q['sJg'] - q['Gamma']); Rb = math.sqrt(15) / 6 * T['M4'] * sigma ** 2 * math.sqrt(q['Jp'])
        a['UR'] = max(a['UR'], rem / (sigma * math.sqrt(k['e3'] * T['M4'] * q['Gamma']) + Rb))
        alpha = 1 / (2 * (q['var_z'] + sigma ** 2)); Xi = math.sqrt(q['Xi2'])
        a['T7'] = max(a['T7'], rem / (DL * q['N0'] + (q['Xi2'] * T['M4'] / (4 * DL * alpha) + Xi * T['G3'] / (2 * math.sqrt(alpha)) + math.sqrt(15) / 6 * T['M4'] * math.sqrt(q['J']) / alpha) * q['A']))
        a['L10'] = max(a['L10'], q['Xi2'] / hW(q['Iz'])); a['L10nolog'] = max(a['L10nolog'], q['Xi2'] / q['Iz'])
        a['LR'] = max(a['LR'], abs(q['E2']) / (sigma * math.sqrt(T['M4'] * k['e3'] * q['Gamma'] * hW(q['Iz']) / 2)))            # Lemma 4 of U5
        a['E3'] = max(a['E3'], q['Ephi_p'] / (k['e3'] * q['Gamma']))
        L = Lam(sigma, q['var_z'])
        if L >= 1: a['main'] = min(a['main'], q['Gamma'] / (sigma * q['J']) * L ** k['ex'] / (k['cn'] * sigma ** k['pw']))
    rec('%s: Theorem A (outside line), Theorem B (line before J <= J0), Lemma 10 of L, Lemma 4 (|E2| <= sigma sqrt(M4 e3 Gamma h_W(I_z)/2)), (E3), main term;  wrong: Xi^2 <= I_z fails (%d states)' % (pot.name, a['n']),
        max(a['UR'], a['T7'], a['L10'], a['LR'], a['E3']) <= 1 and a['main'] >= 1 and a['L10nolog'] > 1, outside=a['UR'], small_info=a['T7'], L10=a['L10'], lemma3=a['LR'], E3=a['E3'], main_min=a['main'], wrong_L10_without_log=a['L10nolog'])

# ================================================================== 1. (I2) Theorem B itself: states with J <= J0 have sigma J g >= (1 - delta) Gamma
for T in (FLAT, ORD6, PEND):
    worst = 0.0; cnt = 0; Jmaxseen = 0.0
    for sg in (1e-3, 1e-4):
        for _ in range(3 if QUICK else 10):
            st = broad_states(rng); smin = math.sqrt(min(np.linalg.eigvalsh(Cm)[0] for Cm in st.C))
            ev = U.Eval(st, sg, T['pot'], h=(smin / 8, smin / 8), span=7.5); q = ev.quantities()
            if q['J'] <= T['J0'] and q['var_z'] <= L2:
                cnt += 1; worst = max(worst, abs(q['sJg'] - q['Gamma']) / q['Gamma']); Jmaxseen = max(Jmaxseen, q['J'])
    rec('%s: Theorem B on %d broad states with J <= J0 = %.2g:  |sigma J g - Gamma| <= delta Gamma' % (T['pot'].name, cnt, T['J0']), cnt >= 3 and worst <= DL, worst_relative_remainder=worst, delta=DL, largest_J=Jmaxseen)

# ================================================================== 2. the all-state statement at sigma0 (route B):  |sigma J g - Gamma| <= delta Gamma  for every state
#   pendulum at sigma0 = 4.1e-5: mixtures of every size (u4eval), combs and line Gaussians (u5comb).  Flat top at sigma0 = 7.9e-10: combs and line Gaussians near the top
#   (u5comb: no cancellation), mixtures on the slope and at the well (u4eval).  The same states at sigma = 1e-2 show how much room there is.
def comb_family(T, sg, rng, nrand):
    """signed combs around the optimal shapes: scaled with sigma like the optima of stage U2 (flat top) or U4 (pendulum), randomly perturbed"""
    n = T['n']; out = []
    base_Lw = (sg ** (2 / (n + 2))) * (2.5 if n == 2 else 1.6) / sg                             # window along w in units of sigma (b_sigma^(1/2)-scale)
    for _ in range(nrand):
        Lw = base_Lw * 10 ** rng.uniform(-0.6, 0.6); r = rng.uniform(0.05, 0.95); Lv = Lw * r * 10 ** rng.uniform(-1.5, -0.2)
        out.append([math.log(rng.uniform(3.0, 8.0)), math.log(10 ** rng.uniform(-1.5, 0.2)), math.log(max(Lv, 2.0)), math.log(r / (1 - r)), math.log(Lw), rng.uniform(-2, 6)])
    return out


for T, sgs in ((PEND, (4.1e-5, 1e-2)), (FLAT, (7.9e-10, 1e-2))):
    k = consts(T)
    for sg in sgs:
        worst = 0.0; worst_bound = 0.0; cnt = 0; lr = 0.0
        m = lambda L: k['cn'] * sg ** k['pw'] / L ** k['ex']
        for x in comb_family(T, sg, rng, 12 if QUICK else 60):
            try: q = C.comb_eval(x, sg, T['comb'])
            except ValueError: continue
            if abs(q['mass_ratio'] - 1) > 1e-6 or q['var_z'] > L2: continue
            cnt += 1; rel = abs(q['sJg'] - q['Gamma']) / q['Gamma']; worst = max(worst, rel)
            # the bound of Lemma 4 with I_z <= J:  sigma sqrt(M4 e3 Gamma h_W(J)/2) + (sqrt15/6) M4 sigma^2 sqrt(Jp)
            lr = max(lr, abs(q['sJg'] - q['Gamma']) / (sg * math.sqrt(T['M4'] * k['e3'] * q['Gamma'] * hW(min(q['J'], 2.0)) / 2) + math.sqrt(15) / 6 * T['M4'] * sg ** 2 * math.sqrt(q['Jp'])))
        for tvv, Lww in ((0.02, 3.0), (0.5, 30.0), (3.0, 300.0), (30.0, 3000.0), (0.1, 3e4), (1.0, 1e3)):                       # line / blob Gaussians at the top
            q = C.comb_eval([math.log(40.0), math.log(tvv), math.log(tvv), 30.0, math.log(Lww), 30.0], sg, T['comb'])
            if q['var_z'] <= L2: cnt += 1; worst = max(worst, abs(q['sJg'] - q['Gamma']) / q['Gamma'])
        pots_ok = [(c0, 1) for c0 in ((0.7, 0.1), (1.7, -0.2), (math.pi, 0.0))] + ([((0.0, 0.0), 1)] if T is PEND else [])
        for centre, _ in pots_ok:
            for _ in range(2 if QUICK else 6):
                st = U.random_state(rng, sg, center=centre); q = U.Eval(st, sg, T['pot'], h=(sg / 8, sg / 8)).quantities(); cnt += 1; worst = max(worst, abs(q['sJg'] - q['Gamma']) / q['Gamma'])
        claimed = sg <= T['s0'] * 1.0001
        rec('%s at sigma = %.1e%s: largest |sigma J g - Gamma|/Gamma over %d states (combs, Gaussians, mixtures)' % (T['pot'].name, sg, ' = sigma0 (claimed: <= delta)' if claimed else ' (no claim; for comparison)', cnt),
            (worst <= DL or not claimed) and lr <= 1, worst_relative_remainder=worst, delta=DL, lemma3_ratio_on_combs=lr)

# ================================================================== 3. the weights chi_n(t) = t (1 - t^n)^2 (Corollary 8) and the weight of U3 (n = 2) on a flat top
chi = lambda t, n: np.where(np.abs(t) <= 1, t * (1 - np.abs(t) ** n) ** 2, 0.0); dchi = lambda t, n: np.where(np.abs(t) <= 1, (1 - np.abs(t) ** n) * (1 - (2 * n + 1) * np.abs(t) ** n), 0.0)
wrap = lambda z: (z + math.pi) % (2 * math.pi) - math.pi
zg = np.linspace(-math.pi, math.pi, 2000001)[1:-1]; zg = zg[np.abs(zg) > 1e-4]
phf = C.flat().phi(zg); ph6 = C.order6().phi(zg)
c4 = dict(C2=float((chi(zg, 4) ** 2 / np.sqrt(phf)).max()), c1=float(((1 - dchi(zg, 4)) / phf).max()), G1=float(np.abs(chi(zg, 4)).max()))
c6 = dict(C2=float((chi(zg, 6) ** 2 / ph6 ** (1 / 3)).max()), c1=float(((1 - dchi(zg, 6)) / ph6).max()), G1=float(np.abs(chi(zg, 6)).max()))
wrong = float(((1 - dchi(zg, 2)) / phf).max())                                                # chi_2 on a flat top: 1 - psi' ~ 6 z^2 against phi ~ z^4/6: no c1
rec('weights chi_n (r = 1):  flat top, chi_4: psi^2 <= 2.4506 phi^(1/2), 1 - psi\' <= 71.14 phi, |psi| <= 0.4562;  order 6, chi_6: finite constants;  wrong: chi_2 on the flat top has no c1',
    c4['C2'] <= 2.4506 and c4['c1'] <= 71.14 and c4['G1'] <= 0.4562 and c6['c1'] < 1e4 and wrong > 1e6, C2_flat=c4['C2'], c1_flat=c4['c1'], G1_flat=c4['G1'], limit_C2_flat=math.sqrt(6.0),
    C2_ord6=c6['C2'], c1_ord6=c6['c1'], G1_ord6=c6['G1'], limit_C2_ord6=20 ** (1 / 3), chi2_on_flat_top_sup=wrong)
# main term and core identity with the localised weight chi_4 on the flat top (c_4 = 0.06024, K = 40000, c1 = 71.14)
Tl = dict(FLAT, C2=2.4506, G1=0.4562, c1=71.14, K=40000.0); kl = consts(Tl); did = 0.0; mainl = np.inf; e1 = 0.0; oth = np.inf
for st in states(rng, sigma, n_each):
    ev = U.Eval(st, sigma, FLAT['pot'], h=(sigma / 8, sigma / 8)); q = ev.quantities(); wq = ev.weighted(lambda z: chi(wrap(z), 4), lambda z: dchi(wrap(z), 4))
    did = max(did, abs(wq['lhs'] - wq['rhs']) / (sigma * q['Jp'])); L = Lam(sigma, q['var_z'])
    e1 = max(e1, wq['S'] / (Tl['C2'] * math.sqrt(2 * q['N0'] * q['B']) + Tl['G1'] ** 2 * q['A']))                               # (E1_n): Hoelder
    oth = min(oth, (wq['Edps'] + Tl['c1'] * kl['e3'] * q['Gamma']) / (0.5 * (math.sqrt(q['B']) - math.sqrt(q['A'])) ** 2 + 1e-300))   # E[psi' st_p^2] >= (sqrtB - sqrtA)^2/2 - c1 e3 Gamma
    mainl = min(mainl, q['Gamma'] / (sigma * q['J']) * L ** kl['ex'] / (kl['cn'] * sigma ** kl['pw']))
rec('flat top with the localised weight chi_4: core identity (chi_4 is only C^1: the kink of psi\'\' at |z| = 1 limits the quadrature; the defect falls with the grid step), (E1_4), the other side, main term with c_4 = %.5f' % kl['cn'], did < 5e-4 and e1 <= 1 and oth >= 1 and mainl >= 1, identity_defect=did, E1=e1, other_side_min=oth, main_min=mainl)

# ================================================================== 4. the asymptotic constant of Corollary 8
def asym(nu, ctop, n):
    qn = n / (n + 2) * (2 / (n + 2)) ** (2 / n); return (nu / (64 * qn)) ** (n / (n + 2)) * (ctop / (2 * math.factorial(n))) ** (2 / (n + 2))
a2 = asym(1.0, 1.0, 2); a2b = asym(0.75, 0.25, 2); a4 = asym(2 / 3, 4.0, 4); a4s = asym(2 / 3, 8.0, 4) / a4
rec('Corollary 8:  n = 2 gives sqrt(nu c4)/8;  n = 4 is proportional to c6^(1/3) (as the upper bound (3/4) c6^(1/3) of Theorem U-A)', abs(a2 - 1 / 8) < 1e-14 and abs(a2b - math.sqrt(0.75 * 0.25) / 8) < 1e-14 and abs(a4s - 2 ** (1 / 3)) < 1e-14,
    n2=a2, n4_flat_top_pendulum=a4, upper_constant_n4=0.75 * 4 ** (1 / 3), ratio_upper_over_lower_n4=0.75 * 4 ** (1 / 3) / a4, n6_order6_pendulum=asym(0.4, 36.0, 6))

# ================================================================== 5. the upper side (Theorem U-A of U2) for n = 4 and n = 6: the line Gaussian with b = (8 sigma^2/(n beta))^(2/(n+2))
up = 0.0; upev = 0.0
for pot, n, ctop in ((C.flat(), 4, 4.0), (C.order6(), 6, 36.0)):
    beta = ctop * float(np.prod(np.arange(n - 1, 0, -2))) / (math.factorial(n) * 2 ** (n / 2)); Cn = 2 * (1 + 2 / n) * (n * beta / 8) ** (2 / (n + 2))
    for sg in (1e-1, 1e-2, 1e-3, 1e-5, 1e-8):
        b = (8 * sg * sg / (n * beta)) ** (2 / (n + 2)); g = C.gauss_gap(pot, sg, 0.0, b); up = max(up, g / (Cn * sg ** ((n - 2) / (n + 2))))
        if sg <= 1e-2:
            q = C.comb_eval([math.log(40.0), math.log(0.011), math.log(0.011), 30.0, math.log(math.sqrt(b) / sg), 30.0], sg, pot); upev = max(upev, abs(q['g'] / C.gauss_gap(pot, sg, (0.011 * sg) ** 2 / 2, b) - 1))
rec('upper side:  g(line Gaussian) <= C_n sigma^((n-2)/(n+2)) for the flat-top (C_4 = 1.1906) and the order-6 pendulum (C_6 = 1.3732), all sigma;  evaluator = closed form', up <= 1 and upev < 1e-8, max_ratio=up, evaluator_rel_dev=upev)

# ================================================================== 6. the strong Glaeser inequality of a flat top (item 5 of the instruction)
V3 = (16 / 3) * np.sin(zg / 2) ** 3 * np.cos(zg / 2); r = V3 ** 2 / phf ** 1.5; rg = V3 ** 2 / (2 * (8 / 3) * phf)
rec('strong Glaeser on the flat top:  V\'\'\'^2 <= (16/sqrt6) phi^(3/2)  (sup attained at the top);  the general one V\'\'\'^2 <= 2 M4 phi has ratio <= 1;  C3 phi_max^(1/2) > 2 M4, so no gain in Theorem A as it stands',
    r.max() <= 16 / math.sqrt(6) * (1 + 1e-9) and rg.max() <= 1 + 1e-9 and (16 / math.sqrt(6)) * math.sqrt(8 / 3) > 2 * 8 / 3, sup_ratio=float(r.max()), C3=16 / math.sqrt(6), general_glaeser_ratio=float(rg.max()),
    C3_sqrt_phimax=(16 / math.sqrt(6)) * math.sqrt(8 / 3), two_M4=16 / 3)

json.dump(res, open('out/check_u5%s.json' % ('_quick' if QUICK else ''), 'w'), indent=1)
print('ALL U5 CHECKS PASS' if ok_all else 'SOME U5 CHECKS FAILED')
sys.exit(0 if ok_all else 1)
