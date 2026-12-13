"""Stage U3: every line of the proofs for class (F2), put on numbers (not a substitute for the proofs), with deliberately wrong versions.

States: random Gaussian mixtures (1-3 components, sizes 0.3-6 sigma, centred at the top, on the slope and at the well), thin/skewed states, and
two-scale comb windows (u2comb.py).  Potentials: the family V_b (u3pots.py), the pendulum, cos(2z)/4, the flat-top pendulum.
python3 check_u3.py [quick]      writes out/check_u3.json; ends with ALL U3 CHECKS PASS"""
import json, math, sys
import numpy as np
import u2core as C
import u2comb as B
import u3pots as P3
from u3pots import consts

QUICK = len(sys.argv) > 1 and sys.argv[1] == 'quick'
S2 = math.sqrt(2.0); res = {}; ok_all = True


def rec(name, ok, **kw):
    global ok_all
    ok_all &= bool(ok); res[name] = dict(ok=bool(ok), **{k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in kw.items()})
    print(('PASS  ' if ok else 'FAIL  ') + name + '  ' + '  '.join(f'{k}={v:.4g}' if isinstance(v, (int, float, np.floating)) else f'{k}={v}' for k, v in kw.items()), flush=True)


def quantities(F, pot, psi=None, dpsi=None):
    """all the quantities of the proofs for one state (Field F) and one weight psi (default: -V')"""
    y = F.Y; z = y[:, 0]; sg = F.sigma; ph = pot.phi(z); stp = F.st[:, 1]; stz = F.st[:, 0]; stv, stw = F.stv, F.stw
    ps = -pot.V1(z) if psi is None else psi(z); dps = (1 - ph) if dpsi is None else dpsi(z)
    Dp = F.W[:, 1, 1] - 0.5 * stp ** 2; Wzz = F.W[:, 0, 0]; g = F.gap(pot)
    q = dict(A=F.A, B=F.B, J=F.J, Gamma=g['Gamma'], sJg=g['g'] * sg * F.J, rem=g['rem'], E2=g['E2'], g=g['g'],
             N0=0.5 * F.E(ph * stv ** 2), A0=F.E(stw ** 2 * (1 - ph / 4)), Jp=F.E(stp ** 2), Iz=F.E(stz ** 2), Ephi_p=F.E(ph * stp ** 2),
             S=F.E(ps ** 2 * stp ** 2), m=F.E(ps ** 2), lhs_id=sg * F.E(dps * stp ** 2), rhs_id=2 * S2 * F.E(ps * Dp * stw), ED2=F.E(ps ** 2 * Dp ** 2),
             Xi2=F.E(Wzz ** 2), EV3=F.E(pot.V3(z) ** 2 * stp ** 2), Edps=F.E(dps * stp ** 2))
    return q


def var_z(state):
    tot = sum(w for (w, _, _) in state); mz = sum(w * mu[0] for (w, mu, _) in state) / tot
    return sum(w * (Cm[0, 0] + (mu[0] - mz) ** 2) for (w, mu, Cm) in state) / tot


def states(rng, sigma, n_each):
    out = []
    for centre in ((0.0, 0.0), (0.6, 0.1), (1.6, -0.2), (math.pi, 0.0)):
        for _ in range(n_each): out.append(C.random_state(rng, sigma, hi=0.5, center=centre))
    # thin lines along w through the top (the Gaussian of Theorem U-A), thin lines along z at the well (score along p only), skewed pairs on the slope
    for b in (1.0, 30.0, 300.0): out.append([(1.0, np.zeros(2), C.C_vw(1e-3 * sigma ** 2, b * sigma ** 2))])
    out.append([(1.0, np.array([math.pi, 0.0]), np.diag([(2 * sigma) ** 2, (0.03 * sigma) ** 2]))])
    out.append([(0.7, np.array([1.5, 0.0]), np.diag([(0.3 * sigma) ** 2, (2 * sigma) ** 2])), (0.3, np.array([1.5 + 2.5 * sigma, 0.0]), np.diag([(0.3 * sigma) ** 2, (2 * sigma) ** 2]))])
    return out


# ================================================================== 1. pointwise facts about the terrain
pots = [('pendulum', C.pendulum(), P3.terrain(P3.family(0.0))), ('cos(2z)/4', C.cosk(2), P3.terrain(P3.family(0.25)))]
for b in ((1 / 12, -1 / 16) if QUICK else (1 / 12, -1 / 24, -1 / 16, -3 / 40)): pots.append((f'V_b b={b:.4f}', P3.family(b), P3.terrain(P3.family(b))))
zg = np.linspace(-math.pi, math.pi, 200001)[1:-1]; zg = zg[(np.abs(zg) > 1e-5) & (np.abs(np.abs(zg) - math.pi / 2) > -1)]
gl = []; c2r = []; gl_wrong = []
for name, pot, T in pots:
    ph = pot.phi(zg); okp = ph > 1e-9; gl.append(float((pot.V3(zg)[okp] ** 2 / (2 * T['M4'] * ph[okp])).max())); gl_wrong.append(float((pot.V3(zg)[okp] ** 2 / (T['M4'] * ph[okp])).max()))
    c2r.append(T['C2'] * T['c4'] / 2)
rec('Glaeser  V\'\'\'^2 <= 2 M4 phi (pointwise, %d potentials);  wrong version V\'\'\'^2 <= M4 phi fails' % len(pots), max(gl) <= 1 + 1e-6 and max(gl_wrong) > 1.2, max_ratio=max(gl), wrong_version_max_ratio=max(gl_wrong))
rec('terrain: C2 = sup V\'^2/phi equals 2/c4 for the family (attained at the top)', max(abs(x - 1) for x in c2r) < 2e-3, max_C2_c4_over_2=max(c2r), min_C2_c4_over_2=min(c2r))
# the localised weight of the pendulum: psi_r(z) = r chi(z/r), chi(t) = t(1-t^2)^2 on |t| <= 1 (r = 1): psi^2 <= 2 phi, 1 - psi' <= c1 phi, c1 = 12/(1 - 1/12)
chi = lambda t: np.where(np.abs(t) <= 1, t * (1 - t * t) ** 2, 0.0); dchi = lambda t: np.where(np.abs(t) <= 1, (1 - t * t) * (1 - 5 * t * t), 0.0)
wrap = lambda z: (z + math.pi) % (2 * math.pi) - math.pi
psi_loc = lambda z: chi(wrap(z)); dpsi_loc = lambda z: dchi(wrap(z)); php = 2 * np.sin(zg / 2) ** 2; c1loc = 12 / (1 - 1 / 12)
rec('localised weight of the pendulum (r = 1): psi^2 <= 2 phi, 1 - psi\' <= c1 phi (c1 = 13.09), |psi| <= 0.2863', (psi_loc(zg) ** 2 / php).max() <= 2 + 1e-9 and ((1 - dpsi_loc(zg)) / php).max() <= c1loc and np.abs(psi_loc(zg)).max() <= 0.2863,
    max_psi2_over_phi=float((psi_loc(zg) ** 2 / php).max()), max_1_minus_dpsi_over_phi=float(((1 - dpsi_loc(zg)) / php).max()), max_abs_psi=float(np.abs(psi_loc(zg)).max()))
# the flat-top pendulum: V'^2 <= C2 phi^(1/2), C2 = (1000/243) sqrt(3/8) = 2.5200 (attained at cos z = 2/3)
fl = C.flat_pendulum(); r4 = fl.V1(zg) ** 2 / np.sqrt(fl.phi(zg)); C2flat = (1000 / 243) * math.sqrt(3 / 8)
rec('flat-top pendulum: V\'^2 <= C2 phi^(1/2) with C2 = (1000/243) sqrt(3/8)', r4.max() <= C2flat * (1 + 1e-9) and r4.max() > C2flat * (1 - 1e-6), max_ratio=float(r4.max()), C2=C2flat, G1=float(np.abs(fl.V1(zg)).max()))

# ================================================================== 2. the proofs, line by line, on mixtures
rng = np.random.default_rng(20261211); sigma = 0.05; n_each = 2 if QUICK else 6; tauC = 0.1
agg = {k: 0.0 for k in ('identity', 'core', 'E1', 'E2prod', 'E3', 'Gam', 'UR', 'W', 'E2small', 'core_nolog', 'E3half', 'id_wrong')}; agg['E4'] = float('inf'); agg['main'] = float('inf'); agg['main_wrongx40'] = float('inf')
nstates = 0
for name, pot, T in pots:
    k = consts(T)
    for st in states(rng, sigma, n_each):
        F = C.Field(st, sigma); q = quantities(F, pot); nstates += 1
        agg['identity'] = max(agg['identity'], abs(q['lhs_id'] - q['rhs_id']) / max(abs(q['lhs_id']), abs(q['rhs_id']), 1e-300))
        agg['id_wrong'] = max(agg['id_wrong'], abs(q['lhs_id'] - q['rhs_id'] * 2 / (2 * S2)) / max(abs(q['lhs_id']), 1e-300))
        agg['core'] = max(agg['core'], q['ED2'] / (q['S'] / (1 - tauC) * math.log(q['m'] / (tauC * q['S']))))
        agg['core_nolog'] = max(agg['core_nolog'], q['ED2'] / q['S'])
        Sst = 2 * k['C2'] * q['N0'] + k['G1'] ** 2 * q['A']
        agg['E1'] = max(agg['E1'], q['S'] / Sst); agg['E2prod'] = max(agg['E2prod'], q['A'] * Sst / (k['P2'] * q['Gamma'] ** 2))
        agg['E3'] = max(agg['E3'], q['Ephi_p'] / (k['e3'] * q['Gamma'])); agg['E3half'] = max(agg['E3half'], q['Ephi_p'] / (0.5 * k['e3'] * q['Gamma']))
        agg['E4'] = min(agg['E4'], q['Jp'] / max(0.5 * (math.sqrt(q['B']) - math.sqrt(q['A'])) ** 2, 1e-300))
        agg['Gam'] = max(agg['Gam'], (k['nu'] * q['A'] + q['N0']) / q['Gamma'])
        agg['UR'] = max(agg['UR'], abs(q['rem']) / (sigma * math.sqrt(k['e3'] * k['M4'] * q['Gamma']) + math.sqrt(15) / 6 * k['M4'] * sigma ** 2 * math.sqrt(q['Jp'])))
        agg['W'] = max(agg['W'], q['Xi2'] / (q['Iz'] * (math.log(1 / (tauC * q['Iz'])) / (1 - tauC) + 1)))
        agg['E2small'] = max(agg['E2small'], abs(q['E2']) / (0.5 * sigma * (2 * math.sqrt(k['M4'] * q['N0']) + k['G3'] * math.sqrt(q['A'])) * math.sqrt(q['Xi2'])))
        L2 = var_z(st); Lam = (2 * math.log(1 / sigma) + math.log(2 * (L2 + sigma ** 2)) + math.log(1 / tauC)) / (1 - tauC)
        bound = min(k['cX'] / math.sqrt(max(Lam, 1e-9)) if Lam > 0 else float('inf'), 1 / ((k['K'] + 1 / k['nu']) * sigma), k['G1'] ** 2 / (2 * math.e * tauC * k['s_hi'] * sigma))
        agg['main'] = min(agg['main'], q['Gamma'] / (sigma * q['J']) / bound)
rec('core identity  sigma E[psi\' st_p^2] = 2 sqrt2 E[psi D_p st_w]  (psi = -V\'; %d states x potentials); wrong constant 2 instead of 2 sqrt2' % nstates, agg['identity'] < 1e-7 and agg['id_wrong'] > 0.2, max_rel_defect=agg['identity'], wrong_constant_defect=agg['id_wrong'])
# a row of small blobs along p with spacing 3 sigma on the slope (a comb on the lines z = const): the version without the logarithm fails there
row = [(1.0, np.array([1.0, 3 * sigma * j]), (0.3 * sigma) ** 2 * np.eye(2)) for j in range(-7, 8)]; Fr_ = C.Field(row, sigma); qr = quantities(Fr_, C.pendulum())
row_ratio = qr['ED2'] / (qr['S'] / (1 - tauC) * math.log(qr['m'] / (tauC * qr['S']))); row_nolog = qr['ED2'] / qr['S']
rec('core inequality on the lines  E[psi^2 D_p^2] <= S/(1-tau) ln(m/(tau S));  wrong version without the logarithm fails on a comb along p', max(agg['core'], row_ratio) <= 1 and row_nolog > 1.2,
    max_ratio=max(agg['core'], row_ratio), ratio_on_the_p_comb=row_ratio, without_the_logarithm_on_mixtures=agg['core_nolog'], without_the_logarithm_on_the_p_comb=row_nolog)
rec('bookkeeping (E1) S_psi <= 2 C2 N0 + G1^2 A,  (E2) A S* <= P2 Gamma^2,  (E3) E[phi st_p^2] <= e3 Gamma,  Gamma >= nu A + N0,  (E4) E[st_p^2] >= (sqrtB - sqrtA)^2/2',
    max(agg['E1'], agg['E2prod'], agg['E3'], agg['Gam']) <= 1 + 1e-9 and agg['E4'] >= 1 - 1e-9, E1=agg['E1'], E2=agg['E2prod'], E3=agg['E3'], Gamma_lower=agg['Gam'], E4_min_ratio=agg['E4'])
rec('wrong version of (E3) with e3/2 fails (thin line along z at the well)', agg['E3half'] > 1.2, max_ratio=agg['E3half'])
rec('Theorem U-R  |remainder| <= sigma sqrt(e3 M4 Gamma) + (sqrt15/6) M4 sigma^2 sqrt(Jp)', agg['UR'] <= 1, max_ratio=agg['UR'])
rec('Lemma 10 of paper L (W_zz) and the bound on E2 used inside:  |E2| <= (sigma/2)(2 sqrt(M4 N0) + G3 sqrtA) Xi', agg['W'] <= 1 and agg['E2small'] <= 1, W_max_ratio=agg['W'], E2_max_ratio=agg['E2small'])
rec('main term  Gamma/(sigma J) >= min{c_X/sqrt(Lambda), 1/((K+1/nu) sigma), G1^2/(2 e tau s_hi sigma)}  (L^2 = Var X_z of the state)', agg['main'] >= 1, min_ratio=agg['main'])

# the localised weight in the core identity and the bookkeeping (pendulum)
pen = C.pendulum(); kl = consts(dict(C2=2.0, G1=0.2863, c1=c1loc, phi_max=2.0, M4=1.0, G3=1.0), K=20000.0); d_id = 0.0; e1 = 0.0; oth = float('inf'); mainl = float('inf')
for st in states(rng, sigma, n_each):
    F = C.Field(st, sigma); q = quantities(F, pen, psi_loc, dpsi_loc)
    d_id = max(d_id, abs(q['lhs_id'] - q['rhs_id']) / (sigma * q['Jp'])); e1 = max(e1, q['S'] / (4 * q['N0'] + 0.2863 ** 2 * q['A']))
    # (the identity defect is taken relative to sigma E[st_p^2]: psi vanishes away from the tops)
    oth = min(oth, (q['Edps'] + c1loc * 2 * q['Gamma']) / max(0.5 * (math.sqrt(q['B']) - math.sqrt(q['A'])) ** 2, 1e-300))        # E[psi' st_p^2] >= (sqrtB-sqrtA)^2/2 - c1 e3 Gamma
    L2 = var_z(st); Lam = (2 * math.log(1 / sigma) + math.log(2 * (L2 + sigma ** 2)) + math.log(10)) / 0.9
    mainl = min(mainl, q['Gamma'] / (sigma * q['J']) / min(kl['cX'] / math.sqrt(Lam) if Lam > 0 else 1e9, 1 / ((kl['K'] + 1) * sigma), 0.2863 ** 2 / (2 * math.e * 0.1 * kl['s_hi'] * sigma)))
rec('localised weight (pendulum; psi is only C^1, so the quadrature of the identity is less accurate): core identity, (E1), the other side, and the main term with c_X = %.4f' % kl['cX'], d_id < 1e-4 and e1 <= 1 and oth >= 1 and mainl >= 1, identity_defect=d_id, E1=e1, other_side_min_ratio=oth, main_min_ratio=mainl)

# ================================================================== 3. n = 4 (flat-top pendulum): Hoelder bookkeeping and the main term
G1f = float(np.abs(fl.V1(zg)).max()); nu4 = 2 - (8 / 3) / 2; e34 = (8 / 3) / nu4; K4 = 4000.0; q4 = (4 / 6) * (2 / 6) ** 0.5
P4 = C2flat * 2 ** 0.5 * q4 / nu4 + G1f ** 2 / (nu4 ** 2 * K4 ** 0.5); lam4 = 0.5 * (1 - 1 / math.sqrt(nu4 * K4)) ** 2 - e34 / K4; c4n = (lam4 ** 2 / (8 * P4)) ** (2 / 3) / (1 + 1 / (nu4 * K4))
Gam2 = min(0.5 * (G1f ** 2 / (2 * math.e * 0.1 * C2flat)) ** 2, nu4 / (2 * math.e * 0.1)); h1 = 0.0; m4 = float('inf'); e3f = 0.0
for st in states(rng, sigma, n_each):
    F = C.Field(st, sigma); q = quantities(F, fl)
    h1 = max(h1, q['S'] / (C2flat * math.sqrt(2 * q['N0'] * q['B']) + G1f ** 2 * q['A'])); e3f = max(e3f, q['Ephi_p'] / (e34 * q['Gamma']))
    L2 = var_z(st); Lam = (2 * math.log(1 / sigma) + math.log(2 * (L2 + sigma ** 2)) + math.log(10)) / 0.9
    m4 = min(m4, q['Gamma'] / (sigma * q['J']) / min(c4n * sigma ** (1 / 3) / max(Lam, 1e-9) ** (2 / 3) if Lam > 0 else 1e9, 1 / ((K4 + 1 / nu4) * sigma), Gam2 / (2 * sigma)))
rec('n = 4 (flat-top pendulum): Hoelder (E1) S_psi <= C2 (2 N0)^(1/2) B^(1/2) + G1^2 A, (E3), and the main term with c_4 = %.4f' % c4n, h1 <= 1 and e3f <= 1 and m4 >= 1, E1=h1, E3=e3f, main_min_ratio=m4)

# ================================================================== 4. combs (small sigma): main term, outside inequality, Theorem U-R
cm = dict(main=float('inf'), outside=float('inf'), UR=0.0, E3=0.0, n=0)
for name, pot, T in pots:
    k = consts(T); Ko = 100.0; om_o = 1 - math.sqrt(k['e3'] / Ko) - math.sqrt(30) / (6 * Ko)
    for sg in ((1e-4,) if QUICK else (1e-3, 1e-5, 1e-8)):
        l = math.log(1 / sg)
        for (k0, ell_f, M, eta) in ((1.3, 1.0, 3.0, 0.3), (1.6, 0.6, 8.0, 0.25), (1.1, 1.5, 2.0, 0.4), (2.0, 0.8, 20.0, 0.2)):
            ell = ell_f * math.sqrt(sg) * (l ** -0.25); r = B.comb_eval(sg, pot, k0, ell, M, eta); cm['n'] += 1
            L2 = r['var_z']; Lam = (2 * l + math.log(2 * (L2 + sg ** 2)) + math.log(10)) / 0.9
            if Lam >= 1: cm['main'] = min(cm['main'], r['Gamma'] / (sg * r['J']) / min(k['cX'] / math.sqrt(Lam), 1 / ((k['K'] + 1 / k['nu']) * sg), k['G1'] ** 2 / (2 * math.e * 0.1 * k['s_hi'] * sg)))
            if r['Gamma'] >= Ko * k['M4'] * sg ** 2: cm['outside'] = min(cm['outside'], r['g'] * sg * r['J'] / (om_o * r['Gamma']))
            cm['UR'] = max(cm['UR'], abs(r['rem']) / (sg * math.sqrt(k['e3'] * k['M4'] * r['Gamma']) + math.sqrt(15) / 6 * k['M4'] * sg ** 2 * math.sqrt(r['Jp'])))
            cm['E3'] = max(cm['E3'], r['S'] / (k['e3'] * r['Gamma']))
rec('combs (%d windows, sigma down to 1e-8): main term, outside  sigma J g >= omega_o Gamma,  Theorem U-R,  (E3)' % cm['n'], cm['main'] >= 1 and cm['outside'] >= 1 and cm['UR'] <= 1 and cm['E3'] <= 1,
    main_min_ratio=cm['main'], outside_min_ratio=cm['outside'], UR_max_ratio=cm['UR'], E3_max_ratio=cm['E3'])

# ================================================================== 5. the classical counterpart of Lemma S of stage FK (third moment of the score)  [derivation + numerics]
d3 = 0.0; d3s = 0.0; r3 = 0.0; eps = 0.3; dx = 0.0; hx = 0.0
for st in states(rng, sigma, n_each):
    F = C.Field(st, sigma); sn = np.sqrt((F.st ** 2).sum(1)); H = np.einsum('ni,nj->nij', F.st, F.st) - F.W            # Ht = -sigma^2 Hess ln rho = I - Cov(Z|Y)
    trH = H[:, 0, 0] + H[:, 1, 1]; sHs = np.einsum('ni,nij,nj->n', F.st, H, F.st)
    lhs = F.E(sn ** 3); rhs = F.E(sn * trH) + F.E(sHs / np.maximum(sn, 1e-300)); d3 = max(d3, abs(lhs - rhs) / lhs); r3 = max(r3, lhs / (3 * math.sqrt(F.J)))
    Hzp = H[:, 0, 1]; dx = max(dx, abs(F.E(F.st[:, 1] * F.W[:, 0, 0]) - F.E(F.st[:, 0] * Hzp)) / math.sqrt(F.J)); hx = max(hx, F.E(Hzp ** 2) / 3)   # exchange identity E[st_p W_zz] = E[st_z Ht_zp]
    gs = np.sqrt(sn ** 2 + eps ** 2); d3s = max(d3s, abs(F.E(sn ** 2 * gs) - F.E(gs * trH) - F.E(sHs / gs)) / F.E(sn ** 2 * gs))     # the same identity with the smooth weight sqrt(|st|^2 + eps^2)
rec('classical Lemma S:  E|st|^3 = E[|st| tr Ht] + E[st^T Ht st/|st|]  and  E|st|^3 <= (D + 1) sqrt(J), D = 2  (|st| has a cone at st = 0: the smoothed identity is the accurate test)',
    d3 < 5e-3 and d3s < 1e-5 and r3 <= 1, identity_defect=d3, smoothed_identity_defect=d3s, max_ratio_to_3_sqrtJ=r3)

rec('exchange identity  E[st_a W_bb] = E[st_b Ht_ab]  (a = p, b = z; one integration by parts) and  E[Ht_ab^2] <= 3', dx < 1e-9 and hx <= 1, identity_defect_over_sqrtJ=dx, max_E_Hab2_over_3=hx)

json.dump(res, open('out/check_u3%s.json' % ('_quick' if QUICK else ''), 'w'), indent=1)
print('ALL U3 CHECKS PASS' if ok_all else 'SOME U3 CHECKS FAILED')
sys.exit(0 if ok_all else 1)
