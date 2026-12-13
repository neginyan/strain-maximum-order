"""Stage U6: an independent recomputation of the constants of stage U5 (it imports nothing from the code of stage U5).

1. Terrain constants by interval arithmetic in z itself (mpmath.iv; U5 used decimal intervals on Chebyshev polynomials in cos z).
2. Every derived constant in floating point, written again from U5_theorems.tex, and for each case the LARGEST admissible
   J0, sigma1, sigma0 (route B) and sigma0_A (route A) found here by bisection: U5's values, which were rounded down, must not exceed them.
3. All the inequalities of Theorems 5 (U5), 7 and 13 (U3) and Remark 6 (U5) checked again in interval arithmetic (mpmath.iv) at the
   parameter values that U5 published (the numbers are typed in below as data).
4. C' of the pendulum against paper L, the asymptotic constant of Corollary 8, the upper constants C_n of Theorem U-A.

python3 u6_constants.py [quick]      writes out/u6_constants.json; ends with ALL U6 CONSTANT CHECKS PASS"""
import json, math, sys
import mpmath
from mpmath import iv, mpf

QUICK = len(sys.argv) > 1 and sys.argv[1] == 'quick'
mpmath.mp.prec = 120; iv.prec = 120
NSUB = 800 if QUICK else 4000
FAIL = []
ROUND = []


def check(ok, label):
    print(('PASS  ' if ok else 'FAIL  ') + label, flush=True)
    if not ok: FAIL.append(label)


def I(x):
    """an interval enclosing x (x: int, fraction string 'a/b', or a float given as a decimal string)"""
    if isinstance(x, str) and '/' in x:
        a, b = x.split('/'); return iv.mpf(int(a)) / iv.mpf(int(b))
    return iv.mpf(x) if not isinstance(x, float) else iv.mpf(repr(x))


def le(a, b): return iv.mpf(a).b <= iv.mpf(b).a          # certainly a <= b
def up(a): return float(iv.mpf(a).b)
def lo(a): return float(iv.mpf(a).a)


# ------------------------------------------------------------------ 1. terrain constants, enclosed in z
def sup_iv(f, z0, z1, n=NSUB, target=None, depth=40):
    """upper end of an enclosure of sup f on [z0, z1]: n first cells, then each cell whose enclosure exceeds the running
    lower bound of the sup by more than 1e-6 (or exceeds 'target', if given) is bisected again (adaptive branch and bound)."""
    zs = [mpf(z0) + (mpf(z1) - mpf(z0)) * i / n for i in range(n + 1)]
    cells = [(zs[i], zs[i + 1], 0) for i in range(n)]; best_lo = -math.inf; best_up = -math.inf
    for a, b, _ in cells: best_lo = max(best_lo, float(f(iv.mpf((a + b) / 2)).a))
    while cells:
        a, b, dpt = cells.pop(); ub = float(f(iv.mpf([a, b])).b)
        lim = (best_lo + 1e-6) if target is None else min(target, best_lo + 1e-6)
        if ub <= lim or dpt >= depth: best_up = max(best_up, ub); continue
        m = (a + b) / 2; best_lo = max(best_lo, float(f(iv.mpf(m)).a)); cells += [(a, m, dpt + 1), (m, b, dpt + 1)]
    return best_up


def sup_float(f, z0, z1, n=200001):
    import numpy as np
    z = np.linspace(z0, z1, n); return float(np.max(f(z)))


def terrain_flat():
    """V = (4/3) cos z - (1/12) cos 2z, psi = -V' = (1/3) sin z (4 - cos z), phi = (8/3) sin^4(z/2) = (2/3)(1 - cos z)^2"""
    import numpy as np
    PI = iv.pi
    V4 = lambda z: abs(4 * iv.cos(z) / 3 - 4 * iv.cos(2 * z) / 3)
    V3 = lambda z: abs(16 * iv.sin(z / 2) ** 3 * iv.cos(z / 2) / 3)
    psi = lambda z: abs(iv.sin(z) * (4 - iv.cos(z)) / 3)
    rat = lambda z: 2 * iv.cos(z / 2) ** 2 * ((4 - iv.cos(z)) / 3) ** 2 / iv.sqrt(iv.mpf(2) / 3)   # psi^2/phi^(1/2) = 2 cos^2(z/2) Q^2 / alpha^(1/2)
    T = dict(M4=sup_iv(V4, 0, PI.b), G3=sup_iv(V3, 0, PI.b), G1=sup_iv(psi, 0, PI.b), C2=sup_iv(rat, 0, PI.b), phi_max='8/3', c1=1)
    Tf = dict(M4=sup_float(lambda z: abs(4 * np.cos(z) / 3 - 4 * np.cos(2 * z) / 3), 0, math.pi), G3=sup_float(lambda z: abs(16 / 3 * np.sin(z / 2) ** 3 * np.cos(z / 2)), 0, math.pi),
              G1=sup_float(lambda z: np.abs(np.sin(z) * (4 - np.cos(z)) / 3), 0, math.pi), C2=1000 / 243 * math.sqrt(3 / 8))
    return T, Tf


def terrain_flat_loc():
    """weight chi_4(z) = z (1 - z^4)^2 on |z| <= 1, 0 elsewhere (2 pi-periodic), on the flat top phi = (8/3) sin^4(z/2).
    psi^2/phi^(1/2) = z^2 (1 - z^4)^4 / (sqrt(8/3) sin^2(z/2)), (1 - psi')/phi = (10 z^4 - 9 z^8)/((8/3) sin^4(z/2)) on |z| <= 1;
    the removable singularity at 0 is handled with sin x >= x - x^3/6 (x >= 0); outside |z| <= 1:  1/phi <= 1/phi(1)."""
    import numpy as np
    sinlow = lambda x: x - x ** 3 / 6                                    # <= sin x for x >= 0
    # z^2/sin^2(z/2) <= z^2/(z/2 - (z/2)^3/6)^2 = 4/(1 - z^2/24)^2
    ratC2 = lambda z: 4 * (1 - z ** 4) ** 4 / (iv.sqrt(iv.mpf(8) / 3) * (1 - z ** 2 / 24) ** 2)
    ratc1 = lambda z: (10 - 9 * z ** 4) * 16 / ((iv.mpf(8) / 3) * (1 - z ** 2 / 24) ** 4)          # z^4/sin^4(z/2) <= 16/(1 - z^2/24)^4
    C2 = sup_iv(ratC2, 0, 1); c1_in = sup_iv(ratc1, 0, 1)
    phi1 = (iv.mpf(8) / 3) * iv.sin(iv.mpf(1) / 2) ** 4; c1 = max(c1_in, float((1 / phi1).b))
    G1 = float(((iv.mpf(64) / 81) / iv.sqrt(3)).b)                       # max of t(1 - t^4)^2 at t^4 = 1/9
    zz = np.linspace(1e-6, 1, 400001)
    Tf = dict(C2_true=float(np.max(zz ** 2 * (1 - zz ** 4) ** 4 / (math.sqrt(8 / 3) * np.sin(zz / 2) ** 2))), c1_true=float(np.max((10 * zz ** 4 - 9 * zz ** 8) / (8 / 3 * np.sin(zz / 2) ** 4))))
    return dict(C2=C2, c1=c1, G1=G1), Tf


def terrain_order6():
    """V = (3/2) cos z - (3/20) cos 2z + (1/90) cos 3z;  phi = (2/5)(1 - cos z)^3;  psi = -V' = sin z Q,  Q = 3/2 - (3/5) cos z + (2 cos 2z + 1)/30"""
    PI = iv.pi
    V4 = lambda z: abs(3 * iv.cos(z) / 2 - 12 * iv.cos(2 * z) / 5 + 9 * iv.cos(3 * z) / 10)
    V3 = lambda z: abs(3 * iv.sin(z) / 2 - 6 * iv.sin(2 * z) / 5 + 3 * iv.sin(3 * z) / 10)
    Q = lambda z: iv.mpf(3) / 2 - 3 * iv.cos(z) / 5 + (2 * iv.cos(2 * z) + 1) / 30
    psi = lambda z: abs(iv.sin(z) * Q(z))
    rat = lambda z: 2 * iv.cos(z / 2) ** 2 * Q(z) ** 2 / (iv.mpf(2) / 5) ** (iv.mpf(1) / 3)
    return dict(M4=sup_iv(V4, 0, PI.b), G3=sup_iv(V3, 0, PI.b), G1=sup_iv(psi, 0, PI.b), C2=sup_iv(rat, 0, PI.b), phi_max='16/5', c1=1)


def identities():
    """phi = alpha (1 - cos z)^(n/2) for the two examples, checked on a fine grid with mpmath at 40 digits, and by hand in the report"""
    mpmath.mp.dps = 40; e1 = e2 = 0
    for k in range(1, 400):
        z = mpf(k) / 50
        V2a = -mpf(4) / 3 * mpmath.cos(z) + mpf(4) / 12 * mpmath.cos(2 * z); e1 = max(e1, abs(1 + V2a - mpf(2) / 3 * (1 - mpmath.cos(z)) ** 2))
        V2b = -mpf(3) / 2 * mpmath.cos(z) + mpf(12) / 20 * mpmath.cos(2 * z) - mpf(9) / 90 * mpmath.cos(3 * z); e2 = max(e2, abs(1 + V2b - mpf(2) / 5 * (1 - mpmath.cos(z)) ** 3))
    mpmath.mp.prec = 120; return float(e1), float(e2)


# ------------------------------------------------------------------ 2. the derived constants (floating point), from U5_theorems.tex
def derived(T, P, n, theorem3=False):
    C2, G1, c1, pm, M4, G3, L = (float(eval(str(T[k]))) if isinstance(T[k], str) else float(T[k]) for k in ('C2', 'G1', 'c1', 'phi_max', 'M4', 'G3', 'L'))
    K, tau, Ko, dl, tW = (P[k] for k in ('K', 'tau', 'Ko', 'delta', 'tauW'))
    nu = 2 - pm / 2; e3 = max(2.0, pm / nu); lam = 0.5 * (1 - 1 / math.sqrt(nu * K)) ** 2 - c1 * e3 / K
    qn = n / (n + 2) * (2 / (n + 2)) ** (2 / n)
    if theorem3:
        d = 2 * C2 * nu - G1 ** 2; P2 = C2 * C2 / d if G1 ** 2 <= C2 * nu else G1 ** 2 / nu ** 2; shi = max(2 * C2, G1 ** 2 / nu)
        cn = lam / ((1 + 1 / (nu * K)) * math.sqrt(8 * P2)); Gam2 = G1 ** 2 / (math.e * tau * shi); Pn = P2
    else:
        Pn = 2 ** (2 / n) * qn * C2 / nu + G1 ** 2 / (nu ** 2 * K ** (1 - 2 / n)); cn = (lam ** 2 / (8 * Pn)) ** (n / (n + 2)) / (1 + 1 / (nu * K))
        Gam2 = min(0.5 * (G1 ** 2 / (2 * math.e * tau * C2)) ** (n / 2), nu / (2 * math.e * tau))
    om = 1 - math.sqrt(e3 / Ko) - math.sqrt(30) / (6 * Ko); G = Ko * M4
    Lam = lambda s: (2 * math.log(1 / s) + math.log(2 * (L * L + s * s)) + math.log(1 / tau)) / (1 - tau)
    m = lambda s: cn * s ** ((n - 2) / (n + 2)) / Lam(s) ** (n / (n + 2))
    LW = lambda x: math.log(1 / (tW * x)) / (1 - tW) + 1

    def bracket(J0):
        a0 = (1 - 2 * J0) / (2 * L * L); X2 = J0 * LW(J0)
        return X2 * M4 / (4 * dl * a0) + math.sqrt(X2) * G3 / (2 * math.sqrt(a0)) + math.sqrt(15) / 6 * M4 * math.sqrt(J0) / a0

    def bisect(ok, lo_, hi_, it=300):           # largest x in (lo_, hi_) with ok(x), ok monotone (true below)
        for _ in range(it):
            mid = math.sqrt(lo_ * hi_)
            if ok(mid): lo_ = mid
            else: hi_ = mid
        return lo_
    J0max = bisect(lambda J: bracket(J) <= dl * nu and J < 0.5 and J < math.exp(-tW) / tW, 1e-40, 0.49)
    s1ok = lambda s: Lam(s) >= 1 and cn * s ** ((n - 2) / (n + 2)) * s * (K + 1 / nu) <= 1 and 2 * cn * s ** ((n - 2) / (n + 2)) * s <= Gam2
    s1max = bisect(s1ok, 1e-300, 0.5)
    J0 = P['J0']; s1 = P['sigma1']
    D = lambda s: math.sqrt(M4 * e3 * LW(J0) / 2 * s / m(s)) + math.sqrt(15) / 6 * M4 / math.sqrt(J0) * s / m(s)
    s0max = bisect(lambda s: s <= s1 and (1 - tau) * Lam(s) >= n / 2 and D(s) <= dl, 1e-300, s1)
    Jmax = lambda s: max((K + 1 / nu) * G * s * s, G / cn * s ** (4 / (n + 2)) * Lam(s) ** (n / (n + 2)))
    sAmax = bisect(lambda s: s <= s1 and G * s * s <= Gam2 and (1 - tau) * Lam(s) >= n / 2 and Jmax(s) <= J0, 1e-300, s1)
    s0 = P['sigma0']; c = (1 - dl) * cn * ((1 - tau) / 2) ** (n / (n + 2)); Cp = 0.5 * math.log(2 * (L * L + s0 * s0) / tau)
    return dict(nu=nu, e3=e3, lambda_K=lam, q_n=qn, P_n=Pn, c_n=cn, Gamma_2=Gam2, omega_o=om, G=G, J0_max=J0max, sigma1_max=s1max, sigma0_max=s0max,
                sigma0A_max=sAmax, routeB_at_U5_sigma0=D(s0), routeB_terms=[math.sqrt(M4 * e3 * LW(J0) / 2 * s0 / m(s0)), math.sqrt(15) / 6 * M4 / math.sqrt(J0) * s0 / m(s0)],
                c_tot=(1 - dl) * cn, c=c, C_prime=Cp, L_W_J0=LW(J0), bracket_at_U5_J0=bracket(J0), delta_nu=dl * nu)


# ------------------------------------------------------------------ 3. interval certification at U5's published parameters
def certify(T, P, n, theorem3=False):
    C2, G1, c1, M4, G3 = (iv.mpf(repr(float(T[k]))) if not isinstance(T[k], str) else I(T[k]) for k in ('C2', 'G1', 'c1', 'M4', 'G3'))
    pm = I(T['phi_max']); L = iv.pi
    K, Ko = iv.mpf(P['K']), iv.mpf(P['Ko']); tau, dl, tW = I(P['tau_s']), I(P['delta_s']), I(P['tauW_s'])
    J0, s1, s0, sA = (iv.mpf(P[k + '_s']) for k in ('J0', 'sigma1', 'sigma0', 'sigma0_A'))
    ok = []
    ok.append(le(pm, 3.999)); nu = 2 - pm / 2; e3 = iv.mpf([max(2, float((pm / nu).a)), max(2, float((pm / nu).b))])
    ok.append(le(1, nu * K)); lam = (1 - 1 / iv.sqrt(nu * K)) ** 2 / 2 - c1 * e3 / K; ok.append(le(0, lam) and lam.a > 0)
    ex = iv.mpf(n) / (n + 2); pw = iv.mpf(n - 2) / (n + 2)
    if theorem3:
        d = 2 * C2 * nu - G1 * G1; assert le(G1 * G1, C2 * nu); Pn = C2 * C2 / d
        shi = iv.mpf([max(float((2 * C2).a), float((G1 * G1 / nu).a)), max(float((2 * C2).b), float((G1 * G1 / nu).b))])
        cn = lam / ((1 + 1 / (nu * K)) * iv.sqrt(8 * Pn)); Gam2 = G1 * G1 / (iv.e * tau * shi)
    else:
        qn = ex * (iv.mpf(2) / (n + 2)) ** (iv.mpf(2) / n)
        Pn = 2 ** (iv.mpf(2) / n) * qn * C2 / nu + G1 * G1 / (nu * nu * K ** (1 - iv.mpf(2) / n))
        cn = (lam * lam / (8 * Pn)) ** ex / (1 + 1 / (nu * K))
        g2a = (G1 * G1 / (2 * iv.e * tau * C2)) ** (iv.mpf(n) / 2) / 2; g2b = nu / (2 * iv.e * tau)
        Gam2 = g2a if g2a.a <= g2b.a else g2b
    Lam = lambda s: (2 * iv.log(1 / s) + iv.log(2 * (L * L + s * s)) + iv.log(1 / tau)) / (1 - tau)
    spw = (lambda s: s ** pw) if n > 2 else (lambda s: iv.mpf(1))
    # Theorem 13 (U3) / Theorem 3 (U3) range sigma1
    ok.append(le(1, Lam(s1))); ok.append(le(cn * spw(s1) * s1 * (K + 1 / nu), 1)); ok.append(le(2 * cn * spw(s1) * s1, Gam2))
    om = 1 - iv.sqrt(e3 / Ko) - iv.sqrt(30) / (6 * Ko); ok.append(om.a > 0); G = Ko * M4
    # Theorem 7 of U3 at J0
    ok.append(le(2 * J0, 0.999999)); ok.append(le(J0 * tW * iv.exp(tW), 0.999999))
    a0 = (1 - 2 * J0) / (2 * L * L); LWJ0 = iv.log(1 / (tW * J0)) / (1 - tW) + 1; X2 = J0 * LWJ0
    br = X2 * M4 / (4 * dl * a0) + iv.sqrt(X2) * G3 / (2 * iv.sqrt(a0)) + iv.sqrt(15) / 6 * M4 * iv.sqrt(J0) / a0; ok.append(le(br, dl * nu))
    # route B (Lemma 4 + Theorem 5 of U5): the four inequalities
    rb = [le(s0, s1), le(2 * tW * iv.exp(tW), 0.999999), le(iv.mpf(n) / 2, (1 - tau) * Lam(s0))]
    m0 = cn * spw(s0) / Lam(s0) ** ex
    d1 = iv.sqrt(M4 * e3 * LWJ0 * s0 / (2 * m0)); d2 = iv.sqrt(15) / 6 * M4 * s0 / (iv.sqrt(J0) * m0); rb.append(le(d1 + d2, dl)); ok += rb
    # route A (Remark 6 of U5)
    LA = Lam(sA); ra = [le(sA, s1), le(G * sA * sA, Gam2), le(iv.mpf(n) / 2, (1 - tau) * LA), le((K + 1 / nu) * G * sA * sA, J0), le(G / cn * sA ** (iv.mpf(4) / (n + 2)) * LA ** ex, J0)]
    ok += ra
    c = (1 - dl) * cn * ((1 - tau) / 2) ** ex; Cp = (iv.log(2 * (L * L + s0 * s0)) + iv.log(1 / tau)) / 2
    return all(ok), dict(c_n=lo(cn), c=lo(c), C_prime=up(Cp), omega_o=lo(om), bracket=up(br), routeB=[up(d1), up(d2)], routeB_ok=rb, routeA_ok=ra, n_checks=len(ok))


def asymptotic(nu, ctop, n):
    qn = n / (n + 2) * (2 / (n + 2)) ** (2 / n); return (nu / (64 * qn)) ** (n / (n + 2)) * (ctop / (2 * math.factorial(n))) ** (2 / (n + 2))


def upper_Cn(ctop, n):
    beta = ctop * math.prod(range(n - 1, 0, -2)) / (math.factorial(n) * 2 ** (n // 2)); return 2 * (1 + 2 / n) * (n * beta / 8) ** (2 / (n + 2))


# U5's published parameters and values (data typed in from U5_theorems.tex, Table 1, and out/u5_constants.json of U5)
STD = dict(tau=0.1, Ko=100.0, delta=0.25, tauW=1 / 13, tau_s='1/10', delta_s='1/4', tauW_s='1/13')
U5 = {
    'flat-top pendulum, psi = -V\'': dict(n=4, K=4000.0, J0='1.01e-5', sigma1='0.0099', sigma0='7.9e-10', sigma0_A='1.2e-15', c_n=0.05678, c=0.02501, asym=0.03937, upper=1.1906),
    'flat-top pendulum, psi = -V\', delta = 1/2': dict(n=4, K=4000.0, J0='4.22e-5', sigma1='0.0099', sigma0='7.5e-9', sigma0_A='1.1e-14', c_n=0.05678, c=0.01667, delta=0.5, delta_s='1/2'),
    'flat-top pendulum, localised chi_4 (r = 1)': dict(n=4, K=40000.0, J0='1.01e-5', sigma1='0.0028', sigma0='8.7e-10', sigma0_A='1.3e-15', c_n=0.06024, c=0.02653),
    'order-6 pendulum, psi = -V\'': dict(n=6, K=4000.0, J0='1.32e-6', sigma1='0.0099', sigma0='1.3e-15', sigma0_A='2.6e-24', c_n=0.02215, c=0.00913, asym=0.01551, upper=1.3732),
    'pendulum, c_X of U3 Theorem 3': dict(n=2, K=400.0, J0='1.1e-4', sigma1='0.0099', sigma0='4.1e-5', sigma0_A='2.2e-8', c_n=0.13629, c=0.06857, theorem3=True, asym=0.125, upper=1.0),
    'pendulum, Theorem 13 at n = 2': dict(n=2, K=400.0, J0='1.1e-4', sigma1='0.0099', sigma0='3.3e-5', sigma0_A='1.8e-8', c_n=0.11128, c=0.05599),
}


def run():
    out = {}
    e1, e2 = identities(); check(e1 < 1e-35 and e2 < 1e-35, 'phi = (2/3)(1 - cos z)^2 and phi = (2/5)(1 - cos z)^3 (max deviation %.1e, %.1e at 400 points, 40 digits)' % (e1, e2))
    Tflat, Tflat_f = terrain_flat(); Tloc, Tloc_f = terrain_flat_loc(); T6 = terrain_order6()
    U5T = dict(flat=dict(C2=2.5216, G1=1.3732, M4=2.6667, G3=1.7338), loc=dict(C2=2.4506, G1=0.4562, c1=71.14), o6=dict(C2=2.9811, G1=1.5873, M4=4.8, G3=2.4883))
    for key, mine, ref in (('flat', Tflat, U5T['flat']), ('loc', Tloc, U5T['loc']), ('o6', T6, U5T['o6'])):
        for k, v in ref.items():
            check(mine[k] <= v + 1e-9, 'terrain %-5s %-3s: enclosure here %.6f <= U5 %.4f' % (key, k, mine[k], v))
    check(abs(Tflat_f['C2'] - 2.5200) < 1e-4 and Tflat['C2'] >= Tflat_f['C2'], 'flat top C2: closed form (1000/243) sqrt(3/8) = %.6f inside the enclosure %.6f' % (Tflat_f['C2'], Tflat['C2']))
    print('      (true values on a fine grid, for information: flat M4 %.6f G3 %.6f G1 %.6f;  chi_4: C2 %.4f, c1 %.3f)' % (Tflat_f['M4'], Tflat_f['G3'], Tflat_f['G1'], Tloc_f['C2_true'], Tloc_f['c1_true']))
    out['terrain'] = dict(flat=Tflat, flat_true=Tflat_f, loc=Tloc, loc_true=Tloc_f, order6=T6)
    TT = {'flat-top pendulum, psi = -V\'': dict(C2=2.5216, G1=1.3732, c1=1, phi_max='8/3', M4=2.6667, G3=1.7338, L=math.pi),
          'order-6 pendulum, psi = -V\'': dict(C2=2.9811, G1=1.5873, c1=1, phi_max='16/5', M4=4.8, G3=2.4883, L=math.pi),
          'pendulum': dict(C2=2, G1=1, c1=1, phi_max='2', M4=1, G3=1, L=math.pi)}
    TT['flat-top pendulum, psi = -V\', delta = 1/2'] = TT['flat-top pendulum, psi = -V\'']
    TT['flat-top pendulum, localised chi_4 (r = 1)'] = dict(TT['flat-top pendulum, psi = -V\''], C2=2.4506, G1=0.4562, c1=71.14)
    TT['pendulum, c_X of U3 Theorem 3'] = TT['pendulum, Theorem 13 at n = 2'] = TT['pendulum']
    print('\n%-44s %2s %8s %8s %9s %9s %9s %9s %9s %9s %8s %7s' % ('case', 'n', 'c_n', 'c', 'J0 max', 'J0 (U5)', 's0 max', 's0 (U5)', 'sA max', 'sA (U5)', 'rB(U5)', "C'"))
    for name, u in U5.items():
        n = u['n']; P = dict(STD); P.update({k: v for k, v in u.items() if k in ('K', 'delta', 'delta_s')})
        P.update(J0=float(u['J0']), sigma1=float(u['sigma1']), sigma0=float(u['sigma0']), sigma0_A=float(u['sigma0_A']))
        P.update(J0_s=u['J0'], sigma1_s=u['sigma1'], sigma0_s=u['sigma0'], sigma0_A_s=u['sigma0_A'])
        T = TT[name]; d = derived(T, P, n, u.get('theorem3', False)); good, cert = certify(T, P, n, u.get('theorem3', False))
        print('%-44s %2d %8.5f %8.5f %9.3e %9.3e %9.2e %9.2e %9.2e %9.2e %8.4f %7.4f' % (name[:44], n, d['c_n'], d['c'], d['J0_max'], P['J0'], d['sigma0_max'], P['sigma0'], d['sigma0A_max'], P['sigma0_A'], d['routeB_at_U5_sigma0'], d['C_prime']))
        for k in ('c_n', 'c'):
            check(abs(d[k] / u[k] - 1) < 1e-3, '%s: %s %.7f here (interval lower end %.7f), %.5f in U5' % (name, k, d[k], cert[k], u[k]))
            if u[k] > cert[k]: ROUND.append('%s: %s printed %.5f in U5, certified lower end %.7f (rounded to nearest, not down)' % (name, k, u[k], cert[k]))
        check(P['J0'] <= d['J0_max'] and P['sigma1'] <= d['sigma1_max'] and P['sigma0'] <= d['sigma0_max'] and P['sigma0_A'] <= d['sigma0A_max'],
              '%s: U5\'s J0, sigma1, sigma0, sigma0_A are below the largest admissible values found here (%.3g, %.3g, %.3g, %.3g)' % (name, d['J0_max'], d['sigma1_max'], d['sigma0_max'], d['sigma0A_max']))
        check(good, '%s: interval certification of all %d inequalities at U5\'s parameters (route B: %s, route A: %s)' % (name, cert['n_checks'], cert['routeB_ok'], cert['routeA_ok']))
        out[name] = dict(derived=d, interval=cert, U5=u)
    # 4. C' of the pendulum against paper L; asymptotic and upper constants
    CpL = 0.5 * (math.log(2 * (math.pi ** 2 + 1e-4)) + math.log(20)); CpU5 = 0.5 * math.log(2 * (math.pi ** 2 + 4.1e-5 ** 2) / 0.1)
    check(abs(CpL - 2.989174679) < 1e-8 and abs((CpL - CpU5) - 0.5 * math.log(2)) < 1e-5, "C': paper L %.6f, U5 %.6f, difference %.6f = (1/2) ln 2 = %.6f up to %.1e (sigma0^2 against 1e-4)" % (CpL, CpU5, CpL - CpU5, 0.5 * math.log(2), abs(CpL - CpU5 - 0.5 * math.log(2))))
    a2 = asymptotic(1.0, 1.0, 2); check(abs(a2 - 0.125) < 1e-15, 'Corollary 8 at n = 2, nu = c4 = 1: %.15f = 1/8 (sqrt(nu c4)/8)' % a2)
    q4 = 4 / 6 * (2 / 6) ** 0.5; check(abs(64 * q4 - 24.6336) < 1e-3, 'n = 4: 64 q_4 = %.4f (U5: 24.63)' % (64 * q4))
    for name, nu, ct, n, ua, uu in (('flat-top', 2 / 3, 4, 4, 0.03937, 1.1906), ('order-6', 0.4, 36, 6, 0.01551, 1.3732), ('pendulum', 1.0, 1, 2, 0.125, 1.0)):
        a = asymptotic(nu, ct, n); C = upper_Cn(ct, n)
        check(abs(a - ua) < 6e-6 and abs(C - uu) < 6e-5, '%s: asymptotic %.6f (U5 %.5f), upper C_n %.6f (U5 %.4f), ratio %.2f' % (name, a, ua, C, uu, C / a))
    r4 = 0.75 * 48 ** (1 / 3) * (64 * q4) ** (2 / 3); check(abs(r4 - 23.08) < 0.02, 'n = 4: upper/lower = %.3f nu^(-2/3) (U5: 23.1)' % r4)
    # the proportionality of both sides to c_{n+2}^(2/(n+2))
    for n in (2, 4, 6):
        check(abs(asymptotic(1, 7.0, n) / asymptotic(1, 1.0, n) - 7 ** (2 / (n + 2))) < 1e-12 and abs(upper_Cn(7.0, n) / upper_Cn(1.0, n) - 7 ** (2 / (n + 2))) < 1e-12,
              'n = %d: both sides scale like c^(2/(n+2))' % n)
    print('\nrounding of lower bounds in U5\'s table (the theorem statements use the safe values 0.0250, 0.0091, 0.0685):'); [print('  ' + r) for r in ROUND]; out['rounding'] = ROUND
    json.dump(out, open('out/u6_constants%s.json' % ('_quick' if QUICK else ''), 'w'), indent=1, default=str)
    print('\nALL U6 CONSTANT CHECKS PASS' if not FAIL else '\nSOME CONSTANT CHECKS FAIL: %s' % FAIL)
    return out


if __name__ == '__main__':
    run(); sys.exit(1 if FAIL else 0)
