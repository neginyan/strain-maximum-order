"""Stage U5: the constants of the all-state theorem for a top of order n (class (F_n)), by interval arithmetic (computer-assisted part of the proof).

Class (F_n):  0 <= phi = 1 + V'' <= phi_max < 4,  |V''''| <= M4,  |V'''| <= G3,  and a weight psi in C^1 with
              |psi| <= G1,  psi^2 <= C2 phi^(2/n),  1 - psi' <= c1 phi.
States:       E|X|^2 < infinity,  Var(X_z) <= L^2.
Theorem (U5_theorems.tex, Theorem 5):  for sigma <= sigma0,   g >= (1 - delta) c_n sigma^((n-2)/(n+2)) / Lambda^(n/(n+2)).
Every 'assert' below is an inequality used in the proof, checked with outward rounding (iv.py: the interval library of the repository of paper L,
copied unchanged).  The terrain constants of the trigonometric examples are enclosed from above by subdividing c = cos z in [-1, 1] (exact rational
polynomials in c, interval Horner).

python3 u5_constants.py [quick]      writes out/u5_constants.json and prints the tables;  ends with ALL U5 CONSTANTS CERTIFIED"""
import json, math, sys
from decimal import Decimal as Dc
from fractions import Fraction as Fr
import iv
from iv import Iv

QUICK = len(sys.argv) > 1 and sys.argv[1] == 'quick'
PI = iv.PI


def X(x):
    if isinstance(x, Iv): return x
    return Iv(Fr(x)) if not isinstance(x, Fr) else Iv(x)


def up(x, digits=4):
    q = Dc(10) ** -digits; v = (x.hi / q).to_integral_value(rounding='ROUND_CEILING') * q; return Fr(str(v))


def mx(a, b): return a if a.hi >= b.hi else b          # used only for upper bounds
def mn(a, b): return a if a.lo <= b.lo else b          # used only for lower bounds
def as_fr(x): return Fr(Dc(repr(x)))


def _floor_sig(x, n):
    e = math.floor(math.log10(x)) - (n - 1); return math.floor(x / 10 ** e) * 10 ** e


# ------------------------------------------------------------------ exact polynomials in c = cos z
def padd(p, q):
    r = [Fr(0)] * max(len(p), len(q))
    for i, a in enumerate(p): r[i] += a
    for i, a in enumerate(q): r[i] += a
    return r


def pmul(p, q):
    r = [Fr(0)] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q): r[i + j] += a * b
    return r


def pscale(p, s): return [Fr(s) * a for a in p]
def ptrim(p):
    p = list(p)
    while len(p) > 1 and p[-1] == 0: p.pop()
    return p


def cheb(jmax):
    T = [[Fr(1)], [Fr(0), Fr(1)]]; U = [[Fr(1)], [Fr(0), Fr(2)]]
    for j in range(2, jmax + 1):
        T.append(padd(pmul([Fr(0), Fr(2)], T[-1]), pscale(T[-2], -1))); U.append(padd(pmul([Fr(0), Fr(2)], U[-1]), pscale(U[-2], -1)))
    return T, U


def horner(p, c):
    r = Iv(p[-1])
    for a in reversed(p[:-1]): r = r * c + Iv(a)
    return r


def terrain_trig(a, n, N=2000):
    """V = sum_j a[j] cos(j z) (exact rationals).  Returns certified upper bounds of phi_max, M4, G1 = sup|V'|, G3 = sup|V'''| and of
    C2 = sup V'^2/phi^(2/n) for the weight psi = -V', after checking EXACTLY that phi = alpha (1 - c)^(n/2) (so phi >= 0 and phi^(2/n) = alpha^(2/n)(1 - c)).
    V' = -sin z Q(c),  V'' = -sum j^2 a_j T_j(c),  V''' = sin z R(c),  V'''' = sum j^4 a_j T_j(c)."""
    jm = max(a); T, U = cheb(jm); Q = [Fr(0)]; R = [Fr(0)]; V2 = [Fr(0)]; V4 = [Fr(0)]
    for j, aj in a.items():
        Q = padd(Q, pscale(U[j - 1], j * aj)); R = padd(R, pscale(U[j - 1], j ** 3 * aj)); V2 = padd(V2, pscale(T[j], -j * j * aj)); V4 = padd(V4, pscale(T[j], j ** 4 * aj))
    phi = ptrim(padd([Fr(1)], V2)); m = n // 2; alpha = phi[0]                       # phi(c = 0) = alpha if phi = alpha (1 - c)^m
    tgt = [Fr(1)]
    for _ in range(m): tgt = pmul(tgt, [Fr(1), Fr(-1)])
    assert ptrim(pscale(tgt, alpha)) == phi, 'phi is not alpha (1 - c)^(n/2)'       # exact identity
    assert sum(Q) == 1                                                             # V'(z) ~ -z at the top (V''(0) = -1)
    best = dict(V4=Dc(0), G1sq=Dc(0), G3sq=Dc(0), rat=Dc(0))
    sq = lambda t: Iv(Dc(0) if (t.lo <= 0 <= t.hi) else min((t * t).lo, (t * t).hi), (t * t).hi)
    for i in range(N):
        c = Iv(X(Fr(-1) + Fr(2 * i, N)).lo, X(Fr(-1) + Fr(2 * (i + 1), N)).hi)
        om = 1 - c; op = 1 + c; s2 = Iv(max(Dc(0), (om * op).lo), max(Dc(0), (om * op).hi)); opp = Iv(max(Dc(0), op.lo), op.hi)
        q = horner(Q, c); r = horner(R, c); v4 = horner(V4, c)
        vals = dict(V4=max(abs(v4.lo), abs(v4.hi)), G1sq=(s2 * sq(q)).hi, G3sq=(s2 * sq(r)).hi, rat=(opp * sq(q)).hi)
        for k in best: best[k] = max(best[k], vals[k])
    al = X(alpha); C2 = Iv(best['rat']) / al ** X(Fr(2, n))                         # (1 + c) Q^2 / alpha^(2/n)
    # phi = alpha (1-c)^m ~ alpha (z^2/2)^m = alpha z^n / 2^m  =>  c_{n+2} := phi^(n)(0) = alpha n!/2^m
    cn2 = alpha * math.factorial(n) / Fr(2) ** m
    return dict(phi_max=alpha * Fr(2) ** m, M4=up(Iv(best['V4'])), G1=up(Iv(best['G1sq']).sqrt()), G3=up(Iv(best['G3sq']).sqrt()), C2=up(C2), c_top=cn2, alpha=alpha,
                C2_at_top=float(Fr(math.factorial(n)) / cn2) ** (2.0 / n))


# ------------------------------------------------------------------ the constants of the theorems
def certify(T, P, n):
    """T: terrain (C2, G1, c1, phi_max, M4, G3, L);  P: parameters (K, tau, Ko, delta, tauW, J0, sigma0, sigma1)."""
    C2, G1, c1, pm, M4, G3, L = (X(T[k]) for k in ('C2', 'G1', 'c1', 'phi_max', 'M4', 'G3', 'L'))
    K, tau, Ko, dl, tW, J0, s0, s1 = (X(P[k]) for k in ('K', 'tau', 'Ko', 'delta', 'tauW', 'J0', 'sigma0', 'sigma1')); out = {}
    assert pm < 4; nu = 2 - pm / 2; G1sq = G1 * G1; e3 = mx(Iv(2), pm / nu)
    assert nu * K >= 1; lamK = (1 - 1 / (nu * K).sqrt()) ** 2 / 2 - c1 * e3 / K; assert lamK > 0
    # ---- main term (Theorem 13 of U3):  Gamma/(sigma J) >= min{c_n sigma^pw / Lambda^ex, 1/((K + 1/nu) sigma), Gamma_2/(2 sigma)}
    e = Fr(2, n); ex = X(Fr(n, n + 2)); pw = X(Fr(n - 2, n + 2)); qn = X(Fr(n, n + 2)) * (Iv(2) / (n + 2)) ** X(e)
    if n == 2 and P.get('theorem3', False):                                                    # n = 2 with the sharper bookkeeping of Theorem 3 of U3 (P_2, s_hi)
        d = 2 * C2 * nu - G1sq; s_hi = mx(2 * C2, G1sq / nu)
        if G1sq <= C2 * nu: Pn = C2 * C2 / d
        elif G1sq >= C2 * nu: Pn = G1sq / (nu * nu)
        else: assert d > 0; Pn = C2 * C2 / d
        cn = lamK / ((1 + 1 / (nu * K)) * (8 * Pn).sqrt()); Gam2 = G1sq / (iv.E * tau * s_hi)
    else:
        Pn = C2 * Iv(2) ** X(e) * qn / nu + G1sq / (nu * nu * K ** X(1 - e))
        cn = (lamK * lamK / (8 * Pn)) ** ex / (1 + 1 / (nu * K))
        Gam2 = mn((G1sq / (2 * iv.E * tau * C2)) ** X(Fr(n, 2)) / 2, nu / (2 * iv.E * tau))
    Lam = lambda s: (2 * (1 / s).ln() + (2 * (L * L + s * s)).ln() + (1 / tau).ln()) / (1 - tau)
    Lam1 = Lam(s1); assert Lam1 >= 1
    spw = (lambda s: s ** pw) if n > 2 else (lambda s: Iv(1))
    assert cn * spw(s1) * s1 * (K + 1 / nu) <= 1; assert cn * spw(s1) * 2 * s1 <= Gam2          # for sigma <= sigma1 the minimum is the first term
    # ---- outside (Theorem 5 of U3):  Gamma >= G sigma^2, G = Ko M4  =>  sigma J g >= omega_o Gamma
    om_o = 1 - (e3 / Ko).sqrt() - Iv(30).sqrt() / (6 * Ko); assert om_o > 0; G = Ko * M4
    # ---- small information (Theorem 7 of U3):  J <= J0  =>  sigma J g >= (1 - delta) Gamma
    assert 2 * J0 < 1; assert J0 * tW * tW.exp() < 1
    al0 = (1 - 2 * J0) / (2 * L * L); Xi2 = J0 * ((1 / (tW * J0)).ln() / (1 - tW) + 1); Xi = Xi2.sqrt()
    t1 = Xi2 * M4 / (4 * dl * al0); t2 = Xi * G3 / (2 * al0.sqrt()); t3 = Iv(15).sqrt() / 6 * M4 * J0.sqrt() / al0
    assert t1 + t2 + t3 <= dl * nu
    # ---- route A (only the parts of U3):  Gamma < G sigma^2 and G sigma^2 <= Gamma_2  =>  J < J_max(sigma) = max{(K + 1/nu) G sigma^2, (G/c_n) sigma^(4/(n+2)) Lambda^ex}
    sA = X(P['sigma0_A']); assert sA <= s1; assert G * sA * sA <= Gam2
    LamA = Lam(sA); assert (1 - tau) * LamA >= Fr(n, 2)                                         # J_max increases on (0, sigma0_A]
    Ja = (K + 1 / nu) * G * sA * sA; Jb = G / cn * sA ** X(Fr(4, n + 2)) * LamA ** ex; Jmax = mx(Ja, Jb); assert Ja <= J0 and Jb <= J0
    # ---- route B (Lemma 4 of U5: the remainder against the information):  for J > J0,
    #      |E2 + R'|/Gamma <= sqrt(M4 e3 L_W(J0) sigma/(2 m(sigma))) + (sqrt15/6) M4 sigma/(sqrt(J0) m(sigma)),   m(sigma) = c_n sigma^pw / Lambda^ex
    assert s0 <= s1; assert 2 * tW * tW.exp() < 1                                               # x (ln(1/(tau_W x))/(1 - tau_W) + 1) increases on (0, 2]
    Lam0 = Lam(s0); assert (1 - tau) * Lam0 >= Fr(n, 2)                                         # sigma/m(sigma) increases on (0, sigma0]
    m0 = cn * spw(s0) / Lam0 ** ex; LW = (1 / (tW * J0)).ln() / (1 - tW) + 1
    d1 = (M4 * e3 * LW * s0 / (2 * m0)).sqrt(); d2 = Iv(15).sqrt() / 6 * M4 * s0 / (J0.sqrt() * m0); assert d1 + d2 <= dl
    # ---- the theorem
    ctot = (1 - dl) * cn; cfin = ctot * ((1 - tau) / 2) ** ex
    Cp = ((2 * (L * L + s0 * s0)).ln() + (1 / tau).ln()) / 2; Cp1 = ((2 * (L * L + s1 * s1)).ln() + (1 / tau).ln()) / 2
    out.update(n=n, nu=nu.f()[0], e3=e3.f()[1], lambda_K=lamK.f()[0], q_n=qn.f()[1], P_n=Pn.f()[1], c_n=cn.f()[0], Gamma_2=Gam2.f()[0], omega_o=om_o.f()[0], G=G.f()[1],
               bracket=[t1.f()[1], t2.f()[1], t3.f()[1]], bracket_sum=(t1 + t2 + t3).f()[1], delta_nu=(dl * nu).f()[0], J0=float(Fr(P['J0'])), J_max=Jmax.f()[1],
               sigma0=float(Fr(P['sigma0'])), sigma0_routeA=float(Fr(P['sigma0_A'])), sigma1=float(Fr(P['sigma1'])), Lambda_sigma0=Lam0.f()[1], routeB_terms=[d1.f()[1], d2.f()[1]], L_W=LW.f()[1], c_total=ctot.f()[0], c=cfin.f()[0], C_prime=Cp.f()[1],
               c_outside_total=(om_o * cn).f()[0], c_outside=(om_o * cn * ((1 - tau) / 2) ** ex).f()[0], C_prime_outside=Cp1.f()[1])
    return out


def find_params(Tf, P, n):
    """floating-point search for J0, sigma1, sigma0 (then certified by certify)"""
    C2, G1, c1, pm, M4, G3, L = (Tf[k] for k in ('C2', 'G1', 'c1', 'phi_max', 'M4', 'G3', 'L'))
    K, tau, Ko, dl, tW = (float(Fr(P[k])) for k in ('K', 'tau', 'Ko', 'delta', 'tauW')); nu = 2 - pm / 2; e3 = max(2, pm / nu)
    lam = 0.5 * (1 - (nu * K) ** -0.5) ** 2 - c1 * e3 / K; qn = n / (n + 2) * (2 / (n + 2)) ** (2 / n)
    Pn = 2 ** (2 / n) * qn * C2 / nu + G1 ** 2 / (nu ** 2 * K ** (1 - 2 / n)); cn = (lam ** 2 / (8 * Pn)) ** (n / (n + 2)) / (1 + 1 / (nu * K))
    G2 = min(0.5 * (G1 ** 2 / (2 * math.e * tau * C2)) ** (n / 2), nu / (2 * math.e * tau)); G = Ko * M4
    if n == 2 and P.get('theorem3', False):
        dd = 2 * C2 * nu - G1 ** 2; P2 = C2 * C2 / dd if (dd > 0 and G1 ** 2 <= C2 * nu) else G1 ** 2 / nu ** 2
        cn = lam / ((1 + 1 / (nu * K)) * math.sqrt(8 * P2)); G2 = G1 ** 2 / (math.e * tau * max(2 * C2, G1 ** 2 / nu))

    def bracket(J0):
        al = (1 - 2 * J0) / (2 * L * L); Xi2 = J0 * (math.log(1 / (tW * J0)) / (1 - tW) + 1)
        return Xi2 * M4 / (4 * dl * al) + math.sqrt(Xi2) * G3 / (2 * math.sqrt(al)) + math.sqrt(15) / 6 * M4 * math.sqrt(J0) / al
    lo, hi = 1e-30, 0.4
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if bracket(mid) <= dl * nu: lo = mid
        else: hi = mid
    J0 = float('%.3g' % _floor_sig(lo * 0.9999, 3))
    pw = (n - 2) / (n + 2)
    ok1 = lambda s: cn * s ** pw * s * (K + 1 / nu) <= 1 and cn * s ** pw * 2 * s <= G2
    s1 = 1e-2
    while not ok1(s1): s1 *= 0.9
    s1 = float('%.2g' % _floor_sig(s1 * 0.9999, 2))
    Lam = lambda s: (2 * math.log(1 / s) + math.log(2 * (L * L + s * s)) + math.log(1 / tau)) / (1 - tau)
    Jm = lambda s: max((K + 1 / nu) * G * s * s, G / cn * s ** (4 / (n + 2)) * Lam(s) ** (n / (n + 2)))
    lo, hi = 1e-300, s1
    for _ in range(400):
        mid = math.sqrt(lo * hi)
        if Jm(mid) <= J0 and G * mid * mid <= G2: lo = mid
        else: hi = mid
    sA = float('%.2g' % _floor_sig(lo * 0.9999, 2))
    LW = math.log(1 / (tW * J0)) / (1 - tW) + 1; mf = lambda s: cn * s ** pw / Lam(s) ** (n / (n + 2))
    Df = lambda s: math.sqrt(M4 * e3 * LW * s / (2 * mf(s))) + math.sqrt(15) / 6 * M4 * s / (math.sqrt(J0) * mf(s))
    lo, hi = 1e-300, s1
    for _ in range(400):
        mid = math.sqrt(lo * hi)
        if Df(mid) <= dl and (1 - tau) * Lam(mid) >= n / 2: lo = mid
        else: hi = mid
    s0 = float('%.2g' % _floor_sig(lo * 0.9999, 2))
    return J0, s1, s0, sA


def asymptotic(nu, c_top, n):
    """the constant of Corollary 8:  [nu/(64 q_n)]^(n/(n+2)) [c_{n+2}/(2 n!)]^(2/(n+2))   (lower enclosure)"""
    qn = X(Fr(n, n + 2)) * (Iv(2) / (n + 2)) ** X(Fr(2, n))
    return ((X(nu) / (64 * qn)) ** X(Fr(n, n + 2)) * (X(c_top) / (2 * math.factorial(n))) ** X(Fr(2, n + 2)))


def run():
    res = {}
    STD = dict(tau=Fr(1, 10), Ko=100, delta=Fr(1, 4), tauW=Fr(1, 13))

    def do(name, T, P0, n, c_top=None, upper=None):
        P = dict(P0); Tf = {k: (T[k].f()[1] if isinstance(T[k], Iv) else float(Fr(T[k]))) for k in T}
        J0, s1, s0, sA = find_params(Tf, P, n); P.update(J0=as_fr(J0), sigma1=as_fr(s1), sigma0=as_fr(s0), sigma0_A=as_fr(sA))
        r = certify(T, P, n); r['terrain'] = Tf; r['params'] = {k: float(Fr(v)) for k, v in P.items() if k != 'theorem3'}
        if c_top is not None:
            r['c_top'] = float(c_top); r['asymptotic_lower'] = asymptotic(2 - Fr(T['phi_max']) / 2, c_top, n).f()[0]
        if upper is not None: r['upper_const'] = upper
        res[name] = r; return r

    N = 400 if QUICK else 2000
    # ---- 1. the flat-top pendulum V = (4/3) cos z - (1/12) cos 2z (n = 4, c6 = 4), weight psi = -V'
    Tf = terrain_trig({1: Fr(4, 3), 2: Fr(-1, 12)}, 4, N); assert Tf['c_top'] == 4 and Tf['phi_max'] == Fr(8, 3)
    C2closed = Iv(Fr(1000, 243)) * Iv(Fr(3, 8)).sqrt(); assert C2closed <= Tf['C2'] + Fr(1, 1000)      # the closed form (1000/243) sqrt(3/8) of U3 is inside the enclosure
    T4 = dict(C2=Tf['C2'], G1=Tf['G1'], c1=1, phi_max=Tf['phi_max'], M4=Tf['M4'], G3=Tf['G3'], L=PI)
    upper4 = 0.75 * 4 ** (1 / 3)
    do('flat-top pendulum (n=4), psi = -V\'', T4, dict(STD, K=4000), 4, c_top=4, upper=upper4)
    do('flat-top pendulum (n=4), psi = -V\', delta = 1/2', T4, dict(STD, K=4000, delta=Fr(1, 2)), 4, c_top=4, upper=upper4)
    # ---- 2. the flat-top pendulum with the localised weight psi(z) = chi_4(z), chi_4(t) = t (1 - t^4)^2 on |t| <= 1 (r = 1), 2 pi-periodic:
    #         sin(z/2) >= (z/2)(1 - z^2/24) on [0, 1], so phi^(1/2) = sqrt(8/3) sin^2(z/2) >= sqrt(8/3) (z^2/4)(1 - z^2/24)^2 and phi >= (z^4/6)(1 - z^2/24)^4;
    #         psi^2 = z^2 (1 - z^4)^4 <= C2 phi^(1/2);  1 - psi' = 10 z^4 - 9 z^8 <= 10 z^4 <= c1 phi on |z| <= 1;  1 <= phi/phi(1) elsewhere, phi(1) >= (8/3)(23/48)^4.
    best = Dc(0); M = 200 if QUICK else 1000; r83 = Iv(Fr(8, 3)).sqrt()
    for i in range(M):
        z = Iv(X(Fr(i, M)).lo, X(Fr(i + 1, M)).hi); z2 = z * z; one = Iv(max(Dc(0), (1 - z2 * z2).lo), (1 - z2 * z2).hi)
        best = max(best, (4 * one ** 4 / (r83 * (1 - z2 / 24) ** 2)).hi)
    C2loc = up(Iv(best)); c1loc = up(mx(Iv(60) / (Iv(Fr(23, 24)) ** 4), 1 / (Iv(Fr(8, 3)) * Iv(Fr(23, 48)) ** 4)), 2)
    G1loc = up(Iv(Fr(64, 81)) / Iv(3).sqrt())                                                  # max chi_4 = 9^(-1/4) (8/9)^2 = (64/81)/sqrt 3
    T4l = dict(T4, C2=C2loc, G1=G1loc, c1=c1loc)
    do('flat-top pendulum (n=4), localised weight chi_4 (r=1)', T4l, dict(STD, K=40000), 4, c_top=4, upper=upper4)
    # ---- 3. a top of order 6:  V = (3/2) cos z - (3/20) cos 2z + (1/90) cos 3z,  phi = (2/5)(1 - cos z)^3 = (16/5) sin^6(z/2) <= z^6/20  (c8 = 36)
    T6t = terrain_trig({1: Fr(3, 2), 2: Fr(-3, 20), 3: Fr(1, 90)}, 6, N); assert T6t['c_top'] == 36 and T6t['phi_max'] == Fr(16, 5)
    T6 = dict(C2=T6t['C2'], G1=T6t['G1'], c1=1, phi_max=T6t['phi_max'], M4=T6t['M4'], G3=T6t['G3'], L=PI)
    beta6 = 36 * 15 / (720 * 8); upper6 = 2 * (1 + 2 / 6) * (6 * beta6 / 8) ** (2 / 8)
    do('order-6 pendulum (n=6), psi = -V\'', T6, dict(STD, K=4000), 6, c_top=36, upper=upper6)
    # ---- 4. back to n = 2: the pendulum (class (F_2) of U3), with the main term of Theorem 3 of U3 (c_X = 0.13629) and with Theorem 13 at n = 2
    Tp = dict(C2=2, G1=1, c1=1, phi_max=2, M4=1, G3=1, L=PI)
    do('pendulum (n=2), main term of Theorem 3 of U3 (c_X)', Tp, dict(STD, K=400, theorem3=True), 2, c_top=1, upper=1.0)
    do('pendulum (n=2), Theorem 13 of U3 at n = 2', Tp, dict(STD, K=400), 2, c_top=1, upper=1.0)
    json.dump(res, open('out/u5_constants%s.json' % ('_quick' if QUICK else ''), 'w'), indent=1, default=str)
    print('%-56s %2s %7s %7s %6s %8s %8s %8s %9s %8s %9s %10s %8s %8s %6s' % ('potential / weight', 'n', 'C2', 'G1', 'c1', 'P_n', 'c_n', 'omega_o', 'J0', 'sigma1', 'sigma0', 'sigma0(A)', 'c_tot', 'c', "C'"))
    for name, r in res.items():
        t = r['terrain']
        print('%-56s %2d %7.4f %7.4f %6.2f %8.4f %8.5f %8.4f %9.2e %8.1e %9.1e %10.1e %8.5f %8.5f %6.3f' % (name[:56], r['n'], t['C2'], t['G1'], t['c1'], r['P_n'], r['c_n'], r['omega_o'], r['J0'], r['sigma1'], r['sigma0'], r['sigma0_routeA'], r['c_total'], r['c'], r['C_prime']))
    print('  all states, sigma <= sigma0:   g >= c_tot sigma^((n-2)/(n+2)) / Lambda^(n/(n+2)) >= c sigma^((n-2)/(n+2)) / (ln(1/sigma) + C\')^(n/(n+2)),   c_tot = (1 - delta) c_n')
    print('  sigma0: route B (remainder against the information, Lemma 4);  sigma0(A): route A (only the parts of U3: inside J < J_max <= J0)')
    print('  outside states (Gamma >= Ko M4 sigma^2), sigma <= sigma1:   g >= omega_o c_n sigma^((n-2)/(n+2)) / Lambda^(n/(n+2))')
    print('\n%-66s %10s %12s %14s' % ('', 'c_top', 'asymptotic', 'upper (U-A)'))
    for name, r in res.items():
        print('%-66s %10.4g %12.5f %14.5f    terrain: phi_max %.4f  M4 %.4f  G3 %.4f' % (name[:66], r['c_top'], r['asymptotic_lower'], r['upper_const'], r['terrain']['phi_max'], r['terrain']['M4'], r['terrain']['G3']))
    print('  asymptotic:  liminf l^(n/(n+2)) sigma^(-(n-2)/(n+2)) inf g >= [nu/(64 q_n)]^(n/(n+2)) [c_top/(2 n!)]^(2/(n+2));   upper: inf g <= upper sigma^((n-2)/(n+2)) (Gaussian, Theorem U-A)')
    # n = 2 check of the asymptotic formula: sqrt(nu c4)/8
    a2 = asymptotic(Fr(1), Fr(1), 2); assert abs(a2.f()[0] - 0.125) < 1e-12
    print('  check: n = 2, nu = 1, c4 = 1 gives %.6f = 1/8' % a2.f()[0])
    print('ALL U5 CONSTANTS CERTIFIED')
    return res


if __name__ == '__main__':
    run()
