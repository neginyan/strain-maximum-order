"""Stage U3: the constants of the theorems for class (F2), by interval arithmetic (computer-assisted part of the proof).

Class (F2):  0 <= phi = 1 + V'' <= phi_max < 4,  |V''''| <= M4,  |V'''| <= G3,  and a weight psi in C^1 with
             |psi| <= G1,  psi^2 <= C2 phi,  1 - psi' <= c1 phi          (psi = -V', c1 = 1: the case of the instruction).
States:      E|X| < infinity,  Var(X_z) <= L^2.
Every inequality below is checked with outward rounding (iv.py: the interval library of the repository of paper L, copied unchanged from the FK code).
The terrain constants are *inputs* (assumed upper bounds), so they enter as exact numbers; for the family V_b they are themselves enclosed from above
by subdividing cos z in [-1, 1] (sup_family).

python3 u3_constants.py [quick]      writes out/u3_constants.json and prints the table"""
import json, math, sys
from decimal import Decimal as Dc
from fractions import Fraction as Fr
import iv
from iv import Iv

QUICK = len(sys.argv) > 1 and sys.argv[1] == 'quick'


def X(x):
    """exact rational input -> interval"""
    if isinstance(x, Iv): return x
    return Iv(Fr(x)) if not isinstance(x, Fr) else Iv(x)


def up(x, digits=4):
    """a rational upper bound of the interval x with the given number of decimals"""
    q = Dc(10) ** -digits; v = (x.hi / q).to_integral_value(rounding='ROUND_CEILING') * q
    return Fr(str(v))


def mx(a, b): return a if a.hi >= b.hi else b          # an interval whose upper end is the larger upper end (used only for upper bounds)
def mn(a, b): return a if a.lo <= b.lo else b          # used only for lower bounds


# ------------------------------------------------------------------ enclosures of the terrain constants of V_b = (1-4b) cos z + b cos 2z
def sup_family(b, N=2000, ratio=True):
    """certified upper bounds of phi_max, M4, G1 = sup|V'|, G3 = sup|V'''|, C2 = sup V'^2/phi for -1/12 < b <= 1/4, as rationals rounded up.
    In c = cos z:  phi = (1-c)(1+4b+8bc),  V'''' = a c + 16b(2c^2-1),  V'^2 = (1-c^2)(a+4bc)^2,  V'''^2 = (1-c^2)(a+16bc)^2,
                   V'^2/phi = (1+c)(a+4bc)^2/(1+4b+8bc),   a = 1-4b."""
    b = Fr(b); a = 1 - 4 * b; A, B = X(a), X(b); best = dict(phi=Dc(0), V4=Dc(0), G1sq=Dc(0), G3sq=Dc(0), C2=Dc(0))
    for i in range(N):
        c = Iv(X(Fr(-1) + Fr(2 * i, N)).lo, X(Fr(-1) + Fr(2 * (i + 1), N)).hi)
        den = 1 + 4 * B + 8 * B * c
        if ratio: assert den > 0
        lin = A + 4 * B * c; lin3 = A + 16 * B * c; om = 1 - c; op = 1 + c
        # squares of intervals that may contain 0: use the tight square
        sq = lambda t: Iv(Dc(0) if (t.lo <= 0 <= t.hi) else min((t * t).lo, (t * t).hi), (t * t).hi)
        s2 = Iv(max(Dc(0), (om * op).lo), max(Dc(0), (om * op).hi))                       # 1 - c^2 = (1-c)(1+c) >= 0
        vals = dict(phi=(om * den).hi, V4=max(abs((A * c + 16 * B * (2 * sq(c) - 1)).lo), abs((A * c + 16 * B * (2 * sq(c) - 1)).hi)),
                    G1sq=(s2 * sq(lin)).hi, G3sq=(s2 * sq(lin3)).hi, C2=(Iv(max(Dc(0), op.lo), op.hi) * sq(lin) / den).hi if ratio else Dc(0))
        for k in best: best[k] = max(best[k], vals[k])
    P = lambda d: Iv(d)
    return dict(phi_max=up(P(best['phi'])), M4=up(P(best['V4'])), G1=up(P(best['G1sq']).sqrt()), G3=up(P(best['G3sq']).sqrt()), C2=up(P(best['C2'])), c4=1 + 12 * b)


# ------------------------------------------------------------------ the constants of the theorems
def certify(T, P, n=2, verbose=False):
    """T: terrain (C2, G1, c1, phi_max, M4, G3, L);  P: parameters (K, tau, Ko, delta, tauB, tauW, J0, sigma0).  Returns the certified constants;
    every 'assert' is an inequality used in the proof, checked with intervals.  n = 2: the full theorem.  n >= 4: only the main term (Theorem G)."""
    C2, G1, c1, pm, M4, G3, L = (X(T[k]) for k in ('C2', 'G1', 'c1', 'phi_max', 'M4', 'G3', 'L'))
    K, tau = X(P['K']), X(P['tau']); out = {}
    assert pm < 4; nu = 2 - pm / 2; G1sq = G1 * G1
    e3 = mx(Iv(2), pm / nu)                                                    # E[phi st_p^2] <= e3 Gamma
    assert nu * K >= 1
    lamK = (1 - 1 / (nu * K).sqrt()) ** 2 / 2 - c1 * e3 / K; assert lamK > 0
    s_hi = mx(2 * C2, G1sq / nu)                                              # S* <= s_hi Gamma
    out.update(nu=nu.f()[0], e3=e3.f()[1], lambda_K=lamK.f()[0], s_hi=s_hi.f()[1])
    if n == 2:
        d = 2 * C2 * nu - G1sq
        if G1sq <= C2 * nu: P2 = C2 * C2 / d                                  # interior maximum of a(2 C2 (1 - nu a) + G1^2 a) on [0, 1/nu]
        elif G1sq >= C2 * nu: P2 = G1sq / (nu * nu)                           # maximum at a = 1/nu
        else: assert d > 0; P2 = C2 * C2 / d                                  # the unconstrained maximum is always an upper bound
        cX = lamK / ((1 + 1 / (nu * K)) * (8 * P2).sqrt())
        out.update(P2=P2.f()[1], c_X=cX.f()[0], c_X_asymptotic_sqrt_nu_c4_over_32=None)
    else:
        e = Fr(2, n); x_ = X(Fr(n, n + 2)); qn = x_ * (Iv(2) / (n + 2)) ** X(e)             # max_x x (1 - x)^(2/n)
        Pn = C2 * Iv(2) ** X(e) * qn / nu + G1sq / (nu * nu * K ** X(1 - e))
        cn = (lamK * lamK / (8 * Pn)) ** X(Fr(n, n + 2)) / (1 + 1 / (nu * K))
        Gam2 = mn((G1sq / (2 * iv.E * tau * C2)) ** X(Fr(n, 2)) / 2, nu / (2 * iv.E * tau))   # case 2: S* > G1^2/(e tau)  =>  Gamma > Gam2
        out.update(P_n=Pn.f()[1], c_n=cn.f()[0], Gamma_2=Gam2.f()[0], n=n)
        if 'sigma1' in P:                                                      # range in which the three-case minimum is the first term
            s1 = X(P['sigma1']); l1 = (1 / s1).ln(); Lam_low = (2 * l1 + (2 * L * L).ln() + (1 / tau).ln()) / (1 - tau); assert Lam_low >= 1
            pw = X(Fr(n - 2, n + 2)); assert cn * s1 ** pw * s1 * (K + 1 / nu) <= 1; assert cn * s1 ** pw * 2 * s1 <= Gam2
            out.update(sigma1=float(Fr(P['sigma1'])))
            if 'Ko' in P:
                Ko = X(P['Ko']); om_o = 1 - (e3 / Ko).sqrt() - Iv(30).sqrt() / (6 * Ko); assert om_o > 0
                out.update(K_o=float(Fr(P['Ko'])), omega_o=om_o.f()[0], c_outside=(om_o * cn * (1 - tau) ** X(Fr(n, n + 2))).f()[0])
        return out
    # ---- outside:  Gamma >= Ko M4 sigma^2  =>  sigma J g >= om_o Gamma        (Theorem U-R of stage U2)
    Ko = X(P['Ko']); om_o = 1 - (e3 / Ko).sqrt() - Iv(30).sqrt() / (6 * Ko); assert om_o > 0
    # ---- inside:   Gamma < G sigma^2, G = Ko M4
    tB, tW, J0, s0, dl = X(P['tauB']), X(P['tauW']), X(P['J0']), X(P['sigma0']), X(P['delta'])
    G = Ko * M4; l0 = (1 / s0).ln()
    S_min = G * mn(2 * C2, G1sq / nu); cB = (G1sq / (tB * S_min)).ln()
    assert s_hi * G * s0 * s0 * iv.E * tB <= G1sq                              # S_max(a) sigma^2 lies where h_tauB increases
    XB = 2 * l0 + cB; assert XB > 1                                           # J_max increases on (0, sigma0]
    RO = G * (8 * P2 * XB / (1 - tB)).sqrt()
    Bmax = ((G / nu).sqrt() * s0 + (2 * s0 * RO + 2 * c1 * e3 * G * s0 * s0).sqrt()) ** 2
    Jmax = G / nu * s0 * s0 + Bmax; assert Jmax <= J0
    # ---- small information:  J <= J0  =>  |E2 + R'| <= delta Gamma
    assert 2 * J0 < 1; assert J0 * tW * tW.exp() < 1
    al0 = (1 - 2 * J0) / (2 * L * L)
    Xi2 = J0 * ((1 / (tW * J0)).ln() / (1 - tW) + 1); Xi = Xi2.sqrt()
    t1 = Xi2 * M4 / (4 * dl * al0); t2 = Xi * G3 / (2 * al0.sqrt()); t3 = Iv(15).sqrt() / 6 * M4 * J0.sqrt() / al0
    assert t1 + t2 + t3 <= dl * nu
    # ---- main term: the three-case minimum is c_X/sqrt(Lambda) for sigma <= sigma0
    Lam_low = (2 * l0 + (2 * L * L).ln() + (1 / tau).ln()) / (1 - tau); assert Lam_low >= 1
    assert s0 * (K + 1 / nu) * cX <= 1; assert s0 * 2 * iv.E * tau * s_hi * cX <= G1sq
    Cp = ((2 * (L * L + s0 * s0)).ln() + (1 / tau).ln()) / 2
    # part (a) of the theorem (states outside): range sigma <= sigma1
    s1f = min(1e-2, 0.999 / ((float(Fr(P['K'])) + 1 / nu.f()[0]) * cX.f()[1]), 0.999 * G1sq.f()[0] / (2 * math.e * float(Fr(P['tau'])) * s_hi.f()[1] * cX.f()[1])); s1 = X(as_fr(float('%.2g' % _floor_sig(s1f, 2))))
    Lam1 = (2 * (1 / s1).ln() + (2 * L * L).ln() + (1 / tau).ln()) / (1 - tau); assert Lam1 >= 1; assert s1 * (K + 1 / nu) * cX <= 1; assert s1 * 2 * iv.E * tau * s_hi * cX <= G1sq
    Cp1 = ((2 * (L * L + s1 * s1)).ln() + (1 / tau).ln()) / 2
    out.update(sigma1=s1.f()[1], C_prime_a=Cp1.f()[1], c_outside=(om_o * cX * ((1 - tau) / 2).sqrt()).f()[0])
    ctot = mn(om_o, 1 - dl) * cX; c = ctot * ((1 - tau) / 2).sqrt()
    out.update(K_o=float(Fr(P['Ko'])), omega_o=om_o.f()[0], G=G.f()[1], R_O=RO.f()[1], B_max=Bmax.f()[1], J_max=Jmax.f()[1], J0=float(Fr(P['J0'])),
               alpha0=al0.f()[0], Xi=Xi.f()[1], bracket=[t1.f()[1], t2.f()[1], t3.f()[1]], bracket_sum=(t1 + t2 + t3).f()[1], delta_nu=(dl * nu).f()[0],
               sigma0=float(Fr(P['sigma0'])), c_total=ctot.f()[0], c=c.f()[0], C_prime=Cp.f()[1], main_term_const=(cX * ((1 - tau) / 2).sqrt()).f()[0])
    return out


# ------------------------------------------------------------------ floating-point search for J0 and sigma0 (then certified above)
def as_fr(x):
    return Fr(Dc(repr(x)))


def _floor_sig(x, n):
    e = math.floor(math.log10(x)) - (n - 1); return math.floor(x / 10 ** e) * 10 ** e


def find_J0_sigma0(Tf, P):
    C2, G1, c1, pm, M4, G3, L = (Tf[k] for k in ('C2', 'G1', 'c1', 'phi_max', 'M4', 'G3', 'L'))
    Ko, dl, tB, tW = (float(Fr(P[k])) for k in ('Ko', 'delta', 'tauB', 'tauW')); nu = 2 - pm / 2; e3 = max(2, pm / nu); G1sq = G1 * G1
    d = 2 * C2 * nu - G1sq; P2 = C2 * C2 / d if (d > 0 and G1sq <= C2 * nu) else G1sq / nu ** 2

    def bracket(J0):
        al = (1 - 2 * J0) / (2 * L * L); Xi2 = J0 * (math.log(1 / (tW * J0)) / (1 - tW) + 1)
        return Xi2 * M4 / (4 * dl * al) + math.sqrt(Xi2) * G3 / (2 * math.sqrt(al)) + math.sqrt(15) / 6 * M4 * math.sqrt(J0) / al
    lo, hi = 1e-30, 0.4
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if bracket(mid) <= dl * nu: lo = mid
        else: hi = mid
    J0 = float('%.3g' % _floor_sig(lo * 0.9999, 3))
    while bracket(J0) > dl * nu: J0 *= 0.999
    G = Ko * M4; S_min = G * min(2 * C2, G1sq / nu); cB = math.log(G1sq / (tB * S_min))

    def Jmax(s):
        XB = 2 * math.log(1 / s) + cB
        if XB <= 1: return float('inf')
        RO = G * math.sqrt(8 * P2 * XB / (1 - tB)); return G / nu * s * s + (math.sqrt(G / nu) * s + math.sqrt(2 * s * RO + 2 * c1 * e3 * G * s * s)) ** 2
    lo, hi = 1e-300, 1.0
    for _ in range(400):
        mid = math.sqrt(lo * hi)
        if Jmax(mid) <= J0: lo = mid
        else: hi = mid
    s0 = float('%.2g' % _floor_sig(lo * 0.9999, 2))
    return J0, s0




PI = iv.PI


def run():
    res = {}
    std = dict(K=400, tau=Fr(1, 10), Ko=100, delta=Fr(1, 4), tauB=Fr(1, 40), tauW=Fr(1, 13))          # the parameters of paper L (K, tau, delta, tau_B, tau_W)

    def do(name, T, P0, n=2):
        P = dict(P0)
        if n == 2:
            Tf = {k: (T[k].f()[1] if isinstance(T[k], Iv) else float(Fr(T[k]))) for k in T}
            J0, s0 = find_J0_sigma0(Tf, P); P['J0'] = as_fr(J0); P['sigma0'] = as_fr(s0)
        r = certify(T, P, n=n); r['terrain'] = {k: (T[k].f()[1] if isinstance(T[k], Iv) else float(Fr(T[k]))) for k in T}
        r['params'] = {k: float(Fr(v)) for k, v in P.items()}; res[name] = r; return r

    # ---- 1. the pendulum with the weight of paper L (psi = sin z): the constants of paper L must come back
    Tp = dict(C2=2, G1=1, c1=1, phi_max=2, M4=1, G3=1, L=PI)
    r = do('pendulum, psi = -V\' = sin z', Tp, std)
    cX = r['c_X']; print('pendulum: c_X = %.6f (paper L: 0.13629);  c_X sqrt(0.45) = %.6f (paper L: 0.0914);  P2 = %.6f (4/3)' % (cX, r['main_term_const'], r['P2']))
    assert abs(cX - 0.136295) < 1e-5 and abs(r['main_term_const'] - 0.09143) < 1e-5
    CL = ((2 * (PI * PI + X(Fr(1, 10000)))).ln() + Iv(20).ln()) / 2
    print('   C\' with the logarithm of paper L (ln 20): %.4f (paper L: 2.990);  with S* >= G1^2 A (ln 1/tau = ln 10), sigma <= sigma0: %.4f' % (CL.f()[1], r['C_prime']))
    res['pendulum_L_Cprime'] = CL.f()[1]
    # paper L's small-information bracket (J0 = 1.1e-4): 0.029653 + 0.086100 + 0.133667
    rl = certify(Tp, dict(std, Ko=100, J0=Fr(11, 100000), sigma0=Fr(1, 10 ** 9)))
    print('   bracket at J0 = 1.1e-4: %.6f + %.6f + %.6f = %.6f (paper L: 0.029653 + 0.086100 + 0.133667 = 0.249420)' % (*rl['bracket'], rl['bracket_sum']))
    assert abs(rl['bracket_sum'] - 0.249420) < 1e-5            # paper L rounds each term up
    res['pendulum_L_bracket'] = rl['bracket']
    # ---- 2. the pendulum with a localised weight psi_r(z) = r chi(z/r), chi(t) = t (1 - t^2)^2 on |t| <= 1 (2 pi-periodic), r = 1:
    #         psi^2 <= 2 phi (C2 = 2 = 2/c4), 1 - psi' <= c1 phi with c1 = 12/(r^2 (1 - r^2/12)), G1 = r max chi = (16/25)/sqrt5 r
    G1loc = up(Iv(Fr(16, 25)) / Iv(5).sqrt()); c1loc = up(Iv(12) / (1 - Iv(Fr(1, 12))), 3)
    do('pendulum, localised weight (r = 1)', dict(Tp, G1=G1loc, c1=c1loc), dict(std, K=20000))
    # ---- 3. cos(2z)/4 (exactly similar to the pendulum: z -> 2z); L = pi/2 is one period
    do('cos(2z)/4', dict(C2=Fr(1, 2), G1=Fr(1, 2), c1=1, phi_max=2, M4=4, G3=2, L=PI / 2), std)
    # ---- 4. the family V_b
    for b in ([Fr(1, 12), Fr(-1, 16)] if QUICK else [Fr(1, 12), Fr(-1, 24), Fr(-1, 16), Fr(-3, 40)]):
        S = sup_family(b, N=400 if QUICK else 2000); T = dict(C2=S['C2'], G1=S['G1'], c1=1, phi_max=S['phi_max'], M4=S['M4'], G3=S['G3'], L=PI)
        r = do('V_b, b = %s (c4 = %s)' % (b, 1 + 12 * b), T, std); r['c4'] = float(1 + 12 * b)
    # ---- 5. the flat-top pendulum (n = 4): main term only.  V'^2 <= C2 phi^(1/2), C2 = (1000/243) sqrt(3/8);  |V'| = |sin z| (4 - cos z)/3
    C2f = up(Iv(Fr(1000, 243)) * Iv(Fr(3, 8)).sqrt()); Sf = sup_family(Fr(-1, 12), N=400 if QUICK else 2000, ratio=False)      # G1 = sup|V'| = sup |sin z|(4 - cos z)/3
    do('flat-top pendulum (n = 4, main term)', dict(C2=C2f, G1=Sf['G1'], c1=1, phi_max=Sf['phi_max'], M4=Sf['M4'], G3=Sf['G3'], L=PI), dict(K=4000, tau=Fr(1, 10), sigma1=Fr(1, 100), Ko=100), n=4)
    json.dump(res, open('out/u3_constants%s.json' % ('_quick' if QUICK else ''), 'w'), indent=1, default=str)
    print('\n%-36s %5s %7s %6s %6s %7s %8s %9s %8s %8s %8s %8s %8s %7s' % ('potential / weight', 'c4', 'C2', 'G1', 'phimx', 'P2', 'c_X', 'sqrt(nu c4/32)', 'omega_o', 'c_total', 'sigma1', 'J0', 'sigma0', "C'"))
    for name, r in res.items():
        if not isinstance(r, dict) or 'c_X' not in r: continue
        t = r['terrain']; c4 = r.get('c4', 4.0 if name.startswith('cos(2z)') else 1.0); r['c4'] = c4; r['asymptotic_c_X'] = math.sqrt(r['nu'] * c4 / 32)
        print('%-36s %5.3g %7.4f %6.4f %6.4f %7.4f %8.5f %9.5f      %8.4f %8.5f %8.1e %8.2e %8.1e %7.3f' % (name[:36], c4, t['C2'], t['G1'], t['phi_max'], r['P2'], r['c_X'], r['asymptotic_c_X'], r['omega_o'], r['c_total'], r['sigma1'], r['J0'], r['sigma0'], r['C_prime']))
    print('   (g >= c_total/sqrt(Lambda) >= c/sqrt(ln(1/sigma) + C\'),  c = c_total sqrt((1-tau)/2);  outside states: sigma <= sigma1;  all states: sigma <= sigma0)')
    json.dump(res, open('out/u3_constants%s.json' % ('_quick' if QUICK else ''), 'w'), indent=1, default=str)
    r4 = res['flat-top pendulum (n = 4, main term)']
    print('\nflat-top pendulum, n = 4:  Gamma/(sigma J) >= c_4 sigma^(1/3)/Lambda^(2/3),  c_4 = %.5f  (P_4 = %.4f, lambda_K = %.4f);  outside {Gamma >= %g M4 sigma^2}: g >= %.5f sigma^(1/3)/(2 l + ...)^(2/3)'
          % (r4['c_n'], r4['P_n'], r4['lambda_K'], r4['K_o'], r4['c_outside']))
    print('ALL U3 CONSTANTS CERTIFIED')
    return res


if __name__ == '__main__':
    run()
