"""Stage U5: a fast evaluator for the signed combs D2s of stage U4 (new code; it shares nothing with the evaluators of stages U2-U4).

State (coordinates v = (z+p)/sqrt2, w = (z-p)/sqrt2;  c = Lt/Lw <= 1, 0 <= s <= 1, S = Lv^2 + tv^2):
    rho = N_v(0, Lv^2) N_w(0, Lw^2)  -  s c N_v(0, Lv^2) N_w(0, Lt^2)  +  sum_j w_j N_v(mu_j, tau^2) N_w(0, Lt^2),
    w_j = c d N(j d; 0, S),   mu_j = j d Lv^2/S,   tau^2 = tv^2 Lv^2/S          (>= 0 everywhere; total mass 1 + c(1 - s) up to exp(-2 pi^2 S/d^2)).
With tv = sigma/k0^3, d = 2 pi sigma/k0, s = 1 this is exactly the harmonic comb of stages U2/U3 (Poisson summation).

After the blur the density is  rho_s = a(v) A(w) + (T(v) - s c a(v)) Bt(w)  (three separable groups), so everything is cheap:
  * v: the uniform midpoint grid with step h = d'/n_per (d' = d Lv^2/S the tooth spacing) is grouped into blocks of one period; the block sums B_j are smooth
       in j on the scale sqrt(Lv^2 + sigma^2)/d', and sum_j B_j is replaced by the trapezoid rule over every m-th block (m = 1: the plain global rule);
       the symmetry (v, w) -> (-v, -w) halves the work;
  * w: Gauss-Legendre panels;
  * N = E[s_p (E[f0(X_z)|Y] - f0(Y_z))] (two payments: sigma J g = 2A + N) through the Taylor expansion at the observed point,
       E_k[f0(X_z)] - f0(y) = sum_{q>=1} phi^(q-1)(y)/q! E_k[(X_z - y)^q]   (X_z - y is Gaussian with mean d_k = O(sigma) and variance P_k <= sigma^2, so the series
       converges like (8 sigma)^q/q!; no cancellation), with the Gaussian moments summed over the teeth separately in v and w.
Potentials: phi = alpha (1 - cos z)^m (TopPot; m = 1 pendulum, m = 2 flat-top pendulum, m = 3 order-6 pendulum) and phi = c z^n/n! (PolyPot)."""
import math
import numpy as np

S2 = math.sqrt(2.0)
_GLx, _GLw = np.polynomial.legendre.leggauss(10)


class TopPot:
    """phi = alpha (1 - cos z)^m = alpha 2^m sin^(2m)(z/2);  derivatives by the rule d/dz s^a c^b = (a/2) s^(a-1) c^(b+1) - (b/2) s^(a+1) c^(b-1)  (s = sin(z/2), c = cos(z/2))"""

    def __init__(self, alpha, m, name='', Q=9):
        self.name = name; self.alpha = alpha; self.m = m; self.n = 2 * m; self.c_top = alpha * math.factorial(2 * m) / 2 ** m
        t = {(2 * m, 0): alpha * 2 ** m}; self.terms = [t]
        for _ in range(Q):
            u = {}
            for (a, b), cf in t.items():
                if a > 0: u[(a - 1, b + 1)] = u.get((a - 1, b + 1), 0.0) + cf * a / 2
                if b > 0: u[(a + 1, b - 1)] = u.get((a + 1, b - 1), 0.0) - cf * b / 2
            t = u; self.terms.append(t)

    def dphi(self, z, Q):
        s = np.sin(z / 2); c = np.cos(z / 2); out = []
        for t in self.terms[:Q]:
            r = 0.0
            for (a, b), cf in t.items(): r = r + cf * s ** a * c ** b
            out.append(r)
        return out

    def phi(self, z): return self.alpha * 2 ** self.m * np.sin(z / 2) ** (2 * self.m)


class PolyPot:
    """phi = c z^n/n!  (V = -z^2/2 + c z^(n+2)/(n+2)!)"""

    def __init__(self, c, n, name=''):
        self.name = name; self.c_top = c; self.n = n

    def dphi(self, z, Q):
        return [self.c_top * z ** (self.n - q) / math.factorial(self.n - q) if q <= self.n else 0.0 * z for q in range(Q)]

    def phi(self, z): return self.c_top * z ** self.n / math.factorial(self.n)


def flat(): return TopPot(2 / 3, 2, 'flat-top pendulum (c6=4)')
def pendulum(): return TopPot(1.0, 1, 'pendulum')
def order6(): return TopPot(2 / 5, 3, 'order-6 pendulum (c8=36)')


def unpack(x, sigma):
    d, tv, Lv, Lw = (math.exp(q) * sigma for q in (x[0], x[1], x[2], x[4])); Lt = Lw / (1 + math.exp(-x[3])); s = 1 / (1 + math.exp(-x[5]))
    return d, tv, Lv, Lt, Lw, s


def u2_comb_x(k0, ell, M, eta, sigma):
    """the parameters that reproduce the harmonic comb (k0, ell, M, eta) of stage U2 exactly"""
    Lw = M * ell; Lv = eta * ell; Lp = 1 / math.sqrt(1 / Lw ** 2 + 1 / ell ** 2); r = Lp / Lw
    return [math.log(2 * math.pi / k0), math.log(1 / k0 ** 3), math.log(Lv / sigma), math.log(r / (1 - r)), math.log(Lw / sigma), 30.0]


def _npdf(x, var): return np.exp(-x * x / (2 * var)) / np.sqrt(2 * math.pi * var)


def _w_nodes(St, Sw, Lt, s):
    sd_t, sd_w = math.sqrt(St), math.sqrt(Sw); bp = [0.0] + [q * sd_t for q in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.5, 7.5)]
    if s > 0.5 and s < 1 - 1e-12:
        e = sd_t * math.sqrt(2 * (1 - s)); bp += [e, 3 * e]                                    # the scale of the background near w = 0 between the teeth
    x = max(bp)
    while x < 8.5 * sd_w: x *= 1.5; bp.append(min(x, 8.5 * sd_w))
    bp = sorted(set([b for b in bp if b < 8.5 * sd_w] + [8.5 * sd_w])); nodes = []; wts = []
    for a, b in zip(bp[:-1], bp[1:]):
        if b - a < 1e-14 * sd_w: continue
        nodes.append(0.5 * (a + b) + 0.5 * (b - a) * _GLx); wts.append(0.5 * (b - a) * _GLw)
    wp = np.concatenate(nodes); ww = np.concatenate(wts); return np.concatenate([-wp[::-1], wp]), np.concatenate([ww[::-1], ww])


def comb_eval(x, sigma, pot, q=6.0, hdiv=3.5, Q=8, maxgrid=4000000):
    """all the quantities of the proofs for the signed comb with parameters x = (ln d/sigma, ln tv/sigma, ln Lv/sigma, logit(Lt/Lw), ln Lw/sigma, logit s)"""
    d, tv, Lv, Lt, Lw, s = unpack(x, sigma); s2 = sigma * sigma; c = Lt / Lw
    S = Lv * Lv + tv * tv; dp = d * Lv * Lv / S; tau2 = tv * tv * Lv * Lv / S                    # tooth spacing and tooth variance (in v)
    Sv = Lv * Lv + s2; ts2 = tau2 + s2; Sw = Lw * Lw + s2; St = Lt * Lt + s2
    # ---- v grid: blocks of one period, every m-th block
    n_per = max(1, int(math.ceil(hdiv * dp / math.sqrt(ts2)))); h = dp / n_per
    m = max(1, int(math.floor(math.sqrt(Sv) / (q * dp)))); kmax = int(math.ceil(8.0 * math.sqrt(Sv) / (m * dp)))
    if (kmax + 1) * n_per > 400000: raise ValueError('grid too large')
    off = (np.arange(n_per) + 0.5) * h - dp / 2                                                  # midpoints, symmetric in the block
    jb = m * np.arange(0, kmax + 1); v = (jb[:, None] * dp + off[None, :]).ravel()
    wv = np.repeat(np.where(jb == 0, 1.0, 2.0) * m * h, n_per)                                   # block 0 once, the others twice (mirror image)
    # ---- the teeth near each v
    Jn = int(math.ceil(9.5 * math.sqrt(ts2) / dp + 0.5))
    if (2 * Jn + 1) * len(v) > 4000000: raise ValueError('too many overlapping teeth')
    jj = np.repeat(jb, n_per)[:, None] + np.arange(-Jn, Jn + 1)[None, :]
    wj = c * d * _npdf(jj * d, S); dvj = v[:, None] - jj * dp; Tj = wj * _npdf(dvj, ts2); shr = -s2 / ts2 * dvj                 # shr = m_v - v for tooth j
    Q1 = Q + 1; G_t = [(Tj * shr ** r).sum(1) for r in range(Q1)]; T = G_t[0]; dT = (-(dvj / ts2) * Tj).sum(1)
    a = _npdf(v, Sv); da = -(v / Sv) * a; shr_a = -s2 / Sv * v; G_a = [a * shr_a ** r for r in range(Q1)]
    # ---- w grid
    w, ww = _w_nodes(St, Sw, Lt, s)
    if len(v) * len(w) > maxgrid: raise ValueError('grid too large')                             # (memory: about 40 arrays of this size)
    A = _npdf(w, Sw); Bt = _npdf(w, St); dA = -(w / Sw) * A; dBt = -(w / St) * Bt
    bv = T - s * c * a; dbv = dT - s * c * da
    rho = a[:, None] * A[None, :] + bv[:, None] * Bt[None, :]
    rv = da[:, None] * A[None, :] + dbv[:, None] * Bt[None, :]; rw = a[:, None] * dA[None, :] + bv[:, None] * dBt[None, :]
    W2 = wv[:, None] * ww[None, :]; mass = float((rho * W2).sum()); minrho = float(rho.min())
    sv = rv / rho; sw = rw / rho; wt = rho * W2
    A_ = s2 * float((wt * sw * sw).sum()) / mass; B_ = s2 * float((wt * sv * sv).sum()) / mass; J = A_ + B_
    Jp = 0.5 * s2 * float((wt * (sv - sw) ** 2).sum()) / mass
    yz = (v[:, None] + w[None, :]) / S2; dph = pot.dphi(yz, Q); ph = dph[0]
    Gam = s2 * float((wt * (0.5 * ph * sv * sv + (2 - 0.5 * ph) * sw * sw)).sum()) / mass; N0 = 0.5 * s2 * float((wt * ph * sv * sv).sum()) / mass
    # ---- Delta rho = sum_k rho_k (E_k f0(X_z) - f0(y)) by the Taylor expansion; groups: wide (a, A), negative (-s c a, Bt), teeth (T_j, Bt)
    Pw_w = Lw * Lw * s2 / Sw; Pw_t = Lt * Lt * s2 / St; Pv_a = Lv * Lv * s2 / Sv; Pv_t = tau2 * s2 / ts2
    groups = [(G_a, A, -s2 / Sw * w, 0.5 * (Pv_a + Pw_w), 1.0), (G_a, Bt, -s2 / St * w, 0.5 * (Pv_a + Pw_t), -s * c), (G_t, Bt, -s2 / St * w, 0.5 * (Pv_t + Pw_t), 1.0)]
    Dr = np.zeros_like(rho); fact = [math.factorial(i) for i in range(Q1 + 1)]; dfac = lambda i: 1.0 if i <= 0 else float(np.prod(np.arange(i, 0, -2)))
    for G, Wf, dw, P, sign in groups:
        dwp = [dw ** r for r in range(Q1)]
        # D_mm(v, w) = sum_r C(mm, r) G_r(v) dw^(mm - r)   ( = sum_k vfac_k (dv_k + dw)^mm )
        Dm = [sum(math.comb(mm, r) * G[r][:, None] * dwp[mm - r][None, :] for r in range(mm + 1)) for mm in range(Q1)]
        for qq in range(1, Q + 1):
            Mq = 0.0
            for i in range(0, qq + 1, 2): Mq = Mq + math.comb(qq, i) * dfac(i - 1) * P ** (i // 2) * 2.0 ** (-(qq - i) / 2) * Dm[qq - i]
            Dr += sign * dph[qq - 1] / fact[qq] * Mq * Wf[None, :]
    sp = (sv - sw) / S2; N = float((W2 * sp * Dr).sum()) / mass
    sJg = 2 * A_ + N
    ja = np.arange(-int(math.ceil(9.5 * math.sqrt(S) / d)) - 1, int(math.ceil(9.5 * math.sqrt(S) / d)) + 2); wja = c * d * _npdf(ja * d, S); Wt = float(wja.sum())
    mass_exact = 1 - s * c + Wt                                                                # exact mass of the state (Wt = c up to exp(-2 pi^2 S/d^2))
    var_v = (Lv * Lv * (1 - s * c) + float((wja * (tau2 + (ja * dp) ** 2)).sum())) / mass_exact; var_w = (Lw * Lw - s * c * Lt * Lt + Wt * Lt * Lt) / mass_exact
    var_z = 0.5 * (var_v + var_w)
    return dict(g=sJg / (sigma * J), sJg=sJg, J=J, A=A_, B=B_, Jp=Jp, N=N, Gamma=Gam, N0=N0, g_m=2 * A_ / (sigma * J), g_c=N / (sigma * J), var_z=var_z,
                mass_ratio=mass / mass_exact, min_rho=minrho, grid=(len(v), len(w)), m=m, n_per=n_per, blocks=kmax + 1,
                d=d / sigma, tv=tv / sigma, Lv=Lv / sigma, Lt=Lt / sigma, Lw=Lw / sigma, s=s)


def gauss_floor(pot, sigma, vmax):
    """the smallest gap over the aligned line Gaussians (a = 0, variance b along w): closed form of Lemma G of stage U2, g = (2 sigma^2 + m b/2)/(sigma (b + 2 sigma^2)),
    m = E[phi(X_z)], X_z ~ N(0, b/2)"""
    from scipy.optimize import minimize_scalar
    xg, wg = np.polynomial.hermite_e.hermegauss(160); wg = wg / math.sqrt(2 * math.pi)
    f = lambda lb: (2 * sigma ** 2 + 0.5 * float(wg @ pot.phi(math.sqrt(math.exp(lb) / 2) * xg)) * math.exp(lb)) / (sigma * (math.exp(lb) + 2 * sigma ** 2))
    r = minimize_scalar(f, bounds=(math.log(sigma ** 2), math.log(2 * vmax)), method='bounded', options={'xatol': 1e-11}); return r.fun, math.exp(r.x)


def gauss_gap(pot, sigma, a, b):
    """aligned Gaussian with variances (a, b) along (v, w): g = [2 sigma^2 + 2a + (m/2)(b - a)]/(sigma (a + b + 2 sigma^2)), m = E phi(X_z), X_z ~ N(0, (a+b)/2)"""
    xg, wg = np.polynomial.hermite_e.hermegauss(160); wg = wg / math.sqrt(2 * math.pi); m = float(wg @ pot.phi(math.sqrt((a + b) / 2) * xg))
    return (2 * sigma ** 2 + 2 * a + m / 2 * (b - a)) / (sigma * (a + b + 2 * sigma ** 2))
