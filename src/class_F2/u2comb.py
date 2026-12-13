"""Stage U2: the comb (hidden-ripple) window evaluated from the definitions with a two-scale quadrature whose cost does not depend on sigma.

State (paper F's comb, the same state as u1/comb.py, written in harmonics instead of teeth; v = (z+p)/sqrt2, w = (z-p)/sqrt2):
  rho = N(v; Lv^2) [ N(w; Lw^2) + c N(w; Lp^2) sum_{n>=1} a_n cos(n k v) ],   k = k0/sigma, Lw = M ell, Lv = eta ell, 1/Lp^2 = 1/Lw^2 + 1/ell^2, c = Lp/Lw,
  a_n = 2 exp(-n^2/(2 k0^4))  (teeth of width sigma/k0^3; 'strip': a single harmonic a_1 = a <= 1).
Each harmonic is the real part of a Gaussian with the complex mean (i n k Lv^2, 0): after the blur it is
  c a_n e^{-n^2 kap^2/2} N(y_v; Lv^2 + sigma^2) N(y_w; Lp^2 + sigma^2) e^{i n Theta},  Theta = k' y_v + theta,  k' = k Lv^2/(Lv^2 + sigma^2),  kap = k' sigma sqrt(1 + sigma^2/Lv^2),
and posterior means/covariances follow by analytic continuation of the real formulas (V' is entire for all potentials used).
Two-scale quadrature: Gauss-Hermite in the slow variable y_v, uniform average over the phase theta (exact up to e^{-(k')^2 (Lv^2+sigma^2)/2}; we require k' sqrt(Lv^2+sigma^2) >= 8,
otherwise a dense trapezoid rule in y_v at theta = 0), composite Gauss-Legendre in y_w.
Everything is evaluated from the definitions of R, J, A, B, Gamma (no asymptotics)."""
import math
import numpy as np
from numpy.polynomial.legendre import leggauss
from u2core import gh, S2


def _w_nodes(scale_s, scale_L, ngl=10, span=8.5):
    e = [0, .5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8.5, 10, 12, 14.5, 17.5, 21]
    while e[-1] * scale_s < span * scale_L: e.append(e[-1] * 1.25)
    e = np.array(e) * scale_s; x, w = leggauss(ngl); xs, ws = [], []
    for a, b in zip(e[:-1], e[1:]):
        xs.append(0.5 * (b - a) * x + 0.5 * (a + b)); ws.append(0.5 * (b - a) * w)
    xs = np.concatenate(xs); ws = np.concatenate(ws)
    return np.concatenate([-xs[::-1], xs]), np.concatenate([ws[::-1], ws])


def _npdf(x, var):
    return np.exp(-0.5 * x * x / var) / math.sqrt(2 * math.pi * var)


def comb_eval(sigma, pot, k0, ell, M, eta, mode='comb', a=1.0, kappa=1.0, nv=24, nth=16, nq=8, ngl=10, fine=False, dense=False):
    if fine: nv, nth, nq, ngl = 40, 32, 14, 16
    Lw = M * ell; Lv = eta * ell; Lp = 1 / math.sqrt(1 / Lw ** 2 + 1 / ell ** 2); c = Lp / Lw; k = k0 / sigma
    Sv = Lv ** 2 + sigma ** 2; Sw0 = Lw ** 2 + sigma ** 2; Swp = Lp ** 2 + sigma ** 2; kp = k * Lv ** 2 / Sv; kap2 = k * k * Lv ** 2 * sigma ** 2 / Sv
    if mode == 'comb':
        ns = np.arange(1, 60); an = 2 * np.exp(-ns ** 2 / (2 * k0 ** 4))
    else:
        ns = np.array([1]); an = np.array([a])
    bn = c * an * np.exp(-ns ** 2 * kap2 / 2); keep = bn > 1e-19 * bn[0]; ns, bn = ns[keep], bn[keep]
    yw, ww = _w_nodes(math.sqrt(Swp), math.sqrt(Sw0), ngl)
    two_scale = kp * math.sqrt(Sv) >= 8 and not dense
    if two_scale:
        xv, wv = gh(nv); yv_nodes = xv * math.sqrt(Sv); th = 2 * math.pi * np.arange(nth) / nth
    else:
        h = 2 * math.pi / (kp * 24) if kp > 0 else math.sqrt(Sv) / 6; h = min(h, math.sqrt(Sv) / 6); m = int(math.ceil(8.5 * math.sqrt(Sv) / h))
        yv_nodes = np.arange(-m, m + 1) * h; wv = h * _npdf(yv_nodes, Sv); th = np.array([0.0])
    xq, wq = gh(nq)
    tv2 = Lv ** 2 * sigma ** 2 / Sv; tw0 = Lw ** 2 * sigma ** 2 / Sw0; twp = Lp ** 2 * sigma ** 2 / Swp
    P0 = _npdf(yw, Sw0)[None, None, :]; Pp = _npdf(yw, Swp)[None, None, :]; YW = yw[None, None, :]
    acc = dict(mass=0., I=0., A=0., B=0., top=0., N=0., strain=0., E2=0., S=0., Jp=0., N0=0.)
    nsb = ns[:, None, None, None]; bnb = bn[:, None, None, None]; sd0 = math.sqrt((tv2 + tw0) / 2); sdp = math.sqrt((tv2 + twp) / 2)
    chunk = max(1, int(2.5e5 / (len(ns) * len(th) * len(yw))))
    for i0 in range(0, len(yv_nodes), chunk):
        yv = yv_nodes[i0:i0 + chunk][:, None, None]; wvi = wv[i0:i0 + chunk][:, None, None]            # (NV, 1, 1)
        Th = kp * yv + th[None, :, None]                                  # (NV, nth, 1)
        Cn = bnb * Pp[None] * np.exp(1j * nsb * Th[None])                # (H, NV, nth, nw)
        gnv = -yv[None] / Sv + 1j * nsb * kp; g0v = -yv / Sv; g0w = -YW / Sw0; gpw = -YW / Swp
        Cr = Cn.real.sum(0); rho = P0 + Cr                                # (NV, nth, nw)
        Dv = P0 * g0v + (Cn * gnv).real.sum(0); Dw = P0 * g0w + Cr * gpw
        m0v = Lv ** 2 / Sv * yv; mnv = m0v[None] + 1j * nsb * kp * sigma ** 2; m0w = Lw ** 2 / Sw0 * YW; mpw = Lp ** 2 / Swp * YW
        Mv = P0 * m0v + (Cn * mnv).real.sum(0); Mw = P0 * m0w + Cr * mpw
        z0 = (m0v + m0w) / S2; zn = (mnv + mpw[None]) / S2
        EV0 = sum(wq_ * pot.f0(z0 + sd0 * x_) for x_, wq_ in zip(xq, wq))                    # E[f0(X_z)] per component, f0 = z + V'
        FV = P0 * EV0
        for x_, wq_ in zip(xq, wq): FV = FV + wq_ * (Cn * pot.f0(zn + sdp * x_)).real.sum(0)
        yz = (yv + YW) / S2; yp = (yv - YW) / S2
        sv = Dv / rho; sw = Dw / rho; sz = (sv + sw) / S2; sp = (sv - sw) / S2
        EXp = (Mv - Mw) / (S2 * rho); EXz = (Mv + Mw) / (S2 * rho); Ef0 = FV / rho
        sad = rho * (sz * (EXp - yp) + sp * (EXz - yz)); cur = rho * sp * (Ef0 - pot.f0(yz))    # f_top = f_saddle - (0, f0);  sigma J g = 2A + N, N = E[s_p (f0(X_z) - f0(Y_z))]
        ph = pot.phi(yz); sq = sv * sv + sw * sw
        # second derivative along z: W_zz = sigma^2 d_z^2 rho / rho
        gz0 = (g0v + g0w) / S2; gzn = (gnv + gpw[None]) / S2
        Hzz = P0 * (gz0 ** 2 - 0.5 * (1 / Sv + 1 / Sw0)) + (Cn * (gzn ** 2 - 0.5 * (1 / Sv + 1 / Swp))).real.sum(0)
        Wzz = sigma ** 2 * Hzz / rho
        f = wvi * ww[None, None, :] / len(th)
        acc['mass'] += (f * rho).sum(); acc['I'] += (f * rho * sq).sum(); acc['A'] += (f * rho * sw * sw).sum(); acc['B'] += (f * rho * sv * sv).sum()
        acc['top'] += (f * sad).sum(); acc['N'] += (f * cur).sum(); acc['strain'] += (f * rho * ((kappa - 1 + ph / 2) * sv * sv + (kappa + 1 - ph / 2) * sw * sw)).sum()
        acc['E2'] += (f * rho * sp * pot.V3(yz) * Wzz).sum(); acc['S'] += (f * rho * (2 * kappa - 2 + ph) * sp * sp).sum(); acc['Jp'] += (f * rho * sp * sp).sum()
        acc['N0'] += (f * rho * (kappa - 1 + ph / 2) * sv * sv).sum()
    ms = acc['mass']; s2 = sigma ** 2; J = s2 * acc['I'] / ms; A_ = s2 * acc['A'] / ms; N_ = acc['N'] / ms
    sJg = (kappa - 1) * J + 2 * A_ + N_                                  # sigma J g = 2A + N (paper L, Prop. 4), evaluated without the cancellation in 1 - R
    out = dict(sigma=sigma, k0=k0, ell=ell, M=M, eta=eta, Lw=Lw, Lv=Lv, mass=ms, J=J, A=A_, B=s2 * acc['B'] / ms, R=kappa - sJg / J, g=sJg / (sigma * J), N=N_,
               tweedie_defect=abs(J - acc['top'] / ms - 2 * A_) / J,
               Gamma=s2 * acc['strain'] / ms, E2=0.5 * sigma * sigma * acc['E2'] / ms, S=s2 * acc['S'] / ms, Jp=s2 * acc['Jp'] / ms, N0=s2 * acc['N0'] / ms,
               two_scale=bool(two_scale), harmonics=int(len(ns)), periods=kp * math.sqrt(Sv) / (2 * math.pi))
    out['rem'] = sJg - out['Gamma']; out['g_m'] = 2 * out['A'] / (sigma * J); out['g_c'] = N_ / (sigma * J)
    out['var_z'] = 0.5 * (Lv ** 2 + Lw ** 2)
    return out


# ------------------------------------------------------------------ leading-order (two-scale) formulas [derivation level]
def lo_parts(sigma, k0, ell, M, eta, a=2.0, n=2, cn=1.0):
    """paper F/M's leading-order formula with the curvature phi = cn z^n/n!  (n = 2: paper M's formula with c4 = cn; n = 4: moved to a flat top).
    W = a^2 k0^2 e^{-k0^2}/(2 sqrt2 M) (ripple information), b = (sigma/Lv)^2 (envelope information), CR = 1 + (sqrt2/8) a^2 e^{-k0^2} M.
    mismatch  L1 = 2 sigma^2 CR/Lw^2 / (sigma (W + b));
    curvature L2 = (1/(2 sigma (W + b))) * (cn/(n! 2^{n/2})) (n-1)!! [ W (Lv^2 + ell^2/2)^{n/2} + b Lw^n ]."""
    Lw = M * ell; Lv = eta * ell; W = a * a * k0 * k0 * math.exp(-k0 * k0) / (2 * S2 * M); b = (sigma / Lv) ** 2; CR = 1 + (S2 / 8) * a * a * math.exp(-k0 * k0) * M
    L1 = 2 * sigma * CR / (Lw ** 2 * (W + b)); dfact = math.prod(range(n - 1, 0, -2))
    L2 = cn * dfact / (math.factorial(n) * 2 ** (n / 2)) * (W * (Lv ** 2 + ell ** 2 / 2) ** (n / 2) + b * Lw ** n) / (2 * sigma * (W + b))
    return L1, L2
