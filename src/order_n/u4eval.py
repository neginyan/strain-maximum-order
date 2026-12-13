"""Stage U4: an independent evaluator (written for the check; it imports nothing from the code of stages U1-U3).

State: a (possibly signed) mixture of Gaussians  rho = sum_k w_k N(mu_k, C_k)  on phase space x = (z, p)  (must be a non-negative density).
Observer: Y = X + sigma Z.  For each component the posterior of X given Y = y is Gaussian, N(m_k(y), P_k), m_k = mu_k + C_k Sigma_k^-1 (y - mu_k),
P_k = C_k - C_k Sigma_k^-1 C_k, Sigma_k = C_k + sigma^2 I, so for a trigonometric potential every conditional expectation is in closed form:
  E_k[sin(j X_z) | y] = exp(-j^2 P_zz/2) sin(j m_z),   E_k[X_i sin(j X_z) | y] = m_i E_k[sin] + j P_iz exp(-j^2 P_zz/2) cos(j m_z).
The integral over Y is done on ONE global trapezoid grid in a chosen orthonormal frame (axes e1, e2 at angle theta in the (z, p) plane).
(Stage U2 used per-component grids, stage U3's combs a two-scale evaluator; this is a third, separate way.)

Potential: V(z) = sum_j c_j cos(j z) + q z^2/2 + eps z.   phi = 1 + V''.  Normalised top: V''(0) = -1.
f0(z) = z + V'(z);  E[f0(X_z)|y] - f0(y_z) is evaluated without cancellation (see f0_diff)."""
import math
import numpy as np

S2 = math.sqrt(2.0)
EV = np.array([1.0, 1.0]) / S2          # v = (z + p)/sqrt2
EW = np.array([1.0, -1.0]) / S2         # w = (z - p)/sqrt2


class Pot:
    def __init__(self, terms, q=0.0, eps=0.0, name=''):
        self.terms = [(int(j), float(c)) for j, c in terms]; self.q = float(q); self.eps = float(eps); self.name = name
        self.norm_defect = 1.0 + self.V2(np.array(0.0))          # = phi(0); 0 for a normalised top

    def V1(self, z): return -sum(j * c * np.sin(j * z) for j, c in self.terms) + self.q * z + self.eps
    def V2(self, z): return -sum(j * j * c * np.cos(j * z) for j, c in self.terms) + self.q + 0 * z
    def V3(self, z): return sum(j ** 3 * c * np.sin(j * z) for j, c in self.terms) + 0 * z
    def V4(self, z): return sum(j ** 4 * c * np.cos(j * z) for j, c in self.terms) + 0 * z
    def phi(self, z):
        # 1 + V'' = sum_j j^2 c_j (1 - cos jz) + (1 + q - sum j^2 c_j):  no cancellation near the top
        return sum(j * j * c * 2 * np.sin(j * z / 2) ** 2 for j, c in self.terms) + (1 + self.q - sum(j * j * c for j, c in self.terms)) + 0 * z


def pendulum(): return Pot([(1, 1.0)], name='pendulum')
def cos2(): return Pot([(2, 0.25)], name='cos(2z)/4')
def family(b): return Pot([(1, 1 - 4 * b), (2, b)], name=f'V_b b={b:g}')                  # c4 = 1 + 12 b
def fastwell(A): return Pot([(1, 1 + 2 * A), (2, -A / 8)], q=1.5 * A, name=f'V_A A={A:g}')    # phi = (1-cos z)(1 + A(1-cos z))
def flat(): return Pot([(1, 4 / 3), (2, -1 / 12)], name='flat-top pendulum')                # phi = (8/3) sin^4(z/2)
def oscillator(om): return Pot([], q=om * om, name=f'oscillator w={om:g}')
def tilted(eps): return Pot([(1, 1.0)], eps=eps, name=f'tilted pendulum eps={eps:g}')


def _u_minus_sin(u):
    """u - sin u without cancellation"""
    out = u - np.sin(u); sm = np.abs(u) < 0.2; x = u[sm]; x2 = x * x
    out[sm] = x * x2 / 6 * (1 - x2 / 20 * (1 - x2 / 42 * (1 - x2 / 72 * (1 - x2 / 110))))
    return out


def f0_diff(pot, m, y, P):
    """E[f0(X_z)] - f0(y) for X_z ~ N(m, P), f0 = z + V'(z)  (arrays)"""
    d = m - y; out = pot.norm_defect * d + pot.q * 0
    for j, c in pot.terms:
        C = j * (m + y) / 2; u = j * d / 2
        jd_minus = 2 * j * d * np.sin(C / 2) ** 2 + 2 * np.cos(C) * _u_minus_sin(u)      # j d - (sin jm - sin jy)
        out = out + j * c * (jd_minus - np.expm1(-j * j * P / 2) * np.sin(j * m))
    return out


class State:
    def __init__(self, comps):
        """comps: list of (w, mu, C); w real (may be negative), mu (z, p), C 2x2 covariance in (z, p)"""
        self.w = np.array([c[0] for c in comps], float); self.mu = np.array([np.asarray(c[1], float) for c in comps]); self.C = np.array([np.asarray(c[2], float) for c in comps])
        self.w = self.w / self.w.sum()

    def var_z(self):
        mz = self.w @ self.mu[:, 0]; return float(self.w @ (self.C[:, 0, 0] + self.mu[:, 0] ** 2) - mz * mz)


def cov_vw(a, b, c=0.0):
    """covariance with entries (a, b, c) in the (v, w) basis, returned in (z, p)"""
    T = np.stack([EV, EW], 1); return T @ np.array([[a, c], [c, b]]) @ T.T


def rot(theta):
    return np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])


class Eval:
    """all quantities of the proofs for one state, one sigma and one potential, on a global grid"""

    def __init__(self, st, sigma, pot, theta=math.pi / 4, h=None, span=9.0, max_points=4_000_000):
        self.state, self.sigma, self.pot = st, sigma, pot; s2 = sigma * sigma; I2 = np.eye(2)
        E = rot(theta); e1, e2 = E[:, 0], E[:, 1]                           # grid axes (theta = pi/4: e1 = v, e2 = -w... sign irrelevant)
        Sig = st.C + s2 * I2; sd1 = np.sqrt(np.einsum('i,kij,j->k', e1, Sig, e1)); sd2 = np.sqrt(np.einsum('i,kij,j->k', e2, Sig, e2))
        c1 = st.mu @ e1; c2 = st.mu @ e2
        h1, h2 = (sigma / 5, sigma / 5) if h is None else h
        lo1, hi1 = (c1 - span * sd1).min(), (c1 + span * sd1).max(); lo2, hi2 = (c2 - span * sd2).min(), (c2 + span * sd2).max()
        n1 = int(math.ceil((hi1 - lo1) / h1)) + 1; n2 = int(math.ceil((hi2 - lo2) / h2)) + 1
        if n1 * n2 > max_points: raise ValueError(f'grid too large: {n1} x {n2}')
        a1 = lo1 + h1 * np.arange(n1); a2 = lo2 + h2 * np.arange(n2); G1, G2 = np.meshgrid(a1, a2, indexing='ij')
        Y = G1.reshape(-1, 1) * e1 + G2.reshape(-1, 1) * e2; self.Y = Y; self.cell = h1 * h2; self.grid = (n1, n2)
        K = len(st.w); N = len(Y)
        Si = np.linalg.inv(Sig); logdet = np.log(np.linalg.det(Sig))
        D = Y[None, :, :] - st.mu[:, None, :]                                # (K, N, 2)
        g = -np.einsum('kij,knj->kni', Si, D)                               # grad log N_k
        L = -0.5 * np.einsum('kni,kni->kn', D, -g) - math.log(2 * math.pi) - 0.5 * logdet[:, None] + np.log(np.abs(st.w))[:, None]
        Mx = L.max(0); T = np.sign(st.w)[:, None] * np.exp(L - Mx); tot = T.sum(0)
        self.valid = tot > 1e-12 * np.abs(T).sum(0)                        # where the signed sum is not numerically zero
        tot = np.where(self.valid, tot, 1.0); pi = T / tot
        rho = np.where(self.valid, np.exp(Mx) * tot, 0.0); self.rho = rho; self.wt = rho * self.cell; self.mass = float(self.wt.sum())
        self.min_rho_ratio = float(np.min(np.exp(Mx) * T.sum(0)) / rho.max())
        if self.min_rho_ratio < -1e-10: raise ValueError('the mixture is not a non-negative density (min rho / max rho = %.3g)' % self.min_rho_ratio)
        self.pi = pi
        self.s = np.einsum('kn,kni->ni', pi, g)
        Hrr = np.einsum('kn,kni,knj->nij', pi, g, g) - np.einsum('kn,kij->nij', pi, Si)       # Hess rho / rho
        self.W = s2 * Hrr; self.st = sigma * self.s
        self.Ht = np.einsum('ni,nj->nij', self.st, self.st) - self.W                           # -sigma^2 Hess ln rho
        # posterior moments per component
        CSi = np.einsum('kij,kjl->kil', st.C, Si)
        self.mk = st.mu[:, None, :] + np.einsum('kij,knj->kni', CSi, D)                         # (K, N, 2)
        self.Pk = st.C - np.einsum('kij,kjl->kil', CSi, st.C)                                   # (K, 2, 2)
        self.stv = self.st @ EV; self.stw = self.st @ EW; self.stz = self.st[:, 0]; self.stp = self.st[:, 1]

    def E(self, h): return float(self.wt @ h) / self.mass

    def Ecomp(self, vals):
        """posterior expectation from per-component values (K, N)"""
        return np.einsum('kn,kn->n', self.pi, vals)

    def quantities(self):
        p, sg, s2 = self.pot, self.sigma, self.sigma ** 2; y = self.Y; yz = y[:, 0]
        J = self.E((self.st ** 2).sum(1)); A = self.E(self.stw ** 2); B = self.E(self.stv ** 2); Jp = self.E(self.stp ** 2)
        Pzz = self.Pk[:, 0, 0][:, None]; Ppz = self.Pk[:, 1, 0][:, None]; mz = self.mk[:, :, 0]; mp = self.mk[:, :, 1]
        # direct rate: E[s . E[f(X)|Y]] with f = (p, -V'(z))
        EVp = sum(-j * c * np.exp(-j * j * Pzz / 2) * np.sin(j * mz) for j, c in p.terms) + p.q * mz + p.eps
        Efz = self.Ecomp(mp); Efp = -self.Ecomp(EVp + 0 * mz)
        sf = self.E(self.s[:, 0] * Efz + self.s[:, 1] * Efp); R = sf / J                           # R = E[s.f]/(sigma^2 E|s|^2) = E[s.f]/J
        # two payments: sigma J g = 2A + N,  N = E[s_p (E[f0(X_z)|Y] - f0(Y_z))]
        fd = self.Ecomp(f0_diff(p, mz, yz[None, :], Pzz + 0 * mz)); N = self.E(self.s[:, 1] * fd)
        sJg = 2 * A + N
        ph = p.phi(yz); Wzz = self.W[:, 0, 0]; Wpp = self.W[:, 1, 1]
        Gam = self.E(0.5 * ph * self.stv ** 2 + (2 - 0.5 * ph) * self.stw ** 2)
        E2 = 0.5 * sg * self.E(self.stp * p.V3(yz) * Wzz)
        q = dict(J=J, A=A, B=B, Jp=Jp, R=R, sJg_direct=J * (1 - R), sJg=sJg, g=sJg / (sg * J), N=N, Gamma=Gam, E2=E2,
                 N0=0.5 * self.E(ph * self.stv ** 2), A0=self.E(self.stw ** 2 * (1 - ph / 4)), Ephi_p=self.E(ph * self.stp ** 2),
                 Iz=self.E(self.stz ** 2), Xi2=self.E(Wzz ** 2), mass=self.mass, var_z=self.state.var_z(), minc=float(np.min(np.where(self.wt > 1e-14 * self.wt.max(), np.minimum(ph / 2, 2 - ph / 2), 1.0))))
        q['Dp'] = Wpp - 0.5 * self.stp ** 2
        return q

    def weighted(self, psi, dpsi):
        """the quantities of the core inequality for a weight psi(z)"""
        yz = self.Y[:, 0]; ps = psi(yz); dps = dpsi(yz); Dp = self.W[:, 1, 1] - 0.5 * self.stp ** 2
        return dict(lhs=self.sigma * self.E(dps * self.stp ** 2), rhs=2 * S2 * self.E(ps * Dp * self.stw), S=self.E(ps ** 2 * self.stp ** 2), m=self.E(ps ** 2),
                    ED2=self.E(ps ** 2 * Dp ** 2), Edps=self.E(dps * self.stp ** 2))

    def entropy_rate(self):
        """R from  int ln(rho) d_t rho / J,  d_t rho = -div F,  F = (f rho) * gamma, with the divergence in closed form"""
        p, s2 = self.pot, self.sigma ** 2; y = self.Y; st = self.st
        Pzz = self.Pk[:, 0, 0][:, None]; Ppz = self.Pk[:, 1, 0][:, None]; mz = self.mk[:, :, 0]; mp = self.mk[:, :, 1]
        rk = self.pi * self.rho[None, :]                                                          # w_k N_k(y)
        # F_z = sum_k w_k N_k E_k[X_p];  d_z F_z = -sum w_k N_k/s2 (y_z E_k[X_p] - E_k[X_z X_p])
        divz = -(rk * (y[None, :, 0] * mp - (mz * mp + Ppz))).sum(0) / s2
        # F_p = sum_k w_k N_k E_k[-V'(X_z)];  d_p F_p = -sum w_k N_k/s2 (y_p E_k[h] - E_k[X_p h])
        Eh = 0 * mz; EXh = 0 * mz
        for j, c in p.terms:
            ex = np.exp(-j * j * Pzz / 2); S = ex * np.sin(j * mz); Cc = ex * np.cos(j * mz)
            Eh = Eh + j * c * S; EXh = EXh + j * c * (mp * S + j * Ppz * Cc)
        Eh = Eh - p.q * mz - p.eps; EXh = EXh - p.q * (mp * mz + Ppz) - p.eps * mp
        divp = -(rk * (y[None, :, 1] * Eh - EXh)).sum(0) / s2
        dt_rho = -(divz + divp); lnr = np.log(np.where(self.rho > 0, self.rho, 1.0))
        J = self.E((st ** 2).sum(1))
        return float((lnr * dt_rho * self.cell * self.valid).sum() / self.mass) / J, float((dt_rho * self.cell).sum())


def gauss_closed_R(pot, mu, C, sigma):
    """Lemma G: R = tr(Sigma^-1 Abar)/tr(Sigma^-1), Abar = E[Df] = [[0, 1], [-E V''(X_z), 0]] in (z, p)  (closed form for trigonometric V)"""
    EV2 = -sum(j * j * c * math.exp(-j * j * C[0, 0] / 2) * math.cos(j * mu[0]) for j, c in pot.terms) + pot.q
    Ab = np.array([[0.0, 1.0], [-EV2, 0.0]]); Si = np.linalg.inv(np.asarray(C) + sigma ** 2 * np.eye(2)); return float(np.trace(Si @ Ab) / np.trace(Si))


def random_state(rng, sigma, K=None, center=(0.0, 0.0), lo=-0.5, hi=0.6, spread=3.0):
    K = K or int(rng.integers(1, 4)); comps = []
    for _ in range(K):
        M = rng.normal(size=(2, 2)) * sigma * 10 ** rng.uniform(lo, hi); comps.append((float(rng.uniform(0.2, 1.0)), np.asarray(center) + rng.normal(size=2) * spread * sigma, M @ M.T + 1e-3 * sigma ** 2 * np.eye(2)))
    return State(comps)
