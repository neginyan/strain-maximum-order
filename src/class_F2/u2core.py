"""Stage U2 core: closed forms for Gaussian states, and a small mixture evaluator with second derivatives (for the lemma checks).

Conventions as in stage U1 (u1lib.py, copied unchanged): phase space (z, p), v = (z + p)/sqrt2, w = (z - p)/sqrt2,
flow f = (p, -V'(z)), V'(0) = 0, V''(0) = -1, observer Y = X + sigma Z, s = grad ln rho_sigma, st = sigma s, J = E|st|^2,
R = E[s . f(X)]/(sigma^2 E|s|^2), g = (1 - R)/sigma."""
import math
import numpy as np
from numpy.polynomial.hermite import hermgauss

S2 = math.sqrt(2.0)
_GH = {}


def gh(n):
    if n not in _GH:
        x, w = hermgauss(n); _GH[n] = (x * S2, w / math.sqrt(math.pi))
    return _GH[n]


T_VW = np.array([[1, 1], [1, -1]]) / S2      # (z, p) = T_VW (v, w)


def C_vw(a, b, c=0.0):
    return T_VW @ np.array([[a, c], [c, b]]) @ T_VW.T


# ------------------------------------------------------------------ potentials (objects compatible with u1lib.Pot: V1, V2, V3, f0, phi)
class Pot:
    """V1, V2, V3: first three derivatives of V.  f0(z) = z + V1(z) (the non-linear part of the force) and phi(z) = 1 + V2(z) (the stretching
    deficit, phi = 2(kappa_0 - kappa)) are given in forms without cancellation near z = 0 (needed for small sigma); all accept complex z."""

    def __init__(self, name, V1, V2, V3, f0, phi, M4=None, phi_max=None):
        self.name, self.V1, self.V2, self.V3, self.f0, self.phi, self.M4, self.phi_max = name, V1, V2, V3, f0, phi, M4, phi_max


def _series(z, coef):
    """sum_j coef[j] z^(2j+1)"""
    z2 = z * z; out = 0 * z
    for c in coef[::-1]: out = out * z2 + c
    return out * z


_PEND = [0.0 if j == 0 else -(-1) ** j / math.factorial(2 * j + 1) for j in range(15)]                                   # z - sin z
_FLAT = [0.0 if j < 2 else (-1) ** j * (2 ** (2 * j + 1) / 6 - 4 / 3) / math.factorial(2 * j + 1) for j in range(15)]      # z - (4/3) sin z + (1/6) sin 2z


def _f0(direct, coef, scale=1.0):
    def f(z):
        z = np.asarray(z); return np.where(np.abs(z * scale) < 0.7, _series(z * scale, coef) / scale, direct(z))
    return f


def pendulum():
    return Pot('pendulum', lambda z: -np.sin(z), lambda z: -np.cos(z), lambda z: np.sin(z), _f0(lambda z: z - np.sin(z), _PEND), lambda z: 2 * np.sin(z / 2) ** 2, M4=1.0, phi_max=2.0)


def cosk(k):
    return Pot(f'cos({k}z)/{k}^2', lambda z: -np.sin(k * z) / k, lambda z: -np.cos(k * z), lambda z: k * np.sin(k * z), _f0(lambda z: z - np.sin(k * z) / k, _PEND, scale=k),
               lambda z: 2 * np.sin(k * z / 2) ** 2, M4=float(k * k), phi_max=2.0)


def flat_pendulum():
    """V = (4/3) cos z - (1/12) cos 2z:  phi = 1 + V2 = (2/3)(1 - cos z)^2 = (8/3) sin^4(z/2) = z^4/6 + O(z^6)  (c6 = 4), 0 <= phi <= 8/3, sup|V4| = 8/3."""
    return Pot('flat-top pendulum', lambda z: -(4 / 3) * np.sin(z) + (1 / 6) * np.sin(2 * z), lambda z: -(4 / 3) * np.cos(z) + (1 / 3) * np.cos(2 * z),
               lambda z: (4 / 3) * np.sin(z) - (2 / 3) * np.sin(2 * z), _f0(lambda z: z - (4 / 3) * np.sin(z) + (1 / 6) * np.sin(2 * z), _FLAT), lambda z: (8 / 3) * np.sin(z / 2) ** 4, M4=8 / 3, phi_max=8 / 3)


def poly(c3=0.0, c4=0.0, c6=0.0, name=None):
    return Pot(name or f'poly(c3={c3},c4={c4},c6={c6})', lambda z: -z + c3 * z ** 2 / 2 + c4 * z ** 3 / 6 + c6 * z ** 5 / 120,
               lambda z: -1 + c3 * z + c4 * z ** 2 / 2 + c6 * z ** 4 / 24, lambda z: c3 + c4 * z + c6 * z ** 3 / 6,
               lambda z: c3 * z ** 2 / 2 + c4 * z ** 3 / 6 + c6 * z ** 5 / 120, lambda z: c3 * z + c4 * z ** 2 / 2 + c6 * z ** 4 / 24)


def oscillator(om):
    """V = om^2 z^2/2 (not normalised: used for Proposition U-D)"""
    return Pot(f'oscillator omega={om}', lambda z: om ** 2 * z, lambda z: om ** 2 + 0 * z, lambda z: 0 * z, lambda z: (1 + om ** 2) * z, lambda z: 1 + om ** 2 + 0 * z)


# ------------------------------------------------------------------ closed forms for Gaussian states (Lemma G, Theorem U-A)
def gauss_R(Abar, C, sigma):
    """R of the Gaussian state N(mu, C) for a divergence-free flow with mean linearisation Abar = E[Df(X)]:  R = tr(Sigma^-1 Abar)/tr(Sigma^-1)."""
    Si = np.linalg.inv(C + sigma ** 2 * np.eye(len(C))); return float(np.trace(Si @ Abar) / np.trace(Si))


def mean_Df_1dof(pot, mu, C, nq=120):
    x, w = gh(nq); m = float(w @ pot.phi(mu[0] + math.sqrt(max(C[0, 0], 0.0)) * x)); return np.array([[0.0, 1.0], [1.0 - m, 0.0]])


def gauss_gap_1dof(pot, mu, C, sigma, kappa=1.0):
    return (kappa - gauss_R(mean_Df_1dof(pot, mu, C), C, sigma)) / sigma


def g_aligned(a, b, sigma, m):
    """(1 - R_aligned)/sigma without cancellation"""
    return (2 * sigma ** 2 + 2 * a + (m / 2) * (b - a)) / (sigma * (a + b + 2 * sigma ** 2))


def R_aligned(a, b, sigma, m):
    """centred Gaussian with covariance diag(a, b) in (v, w); m = E[phi(X_z)], X_z ~ N(0, (a + b)/2).  Exact."""
    return (1 - m / 2) * (b - a) / (a + b + 2 * sigma ** 2)


def mean_phi(pot, var_z, nq=160):
    x, w = gh(nq); return float(w @ pot.phi(math.sqrt(var_z) * x))


def flat_constants(n, cn):
    """phi ~ cn z^n/n!: beta = cn (n-1)!!/(n! 2^{n/2}); optimal b = (8 sigma^2/(n beta))^{2/(n+2)}; g ~ Cn sigma^{(n-2)/(n+2)}."""
    dfact = math.prod(range(n - 1, 0, -2)); beta = cn * dfact / (math.factorial(n) * 2 ** (n / 2))
    Cn = 2 * (1 + 2 / n) * (n * beta / 8) ** (2 / (n + 2)); return beta, Cn


def _axis(sd, feat, n=None, h_fac=8.0, span=9.0):
    """nodes/weights for E[h(sd G)], G ~ N(0,1): the trapezoid rule with spacing feat/h_fac over +-span sd (exponentially accurate for integrands analytic on the scale feat)"""
    h = feat / h_fac; m = int(math.ceil(span * sd / h)); x = np.arange(-m, m + 1) * h; w = h * np.exp(-0.5 * (x / sd) ** 2) / (math.sqrt(2 * math.pi) * sd); return x, w / w.sum()


# ------------------------------------------------------------------ mixture evaluator with second derivatives (moderate shapes; lemma checks)
class Field:
    """quantities of a real Gaussian mixture state at quadrature nodes Y ~ rho_sigma (weights wt sum to 1)."""

    def __init__(self, state, sigma, n=40):
        I2 = np.eye(2); self.state, self.sigma = state, sigma; Ys, Ws = [], []
        tot = sum(w for (w, _, _) in state)
        for (w, mu, C) in state:
            ev, U = np.linalg.eigh(C + sigma ** 2 * I2); ax = [_axis(math.sqrt(e_), sigma, n) for e_ in ev]
            X1, X2 = np.meshgrid(ax[0][0], ax[1][0], indexing='ij')
            Ys.append(np.asarray(mu) + np.stack([X1.ravel(), X2.ravel()], 1) @ U.T); Ws.append(w / tot * np.outer(ax[0][1], ax[1][1]).ravel())
        self.Y = np.concatenate(Ys); self.wt = np.concatenate(Ws); y = self.Y; K = len(state); N = len(y)
        L = np.empty((K, N)); G = np.empty((K, N, 2)); self.mk = np.empty((K, N, 2)); self.Vk = np.empty((K, 2, 2)); Sis = []
        for k, (w, mu, C) in enumerate(state):
            S = C + sigma ** 2 * I2; Si = np.linalg.inv(S); d = y - np.asarray(mu); Sis.append(Si)
            L[k] = math.log(w / tot) - 0.5 * np.einsum('ni,ij,nj->n', d, Si, d) - math.log(2 * math.pi * math.sqrt(np.linalg.det(S)))
            G[k] = -(d @ Si.T); self.mk[k] = np.asarray(mu) + d @ (C @ Si).T; self.Vk[k] = C - C @ Si @ C
        lm = L.max(0); ck = np.exp(L - lm); rho = ck.sum(0); self.pis = ck / rho; self.lnrho = np.log(rho) + lm
        self.s = np.einsum('kn,kni->ni', self.pis, G)
        H = np.einsum('kn,kni,knj->nij', self.pis, G, G) - np.einsum('kn,kij->nij', self.pis, np.array(Sis))    # Hess rho / rho
        self.W = sigma ** 2 * H                                                                               # W_ij = sigma^2 d_i d_j rho / rho
        self.st = sigma * self.s; self.J = float(self.wt @ (self.st ** 2).sum(1))
        self.stv = (self.st[:, 0] + self.st[:, 1]) / S2; self.stw = (self.st[:, 0] - self.st[:, 1]) / S2
        self.A = float(self.wt @ self.stw ** 2); self.B = float(self.wt @ self.stv ** 2)

    def E(self, h): return float(self.wt @ h)

    def post(self, fun, nq=20):
        """E[fun(X_z) | Y] at the nodes"""
        x, wq = gh(nq); sd = np.sqrt(np.maximum(self.Vk[:, 0, 0], 0))[:, None, None]
        return np.einsum('kn,knq,q->n', self.pis, fun(self.mk[:, :, 0][:, :, None] + sd * x[None, None, :]), wq)

    def post_mean(self): return np.einsum('kn,kni->ni', self.pis, self.mk)

    def gap(self, pot, kappa=1.0):
        """R, g, the strain part Gamma_kappa = E[st^T (kappa I - D(Y)) st], the curvature remainder rho_c = sigma J g - Gamma, and E2."""
        sg = self.sigma; y = self.Y; m = self.post_mean(); Ef0 = self.post(pot.f0); ph = pot.phi(y[:, 0])
        sad = self.s[:, 0] * (m[:, 1] - y[:, 1]) + self.s[:, 1] * (m[:, 0] - y[:, 0]); cur = self.s[:, 1] * (Ef0 - pot.f0(y[:, 0]))
        JRs = self.E(sad); N = self.E(cur); JR = JRs - N; sJg = (kappa - 1) * self.J + 2 * self.A + N; R = kappa - sJg / self.J     # sigma J g = 2A + N (paper L, Prop. 4): no cancellation
        Gam = self.E((kappa - 1 + ph / 2) * self.stv ** 2 + (kappa + 1 - ph / 2) * self.stw ** 2)
        E2 = 0.5 * sg * self.E(self.st[:, 1] * pot.V3(y[:, 0]) * self.W[:, 0, 0]); Jp = self.E(self.st[:, 1] ** 2)
        return dict(R=R, g=sJg / (sg * self.J), J=self.J, A=self.A, B=self.B, Gamma=Gam, rem=sJg - Gam, E2=E2, Jp=Jp, g_m=(1 - JRs / self.J) / sg, g_c=N / (sg * self.J), R_direct=JR / self.J,
                    S=self.E((2 * kappa - 2 + ph) * self.st[:, 1] ** 2), minc=float(np.min(np.minimum(kappa - 1 + ph / 2, kappa + 1 - ph / 2))))


def random_state(rng, sigma, K=None, lo=-0.5, hi=0.8, spread=3.0, center=None):
    """a random mixture whose components have sizes between 10^lo and 10^hi times the eye sigma, centres spread over a few sigma"""
    K = K or int(rng.integers(1, 4)); st = []; c0 = rng.normal(size=2) * 0.3 if center is None else np.asarray(center, float)
    for k in range(K):
        A = rng.normal(size=(2, 2)) * sigma * 10 ** rng.uniform(lo, hi); st.append((float(rng.uniform(0.2, 1)), c0 + rng.normal(size=2) * spread * sigma, A @ A.T + 1e-4 * sigma ** 2 * np.eye(2)))
    tot = sum(w for (w, _, _) in st); return [(w / tot, m, C) for (w, m, C) in st]
