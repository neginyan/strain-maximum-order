"""Stage U6: a new evaluator for the check of stage U5 (it imports nothing from the code of stage U5).

State: a (possibly signed) mixture of Gaussians  rho = sum_k w_k N(mu_k, C_k)  in phase space x = (z, p)  (a non-negative density).
Observer Y = X + sigma Z.  Given Y = y, component k has the posterior N(y + d_k, P_k) with
    d_k = -sigma^2 Sigma_k^-1 (y - mu_k) = sigma^2 grad log N_k(y),   P_k = sigma^2 C_k Sigma_k^-1,   Sigma_k = C_k + sigma^2 I
(both written without cancellation).  The integrals over y are trapezoid sums on one global grid in a frame (e1, e2) at angle theta,
cut into strips; on each strip only the components within 10 standard deviations are kept.

Quantities (all as in U5_theorems.tex):  J, A, B, J_p, I_z, Xi^2 = E[W_zz^2], Gamma, N0, E2 = (sigma/2) E[st_p V'''(Y_z) W_zz],
E[V'''^2 st_p^2], E[phi st_p^2], and sigma J g = 2A + N with N = E[s_p (E[f0(X_z)|Y] - f0(Y_z))], f0' = phi.
E[f0(X_z) | Y] - f0(Y_z) is a Taylor sum in the derivatives of phi at Y_z with the Gaussian moments of X_z - Y_z (no cancellation,
which matters on a flat top at sigma ~ 1e-9).  R' = sigma J g - Gamma - E2 is then the remainder of Lemma U-C2 of U2."""
import math
import numpy as np

S2 = math.sqrt(2.0)
EV = np.array([1.0, 1.0]) / S2          # v = (z + p)/sqrt 2
EW = np.array([1.0, -1.0]) / S2         # w = (z - p)/sqrt 2
np.seterr(over='ignore', under='ignore')


class TrigPot:
    """V = sum_j a_j cos(j z) with V''(0) = -1 (normalised top);  phi = 1 + V'' = 1 - sum j^2 a_j cos(j z).
    phi_k(z, k) = k-th derivative of phi; 'special' overrides the first few derivatives with cancellation-free forms."""

    def __init__(self, a, name, M4, phi_max, special=None):
        self.a = {int(j): float(c) for j, c in a.items()}; self.name = name; self.M4 = M4; self.phi_max = phi_max; self.special = special or {}
        assert abs(1 - sum(j * j * c for j, c in self.a.items())) < 1e-14, 'not a normalised top'

    def phi_k(self, z, k):
        if k in self.special: return self.special[k](z)
        if k == 0: return 1 - sum(j * j * c * np.cos(j * z) for j, c in self.a.items())
        return -sum(j ** (k + 2) * c * np.cos(j * z + k * math.pi / 2) for j, c in self.a.items())

    def phi(self, z): return self.phi_k(z, 0)
    def V3(self, z): return self.phi_k(z, 1)
    def V4(self, z): return self.phi_k(z, 2)


def pendulum():
    return TrigPot({1: 1.0}, 'pendulum', M4=1.0, phi_max=2.0, special={0: lambda z: 2 * np.sin(z / 2) ** 2})


def flat():
    """V = (4/3) cos z - (1/12) cos 2z:  phi = (8/3) sin^4(z/2),  phi' = (16/3) sin^3(z/2) cos(z/2),  phi'' = (8/3) sin(3z/2) sin(z/2)"""
    sp = {0: lambda z: 8 / 3 * np.sin(z / 2) ** 4, 1: lambda z: 16 / 3 * np.sin(z / 2) ** 3 * np.cos(z / 2), 2: lambda z: 8 / 3 * np.sin(1.5 * z) * np.sin(z / 2)}
    return TrigPot({1: 4 / 3, 2: -1 / 12}, 'flat-top pendulum', M4=8 / 3, phi_max=8 / 3, special=sp)


def rot(theta):
    return np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])


KEYS = ('mass', 'A', 'B', 'Jp', 'Iz', 'Xi2', 'Gamma', 'N0', 'E2', 'EV3p', 'Ephip', 'N', 'Ephiw', 'N1', 'N2', 'N3')


def evaluate(w, mu, C, sigma, pot, theta=math.pi / 4, h=None, span=8.5, Q=14, max_points=6e7, work=1.2e6):
    """w (K,), mu (K, 2), C (K, 2, 2) in (z, p).  Returns a dict of expectations (normalised by the mass on the grid)."""
    w = np.asarray(w, float); mu = np.asarray(mu, float); C = np.asarray(C, float); w = w / w.sum()
    # local coordinates: the grid is centred at c0 (so that y - mu keeps all its digits when sigma ~ 1e-9 and z ~ 1); phi is evaluated at c0 + y
    c0 = np.array([float(np.round(np.median(mu[:, 0]), 6)), float(np.round(np.median(mu[:, 1]), 6))]); muG = mu; mu = mu - c0
    s2 = sigma * sigma; I2 = np.eye(2); Ero = rot(theta); e1, e2 = Ero[:, 0], Ero[:, 1]
    Sig = C + s2 * I2; Si = np.linalg.inv(Sig); logdet = np.log(np.linalg.det(Sig)); P = s2 * np.einsum('kij,kjl->kil', C, Si)
    Pzz = 0.5 * (P[:, 0, 0] + P[:, 0, 0])
    sd1 = np.sqrt(np.einsum('i,kij,j->k', e1, Sig, e1)); sd2 = np.sqrt(np.einsum('i,kij,j->k', e2, Sig, e2)); c1 = mu @ e1; c2 = mu @ e2
    keep = np.abs(w) > 1e-15 * np.abs(w).max()
    h1, h2 = (sigma / 4, sigma / 4) if h is None else h
    lo1, hi1 = (c1 - span * sd1)[keep].min(), (c1 + span * sd1)[keep].max(); lo2, hi2 = (c2 - span * sd2)[keep].min(), (c2 + span * sd2)[keep].max()
    a1 = np.arange(lo1, hi1 + h1, h1); a2 = np.arange(lo2, hi2 + h2, h2); n1, n2 = len(a1), len(a2)
    if n1 * n2 > max_points: raise ValueError('grid too large: %d x %d' % (n1, n2))
    lw = np.log(np.abs(w)); sgn = np.sign(w); acc = dict.fromkeys(KEYS, 0.0); minratio = np.inf
    cell = h1 * h2; fact = [math.factorial(j) for j in range(Q + 2)]
    i0 = 0
    while i0 < n1:
        # components that matter on the strip a1[i0 : i0 + rows]
        rows = 1
        while True:
            r1 = a1[i0:i0 + 2 * rows]; dist = np.maximum(0, np.maximum(r1[0] - c1, c1 - r1[-1])) / sd1; act = keep & (dist < 10.0)
            if 2 * rows * n2 * max(1, act.sum()) > work or i0 + rows >= n1: break
            rows *= 2
        r1 = a1[i0:i0 + rows]; dist = np.maximum(0, np.maximum(r1[0] - c1, c1 - r1[-1])) / sd1; act = keep & (dist < 10.0); i0 += rows
        if not act.any(): continue
        G1, G2 = np.meshgrid(r1, a2, indexing='ij'); Y = G1.reshape(-1, 1) * e1 + G2.reshape(-1, 1) * e2
        ka = np.nonzero(act)[0]; D = Y[None, :, :] - mu[ka][:, None, :]
        g = -np.einsum('kij,knj->kni', Si[ka], D)                                                  # grad log N_k
        L = 0.5 * np.einsum('kni,kni->kn', D, g) - math.log(2 * math.pi) - 0.5 * logdet[ka][:, None] + lw[ka][:, None]
        Mx = L.max(0); T = sgn[ka][:, None] * np.exp(L - Mx); tot = T.sum(0); absT = np.abs(T).sum(0)
        rho = np.exp(Mx) * tot
        ok = tot > 1e-11 * absT
        if (rho < -1e-12 * np.exp(Mx) * absT).any():
            minratio = min(minratio, float((tot / absT).min()))
        pi = np.where(ok[None, :], T / np.where(ok, tot, 1.0)[None, :], 0.0); rho = np.where(ok, rho, 0.0); wt = rho * cell
        s = np.einsum('kn,kni->ni', pi, g); st = sigma * s
        Hzz = np.einsum('kn,kn->n', pi, g[:, :, 0] ** 2) - pi.T @ Si[ka][:, 0, 0]
        Wzz = s2 * Hzz
        stv = st @ EV; stw = st @ EW; stz = st[:, 0]; stp = st[:, 1]; yz = Y[:, 0] + c0[0]
        ph = pot.phi(yz); v3 = pot.V3(yz)
        # E[f0(X_z)|y] - f0(y_z) = sum_k pi_k sum_{j>=1} phi^(j-1)(y_z)/j! E_k[(X_z - y_z)^j],  X_z - y_z ~ N(d_kz, P_kzz)
        dz = s2 * g[:, :, 0]; Pk = Pzz[ka][:, None] + 0 * dz
        Mm2 = np.ones_like(dz); Mm1 = dz.copy(); f1 = ph[None, :] * Mm1; f2 = None; f3 = 0 * dz
        for j in range(2, Q + 1):
            Mj = dz * Mm1 + (j - 1) * Pk * Mm2; term = pot.phi_k(yz, j - 1)[None, :] / fact[j] * Mj; Mm2, Mm1 = Mm1, Mj
            if j == 2: f2 = term
            else: f3 = f3 + term
        fd1 = np.einsum('kn,kn->n', pi, f1); fd2 = np.einsum('kn,kn->n', pi, f2); fd3 = np.einsum('kn,kn->n', pi, f3); fdiff = fd1 + fd2 + fd3
        vals = dict(mass=np.ones_like(yz), A=stw ** 2, B=stv ** 2, Jp=stp ** 2, Iz=stz ** 2, Xi2=Wzz ** 2,
                    Gamma=0.5 * ph * stv ** 2 + (2 - 0.5 * ph) * stw ** 2, N0=0.5 * ph * stv ** 2, E2=0.5 * sigma * stp * v3 * Wzz,
                    EV3p=v3 ** 2 * stp ** 2, Ephip=ph * stp ** 2, N=s[:, 1] * fdiff, Ephiw=ph * stw ** 2, N1=s[:, 1] * fd1, N2=s[:, 1] * fd2, N3=s[:, 1] * fd3)
        for k_, v_ in vals.items(): acc[k_] += float(wt @ v_)
    m = acc['mass']; q = {k_: acc[k_] / m for k_ in KEYS if k_ != 'mass'}; q['mass'] = m
    q['J'] = q['A'] + q['B']; q['sJg'] = 2 * q['A'] + q['N']; q['g'] = q['sJg'] / (sigma * q['J']); q['Rp'] = q['N3']      # = sigma J g - Gamma - E2 once the identities N1 = N0 - E[phi st_w^2]/2 and N2 = E2 (integration by parts) hold
    q['quad_first'] = (q['N1'] - (q['N0'] - 0.5 * q['Ephiw'])) / max(abs(q['N1']), abs(q['N0']), 1e-300); q['quad_second'] = (q['N2'] - q['E2']) / max(abs(q['N2']), abs(q['E2']), 1e-300)   # relative; zero by integration by parts (checks of the grid)
    q['Rp_direct'] = q['N'] - q['N0'] + 0.5 * q['Ephiw'] - q['E2']
    mz = float(w @ muG[:, 0]); q['var_z'] = float(w @ (C[:, 0, 0] + (muG[:, 0] - mz) ** 2)); q['grid'] = (n1, n2); q['neg_density'] = bool(minratio < -1e-9)
    return q


def from_state(st, sigma, pot, **kw):
    """a u4eval.State (w, mu, C) -> evaluate"""
    return evaluate(st.w, st.mu, st.C, sigma, pot, **kw)


# ---------------------------------------------------------------- the lines of Lemma 4 (U5) on one evaluated state
def LW(x, tW): return math.log(1 / (tW * x)) / (1 - tW) + 1
def hW(x, tW): return x * LW(x, tW)


def lemma4_lines(q, sigma, pot, tW=1 / 13, J0=None):
    """ratios that must be <= 1 if the lines of Lemma 4 (and of Lemma U-C2) hold; 'wrong_*' are deliberately wrong versions"""
    M4 = pot.M4; nu = 2 - pot.phi_max / 2; e3 = max(2.0, pot.phi_max / nu)
    r = {}
    r['CS'] = abs(q['E2']) / (0.5 * sigma * math.sqrt(q['EV3p'] * q['Xi2']))                       # (a) Cauchy-Schwarz
    r['glaeser_E3'] = q['EV3p'] / (2 * M4 * e3 * q['Gamma'])                                         # (b)
    r['L10'] = q['Xi2'] / hW(q['Iz'], tW)                                                            # (c) Lemma 10 of paper L
    r['Iz_le_J'] = q['Iz'] / q['J']; r['Jp_le_J'] = q['Jp'] / q['J']; r['J_le_2'] = q['J'] / 2     # (d)
    r['lemma4_first'] = abs(q['E2']) / (sigma * math.sqrt(0.5 * M4 * e3 * q['Gamma'] * hW(q['Iz'], tW)))   # (e)
    r['Rprime'] = abs(q['Rp']) / (math.sqrt(15) / 6 * M4 * sigma ** 2 * math.sqrt(q['Jp']))         # (f)
    r['E3'] = q['Ephip'] / (e3 * q['Gamma'])
    if J0 is not None and q['J'] >= J0:                                                              # (g) second statement with the state's own mu
        mu = q['Gamma'] / (sigma * q['J'])
        bound = math.sqrt(M4 * e3 * LW(J0, tW) / 2 * sigma / mu) + math.sqrt(15) / 6 * M4 / math.sqrt(J0) * sigma / mu
        r['lemma4_second'] = abs(q['E2'] + q['Rp']) / q['Gamma'] / bound
        r['wrong_J0LW'] = abs(q['E2']) / (sigma * math.sqrt(0.5 * M4 * e3 * q['Gamma'] * hW(J0, tW)))   # (g') h_W(J0) in place of h_W(J)
    r['wrong_nolog'] = q['Xi2'] / q['Iz']                                                            # (c') Lemma 10 without the logarithm
    r['wrong_no_e3'] = abs(q['E2']) / (sigma * math.sqrt(0.5 * M4 * q['Gamma'] * hW(q['Iz'], tW)))  # (e') without e3
    r['rem_over_Gamma'] = abs(q['E2'] + q['Rp']) / q['Gamma']
    return r
