"""Stage U3: the potentials used in the checks, in the conventions of u2core.Pot (V'(0) = 0, V''(0) = -1, phi = 1 + V'', f0 = z + V').

family(b):  V_b = (1 - 4b) cos z + b cos 2z,   -1/12 <= b <= 1/4
            phi = (1 - cos z)(1 + 4b + 8b cos z) >= 0,   c4 = V''''(0) = 1 + 12b
            b = 1/4: cos(2z)/4 (c4 = 4);  b = 0: the pendulum (c4 = 1);  b = -1/12: the flat-top pendulum of stage U2 (c4 = 0, c6 = 4).
fastwell(A): V_A = (3A/4) z^2 + (1 + 2A) cos z - (A/8) cos 2z
            phi = (1 - cos z)(1 + A(1 - cos z)),  phi_max = 2 + 4A (at z = pi),  c4 = 1 for every A;  phi_max > 4  <=>  A > 1/2.
terrain(pot): the constants of class (F2) with the weight psi = -V' on a grid (floating point; the certified enclosures are in u3_constants.py)."""
import math
import numpy as np
from u2core import Pot, _f0, _PEND


def _f0_pend(z):
    return _f0(lambda x: x - np.sin(x), _PEND)(z)


def family(b):
    a = 1 - 4 * b
    p = Pot(f'V_b, b={b:.6g} (c4={1 + 12 * b:.4g})',
            lambda z: -a * np.sin(z) - 2 * b * np.sin(2 * z), lambda z: -a * np.cos(z) - 4 * b * np.cos(2 * z), lambda z: a * np.sin(z) + 8 * b * np.sin(2 * z),
            lambda z: _f0_pend(z) + 8 * b * np.sin(z) * np.sin(z / 2) ** 2,                 # z + V' = (z - sin z) + 4b sin z (1 - cos z): no cancellation
            lambda z: 2 * np.sin(z / 2) ** 2 * (1 + 4 * b + 8 * b * np.cos(z)))
    p.V4 = lambda z: a * np.cos(z) + 16 * b * np.cos(2 * z); p.b = b; p.c4 = 1 + 12 * b
    return p


def fastwell(A):
    p = Pot(f'V_A, A={A:.4g} (phi_max={2 + 4 * A:.4g})',
            lambda z: 1.5 * A * z - (1 + 2 * A) * np.sin(z) + 0.25 * A * np.sin(2 * z), lambda z: 1.5 * A - (1 + 2 * A) * np.cos(z) + 0.5 * A * np.cos(2 * z),
            lambda z: (1 + 2 * A) * np.sin(z) - A * np.sin(2 * z),
            lambda z: (1 + 1.5 * A) * z - (1 + 2 * A) * np.sin(z) + 0.25 * A * np.sin(2 * z),
            lambda z: 2 * np.sin(z / 2) ** 2 * (1 + 2 * A * np.sin(z / 2) ** 2))
    p.V4 = lambda z: (1 + 2 * A) * np.cos(z) - 2 * A * np.cos(2 * z); p.A = A; p.c4 = 1.0
    return p


def terrain(pot, n=400001):
    """floating-point values of the constants of class (F2) for a 2 pi-periodic V'' with the weight psi = -V' (c1 = 1)"""
    z = np.linspace(-math.pi, math.pi, n); ph = pot.phi(z); z = z[ph > 1e-9]; ph = pot.phi(z); v1 = pot.V1(z)       # points with phi = 0 (the tops) removed
    return dict(phi_max=float(ph.max()), M4=float(np.abs(pot.V4(z)).max()), G1=float(np.abs(v1).max()), G3=float(np.abs(pot.V3(z)).max()),
                C2=float((v1 ** 2 / ph).max()), c4=float(pot.c4), two_over_c4=(2 / pot.c4 if pot.c4 > 0 else float('inf')))


def consts(T, K=400.0, tau=0.1):
    """the constants of the main-term theorem (floating point; the certified ones are in u3_constants.py)"""
    C2, G1, c1, pm = T['C2'], T['G1'], T.get('c1', 1.0), T['phi_max']; nu = 2 - pm / 2; e3 = max(2.0, pm / nu); G1sq = G1 * G1
    d = 2 * C2 * nu - G1sq; P2 = C2 * C2 / d if (d > 0 and G1sq <= C2 * nu) else G1sq / nu ** 2
    lam = 0.5 * (1 - 1 / math.sqrt(nu * K)) ** 2 - c1 * e3 / K; cX = lam / ((1 + 1 / (nu * K)) * math.sqrt(8 * P2))
    return dict(nu=nu, e3=e3, P2=P2, lam=lam, cX=cX, s_hi=max(2 * C2, G1sq / nu), K=K, tau=tau, C2=C2, G1=G1, c1=c1, M4=T['M4'], G3=T['G3'])
