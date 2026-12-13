"""The itemized phase-average errors of Step 2 of Appendix D and the constants C_Gamma, C_B of Appendix D.1 (numerical check of the bookkeeping).
(1) the Gaussian norms used in the items, exact formulas against quadrature;
(2) the sum of the item bounds against C_Gamma (relative to M_eps varpi Theta) and C_B (relative to M_eps varpi/eps0),
    with Theta >= 9 (Lemma D1), k xi >= 1, eps0 <= 1, ||eps|| <= eps0 min(1, y), M_eps >= 1,
    on a grid of y = xi/L0 in [0, 1000] and phi_max in [0, 4]."""
import os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'out'); os.makedirs(OUT, exist_ok=True)
from mpmath import mp, mpf, quad, exp, sqrt, pi
mp.dps = 30
rng = np.random.default_rng(1)
worst = 0
for _ in range(40):
    xi = mpf(10) ** rng.uniform(-4, 0.5); T = mpf(10) ** rng.uniform(-0.5, 1); e0 = mpf(rng.uniform(0.01, 1))
    g = lambda z: exp(-z * z / (2 * T)) / sqrt(2 * pi * T)
    eps = lambda z: e0 * exp(-z * z / (2 * xi ** 2)); deps = lambda z: -z / xi ** 2 * eps(z)
    N = lambda f: 2 * quad(lambda z: g(z) * abs(f(z)), [0, xi, 4 * xi, 20 * xi, 40 * sqrt(T) + 40 * xi])
    E1 = e0 * xi / sqrt(xi ** 2 + T); c1 = xi ** 2 * T / (xi ** 2 + T); c2 = xi ** 2 * T / (xi ** 2 + 2 * T)
    I0 = e0 ** 2 * xi / sqrt(xi ** 2 + 2 * T)
    exact = {'eps': E1, 'z eps': E1 * sqrt(2 * c1 / pi), 'z^2 eps': E1 * c1, "eps'": e0 * sqrt(2 * T / pi) / (xi ** 2 + T),
             "z eps'": E1 * c1 / xi ** 2, "eps eps'": e0 ** 2 * sqrt(2 * T / pi) / (xi ** 2 + 2 * T), 'eps^2': I0, "eps'^2": I0 * c2 / xi ** 4}
    funcs = {'eps': eps, 'z eps': lambda z: z * eps(z), 'z^2 eps': lambda z: z * z * eps(z), "eps'": deps, "z eps'": lambda z: z * deps(z),
             "eps eps'": lambda z: eps(z) * deps(z), 'eps^2': lambda z: eps(z) ** 2, "eps'^2": lambda z: deps(z) ** 2}
    for k_ in exact:
        worst = max(worst, abs(N(funcs[k_]) / exact[k_] - 1))
    # the inequalities used for the items
    assert exact['z eps'] <= xi * E1 and exact['z^2 eps'] <= xi ** 2 * E1 and exact["z eps'"] <= E1
    assert exact["eps'"] <= e0 * sqrt(2 / (pi * T)) and exact["eps eps'"] <= e0 ** 2 / sqrt(2 * pi * T)
    assert exact["eps eps'"] / I0 <= 1 / (sqrt(pi) * xi)            # the reviewer's bound for the cross term
print(f'(1) norms: largest relative difference exact vs quadrature {float(worst):.1e}')
assert worst < 1e-15

s2pi = np.sqrt(2 / np.pi); s = np.sqrt
def items(y, phi, Th=9.0):
    E1 = min(1.0, y)
    A = E1 * (0.5 + y * y / (2 * Th) + y * s2pi / s(Th)) + E1 / Th + s2pi / s(Th) + 1 / (4 * s(2) * s(Th))
    P = phi / 2 * (E1 * y * s2pi / s(Th) + E1 * y / (s(np.pi) * s(Th)) + s2pi / s(Th) + E1 / s(2) + 1 / (2 * s(np.pi) * s(Th)) + 0.5)
    B = 2 * s(2) / Th + 2 * s2pi * s(y * y + 2) + 4 * s(2) / s(np.pi) * y / s(Th) + 4 + 2 * s(2) / s(np.pi) + 2
    return A + P, B
def CG(y, phi): return (1 + y) ** 2 / 2 + 5 / 4 + s2pi + phi / 2 * (1.5 + s(2) + s2pi + 1 / (2 * s(np.pi)))
def CB(y): return 2 * s(2) * (1 + s(2) + s(2) * y + s((y * y + 2) / np.pi)) + 2.5 + 2 * s((y * y + 2) / np.pi)
mG = mB = 1e9
for y in np.concatenate([[0], np.logspace(-6, 3, 400)]):
    for phi in np.linspace(0, 4, 41):
        g_, b_ = items(y, phi); mG = min(mG, CG(y, phi) / g_); mB = min(mB, CB(y) / b_)
print(f'(2) smallest C_Gamma / (sum of the Gamma items) = {mG:.3f}; smallest C_B / (sum of the B items) = {mB:.3f}  (both must be >= 1)')
# the cross term of B, normalized: (2/(k^2 I0)) sqrt2 k M ||eps eps'|| <= 2 sqrt2/(sqrt(pi) k xi) M
print(f'(3) cross term of B: coefficient 2*sqrt(2)/sqrt(pi) = {2*s(2)/s(np.pi):.4f}, inside C_B (its last term 2 sqrt((y^2+2)/pi) >= {2*s(2/np.pi):.4f})')
# M_eps over all m: sum_m |c_m| = 1/(1-eps) <= M_eps
for e in (0.01, 0.2, 0.5, 0.9):
    q = e / (1 + s(1 - e * e)); tot = (1 - e * e) ** -0.5 * (1 + q) / (1 - q); M = (1 + e) / ((1 - e) * s(1 - e * e))
    assert abs(tot - 1 / (1 - e)) < 1e-12 and tot <= M
print('(4) l1-norm over all m of the Fourier coefficients of 1/(1+eps cos) is 1/(1-eps) <= M_eps: OK')
assert mG >= 1 and mB >= 1
json.dump(dict(norms_largest_rel_diff=float(worst), CGamma_over_items_min=float(mG), CB_over_items_min=float(mB)), open(os.path.join(OUT, 'phase_errors_check.json'), 'w'), indent=1)
print('ERROR TERMS CHECK PASS')
