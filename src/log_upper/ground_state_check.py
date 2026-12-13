"""Sec. IX (the upper constant as a ground-state energy, derivation): is the leading term of Gamma/(sigma J) for the localized-ripple state the ground energy of
H = -(sigma^2/Lam) d^2/dz^2 + phi(z)/2, divided by sigma?  (numerical check; derivation status)
(a) algebra: for a Gaussian band of coarse-grained width xi, the Rayleigh quotient of H equals the bracket F of Theorem 8 without the envelope term;
(b) pendulum: E0(H)/sigma from a finite-difference ground state vs the exact Gamma/(sigma J) of the state (evaluator of src/log_upper), zeta -> 0;
(c) n = 2: E0/sigma * sqrt(ln 1/sigma) -> sqrt(c4/2) when Lam = (1/2) ln(1/sigma);
(d) n = 4, 6: how much a non-Gaussian band (the anharmonic ground state) lowers the constant."""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'out'); os.makedirs(OUT, exist_ok=True); sys.path.insert(0, HERE)
from scipy.linalg import eigh_tridiagonal
from mpmath import mp, mpf, sqrt as msqrt, log as mlog
import u9_state as S
mp.dps = 60

def E0(a, phi, half_width, n=6000):
    z = np.linspace(-half_width, half_width, n); h = z[1] - z[0]
    d = 2 * a / h ** 2 + 0.5 * phi(z); e = -a / h ** 2 * np.ones(n - 1)
    w = eigh_tridiagonal(d, e, select='i', select_range=(0, 0))[0][0]
    return w

def gauss_rq(a, beta0, n, xi):
    # Rayleigh quotient of H with eps = exp(-z^2/(2 xi^2)): a/(2 xi^2) + (1/2) beta0 (n-1)!! (xi^2/2)^(n/2)
    df = np.prod(np.arange(n - 1, 0, -2)) if n > 1 else 1
    return a / (2 * xi ** 2) + 0.5 * beta0 * df * (xi ** 2 / 2) ** (n / 2)

# (a) algebra, pendulum-like n = 2 and n = 4
for n, c in ((2, 1.0), (4, 4.0), (6, 36.0)):
    from math import factorial
    beta0 = c / factorial(n); beta = beta0 * np.prod(np.arange(n - 1, 0, -2)) / 2 ** (n / 2)
    sig, Lam, xi = 1e-6, 5.0, 3e-3
    F = beta * xi ** n / (2 * sig) + sig / (2 * Lam * xi ** 2)
    rq = gauss_rq(sig ** 2 / Lam, beta0, n, xi) / sig
    print(f'(a) n={n}: F (bracket of Thm 8 without envelope) = {F:.12e}, Rayleigh quotient / sigma = {rq:.12e}, rel diff {abs(F/rq-1):.1e}')

# (b) pendulum, exact state vs E0/sigma
res = dict(); res['b'] = []
print('(b) pendulum: exact Gamma/(sigma J) of the state, E0(H)/sigma with phi = 2 sin^2(z/2), and their ratio (zeta = 1/ln(1/xi))')
L0 = mp.pi * 0.99
for e in (6, 10, 20, 40):
    sig = mpf(10) ** (-e)
    # parameters as in the proof of Theorem 11: zeta = 1/ln(1/xi), solve sigma(xi) = sig
    n = 2; be = S.beta7('pendulum')
    def sigma_of(xi):
        z = 1 / mlog(1 / xi); Lam = mlog(z * L0 / (8 * msqrt(2) * xi)); return msqrt(n * be * Lam * xi ** (n + 2) / (2 * (1 + z))), Lam, z
    lo, hi = mpf('1e-200'), mpf('1e-2')
    for _ in range(400):
        mid = msqrt(lo * hi)
        if sigma_of(mid)[0] > sig: hi = mid
        else: lo = mid
    xi = msqrt(lo * hi); _, Lam, zeta = sigma_of(xi)
    T = L0 ** 2 + sig ** 2; a_ = xi ** 2 * T / (xi ** 2 + T) - sig ** 2; r = 1 / msqrt(1 / a_ - 1 / L0 ** 2); k = msqrt(Lam) / sig
    kz, kp = S.tilted(sig, L0, r, k)
    q = S.quantities('pendulum', sig, L0, r, kz, kp, mpf(1), exact_g=False, q_exact=k / msqrt(2))
    a = float(sig ** 2 / Lam); xf = float(xi)
    E = E0(a, lambda z: 2 * np.sin(z / 2) ** 2, 12 * xf)
    ratio = float(q['ratio']); EoS = E / float(sig)
    res['b'].append(dict(sigma=f'1e-{e}', ratio_state_over_E0=ratio / EoS, zeta=float(zeta)))
    print(f'    sigma=1e-{e}: Gamma/(sigma J) = {ratio:.6e}, E0/sigma = {EoS:.6e}, ratio {ratio/EoS:.5f}  (envelope weight zeta = {float(zeta):.4f})')

# (c) n = 2 constant
print('(c) n = 2, phi = (c4/2) z^2 with c4 = 1: E0/sigma * sqrt(ln 1/sigma) with Lam = (1/2) ln(1/sigma)')
for e in (10, 100, 1000):
    sig = 10.0 ** (-e) if e < 300 else None
    l = e * np.log(10); Lam = l / 2
    # exact harmonic ground energy: sqrt(a b), a = sigma^2/Lam, b = c4/4  ->  E0/sigma = sqrt(c4)/(2 sqrt(Lam))
    val = np.sqrt(1.0) / (2 * np.sqrt(Lam)) * np.sqrt(l)
    print(f'    ln(1/sigma) = {l:.1f}: {val:.8f}   (sqrt(c4/2) = {np.sqrt(0.5):.8f})')
# numerical check of the harmonic ground energy
a = 1e-6; E = E0(a, lambda z: 0.5 * z * z, 0.5); print(f'    finite differences: E0 = {E:.8e}, sqrt(a/4) = {np.sqrt(a/4):.8e}')

# (d) anharmonic: best Gaussian vs true ground state of -d^2/du^2 + u^n/2 (scale-free)
res['c_constant'] = float(val); res['d'] = {}
print('(d) ground energy of -d^2/du^2 + (1/2) u^n: best Gaussian trial vs true ground state')
for n in (2, 4, 6):
    from math import factorial
    xs = np.logspace(-2, 1, 4000)
    g = min(gauss_rq(1.0, 1.0, n, x) for x in xs)
    E = E0(1.0, lambda u: u ** n, 8.0, 12000)
    res['d'][str(n)] = dict(gaussian=float(g), ground=float(E), factor=float(E / g))
    print(f'    n={n}: Gaussian {g:.6f}, true {E:.6f}, the constant would drop by the factor {E/g:.4f}')
json.dump(res, open(os.path.join(OUT, 'ground_state_check.json'), 'w'), indent=1)
print('GROUND STATE CHECK DONE')
