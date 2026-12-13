"""The certified states against the lower bound of the paper, the Gaussian states of Theorem 7 and the comb searches (numerical table),
and the approach of g (ln 1/sigma)^q / sigma^p to the asymptotic constant along kappa = 1/ln(1/sigma)."""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'out'); os.makedirs(OUT, exist_ok=True); sys.path.insert(0, HERE)
from fractions import Fraction as Fr
from mpmath import mp, mpf, sqrt, log, nstr
import u9_state as S, u9_bound as Bd
from u9_bound_check import OF
from u9_params import EX
from u9_certificate import CHOICE, LOWER
mp.dps = 90
f = lambda v, d=5: float(nstr(v, d))
QUICK = 'quick' in sys.argv


def rho_of_sigma(P, sig):
    """the rho with sigma(rho) = sig:  sigma^2 = n beta Lam(rho) rho^(n+2)/(2(1+kappa)),  Lam = ln(kappa L0/(8 sqrt2 rho))  (increasing for Lam >= 1)"""
    n = P['n']; kap = OF.num(P['kappa']); L0 = mp.pi * OF.num(P['L_over_pi']) * OF.num(P['theta'])
    be = mpf(P['c_top']) * mp.fac2(n - 1) / (mp.factorial(n) * mpf(2) ** (n // 2)); c0 = kap * L0 / (8 * sqrt(2))
    F = lambda r: n * be * log(c0 / r) * r ** (n + 2) / (2 * (1 + kap))
    hi = c0 / mp.e; assert F(hi) >= sig ** 2, 'sigma is above the range of the family (Lam >= 1)'
    lo = hi
    while F(lo) > sig ** 2: hi = lo; lo = lo / 4
    for _ in range(400):
        mid = (lo + hi) / 2
        if F(mid) > sig ** 2: hi = mid
        else: lo = mid
    return (lo + hi) / 2


def state(P, pot, rho, exact_g=True):
    b = Bd.bound(OF, P, rho); sig = b['sigma']; L0 = b['L0']; T = L0 ** 2 + sig ** 2
    a = rho ** 2 * T / (rho ** 2 + T) - sig ** 2; r = 1 / sqrt(1 / a - 1 / L0 ** 2); k = sqrt(b['Lam']) / sig
    kz, kp = S.tilted(sig, L0, r, k)
    return b, S.quantities(pot, sig, L0, r, kz, kp, mpf(1), exact_g=exact_g, q_exact=None if exact_g else k / sqrt(2))


# comb minima found by the searches of the paper (stored outputs of the repository; numerical): sigma -> g
COMB = {'pendulum': {'1e-4': 0.75337, '1e-6': 0.51975, '1e-8': 0.39776}, 'flat': {'1e-4': 0.033492, '1e-6': 0.0049358, '1e-8': 0.00078483, '1e-10': 0.00013292}, 'order6': {}}
SIGS = {'pendulum': ['4e-4', '1e-4', '4.1e-5', '1e-6', '1e-8', '1e-10', '1e-12'], 'flat': ['4e-6', '1e-6', '1e-8', '7.9e-10', '1e-10', '1e-12'],
        'order6': ['6e-9', '1e-10', '1e-12', '1.3e-15', '1e-18']}
QSIGS = {'pendulum': ['4.1e-5', '1e-8'], 'flat': ['7.9e-10', '1e-10'], 'order6': ['1.3e-15']}
rows = []; asym = []; cited = {}
print(' pot      sigma     | lower bound | g of the ripple state (exact) | bound of Theorem 8 | Gaussian state | comb search | g/lower | rem (sJg-Gamma)/Gamma')
for pot in EX:
    P = dict(EX[pot], **CHOICE[pot]); n = P['n']; p = mpf(n - 2) / (n + 2); q = mpf(n) / (n + 2)
    be = S.beta7(pot); Cn = 2 * (1 + mpf(2) / n) * (n * be / 8) ** (mpf(2) / (n + 2))
    for s in (QSIGS[pot] if QUICK else SIGS[pot]):
        sig = mpf(s); rho = rho_of_sigma(P, sig); b, qd = state(P, pot, rho)
        ell = log(1 / sig); low = mpf(LOWER[pot]) * sig ** p / (ell + mpf('2.643')) ** q if sig <= mpf(P['sigma0']) else None
        row = dict(pot=pot, sigma=s, lower=None if low is None else f(low), g=f(qd['g']), bound=f(b['g_bound']), gauss=f(Cn * sig ** p), comb=COMB[pot].get(s),
                   g_over_lower=None if low is None else f(qd['g'] / low, 4), rem=f(qd['rem'], 3), delta_u=f(b['delta_u'], 3), J=f(qd['J'], 3))
        assert qd['g'] <= b['g_bound'] and abs(qd['rem']) <= b['delta_u']
        rows.append(row)
        if (pot, s) == ('pendulum', '4.1e-5'):
            cited['pendulum_sigma0'] = dict(g=f(qd['g'], 8), g_over_lower=f(qd['g'] / low, 8), abs_rem=f(abs(qd['rem']), 6))
        if (pot, s) == ('flat', '1e-10'):
            cited['flat_1e-10_g'] = f(qd['g'], 8)
        if sig <= mpf('4.5e-4'):
            cited['max_abs_rem_sigma_le_4.5e-4'] = max(cited.get('max_abs_rem_sigma_le_4.5e-4', 0), f(abs(qd['rem']), 6))
        print(f" {pot:8s} {s:9s} | {'   --    ' if low is None else '%.3e' % row['lower']} | {row['g']:.4e} | {row['bound']:.4e} | {row['gauss']:.4e} | {'   --   ' if row['comb'] is None else '%.3e' % row['comb']} | {'  --' if low is None else '%.1f' % row['g_over_lower']} | {row['rem']:+.1e}")
print(' approach to the asymptotic constant (kappa = 1/ln(1/sigma)):  Gamma/(sigma J) (ln 1/sigma)^q / sigma^p   [limit: K_up]')
for pot in EX:
    n = EX[pot]['n']; p = mpf(n - 2) / (n + 2); q = mpf(n) / (n + 2); vals = []
    for e in ((10, 100) if QUICK else (10, 30, 100, 300, 1000)):
        sig = mpf(10) ** (-e); ell = log(1 / sig)
        P = dict(EX[pot], kappa=1 / ell, theta=Fr(99, 100), tauW=Fr(1, 13)); rho = rho_of_sigma(P, sig); b, qd = state(P, pot, rho, exact_g=False)
        vals.append((e, f(qd['ratio'] * ell ** q / sig ** p), f(b['delta_u'], 3)))
    Kup = f(Bd.bound(OF, dict(EX[pot], kappa=mpf(1), theta=Fr(99, 100), tauW=Fr(1, 13)), mpf('1e-4'))['asym'])
    asym.append(dict(pot=pot, values=[dict(sigma=f'1e-{e}', normalized=v, delta_u=d) for e, v, d in vals], K_up=Kup))
    print(f' {pot:8s} ' + '  '.join(f'1e-{e}: {v:.4f}' for e, v, d in vals) + f'   [K_up = {Kup:.4f}; delta_u at the last point: {vals[-1][2]:.1e}]')
json.dump(dict(rows=rows, asymptotic=asym, cited=cited), open(OUT + '/u9_table' + ('_quick' if QUICK else '') + '.json', 'w'), indent=1)
print('TABLE DONE')
