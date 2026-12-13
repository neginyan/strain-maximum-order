"""Certified constants of the upper bound with the logarithm (Theorem 8, Corollary 9, Table 1), in two independent interval arithmetics.

(1) iv.py: outward-rounded intervals on Python's decimal module (standard library only; the same module as src/order_n);
(2) mpmath.iv (binary intervals, 200 bits).
Both evaluate the same formulas (u9_bound.bound) at rho1; by the monotonicity proved in Appendix D (Step 5) the value at rho1 bounds the whole
range 0 < sigma <= sigma(rho1), and the script checks sigma(rho1) >= sigma0 of the paper.  Upper bounds are rounded up, C3 up, cLam down."""
import os, sys, json, math
from fractions import Fraction as Fr
from decimal import Decimal as Dc
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'out'); os.makedirs(OUT, exist_ok=True); sys.path.insert(0, HERE)
import iv as IV
import mpmath
from mpmath import iv as miv
import u9_bound as Bd
from u9_params import EX

miv.prec = 200


class ODec:                                                    # decimal intervals
    @staticmethod
    def num(v): return v if isinstance(v, IV.Iv) else IV.Iv(Fr(v)) if isinstance(v, (int, Fr)) else IV.Iv(Dc(v))
    sqrt = staticmethod(IV.sqrt); exp = staticmethod(IV.exp); ln = staticmethod(IV.ln); pi = staticmethod(lambda: IV.PI)
    lower = staticmethod(lambda v: v.lo); upper = staticmethod(lambda v: v.hi); tiny = staticmethod(lambda: IV.Iv(Dc('1e-1000')))
    max = staticmethod(lambda a, b: IV.Iv(max(a.lo, b.lo), max(a.hi, b.hi))); min = staticmethod(lambda a, b: IV.Iv(min(a.lo, b.lo), min(a.hi, b.hi)))


class OMp:                                                     # mpmath intervals
    @staticmethod
    def num(v):
        if isinstance(v, Fr): return miv.mpf(v.numerator) / miv.mpf(v.denominator)
        return miv.mpf(v)
    sqrt = staticmethod(miv.sqrt); exp = staticmethod(miv.exp); ln = staticmethod(miv.log); pi = staticmethod(lambda: miv.pi)
    lower = staticmethod(lambda v: miv.mpf(v).a); upper = staticmethod(lambda v: miv.mpf(v).b); tiny = staticmethod(lambda: miv.mpf('1e-1000'))
    max = staticmethod(lambda a, b: miv.mpf([max(a.a, b.a), max(a.b, b.b)])); min = staticmethod(lambda a, b: miv.mpf([min(a.a, b.a), min(a.b, b.b)]))


CHOICE = {  # kappa, theta = L0/L, rho1 (exact decimals); tau_W = 1/13 as in the paper
    'pendulum': dict(kappa=Fr(1, 2), theta=Fr(99, 100), tauW=Fr(1, 13), rho1='7.692e-3'),
    'flat': dict(kappa=Fr(3, 10), theta=Fr(99, 100), tauW=Fr(1, 13), rho1='9.483e-4'),
    'order6': dict(kappa=Fr(1, 5), theta=Fr(99, 100), tauW=Fr(1, 13), rho1='1.832e-4'),
}
# the same states on a wider range of resolutions (upper bound only; beyond sigma0 the paper has no lower bound for every state)
WIDE = {'pendulum': '3e-2', 'flat': '2e-2', 'order6': '1e-2'}
# the lower bounds of the paper (Table 1): g >= c sigma^p/(ln(1/sigma) + 2.643)^q for sigma <= sigma0
LOWER = {'pendulum': '0.0685', 'flat': '0.0250', 'order6': '0.0091'}


def sig_down(m):
    """m rounded down to four significant digits"""
    e = math.floor(math.log10(m)) - 3
    s = math.floor(m / 10 ** e * (1 - 1e-12)) * 10 ** e
    return float('%.3e' % s) if float('%.3e' % s) <= m else s


def Bd_pw(O, a, b): return O.exp(b * O.ln(a))


def up(O, v, d): f = float(O.upper(v)); return math.ceil(f * 10 ** d * (1 + 1e-12)) / 10 ** d
def dn(O, v, d): f = float(O.lower(v)); return math.floor(f * 10 ** d * (1 - 1e-12)) / 10 ** d


def run(pot, O, wide=False):
    P = dict(EX[pot], **CHOICE[pot])
    if wide: P['rho1'] = WIDE[pot]
    b = Bd.bound(O, P, P['rho1'])
    assert float(O.lower(b['sigma'])) >= float(P['sigma0']), 'sigma(rho1) is below sigma0'
    n = P['n']
    r = dict(n=n, kappa=str(P['kappa']), theta=str(P['theta']), rho1=P['rho1'], sigma0=P['sigma0'],
             sigma_at_rho1=sig_down(float(O.lower(b['sigma']))), gauss_C=up(O, 2 * (1 + O.num(Fr(2, n))) * Bd_pw(O, n * b['beta'] / 8, O.num(Fr(2, n + 2))), 4), Lambda_min=dn(O, b['Lam'], 4), eps0_max=up(O, b['em'], 4),
             eta=up(O, b['one_eta'] - 1, 5), J_up=float(O.upper(b['J_up'])), delta_T20=up(O, b['delta_T20'], 4), delta_direct=up(O, b['delta_dir'], 4), delta_u=up(O, b['delta_u'], 4),
             A_coef=up(O, b['A_coef'], 4), C_up=up(O, b['C_up'], 4), C3=up(O, b['C3'], 3), C_same=up(O, b['C_same'], 4), cLam=dn(O, b['cLam'], 5), C_paper=up(O, b['C_paper'], 4),
             asym_upper=up(O, b['asym'], 4), asym_lower=dn(O, b['asym_low'], 5), asym_ratio=up(O, b['asym_ratio'], 2), lower_c=LOWER[pot],
             two_sided_ratio=up(O, b['C_same'] / O.num(LOWER[pot]), 1))
    return r


if __name__ == '__main__':
    out = {}; ok = True
    for pot in EX:
        a = run(pot, ODec); b = run(pot, OMp); out[pot] = dict(decimal=a, mpmath_iv=b)
        same = all(a[k] == b[k] or (isinstance(a[k], float) and abs(a[k] - b[k]) <= 1.5e-4 * abs(a[k])) for k in a)
        ok = ok and same
        n = a['n']; p = f'{n - 2}/{n + 2}'; q = f'{n}/{n + 2}'
        print(f"== {pot} (n = {n}): kappa = {a['kappa']}, L0 = {a['theta']} L, rho1 = {a['rho1']}; range 0 < sigma <= {a['sigma_at_rho1']:.3e} (paper sigma0 = {a['sigma0']})")
        print(f"   Lambda >= {a['Lambda_min']}, eps0 <= {a['eps0_max']}, eta <= {a['eta']}, J <= {a['J_up']:.3e}, delta: Theorem 22 {a['delta_T20']}, direct {a['delta_direct']} -> delta_u = {a['delta_u']}")
        print(f"   g(state) <= {a['A_coef']} sigma^({p}) / Lambda_*(sigma)^({q})")
        print(f"   g(state) <= {a['C_up']} sigma^({p}) / (ln(1/sigma) - {a['C3']})^({q})")
        print(f"   g(state) <= {a['C_same']} sigma^({p}) / (ln(1/sigma) + 2.643)^({q})        [lower bound of the paper: {a['lower_c']}; ratio <= {a['two_sided_ratio']}]")
        print(f"   g(state) <= {a['C_paper']} sigma^({p}) / Lambda(sigma)^({q})   (Lambda of the paper; Lambda_* >= {a['cLam']} Lambda)")
        print(f"   asymptotic constants: upper {a['asym_upper']}, lower (Theorem 10) {a['asym_lower']}, ratio <= {a['asym_ratio']}")
        w = run(pot, ODec, True); w2 = run(pot, OMp, True); out[pot]['wide_decimal'] = w; out[pot]['wide_mpmath_iv'] = w2
        same = same and all(w[k] == w2[k] or (isinstance(w[k], float) and abs(w[k] - w2[k]) <= 1.5e-4 * abs(w[k])) for k in w); ok = ok and same
        print(f"   wide range 0 < sigma <= {w['sigma_at_rho1']:.3e} (rho1 = {w['rho1']}): g(state) <= {w['C_up']} sigma^({p}) / (ln(1/sigma) - {w['C3']})^({q}),  delta_u = {w['delta_u']}, eta <= {w['eta']};  Gaussian state: {w['gauss_C']} sigma^({p})")
        print('   the two interval arithmetics agree' if same else '   THE TWO INTERVAL ARITHMETICS DISAGREE: ' + str({k: (a[k], b[k]) for k in a if a[k] != b[k]}))
    json.dump(out, open(OUT + '/u9_certificate.json', 'w'), indent=1)
    print('CERTIFICATE', 'PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)
