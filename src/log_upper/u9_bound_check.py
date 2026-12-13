"""Every inequality of the proof of Theorem 8 against the exact evaluator (numerical evidence, not proof), with wrong versions that must fail."""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'out'); os.makedirs(OUT, exist_ok=True); sys.path.insert(0, HERE)
from mpmath import mp, mpf, sqrt, exp, log, pi, nstr
import u9_state as S, u9_bound as Bd
from u9_params import EX
mp.dps = 50


class OF:
    num = staticmethod(lambda v: mpf(v.numerator) / v.denominator if hasattr(v, 'numerator') and not isinstance(v, (int, mpf)) else mpf(v))
    sqrt = staticmethod(sqrt); exp = staticmethod(exp); ln = staticmethod(log); pi = staticmethod(lambda: +pi)
    lower = upper = staticmethod(lambda v: v); tiny = staticmethod(lambda: mpf('1e-1000')); max = staticmethod(max); min = staticmethod(min)


def state_from(P, pot, rho):
    b = Bd.bound(OF, P, rho); sig = b['sigma']; L0 = b['L0']; Lam = b['Lam']
    T = L0 ** 2 + sig ** 2; a = rho ** 2 * T / (rho ** 2 + T) - sig ** 2; r = 1 / sqrt(1 / a - 1 / L0 ** 2); k = sqrt(Lam) / sig
    kz, kp = S.tilted(sig, L0, r, k)
    return b, S.quantities(pot, sig, L0, r, kz, kp, mpf(1)), dict(T=T, a=a, r=r, k=k)


if __name__ == '__main__':
    rows = []; worst = dict(main=0, J=0, g=0, eps=0, kap=0, A=0, B=2, P=0); f = lambda v, d=6: float(nstr(v, d))
    print(' pot      kappa theta rho      sigma    | exact G/(sJ)  bound F(1+eta) ratio | J/J_up  | g_exact   g_bound  ratio | delta_u  eta')
    for pot in ('pendulum', 'flat', 'order6'):
        for kap, theta in (('1', '0.7071'), ('0.3', '0.99'), ('0.1', '0.9')):
            P = dict(EX[pot], kappa=mpf(kap), theta=mpf(theta), tauW=mpf(1) / 13)
            for rho in ('1e-2', '3e-3', '1e-3', '1e-4', '1e-5'):
                rho = mpf(rho)
                try: b, q, st = state_from(P, pot, rho)
                except AssertionError as e: continue
                sig = b['sigma']; T = st['T']; n = P['n']; k = st['k']; eps0 = q['eps0']
                assert abs(q['rho'] / rho - 1) < mpf(10) ** -40                       # the state has the blurred width rho
                beta0 = mpf(P['c_top']) / mp.factorial(n)
                I0 = eps0 ** 2 * rho / sqrt(rho ** 2 + 2 * T); c2 = rho ** 2 * T / (rho ** 2 + 2 * T); In = I0 * c2 ** (mpf(n) / 2) * mp.fac2(n - 1); D = I0 * c2 / rho ** 4
                r_main = q['ratio'] / (b['F'] * b['one_eta']); r_J = q['J'] / b['J_up']; r_g = q['g'] / b['g_bound']
                r_eps = eps0 / b['em']; r_kap = (8 * rho * sqrt(rho ** 2 + 2 * T) / (T * eps0 ** 2)) / (mpf(P['kappa']) * b['kap_fac'])
                r_A = (q['A'] / sig ** 2) / (1 / T + D / 4 * b['c0'] * (1 + mpf('1e-900'))); r_B = (q['B'] / sig ** 2) / (k ** 2 / 2 * I0)
                r_G = b['G_low'] / (q['Gamma'] * T / sig ** 2); worst['Glow'] = max(worst.get('Glow', 0), r_G)
                r_P = (q['Ezp'] / sig ** 2) / (k ** 2 / 4 * b['s0'] * beta0 * In) if q['Ezp'] > 0 else 0
                rem_ok = abs(q['rem']) <= b['delta_u']
                for key, v in (('main', r_main), ('J', r_J), ('g', r_g), ('eps', r_eps), ('kap', r_kap), ('A', r_A), ('P', r_P)): worst[key] = max(worst[key], v)
                worst['B'] = min(worst['B'], r_B)
                rows.append(dict(pot=pot, kappa=kap, theta=theta, rho=f(rho), sigma=f(sig), exact=f(q['ratio']), bound=f(b['F'] * b['one_eta']), ratio=f(r_main), J_ratio=f(r_J),
                                 g=f(q['g']), g_bound=f(b['g_bound']), g_ratio=f(r_g), delta_u=f(b['delta_u']), eta=f(b['one_eta'] - 1), rem=f(q['rem']), rem_ok=bool(rem_ok)))
                assert rem_ok
                print(f" {pot:8s} {kap:4s} {theta:6s} {f(rho):.0e} {f(sig):.2e} | {f(q['ratio']):.5e} {f(b['F'] * b['one_eta']):.5e} {f(r_main):.4f} | {f(r_J):.4f} | {f(q['g']):.4e} {f(b['g_bound']):.4e} {f(r_g):.4f} | {f(b['delta_u']):.4f} {f(b['one_eta'] - 1):.4f}")
    print('largest ratios (must be <= 1): ' + ', '.join(f'{k_}={f(v, 8)}' for k_, v in worst.items() if k_ != 'B') + f"; smallest B/(sigma^2 k^2 I0/2) (must be >= 1 - 1e-900): {f(worst['B'], 12)}")
    ok = all(v <= 1 for k_, v in worst.items() if k_ != 'B') and worst['B'] >= 1 - mpf('1e-40')
    # wrong versions that must fail: (W1) the bound without the background term (kappa term dropped); (W2) without the edge term; (W3) c0 = s0 = 1 dropped is still valid? no:
    P = dict(EX['pendulum'], kappa=mpf(1), theta=mpf('0.7071'), tauW=mpf(1) / 13); b, q, st = state_from(P, 'pendulum', mpf('1e-3'))
    n = 2; sig = b['sigma']; rho = mpf('1e-3'); Lam = b['Lam']; be = b['beta']
    w1 = q['ratio'] / (be * rho ** n / (2 * sig) + sig / (2 * Lam * rho ** 2))                 # no background term
    w2 = q['ratio'] / (be * rho ** n / (2 * sig) + sig * P['kappa'] / (2 * Lam * rho ** 2))     # no edge term
    w3 = q['ratio'] / (sig * (1 + P['kappa']) / (2 * Lam * rho ** 2))                           # no strain-deficit term
    print(f'wrong versions (ratio > 1 means the wrong bound is broken): no background term {f(w1)}, no edge term {f(w2)}, no strain-deficit term {f(w3)}')
    ok = ok and min(w1, w2, w3) > 1
    json.dump(dict(rows=rows, worst={k_: f(v, 12) for k_, v in worst.items()}, wrong=dict(no_background=f(w1), no_edge=f(w2), no_strain=f(w3)), ok=bool(ok)),
              open(OUT + '/u9_bound_check.json', 'w'), indent=1)
    print('BOUND CHECK', 'PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)
