"""Brute-force check of the evaluator u9_state.py from the definitions, at moderate sigma (numerical evidence).

The unblurred density mu and the fields mu*f are put on a grid; the Gaussian blur is done by FFT; the score is grad(rho)/rho;
R = E[s(Y).f(X)]/(sigma^2 E|s|^2) is Eq. (4) of the paper, g = (1-R)/sigma.  No phase average, no decomposition, no closed form of
the blurred density is used.  Compared with u9_state.quantities (closed forms + phase average + one-dimensional integrals)."""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'out'); os.makedirs(OUT, exist_ok=True); sys.path.insert(0, HERE)
from mpmath import mp, mpf
import u9_state as S

mp.dps = 30


def brute(pot, sig, L0, r, kz, kp, h, box=24.0, n=4096):
    x = (np.arange(n) - n // 2) * (2 * box / n); dx = x[1] - x[0]
    Zg, Pg = np.meshgrid(x, x, indexing='ij')
    mu = np.exp(-(Zg ** 2 + Pg ** 2) / (2 * L0 ** 2)) / (2 * np.pi * L0 ** 2) * (1 + h * np.exp(-Zg ** 2 / (2 * r ** 2)) * np.cos(kz * Zg + kp * Pg))
    mu /= mu.sum() * dx * dx
    d = {j: float(v) for j, v in S.POTS[pot]['d'].items()}
    Vp = sum(dj * np.sin(j * Zg) for j, dj in d.items())                # V'(z)
    kap = 1 - (1 + sum(j * dj * np.cos(j * Zg) for j, dj in d.items())) / 2   # kappa(z) = 1 - phi/2
    f = 2 * np.pi * np.fft.fftfreq(n, d=dx); KZ, KP = np.meshgrid(f, f, indexing='ij')
    gh = np.exp(-sig ** 2 * (KZ ** 2 + KP ** 2) / 2)
    blur = lambda u: np.real(np.fft.ifft2(np.fft.fft2(u) * gh))
    muh = np.fft.fft2(mu)
    rho = np.real(np.fft.ifft2(muh * gh)); rz = np.real(np.fft.ifft2(1j * KZ * muh * gh)); rp = np.real(np.fft.ifft2(1j * KP * muh * gh))
    Fz = blur(mu * Pg); Fp = blur(-mu * Vp)
    m = rho > 1e-9 * rho.max()
    sz = np.where(m, rz / np.where(m, rho, 1), 0); sp = np.where(m, rp / np.where(m, rho, 1), 0)
    w = dx * dx
    I = np.sum(rho * (sz ** 2 + sp ** 2) * m) * w                       # E|s|^2
    sF = np.sum((sz * Fz + sp * Fp) * m) * w                            # E[s(Y).f(X)]
    R = sF / (sig ** 2 * I); g = (1 - R) / sig
    sv = (sz + sp) / np.sqrt(2); sw = (sz - sp) / np.sqrt(2)
    A = sig ** 2 * np.sum(rho * sw ** 2 * m) * w; B = sig ** 2 * np.sum(rho * sv ** 2 * m) * w
    Gam = sig ** 2 * np.sum(rho * ((1 - kap) * sv ** 2 + (1 + kap) * sw ** 2) * m) * w
    return dict(A=A, B=B, J=sig ** 2 * I, Gamma=Gam, g=g, R=R)


if __name__ == '__main__':
    cases = [('pendulum', 0.20, 2.2, 0.6, 9.0, 1.0, True), ('pendulum', 0.12, 2.2214414690791831, 0.4, 14.0, 0.5, True),
             ('pendulum', 0.12, 2.2214414690791831, 0.4, 14.0, 0.5, False), ('flat', 0.15, 2.2, 0.7, 11.0, 1.0, True),
             ('order6', 0.15, 2.0, 0.8, 10.0, 0.8, True), ('flat', 0.08, 2.2, 0.35, 20.0, 1.0, False)]
    res = []; worst = 0
    for pot, sig, L0, r, k, h, tilt in cases:
        kz, kp = S.tilted(mpf(sig), mpf(L0), mpf(r), mpf(k), tilt)
        q = S.quantities(pot, mpf(sig), mpf(L0), mpf(r), kz, kp, mpf(h))
        b = brute(pot, sig, L0, r, float(kz), float(kp), h)
        rel = {key: abs(b[key] / float(q[key]) - 1) for key in ('A', 'B', 'J', 'Gamma', 'g')}
        worst = max(worst, max(rel.values()))
        res.append(dict(pot=pot, sigma=sig, L0=L0, r=r, k=k, h=h, tilt=tilt, g_definition=b['g'], g_formula=float(q['g']),
                        Gamma_over_sigmaJ=float(q['ratio']), rel_diff=rel))
        print(f"{pot:9s} sig={sig} r={r} k={k} h={h} tilt={tilt}: g(def)={b['g']:.9f} g(formula)={float(q['g']):.9f}  rel diffs "
              + ' '.join(f'{k_}={v:.1e}' for k_, v in rel.items()))
    print('largest relative difference:', f'{worst:.2e}')
    json.dump(dict(cases=res, worst_rel_diff=worst), open(OUT + '/u9_bruteforce.json', 'w'), indent=1)
    assert worst < 1e-5
