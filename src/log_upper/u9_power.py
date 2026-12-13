"""The three specific checks (tilt of the wave numbers, edge term, contribution outside the band) and the power check with deliberately wrong versions (numerical evidence)."""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'out'); os.makedirs(OUT, exist_ok=True); sys.path.insert(0, HERE)
from mpmath import mp, mpf, sqrt, exp, log, pi, quad, nstr
import u9_state as S
mp.dps = 60
L0 = pi / sqrt(2); out = dict(specific=[], wrong=[])
f = lambda x, d=4: float(nstr(x, d))


def run(pot, sig, r, Lam, h=mpf(1), tilt=True, flip=False):
    k = sqrt(Lam) / sig; kz, kp = S.tilted(sig, L0, r, k, tilt)
    return S.quantities(pot, sig, L0, r, kz, -kp if flip else kp, h)


print('--- specific checks (optimized family, h = 1, kappa = 1)')
print(' pot       sigma | (qz-qp)/k tilted  untilted | tilt term in A: untilted share | edge term/pred | Gamma parts: bg  edge  ripple | outside |z|>3rho share of ripple term')
for pot in ('pendulum', 'flat', 'order6'):
    n = S.POTS[pot]['n']
    for e in ((4, 8, 12) if 'quick' in sys.argv else (4, 6, 8, 10, 12)):
        sig = mpf(10) ** (-e); bp = S.best_params(pot, sig, L0)
        r, Lam, rho = bp; k = sqrt(Lam) / sig
        q = run(pot, sig, r, Lam); qu = run(pot, sig, r, Lam, tilt=False)
        T = q['T']; eps0 = q['eps0']
        edge = q['A'] / sig ** 2 - 1 / T                                  # int gamma_T C/2 (tilted: no (qz-qp) term)
        c2 = rho ** 2 * T / (rho ** 2 + 2 * T); Dpred = eps0 ** 2 * rho / sqrt(rho ** 2 + 2 * T) * c2 / rho ** 4 / 4
        tilt_share = (qu['A'] - q['A']) / qu['A']
        gam = lambda z: exp(-z * z / (2 * T)) / sqrt(2 * pi * T)
        S1 = lambda z: (lambda e_: e_ * e_ / (1 + sqrt(1 - e_ * e_)))(eps0 * exp(-z * z / (2 * rho ** 2)))
        inner = 2 * quad(lambda z: gam(z) * S.phi_stable(pot, z) * S1(z), [0, rho, 3 * rho]); outer = 2 * quad(lambda z: gam(z) * S.phi_stable(pot, z) * S1(z), [3 * rho, 6 * rho, 12 * rho, 40 * rho])
        parts = (2 * sig ** 2 / T / q['Gamma'], 2 * sig ** 2 * edge / q['Gamma'], q['Ezp'] / q['Gamma'])
        row = dict(pot=pot, sigma=float(sig), dq_tilted=f((q['qz'] - q['qp']) / k), dq_untilted=f((qu['qz'] - qu['qp']) / k), tilt_share_of_A=f(tilt_share),
                   Lam_sig2_over_rho2=f(Lam * sig ** 2 / rho ** 2), edge_over_pred=f(edge / Dpred, 6), Gamma_bg=f(parts[0]), Gamma_edge=f(parts[1]), Gamma_ripple=f(parts[2]),
                   outside_share=f(outer / (inner + outer)), g_untilted_over_g=f(qu['g'] / q['g'], 10))
        out['specific'].append(row)
        print(f" {pot:9s} 1e-{e:<2d} | {row['dq_tilted']:.1e} {row['dq_untilted']:.2e} | {row['tilt_share_of_A']:.2e} (Lam s^2/rho^2 = {row['Lam_sig2_over_rho2']:.1e}) | {row['edge_over_pred']:.5f} | {row['Gamma_bg']:.3f} {row['Gamma_edge']:.3f} {row['Gamma_ripple']:.3f} | {row['outside_share']:.1e} | g_untilted/g = {row['g_untilted_over_g']:.8f}")

print('--- power check: wrong versions; g ln^q/sigma^p should stay near a constant only for the right version')
for pot in ('pendulum', 'flat'):
    n = S.POTS[pot]['n']; p = mpf(n - 2) / (n + 2); qq = mpf(n) / (n + 2); c = S.POTS[pot]['c']
    names = ['right', 'no tilt', 'e^Lam squared', 'e^Lam sqrt', 'r exponent 1/(n+1)', 'r exponent 3/(2(n+2))', 'ripple along w']
    tab = {nm: [] for nm in names}
    for e in (4, 6, 8, 10, 12):
        sig = mpf(10) ** (-e); ell = log(1 / sig); r, Lam, rho = S.best_params(pot, sig, L0)
        norm = lambda q: f(q['g'] * ell ** qq / sig ** p, 5)
        tab['right'].append(norm(run(pot, sig, r, Lam)))
        tab['no tilt'].append(norm(run(pot, sig, r, Lam, tilt=False)))
        tab['e^Lam squared'].append(norm(run(pot, sig, r, 2 * Lam)))
        tab['e^Lam sqrt'].append(norm(run(pot, sig, r, Lam / 2)))
        for nm, ex in (('r exponent 1/(n+1)', mpf(1) / (n + 1)), ('r exponent 3/(2(n+2))', mpf(3) / (2 * (n + 2)))):
            r2 = (sig ** 2 / (c * Lam)) ** ex
            Lam2 = log(L0 / (8 * sqrt(2) * r2))
            tab[nm].append(norm(run(pot, sig, r2, Lam2)) if Lam2 > 0 else None)
        tab['ripple along w'].append(norm(run(pot, sig, r, Lam, flip=True)))
    out['wrong'].append(dict(pot=pot, sigmas=[1e-4, 1e-6, 1e-8, 1e-10, 1e-12], table=tab))
    print(f' {pot}: g ln^q/sigma^p at sigma = 1e-4, 1e-6, 1e-8, 1e-10, 1e-12')
    for nm in names: print(f'   {nm:24s}', '  '.join('   --   ' if v is None else f'{v:9.4g}' for v in tab[nm]))
tp = out['wrong'][0]['table']; broken = ['e^Lam squared', 'r exponent 1/(n+1)', 'r exponent 3/(2(n+2))', 'ripple along w']
growth = [tp[k][-1] / tp[k][0] for k in broken]
out['cited'] = dict(right_first=tp['right'][0], right_last=tp['right'][-1], growth_min=min(growth), growth_max=max(growth))
print('pendulum: growth of g sqrt(ln 1/sigma) from 1e-4 to 1e-12 for the broken versions:', ', '.join(f'{v:.3g}' for v in growth))
json.dump(out, open(OUT + '/u9_power' + ('_quick' if 'quick' in sys.argv else '') + '.json', 'w'), indent=1)
