"""Stage U3, break attempt (B): take away one condition of class (F2) at a time.

(B1) phi_max >= 4.  V_A = (3A/4) z^2 + (1+2A) cos z - (A/8) cos 2z:  phi = (1-cos z)(1 + A(1-cos z)), phi_max = 2 + 4A at the well z = pi, c4 = 1 for all A.
     Thin Gaussians at the well, thin along w (the direction in which the round eye sees the well stretch, Proposition U-D of stage U2):
     closed form (Lemma G of stage U2) and the mixture evaluator.  Prediction (PLAN_U3.md): sigma g -> 1 - 2A, negative for A > 1/2.
(B2) psi^2 <= C2 phi with psi = -V'.  (i) a constant force (V -> V + eps z) breaks V'^2 <= C2 phi at the top but must not change R at all.
     (ii) c4 -> 0 (C2 = 2/c4 -> infinity): the Gaussian floor of V_b against sqrt(c4) and against the flat-top value (3/4)(c6 sigma)^(1/3).
python3 u3_break.py      writes out/u3_break.json"""
import json, math
import numpy as np
from scipy.optimize import minimize_scalar
import u2core as C
import u3pots as P3

out = {}
# ------------------------------------------------------------------ (B1)
sigma = 0.02; rows = []; mu = np.array([math.pi, 0.0])
for A in (0.0, 0.3, 0.45, 0.5, 0.55, 0.7, 1.0):
    pot = P3.fastwell(A) if A > 0 else C.pendulum(); best = None
    for aw in (1e-4, 1e-2, 1.0):                                   # variance along w (units sigma^2);  along v: bv sigma^2
        for bv in (1.0, 4.0, 16.0, 64.0):
            Cm = C.C_vw(bv * sigma ** 2, aw * sigma ** 2); g = C.gauss_gap_1dof(pot, mu, Cm, sigma)
            if best is None or g < best[0]: best = (g, aw, bv, Cm)
    g, aw, bv, Cm = best; ev = C.Field([(1.0, mu, Cm)], sigma).gap(pot)
    rows.append(dict(A=A, phi_max=2 + 4 * A, nu=1 - 2 * A, sigma_g_closed=g * sigma, sigma_g_evaluator=ev['g'] * sigma, predicted_limit=1 - 2 * A, var_w_over_sigma2=aw, var_v_over_sigma2=bv, R=1 - g * sigma))
    print('A=%.2f phi_max=%.2f:  smallest sigma*g over thin Gaussians at the well = %+.4f (closed form), %+.4f (evaluator);  prediction 1 - 2A = %+.2f  ->  %s'
          % (A, 2 + 4 * A, g * sigma, ev['g'] * sigma, 1 - 2 * A, 'g < 0: THE LAW BREAKS' if g < 0 else 'g > 0'))
out['B1_fast_well'] = rows
assert all((r['sigma_g_closed'] < 0) == (r['A'] > 0.5) for r in rows if r['A'] != 0.5) and max(abs(r['sigma_g_closed'] - r['sigma_g_evaluator']) for r in rows) < 1e-6

# ------------------------------------------------------------------ (B2 i) a constant force changes nothing
rng = np.random.default_rng(7); pen = C.pendulum(); eps = 0.37
til = C.Pot('tilted pendulum', lambda z: -np.sin(z) + eps, pen.V2, pen.V3, lambda z: pen.f0(z) + eps, pen.phi)
dR = 0.0
for centre in ((0.0, 0.0), (0.8, 0.2), (2.5, -0.3)):
    for _ in range(4):
        st = C.random_state(rng, 0.05, hi=0.5, center=centre); F = C.Field(st, 0.05); dR = max(dR, abs(F.gap(pen)['R'] - F.gap(til)['R']))
print('constant force eps = %.2f (V\'^2 <= C2 phi fails at the top, since V\'(0) = eps): largest change of R over 12 mixtures = %.1e' % (eps, dR))
out['B2_constant_force'] = dict(eps=eps, max_change_of_R=dR); assert dR < 1e-12

# ------------------------------------------------------------------ (B2 ii) c4 -> 0: the Gaussian floor
rows = []
for c4 in (1.0, 0.1, 0.01, 0.001, 0.0):
    b = (c4 - 1) / 12; pot = P3.family(b) if c4 != 1.0 else C.pendulum()
    c6 = -((1 - 4 * b) + 64 * b)                                           # V^(6)(0) = -(a + 64 b) = -(1 + 60 b):  phi = c4 z^2/2 + c6 z^4/24 + ...
    for sg in (1e-4, 1e-6, 1e-8):
        f = lambda lb: C.g_aligned(0.0, math.exp(lb), sg, C.mean_phi(pot, math.exp(lb) / 2))
        r = minimize_scalar(f, bounds=(math.log(sg ** 2), math.log(2 * math.pi ** 2)), method='bounded', options={'xatol': 1e-10})
        flat = 0.75 * (abs(c6) * sg) ** (1 / 3)
        rows.append(dict(c4=c4, c6=c6, sigma=sg, gauss_floor=r.fun, sqrt_c4=math.sqrt(c4), flat_value=flat, crossover_c4=(abs(c6) * sg) ** (2 / 3)))
        print('c4=%-6g sigma=%.0e: Gaussian floor %.5f   sqrt(c4) = %.5f   (3/4)(|c6| sigma)^(1/3) = %.5f   [crossover c4 ~ (c6 sigma)^(2/3) = %.1e]' % (c4, sg, r.fun, math.sqrt(c4), flat, (abs(c6) * sg) ** (2 / 3)))
out['B2_c4_to_zero'] = rows
json.dump(out, open('out/u3_break.json', 'w'), indent=1)
print('U3 BREAK ATTEMPTS DONE')
