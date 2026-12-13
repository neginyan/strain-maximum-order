"""Stage U4: break attempts against Theorem 9 of stage U3 (and its constants), with state families that stages U2/U3 did not use.

  D1  signed mixtures: a wide Gaussian minus a narrower one, plus a free third component (2-3 components, free orientations; must stay >= 0)
  D2  discrete-teeth combs: N Gaussian teeth in a row along v (thin along v, long along w) under a Gaussian envelope, plus a broad background
  D3  combs with structure along p as well: (a) a 2-D lattice of blobs (rows along w), (b) a comb whose teeth are tilted by an angle alpha
  D4  states that straddle the top and the well (components at z = 0 and z = pi, or one long state along z)

For each found state: g, Gamma, J, the proved lower bound of Theorem 9(a)  omega_o c_X/sqrt(Lambda)  (outside states, Gamma >= K_o M4 sigma^2),
the main-term inequality (Theorem 3) and the outside inequality sigma J g >= omega_o Gamma (Theorem 5), the Gaussian floor (Lemma G, closed form),
and, for reference only (not a finite-sigma theorem), the asymptotic constant sqrt(nu c4)/8/sqrt(ln 1/sigma) of Corollary 12.
Evaluation: gap_light (chunked, global grid aligned with the family), cross-checked against u4eval.Eval on small states.
python3 u4_break.py [quick]      writes out/u4_break.json"""
import json, math, sys, time
import numpy as np
from scipy.optimize import minimize, minimize_scalar
import u4eval as U

QUICK = len(sys.argv) > 1 and sys.argv[1] == 'quick'
EXTRA = len(sys.argv) > 1 and sys.argv[1] == 'extra'
S2 = math.sqrt(2.0)
np.seterr(over='ignore', under='ignore')


def gap_light(st, sigma, pot, theta, h, span=6.5, chunk=40000):
    """J, A, B, Jp, N (two payments), Gamma, N0 on a global grid in the frame at angle theta; chunked over grid points"""
    s2 = sigma * sigma; I2 = np.eye(2); E = U.rot(theta); e1, e2 = E[:, 0], E[:, 1]
    w = st.w; mu = st.mu; C = st.C; Sig = C + s2 * I2; Si = np.linalg.inv(Sig); logdet = np.log(np.linalg.det(Sig)); CSi = np.einsum('kij,kjl->kil', C, Si)
    Pzz = (C - np.einsum('kij,kjl->kil', CSi, C))[:, 0, 0]
    sd1 = np.sqrt(np.einsum('i,kij,j->k', e1, Sig, e1)); sd2 = np.sqrt(np.einsum('i,kij,j->k', e2, Sig, e2)); c1 = mu @ e1; c2 = mu @ e2
    keep = np.abs(w) > 1e-14 * np.abs(w).max()
    lo1, hi1 = (c1 - span * sd1)[keep].min(), (c1 + span * sd1)[keep].max(); lo2, hi2 = (c2 - span * sd2)[keep].min(), (c2 + span * sd2)[keep].max()
    a1 = np.arange(lo1, hi1 + h[0], h[0]); a2 = np.arange(lo2, hi2 + h[1], h[1]); n1, n2 = len(a1), len(a2)
    if n1 * n2 * len(w) > 6e8: raise ValueError('too large')
    lw = np.log(np.abs(w)); sg = np.sign(w); acc = np.zeros(8); minr = np.inf; maxr = 0.0
    rows = max(1, chunk // n2)
    for i0 in range(0, n1, rows):
        r1 = a1[i0:i0 + rows]; dist = np.maximum(0, np.maximum(r1[0] - c1, c1 - r1[-1])) / sd1
        act = keep & (dist < 9.5)                                         # components that matter on this strip (the others contribute < e^-45 relative)
        if not act.any(): continue
        G1, G2 = np.meshgrid(r1, a2, indexing='ij'); Y = G1.reshape(-1, 1) * e1 + G2.reshape(-1, 1) * e2
        D = Y[None] - mu[act][:, None]; g = -np.einsum('kij,knj->kni', Si[act], D)
        L = 0.5 * np.einsum('kni,kni->kn', D, g) - math.log(2 * math.pi) - 0.5 * logdet[act][:, None] + lw[act][:, None]
        Mx = L.max(0); T = sg[act][:, None] * np.exp(L - Mx); tot = T.sum(0); rho = np.exp(Mx) * tot
        minr = min(minr, float(rho.min())); maxr = max(maxr, float(rho.max()))
        ok = tot > 1e-13 * np.abs(T).sum(0); tot = np.where(ok, tot, 1.0); pi = T / tot; rho = np.where(ok, rho, 0.0)
        s = np.einsum('kn,kni->ni', pi, g); st_ = sigma * s; stv = st_ @ U.EV; stw = st_ @ U.EW; stp = st_[:, 1]
        mz = mu[act][:, 0][:, None] + np.einsum('kj,knj->kn', CSi[act][:, 0, :], D)
        fd = np.einsum('kn,kn->n', pi, U.f0_diff(pot, mz, Y[None, :, 0], Pzz[act][:, None] + 0 * mz))
        ph = pot.phi(Y[:, 0]); wt = rho * h[0] * h[1]
        acc += [wt.sum(), wt @ (stv ** 2 + stw ** 2), wt @ (stw ** 2), wt @ (stv ** 2), wt @ (stp ** 2), wt @ (s[:, 1] * fd),
                wt @ (0.5 * ph * stv ** 2 + (2 - 0.5 * ph) * stw ** 2), wt @ (0.5 * ph * stv ** 2)]
    m = acc[0]; J, A, B, Jp, N, Gam, N0 = acc[1:] / m
    return dict(mass=m, J=J, A=A, B=B, Jp=Jp, N=N, sJg=2 * A + N, g=(2 * A + N) / (sigma * J), Gamma=Gam, N0=N0, var_z=st.var_z(), min_rho_ratio=minr / maxr, grid=(n1, n2))


# ------------------------------------------------------------------ the families (parameters are logs of lengths in units of sigma unless stated)
def D2_comb(x, sigma, centre=(0.0, 0.0), tilt=0.0):
    d, tv, Lv, Lt, Lw, beta = np.exp(x[:6]); d, tv, Lv, Lt, Lw = (q * sigma for q in (d, tv, Lv, Lt, Lw)); beta = min(beta, 50.0)
    nmax = min(int(3.5 * Lv / d), 60); comps = []; R = U.rot(tilt); T = np.stack([U.EV, U.EW], 1) @ R            # tooth axes: (v, w) rotated by tilt
    for j in range(-nmax, nmax + 1):
        v = j * d; comps.append((math.exp(-v * v / (2 * Lv * Lv)), np.asarray(centre) + T @ np.array([v, 0.0]), T @ np.diag([tv * tv, Lt * Lt]) @ T.T))
    tot = sum(c[0] for c in comps); comps.append((beta * tot, np.asarray(centre), T @ np.diag([Lv * Lv, Lw * Lw]) @ T.T)); return U.State(comps)


def D2s_comb(x, sigma, centre=(0.0, 0.0), tmax=7.0):
    """signed comb: N(Lv, Lw) - s c N(Lv, Lt) + c N_v(Lv) N_w(Lt) d sum_j N(v; j d, tv^2),  c = Lt/Lw <= 1, 0 <= s <= 1 (non-negative).
    With d = 2 pi sigma/k0, tv = sigma/k0^3, s = 1, Lt = (1/Lw^2 + 1/ell^2)^(-1/2) this is EXACTLY the harmonic comb of stages U2/U3
    (Poisson summation: 1 + 2 sum_n exp(-n^2/(2 k0^4)) cos(n k0 v/sigma) = d sum_j N(v; j d, tv^2))."""
    d, tv, Lv, Lw = (math.exp(q) * sigma for q in (x[0], x[1], x[2], x[4])); Lt = Lw / (1 + math.exp(-x[3])); sfrac = 1 / (1 + math.exp(-x[5])); c = Lt / Lw
    T = np.stack([U.EV, U.EW], 1); comps = [(1.0, np.asarray(centre), T @ np.diag([Lv * Lv, Lw * Lw]) @ T.T)]
    if sfrac > 1e-12: comps.append((-sfrac * c, np.asarray(centre), T @ np.diag([Lv * Lv, Lt * Lt]) @ T.T))
    S = Lv * Lv + tv * tv; nmax = min(int(tmax * Lv / d), 150)
    for j in range(-nmax, nmax + 1):
        vj = j * d; wj = c * d * math.exp(-vj * vj / (2 * S)) / math.sqrt(2 * math.pi * S)
        comps.append((wj, np.asarray(centre) + T @ np.array([vj * Lv * Lv / S, 0.0]), T @ np.diag([tv * tv * Lv * Lv / S, Lt * Lt]) @ T.T))
    return U.State(comps)


def u2_comb_x(k0, ell, M, eta, sigma):
    """parameters of D2s_comb that reproduce stage U2's comb (k0, ell, M, eta) exactly"""
    Lw = M * ell; Lv = eta * ell; Lp = 1 / math.sqrt(1 / Lw ** 2 + 1 / ell ** 2); r = Lp / Lw
    return [math.log(2 * math.pi / k0), math.log(1 / k0 ** 3), math.log(Lv / sigma), math.log(r / (1 - r)), math.log(Lw / sigma), 30.0]


def D3_lattice(x, sigma, centre=(0.0, 0.0)):
    d, tv, Lv, dw, tw, Lw = np.exp(x[:6]); d, tv, Lv, dw, tw, Lw = (q * sigma for q in (d, tv, Lv, dw, tw, Lw))
    nv = min(int(3.0 * Lv / d), 25); nw = min(int(3.0 * Lw / dw), 6); comps = []; T = np.stack([U.EV, U.EW], 1)
    for i in range(-nv, nv + 1):
        for j in range(-nw, nw + 1):
            v, ww = i * d, j * dw; comps.append((math.exp(-v * v / (2 * Lv * Lv) - ww * ww / (2 * Lw * Lw)), np.asarray(centre) + T @ np.array([v, ww]), T @ np.diag([tv * tv, tw * tw]) @ T.T))
    return U.State(comps)


def D1_signed(x, sigma, centre=(0.0, 0.0)):
    a1, b1, r, f, a3, b3, w3, o1, o2 = x
    A1, B1 = math.exp(a1) * sigma, math.exp(b1) * sigma; rr = 1 / (1 + math.exp(-r)); A2, B2 = A1 * rr, B1 * rr
    fmax = rr * rr; ff = fmax / (1 + math.exp(-f)) * 0.999                       # keeps wide - narrow >= 0 at the centre (and everywhere, by the ratio of widths)
    T = np.stack([U.EV, U.EW], 1); C3 = T @ np.diag([(math.exp(a3) * sigma) ** 2, (math.exp(b3) * sigma) ** 2]) @ T.T      # all components aligned with (v, w)
    c = np.asarray(centre); return U.State([(1.0, c, T @ np.diag([A1 * A1, B1 * B1]) @ T.T), (-ff, c, T @ np.diag([A2 * A2, B2 * B2]) @ T.T),
                                            (math.exp(w3), c + np.array([o1, o2]) * sigma, C3)])


def D4_straddle(x, sigma):
    a0, b0, aw, bw, ww, zl, wl = x
    T = np.stack([U.EV, U.EW], 1)
    return U.State([(1.0, np.zeros(2), T @ np.diag([(math.exp(a0) * sigma) ** 2, (math.exp(b0) * sigma) ** 2]) @ T.T),
                    (math.exp(ww), np.array([math.pi, 0.0]), T @ np.diag([(math.exp(aw) * sigma) ** 2, (math.exp(bw) * sigma) ** 2]) @ T.T),
                    (math.exp(wl), np.array([math.pi / 2, 0.0]), np.diag([math.exp(2 * zl), (2 * sigma) ** 2]))])                 # a long piece along z between them


def gauss_floor(pot, sigma, vmax=math.pi ** 2):
    x, wq = np.polynomial.hermite_e.hermegauss(120); wq = wq / math.sqrt(2 * math.pi)
    f = lambda lb: (2 * sigma ** 2 + (float(wq @ pot.phi(math.sqrt(math.exp(lb) / 2) * x)) / 2) * math.exp(lb)) / (sigma * (math.exp(lb) + 2 * sigma ** 2))
    r = minimize_scalar(f, bounds=(math.log(sigma ** 2), math.log(2 * vmax)), method='bounded', options={'xatol': 1e-10}); return r.fun, math.exp(r.x)


TERRAIN = {'pendulum': (U.pendulum(), dict(C2=2.0, G1=1.0, c1=1.0, phi_max=2.0, M4=1.0, c4=1.0, L2max=math.pi ** 2)),
           'cos(2z)/4': (U.cos2(), dict(C2=0.5, G1=0.5, c1=1.0, phi_max=2.0, M4=4.0, c4=4.0, L2max=(math.pi / 2) ** 2)),
           'V_b b=-1/16': (U.family(-1 / 16), dict(C2=8.0041, G1=1.2747, c1=1.0, phi_max=2.5, M4=2.25, c4=0.25, L2max=math.pi ** 2)),
           'V_A A=0.3 (localised weight)': (U.fastwell(0.3), dict(C2=2.0, G1=0.2863, c1=144 / 11, phi_max=3.2, M4=None, c4=1.0, L2max=math.pi ** 2, K=20000.0))}


def consts(T, K=400.0, Ko=100.0):
    K = T.get('K', K); nu = 2 - T['phi_max'] / 2; e3 = max(2.0, T['phi_max'] / nu); d = 2 * T['C2'] * nu - T['G1'] ** 2
    P2 = T['C2'] ** 2 / d if (d > 0 and T['G1'] ** 2 <= T['C2'] * nu) else T['G1'] ** 2 / nu ** 2
    lam = 0.5 * (1 - (nu * K) ** -0.5) ** 2 - T['c1'] * e3 / K; cX = lam / ((1 + 1 / (nu * K)) * math.sqrt(8 * P2))
    om = 1 - math.sqrt(e3 / Ko) - math.sqrt(30) / (6 * Ko); return dict(nu=nu, e3=e3, P2=P2, c_X=cX, omega_o=om, K=K, Ko=Ko)


def judge(q, sigma, pot, T):
    k = consts(T); M4 = T['M4'] if T['M4'] is not None else float(np.abs(pot.V4(np.linspace(0, math.pi, 10001))).max())
    L2 = min(max(q['var_z'], 1e-300), T['L2max']); Lam = (2 * math.log(1 / sigma) + math.log(2 * (L2 + sigma ** 2)) + math.log(10)) / 0.9
    outside = q['Gamma'] >= k['Ko'] * M4 * sigma ** 2
    return dict(Lambda=Lam, outside=bool(outside), proved=k['omega_o'] * k['c_X'] / math.sqrt(Lam), main_ratio=q['Gamma'] / (sigma * q['J']) * math.sqrt(Lam) / k['c_X'],
                outside_ratio=q['sJg'] / (k['omega_o'] * q['Gamma']) if outside else float('nan'), asym=math.sqrt(k['nu'] * T['c4']) / 8 / math.sqrt(math.log(1 / sigma)), c_X=k['c_X'], omega_o=k['omega_o'])


def run_family(fam, pot, T, sigma, starts, maxfev):
    if fam == 'D2s':
        build = lambda x: D2s_comb(x, sigma); frame = lambda x: math.pi / 4
        hfun = lambda x: (sigma / 3, sigma * math.sqrt((math.exp(x[4]) / (1 + math.exp(-x[3]))) ** 2 + 1) / 3)
    elif fam in ('D2', 'D3b'):
        tilt0 = 0.0 if fam == 'D2' else 0.35
        build = lambda x: D2_comb(x[:6], sigma, tilt=(tilt0 if fam == 'D2' else x[6]))
        frame = lambda x: math.pi / 4 + (0.0 if fam == 'D2' else x[6])
        hfun = lambda x: (sigma / 3, sigma * math.sqrt(min(math.exp(x[3]), math.exp(x[4])) ** 2 + 1) / 3)
    elif fam == 'D3a':
        build = lambda x: D3_lattice(x, sigma); frame = lambda x: math.pi / 4; hfun = lambda x: (sigma / 3, sigma * math.sqrt(math.exp(x[4]) ** 2 + 1) / 3)
    elif fam == 'D1':
        build = lambda x: D1_signed(x, sigma); frame = lambda x: math.pi / 4
        hfun = lambda x: (sigma * math.sqrt(min(math.exp(x[0]) * 1 / (1 + math.exp(-x[2])), math.exp(x[4])) ** 2 + 1) / 3, sigma * math.sqrt(min(math.exp(x[1]) / (1 + math.exp(-x[2])), math.exp(x[5])) ** 2 + 1) / 3)
    else:
        build = lambda x: D4_straddle(x, sigma); frame = lambda x: 0.0; hfun = lambda x: (sigma / 3, sigma / 3)
    best = [None]

    def f(x):
        try:
            st = build(x); q = gap_light(st, sigma, pot, frame(x), hfun(x))
        except (ValueError, np.linalg.LinAlgError, OverflowError, FloatingPointError):
            return 1e3
        if not np.isfinite(q['g']) or q['min_rho_ratio'] < -1e-10 or abs(q['mass'] - 1) > 1e-6 or q['var_z'] > T['L2max']: return 1e3
        if best[0] is None or q['g'] < best[0][0]: best[0] = (q['g'], np.array(x), q)
        return q['g']
    for x0 in starts:
        r = minimize(f, x0, method='Nelder-Mead', options={'maxfev': maxfev, 'xatol': 1e-4, 'fatol': 1e-7, 'adaptive': True})
    g, x, q = best[0]
    # accuracy: re-evaluate the best state on a grid twice as fine
    hh = hfun(x); q2 = gap_light(build(x), sigma, pot, frame(x), (hh[0] / 2, hh[1] / 2))
    return dict(g=g, x=x.tolist(), q=q, g_fine=q2['g'], rel_grid_dev=abs(q2['g'] / g - 1), n_comps=len(build(x).w))


def extra():
    """the signed comb for the pendulum at sigma = 1e-4 (start: stage U2's optimal comb at 1e-4, with the tooth width and spacing of the 1e-3 optimum)"""
    t0 = time.time(); sg = 1e-4; pot, T = TERRAIN['pendulum']; out = dict(runs=[])
    x0 = u2_comb_x(1.3781787503556664, 0.02130488122420722, 6.156721969071009, 0.35197119715476904, sg)
    st = D2s_comb(x0, sg, tmax=8.0); q = gap_light(st, sg, pot, math.pi / 4, (sg / 3, sg * math.sqrt((math.exp(x0[4]) / (1 + math.exp(-x0[3]))) ** 2 + 1) / 3))
    print('U2 optimal comb (pendulum, sigma=1e-04) rebuilt: g = %.6f here, 0.753370 in stage U2' % q['g'], flush=True); out['u2_comb_rebuilt_1e-4'] = q['g']
    xs = [math.log(5.35), math.log(0.15)] + x0[2:5] + [3.9]
    r = run_family('D2s', pot, T, sg, [xs], 120); jd = judge(r['q'], sg, pot, T); fl = gauss_floor(pot, sg)[0]
    r.update(family='D2s', potential='pendulum', sigma=sg, gauss_floor=fl, judge=jd); out['runs'].append(r)
    print('D2s    pendulum  sigma=1e-04  g=%.5f (finer grid %.1e)  Gauss floor %.5f | U2 harmonic comb 0.75337 | outside %s  proved %.5f  g/proved %.1f  main %.1f  outside-ineq %.3f  (%.0f s)'
          % (r['g'], r['rel_grid_dev'], fl, jd['outside'], jd['proved'], r['g'] / jd['proved'], jd['main_ratio'], jd['outside_ratio'] if jd['outside'] else float('nan'), time.time() - t0))
    json.dump(out, open('out/u4_break_extra.json', 'w'), indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else (bool(o) if isinstance(o, np.bool_) else float(o)))


if __name__ == '__main__' and EXTRA:
    extra(); sys.exit(0)

if __name__ == '__main__':
    t0 = time.time(); out = dict(runs=[])
    # cross-check gap_light against u4eval.Eval on small states
    rng = np.random.default_rng(5); dmax = 0.0
    for _ in range(6):
        st = U.random_state(rng, 0.05, center=(rng.uniform(0, 2), 0.0)); pot = U.family(-1 / 16)
        a = U.Eval(st, 0.05, pot, h=(0.05 / 8, 0.05 / 8)).quantities(); b = gap_light(st, 0.05, pot, math.pi / 4, (0.05 / 8, 0.05 / 8))
        dmax = max(dmax, abs(a['g'] - b['g']) / a['g'], abs(a['Gamma'] - b['Gamma']) / a['Gamma'])
    print('gap_light vs Eval on 6 random states: max rel. difference %.1e' % dmax); out['crosscheck'] = dmax
    S1, S3 = (1e-2, 1e-3)
    L = math.log
    # U2's optimal harmonic comb for the pendulum (out/k6_comb.json of stage U2): at 1e-3 Lv = 27.7, Lt = 71.7, Lw = 253 (units sigma), period 2 pi/1.34 = 4.7;
    # at 1e-2 Lv = 9.1, Lt = 24, Lw = 47.  For the other potentials the lengths are scaled by c4^(-1/4).
    U2C = {S1: (4.77, 9.1, 24.0, 47.0), S3: (4.69, 27.7, 71.7, 253.0)}
    U2PAR = {S1: (1.31652031299209, 0.27816342446083614, 1.6917200330892208, 0.3272090406078295), S3: (1.3400146331999798, 0.07471973895890913, 3.3837642801626613, 0.37057325175828043)}
    U2G = {S1: 1.1600687914724706, S3: 0.9410429536050535}
    # power check / cross-check of stage U2: its optimal harmonic combs, rebuilt exactly as signed discrete combs and evaluated here
    out['u2_comb_rebuilt'] = []
    for sg in ((S1,) if QUICK else (S1, S3)):
        x = u2_comb_x(*U2PAR[sg], sg); st = D2s_comb(x, sg, tmax=8.0); hh = (sg / 4, sg * math.sqrt((math.exp(x[4]) / (1 + math.exp(-x[3]))) ** 2 + 1) / 4)
        q = gap_light(st, sg, U.pendulum(), math.pi / 4, hh); out['u2_comb_rebuilt'].append(dict(sigma=sg, g_here=q['g'], g_U2=U2G[sg], rel_dev=abs(q['g'] / U2G[sg] - 1), comps=len(st.w), min_rho_ratio=q['min_rho_ratio']))
        print('U2 optimal comb (pendulum, sigma=%.0e) rebuilt as %d Gaussians: g = %.6f here, %.6f in stage U2 (rel. dev %.1e; min rho/max rho %.1e)' % (sg, len(st.w), q['g'], U2G[sg], abs(q['g'] / U2G[sg] - 1), q['min_rho_ratio']), flush=True)
    plan = []
    for name in ('pendulum', 'V_b b=-1/16', 'cos(2z)/4'):
        pot, T = TERRAIN[name]; scl = T['c4'] ** -0.25
        for sg in ((S1,) if QUICK else (S1, S3)):
            if name == 'cos(2z)/4' and sg == S3: continue                    # exactly similar to the pendulum at 2 sigma (checked below)
            _, bG = gauss_floor(pot, sg, T['L2max']); sdG = math.sqrt(bG) / sg                     # the optimal line Gaussian (Lemma G): variance bG along w
            dd, Lv, Lt, Lw = U2C[sg]; Lv, Lt, Lw = Lv * scl, Lt * scl, Lw * scl
            u2c = U2PAR[sg]; xs = u2_comb_x(*u2c, sg); xs = [xs[0], xs[1], xs[2] + math.log(scl), xs[3], xs[4] + math.log(scl), 3.0]
            fams = [('D2s', [xs]), ('D2', [[L(dd), L(0.5), L(Lv), L(Lt), L(Lw), L(1.0)], [L(dd), L(0.3), L(1.3 * Lv), L(0.8 * Lt), L(1.5 * Lw), L(0.3)]]),
                    ('D3a', [[L(dd), L(0.5), L(Lv), L(2 * Lt), L(Lt), L(2 * Lt)]]),
                    ('D1', [[L(0.2), L(sdG), 0.0, -3.0, L(0.3), L(sdG), -6.0, 0.0, 0.0], [L(2.0), L(sdG), 0.5, 0.0, L(0.3), L(0.5 * sdG), -1.0, 0.0, 0.0]])]
            if sg == S1: fams.append(('D3b', [[L(dd), L(0.5), L(Lv), L(Lt), L(Lw), L(1.0), 0.3], [L(dd), L(0.5), L(Lv), L(Lt), L(Lw), L(1.0), -0.6]]))
            if name == 'cos(2z)/4': fams = fams[:1]
            for fam, st0 in fams:
                plan.append((fam, name, sg, st0 if not QUICK else st0[:1]))
        if not QUICK and name == 'pendulum':
            _, bG = gauss_floor(pot, S1); sdG = math.sqrt(bG) / S1
            plan.append(('D4', name, S1, [[L(0.2), L(sdG), L(1.0), L(5.0), -3.0, L(0.3), -4.0], [L(1.0), L(sdG), L(0.5), L(2.0), -1.0, L(0.5), -2.0]]))
    if not QUICK:                                                       # V_A: comb at the top z = 0, then the same comb moved to the top z = 2 pi (V' = 3 A pi there)
        for centre in (0.0, 2 * math.pi):
            plan.append(('D2s@%.2f' % centre, 'V_A A=0.3 (localised weight)', S3, [u2_comb_x(*U2PAR[S3], S3)[:5] + [3.0]]))
    MF = 60 if QUICK else 200
    floors = {}
    for fam, name, sg, starts in plan:
        pot, T = TERRAIN[name]; key = (name, sg)
        if key not in floors: floors[key] = gauss_floor(pot, sg, T['L2max'])[0]
        if fam.startswith('D2s@'):
            c = {'D2s@0.00': 0.0, 'D2s@6.28': 2 * math.pi}[fam]; r = run_family('D2s', pot, T, sg, starts, 120) if c == 0.0 else None     # (the label is rounded; the centre is exactly 2 pi)
            if c != 0.0:
                prev = [z for z in out['runs'] if z['family'] == 'D2s@0.00' and z['potential'] == name][0]; x = prev['x']
                st = D2s_comb(np.array(x), sg, centre=(c, 0.0)); q = gap_light(st, sg, pot, math.pi / 4, (sg / 3, sg * math.sqrt((math.exp(x[4]) / (1 + math.exp(-x[3]))) ** 2 + 1) / 3))
                r = dict(g=q['g'], x=prev['x'], q=q, g_fine=q['g'], rel_grid_dev=0.0, n_comps=len(st.w))
        else:
            r = run_family(fam, pot, T, sg, starts, MF if fam not in ('D4', 'D2s') else 120)
        jd = judge(r['q'], sg, pot, T); r.update(family=fam, potential=name, sigma=sg, gauss_floor=floors[key], judge=jd)
        out['runs'].append(r)
        print('%-6s %-30s sigma=%.0e  g=%.5f (finer grid %.1e)  Gauss floor %.5f  ratio %.3f | outside %s  proved %.5f  g/proved %6.1f  main %6.1f  outside-ineq %s | asym ref %.4f  comps %d  (%.0f s)'
              % (fam, name, sg, r['g'], r['rel_grid_dev'], floors[key], r['g'] / floors[key], jd['outside'], jd['proved'], r['g'] / jd['proved'], jd['main_ratio'],
                 ('%.3f' % jd['outside_ratio']) if jd['outside'] else '  -  ', jd['asym'], r['n_comps'], time.time() - t0), flush=True)
        json.dump(out, open('out/u4_break%s.json' % ('_quick' if QUICK else ''), 'w'), indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else (bool(o) if isinstance(o, np.bool_) else float(o)))
    # exact similarity check: the best cos(2z)/4 state at sigma, scaled by 2, has g = 2 x g(pendulum, 2 sigma)
    cr = [r for r in out['runs'] if r['potential'] == 'cos(2z)/4']
    if cr:
        r = cr[0]; x = r['x']; st = D2s_comb(np.array(x), r['sigma']); st2 = U.State([(w, 2 * m, 4 * C) for w, m, C in zip(st.w, st.mu, st.C)])
        hh = (r['sigma'] / 3, r['sigma'] * math.sqrt((math.exp(x[4]) / (1 + math.exp(-x[3]))) ** 2 + 1) / 3)
        q2 = gap_light(st2, 2 * r['sigma'], U.pendulum(), math.pi / 4, (2 * hh[0], 2 * hh[1]))
        out['similarity'] = dict(g_cos2=r['g'], two_g_pendulum_2sigma=2 * q2['g'], rel_dev=abs(2 * q2['g'] / r['g'] - 1))
        print('similarity z -> 2z: g(cos(2z)/4, sigma) = %.10f,  2 g(pendulum, 2 sigma, scaled state) = %.10f' % (r['g'], 2 * q2['g']))
    # verdicts
    gp = [r['g'] / r['judge']['proved'] for r in out['runs'] if r['judge']['outside']]; mains = [r['judge']['main_ratio'] for r in out['runs']]
    outs = [r['judge']['outside_ratio'] for r in out['runs'] if r['judge']['outside']]
    below = [r for r in out['runs'] if r['g'] < r['gauss_floor'] * (1 - 1e-4)]
    out['summary'] = dict(min_g_over_proved=min(gp) if gp else None, min_main_ratio=min(mains), min_outside_ratio=min(outs) if outs else None,
                          runs_below_gauss_floor=[(r['family'], r['potential'], r['sigma'], r['g'] / r['gauss_floor']) for r in below], max_grid_dev=max(r['rel_grid_dev'] for r in out['runs']))
    print('summary:', out['summary'])
    json.dump(out, open('out/u4_break%s.json' % ('_quick' if QUICK else ''), 'w'), indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else (bool(o) if isinstance(o, np.bool_) else float(o)))
    ok = (not gp or min(gp) >= 1) and min(mains) >= 1 and (not outs or min(outs) >= 1)
    print('THEOREM 9 NOT BROKEN BY THE U4 FAMILIES' if ok else 'A BOUND WAS BROKEN -- SEE ABOVE')
