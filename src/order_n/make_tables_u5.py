"""Print the tables of the report from out/*.json (full results if present, otherwise the quick ones), and judge the deliberately false lower bounds."""
import json, math, os


def L(f):
    for g in (f, f.replace('.json', '_quick.json')):
        if os.path.exists(os.path.join('out', g)): return json.load(open(os.path.join('out', g)))


d = L('u5_constants.json')
if d:
    print('certified constants (u5_constants.py)')
    print('%-52s %2s %8s %9s %9s %10s %8s %8s %9s %8s' % ('potential / weight', 'n', 'c_n', 'J0', 'sigma0', 'sigma0(A)', 'c', "C'", 'asympt.', 'upper'))
    for name, r in d.items():
        print('%-52s %2d %8.5f %9.2e %9.1e %10.1e %8.5f %8.3f %9.5f %8.4f' % (name[:52], r['n'], r['c_n'], r['J0'], r['sigma0'], r['sigma0_routeA'], r['c'], r['C_prime'], r['asymptotic_lower'], r['upper_const']))
d = L('check_u5.json')
if d: print('\ncheck_u5.py: %d checks, %s' % (len(d), 'all pass' if all(v['ok'] for v in d.values()) else 'SOME FAIL'))
d = L('u5_search_flat.json')
if d:
    rows = d['rows']
    print('\nflat-top pendulum (c6 = 4): signed combs D2s')
    print('%7s %10s %10s %10s %7s %7s %7s %8s %8s %9s %9s %8s %9s %10s' % ('sigma', 'floor', 'U2 comb', 'D2s', '/U2', '/floor', 'norm', 'app.pow', 'app.log', 'g/proved', 'main', 'in/out', 'rem/Gam', 'g/all-st'))
    for i, r in enumerate(rows):
        j = r['judge']; ap = al = float('nan')
        if i:
            p = rows[i - 1]; ap = math.log(r['g'] / p['g']) / math.log(r['sigma'] / p['sigma'])
            al = -math.log((r['g'] / p['g']) / (r['sigma'] / p['sigma']) ** (1 / 3)) / math.log(math.log(1 / r['sigma']) / math.log(1 / p['sigma']))
        print('%7.0e %10.6g %10.6g %10.6g %7.3f %7.3f %7.3f %8.3f %8.3f %9.1f %9.1f %8s %9.1e %10s' % (r['sigma'], r['gauss_floor'], r['g_U2_comb_here'], r['g'], r['g'] / r['g_U2_comb_here'], r['g'] / r['gauss_floor'], r['normalised'],
              ap, al, j['g_over_proved'], j['main_ratio'], 'outside' if j['outside'] else 'inside', j['remainder_over_Gamma'], ('%.1f' % j['g_over_all_state_bound']) if j['in_range_of_theorem5'] else '(%.1f)' % j['g_over_all_state_bound']))
    print('  norm = g l^(2/3)/(c6 sigma)^(1/3);  app.pow = apparent power of sigma between consecutive rows;  app.log = apparent exponent of the logarithm if the power is 1/3')
    print('  g/proved: against omega_o c_4 sigma^(1/3)/Lambda^(2/3) (a theorem for outside states);  g/all-st: against Theorem 5 (in brackets: sigma > sigma0, no claim)')
    # deliberately false lower bounds, calibrated on the first row (sigma = 1e-2)
    r0 = rows[0]; l0 = math.log(1 / r0['sigma'])
    def fb(r, pw, gam): return r0['g'] * (r['sigma'] / r0['sigma']) ** pw * (l0 / math.log(1 / r['sigma'])) ** gam
    print('\n  false lower bounds (each calibrated to equal the found minimum at sigma = %.0e); ratio g_found/bound, < 1 means broken:' % r0['sigma'])
    for label, pw, gam in (('g >= c sigma^(1/3)            (no logarithm: "the Gaussian law")', 1 / 3, 0.0), ('g >= c sigma^(1/3)/l^(1/2)    (logarithm with the exponent of n = 2)', 1 / 3, 0.5),
                           ('g >= c sigma^(1/3)/l^(2/3)    (the form of the theorem, with this large constant)', 1 / 3, 2 / 3), ('g >= c sigma^(1/4)/l^(2/3)    (a smaller power)', 0.25, 2 / 3),
                           ('g >= c sigma^(1/2)/l^(2/3)    (a larger power: weaker, cannot be broken)', 0.5, 2 / 3)):
        print('   %-78s ' % label + '  '.join('%.0e: %.3f' % (r['sigma'], r['g'] / fb(r, pw, gam)) for r in rows[1:]))
    print('   g >= Gaussian floor: ' + '  '.join('%.0e: %.3f' % (r['sigma'], r['g'] / r['gauss_floor']) for r in rows))
    X = min(r['judge']['g_over_proved'] for r in rows); print('   the proved bound times X is broken for X > %.0f (window that the numerics cannot decide: 1 .. %.0f)' % (X, X))
    for r in d.get('power_check', []): print('  power check sigma=%.0e: restricted (one-tooth) search from g = %.3f came down to %.8f; Gaussian floor %.8f; closed form at the found state %.8f' % (r['sigma'], r['start_g'], r['found'], r['floor'], r['closed_form_at_found_state']))
    for r in (L('u5_search_inside.json') or {}).get('inside_attack', []): print('  inside attack sigma=%.0e: Gamma/(G sigma^2) = %.3f, J = %.3e, J_max = %.3e, J/J_max = %.4f, main-term ratio %.1f' % (r['sigma'], r['Gamma_over_Gsigma2'], r['J'], r['J_max'], r['J_over_Jmax'], r['main_ratio']))
d2 = L('u5_search_sextic.json')
if d2:
    print('\nsextic V = -z^2/2 + c6 z^6/720 (not in the class; shape of the law only)')
    for key, rows in d2.items():
        for i, r in enumerate(rows):
            ap = float('nan') if not i else math.log(r['g'] / rows[i - 1]['g']) / math.log(r['sigma'] / rows[i - 1]['sigma'])
            print('  %-9s %7.0e  floor %10.6g  U2 comb %10.6g  D2s %10.6g  /U2 %.3f  /floor %.3f  norm %.3f  app.pow %.3f' % (key, r['sigma'], r['gauss_floor'], r['g_U2_comb_here'], r['g'], r['g'] / r['g_U2_comb_here'], r['g'] / r['gauss_floor'], r['normalised'], ap))
    if d:
        print('  normalised g l^(2/3)/(c6 sigma)^(1/3) at equal sigma (the same number for every c6 if the law is universal in c6^(1/3)):')
        for sg in (1e-3, 1e-4, 1e-5, 1e-6):
            vals = [('c6=4 (pendulum)', [r['normalised'] for r in d['rows'] if abs(r['sigma'] / sg - 1) < 1e-9])] + [(k, [r['normalised'] for r in rows if abs(r['sigma'] / sg - 1) < 1e-9]) for k, rows in d2.items()]
            print('   %.0e: ' % sg + '   '.join('%s %.3f' % (k, v[0]) for k, v in vals if v))
