"""Print the tables of the report from out/*.json (full results if present, otherwise the quick ones)."""
import json, math, os
def L(f):
    for g in (f, f.replace('.json', '_quick.json')):
        if os.path.exists(os.path.join('out', g)): return json.load(open(os.path.join('out', g)))
d = L('u3_constants.json')
if d:
    print('certified constants (u3_constants.py)')
    print('%-38s %5s %8s %7s %7s %8s %9s %8s %8s %8s %9s %9s %7s' % ('potential / weight', 'c4', 'C2', 'G1', 'phimax', 'c_X', 'asympt.', 'omega_o', 'c_total', 'c', 'sigma1', 'sigma0', "C'"))
    for name, r in d.items():
        if isinstance(r, dict) and 'c_total' in r:
            t = r['terrain']; print('%-38s %5.3g %8.4f %7.4f %7.4f %8.5f %9.5f %8.4f %8.5f %8.5f %9.1e %9.1e %7.3f' % (name[:38], r['c4'], t['C2'], t['G1'], t['phi_max'], r['c_X'], r['asymptotic_c_X'], r['omega_o'], r['c_total'], r['c'], r['sigma1'], r['sigma0'], r['C_prime']))
    r = d.get('flat-top pendulum (n = 4, main term)')
    if r: print('flat-top pendulum (n = 4): c_4 = %.5f, P_4 = %.4f, omega_o = %.4f (K_o = %g), outside constant %.5f' % (r['c_n'], r['P_n'], r['omega_o'], r['K_o'], r['c_outside']))
d = L('u3_family.json')
if d:
    print('\ncomb search over the family V_b (u3_family.py)')
    print('%7s %6s %7s %9s %9s %10s %9s %9s %9s %9s %9s' % ('c4', 'sigma', 'sqrtc4', 'Gauss', 'comb', 'comb/(sqrtc4*pend)', 'g sqrt(l)/sqrtc4', 'proved', 'comb/proved', 'main ratio', 'Gamma/(M4 s^2)'))
    for k, rows in d.items():
        if not isinstance(rows, list): continue
        for r in rows:
            print('%7.3g %6.0e %7.4f %9.5f %9.5f %10.4f %16.3f %14.5f %9.1f %11.1f %12.2e' % (r['c4'], r['sigma'], math.sqrt(r['c4']), r['g_gauss'], r['g_comb'], r['ratio_to_sqrtc4_pendulum'], r['normalised'], r['proved_bound'], r['comb_over_proved'], r['main_term_ratio'], r['Gamma_over_M4_sigma2']))
    if 'power_check_pendulum_rel_dev' in d: print('power check: stage U2 pendulum comb values reproduced within %.1e' % d['power_check_pendulum_rel_dev'])
d = L('u3_break.json')
if d:
    print('\nfast well (phi_max = 2 + 4A): smallest sigma*g over thin Gaussians at the well')
    for r in d['B1_fast_well']: print('  A = %.2f  phi_max = %.2f  sigma g = %+.4f (closed form) %+.4f (evaluator)   limit 1 - 2A = %+.2f' % (r['A'], r['phi_max'], r['sigma_g_closed'], r['sigma_g_evaluator'], r['predicted_limit']))
    print('constant force: max change of R = %.1e' % d['B2_constant_force']['max_change_of_R'])
    print('c4 -> 0: Gaussian floor / sqrt(c4) / flat-top value')
    for r in d['B2_c4_to_zero']: print('  c4 = %-6g sigma = %.0e  floor %.5f  sqrt(c4) %.5f  (3/4)(c6 sigma)^(1/3) %.5f' % (r['c4'], r['sigma'], r['gauss_floor'], r['sqrt_c4'], r['flat_value']))
d = L('check_u3.json')
if d: print('\ncheck_u3.py: %d checks, %s' % (len(d), 'all pass' if all(v['ok'] for v in d.values()) else 'SOME FAIL'))
