"""Stage U6: print the tables of the report from out/*.json (the full results if present, otherwise the quick ones)."""
import json, os


def L(f):
    for g in (f, f.replace('.json', '_quick.json')):
        if os.path.exists(os.path.join('out', g)): return json.load(open(os.path.join('out', g))), g
    return None, None


d, src = L('u6_constants.json')
if d:
    print('constants (%s)' % src)
    print('%-46s %9s %9s %9s %9s %9s %9s %7s' % ('case', 'J0 max', 'J0 (U5)', 's0 max', 's0 (U5)', 'sA max', 'sA (U5)', 'rB(U5)'))
    for k, v in d.items():
        if isinstance(v, dict) and 'derived' in v:
            x = v['derived']; u = v['U5']
            print('%-46s %9.3e %9s %9.2e %9s %9.2e %9s %7.4f' % (k[:46], x['J0_max'], u['J0'], x['sigma0_max'], u['sigma0'], x['sigma0A_max'], u['sigma0_A'], x['routeB_at_U5_sigma0']))
    for r in d.get('rounding', []): print('  rounding: ' + r)
d, src = L('u6_check.json')
if d:
    print('\nlines of Lemma 4 on random states (%s): largest ratio of each line (must be <= 1)' % src)
    keys = ('CS', 'glaeser_E3', 'L10', 'Iz_le_J', 'Jp_le_J', 'E3', 'Rprime', 'lemma4_first', 'lemma4_second', 'wrong_nolog', 'wrong_J0LW', 'rem_over_Gamma')
    print('%-18s %5s ' % ('', 'n') + ' '.join('%9s' % k[:9] for k in keys) + '  concl.min')
    for k, r in d['sweep'].items():
        m = r['max']; print('%-18s %5d ' % (k, r['states']) + ' '.join('%9.3g' % m[x] for x in keys) + ('  %.4f' % r['worst_conclusion'] if r['worst_conclusion'] != float('inf') and isinstance(r['worst_conclusion'], float) else '  -'))
    print('\nfamily J (J just above J0)')
    for k, rows in d['family_J'].items():
        for r in rows:
            print('  %-18s %-18s J/J0 %6.3f  |E2+R\'|/Gamma %.2e  lemma4 %.2e / %.2e  sJg/((1-d)Gamma) %.5f  g/bound %.3g' % (k, r['kind'], r['J_over_J0'], r['rem'], r['lemma4_first'], r['lemma4_second'], r['concl'], r['g_over_bound']))
print('\nbreak attempts (u6_break.py)')
print('%-4s %-7s %-9s %8s | %9s %6s %6s %6s %10s %9s %8s %10s %9s' % ('fam', 'obj', 'pot', 'sigma', 'lemma4', 'CS', 'L10', "R'", '|E2+R\'|/G', 'J/J0', 'in/out', 'g/bound', 'sJg/.75G'))
for part in ('pend0', 'pend2', 'flat0', 'flat2', 'extra'):
    rows, src = L('u6_break_%s.json' % part)
    if not rows: continue
    for r in rows:
        if 'power_gauss' in r:
            p = r['power_gauss']; print('  power check (%s, sigma=%.1e): one-Gaussian search %.8f, closed-form Gaussian floor %.8f (rel %.1e)' % (p['potential'], p['sigma'], p['found'], p['floor'], p['rel'])); continue
        if r.get('failed'): print('%-4s %-7s %-9s %8.1e | failed' % (r['family'], r['objective'], r['potential'], r['sigma'])); continue
        l = r['lines']
        print('%-4s %-7s %-9s %8.1e | %9.3g %6.2f %6.2f %6.2f %10.3g %9.3g %8s %10.4g %9.5f' % (r['family'], r['objective'], r['potential'], r['sigma'], l['lemma4_first'], l['CS'], l['L10'], l['Rprime'],
              l['rem_over_Gamma'], r['J_over_J0'], 'inside' if r['inside'] else 'outside', r['g_over_bound'], r['concl']) + ('   Xi^2/I_z = %.3f (wrong version)' % l['wrong_nolog'] if r['objective'] == 'nolog' else ''))
