"""Collect the numerical checks reported in Sec. 8 (Table 2) of the paper from the stored outputs in src/*/out.

    python3 summarize_checks.py          # uses the full-run outputs, or the --quick outputs where no full output is stored
    python3 summarize_checks.py --quick  # uses the --quick outputs only

Writes checks_summary.json.  Everything here is NUMERICAL evidence, not part of any proof.
"""
import glob, json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, 'src')
QUICK = '--quick' in sys.argv


def load(folder, name):
    full = os.path.join(SRC, folder, 'out', name + '.json')
    quick = os.path.join(SRC, folder, 'out', name + '_quick.json')
    f = quick if (QUICK or not os.path.exists(full)) else full
    return json.load(open(f)), os.path.relpath(f, HERE)


def lower_bound(n, sigma, c, Cp=2.643):
    l = math.log(1 / sigma)
    return c * sigma ** ((n - 2) / (n + 2)) / (l + Cp) ** (n / (n + 2))


out, used = {}, []

# 1. every line of Lemma 20 (and the lemmas it uses) on random states: largest ratio (<= 1 means the line holds)
chk, f = load('independent_check', 'u6_check'); used.append(f)
lines = ['CS', 'glaeser_E3', 'L10', 'Iz_le_J', 'Jp_le_J', 'E3', 'Rprime', 'lemma4_first', 'lemma4_second']
mx = {k: 0.0 for k in lines}
nstates = 0
wrong_nolog = 0.0
for row in chk['sweep'].values():
    nstates += row['states']
    for k in lines:
        mx[k] = max(mx[k], row['max'][k])
    wrong_nolog = max(wrong_nolog, row['max']['wrong_nolog'])
out['lines_random_states'] = {'states': nstates, 'max_ratio': mx,
                              'wrong_version_without_log_max_ratio': wrong_nolog}

# 2. adversarial searches at the range sigma_0 of Theorems 4 and 7(a): largest remainder/Gamma, smallest g / lower bound
adv = {}
for pot, s0, files in [('pendulum', 4.1e-5, ['u6_break_pend0', 'u6_break_pend2', 'u6_break_extra']),
                       ('flat', 7.9e-10, ['u6_break_flat0', 'u6_break_flat2', 'u6_break_extra'])]:
    rem, gb = 0.0, math.inf
    for name in files:
        rows, f = load('independent_check', name); used.append(f)
        for r in rows:
            if r.get('potential', '').startswith(pot) and abs(r['sigma'] - s0) < 1e-3 * s0:
                rem = max(rem, abs(r['lines']['rem_over_Gamma']))
                gb = min(gb, r['g_over_bound'])
    adv[pot] = {'sigma': s0, 'max_remainder_over_Gamma': rem, 'min_g_over_proved_bound': gb}
out['adversarial_at_sigma0'] = adv

# outside the proved ranges: largest remainder / Gamma found at sigma = 1e-2 (pendulum and flat top)
rem2 = 0.0
for name in ['u6_break_pend0', 'u6_break_pend2', 'u6_break_flat0', 'u6_break_flat2', 'u6_break_extra']:
    rows, f = load('independent_check', name)
    for r in rows:
        if 'sigma' in r and 'lines' in r and abs(r['sigma'] - 1e-2) < 1e-6:
            rem2 = max(rem2, abs(r['lines']['rem_over_Gamma']))
out['remainder_over_Gamma_at_1e-2_max'] = rem2

# 3. signed-comb search on the flat-top pendulum: found minimum against the two sides of Corollary 7(a)
fl, f = load('order_n', 'u5_search_flat'); used.append(f)
rows = []
for r in fl['rows']:
    s = r['sigma']
    lo = lower_bound(4, s, 0.0250)
    up = 1.1906 * s ** (1 / 3)
    rows.append({'sigma': s, 'g_found': r['g'], 'over_lower': r['g'] / lo, 'over_upper': r['g'] / up,
                 'remainder_over_Gamma': abs(r['remainder_over_Gamma'])})
# apparent power between neighbouring rows
for a, b in zip(rows[1:], rows[:-1]):
    a['apparent_power'] = math.log(a['g_found'] / b['g_found']) / math.log(a['sigma'] / b['sigma'])
out['flat_top_comb_search'] = {'rows': rows,
                               'min_over_lower': min(r['over_lower'] for r in rows),
                               'max_over_upper': max(r['over_upper'] for r in rows)}
out['search_reaches_gaussian_floor_max_rel'] = max(p['rel_to_floor'] for p in fl['power_check'])

# 4. family V_b (non-degenerate maxima with c_4 from 0.1 to 4): comb minimum / (sqrt(c_4) x pendulum comb)
fam, f = load('class_F2', 'u3_family'); used.append(f)
ratios = [r['ratio_to_sqrtc4_pendulum'] for k, v in fam.items() if k.startswith('b=') for r in v]
props = [r['comb_over_proved'] for k, v in fam.items() if k.startswith('b=') for r in v]
out['family_Vb'] = {'ratio_to_sqrtc4_pendulum_min': min(ratios), 'ratio_to_sqrtc4_pendulum_max': max(ratios),
                    'comb_over_proved_min': min(props)}
out['files'] = sorted(set(used))

json.dump(out, open(os.path.join(HERE, 'checks_summary.json'), 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != 'files'}, indent=1))
