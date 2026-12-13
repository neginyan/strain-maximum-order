"""Verification of every explicit constant and of the numerical checks of the paper
"The order of the strain maximum decides how closely Gaussian coarse-graining can approach the maximal strain rate" (T. Namba).

    python3 verify_all.py --quick    # all certified constants + every check on fewer states + short searches (about 8 minutes on two cores)
    python3 verify_all.py            # the full runs behind the tables of the paper (about 2 hours on two cores)
    python3 verify_all.py --numbers  # only compare the numbers printed in the paper with the stored outputs (seconds)

Theorem numbers refer to the paper (Theorem 5: non-degenerate maximum; Theorem 6: order n; Theorem 7: Gaussian upper bound;
Theorem 8: upper bound with the logarithm; Corollary 9: two-sided laws; Theorems 10 and 11: asymptotic constants;
Table 1: certified constants; Table 2: numerical checks).

Needs Python 3, numpy, scipy and mpmath.  The four folders in src/ are independent of each other:
  src/class_F2/            non-degenerate maximum (n = 2): main-term constant c_X, line-by-line checks, break attempts, the family V_b
  src/order_n/             maximum of order n: constants of Theorems 5-9 and Table 1, line-by-line checks, comb searches
  src/independent_check/   a second, independent interval arithmetic (mpmath) and a second, independent evaluator
  src/log_upper/           the upper bound with the logarithm (Theorems 8, 11, Corollary 9): certificate in two interval arithmetics, checks
The interval arithmetic in src/class_F2 and src/order_n uses only the standard library (decimal, fractions);
src/independent_check uses mpmath.iv.  Exit code 0 means that every step ran and every check passed.
"""
import json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, 'src')
QUICK = '--quick' in sys.argv
q = ['quick'] if QUICK else []

# (folder, script, arguments, what it checks in the paper, string that must appear in its output)
STEPS = [
    ('class_F2', 'u3_constants.py', q, 'Thm 18 and Table 1 (n = 2): c_X and the constants of the class (F_2) examples, interval arithmetic', 'ALL U3 CONSTANTS CERTIFIED'),
    ('class_F2', 'check_u3.py', q, 'Prop 16, Lemma 17, Thms 18, 20, 22 and the weights of Thm 10 on numbers (with deliberately wrong versions)', 'ALL U3 CHECKS PASS'),
    ('class_F2', 'u3_break.py', [], 'Prop 12: removing the conditions of the class (phi_max >= 4, constant force, c_4 -> 0)', None),
    ('class_F2', 'u3_family.py', q, 'Table 2, last row: comb minima over V_b follow sqrt(c_4)', None),
    ('order_n', 'u5_constants.py', q, 'Thms 5, 6, 7, 10, Cor 9 and Table 1: c_n, J_0, sigma_0, c, C\', asymptotic and Gaussian constants', 'ALL U5 CONSTANTS CERTIFIED'),
    ('order_n', 'check_u5.py', q, 'Lemma 23, Thms 6, 7, 19, 22 and the formula of Thm 10 on numbers', 'ALL U5 CHECKS PASS'),
    ('order_n', 'u5_search.py', q, 'Table 2: signed-comb searches on the flat top (numerical upper side)', None),
    ('independent_check', 'u6_constants.py', q, 'Table 1 again with mpmath intervals; largest admissible sigma_0; C_n of Thm 7; identities of Cor 9', 'ALL U6 CONSTANT CHECKS PASS'),
    ('independent_check', 'u6_check.py', q, 'Table 2: every line of Lemmas 20, 21, 23 on 840 random states; conclusion of Thm 5 at sigma_0', 'ALL U6 CHECKS PASS'),
    ('independent_check', 'u6_break.py', q, 'Table 2: adversarial families and power checks at sigma_0 and at 1e-2', None),
    ('log_upper', 'u9_certificate.py', [], 'Thm 8, Cor 9, Table 1 (lower part): eta, delta_u, C_up, C\'\' in two interval arithmetics', 'CERTIFICATE PASS'),
    ('log_upper', 'u9_bound_check.py', [], 'Table 2: every inequality of the proof of Thm 8 against the evaluator; wrong versions must fail', 'BOUND CHECK PASS'),
    ('log_upper', 'u9_bruteforce.py', [], 'Table 2: the evaluator of the localized-ripple state against the definition of R (grid + FFT)', 'largest relative difference'),
    ('log_upper', 'u9_explore.py', q, 'numerical: the construction of Thm 8, sigma = 1e-2 ... 1e-12', None),
    ('log_upper', 'u9_power.py', q, 'Table 2: tilt, edge term, outside the band; power check with wrong versions', None),
    ('log_upper', 'u9_table.py', q, 'Table 2 and Sec. 8: ripple states against the lower bounds, Gaussian states and comb searches', 'TABLE DONE'),
    ('log_upper', 'phase_errors_check.py', [], 'App. D, Step 2: the itemized phase-average errors against C_Gamma and C_B', 'ERROR TERMS CHECK PASS'),
    ('log_upper', 'ground_state_check.py', [], 'Sec. 9: the upper constant as the ground-state energy of a Schroedinger operator (numerical)', 'GROUND STATE CHECK DONE'),
]


def run_steps():
    bad, rows = [], []
    for folder, script, args, what, must in STEPS:
        d = os.path.join(SRC, folder)
        os.makedirs(os.path.join(d, 'out'), exist_ok=True)
        env = dict(os.environ, PYTHONPATH=d, OMP_NUM_THREADS='1')
        t = time.time()
        print(f'== {folder}/{script} {" ".join(args)}   [{what}]', flush=True)
        r = subprocess.run([sys.executable, script] + args, cwd=d, env=env, capture_output=True, text=True)
        out = r.stdout + r.stderr
        with open(os.path.join(d, 'out', script.replace('.py', '') + ('_quick' if QUICK else '') + '.log'), 'w') as fh:
            fh.write(out)
        ok = r.returncode == 0 and (must is None or must in out)
        print('\n'.join(out.strip().splitlines()[-3:]), flush=True)
        print(f'   {"OK" if ok else "FAILED"}  ({time.time() - t:.0f} s)', flush=True)
        rows.append((folder + '/' + script, what, ok))
        if not ok:
            bad.append(script)
    return bad, rows


def check_numbers(prefer_quick=False):
    """Compare every number printed in the paper (paper_numbers.json) with the outputs of the scripts.
    prefer_quick: take the constants from the outputs just written by --quick (the numerical summary of Table 2
    is always the stored full-run summary checks_summary.json)."""
    spec = json.load(open(os.path.join(HERE, 'paper_numbers.json')))
    cache, bad = {}, []
    print('\n== numbers printed in the paper against the script outputs' + (' (constants from this --quick run)' if prefer_quick else ' (stored outputs)'))
    print(f'{"where in the paper":44s} {"printed":>12s} {"computed":>16s}  rule        result')
    for item in spec['numbers']:
        f = os.path.join(HERE, item['file'])
        fq = f.replace('.json', '_quick.json')
        if (prefer_quick and 'checks_summary' not in f and os.path.exists(fq)) or not os.path.exists(f):
            f = fq
        if f not in cache:
            cache[f] = json.load(open(f))
        v = cache[f]
        for k in item['path']:
            v = v[k]
        if isinstance(v, list):              # rule sum_up: the printed value bounds a sum of terms
            v = sum(v)
        v = float(v)
        p = float(item['printed'])
        rule = item['rule']
        if rule == 'down':      # a lower-bound constant: the printed value must not exceed the certified value
            ok = p <= v
        elif rule == 'up':      # an upper-bound constant or C': the printed value must not be below the computed value
            ok = p >= v
        elif rule == 'range':   # a range sigma_0: the printed value must not exceed the largest admissible value
            ok = p <= v
        elif rule == 'sum_up':  # the printed value must not be below the sum of the computed terms
            ok = p >= v
        else:                   # 'approx': absolute agreement within half a unit in the last printed digit
            ok = abs(p - v) <= float(item['tol'])
        print(f'{item["where"]:44s} {p:12.6g} {v:16.9g}  {rule:10s}  {"OK" if ok else "MISMATCH"}')
        if not ok:
            bad.append(item['where'])
    return bad


if __name__ == '__main__':
    t0 = time.time()
    bad = []
    if '--numbers' not in sys.argv:
        bad, rows = run_steps()
        r = subprocess.run([sys.executable, 'summarize_checks.py'] + (['--quick'] if QUICK else []), cwd=HERE,
                           capture_output=True, text=True)
        if r.returncode:
            bad.append('summarize_checks.py')
        if QUICK and os.path.exists(os.path.join(HERE, 'checks_summary.json')):
            # keep the stored full-run summary; the quick summary goes to its own file
            os.replace(os.path.join(HERE, 'checks_summary.json'), os.path.join(HERE, 'checks_summary_quick.json'))
            subprocess.run([sys.executable, 'summarize_checks.py'], cwd=HERE, capture_output=True, text=True)
    badn = check_numbers(prefer_quick=QUICK and '--numbers' not in sys.argv)
    print()
    if bad or badn:
        print('SOME CHECKS FAILED:', bad + badn)
        sys.exit(1)
    print(f'ALL CHECKS PASS ({time.time() - t0:.0f} s)')
