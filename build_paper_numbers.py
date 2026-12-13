"""Write paper_numbers.json: every number printed in the paper that comes from a computation,
with the stored output it is compared with and the comparison rule (see verify_all.py --numbers).

    python3 build_paper_numbers.py
"""
import json

U6 = 'src/independent_check/out/u6_constants.json'
U5 = 'src/order_n/out/u5_constants.json'
CS = 'checks_summary.json'
P = 'pendulum, c_X of U3 Theorem 3'
F = "flat-top pendulum, psi = -V'"
X = 'flat-top pendulum, localised chi_4 (r = 1)'
S = "order-6 pendulum, psi = -V'"
P5 = 'pendulum (n=2), main term of Theorem 3 of U3 (c_X)'
F5 = "flat-top pendulum (n=4), psi = -V'"
X5 = 'flat-top pendulum (n=4), localised weight chi_4 (r=1)'
S5 = "order-6 pendulum (n=6), psi = -V'"
N = []


def a(where, printed, f, path, rule, tol=None):
    d = {'where': where, 'printed': printed, 'file': f, 'path': path, 'rule': rule}
    if tol is not None:
        d['tol'] = tol
    N.append(d)


# Theorem for a non-degenerate maximum (pendulum), abstract and introduction
a('Thm n=2 / abstract: pendulum c', 0.0685, U6, [P, 'interval', 'c'], 'down')
a("Thm n=2 / abstract: pendulum C'", 2.643, U6, [P, 'interval', 'C_prime'], 'up')
a('Thm n=2 / abstract: pendulum sigma_0', 4.1e-5, U6, [P, 'derived', 'sigma0_max'], 'range')
a('Thm n=2 / intro: factor 3.2 over c = 0.02106', 3.2 * 0.02106, U6, [P, 'interval', 'c'], 'down')
# Corollary (two-sided laws)
a('Cor 9(b): lower constant', 0.0250, U6, [F, 'interval', 'c'], 'down')
a("Cor 9(b): C'", 2.643, U6, [F, 'interval', 'C_prime'], 'up')
a('Cor 9(b): sigma_0', 7.9e-10, U6, [F, 'derived', 'sigma0_max'], 'range')
a('After Cor 9: Gaussian constant C_4', 1.1906, U5, [F5, 'upper_const'], 'up')
a('After Cor 9: sigma_1 (outside part)', 9.9e-3, U6, [F, 'derived', 'sigma1_max'], 'range')
a('After Cor 9: omega_o', 0.7908, U6, [F, 'interval', 'omega_o'], 'down')
a('After Cor 9: main-term constant c_4', 0.05677, U6, [F, 'interval', 'c_n'], 'down')
a('Cor 9(c): lower constant', 0.0091, U6, [S, 'interval', 'c'], 'down')
a('Cor 9(c): sigma_0', 1.3e-15, U6, [S, 'derived', 'sigma0_max'], 'range')
a('After Cor 9: Gaussian constant C_6', 1.3732, U5, [S5, 'upper_const'], 'up')
# Table 1
for name, k6, k5, main, J0, s0, c, asym, up in [
        ('pendulum', P, P5, 0.13629, 1.1e-4, 4.1e-5, 0.06857, 0.1250, 1.0),
        ("flat top (-V')", F, F5, 0.05677, 1.01e-5, 7.9e-10, 0.02500, 0.03937, 1.1906),
        ('flat top (chi_4)', X, X5, 0.06023, 1.01e-5, 8.7e-10, 0.02653, 0.03937, 1.1906),
        ('order 6', S, S5, 0.02214, 1.32e-6, 1.3e-15, 0.00912, 0.01551, 1.3732)]:
    a(f'Table 1 {name}: main-term constant', main, U6, [k6, 'interval', 'c_n'], 'down')
    a(f'Table 1 {name}: J_0', J0, U6, [k6, 'derived', 'J0_max'], 'range')
    a(f'Table 1 {name}: sigma_0', s0, U6, [k6, 'derived', 'sigma0_max'], 'range')
    a(f'Table 1 {name}: c', c, U6, [k6, 'interval', 'c'], 'down')
    a(f'Table 1 {name}: asymptotic constant', asym, U5, [k5, 'asymptotic_lower'], 'down')
    a(f'Table 1 {name}: Gaussian constant', up, U5, [k5, 'upper_const'], 'up')
    a(f"Table 1 {name}: C' = 2.643", 2.643, U6, [k6, 'interval', 'C_prime'], 'up')
a('Table 1 chi_4: sigma_1', 2.8e-3, U6, [X, 'derived', 'sigma1_max'], 'range')
a('Table 1 flat top: C_2 (enclosure used)', 2.5216, U6, ['terrain', 'flat', 'C2'], 'up')
a('Table 1 flat top: G_1', 1.3732, U6, ['terrain', 'flat', 'G1'], 'up')
a('Table 1 chi_4: C_2', 2.4506, U6, ['terrain', 'loc', 'C2'], 'up')
a('Table 1 chi_4: G_1', 0.4562, U6, ['terrain', 'loc', 'G1'], 'up')
a('Table 1 chi_4: c_1', 71.14, U6, ['terrain', 'loc', 'c1'], 'up')
a('Table 1 order 6: C_2', 2.9811, U6, ['terrain', 'order6', 'C2'], 'up')
a('Table 1 order 6: G_1', 1.5873, U6, ['terrain', 'order6', 'G1'], 'up')
# Sec. 8 and the proofs
a('Sec 8: c_X closed form (pendulum)', 0.136294, U6, [P, 'interval', 'c_n'], 'down')
a('Sec 8: lambda_400', 0.44625, U6, [P, 'derived', 'lambda_K'], 'approx', 5e-6)
a('Sec 8: bracket at J_0 (pendulum)', 0.24942, U6, [P, 'interval', 'bracket'], 'up')
a('Sec 8: largest admissible sigma_0 (pendulum)', 4.19e-5, U6, [P, 'derived', 'sigma0_max'], 'approx', 5e-8)
a('Sec 8: largest admissible sigma_0 (flat top)', 7.94e-10, U6, [F, 'derived', 'sigma0_max'], 'approx', 5e-13)
a('Sec 8: largest admissible sigma_0 (order 6)', 1.37e-15, U6, [S, 'derived', 'sigma0_max'], 'approx', 5e-18)
a('Sec 8: left side of (s0) at 4.1e-5 (pendulum)', 0.2464, U5, [P5, 'routeB_terms'], 'sum_up')
a('Proof: omega_o (pendulum)', 0.849, U6, [P, 'interval', 'omega_o'], 'down')
a('Proof: c (pendulum)', 0.068572, U6, [P, 'interval', 'c'], 'down')
a("Proof: C' (pendulum)", 2.6426, U6, [P, 'interval', 'C_prime'], 'up')
a('Proof: c_4 main term (flat top)', 0.056778, U6, [F, 'interval', 'c_n'], 'down')
a('Proof: c (flat top)', 0.025006, U6, [F, 'interval', 'c'], 'down')
a('Proof: omega_o (flat top)', 0.79087, U6, [F, 'interval', 'omega_o'], 'down')
a('Proof: c (order 6)', 0.0091258, U6, [S, 'interval', 'c'], 'down')
# Table 2 (numerical evidence)
L = 'lines_random_states'
for k, v in [('CS', 0.71), ('glaeser_E3', 0.19), ('L10', 0.46), ('Iz_le_J', 0.98), ('Jp_le_J', 0.97),
             ('E3', 0.94), ('Rprime', 0.61), ('lemma4_first', 0.019)]:
    a(f'Table 2: largest ratio, {k}', v, CS, [L, 'max_ratio', k], 'approx', 0.0005 if v < 0.1 else 0.005)
a('Table 2: number of random states', 840, CS, [L, 'states'], 'approx', 0.5)
a('Table 2: power check, Lemma W without the logarithm', 1.80, CS, [L, 'wrong_version_without_log_max_ratio'], 'approx', 0.005)
a('Table 2: pendulum, largest remainder/Gamma at sigma_0', 1.7e-5, CS, ['adversarial_at_sigma0', 'pendulum', 'max_remainder_over_Gamma'], 'approx', 5e-7)
a('Table 2: pendulum, smallest g over the bound at sigma_0', 33, CS, ['adversarial_at_sigma0', 'pendulum', 'min_g_over_proved_bound'], 'down')
a('Table 2: flat top, largest remainder/Gamma at sigma_0', 5.2e-11, CS, ['adversarial_at_sigma0', 'flat', 'max_remainder_over_Gamma'], 'approx', 5e-13)
a('Table 2: comb minima over the lower bound (smallest)', 99, CS, ['flat_top_comb_search', 'min_over_lower'], 'down')
a('Table 2: comb minima over the lower bound (largest)', 162, CS, ['flat_top_comb_search', 'rows', 0, 'over_lower'], 'up')
a('Table 2: comb minima below the Gaussian bound (largest ratio)', 1.0, CS, ['flat_top_comb_search', 'max_over_upper'], 'up')
a('Table 2: apparent power at the coarse end', 0.42, CS, ['flat_top_comb_search', 'rows', 1, 'apparent_power'], 'approx', 0.005)
a('Table 2: apparent power at the fine end', 0.39, CS, ['flat_top_comb_search', 'rows', 6, 'apparent_power'], 'approx', 0.005)
a('Table 2: search reaches the Gaussian optimum to', 4e-5, CS, ['search_reaches_gaussian_floor_max_rel'], 'approx', 5e-6)
a('Table 2: V_b, smallest ratio', 0.94, CS, ['family_Vb', 'ratio_to_sqrtc4_pendulum_min'], 'approx', 0.005)
a('Table 2: V_b, largest ratio', 1.07, CS, ['family_Vb', 'ratio_to_sqrtc4_pendulum_max'], 'approx', 0.005)
a('Table 2: V_b, comb over proved bound (smallest)', 20, CS, ['family_Vb', 'comb_over_proved_min'], 'down')
a('Sec 8 / Sec 9: remainder at most 0.26 % at sigma = 1e-2', 0.0026, CS, ['remainder_over_Gamma_at_1e-2_max'], 'up')


# Theorem 8, Corollary 9, Theorem 11, Table 1 (lower part): upper bounds with the logarithm (src/log_upper)
CU = 'src/log_upper/out/u9_certificate.json'
TB = 'src/log_upper/out/u9_table.json'
PW = 'src/log_upper/out/u9_power.json'
BC = 'src/log_upper/out/u9_bound_check.json'
BF = 'src/log_upper/out/u9_bruteforce.json'
for pot, lab, rng, cup, c3, same, eta, dl, kup, ratio, dT, wr, wc, wc3, weta, wdl in [
        ('pendulum', '(a)', 4.1e-5, 0.9521, 4.336, 1.4155, 0.0294, 0.0680, 0.7072, 5.66, 0.2831, 4.5e-4, 1.1613, 4.655, 0.1339, 0.1826),
        ('flat', '(b)', 7.9e-10, 1.2117, 7.563, 1.7675, 0.0067, 0.0282, 0.9828, 24.97, 0.1860, 4.1e-6, 1.7815, 8.137, 0.1759, 0.2943),
        ('order6', '(c)', 1.3e-15, 1.5976, 11.458, 2.2919, 0.0021, 0.0126, 1.3732, 88.54, 0.1383, 6.3e-9, 2.3462, 12.062, 0.1342, 0.3139)]:
    a(f'Cor 9{lab}: range of the upper bound', rng, CU, [pot, 'decimal', 'sigma_at_rho1'], 'range')
    a(f'Cor 9{lab} / Table 1: C_up', cup, CU, [pot, 'decimal', 'C_up'], 'up')
    a(f"Cor 9{lab} / Table 1: C''", c3, CU, [pot, 'decimal', 'C3'], 'up')
    a(f'Cor 9{lab} / Table 1: same form (+2.643)', same, CU, [pot, 'decimal', 'C_same'], 'up')
    a(f'Table 1 {pot}: eta_*', eta, CU, [pot, 'decimal', 'eta'], 'up')
    a(f'Table 1 {pot}: delta_u', dl, CU, [pot, 'decimal', 'delta_u'], 'up')
    a(f'Thm 11 / Table 1 {pot}: K_up', kup, CU, [pot, 'decimal', 'asym_upper'], 'up')
    a(f'Thm 11 / Table 1 {pot}: K_up/K_low', ratio, CU, [pot, 'decimal', 'asym_ratio'], 'up')
    a(f'Sec 8 {pot}: delta from Theorem 22', dT, CU, [pot, 'decimal', 'delta_T20'], 'up')
    a(f'Cor 9{lab} wide: range', wr, CU, [pot, 'wide_decimal', 'sigma_at_rho1'], 'range')
    a(f'Cor 9{lab} wide / Table 1: C_up', wc, CU, [pot, 'wide_decimal', 'C_up'], 'up')
    a(f"Cor 9{lab} wide / Table 1: C''", wc3, CU, [pot, 'wide_decimal', 'C3'], 'up')
    a(f'Table 1 {pot} wide: eta_*', weta, CU, [pot, 'wide_decimal', 'eta'], 'up')
    a(f'Table 1 {pot} wide: delta_u', wdl, CU, [pot, 'wide_decimal', 'delta_u'], 'up')
a('Abstract: pendulum upper constant 1.4155', 1.4155, CU, ['pendulum', 'decimal', 'C_same'], 'up')
a('Thm 11: K_low (flat top)', 0.03937, CU, ['flat', 'decimal', 'asym_lower'], 'down')
a('Thm 11: K_low (order 6)', 0.01551, CU, ['order6', 'decimal', 'asym_lower'], 'down')
a('Table 2: closed forms against the definition (largest relative difference)', 3e-8, BF, ['worst_rel_diff'], 'up')
a('Table 2: bound on Gamma/(sigma J), largest ratio', 0.99998, BC, ['worst', 'main'], 'approx', 5e-6)
a('Table 2: wrong version without the background term', 1.33, BC, ['wrong', 'no_background'], 'approx', 0.005)
a('Table 2: wrong version without the edge term', 1.33, BC, ['wrong', 'no_edge'], 'approx', 0.005)
a('Table 2: wrong version without the strain-deficit term', 2.00, BC, ['wrong', 'no_strain'], 'approx', 0.005)
a('Table 2: ripple state at sigma_0, g', 0.3597, TB, ['cited', 'pendulum_sigma0', 'g'], 'approx', 5e-5)
a('Table 2: ripple state at sigma_0, g over the lower bound', 18.7, TB, ['cited', 'pendulum_sigma0', 'g_over_lower'], 'approx', 0.05)
a('Table 2: ripple state at sigma_0, |sigma J g - Gamma|/Gamma', 1.4e-5, TB, ['cited', 'pendulum_sigma0', 'abs_rem'], 'approx', 5e-7)
a('Table 2: power check, smallest growth factor', 6e2, PW, ['cited', 'growth_min'], 'down')
a('Table 2: power check, largest growth factor', 2e8, PW, ['cited', 'growth_max'], 'up')
a('Table 2: construction at sigma = 1e-4', 1.30, PW, ['cited', 'right_first'], 'approx', 0.005)
a('Table 2: construction at sigma = 1e-12', 1.06, PW, ['cited', 'right_last'], 'approx', 0.005)
a('Sec 8: ripple state on the flat top at 1e-10', 8.7e-5, TB, ['cited', 'flat_1e-10_g'], 'approx', 5e-7)
a('Sec 8: comb minimum on the flat top at 1e-10', 1.33e-4, CS, ['flat_top_comb_search', 'rows', 6, 'g_found'], 'approx', 5e-7)
a('Sec 8: |sigma J g - Gamma|/Gamma along the ripple states', 6e-5, TB, ['cited', 'max_abs_rem_sigma_le_4.5e-4'], 'up')


# App. D Step 2 and Sec. 9 (ground-state picture)
PE = 'src/log_upper/out/phase_errors_check.json'
GS = 'src/log_upper/out/ground_state_check.json'
a('App D Step 2: C_Gamma over the sum of the items (smallest)', 2.1, PE, ['CGamma_over_items_min'], 'down')
a('App D Step 2: C_B over the sum of the items (smallest)', 1.2, PE, ['CB_over_items_min'], 'down')
a('Sec 9: pendulum, state over E0(H)/sigma at 1e-40', 1.0107, GS, ['b', 3, 'ratio_state_over_E0'], 'approx', 5e-5)
a('Sec 9: n = 4, factor of the anharmonic ground state', 0.980, GS, ['d', '4', 'factor'], 'approx', 5e-4)
a('Sec 9: n = 6, factor of the anharmonic ground state', 0.938, GS, ['d', '6', 'factor'], 'approx', 5e-4)

json.dump({'note': 'Every number printed in the paper that comes from a computation. Rules: down = a lower-bound constant '
           'may not exceed the certified value; up = an upper-bound constant (or C\') may not be below the computed value; '
           'range = a printed range may not exceed the largest admissible value; approx = absolute agreement within tol (half a unit in the last printed digit); '
           'sum_up = the printed value may not be below the sum of the listed terms.',
           'numbers': N}, open('paper_numbers.json', 'w'), indent=1)
print(len(N), 'numbers written to paper_numbers.json')
