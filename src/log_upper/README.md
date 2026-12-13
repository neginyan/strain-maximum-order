# src/log_upper — the upper bound with the logarithm (Theorems 8 and 11, Corollary 9)

The localized-ripple state (Eq. (21) of the paper) is a Gaussian envelope that carries a ripple localized in a narrow band around
the point of maximal strain.  For every even order n ≥ 2 it has

    g ≤ C_up σ^((n−2)/(n+2)) / (ln(1/σ) − C'')^(n/(n+2))      for all 0 < σ ≤ σ(ξ1)      (Theorem 8),

so the lower bounds of Theorems 5 and 6 are sharp in the power of σ and in the power of the logarithm.  The proof is in Appendix D.

| script | what it does | kind |
|---|---|---|
| `u9_certificate.py` | η*, J_up, δ_u, C_up, C'' of Theorem 8 for the three examples (lower part of Table 1, Corollary 9), on the ranges σ ≤ σ0 and on wider ranges, in two independent interval arithmetics (`iv.py`: decimal, standard library; `mpmath.iv`); stops if they disagree | **part of the proofs** |
| `u9_bound.py` | the explicit bound of Theorem 8, written once for any number type | part of the proofs |
| `u9_params.py` | exact parameters of the examples (constants of the potentials as certified for Table 1) | part of the proofs |
| `u9_state.py` | evaluator of the state: A, B, J, Γ, N and g from the definition of R, as closed forms and one-dimensional integrals | numerical |
| `u9_bruteforce.py` | the evaluator against a direct evaluation from the definition of R (grid and FFT; no phase average, no closed form) | numerical |
| `u9_bound_check.py` | every inequality of the proof of Theorem 8 against the evaluator on 42 parameter sets; three deliberately wrong versions must fail | numerical |
| `u9_explore.py` | the construction for σ = 1e-2 … 1e-12 (two parameter choices) | numerical |
| `u9_power.py` | tilt of the wave numbers, edge term, contribution outside the band; power check with wrong versions | numerical |
| `u9_table.py` | the certified states against the lower bounds, the Gaussian states of Theorem 7 and the comb searches; approach to the asymptotic constant of Theorem 11 | numerical |
| `phase_errors_check.py` | the itemized phase-average errors of Step 2 of Appendix D against the constants C_Γ and C_B; the Gaussian norms against quadrature | numerical check of the bookkeeping |
| `ground_state_check.py` | Sec. IX: the leading term as the ground-state energy of −(σ²/Λ*) d²/dz² + φ/2 (pendulum; n = 2 constant; anharmonic bands for n = 4, 6) | numerical |
| `run_all_u9.sh` | runs all of the above (about 6 minutes on two cores) | |

Names in the code and in the paper: `kappa` = ζ, `rho` = ξ (width of the coarse-grained band), `r` = ξ₀, `Lam` = Λ*, `eta` = η*, `C3` = C''.
Outputs are stored in `out/`; `u9_explore`, `u9_power` and `u9_table` with the argument `quick` write `*_quick.json`.
