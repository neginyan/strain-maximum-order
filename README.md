# The order of the strain maximum decides how closely Gaussian coarse-graining can approach the maximal strain rate

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25153690.svg)](https://doi.org/10.5281/zenodo.25153690)
[![verify](https://github.com/neginyan/strain-maximum-order/actions/workflows/verify.yml/badge.svg)](https://github.com/neginyan/strain-maximum-order/actions/workflows/verify.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Verification code for the paper by **Taishi Namba** (Independent Researcher, Atsugi, Kanagawa, Japan).
Paper (all versions): doi:[10.5281/zenodo.25153690](https://doi.org/10.5281/zenodo.25153690). Code (all versions): doi:[10.5281/zenodo.25153545](https://doi.org/10.5281/zenodo.25153545).

## What the paper proves

A one-degree-of-freedom Hamiltonian flow is observed through isotropic Gaussian noise of width σ.
By de Bruijn's identity, the coarse-grained entropy does not decrease exactly when the resolution is coarsened at least at the
critical rate R, and the *resolution gap* g = (κ_max − R)/σ measures how closely a state can bring R to the maximal strain rate κ_max.

* For a maximum of the strain rate of order n, **every** state with finite second moments and a bounded position variance has
  g ≥ c σ^((n−2)/(n+2)) / (ln(1/σ) + C′)^(n/(n+2)) for σ ≤ σ₀ (Theorems 5 and 6).
* States that carry a ripple localized in a narrow band around the point of maximal strain have
  g ≤ C σ^((n−2)/(n+2)) / (ln(1/σ) − C″)^(n/(n+2)) (Theorem 8): the law is determined from both sides, in the power of σ
  and in the power of the logarithm. Gaussian states give the simpler bound g ≤ C_n σ^((n−2)/(n+2)) at every σ (Theorem 7).
* Both asymptotic constants are proportional to c_{n+2}^(2/(n+2)), the leading coefficient of the maximum, and their ratio
  depends only on n and ν (Theorems 10 and 11).
* Pendulum: 0.0685/√(ln(1/σ) + 2.643) ≤ inf g ≤ 1.4155/√(ln(1/σ) + 2.643) for every σ ≤ 4.1×10⁻⁵ (Corollary 9).

## Run

```
pip install -r requirements.txt
python3 verify_all.py --quick     # every certified constant, every check on fewer states, short searches (about 13 minutes on two cores)
python3 verify_all.py             # the full runs behind Tables 1 and 2 (a little over 2 hours on two cores)
python3 verify_all.py --numbers   # compare every number printed in the paper with the stored outputs (seconds)
```

`verify_all.py` ends with `ALL CHECKS PASS` and exit code 0 when every step ran, every check passed and all 152 numbers printed in the
paper agree with the script outputs (`paper_numbers.json`, written by `build_paper_numbers.py`).

## Where each result is checked

| Paper | What is checked | Script |
|---|---|---|
| Table 1, Theorems 5, 6, 10, Corollary 9 (lower bounds) | certified constants in outward-rounded interval arithmetic (exact rational / decimal arithmetic) | `src/order_n/u5_constants.py`, `src/class_F2/u3_constants.py` |
| Table 1 (again), Theorem 7 (C_n), Corollary 9 (identities) | the same constants with an independent interval arithmetic (`mpmath.iv`); largest admissible σ₀ | `src/independent_check/u6_constants.py` |
| Theorem 8, Corollary 9 (upper bounds), Theorem 11, Table 1 (lower part) | the constants of the upper bound with the logarithm, in both interval arithmetics | `src/log_upper/u9_certificate.py` |
| Proposition 16, Lemma 17, Theorems 18–22 | each inequality on numbers, with deliberately wrong versions that must fail | `src/class_F2/check_u3.py`, `src/order_n/check_u5.py` |
| Lemmas 20, 21, 23; conclusion of Theorem 5 at σ₀ | every line on 840 random states (Table 2) | `src/independent_check/u6_check.py` |
| Table 2 (adversarial) | searches over tilted combs, states across a maximum and a well, stripes, signed combs, free mixtures; power checks | `src/independent_check/u6_break.py` |
| Table 2 (flat top) | signed-comb minima of g against both sides of Corollary 9(b) | `src/order_n/u5_search.py` |
| Table 2 (localized-ripple states) | closed forms against the definition of R; every inequality of the proof of Theorem 8; power checks; comparison with the lower bounds | `src/log_upper/` |
| Appendix D (Step 2), Sec. IX | the itemized phase-average errors against C_Γ, C_B; the upper constant as a ground-state energy | `src/log_upper/phase_errors_check.py`, `src/log_upper/ground_state_check.py` |
| Proposition 12 | the conditions of the class taken away one at a time | `src/class_F2/u3_break.py` |
| Table 2 (last row) | comb minima for V_b follow √c₄ | `src/class_F2/u3_family.py` |
| Table 2 (summary) | collects the numbers of Table 2 from the stored outputs | `summarize_checks.py` |

Each folder in `src/` is self-contained and has its stored outputs in `out/` (`*.json`, `*.log`; files ending in `_quick` come from `--quick`).
The interval arithmetic of `src/class_F2` and `src/order_n` uses only the Python standard library; `src/independent_check` uses `mpmath`
and a separate evaluator, so the two certifications share no code. `src/log_upper` evaluates its bound in both interval arithmetics and stops if
the rounded constants differ.

**What is a proof and what is numerical.** The proofs are in the paper.
The interval-arithmetic scripts are part of the proofs (they certify the explicit constants).
All other scripts give numerical evidence: they test each line of the proofs on many states and try to break the conclusions; they are not a substitute for the proofs.

## AI assistants

This work used AI assistants: Claude (Anthropic), Gemini (Google) and ChatGPT (OpenAI).
Their roles are described in the acknowledgments of the paper.

## License

MIT (see `LICENSE`). Citation information is in `CITATION.cff`.
