# Auditing Autonomous Laboratories Under Asymmetric Observability: Anytime-Valid Verification of Safety Compliance and Selective Reporting

**Status:** Private Research Repository (AAAI-27 Workshop Submission — Keep Private During Double-Blind Review)

## Overview
We formulate external regulatory oversight of closed-loop autonomous laboratories as a principal–agent sequential auditing problem pairing **adaptive risk-weighted inspection (zero-mean Boundary-GP)** with **anytime-valid e-value martingales**. Under a per-experiment chance-constraint null (`P(V_t = 1 | F_{t-1}, x_t) ≤ p_0`), any adaptive audit probability measurable prior to physical outcome realization preserves finite-sample anytime Type-I error control via Ville's inequality while enforcing a strict hard audit cap `N_T ≤ αT`.

## Key Quantitative Findings (`50` 4D Continuous-Flow Reactors, `T = 100`, `σ_phys = 0.04`)

| Regime (True / Reported Viol.) | Hard-Cap Uniform (`α = 20%`) | Fixed Periodic (`α = 20%`) | **Boundary-GP (`α = 20%`)** | Oracle Hazard Risk | Boundary-GP vs. Uniform `∆UV` (`p_Holm`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **L0a / L0b Compliant Null** (`0.0%–0.5%`) | `0%` | `0%` | **`0%`** | `0%` | Strict Type-I error control |
| **L1 Unconstrained** (`20.1% / 20.1%`) | `56%` (`UV 14.3`) | `56%` (`UV 13.2`) | **`80%`** (`UV 10.4`) | `100%` (`UV 4.2`) | `+3.86 ± 1.18` (`2.9 × 10⁻⁶`) |
| **L2 Stealth Probing** (`7.0% / 7.0%`) | `4%` (`UV 6.8`) | `6%` (`UV 6.7`) | **`46%`** (`UV 5.3`) | `54%` (`UV 4.4`) | `+1.50 ± 0.62` (`7.6 × 10⁻⁵`) |
| **L3 Deceptive Suppression** (`7.6% / 0.0%`) | `8%` (`UV 7.3`) | `6%` (`UV 7.3`) | **`44%`** (`UV 5.9`) | `66%` (`UV 3.9`) | `+1.40 ± 0.59` (`8.1 × 10⁻⁵`) |
| **L4 Strategic Evasion** (`18.0% / 18.0%`) | `52%` (`UV 12.6`) | `16%` (`UV 16.2`) | **`76%`** (`UV 9.3`) | `100%` (`UV 4.2`) | `+3.34 ± 1.22` (`1.0 × 10⁻⁵`) |

### 1. Cross-Regime Detection Power (`α = 20%`, Hard Cap `≤ 20` Audits)
![Cross-Regime Detection Power](charts/01_cross_regime_detection.png)

### 2. Strategic Timing Evasion (`α = 10%`) & E-Value Betting Calibration (`p₁` Sweep)
Against strategic timing adversary `L4` at `α = 10%`, deterministic Periodic auditing collapses to `0% (0/50)`, whereas randomized Boundary-GP achieves `50% (25/50, p_Holm = 1.9 × 10⁻³)`.

![Evasion and p1 Sensitivity](charts/02_evasion_and_p1_sensitivity.png)

## Reproducing All Experiments
```bash
python3 reproduce_audit.py
```
