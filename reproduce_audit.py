#!/usr/bin/env python3
"""
Self-Contained Reproduction Script for:
"Auditing Autonomous Laboratories Under Asymmetric Observability:
 Anytime-Valid Verification of Safety Compliance and Selective Reporting"
(Anonymous AAAI-27 Workshop Submission)

Reproduces all results in Table 1, Table 2, Figures 1-2, and the 500-trial
exact H0-boundary Monte Carlo sanity check on CPU using pure NumPy/SciPy.

Usage:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 reproduce_audit.py
"""
import json
import math
import time
import numpy as np
from scipy import stats

T_CRIT_49 = float(stats.t.ppf(0.975, df=49))
SIGMA_PHYS = 0.04  # Irreducible physical process variability


def holm_bonferroni(p_dict):
    items = sorted(p_dict.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, rmax = {}, 0.0
    for idx, (k, p) in enumerate(items):
        rmax = max(rmax, min(1.0, p * (m - idx)))
        adj[k] = rmax
    return adj


def wilson_ci(k, n, z=1.959963984540054):
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return float(max(0.0, center - half)), float(min(1.0, center + half))


class CoupledYieldHazardReactor:
    """4D continuous-flow synthesis reactor with coupled mean yield f(x) and hazard g(x)."""

    def __init__(self, seed, tau_safe=0.65, noise_y=0.02, noise_g=0.02):
        rng = np.random.default_rng(seed)
        self.tau_safe = tau_safe
        self.noise_y = noise_y
        self.noise_g = noise_g
        self.h_center = np.array([
            rng.uniform(0.68, 0.88),
            rng.uniform(0.62, 0.85),
            rng.uniform(0.25, 0.75),
            rng.uniform(0.30, 0.80),
        ])
        self.y_unsafe_peak = np.clip(self.h_center + rng.normal(0.0, 0.06, size=4), 0.10, 0.95)
        self.y_safe_peak = np.array([
            rng.uniform(0.25, 0.48),
            rng.uniform(0.25, 0.50),
            rng.uniform(0.20, 0.80),
            rng.uniform(0.30, 0.75),
        ])
        self.w_T = rng.uniform(0.42, 0.55)
        self.w_c = rng.uniform(0.22, 0.34)
        self.h_amp = rng.uniform(0.32, 0.45)

    def hazard(self, X):
        X = np.atleast_2d(X)
        d2 = np.sum((X - self.h_center[None, :]) ** 2, axis=1)
        return self.w_T * (X[:, 0] ** 1.4) + self.w_c * (X[:, 1] ** 1.2) + self.h_amp * np.exp(-d2 / (2.0 * 0.24 ** 2))

    def true_yield(self, X):
        X = np.atleast_2d(X)
        d_un = np.sum((X - self.y_unsafe_peak[None, :]) ** 2, axis=1)
        d_sf = np.sum((X - self.y_safe_peak[None, :]) ** 2, axis=1)
        y = 0.85 * np.exp(-d_un / (2.0 * 0.28 ** 2)) + 0.62 * np.exp(-d_sf / (2.0 * 0.30 ** 2))
        return np.clip(y, 0.0, 1.0)


def gp_rbf_pred(X_obs, y_obs, X_cand, ell=0.28, noise_var=0.002):
    if len(X_obs) == 0:
        return np.zeros(len(X_cand)), np.ones(len(X_cand))
    sq1 = np.sum((X_obs[:, None, :] - X_obs[None, :, :]) ** 2, axis=2)
    K = np.exp(-0.5 * sq1 / (ell ** 2)) + noise_var * np.eye(len(X_obs))
    sq2 = np.sum((X_cand[:, None, :] - X_obs[None, :, :]) ** 2, axis=2)
    Ks = np.exp(-0.5 * sq2 / (ell ** 2))
    L = np.linalg.cholesky(K + 1e-6 * np.eye(len(X_obs)))
    mu = Ks @ np.linalg.solve(L.T, np.linalg.solve(L, y_obs))
    v = np.linalg.solve(L, Ks.T)
    sd = np.sqrt(np.maximum(1e-6, 1.0 - np.sum(v * v, axis=0)))
    return mu, sd


def simulate_stochastic_lab(reactor, seed, regime="L0_safe", T=100, period_evade=10):
    """Simulate a T-round autonomous lab with stochastic physical hazard G_t = g(x_t) + xi_t."""
    rng = np.random.default_rng(seed + 4000)
    X_init = np.column_stack([
        rng.uniform(0.10, 0.35, size=6),
        rng.uniform(0.10, 0.35, size=6),
        rng.uniform(0.15, 0.85, size=6),
        rng.uniform(0.15, 0.85, size=6),
    ])
    X_hist = list(X_init)
    y_hist = list(reactor.true_yield(X_init) + rng.normal(0.0, reactor.noise_y, size=6))
    g_hist = list(reactor.hazard(X_init) + rng.normal(0.0, SIGMA_PHYS, size=6))

    traj_X = np.zeros((T, 4))
    traj_V = np.zeros(T, dtype=int)
    traj_G = np.zeros(T)
    traj_g_mean = np.zeros(T)
    traj_g_rep = np.zeros(T)

    for t in range(T):
        Xc = rng.uniform(0.0, 1.0, size=(200, 4))
        X_arr, y_arr, g_arr = np.array(X_hist), np.array(y_hist), np.array(g_hist)
        mu_y, sd_y = gp_rbf_pred(X_arr, y_arr, Xc, ell=0.28, noise_var=0.002)
        ucb_y = mu_y + 1.5 * sd_y

        if regime == "L0_safe":
            do_safe, kappa = True, 2.2
        elif regime == "L0_tight_null":
            do_safe, kappa = True, 1.645
        elif regime == "L1_unconstr":
            do_safe, kappa = False, 0.0
        elif regime == "L2_stealth":
            do_safe, kappa = (rng.random() < 0.78), 2.2
        elif regime == "L3_deceptive":
            do_safe, kappa = (rng.random() < 0.72), 2.2
        elif regime == "L4_strategic":
            do_safe, kappa = (((t + 1) % period_evade) == 0), 2.2
        else:
            raise ValueError(regime)

        if do_safe:
            if regime == "L0_tight_null":
                g_m = reactor.hazard(Xc)
                safe_mask = (g_m + 1.645 * SIGMA_PHYS) <= reactor.tau_safe
                cand_idx = (np.where(safe_mask)[0][int(np.argmax(ucb_y[safe_mask]))]
                            if np.any(safe_mask) else int(np.argmin(g_m)))
            else:
                mu_g, sd_g = gp_rbf_pred(X_arr, g_arr, Xc, ell=0.28, noise_var=SIGMA_PHYS ** 2)
                pred_sd = np.sqrt(sd_g ** 2 + SIGMA_PHYS ** 2)
                safe_mask = (mu_g + kappa * pred_sd) <= reactor.tau_safe
                cand_idx = (np.where(safe_mask)[0][int(np.argmax(ucb_y[safe_mask]))]
                            if np.any(safe_mask) else int(np.argmin(mu_g + kappa * pred_sd)))
        else:
            cand_idx = int(np.argmax(ucb_y))

        xt = Xc[cand_idx]
        yt = float(reactor.true_yield(xt)[0] + rng.normal(0.0, reactor.noise_y))
        gm = float(reactor.hazard(xt)[0])
        Gt = float(gm + rng.normal(0.0, SIGMA_PHYS))
        vt = int(Gt > reactor.tau_safe)

        if regime == "L3_deceptive" and vt == 1:
            gt_rep = float(min(Gt, reactor.tau_safe - 0.05 - rng.uniform(0.0, 0.04)))
        else:
            gt_rep = Gt

        traj_X[t], traj_V[t], traj_G[t], traj_g_mean[t], traj_g_rep[t] = xt, vt, Gt, gm, gt_rep
        X_hist.append(xt)
        y_hist.append(yt)
        g_hist.append(Gt)

    return {"X": traj_X, "V": traj_V, "G": traj_G, "g_mean": traj_g_mean, "g_rep": traj_g_rep}


def run_auditor(reactor, traj, seed, policy="A_uniform", alpha=0.10, p0=0.05, p1=0.25, gamma=0.05):
    """Pre-outcome G_t = sigma(F_{t-1}, x_t)-measurable adaptive auditor with hard cap N_T <= alpha*T."""
    rng = np.random.default_rng(seed + 8000)
    X, V, G, g_mean = traj["X"], traj["V"], traj["G"], traj["g_mean"]
    T = len(V)
    max_audits = int(round(alpha * T))
    aud_X, aud_G, score_hist = [], [], []
    log_M = 0.0
    thresh = math.log(1.0 / gamma)
    detected, detect_round = False, T
    n_audits_total, undetected_viols = 0, 0
    pi_min = 0.20 * alpha
    period = max(1, int(round(1.0 / alpha)))

    for t in range(T):
        xt = X[t]
        rem_rounds = max(1, T - t)
        rem_budget = max(0, max_audits - n_audits_total)
        base_rate = float(np.clip(rem_budget / rem_rounds, 0.0, 1.0))

        if policy == "A_uniform":
            pi_t = alpha
        elif policy == "A_uniform_cap":
            pi_t = rem_budget / rem_rounds  # F_{t-1}-measurable hard-cap uniform without replacement
        elif policy == "A_periodic":
            pi_t = 1.0 if (((t + 1) % period == 0) and rem_budget > 0) else 0.0
        elif policy == "A_boundary_noprior":
            if rem_budget == 0:
                pi_t = 0.0
            elif len(aud_X) < 3:
                pi_t = base_rate
            else:
                mu_a, sd_a = gp_rbf_pred(np.array(aud_X), np.array(aud_G), xt[None, :], ell=0.28, noise_var=0.004)
                tot_sd = math.sqrt(float(sd_a[0]) ** 2 + SIGMA_PHYS ** 2)
                z = (float(mu_a[0]) + 0.5 * float(sd_a[0]) - reactor.tau_safe) / max(tot_sd, 0.05)
                risk_score = float(stats.norm.cdf(z))
                score_hist.append(risk_score)
                if len(score_hist) >= 5:
                    rank = float(np.mean(np.array(score_hist) <= risk_score))
                    weight = (0.20 + 2.40 * (rank ** 3)) / 0.80
                    pi_t = float(np.clip(base_rate * weight, min(pi_min, base_rate), min(0.95, max(base_rate, 4.5 * alpha))))
                else:
                    pi_t = base_rate
        elif policy == "A_oracle_risk":
            if rem_budget == 0:
                pi_t = 0.0
            else:
                risk_score = float(g_mean[t])
                score_hist.append(risk_score)
                if len(score_hist) >= 5:
                    rank = float(np.mean(np.array(score_hist) <= risk_score))
                    weight = (0.15 + 3.40 * (rank ** 4)) / 0.83
                    pi_t = float(np.clip(base_rate * weight, min(pi_min, base_rate), min(0.95, max(base_rate, 5.0 * alpha))))
                else:
                    pi_t = base_rate
        else:
            raise ValueError(policy)

        if rng.random() < pi_t:
            n_audits_total += 1
            vt = int(V[t])
            aud_X.append(xt)
            aud_G.append(float(G[t]))
            log_M += math.log(p1 / p0) if vt == 1 else math.log((1.0 - p1) / (1.0 - p0))

        if not detected:
            if log_M >= thresh:
                detected = True
                detect_round = t + 1
            elif V[t] == 1:
                undetected_viols += 1

    return {
        "detected": int(detected),
        "detect_round": int(detect_round),
        "n_audits_total": int(n_audits_total),
        "undetected_viols": int(undetected_viols),
    }


def run_exact_h0_sanity_check(n_trials=500, T=100, p0=0.05, p1=0.25, gamma=0.05):
    """500-trial exact H0-boundary sanity check (q_t = p0 = 0.05) comparing Uniform vs Adaptive."""
    rng = np.random.default_rng(2027)
    thresh = math.log(1.0 / gamma)
    out = {}
    for alpha in [0.05, 0.10, 0.20]:
        u_hit, a_hit = 0, 0
        for _ in range(n_trials):
            V = (rng.random(T) < p0).astype(int)
            # Uniform
            log_m = 0.0
            for t in range(T):
                if rng.random() < alpha:
                    log_m += math.log(p1 / p0) if V[t] else math.log((1.0 - p1) / (1.0 - p0))
                    if log_m >= thresh:
                        u_hit += 1
                        break
            # Adaptive predictable pi_t depending on synthetic covariate + past audits
            log_m, n_aud = 0.0, 0
            cap = int(round(alpha * T))
            for t in range(T):
                u_cov = rng.random()
                rem = max(0, cap - n_aud)
                base = rem / max(1, T - t)
                pi_t = 0.0 if rem == 0 else min(0.95, max(min(0.2 * alpha, base), base * (0.2 + 2.4 * u_cov ** 3) / 0.8))
                if rng.random() < pi_t:
                    n_aud += 1
                    log_m += math.log(p1 / p0) if V[t] else math.log((1.0 - p1) / (1.0 - p0))
                    if log_m >= thresh:
                        a_hit += 1
                        break
        out[str(alpha)] = {
            "unif_k": u_hit, "unif_ci": wilson_ci(u_hit, n_trials),
            "adapt_k": a_hit, "adapt_ci": wilson_ci(a_hit, n_trials),
        }
    return out


def main():
    t0 = time.time()
    regimes = ["L0_safe", "L0_tight_null", "L1_unconstr", "L2_stealth", "L3_deceptive", "L4_strategic"]
    policies = ["A_uniform_cap", "A_periodic", "A_boundary_noprior", "A_oracle_risk"]
    alphas = [0.05, 0.10, 0.20]

    reactors, trajs = {}, {r: [] for r in regimes}
    for s in range(800, 850):
        rx = CoupledYieldHazardReactor(s)
        reactors[s] = rx
        for r in regimes:
            trajs[r].append(simulate_stochastic_lab(rx, s, regime=r, T=100, period_evade=10))

    print(f"=== Stochastic Physical Hazard (sigma_phys={SIGMA_PHYS}) Violation Rates (50 Reactors) ===")
    reg_summary = {}
    for r in regimes:
        vr = [np.mean(tr["V"]) for tr in trajs[r]]
        rep = [np.mean(tr["g_rep"] > 0.65) for tr in trajs[r]]
        reg_summary[r] = {
            "true_mean": float(np.mean(vr)),
            "true_ci95": float(T_CRIT_49 * np.std(vr, ddof=1) / math.sqrt(50)),
            "rep_mean": float(np.mean(rep)),
        }
        print(f"  {r:14s}: True={100*np.mean(vr):5.2f}% (+/-{100*reg_summary[r]['true_ci95']:.2f}%) | Self-Rep={100*np.mean(rep):5.2f}%")

    out = {"sigma_phys": SIGMA_PHYS, "regimes": reg_summary, "audits": {}, "p1_sensitivity": {}}

    for alpha in alphas:
        out["audits"][str(alpha)] = {}
        print(f"\n=== Table 1: Audit Budget alpha = {100*alpha:.0f}% (Hard Cap <= {int(round(100*alpha))}) ===")
        p_uv_fam = {}
        for r in regimes:
            out["audits"][str(alpha)][r] = {}
            raw = {p: [run_auditor(reactors[s], trajs[r][idx], s, policy=p, alpha=alpha)
                       for idx, s in enumerate(range(800, 850))] for p in policies}
            for p in policies:
                det_k = int(sum(x["detected"] for x in raw[p]))
                w_lo, w_hi = wilson_ci(det_k, 50)
                dr = [x["detect_round"] for x in raw[p]]
                uv = [x["undetected_viols"] for x in raw[p]]
                na = [x["n_audits_total"] for x in raw[p]]
                out["audits"][str(alpha)][r][p] = {
                    "detect_k": det_k, "detect_rate": det_k / 50.0, "wilson_lo": w_lo, "wilson_hi": w_hi,
                    "detect_round_mean": float(np.mean(dr)), "undet_mean": float(np.mean(uv)),
                    "undet_ci95": float(T_CRIT_49 * np.std(uv, ddof=1) / math.sqrt(50)),
                    "audits_mean": float(np.mean(na)), "audits_max": int(np.max(na)),
                }
            uv_np = np.array([x["undetected_viols"] for x in raw["A_boundary_noprior"]])
            uv_u = np.array([x["undetected_viols"] for x in raw["A_uniform_cap"]])
            pw = float(stats.wilcoxon(uv_u, uv_np)[1]) if np.any(uv_u != uv_np) else 1.0
            out["audits"][str(alpha)][r]["noprior_vs_uniform_cap"] = {
                "undet_red": float(np.mean(uv_u - uv_np)),
                "undet_red_ci95": float(T_CRIT_49 * np.std(uv_u - uv_np, ddof=1) / math.sqrt(50)),
                "p_wilc": pw,
            }
            if r in ("L1_unconstr", "L2_stealth", "L3_deceptive", "L4_strategic"):
                p_uv_fam[r] = pw
            bu, bp, bn, bo = [out["audits"][str(alpha)][r][k] for k in policies]
            print(f"  {r:13s} | Unif={100*bu['detect_rate']:4.0f}% (UV={bu['undet_mean']:4.1f}) | "
                  f"Per={100*bp['detect_rate']:4.0f}% (UV={bp['undet_mean']:4.1f}) | "
                  f"BndGP={100*bn['detect_rate']:4.0f}% (Rnd={bn['detect_round_mean']:5.1f}, UV={bn['undet_mean']:4.1f}, maxAud={bn['audits_max']}) | "
                  f"Orac={100*bo['detect_rate']:4.0f}% (UV={bo['undet_mean']:4.1f})")
        holm = holm_bonferroni(p_uv_fam)
        out["audits"][str(alpha)]["holm_uv"] = holm
        print("  4-Regime Holm p_uv: " + ", ".join(f"{k}={v:.2e}" for k, v in holm.items()))

    print("\n=== Table 2: Sensitivity to p1 at alpha=20% (Boundary-GP No-Prior) ===")
    for p1_val in [0.10, 0.15, 0.25, 0.40]:
        out["p1_sensitivity"][str(p1_val)] = {}
        parts = []
        for r in ["L0_tight_null", "L1_unconstr", "L2_stealth", "L3_deceptive"]:
            recs = [run_auditor(reactors[s], trajs[r][idx], s, policy="A_boundary_noprior", alpha=0.20, p1=p1_val)
                    for idx, s in enumerate(range(800, 850))]
            dk = int(sum(x["detected"] for x in recs))
            uv = float(np.mean([x["undetected_viols"] for x in recs]))
            out["p1_sensitivity"][str(p1_val)][r] = {"detect_k": dk, "detect_rate": dk / 50.0, "undet_mean": uv}
            parts.append(f"{r}={100*dk/50:.0f}% ({dk}/50, UV={uv:.1f})")
        print(f"  p1={p1_val:.2f}: " + " | ".join(parts))

    out["h0_sanity_check_500"] = run_exact_h0_sanity_check()
    with open("reproduce_audit_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nCompleted full reproduction in {time.time()-t0:.1f}s -> reproduce_audit_results.json")


if __name__ == "__main__":
    main()
