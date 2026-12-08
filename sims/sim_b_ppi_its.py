"""Sim B: interrupted time series under classifier-bias drift, with and without
a prediction-powered (gold-label) correction.

Hourly mean stance = AR(1) latent + optional true level shift + classifier bias
that may itself shift at t0. We test the level change at t0 with
(i) OLS naive SE, (ii) OLS + Newey-West HAC, (iii) HAC + PPI correction using
n_audit gold labels on each side of t0.
"""
import json, sys
import numpy as np
import statsmodels.api as sm
from scipy.stats import norm

def volumes(T, rng):
    h = np.arange(T) % 24
    lam = np.where((h >= 9) & (h <= 22), rng.uniform(180, 300, T),
                   np.where((h >= 1) & (h <= 5), rng.uniform(3, 15, T), rng.uniform(50, 120, T)))
    return np.maximum(rng.poisson(lam), 1)

def run(reps, delta, bias_shift, n_audit=75, T=240, t0=120, rho=0.6, sd_u=0.02,
        sd_post=0.6, sd_clf=0.30, seed=0):
    rng = np.random.default_rng(seed)
    x = np.arange(T) - t0
    D = (x >= 0).astype(float)
    X = sm.add_constant(np.column_stack([x, D]))
    rej = np.zeros(3); est = np.zeros(3)
    for _ in range(reps):
        n = volumes(T, rng)
        u = np.zeros(T); e = rng.normal(0, sd_u, T)
        u[0] = e[0] / np.sqrt(1 - rho**2)
        for t in range(1, T): u[t] = rho * u[t - 1] + e[t]
        noise = rng.normal(0, np.sqrt((sd_post**2 + sd_clf**2) / n))
        y = u + delta * D + bias_shift * D + noise
        ols = sm.OLS(y, X).fit()
        hac = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
        b_ols, se_ols = ols.params[2], ols.bse[2]
        b_hac, se_hac = hac.params[2], hac.bse[2]
        # gold audit: clf - gold on n_audit posts each side
        d_pre = rng.normal(0, sd_clf, n_audit)
        d_post = rng.normal(bias_shift, sd_clf, n_audit)
        dhat = d_post.mean() - d_pre.mean()
        se_d = np.sqrt(d_post.var(ddof=1) / n_audit + d_pre.var(ddof=1) / n_audit)
        b_ppi, se_ppi = b_hac - dhat, np.sqrt(se_hac**2 + se_d**2)
        for i, (b, se) in enumerate([(b_ols, se_ols), (b_hac, se_hac), (b_ppi, se_ppi)]):
            rej[i] += 2 * (1 - norm.cdf(abs(b / se))) < 0.05
            est[i] += b - delta
    names = ["OLS_naive", "OLS_HAC4", "PPI_HAC4"]
    return {nm: {"reject_rate": round(rej[i] / reps, 4), "mean_bias": round(est[i] / reps, 4)}
            for i, nm in enumerate(names)}

def main(reps=2000):
    out = {"reps": reps, "setup": "T=240h, t0=120, AR(1) rho=0.6 innov sd 0.02, post sd 0.6, "
           "classifier noise sd 0.30, diurnal volume, n_audit=75 per side unless stated"}
    out["null_clean (delta=0, bias_shift=0)"] = run(reps, 0.0, 0.0, seed=1)
    out["null_drift (delta=0, bias_shift=-0.12)"] = run(reps, 0.0, -0.12, seed=2)
    out["alt (delta=-0.25, bias_shift=+0.08)"] = run(reps, -0.25, 0.08, seed=3)
    sens = {}
    for na in (20, 40, 75, 150, 300):
        sens[na] = {"type1_under_drift": run(reps, 0.0, -0.12, n_audit=na, seed=10 + na)["PPI_HAC4"]["reject_rate"]}
        for d in (0.10, 0.15, 0.25):
            sens[na][f"power_delta={d}"] = run(reps, -d, 0.08, n_audit=na, seed=20 + na)["PPI_HAC4"]["reject_rate"]
    out["ppi_sensitivity_by_n_audit_per_side"] = sens
    return out

if __name__ == "__main__":
    out = main()
    json.dump(out, open(sys.argv[1], "w"), indent=1) if len(sys.argv) > 1 else None
    print(json.dumps(out, indent=1))
