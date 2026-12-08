"""Sim C: multiplicity and optional stopping.

(1) m independent null tests: naive vs Holm vs Bonferroni-by-budget FWER.
(2) Optional stopping: peek after every batch and stop at the first p<0.05,
    versus an anytime-valid mixture e-process with threshold 1/alpha.
"""
import json, sys
import numpy as np
from scipy.stats import norm

def fwer(m=5, reps=20000, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.uniform(size=(reps, m))
    naive = (p.min(1) < alpha).mean()
    ps = np.sort(p, 1)
    holm = (ps[:, 0] < alpha / m).mean()  # Holm rejects at least one iff smallest p < alpha/m
    return {"m": m, "naive_FWER": round(float(naive), 4), "holm_or_bonferroni_FWER": round(float(holm), 4)}

def optional_stopping(reps=20000, batch=10, looks=20, alpha=0.05, tau2=0.05, seed=1, mu=0.0):
    rng = np.random.default_rng(seed)
    x = rng.normal(mu, 1, size=(reps, batch * looks))
    S = np.cumsum(x, 1)[:, batch - 1::batch]
    n = np.arange(1, looks + 1) * batch
    p = 2 * (1 - norm.cdf(np.abs(S) / np.sqrt(n)))
    naive = (p < alpha).any(1).mean()
    # mixture likelihood-ratio e-process, N(0, tau2) prior on the mean
    logE = -0.5 * np.log1p(n * tau2) + tau2 * S**2 / (2 * (1 + n * tau2))
    eproc = (logE >= np.log(1 / alpha)).any(1).mean()
    return {"mu": mu, "looks": looks, "naive_reject_any_look": round(float(naive), 4),
            "e_process_reject_any_look": round(float(eproc), 4)}

def main():
    return {"independent_tests": [fwer(m) for m in (3, 5, 10)],
            "optional_stopping_null": optional_stopping(mu=0.0),
            "optional_stopping_alt_mu0.25": optional_stopping(mu=0.25, seed=2)}

if __name__ == "__main__":
    out = main()
    json.dump(out, open(sys.argv[1], "w"), indent=1) if len(sys.argv) > 1 else None
    print(json.dumps(out, indent=1))
