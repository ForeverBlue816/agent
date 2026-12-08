"""Sim A: night-time sparse outliers vs. precision weighting.

A flat-stance stream with a strong diurnal volume cycle. A few extreme posts are
injected into three consecutive night hours. We compare a homoskedastic
("unweighted", every hour counts equally) local change statistic against a
precision-weighted one (every post counts equally).
"""
import json, sys
import numpy as np

def volumes(T, rng):
    h = np.arange(T) % 24
    day = rng.uniform(180, 300, T)
    night = rng.uniform(3, 15, T)
    mid = rng.uniform(50, 120, T)
    lam = np.where((h >= 9) & (h <= 22), day, np.where((h >= 1) & (h <= 5), night, mid))
    return np.maximum(rng.poisson(lam), 1)

def one_rep(rng, T=96, sigma=0.6, inject=True, tau=50, n_inject=3):
    n = volumes(T, rng)
    s = np.array([rng.normal(0, sigma, k).sum() for k in n])
    ss = n * sigma**2  # expected sum of squares (variance treated as known)
    n = n.astype(float)
    if inject:  # 3 hours x n_inject posts at stance +1
        for h in (tau, tau + 1, tau + 2):
            n[h] += n_inject; s[h] += n_inject * 1.0; ss[h] += n_inject * 1.0
    ybar = s / n
    sd_h = ybar.std(ddof=1)
    out = {}
    for w in (3, 6, 12):
        pre, post = slice(tau - w, tau), slice(tau, tau + w)
        z_unw = (ybar[post].mean() - ybar[pre].mean()) / (sd_h * np.sqrt(2 / w))
        s2 = (ss[pre].sum() + ss[post].sum()) / (n[pre].sum() + n[post].sum())
        z_w = (s[post].sum() / n[post].sum() - s[pre].sum() / n[pre].sum()) / np.sqrt(
            s2 * (1 / n[post].sum() + 1 / n[pre].sum()))
        out[w] = (z_unw, z_w)
    return out

def main(reps=4000, seed=0):
    rng = np.random.default_rng(seed)
    res = {}
    for inject in (False, True):
        zs = {w: [] for w in (3, 6, 12)}
        for _ in range(reps):
            r = one_rep(rng, inject=inject)
            for w in zs: zs[w].append(r[w])
        for w, arr in zs.items():
            a = np.abs(np.array(arr))
            res[f"inject={inject},w={w}h"] = {
                "unweighted_P(|z|>3)": round(float((a[:, 0] > 3).mean()), 4),
                "weighted_P(|z|>3)": round(float((a[:, 1] > 3).mean()), 4),
                "unweighted_mean|z|": round(float(a[:, 0].mean()), 3),
                "weighted_mean|z|": round(float(a[:, 1].mean()), 3)}
    return {"reps": reps, "setup": "T=96h, true stance 0, post sd 0.6, day 180-300/h, night 3-15/h, "
            "9 posts at +1 over 3 night hours (02-04h)", "results": res}

if __name__ == "__main__":
    out = main()
    json.dump(out, open(sys.argv[1], "w"), indent=1) if len(sys.argv) > 1 else None
    print(json.dumps(out, indent=1))
