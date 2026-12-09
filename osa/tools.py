"""两个工具，v0。

stat_falsify     : 宏观统计检验，作用在分类器标注的立场序列上
audit_mechanism  : 微观审计（新老用户对照、协同操纵特征、同期事件检索）

与方案文档有意不同的地方：
  * 变点扫描用的是按帖子数加权的局部两样本扫描，不是 Dm-BOCD；
  * 多重检验的处理方式：每个回合最多 B 次带金标审计的检验，p 值按预算做 Bonferroni 校正
    （无论 agent 怎样自适应地选择检验对象都有效）；同时报告一个校准的 e 值 (0.5/sqrt(p))，
    但没有任何判定依赖它。
"""
import numpy as np
import statsmodels.api as sm
from scipy.stats import norm


def _r(x, k=3):
    return None if x is None or not np.isfinite(x) else round(float(x), k)


class ToolEnv:
    def __init__(self, ep, audit_budget=3, n_audit=75, use_ppi=True, weighted=True, bin_h=1):
        """bin_h：时间粒度（小时）。合成沙盒用 1；真实数据帖子稀疏时用 3 或 6。
        对外的时间单位始终是小时，bin_h 只影响内部聚合。"""
        self.ep, self.B, self.n_audit = ep, audit_budget, n_audit
        self.use_ppi, self.weighted = use_ppi, weighted
        self.bin_h = int(bin_h)
        self.rng = np.random.default_rng(ep.seed + 7)
        self.audits_used = 0
        self.log = []
        p = ep.posts
        self.nb = int(np.ceil(ep.T / self.bin_h))                    # 时间格数
        self.hr = np.minimum((p["t"] / self.bin_h).astype(int), self.nb - 1)   # 每条帖子所在的格
        self.n = np.bincount(self.hr, minlength=self.nb).astype(float)
        self.s = np.bincount(self.hr, weights=p["clf"], minlength=self.nb)
        self.ss = np.bincount(self.hr, weights=p["clf"] ** 2, minlength=self.nb)

    def _bins(self, hours, lo=1):
        return max(lo, int(round(hours / self.bin_h)))

    # ------------------------------------------------------------------ tool 1
    def stat_falsify(self, action, t_start=None, t_end=None, candidate_t0=None, **_):
        if action == "scan_cp": out = self._scan(t_start, t_end)
        elif action == "test_its": out = self._its(candidate_t0)
        else: out = {"error": "action must be scan_cp or test_its"}
        self.log.append(("stat_falsify", action, out)); return out

    def _z(self, tau, w, mask=None):
        n, s, ss = (self.n, self.s, self.ss) if mask is None else mask
        a, b = slice(max(0, tau - w), tau), slice(tau, min(self.nb, tau + w))   # tau、w 的单位是格
        na, nb = n[a].sum(), n[b].sum()
        if na < 5 or nb < 5: return 0.0, np.nan, np.nan
        ma, mb = s[a].sum() / na, s[b].sum() / nb
        if self.weighted or mask is not None:
            v = (ss[a].sum() + ss[b].sum()) / (na + nb) - ((s[a].sum() + s[b].sum()) / (na + nb)) ** 2
            v = max(v, 1e-6)
            return (mb - ma) / np.sqrt(v * (1 / na + 1 / nb)), ma, mb
        yb = np.divide(s, n, out=np.full_like(s, np.nan), where=n > 0)
        sd = np.nanstd(yb, ddof=1)
        ua, ub = np.nanmean(yb[a]), np.nanmean(yb[b])
        return (ub - ua) / (sd * np.sqrt(2 / w)), ua, ub

    def _scan(self, t_start, t_end, w=12, zthr=4.0, top=3):
        T, bh = self.ep.T, self.bin_h
        wb = self._bins(w, lo=2)
        lo = int(max(wb, np.ceil((t_start or 0) / bh))); hi = int(min(self.nb - wb, np.floor((t_end or T) / bh)))
        zs = [(tau,) + self._z(tau, wb) for tau in range(lo, hi)]
        zs.sort(key=lambda r: -abs(r[1]))
        picked = []
        for tau, z, ma, mb in zs:
            if abs(z) < zthr: break
            if all(abs(tau * bh - q["t0"]) >= wb * bh for q in picked):
                picked.append(dict(t0=tau * bh, z=_r(z, 2), mean_before=_r(ma), mean_after=_r(mb)))
            if len(picked) == top: break
        out = {"cp_candidates": picked, "window_h": wb * bh, "z_threshold": zthr,
               "weighting": "per-post" if self.weighted else "per-hour"}
        if bh != 1: out["time_resolution_h"] = bh
        return out

    def _its(self, t0, half=48):
        if t0 is None: return {"error": "candidate_t0 required"}
        if self.audits_used >= self.B:
            return {"error": "audit budget exhausted", "remaining_audit_budget": 0}
        self.audits_used += 1
        bh = self.bin_h
        tb = int(round(float(t0) / bh)); t0 = tb * bh; hb = self._bins(half, lo=4)
        h = np.arange(max(0, tb - hb), min(self.nb, tb + hb)); h = h[self.n[h] > 0]
        need = 5 if bh == 1 else 3
        if len(h) < 2 * need + 2 or (h < tb).sum() < need or (h >= tb).sum() < need:
            return {"error": "not enough data around candidate_t0",
                    "remaining_audit_budget": self.B - self.audits_used}
        y = self.s[h] / self.n[h]
        X = sm.add_constant(np.column_stack([(h - tb) * bh, (h >= tb).astype(float)]))
        mod = sm.WLS(y, X, weights=self.n[h]) if self.weighted else sm.OLS(y, X)
        fit = mod.fit(cov_type="HAC", cov_kwds={"maxlags": self._bins(4)})
        beta, se = float(fit.params[2]), float(fit.bse[2])
        out = {"candidate_t0": t0, "beta_level_raw": _r(beta), "se_raw": _r(se)}
        dhat = 0.0
        if self.use_ppi:
            p = self.ep.posts
            d = p["clf"] - p["true"]            # gold audit: classifier label minus human label
            pre = np.flatnonzero((p["t"] >= t0 - 24) & (p["t"] < t0))
            post = np.flatnonzero((p["t"] >= t0) & (p["t"] < t0 + 24))
            a = self.rng.choice(pre, min(self.n_audit, len(pre)), replace=False)
            b = self.rng.choice(post, min(self.n_audit, len(post)), replace=False)
            dhat = d[b].mean() - d[a].mean()
            se = float(np.sqrt(se ** 2 + d[b].var(ddof=1) / len(b) + d[a].var(ddof=1) / len(a)))
            beta -= dhat
            out.update(classifier_bias_delta=_r(dhat), n_gold_labels=int(len(a) + len(b)))
        pval = float(2 * (1 - norm.cdf(abs(beta / se))))
        out.update(beta_level=_r(beta), se=_r(se), p_value=_r(pval, 5),
                   p_adjusted=_r(min(1.0, pval * self.B), 5),
                   e_value=_r(0.5 / np.sqrt(max(pval, 1e-12)), 2),
                   bias_corrected=self.use_ppi, remaining_audit_budget=self.B - self.audits_used)
        return out

    # ------------------------------------------------------------------ tool 2
    def audit_mechanism(self, mode, t_window=None, query_entity=None, top_k=8, **_):
        try:
            if mode == "cohort_contrast": out = self._cohort(self._t0(t_window))
            elif mode == "cib_scan": out = self._cib(self._t0(t_window))
            elif mode == "chronology_search": out = self._chron(t_window, query_entity, top_k)
            else: out = {"error": "mode must be cohort_contrast, cib_scan or chronology_search"}
        except (TypeError, ValueError, IndexError) as e:
            out = {"error": f"bad arguments: {e}"}
        self.log.append(("audit_mechanism", mode, out)); return out

    @staticmethod
    def _t0(tw):
        """cohort_contrast and cib_scan are centred on a change time: accept a number or [t0] or [a, b]."""
        if isinstance(tw, (int, float)): return float(tw)
        if len(tw) == 1: return float(tw[0])
        return float(tw[0])

    def _cohort(self, t0, margin=6.0):
        """Users first seen within `margin` hours before t0 count as newcomers, so the split is
        robust to the change point being located a few hours late."""
        p, fs = self.ep.posts, self.ep.first_seen
        U = len(fs)
        pre = (p["t"] >= t0 - 72) & (p["t"] < t0 - margin); post = (p["t"] >= t0) & (p["t"] < t0 + 48)
        cp = np.bincount(p["user"][pre], minlength=U); cq = np.bincount(p["user"][post], minlength=U)
        sp = np.bincount(p["user"][pre], weights=p["clf"][pre], minlength=U)
        sq = np.bincount(p["user"][post], weights=p["clf"][post], minlength=U)
        ex = (cp > 0) & (cq > 0)
        if ex.sum() < 10: return {"error": "too few users active on both sides of t0"}
        d = sq[ex] / cq[ex] - sp[ex] / cp[ex]
        m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
        new_after = (fs[p["user"][post]] >= t0 - margin).mean() if post.any() else np.nan
        base = (p["t"] >= t0 - 48 - margin) & (p["t"] < t0 - margin)
        new_base = (fs[p["user"][base]] >= t0 - 48 - 2 * margin).mean() if base.any() else np.nan
        return {"t0": _r(t0, 1), "n_existing_users": int(ex.sum()), "within_user_shift": _r(m),
                "within_user_se": _r(se), "within_user_z": _r(m / se, 2),
                "new_user_post_share_after": _r(new_after), "new_user_post_share_baseline": _r(new_base),
                "note": "computed on classifier labels (not bias-corrected)"}

    def _cib(self, t0):
        p, fs = self.ep.posts, self.ep.first_seen
        def stats(lo, hi):
            m = (p["t"] >= lo) & (p["t"] < hi)
            idx = np.flatnonzero(m); cl = p["cluster"][idx]
            dup = np.zeros(len(idx), bool)
            for c in np.unique(cl[cl >= 0]):
                k = cl == c
                if k.sum() >= 5 and len(np.unique(p["user"][idx][k])) >= 5: dup[k] = True
            with np.errstate(invalid="ignore"): young = p["age"][idx] < 14      # 没有注册时间时恒为 False
            return idx, dup, young
        idx, dup, young = stats(t0, t0 + 48)
        _, dup0, young0 = stats(t0 - 48, t0)
        if len(idx) == 0 or len(dup0) == 0: return {"error": "no posts around t0"}
        ds, ys, d0, y0 = dup.mean(), young.mean(), dup0.mean(), young0.mean()
        has_age = bool(np.isfinite(p["age"]).any())
        if has_age: risk = float(np.clip(0.5 * (ds - d0) / 0.25 + 0.5 * (ys - y0) / 0.25, 0, 1))
        else:                                   # 平台不提供注册时间：只用重复文本信号
            risk = float(np.clip((ds - d0) / 0.25, 0, 1)); ys = y0 = None
        susp = np.zeros(len(p["t"]), bool)
        susp[idx[dup | (young & (fs[p["user"][idx]] >= t0 - 6))]] = True
        keep = ~susp
        n = np.bincount(self.hr[keep], minlength=self.nb).astype(float)
        s = np.bincount(self.hr[keep], weights=p["clf"][keep], minlength=self.nb)
        ss = np.bincount(self.hr[keep], weights=p["clf"][keep] ** 2, minlength=self.nb)
        z, ma, mb = self._z(int(round(t0 / self.bin_h)), self._bins(24), mask=(n, s, ss))
        return {"t0": _r(t0, 1), "cib_risk_score": _r(risk), "near_duplicate_share": _r(ds),
                "near_duplicate_share_baseline": _r(d0), "young_account_share": _r(ys),
                "young_account_share_baseline": _r(y0), "account_age_available": has_age,
                "suspicious_post_share": _r(susp[idx].mean()),
                "shift_excluding_suspicious": _r(mb - ma), "shift_excluding_suspicious_z": _r(z, 2)}

    def _chron(self, tw, query, top_k):
        lo, hi = float(tw[0]), float(tw[1])
        hits = [d for d in self.ep.items if lo <= d["t"] <= hi]
        if query: hits = [d for d in hits if str(query).lower() in d["text"].lower()]
        hits = hits[: int(top_k)]
        return {"window": [_r(lo, 1), _r(hi, 1)], "query_entity": query,
                "concurrent_events": [dict(id=d["id"], kind=d["kind"], t=d["t"], text=d["text"]) for d in hits]}
