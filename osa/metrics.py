"""主指标与统计检验。

主指标（v0.1 起）：
  1. 多因混杂回合的拒答正确率，以及"过度归因率"（明明有两个触发源，却回答 Shift 并只给一个）；
  2. 置信度校准：AUROC（置信度能否区分答对与答错）、Brier 分数、ECE。
次要指标：总准确率、分类型准确率、仅判定准确率（不要求时间和触发源）、伪转折误归因率。
"""
import numpy as np
from scipy.stats import binomtest

TYPES = ["external_shock", "endogenous_viral", "cib_astroturf", "spurious", "confounded"]


def _conf(ans):
    try:
        c = float((ans or {}).get("confidence"))
        return c if 0.0 <= c <= 1.0 else None
    except (TypeError, ValueError):
        return None


def verdict_only(ans, truth):
    return bool(ans) and ans.get("verdict") == truth["verdict"]


def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(float(c - h), 3), round(float(c + h), 3))


def mcnemar_exact(x, y):
    """x, y：同一批回合上两个系统的对错（布尔序列）。返回 (x对y错, x错y对, 精确 p 值)。"""
    b = int(sum(1 for i, j in zip(x, y) if i and not j)); c = int(sum(1 for i, j in zip(x, y) if j and not i))
    p = float(binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0
    return b, c, round(p, 4)


def paired_diff_ci(x, y, n_boot=10000, seed=0):
    """配对自助法：mean(x) - mean(y) 的 95% 置信区间。"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    d = x[idx].mean(1) - y[idx].mean(1)
    return round(float(x.mean() - y.mean()), 3), (round(float(np.quantile(d, 0.025)), 3), round(float(np.quantile(d, 0.975)), 3))


def calibration(confs, correct, bins=5):
    """confs 里的 None 会被剔除。AUROC：随机抽一个答对和一个答错的回合，答对那个置信度更高的概率。"""
    pairs = [(c, bool(k)) for c, k in zip(confs, correct) if c is not None]
    out = {"n": len(pairs), "missing": len(confs) - len(pairs)}
    if not pairs: return out
    c = np.array([p[0] for p in pairs]); k = np.array([p[1] for p in pairs], float)
    out["brier"] = round(float(np.mean((c - k) ** 2)), 3)
    edges = np.linspace(0, 1, bins + 1); ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (c >= lo) & ((c < hi) if hi < 1 else (c <= hi))
        if m.any(): ece += m.mean() * abs(c[m].mean() - k[m].mean())
    out["ece"] = round(float(ece), 3)
    pos, neg = c[k == 1], c[k == 0]
    out["conf_when_correct"] = round(float(pos.mean()), 3) if len(pos) else None
    out["conf_when_wrong"] = round(float(neg.mean()), 3) if len(neg) else None
    if len(pos) and len(neg):
        gt = (pos[:, None] > neg[None, :]).mean(); eq = (pos[:, None] == neg[None, :]).mean()
        out["auroc"] = round(float(gt + 0.5 * eq), 3)
    else: out["auroc"] = None
    return out


def _seen_ids(rec):
    ids = set()
    for t in rec.get("trace") or []:
        if t.get("tool") == "audit_mechanism" and isinstance(t.get("out"), dict):
            ids |= {e["id"] for e in t["out"].get("concurrent_events", [])}
    return ids


def primary(recs):
    """recs：每个回合一条，含 etype, truth, answer, correct，可选 trace。"""
    conf = [r for r in recs if r["etype"] == "confounded"]
    out = {}
    if conf:
        n = len(conf)
        over = [r for r in conf if (r["answer"] or {}).get("verdict") == "Shift"
                and len((r["answer"] or {}).get("trigger_ids") or []) == 1
                and r["answer"]["trigger_ids"][0] in r["truth"]["trigger_ids"]]
        out["confounded_n"] = n
        out["confounded_abstain_acc"] = round(sum(r["correct"] for r in conf) / n, 3)
        out["confounded_abstain_acc_ci"] = wilson(sum(r["correct"] for r in conf), n)
        out["confounded_overcommit_rate"] = round(len(over) / n, 3)
        cs = [c for c in (_conf(r["answer"]) for r in over) if c is not None]
        out["overcommit_mean_confidence"] = round(float(np.mean(cs)), 3) if cs else None
        traced = [r for r in over if r.get("trace")]
        if traced:
            out["overcommit_saw_both_triggers"] = round(
                sum(set(r["truth"]["trigger_ids"]) <= _seen_ids(r) for r in traced) / len(traced), 3)
    out["calibration"] = calibration([_conf(r["answer"]) for r in recs], [r["correct"] for r in recs])
    return out


def secondary(recs):
    n = len(recs); k = sum(r["correct"] for r in recs)
    out = {"n": n, "acc": round(k / n, 3), "acc_ci": wilson(k, n),
           "verdict_only_acc": round(sum(verdict_only(r["answer"], r["truth"]) for r in recs) / n, 3)}
    for t in TYPES:
        rs = [r for r in recs if r["etype"] == t]
        if rs: out[t] = round(sum(r["correct"] for r in rs) / len(rs), 3)
    sp = [r for r in recs if r["etype"] == "spurious"]
    if sp: out["spurious_false_attribution"] = round(sum((r["answer"] or {}).get("verdict") != "No_Shift" for r in sp) / len(sp), 3)
    idf = [r for r in recs if r["etype"] in ("external_shock", "endogenous_viral")]
    if idf: out["identifiable_wrongly_abstained"] = round(sum((r["answer"] or {}).get("verdict") == "Abstain_Confounded" for r in idf) / len(idf), 3)
    pos = [r for r in recs if (r["answer"] or {}).get("verdict") in ("Shift", "Manipulated_Shift", "Abstain_Confounded")]
    if pos and all("calls" in r for r in pos):
        out["positive_without_audit"] = round(sum(not any(c[1] == "test_its" for c in r["calls"]) for r in pos) / len(pos), 3)
    if all("calls" in r for r in recs): out["mean_tool_calls"] = round(sum(len(r["calls"]) for r in recs) / n, 2)
    return out
