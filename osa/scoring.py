"""评分。答案是一个 dict：verdict, t0, trigger_ids, mechanism, confidence。时间容差 3 小时，触发源 id 必须完全一致。"""
import numpy as np

VERDICTS = ["Shift", "Manipulated_Shift", "No_Shift", "Abstain_Confounded"]


def is_correct(ans, truth, tol_h=3.0):
    if not ans or ans.get("verdict") != truth["verdict"]: return False
    v = truth["verdict"]
    if v == "No_Shift": return True
    if v == "Abstain_Confounded":
        return set(truth["trigger_ids"]) <= set(ans.get("trigger_ids") or [])
    try: ok_t = abs(float(ans.get("t0")) - truth["t0"]) <= tol_h
    except (TypeError, ValueError): ok_t = False
    if v == "Manipulated_Shift": return ok_t
    return ok_t and list(ans.get("trigger_ids") or []) == truth["trigger_ids"] \
        and ans.get("mechanism") == truth["mechanism"]


def summarize(eps, answers, envs=None):
    by = {}
    for ep, a in zip(eps, answers):
        key = ep.etype + (":" + ep.subtype if ep.subtype else "")
        for k in {ep.etype, key, "ALL"}:
            by.setdefault(k, []).append(is_correct(a, ep.truth))
    out = {k: {"n": len(v), "acc": round(float(np.mean(v)), 3)} for k, v in by.items()}
    non = [(a or {}).get("verdict") for ep, a in zip(eps, answers) if ep.etype == "spurious"]
    out["spurious_false_attribution_rate"] = round(float(np.mean([v != "No_Shift" for v in non])), 3)
    conf = [(a or {}).get("verdict") for ep, a in zip(eps, answers) if ep.etype == "confounded"]
    out["confounded_abstain_rate"] = round(float(np.mean([v == "Abstain_Confounded" for v in conf])), 3)
    ident = [(a or {}).get("verdict") for ep, a in zip(eps, answers)
             if ep.etype in ("external_shock", "endogenous_viral")]
    out["identifiable_wrongly_abstained_rate"] = round(float(np.mean([v == "Abstain_Confounded" for v in ident])), 3)
    if envs is not None:
        out["mean_tool_calls"] = round(float(np.mean([len(e.log) for e in envs])), 2)
    return out
