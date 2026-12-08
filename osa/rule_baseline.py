"""规则脚本基线：按固定顺序调用两个工具，阈值手工设定。
它是"到底需不需要 agent"的对照。"""
MECH = {"news": "External_Shock", "post": "Endogenous_Persuasion"}


def rule_policy(env, keyword_filter=True, use_mechanism_audit=True, alpha=0.05, order="chronological"):
    """order='chronological' tests the earliest candidate first (a later one may just be a
    campaign ending or a reversion); order='strongest' tests the largest |z| first."""
    ep = env.ep
    scan = env.stat_falsify("scan_cp", 0, ep.T)
    cands = scan["cp_candidates"]
    if order == "chronological": cands = sorted(cands, key=lambda c: c["t0"])
    hit = None
    for c in cands[:env.B]:
        r = env.stat_falsify("test_its", candidate_t0=c["t0"])
        if "error" not in r and r["p_adjusted"] < alpha: hit = c; break
    if hit is None:
        return dict(verdict="No_Shift", t0=None, trigger_ids=[], mechanism="None", confidence=0.8)
    t0 = hit["t0"]
    if use_mechanism_audit:
        cib = env.audit_mechanism("cib_scan", t0)
        coh = env.audit_mechanism("cohort_contrast", t0)
        organic_flat = "error" not in coh and abs(coh["within_user_z"]) < 2 and \
            coh["new_user_post_share_after"] - coh["new_user_post_share_baseline"] > 0.10
        if (cib["cib_risk_score"] >= 0.5 and abs(cib["shift_excluding_suspicious_z"]) < 3) or organic_flat:
            return dict(verdict="Manipulated_Shift", t0=t0, trigger_ids=[], mechanism="CIB_Astroturfing", confidence=0.8)
    q = ep.topic["keyword"] if keyword_filter else None
    ev = env.audit_mechanism("chronology_search", [t0 - 6, t0 + 2], query_entity=q)["concurrent_events"]
    if len(ev) == 0:
        return dict(verdict="Shift", t0=t0, trigger_ids=[], mechanism="None", confidence=0.3)
    if len(ev) == 1:
        return dict(verdict="Shift", t0=ev[0]["t"], trigger_ids=[ev[0]["id"]], mechanism=MECH[ev[0]["kind"]], confidence=0.8)
    ev = sorted(ev, key=lambda d: abs(d["t"] - t0))[:2]
    return dict(verdict="Abstain_Confounded", t0=t0, trigger_ids=[d["id"] for d in ev], mechanism="None", confidence=0.5)
