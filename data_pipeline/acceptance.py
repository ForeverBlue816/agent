"""事件数据的验收口径。所有"是否达标"的判断都以这里为准，不以总行数为准。

口径要点：
  * 只数【时间窗内】且【切题】的行；前置历史、窗口之后的评论、无关帖都不算规模。
  * "两侧都活跃的作者"按工具实际使用的窗口数：触发点前 72 小时到前 6 小时发过切题帖，
    且触发点后 48 小时内发过切题帖。空作者（已注销）不算；发帖量超过 1% 的账号单独列出。
  * 时间粒度：取 1/3/6 小时里最细的、能让每格切题帖中位数不少于 30 条的那个；都不满足则不达标。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .deidentify import residual_pii
from .lang import detect_lang

TARGET = dict(on_topic_in_window=20000, min_on_topic_in_window=8000, platforms=3, min_platforms=2,
              rows_per_platform=1500, both_sides=300, min_both_sides=150, per_bin=30, labels=300)


def _ts(v):
    return pd.Timestamp(v).tz_convert("UTC").timestamp() if pd.Timestamp(v).tzinfo else pd.Timestamp(v, tz="UTC").timestamp()


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    cats = sorted(set(a) | set(b)); po = float((a == b).mean())
    pe = sum(float((a == c).mean()) * float((b == c).mean()) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def evaluate(event_dir):
    d = Path(event_dir)
    import yaml
    event = yaml.safe_load((d / "event.yaml").read_text(encoding="utf-8"))
    df = pd.read_parquet(d / "posts.parquet")
    ws, we = _ts(event["window_start_utc"]), _ts(event["window_end_utc"])
    inw = df[(df.created_utc >= ws) & (df.created_utc < we)]
    ot = inw[inw.on_topic.astype(bool)]
    hours = (we - ws) / 3600
    lang = ot["lang"] if ot["lang"].notna().any() else ot["text"].map(detect_lang)
    m = {"event": str(d), "window_hours": round(hours, 1), "rows_total": int(len(df)),
         "rows_in_window": int(len(inw)), "on_topic_in_window": int(len(ot)),
         "by_platform": ot.platform.value_counts().to_dict(),
         "by_lang": lang.value_counts(dropna=False).rename(index=lambda x: "unknown" if x is None or x != x else x).to_dict(),
         "by_community_top": ot.community.value_counts().head(8).to_dict()}
    # 密度与建议的时间粒度
    rel = ((ot.created_utc - ws) // 3600).astype(int)
    hourly = np.bincount(rel, minlength=int(np.ceil(hours)))[: int(np.ceil(hours))]
    m["median_on_topic_per_hour"] = float(np.median(hourly)) if len(hourly) else 0.0
    m["recommended_bin_h"] = None
    for bh in (1, 3, 6):
        k = len(hourly) // bh
        if k and np.median(hourly[: k * bh].reshape(k, bh).sum(1)) >= TARGET["per_bin"]:
            m["recommended_bin_h"] = bh; break
    # 两侧活跃作者（工具口径）
    oa = df[df.on_topic.astype(bool) & df.author_hash.notna()]
    share = oa.author_hash.value_counts(normalize=True)
    heavy = set(share[share > 0.01].index)
    m["heavy_accounts"] = {"n": len(heavy), "share_of_on_topic_rows": round(float(share[share > 0.01].sum()), 3)}
    both = {}
    for trig in event.get("candidate_triggers") or []:
        t = _ts(trig["time_utc"])
        a = set(oa[(oa.created_utc >= t - 72 * 3600) & (oa.created_utc < t - 6 * 3600)].author_hash) - heavy
        b = set(oa[(oa.created_utc >= t) & (oa.created_utc < t + 48 * 3600)].author_hash) - heavy
        both[trig.get("description") or trig["time_utc"]] = len(a & b)
    m["authors_both_sides_tool_window"] = both
    m["account_age_available"] = round(float(df.author_created_utc.notna().mean()), 3)
    m["null_author_share"] = round(float(ot.author_hash.isna().mean()), 3) if len(ot) else None
    txt = ot.text.fillna("")
    m["empty_text_share"] = round(float((txt.str.strip() == "").mean()), 3) if len(ot) else None
    m["residual_pii_rows"] = int(df.text.fillna("").map(residual_pii).gt(0).sum())
    m["raw_dir_present"] = (d / "raw").exists()
    # 新闻
    news_p = d / "news.jsonl"
    if news_p.exists():
        news = [json.loads(l) for l in open(news_p, encoding="utf-8") if l.strip()]
        m["news"] = {"n": len(news), "on_topic": sum(bool(n.get("on_topic")) for n in news)}
    # 标注
    sheets = sorted(d.glob("label_sheet_*.csv")); filled = []
    for s in sheets:
        g = pd.read_csv(s); filled.append(g[["post_id", "stance"]].dropna())
    m["labels"] = {"sheets": len(sheets), "filled": [int(len(f)) for f in filled]}
    if len(filled) >= 2 and len(filled[0]) and len(filled[1]):
        j = filled[0].merge(filled[1], on="post_id", suffixes=("_1", "_2"))
        if len(j): m["labels"]["n_double"] = int(len(j)); m["labels"]["cohen_kappa"] = round(float(kappa(j.stance_1, j.stance_2)), 3)
    return m


def verdicts(m):
    """返回 [(项目, 实际值, 要求, 结论)]，结论为 达标 / 勉强 / 不达标 / 提示。"""
    T = TARGET; out = []
    def grade(v, target, minimum): return "达标" if v >= target else ("勉强" if v >= minimum else "不达标")
    out.append(("时间窗内切题帖数", m["on_topic_in_window"], f"目标 {T['on_topic_in_window']}，最低 {T['min_on_topic_in_window']}",
                grade(m["on_topic_in_window"], T["on_topic_in_window"], T["min_on_topic_in_window"])))
    np_ok = sum(v >= T["rows_per_platform"] for v in m["by_platform"].values())
    out.append((f"切题帖不少于 {T['rows_per_platform']} 条的平台数", np_ok, f"目标 {T['platforms']}，最低 {T['min_platforms']}",
                grade(np_ok, T["platforms"], T["min_platforms"])))
    zh, en = m["by_lang"].get("zh", 0), m["by_lang"].get("en", 0)
    out.append(("语言构成（中文 / 英文）", f"{zh} / {en}", "双语事件要求两种语言各不少于 3000", "达标" if min(zh, en) >= 3000 else "提示"))
    out.append(("建议时间粒度（小时）", m["recommended_bin_h"], f"每格切题帖中位数不少于 {T['per_bin']}",
                "达标" if m["recommended_bin_h"] == 1 else ("勉强" if m["recommended_bin_h"] else "不达标")))
    for k, v in m["authors_both_sides_tool_window"].items():
        out.append((f"两侧活跃作者：{k[:40]}", v, f"目标 {T['both_sides']}，最低 {T['min_both_sides']}", grade(v, T["both_sides"], T["min_both_sides"])))
    out.append(("账号注册时间可用比例", m["account_age_available"], "为 0 时水军扫描只能用重复文本信号", "达标" if m["account_age_available"] > 0.5 else "提示"))
    out.append(("脱敏后残留个人信息的行数", m["residual_pii_rows"], "必须为 0", "达标" if m["residual_pii_rows"] == 0 else "不达标"))
    out.append(("目录里是否还有 raw/ 原始文件", m["raw_dir_present"], "脱敏目录里不应有", "不达标" if m["raw_dir_present"] else "达标"))
    lab = m["labels"]; nlab = min(lab["filled"]) if len(lab["filled"]) >= 2 else 0
    out.append(("双人标注完成条数", nlab, f"目标 {T['labels']}", "达标" if nlab >= T["labels"] else "不达标"))
    if "cohen_kappa" in lab:
        out.append(("标注一致性 Cohen κ", lab["cohen_kappa"], "不低于 0.6", "达标" if lab["cohen_kappa"] >= 0.6 else "不达标"))
    return out
