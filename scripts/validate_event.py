"""按 data_pipeline/acceptance.py 的口径验收一个事件目录，并校验字段。

  python scripts/validate_event.py --event-dir data/<事件>_deid

有"不达标"项时退出码为 1。验收结果写到 <目录>/acceptance.json。
"""
import argparse, json, sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_pipeline.acceptance import evaluate, verdicts

COLUMNS = ["post_id", "platform", "thread_id", "parent_id", "author_hash", "created_utc", "text", "lang",
           "score", "n_replies", "n_reposts", "author_first_seen_utc", "author_created_utc", "community", "on_topic"]


def main():
    ap = argparse.ArgumentParser(description="验收事件目录")
    ap.add_argument("--event-dir", required=True)
    a = ap.parse_args()
    d = Path(a.event_dir)
    posts = pd.read_parquet(d / "posts.parquet")
    missing = [c for c in COLUMNS if c not in posts.columns]
    if missing: sys.exit(f"posts.parquet 缺少列: {missing}")
    print(f"字段齐全；重复 post_id：{int(posts.post_id.duplicated().sum())}")
    m = evaluate(d); v = verdicts(m)
    print(f"\n总行数 {m['rows_total']}，时间窗内 {m['rows_in_window']}，其中切题 {m['on_topic_in_window']}")
    print(f"按平台：{m['by_platform']}\n按语言：{m['by_lang']}\n每小时切题帖中位数：{m['median_on_topic_per_hour']}")
    print(f"发帖量超过 1% 的账号：{m['heavy_accounts']}\n")
    print("| 项目 | 实际 | 要求 | 结论 |\n|---|---|---|---|")
    for name, val, req, res in v: print(f"| {name} | {val} | {req} | {res} |")
    m["verdicts"] = [dict(item=n, value=str(x), requirement=r, result=s) for n, x, r, s in v]
    json.dump(m, open(d / "acceptance.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    bad = [n for n, _, _, s in v if s == "不达标"]
    if bad:
        print(f"\n不达标项：{len(bad)} 个"); sys.exit(1)
    print("\n没有不达标项")


if __name__ == "__main__":
    main()
