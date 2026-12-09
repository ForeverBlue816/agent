"""从脱敏目录生成空白人工标注表（每个标注者一份）。

  python scripts/make_label_sheet.py --event-dir data/<事件>_deid --annotators 2

如果目录里没有 gold_sample.csv，就在时间窗内的切题帖里按（天、平台、语言）分层抽 300 条并写出 gold_sample.csv。
输出 label_sheet_1.csv / label_sheet_2.csv，stance 列留空，按 DATA.md 填 -1 / 0 / +1。
标注表里的正文来自脱敏目录，所以标注者看不到用户名和链接全文。
"""
import argparse
from pathlib import Path

import pandas as pd


def sample_gold(d, n=300, seed=7):
    import yaml
    event = yaml.safe_load((d / "event.yaml").read_text(encoding="utf-8"))
    posts = pd.read_parquet(d / "posts.parquet")
    ts = lambda v: pd.Timestamp(v).timestamp() if pd.Timestamp(v).tzinfo else pd.Timestamp(v, tz="UTC").timestamp()
    ws, we = ts(event["window_start_utc"]), ts(event["window_end_utc"])
    c = posts[posts.on_topic.astype(bool) & (posts.created_utc >= ws) & (posts.created_utc < we) & (posts.text.fillna("").str.len() >= 20)].copy()
    c["day"] = pd.to_datetime(c.created_utc, unit="s", utc=True).dt.strftime("%Y-%m-%d")
    c["lang"] = c["lang"].fillna("unknown")
    frac = min(1.0, n / max(1, len(c)))
    parts = [g.sample(n=max(1, round(len(g) * frac)), random_state=seed) for _, g in c.groupby(["day", "platform", "lang"])]
    out = pd.concat(parts)
    if len(out) > n: out = out.sample(n=n, random_state=seed)
    return out.sort_values("created_utc")[["post_id", "day", "platform", "lang", "community"]]


def main():
    ap = argparse.ArgumentParser(description="生成人工立场标注表")
    ap.add_argument("--event-dir", required=True)
    ap.add_argument("--annotators", type=int, default=2)
    ap.add_argument("--n", type=int, default=300)
    args = ap.parse_args()

    d = Path(args.event_dir)
    if (d / "raw").exists():
        raise SystemExit("这是原始采集目录。请在脱敏目录上生成标注表。")
    posts = pd.read_parquet(d / "posts.parquet")
    gp = d / "gold_sample.csv"
    if not gp.exists():
        sample_gold(d, args.n).to_csv(gp, index=False, encoding="utf-8-sig"); print(f"已抽样：{gp}")
    gold = pd.read_csv(gp)
    df = gold[["post_id"] + [c for c in ("day", "platform", "lang") if c in gold.columns]].merge(
        posts[["post_id", "created_utc", "community", "text"]], on="post_id", how="left")
    df["stance"] = ""
    df["notes"] = ""
    for i in range(1, args.annotators + 1):
        path = d / f"label_sheet_{i}.csv"
        df.to_csv(path, index=False, encoding="utf-8-sig")
        print(path)


if __name__ == "__main__":
    main()
