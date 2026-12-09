"""Build DATA.md outputs from raw Reddit and GDELT records.

Outputs:
  event.yaml, posts.parquet, news.jsonl, gold_sample.csv, summary.json, summary.md
"""
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

from .hashing import hash_author

COLUMNS = [
    "post_id", "platform", "thread_id", "parent_id", "author_hash",
    "created_utc", "text", "lang", "score", "n_replies", "n_reposts",
    "author_first_seen_utc", "author_created_utc", "community", "on_topic",
]


def parse_ts(value):
    if isinstance(value, (int, float)):
        return int(value)
    s = str(value).strip().replace("Z", "+00:00")
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def _strip_prefix(value):
    if not value:
        return None
    s = str(value)
    return s[3:] if s.startswith(("t1_", "t3_")) else s


def _matches(text, aliases):
    low = (text or "").lower()
    return any(a in low for a in aliases)


def _rows(posts, comments, aliases, salt, community_fallback=""):
    aliases = [a.lower() for a in aliases if a]
    post_rows, post_topic = [], {}
    for r in posts:
        pid = str(r["id"])
        text = f"{r.get('title') or ''}\n\n{r.get('selftext') or ''}".strip()
        on_topic = _matches(text, aliases)
        post_topic[pid] = on_topic
        post_rows.append({
            "post_id": pid,
            "platform": "reddit",
            "thread_id": pid,
            "parent_id": None,
            "author_hash": r.get("author_hash") or hash_author(r.get("author"), salt),
            "created_utc": int(r["created_utc"]),
            "text": text,
            "lang": None,
            "score": int(r.get("score") or 0),
            "n_replies": 0,
            "n_reposts": 0,
            "author_first_seen_utc": None,
            "author_created_utc": None,
            "community": r.get("subreddit") or community_fallback,
            "on_topic": on_topic,
        })

    comment_rows = []
    for r in comments:
        thread_id = _strip_prefix(r.get("link_id"))
        text = r.get("body") or ""
        on_topic = post_topic.get(thread_id, False) or _matches(text, aliases)
        comment_rows.append({
            "post_id": str(r["id"]),
            "platform": "reddit",
            "thread_id": thread_id,
            "parent_id": _strip_prefix(r.get("parent_id")),
            "author_hash": r.get("author_hash") or hash_author(r.get("author"), salt),
            "created_utc": int(r["created_utc"]),
            "text": text,
            "lang": None,
            "score": int(r.get("score") or 0),
            "n_replies": 0,
            "n_reposts": 0,
            "author_first_seen_utc": None,
            "author_created_utc": None,
            "community": r.get("subreddit") or community_fallback,
            "on_topic": on_topic,
        })

    reply_counts = Counter(r["thread_id"] for r in comment_rows)
    for r in post_rows:
        r["n_replies"] = reply_counts.get(r["thread_id"], 0)

    rows = post_rows + comment_rows
    first_seen = {}
    for r in rows:
        h = r["author_hash"]
        if h:
            first_seen[h] = min(first_seen.get(h, r["created_utc"]), r["created_utc"])
    for r in rows:
        r["author_first_seen_utc"] = first_seen.get(r["author_hash"])
    return rows


def _gold_sample(df, n=300, seed=7):
    candidates = df[df["parent_id"].isna() & df["on_topic"]].copy()
    if candidates.empty:
        candidates = df[df["parent_id"].isna()].copy()
    if candidates.empty:
        return candidates

    candidates["day"] = pd.to_datetime(
        candidates["created_utc"], unit="s", utc=True
    ).dt.date.astype(str)
    if len(candidates) <= n:
        return candidates

    groups = {day: g for day, g in candidates.groupby("day")}
    total = len(candidates)
    alloc = {day: max(1, int(round(n * len(g) / total))) for day, g in groups.items()}
    while sum(alloc.values()) > n:
        day = max(alloc, key=alloc.get)
        alloc[day] -= 1
    while sum(alloc.values()) < n:
        day = max(
            (d for d in alloc if alloc[d] < len(groups[d])),
            key=lambda d: len(groups[d]) - alloc[d],
            default=None,
        )
        if day is None:
            break
        alloc[day] += 1

    parts = []
    for day, g in groups.items():
        k = min(alloc.get(day, 0), len(g))
        if k:
            stable = int(day.replace("-", "")) if day else 0
            parts.append(g.sample(n=k, random_state=seed + stable % 10000))
    return pd.concat(parts).sort_values("created_utc") if parts else candidates.head(0)


def _summary(df, news, event):
    start = parse_ts(event["window_start_utc"])
    end = parse_ts(event["window_end_utc"])
    window = df[(df["created_utc"] >= start) & (df["created_utc"] < end)]

    hourly = []
    if not window.empty:
        hour = pd.to_datetime(window["created_utc"], unit="s", utc=True).dt.floor("h")
        counts = window.assign(hour=hour).groupby("hour").size()
        hourly = [
            {"hour_utc": k.isoformat(), "n": int(v)}
            for k, v in counts.items()
        ]

    both = {}
    for trig in event.get("candidate_triggers", []):
        t = parse_ts(trig["time_utc"])
        before = set(window.loc[window["created_utc"] < t, "author_hash"].dropna())
        after = set(window.loc[window["created_utc"] >= t, "author_hash"].dropna())
        both[trig.get("description") or trig["time_utc"]] = len(before & after)

    removed = 0.0
    if not window.empty:
        removed = float(window["text"].str.contains(
            r"\[removed\]|\[deleted\]", case=False, regex=True, na=False
        ).mean())

    communities = sorted(df["community"].dropna().unique().tolist()) if not df.empty else []
    return {
        "topic_entity": event.get("topic_entity"),
        "communities": communities or event.get("communities", []),
        "window_start_utc": event["window_start_utc"],
        "window_end_utc": event["window_end_utc"],
        "pre_window_days": int(event.get("pre_window_days", 14)),
        "n_rows": int(len(df)),
        "n_posts": int(df["parent_id"].isna().sum()),
        "n_comments": int(df["parent_id"].notna().sum()),
        "n_on_topic": int(df["on_topic"].sum()),
        "n_authors": int(df["author_hash"].dropna().nunique()),
        "n_news": int(len(news)),
        "n_news_on_topic": int(sum(1 for n in news if n.get("on_topic"))),
        "n_news_off_topic": int(sum(1 for n in news if not n.get("on_topic"))),
        "removed_ratio": round(removed, 4),
        "authors_active_both_sides": both,
        "hourly_volume": hourly,
    }


def _write_summary_md(summary, path):
    lines = [
        "# 采集小结", "",
        f"- 事件：{summary['topic_entity']}",
        f"- 社区：{', '.join(summary['communities'])}",
        f"- 窗口：{summary['window_start_utc']} → {summary['window_end_utc']}",
        f"- 行数：{summary['n_rows']}（帖子 {summary['n_posts']}，评论 {summary['n_comments']}）",
        f"- 切题行：{summary['n_on_topic']}",
        f"- 作者数（哈希后）：{summary['n_authors']}",
        f"- 新闻：{summary['n_news']}（切题 {summary['n_news_on_topic']}，干扰 {summary['n_news_off_topic']}）",
        f"- 删除/移除比例：{summary['removed_ratio']:.2%}",
        "",
        "## 候选转折点两侧都活跃的作者数",
        "",
        "| 触发点 | 作者数 |",
        "|---|---|",
    ]
    for k, v in summary["authors_active_both_sides"].items():
        lines.append(f"| {k} | {v} |")
    lines += ["", "## 每小时发帖量", "", "| 小时 (UTC) | 行数 |", "|---|---|"]
    for row in summary["hourly_volume"]:
        lines.append(f"| {row['hour_utc']} | {row['n']} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_dataset(event, posts, comments, news, out_dir, salt):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    aliases = list(event.get("aliases") or [])
    if event.get("topic_entity"):
        aliases.append(event["topic_entity"])
    community = (event.get("communities") or [""])[0]

    rows = _rows(posts, comments, aliases, salt, community_fallback=community)
    df = pd.DataFrame(rows, columns=COLUMNS)
    if not df.empty:
        df = df.sort_values("created_utc", kind="stable").reset_index(drop=True)
    df.to_parquet(out_dir / "posts.parquet", index=False)

    news_path = out_dir / "news.jsonl"
    if not news and news_path.exists():
        news = [json.loads(line) for line in open(news_path, encoding="utf-8") if line.strip()]
    news = sorted(news, key=lambda r: r.get("published_utc", 0))
    if news or not news_path.exists():
        with open(news_path, "w", encoding="utf-8") as f:
            for r in news:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    sample = _gold_sample(df, n=300)
    if sample.empty:
        sample = pd.DataFrame(columns=["post_id", "day", "community"])
    else:
        sample = sample[["post_id", "day", "community"]].copy()
    sample.to_csv(out_dir / "gold_sample.csv", index=False)

    with open(out_dir / "event.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(event, f, allow_unicode=True, sort_keys=False)

    summary = _summary(df, news, event)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    _write_summary_md(summary, out_dir / "summary.md")
    return summary
