"""采集一个事件的数据（v0：Reddit/Arctic Shift + GDELT）。

  python scripts/crawl_event.py --event events/deepseek_v41_flash.yaml \
      --out data/deepseek_v41_flash

先小规模验证：
  python scripts/crawl_event.py --event events/deepseek_v41_flash.yaml \
      --out data/deepseek_v41_flash_smoke --max-records 200 --skip-news

输出：event.yaml, posts.parquet, news.jsonl, gold_sample.csv,
      summary.json, summary.md, raw/
"""
import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_pipeline.arctic import fetch_event, load_raw
from data_pipeline.build import build_dataset, parse_ts
from data_pipeline.gdelt import fetch_news
from data_pipeline.hashing import get_salt


def main():
    ap = argparse.ArgumentParser(description="采集一个事件的数据（Reddit + GDELT）")
    ap.add_argument("--event", required=True, help="事件配置 YAML")
    ap.add_argument("--out", default=None, help="输出目录，默认 data/<事件文件名>")
    ap.add_argument("--max-records", type=int, default=None,
                    help="每个社区、每类（帖子/评论）的抓取上限，用于 smoke test")
    ap.add_argument("--sleep", type=float, default=2.0, help="Arctic Shift 请求间隔秒数")
    ap.add_argument("--distractors-per-day", type=int, default=0,
                    help="每天额外抓多少条无关新闻；正式采集按 DATA.md 用 20")
    ap.add_argument("--pre-window-days", type=int, default=None,
                    help="覆盖 event.yaml 的 pre_window_days；smoke test 可设 0")
    ap.add_argument("--window-start", default=None, help="覆盖 window_start_utc")
    ap.add_argument("--window-end", default=None, help="覆盖 window_end_utc")
    ap.add_argument("--skip-reddit", action="store_true")
    ap.add_argument("--skip-comments", action="store_true",
                    help="只采帖子；评论接口在当前负载下容易超时，可之后单独跑")
    ap.add_argument("--reuse-raw", action="store_true",
                    help="复用 raw/ 下已抓取并脱敏的 JSONL，不重新请求 Arctic Shift")
    ap.add_argument("--skip-news", action="store_true")
    args = ap.parse_args()

    event_path = Path(args.event)
    event = yaml.safe_load(event_path.read_text(encoding="utf-8"))
    if args.window_start:
        event["window_start_utc"] = args.window_start
    if args.window_end:
        event["window_end_utc"] = args.window_end
    pre_days = args.pre_window_days if args.pre_window_days is not None else int(event.get("pre_window_days", 14))
    event["pre_window_days"] = pre_days
    start = parse_ts(event["window_start_utc"])
    end = parse_ts(event["window_end_utc"])
    pre_start = start - pre_days * 86400

    out = Path(args.out or f"data/{event_path.stem}")
    out.mkdir(parents=True, exist_ok=True)

    print(f"event: {event.get('topic_entity')} ({event_path})")
    print(f"out:   {out}")
    print(f"window: {event['window_start_utc']} -> {event['window_end_utc']}")
    print(f"pre-window: {pre_days} days")
    print(f"communities: {event.get('communities')}")

    salt = get_salt("data")
    posts, comments = [], []
    kinds = ("posts",) if args.skip_comments else ("posts", "comments")
    if args.reuse_raw:
        raw = load_raw(out / "raw", kinds=kinds)
        posts, comments = raw["posts"], raw["comments"]
        print(f"  reused raw: posts={len(posts)} comments={len(comments)}")
    elif not args.skip_reddit:
        raw = fetch_event(
            event.get("communities") or [],
            pre_start,
            end,
            out / "raw",
            sleep=args.sleep,
            max_records=args.max_records,
            kinds=kinds,
            salt=salt,
        )
        posts, comments = raw["posts"], raw["comments"]

    news = []
    if not args.skip_news:
        try:
            news = fetch_news(
                event.get("aliases") or [event.get("topic_entity")],
                start,
                end,
                out,
                sleep=max(args.sleep, 1.0),
                distractors_per_day=args.distractors_per_day,
            )
        except Exception as e:
            print(f"  news failed, continue without news: {e!r}")

    summary = build_dataset(event, posts, comments, news, out, salt)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"\n完成：{out / 'summary.md'}")


if __name__ == "__main__":
    main()
