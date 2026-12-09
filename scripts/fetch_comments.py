"""按帖子逐个拉评论树，补充 raw/ 下的评论数据。

  python scripts/fetch_comments.py --event-dir data/deepseek_v41_flash_pilot \
      --only-on-topic --sleep 2

拉完后重建：
  python scripts/crawl_event.py --event events/deepseek_v41_flash.yaml \
      --out data/deepseek_v41_flash_pilot --window-start 2026-10-17T00:00:00Z \
      --window-end 2026-10-22T00:00:00Z --pre-window-days 0 \
      --reuse-raw --skip-reddit --skip-comments --skip-news
"""
import argparse
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_pipeline.arctic import fetch_comment_trees
from data_pipeline.hashing import get_salt


def main():
    ap = argparse.ArgumentParser(description="按帖子拉取评论树")
    ap.add_argument("--event-dir", required=True)
    ap.add_argument("--only-on-topic", action="store_true")
    ap.add_argument("--limit", type=int, default=1000, help="每帖最多评论数")
    ap.add_argument("--sleep", type=float, default=2.0)
    args = ap.parse_args()

    d = Path(args.event_dir)
    posts = pd.read_parquet(d / "posts.parquet")
    posts = posts[posts["parent_id"].isna()]
    if args.only_on_topic:
        posts = posts[posts["on_topic"]]
    ids = posts["post_id"].astype(str).tolist()
    print(f"fetching comments for {len(ids)} posts")
    salt = get_salt("data")
    fetch_comment_trees(ids, d / "raw", sleep=args.sleep, salt=salt, limit=args.limit)


if __name__ == "__main__":
    main()
