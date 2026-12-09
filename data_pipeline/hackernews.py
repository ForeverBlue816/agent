"""Hacker News 适配器（Algolia 搜索接口，免费、无需 key）。

这是"平台适配器"的参考实现：任何新平台只要产出同样字段的行，就能进入后面的脱敏、验收和实验流程。
本文件没有在本仓库的开发环境里实测过（开发环境不能访问外网），第一次使用请先用很短的时间范围试跑。

接口：https://hn.algolia.com/api/v1/search_by_date
  tags=(story,comment)  query=<关键词>  numericFilters=created_at_i>=A,created_at_i<B  hitsPerPage=1000
单次查询最多返回 1000 条，所以命中数超过 1000 时把时间范围对半切开再查。
"""
import time

import requests

from .hashing import hash_author

API = "https://hn.algolia.com/api/v1/search_by_date"


def _query(session, q, a, b, sleep):
    r = session.get(API, params={"query": q, "tags": "(story,comment)", "hitsPerPage": 1000,
                                 "numericFilters": f"created_at_i>={int(a)},created_at_i<{int(b)}"}, timeout=60)
    r.raise_for_status(); time.sleep(sleep)
    return r.json()


def _range(session, q, a, b, sleep, out):
    data = _query(session, q, a, b, sleep)
    if data.get("nbHits", 0) > 1000 and b - a > 3600:
        mid = (a + b) // 2
        _range(session, q, a, mid, sleep, out); _range(session, q, mid, b, sleep, out)
    else:
        for h in data.get("hits", []): out[h["objectID"]] = h


def fetch_rows(queries, start_utc, end_utc, salt, sleep=1.0):
    """返回统一字段的行（与 posts.parquet 的列一致，on_topic 和 author_first_seen_utc 由后续步骤填）。"""
    session = requests.Session(); hits = {}
    for q in queries: _range(session, q, int(start_utc), int(end_utc), sleep, hits)
    rows = []
    for h in hits.values():
        is_comment = "comment" in (h.get("_tags") or [])
        text = h.get("comment_text") if is_comment else f"{h.get('title') or ''}\n\n{h.get('story_text') or ''}".strip()
        rows.append({
            "post_id": f"hn_{h['objectID']}", "platform": "hackernews",
            "thread_id": f"hn_{h.get('story_id') or h['objectID']}",
            "parent_id": f"hn_{h['parent_id']}" if is_comment and h.get("parent_id") else None,
            "author_hash": hash_author(h.get("author"), salt), "created_utc": int(h["created_at_i"]),
            "text": text or "", "lang": None, "score": int(h.get("points") or 0),
            "n_replies": int(h.get("num_comments") or 0), "n_reposts": 0,
            "author_first_seen_utc": None, "author_created_utc": None, "community": "hackernews", "on_topic": None,
        })
    return rows
