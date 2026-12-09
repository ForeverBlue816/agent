"""Minimal Arctic Shift client for public Reddit posts and comments.

API docs: https://github.com/ArthurHeitmann/arctic_shift/tree/master/api
This client deliberately keeps requests small and polite: bounded page sizes,
short time chunks, a fixed delay, and 429/422 timeout handling.
"""
import json
import time
from pathlib import Path

import requests

from .hashing import hash_author

BASE = "https://arctic-shift.photon-reddit.com"
POST_FIELDS = "id,created_utc,title,author,score,subreddit,selftext"
COMMENT_FIELDS = "id,created_utc,body,author,score,subreddit,link_id,parent_id"


class ArcticError(RuntimeError):
    pass


class ArcticTimeout(ArcticError):
    pass


def _get(session, path, params, retries=6, timeout=90):
    for attempt in range(retries):
        try:
            r = session.get(BASE + path, params=params, timeout=timeout)
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
            continue

        if r.status_code == 429:
            try:
                wait = float(r.headers.get("X-RateLimit-Reset", "30"))
            except (TypeError, ValueError):
                wait = 30
            time.sleep(min(max(wait, 5), 300))
            continue
        if r.status_code == 422 and "Timeout" in r.text:
            # The maintainers describe 422 as transient overload: retry the
            # exact same query with backoff before changing its shape.
            if attempt < retries - 1:
                time.sleep(min(5 * 2 ** attempt, 60))
                continue
            raise ArcticTimeout(r.text[:300])
        if r.status_code >= 500:
            if attempt == retries - 1:
                r.raise_for_status()
            time.sleep(2 ** attempt)
            continue
        if r.status_code != 200:
            raise ArcticError(f"{r.status_code} {r.url}: {r.text[:500]}")
        return r.json()
    raise ArcticError("Arctic Shift retries exhausted")


def _fetch_range(session, path, fields, subreddit, start, end, limit, sleep, seen):
    rows = []
    cursor = int(start)
    while cursor < end:
        params = {
            "subreddit": subreddit,
            "after": cursor,
            "before": int(end),
            "sort": "asc",
            "limit": limit,
            "fields": fields,
        }
        data = _get(session, path, params).get("data") or []
        new = [r for r in data if r.get("id") not in seen]
        for r in new:
            seen.add(r["id"])
            rows.append(r)
        if len(data) < limit:
            break
        last = max(int(r["created_utc"]) for r in new) if new else cursor
        cursor = last + 1 if last <= cursor else last
        if new:
            time.sleep(sleep)
    return rows


def fetch_stream(session, kind, subreddit, after, before, sleep=2.0, max_records=None):
    """Fetch one community's posts or comments in ascending time order.

    The API sometimes returns 422 "Timeout" for long range queries, so posts
    are split into 3-day chunks and comments into 6-hour chunks. On a timeout
    we halve the chunk (down to 1 hour) and then the page size (down to 25).
    """
    if kind not in ("posts", "comments"):
        raise ValueError(kind)
    path = "/api/posts/search" if kind == "posts" else "/api/comments/search"
    fields = POST_FIELDS if kind == "posts" else COMMENT_FIELDS

    chunk = 6 * 3600
    limit = 25
    cursor = int(after)
    rows, seen = [], set()

    while cursor < int(before):
        chunk_end = min(cursor + chunk, int(before))
        try:
            part = _fetch_range(
                session, path, fields, subreddit,
                cursor, chunk_end, limit, sleep, seen,
            )
        except ArcticTimeout:
            # The API asks clients to slow down on timeout; back off before retrying.
            # Keep the same query first: most 422s are server load, not range size.
            time.sleep(180)
            if chunk > 3600:
                chunk //= 2
                print(f"    timeout; retry r/{subreddit} {kind} with {chunk // 3600}h chunks")
                continue
            if limit > 25:
                limit //= 2
                print(f"    timeout; retry r/{subreddit} {kind} with limit={limit}")
                continue
            raise
        rows.extend(part)
        if max_records and len(rows) >= max_records:
            return rows[:max_records]
        cursor = chunk_end
        time.sleep(sleep)
    return rows


def fetch_comment_trees(post_ids, raw_dir, sleep=2.0, salt=None, limit=1000):
    """Fetch comments per post via /api/comments/tree.

    The subreddit-wide comments/search endpoint is expensive and often times
    out; the per-post tree endpoint is much more reliable for a pilot.
    """
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({
        "User-Agent": "osa-research-crawler/0.1 (public Reddit research; polite)"
    })

    rows = []
    total = len(post_ids)
    for i, pid in enumerate(post_ids, 1):
        data = _get(session, "/api/comments/tree",
                    {"link_id": f"t3_{pid}", "limit": limit}).get("data") or []
        for node in data:
            if node.get("kind") != "t1":
                continue
            d = node.get("data") or {}
            if not d.get("id"):
                continue
            rows.append({
                "id": d.get("id"),
                "created_utc": int(d["created_utc"]),
                "body": d.get("body") or "",
                "author": d.get("author"),
                "score": int(d.get("score") or 0),
                "subreddit": d.get("subreddit") or "",
                "link_id": d.get("link_id") or f"t3_{pid}",
                "parent_id": d.get("parent_id"),
            })
        if i % 20 == 0 or i == total:
            print(f"    comment trees {i}/{total}, rows={len(rows)}")
        time.sleep(sleep)

    path = raw_dir / "reddit_comments_tree.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            raw_row = {k: v for k, v in r.items() if k != "author"}
            raw_row["author_hash"] = hash_author(r.get("author"), salt)
            f.write(json.dumps(raw_row, ensure_ascii=False) + "\n")
    print(f"  comments tree: {len(rows)} rows -> {path}")
    return rows


def load_raw(raw_dir, kinds=("posts", "comments")):
    """Load already-sanitized raw JSONL back into memory for rebuilding."""
    raw_dir = Path(raw_dir)
    out = {"posts": [], "comments": []}
    for kind in kinds:
        for path in sorted(raw_dir.glob(f"reddit_{kind}_*.jsonl")):
            for line in open(path, encoding="utf-8"):
                if line.strip():
                    out[kind].append(json.loads(line))
    return out


def fetch_event(subreddits, after, before, raw_dir, sleep=2.0, max_records=None,
                kinds=("posts", "comments"), salt=None):
    """Fetch posts and comments for every community; write raw JSONL.

    Raw files keep the fields needed for rebuilding, but the display author is
    replaced by the salted hash. The unhashed author is only kept in memory for
    author_first_seen_utc and is never written to disk.
    """
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({
        "User-Agent": "osa-research-crawler/0.1 (public Reddit research; polite)"
    })

    out = {"posts": [], "comments": []}
    for sub in subreddits:
        for kind in kinds:
            rows = fetch_stream(
                session, kind, sub, after, before,
                sleep=sleep, max_records=max_records,
            )
            out[kind].extend(rows)
            path = raw_dir / f"reddit_{kind}_{sub}.jsonl"
            with open(path, "w", encoding="utf-8") as f:
                for r in rows:
                    raw_row = {k: v for k, v in r.items() if k != "author"}
                    raw_row["author_hash"] = hash_author(r.get("author"), salt)
                    f.write(json.dumps(raw_row, ensure_ascii=False) + "\n")
            print(f"  {kind} r/{sub}: {len(rows)} rows -> {path}")
    return out
