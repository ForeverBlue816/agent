"""GDELT DOC 2.0 news collection for event news.jsonl."""
import hashlib
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

BASE = "https://api.gdeltproject.org/api/v2/doc/doc"


def _parse_seendate(value):
    try:
        return int(datetime.strptime(value, "%Y%m%dT%H%M%SZ")
                   .replace(tzinfo=timezone.utc).timestamp())
    except (TypeError, ValueError):
        return None


def _query(session, query, start_dt, end_dt, maxrecords=250, retries=6):
    params = {
        "query": query,
        "mode": "artlist",
        "maxrecords": int(maxrecords),
        "format": "json",
        "startdatetime": start_dt.strftime("%Y%m%d%H%M%S"),
        "enddatetime": end_dt.strftime("%Y%m%d%H%M%S"),
        "sort": "date",
    }
    for attempt in range(retries):
        try:
            r = session.get(BASE, params=params, timeout=90)
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 429:
            try:
                wait = float(r.headers.get("Retry-After", "30"))
            except (TypeError, ValueError):
                wait = 30
            if attempt == retries - 1:
                r.raise_for_status()
            time.sleep(min(max(wait, 30), 300))
            continue
        if r.status_code >= 500:
            if attempt == retries - 1:
                r.raise_for_status()
            time.sleep(2 ** attempt)
            continue
        if r.status_code != 200:
            raise RuntimeError(f"GDELT {r.status_code}: {r.text[:300]}")
        if not r.text.strip():
            return []
        try:
            return r.json().get("articles", []) or []
        except ValueError:
            return []
    return []


def _norm(articles, on_topic, seen, aliases=None):
    out = []
    aliases = [a.lower() for a in (aliases or [])]
    for a in articles:
        url = (a.get("url") or "").strip()
        title = (a.get("title") or "").strip()
        if not url or not title or url in seen:
            continue
        ts = _parse_seendate(a.get("seendate"))
        if ts is None:
            continue
        is_topic = bool(on_topic)
        if is_topic and aliases:
            is_topic = any(x in title.lower() for x in aliases)
        seen.add(url)
        out.append({
            "news_id": "N" + hashlib.sha1(url.encode("utf-8")).hexdigest()[:12],
            "published_utc": ts,
            "title": title,
            "source": a.get("domain") or "",
            "url": url,
            "on_topic": is_topic,
        })
    return out


def fetch_news(aliases, start, end, out_dir, sleep=1.0,
               maxrecords=250, distractors_per_day=0):
    """Fetch on-topic news for the whole window, plus optional distractors.

    One range query is much friendlier to GDELT's rate limiter than one query
    per day. If a request fails, whatever was collected is still written.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": "osa-research-crawler/0.1"})

    query = f'"{aliases[0]}"'
    start_dt = datetime.fromtimestamp(int(start), tz=timezone.utc)
    end_dt = datetime.fromtimestamp(int(end), tz=timezone.utc)
    seen = set()
    rows = []

    try:
        arts = _query(session, query, start_dt, end_dt, maxrecords=maxrecords)
        rows.extend(_norm(arts, True, seen, aliases=aliases))
        print(f"  news on-topic: {len(arts)} raw -> {len(rows)} kept")
    except Exception as e:
        print(f"  news on-topic failed: {e!r}")

    if distractors_per_day:
        day = start_dt.replace(hour=0, minute=0, second=0, microsecond=0)
        while day < end_dt:
            day_end = min(day + timedelta(days=1) - timedelta(seconds=1), end_dt)
            try:
                darts = _query(session, "sourcelang:english", day, day_end,
                               maxrecords=distractors_per_day)
                lowered = [a.lower() for a in aliases]
                darts = [a for a in darts
                         if not any(x in (a.get("title") or "").lower() for x in lowered)]
                rows.extend(_norm(darts, False, seen, aliases=aliases))
                print(f"  news distractors {day.date()}: {len(darts)} raw")
            except Exception as e:
                print(f"  news distractors {day.date()} failed: {e!r}")
            time.sleep(max(sleep, 30))
            day += timedelta(days=1)

    rows.sort(key=lambda r: r["published_utc"])
    path = out_dir / "news.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  news: {len(rows)} rows -> {path}")
    return rows
