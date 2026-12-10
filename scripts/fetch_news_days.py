"""按天补抓 GDELT 新闻，可续传；复用 data_pipeline.gdelt 的查询和规范化函数。

  python scripts/fetch_news_days.py gta6_launch wc2026_final spiderman_bnd iphone18_event

每个事件、时间窗内每一天查两次：切题新闻（第一个别名，最多 250 条）和 20 条英文干扰头条。
GDELT 要求每 5 秒最多一个请求，这里每次请求后等 6 秒；遇到 429 停下来，过一阵再运行即可接着抓。
每天存一个文件 data/<事件>/_news_days/<日期>.jsonl，抓完一个事件就合并成 data/<事件>/news.jsonl。
"""
import json, sys, time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests, yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_pipeline.build import parse_ts
from data_pipeline.gdelt import BASE, _norm

S = requests.Session(); S.headers.update({"User-Agent": "osa-research-crawler/0.1"})


def query(q, start, end, n):
    params = {"query": q, "mode": "artlist", "maxrecords": n, "format": "json", "sort": "date",
              "startdatetime": start.strftime("%Y%m%d%H%M%S"), "enddatetime": end.strftime("%Y%m%d%H%M%S")}
    r = S.get(BASE, params=params, timeout=90)
    time.sleep(6)
    if r.status_code == 429 or "limit requests" in r.text[:200]:
        raise SystemExit("GDELT 返回 429（请求太频繁）。过 10 分钟左右再运行同一条命令，会从断点接着抓。")
    r.raise_for_status()
    try:
        return r.json().get("articles", []) or []
    except ValueError:
        return []


def event(ev):
    cfg = yaml.safe_load((ROOT / "events" / f"{ev}.yaml").read_text(encoding="utf-8"))
    aliases = cfg["aliases"]
    d = ROOT / "data" / ev / "_news_days"; d.mkdir(parents=True, exist_ok=True)
    day = datetime.fromtimestamp(parse_ts(cfg["window_start_utc"]), tz=timezone.utc)
    end = datetime.fromtimestamp(parse_ts(cfg["window_end_utc"]), tz=timezone.utc)
    while day < end:
        f = d / f"{day.date()}.jsonl"
        if not f.exists():
            de = day + timedelta(days=1) - timedelta(seconds=1); seen = set()
            on = _norm(query(f'"{aliases[0]}"', day, de, 250), True, seen, aliases=aliases)
            dis = [a for a in query("sourcelang:english", day, de, 20)
                   if not any(x.lower() in (a.get("title") or "").lower() for x in aliases)]
            rows = on + _norm(dis, False, seen, aliases=aliases)
            f.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
            print(f"{ev} {day.date()}: 切题 {len(on)}，干扰 {len(rows) - len(on)}", flush=True)
        day += timedelta(days=1)
    rows, seen = [], set()
    for f in sorted(d.glob("*.jsonl")):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            if r["url"] not in seen:
                seen.add(r["url"]); rows.append(r)
    rows.sort(key=lambda r: r.get("published_utc", 0))
    out = ROOT / "data" / ev / "news.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{ev}: 合并 {len(rows)} 条 -> {out}", flush=True)


if __name__ == "__main__":
    for ev in sys.argv[1:]:
        event(ev)
    print("ALL DONE")
