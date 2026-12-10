"""可续传的分段抓取：给"单次命令有时长上限"的运行环境用。不替换原流程。

输出与 crawl_event.py / fetch_comments.py 写的 raw/ 文件格式相同（作者只存加盐哈希），
抓完后照常用 crawl_event.py --reuse-raw --skip-reddit 重建 posts.parquet。

  # 1) 帖子：反复运行，直到打印 DONE
  python scripts/crawl_chunked.py posts --event events/gta6_launch.yaml --out data/gta6_launch --budget 150
  # 2) 用帖子先建一次 posts.parquet（得到切题帖列表）
  python scripts/crawl_event.py --event events/gta6_launch.yaml --out data/gta6_launch --reuse-raw --skip-reddit --skip-comments --skip-news
  # 3) 切题帖逐帖拉评论树：反复运行，直到打印 DONE
  python scripts/crawl_chunked.py comments --out data/gta6_launch --budget 150

每次最多运行 --budget 秒。进度在 <out>/raw/_progress.json；一个时间块没抓完整就不记进度，下次重抓，
已写入的行按 id 去重，所以中断不会丢数据也不会重复。
"""
import argparse, json, sys, time
from pathlib import Path

import pandas as pd
import requests
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_pipeline.arctic import BASE, POST_FIELDS, ArcticError
from data_pipeline.build import parse_ts
from data_pipeline.hashing import get_salt, hash_author

STATS = []
UA = {"User-Agent": "osa-research-crawler/0.1 (public Reddit research; polite)"}


class Overload(Exception):
    pass


def get(session, path, params, deadline, tries=2):
    """一次请求。服务器过载（422/429/5xx）重试 tries 次后抛 Overload，由调用方缩小查询；
    剩余时间不够就返回 None（本轮停在这里，下次接着来）。"""
    for attempt in range(tries):
        if time.time() > deadline - 45:
            return None
        t = time.time()
        try:
            r = session.get(BASE + path, params=params, timeout=40)
        except requests.RequestException:
            STATS.append(("err", time.time() - t)); time.sleep(3); continue
        STATS.append((r.status_code, time.time() - t))
        if r.status_code == 200:
            return r.json()
        if r.status_code == 429 or r.status_code >= 500 or (r.status_code == 422 and "Timeout" in r.text):
            time.sleep(4 * (attempt + 1)); continue
        raise ArcticError(f"{r.status_code} {r.url}: {r.text[:300]}")
    raise Overload()


def load_progress(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def save_progress(p, prog):
    tmp = p.with_suffix(".tmp"); tmp.write_text(json.dumps(prog), encoding="utf-8"); tmp.replace(p)


def existing_ids(path):
    if not path.exists():
        return set()
    return {json.loads(l)["id"] for l in open(path, encoding="utf-8") if l.strip()}


def append(path, rows, salt, seen):
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            if r["id"] in seen:
                continue
            seen.add(r["id"])
            raw = {k: v for k, v in r.items() if k != "author"}
            raw["author_hash"] = r.get("author_hash") or hash_author(r.get("author"), salt)
            f.write(json.dumps(raw, ensure_ascii=False) + "\n")


def crawl_posts(a, deadline):
    event = yaml.safe_load(Path(a.event).read_text(encoding="utf-8"))
    raw = Path(a.out) / "raw"; raw.mkdir(parents=True, exist_ok=True)
    pre = a.pre_window_days if a.pre_window_days is not None else int(event.get("pre_window_days", 14))
    start = parse_ts(event["window_start_utc"]) - pre * 86400
    end = parse_ts(event["window_end_utc"])
    salt = get_salt("data")
    s = requests.Session(); s.headers.update(UA)
    subs = [a.sub] if a.sub else (event.get("communities") or [])
    for sub in subs:
        key = f"posts:{sub}"
        pp = raw / f"_progress_posts_{sub}.json"; prog = load_progress(pp)
        cur = int(prog.get(key, start))
        path = raw / f"reddit_posts_{sub}.jsonl"; seen = existing_ids(path)
        chunk_h, limit = a.chunk_h, a.limit
        while cur < end:
            chunk_end = min(cur + chunk_h * 3600, end)
            rows, c, state = [], cur, "ok"
            try:
                while True:                               # 一个时间块内翻页
                    d = get(s, "/api/posts/search", {"subreddit": sub, "after": c, "before": chunk_end, "sort": "asc",
                                                     "limit": limit, "fields": POST_FIELDS}, deadline)
                    if d is None:
                        state = "time"; break
                    data = d.get("data") or []
                    rows += data
                    if len(data) < limit:
                        break
                    last = max(int(x["created_utc"]) for x in data)
                    c = last + 1 if last <= c else last
                    append(path, rows, salt, seen); rows = []      # 每页落盘并记进度，过载时不丢已翻的页
                    prog[key] = c; save_progress(pp, prog); cur = c
                    time.sleep(a.sleep)
            except Overload:
                state = "overload"
            if state == "time":
                print(f"paused at r/{sub} {pd.Timestamp(cur, unit='s')} ({len(seen)} posts so far)")
                return False
            if state == "overload":                       # 过载：先缩时间块，再缩页大小
                if chunk_h > 1: chunk_h = max(1, chunk_h // 4)
                elif limit > 25: limit //= 2
                else: time.sleep(20)
                continue
            append(path, rows, salt, seen)
            cur = chunk_end; prog[key] = cur; save_progress(pp, prog)
            if len(rows) < limit // 2 and chunk_h < a.chunk_h: chunk_h = min(a.chunk_h, chunk_h * 2)   # 恢复
            time.sleep(a.sleep)
        print(f"r/{sub}: done, {len(seen)} posts")
    return True


def crawl_comments(a, deadline):
    out = Path(a.out); raw = out / "raw"
    posts = pd.read_parquet(out / "posts.parquet")
    posts = posts[posts["parent_id"].isna() & posts["on_topic"].astype(bool)]
    if not a.all_time:                                    # DATA.md：时间窗内的切题帖
        ev = yaml.safe_load((out / "event.yaml").read_text(encoding="utf-8"))
        ws, we = parse_ts(ev["window_start_utc"]), parse_ts(ev["window_end_utc"])
        posts = posts[(posts.created_utc >= ws) & (posts.created_utc < we)]
    ids = posts.sort_values("created_utc")["post_id"].astype(str).tolist()
    ids = [p for i, p in enumerate(ids) if i % a.shards == a.shard]
    salt = get_salt("data")
    pp = raw / f"_progress_comments_{a.shard}of{a.shards}.json"; prog = load_progress(pp)
    done = set(prog.get("comments_done", []))
    others = set()                                        # 换分片数时，别的分片文件里已拉过的帖子不再拉
    for q in raw.glob("_progress_comments_*.json"):
        if q != pp: others |= set(load_progress(q).get("comments_done", []))
    path = raw / f"reddit_comments_tree_{a.shard}of{a.shards}.jsonl"; seen = existing_ids(path)
    s = requests.Session(); s.headers.update(UA)
    todo = [p for p in ids if p not in done and p not in others]
    ids = [p for p in ids if p not in others]
    n0 = len(done)
    for pid in todo:
        try:
            d = get(s, "/api/comments/tree", {"link_id": f"t3_{pid}", "limit": a.tree_limit}, deadline, tries=3)
        except Overload:                                  # 这一帖下次再试；连续 3 轮失败就记为失败并跳过
            fails = prog.setdefault("comments_failed", {}); fails[pid] = fails.get(pid, 0) + 1
            if fails[pid] >= 3: done.add(pid)
            save_progress(pp, {**prog, "comments_done": sorted(done)}); continue
        if d is None:
            break
        rows = []
        for node in d.get("data") or []:
            if node.get("kind") != "t1":
                continue
            x = node.get("data") or {}
            if not x.get("id"):
                continue
            rows.append({"id": x["id"], "created_utc": int(x["created_utc"]), "body": x.get("body") or "",
                         "author": x.get("author"), "score": int(x.get("score") or 0),
                         "subreddit": x.get("subreddit") or "", "link_id": x.get("link_id") or f"t3_{pid}",
                         "parent_id": x.get("parent_id")})
        append(path, rows, salt, seen)
        done.add(pid)
        if len(done) % 10 == 0:
            prog["comments_done"] = sorted(done); save_progress(pp, prog)
        time.sleep(a.sleep)
    prog["comments_done"] = sorted(done); save_progress(pp, prog)
    print(f"comment trees: {len(done)}/{len(ids)} posts (+{len(done) - n0} this run), {len(seen)} comment rows")
    return len(done) >= len(ids)


def main():
    ap = argparse.ArgumentParser(description="可续传的分段抓取")
    ap.add_argument("what", choices=["posts", "comments"])
    ap.add_argument("--event")
    ap.add_argument("--sub", default=None, help="只抓这一个社区（可开多个进程并行）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget", type=float, default=150, help="本次最多运行秒数")
    ap.add_argument("--pre-window-days", type=int, default=None)
    ap.add_argument("--chunk-h", type=int, default=24, help="帖子按多少小时一块抓")
    ap.add_argument("--limit", type=int, default=100, help="每页条数")
    ap.add_argument("--tree-limit", type=int, default=1000, help="每帖最多评论数")
    ap.add_argument("--shard", type=int, default=0, help="评论树分片编号（并行用）")
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--all-time", action="store_true", help="连前置历史期的切题帖也拉评论")
    ap.add_argument("--sleep", type=float, default=1.0)
    a = ap.parse_args()
    deadline = time.time() + a.budget
    finished = crawl_posts(a, deadline) if a.what == "posts" else crawl_comments(a, deadline)
    if STATS:
        import collections
        c = collections.Counter(x[0] for x in STATS)
        print(f"requests: {dict(c)}, mean {sum(x[1] for x in STATS) / len(STATS):.1f}s")
    print("DONE" if finished else "NOT DONE - run again")


if __name__ == "__main__":
    main()
