"""一次跑完若干事件的 Reddit 链路（DATA.md 第 5 节 2-7 步，不含要花钱的立场标注），可中断、可续跑。

  python scripts/run_events.py wc2026_final spiderman_bnd iphone18_event

每个事件：各社区并行抓帖子 → 建 posts.parquet → 12 个分片并行拉时间窗内切题帖的评论树
→ 重建 → 脱敏 → 验收。标注表另外生成（要先剔除动图和机器人帖）。日志在 logs/run_events.log。中途关掉窗口，再运行同一条命令会接着做。
"""
import subprocess, sys, time, yaml
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
LOG = ROOT / "logs" / "run_events.log"; LOG.parent.mkdir(exist_ok=True)


def log(msg):
    line = f"{time.strftime('%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f: f.write(line + "\n")


def run(args, budget=None):
    cmd = [PY, "-u"] + args
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    tail = (p.stdout + p.stderr).strip().splitlines()[-3:]
    return p.returncode, tail


def until_done(name, argsets):
    """并行跑多个 crawl_chunked 进程，直到全部打印 DONE。"""
    left = list(argsets)
    while left:
        procs = [(a, subprocess.Popen([PY, "-u", "scripts/crawl_chunked.py"] + a, cwd=ROOT, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")) for a in left]
        left = []
        for a, p in procs:
            out = p.communicate()[0].strip().splitlines()
            if not out or out[-1].strip() != "DONE":
                left.append(a)
            log(f"  {name} {' '.join(a[a.index('--sub') + 1:a.index('--sub') + 2]) if '--sub' in a else a[-6:]}: {out[-1] if out else '?'}")
        if left:
            time.sleep(5)


def event(ev):
    cfg = yaml.safe_load((ROOT / "events" / f"{ev}.yaml").read_text(encoding="utf-8"))
    out = f"data/{ev}"
    log(f"== {ev}: posts")
    until_done(ev, [["posts", "--event", f"events/{ev}.yaml", "--out", out, "--sub", s, "--budget", "1800"]
                    for s in cfg["communities"]])
    log(f"== {ev}: build posts.parquet")
    log(f"  {run(['scripts/crawl_event.py', '--event', f'events/{ev}.yaml', '--out', out, '--reuse-raw', '--skip-reddit', '--skip-comments', '--skip-news'])}")
    log(f"== {ev}: comment trees")
    until_done(ev, [["comments", "--out", out, "--shard", str(i), "--shards", "12", "--sleep", "0.5", "--budget", "1800"]
                    for i in range(12)])
    for step, args in [("rebuild", ["scripts/crawl_event.py", "--event", f"events/{ev}.yaml", "--out", out, "--reuse-raw", "--skip-reddit", "--skip-news"]),
                       ("deidentify", ["scripts/deidentify_event.py", "--event-dir", out, "--out", f"{out}_deid"]),
                       ("validate", ["scripts/validate_event.py", "--event-dir", f"{out}_deid"])]:
        rc, tail = run(args)
        log(f"== {ev}: {step} exit={rc} | " + " / ".join(tail))


if __name__ == "__main__":
    for ev in sys.argv[1:]:
        event(ev)
    log("ALL DONE")
