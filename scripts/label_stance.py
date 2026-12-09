"""给脱敏后的切题帖标注立场，输出 <事件目录>/stance.parquet（post_id, stance, backend）。

  # 正式：用大模型标注（OpenAI 兼容接口，可断点续跑）
  python scripts/label_stance.py --event-dir data/<事件>_deid --provider deepseek --model deepseek-flash

  # 仅用于测试管线：词表打分，不能用于任何结果
  python scripts/label_stance.py --event-dir data/<事件>_deid --backend lexicon

立场是对 event.yaml 里 topic_entity 的态度：-1 反对/负面，0 中立或无关，+1 支持/正面。
只有脱敏后的目录可以送进大模型接口：脚本会拒绝带 raw/ 或仍有个人信息残留的目录。
大模型后端没有对着真实接口测过。
"""
import argparse, json, os, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_pipeline.deidentify import residual_pii
from osa.env import load_env_file
from osa.providers import PROVIDERS

POS = set("good great love excellent amazing impressive better best fast cheap useful support win improve reliable awesome solid "
          "好 强 赞 支持 喜欢 优秀 厉害 靠谱 便宜 进步 满意 惊艳 值得".split())
NEG = set("bad worse worst hate terrible awful slow expensive useless ban scam broken fail risk censor censorship garbage disappointing "
          "差 烂 垃圾 反对 讨厌 失望 坑 贵 骗 封 糟 翻车 抵制".split())

PROMPT = """You label the stance of social-media posts toward a target.
Target: {entity}
For each post output -1 (against / negative toward the target), 0 (neutral, mixed, or not about the target) or 1 (in favour / positive).
Judge the author's stance toward the target itself, not the overall mood of the post. Posts may be in English or Chinese.
Return only a JSON array of integers, one per post, in order.

{posts}"""


def lexicon_score(text):
    low = (text or "").lower()
    toks = re.findall(r"[a-z]+", low)
    p = sum(t in POS for t in toks) + sum(low.count(w) for w in POS if not w.isascii())
    n = sum(t in NEG for t in toks) + sum(low.count(w) for w in NEG if not w.isascii())
    return (p - n) / (p + n + 1)


def main():
    load_env_file(str(Path(__file__).resolve().parents[1] / ".env"))
    ap = argparse.ArgumentParser(description="立场标注")
    ap.add_argument("--event-dir", required=True)
    ap.add_argument("--backend", choices=["llm", "lexicon"], default="llm")
    ap.add_argument("--provider", choices=sorted(PROVIDERS), default="deepseek")
    ap.add_argument("--model", default=None)
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-chars", type=int, default=500)
    a = ap.parse_args()
    d = Path(a.event_dir)
    import yaml
    entity = yaml.safe_load((d / "event.yaml").read_text(encoding="utf-8"))["topic_entity"]
    df = pd.read_parquet(d / "posts.parquet"); df = df[df.on_topic.astype(bool)]
    if a.backend == "lexicon":
        out = pd.DataFrame({"post_id": df.post_id, "stance": df.text.map(lexicon_score), "backend": "lexicon-placeholder"})
        out.to_parquet(d / "stance.parquet", index=False)
        print(f"词表占位标注完成：{len(out)} 条。只能用于测试管线。"); return
    if (d / "raw").exists() or df.text.fillna("").map(residual_pii).gt(0).any():
        sys.exit("这个目录还没有脱敏（有 raw/ 或正文里有个人信息）。先运行 scripts/deidentify_event.py")
    url, env, _ = PROVIDERS[a.provider]
    if not os.environ.get(env): sys.exit(f"没有找到环境变量 {env}")
    if not a.model: sys.exit("用 --model 指定模型名")
    from openai import OpenAI
    client = OpenAI(api_key=os.environ[env], base_url=url)
    cache = d / "stance_llm.jsonl"; done = {}
    if cache.exists():
        for l in open(cache, encoding="utf-8"):
            r = json.loads(l); done[r["post_id"]] = r["stance"]
    todo = df[~df.post_id.isin(done)]
    batches = [todo.iloc[i:i + a.batch] for i in range(0, len(todo), a.batch)]

    def work(b):
        posts = "\n".join(f"[{i + 1}] {' '.join(str(t).split())[:a.max_chars]}" for i, t in enumerate(b.text.fillna("")))
        for _ in range(3):
            try:
                r = client.chat.completions.create(model=a.model, messages=[{"role": "user", "content": PROMPT.format(entity=entity, posts=posts)}])
                arr = json.loads(re.search(r"\[[\s\S]*\]", r.choices[0].message.content).group(0))
                if len(arr) == len(b) and all(x in (-1, 0, 1) for x in arr): return list(zip(b.post_id, arr))
            except Exception as e:
                err = e
        return []

    with ThreadPoolExecutor(a.workers) as ex, open(cache, "a", encoding="utf-8") as f:
        for i, res in enumerate(ex.map(work, batches), 1):
            for pid, s in res:
                f.write(json.dumps({"post_id": pid, "stance": s}) + "\n"); done[pid] = s
            f.flush()
            if i % 20 == 0 or i == len(batches): print(f"[{i}/{len(batches)}] 已标注 {len(done)} / {len(df)}", file=sys.stderr)
    out = pd.DataFrame({"post_id": list(done), "stance": list(done.values()), "backend": f"{a.provider}:{a.model}"})
    out.to_parquet(d / "stance.parquet", index=False)
    print(f"完成：{len(out)} / {len(df)} 条。未完成的批次重跑同一条命令即可续上。")


if __name__ == "__main__":
    main()
