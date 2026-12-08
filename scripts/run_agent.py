"""在合成回合集上运行 LLM agent。

  export DEEPSEEK_API_KEY=你的key
  python scripts/run_agent.py --model deepseek-v4-pro --limit 5 --tag smoke      # 冒烟测试
  python scripts/run_agent.py --model deepseek-v4-pro --n-per-type 20            # 正式 100 回合

  # 不需要 key：把规则脚本通过同一个循环重放一遍，用来检查环境
  python scripts/run_agent.py --scripted --n-per-type 20

每个（回合, 采样）一行，追加写入 results/agent_<tag>.jsonl，可断点续跑（出错的回合不落盘，重跑时会重试）；
汇总写入 results/agent_<tag>_summary.json。
"""
import argparse, json, os, sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from osa.sandbox import make_suite
from osa.tools import ToolEnv
from osa.agent import OpenAICompatLLM, ScriptedLLM, run_episode
from osa.scoring import summarize, is_correct

ap = argparse.ArgumentParser(description="运行 LLM agent（OpenAI 兼容接口）")
ap.add_argument("--model", default="deepseek-v4-pro", help="模型名")
ap.add_argument("--base-url", default="https://api.deepseek.com", help="接口地址")
ap.add_argument("--api-key-env", default="DEEPSEEK_API_KEY", help="存放 key 的环境变量名")
ap.add_argument("--n-per-type", type=int, default=20, help="每类回合数（共 5 类）")
ap.add_argument("--limit", type=int, default=None, help="只跑前 N 个回合（回合按 5 类轮流排列，5 的倍数最均衡）")
ap.add_argument("--samples", type=int, default=1, help="每个回合独立运行的次数（Pass^3 用 3）")
ap.add_argument("--workers", type=int, default=4, help="并发数")
ap.add_argument("--budget", type=int, default=3, help="每回合带金标审计的检验次数上限")
ap.add_argument("--max-turns", type=int, default=12, help="每回合最多对话轮数")
ap.add_argument("--temperature", type=float, default=None)
ap.add_argument("--thinking", action="store_true", help='开启思考模式：请求里附带 {"thinking": {"type": "enabled"}}')
ap.add_argument("--drop-reasoning", action="store_true", help="工具循环里不回传 reasoning_content")
ap.add_argument("--scripted", action="store_true", help="不调用 API，重放规则脚本")
ap.add_argument("--tag", default=None, help="结果文件名标签，默认由模型名生成")
a = ap.parse_args()

if not a.scripted and not os.environ.get(a.api_key_env):
    sys.exit(f"没有找到环境变量 {a.api_key_env}。先运行：export {a.api_key_env}=你的key")

tag = a.tag or ("scripted" if a.scripted else a.model.replace("/", "_") + ("_thinking" if a.thinking else ""))
os.makedirs("results", exist_ok=True)
path = f"results/agent_{tag}.jsonl"
done = {}
if os.path.exists(path):
    for line in open(path):
        r = json.loads(line); done[(r["seed"], r["sample"])] = r
eps = make_suite(a.n_per_type)
if a.limit: eps = eps[: a.limit]

def work(job):
    ep, s = job
    if (ep.seed, s) in done: return done[(ep.seed, s)]
    env = ToolEnv(ep, audit_budget=a.budget)
    try:
        if a.scripted: llm = ScriptedLLM(ep.T, a.budget)
        else:
            llm = OpenAICompatLLM(a.model, a.base_url, os.environ[a.api_key_env], temperature=a.temperature,
                                  extra_body={"thinking": {"type": "enabled"}} if a.thinking else None,
                                  keep_reasoning=not a.drop_reasoning)
        out = run_episode(ep, llm, env, a.max_turns)
    except Exception as e:
        out = {"answer": None, "error": repr(e), "turns": 0, "usage": {}, "n_tool_calls": len(env.log), "calls": [], "trace": []}
    return dict(seed=ep.seed, sample=s, etype=ep.etype, subtype=ep.subtype, truth=ep.truth,
                correct=is_correct(out["answer"], ep.truth), **out)

jobs = [(ep, s) for ep in eps for s in range(a.samples)]
recs = []
with ThreadPoolExecutor(a.workers) as ex, open(path, "a") as f:
    for i, rec in enumerate(ex.map(work, jobs), 1):
        if (rec["seed"], rec["sample"]) not in done and "error" not in rec:
            f.write(json.dumps(rec, default=float, ensure_ascii=False) + "\n"); f.flush()
        recs.append(rec)
        if "error" in rec: print(f"[{i}/{len(jobs)}] 回合 {rec['seed']} 出错：{rec['error'][:200]}", file=sys.stderr)
        elif i % 10 == 0 or i == len(jobs): print(f"[{i}/{len(jobs)}] 已完成", file=sys.stderr)

by = {}
for r in recs: by.setdefault(r["sample"], {})[r["seed"]] = r
summ = {"tag": tag, "model": None if a.scripted else a.model, "thinking": a.thinking, "n_episodes": len(eps), "samples": a.samples}
summ["sample0"] = summarize(eps, [by[0][ep.seed]["answer"] for ep in eps])
if a.samples > 1:
    allc = [all(by[s][ep.seed]["correct"] for s in range(a.samples)) for ep in eps]
    anyc = [any(by[s][ep.seed]["correct"] for s in range(a.samples)) for ep in eps]
    summ[f"pass^{a.samples}"] = round(sum(allc) / len(eps), 3); summ[f"pass@{a.samples}"] = round(sum(anyc) / len(eps), 3)
summ["mean_tool_calls"] = round(sum(r["n_tool_calls"] for r in recs) / len(recs), 2)
summ["no_answer_rate"] = round(sum(r["answer"] is None for r in recs) / len(recs), 3)
summ["errors"] = sum("error" in r for r in recs)
tok = [r["usage"] for r in recs if r.get("usage")]
if tok:
    summ["mean_prompt_tokens"] = round(sum(u.get("prompt_tokens", 0) for u in tok) / len(tok))
    summ["mean_completion_tokens"] = round(sum(u.get("completion_tokens", 0) for u in tok) / len(tok))
json.dump(summ, open(f"results/agent_{tag}_summary.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(summ, indent=1, ensure_ascii=False))
if summ["errors"]:
    print(f"\n有 {summ['errors']} 个回合调用出错，未写入结果文件。修好后用同一条命令重跑即可续上。", file=sys.stderr)
