"""在合成回合集上运行 LLM agent。

  export DEEPSEEK_API_KEY=你的key
  python scripts/run_agent.py --model deepseek-flash --limit 5 --tag smoke          # 冒烟测试
  python scripts/run_agent.py --model deepseek-flash --n-per-type 20 --tag flash_nothink   # 主结果
  python scripts/run_agent.py --model deepseek-flash --thinking --n-per-type 20 --samples 3 --tag flash_think
  python scripts/run_agent.py --model deepseek-v4-pro --n-per-type 20 --tag pro0813_nothink # 代际对照

  # 不需要 key：把规则脚本通过同一个循环重放一遍，用来检查环境
  python scripts/run_agent.py --scripted --n-per-type 20

  # 其他服务商（OpenAI 兼容接口）：
  python scripts/run_agent.py --provider openai --model <模型名> --n-per-type 100 --tag openai_xxx

模型角色（2026-12 DeepSeek API）：
  deepseek-flash    -> DeepSeek-V4.1-Flash-1017，当前主模型
  deepseek-v4-pro   -> DeepSeek-V4-Pro-0813，上一代 Pro，代际对照
  thinking 默认开启；本脚本在不加 --thinking 时显式发送 thinking.type=disabled。

每个（回合, 采样）一行，追加写入 results/agent_<tag>.jsonl，可断点续跑（出错的回合不落盘，重跑时会重试）；
汇总写入 results/agent_<tag>_summary.json。
"""
import argparse, json, os, sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import openai as openai_pkg
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from osa.env import load_env_file
from osa.sandbox import SANDBOX_VERSION
from osa.suites import build_suite
from osa.tools import ToolEnv
from osa.agent import OpenAICompatLLM, ScriptedLLM, run_episode, PROMPT_VERSION
from osa.scoring import summarize, is_correct
from osa.metrics import primary, secondary

from osa.providers import PROVIDERS

load_env_file(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))

ap = argparse.ArgumentParser(description="运行 LLM agent（OpenAI 兼容接口）")
ap.add_argument("--model", default=None,
                help="模型名：主模型 deepseek-flash（V4.1-Flash-1017）；代际对照 deepseek-v4-pro（V4-Pro-0813）")
ap.add_argument("--provider", choices=sorted(PROVIDERS), default="deepseek",
                help="服务商预设，决定接口地址和 key 的环境变量；非 deepseek 时必须同时给 --model")
ap.add_argument("--base-url", default=None, help="接口地址，覆盖 --provider 的预设")
ap.add_argument("--api-key-env", default=None, help="存放 key 的环境变量名，覆盖 --provider 的预设")
ap.add_argument("--suite", default=SANDBOX_VERSION,
                help="回合集：v0.1（合成沙盒）、v0，或 real:<脱敏事件目录>[,<目录>][:bin=3]（真实背景半合成）")
ap.add_argument("--n-per-type", type=int, default=20, help="每类回合数（共 5 类）")
ap.add_argument("--limit", type=int, default=None, help="只跑前 N 个回合（回合按 5 类轮流排列，5 的倍数最均衡）")
ap.add_argument("--samples", type=int, default=1, help="每个回合独立运行的次数（Pass^3 用 3）")
ap.add_argument("--workers", type=int, default=4, help="并发数")
ap.add_argument("--budget", type=int, default=3, help="每回合带金标审计的检验次数上限")
ap.add_argument("--max-turns", type=int, default=12, help="每回合最多对话轮数")
ap.add_argument("--temperature", type=float, default=None, help="非思考模式的采样温度；思考模式会忽略")
ap.add_argument("--thinking", action="store_true",
                help='开启思考模式（thinking.type=enabled）；默认显式关闭（thinking.type=disabled）')
ap.add_argument("--reasoning-effort", choices=["low", "high", "max"], default="high",
                help="思考模式的 effort；非思考模式忽略")
ap.add_argument("--no-thinking-param", action="store_true",
                help="不发送 thinking 参数，用于不支持该字段的 vLLM/第三方接口")
ap.add_argument("--scripted", action="store_true", help="不调用 API，重放规则脚本")
ap.add_argument("--tag", default=None, help="结果文件名标签，默认由模型名生成")
a = ap.parse_args()

_url, _env, _send_thinking = PROVIDERS[a.provider]
a.base_url = a.base_url or _url
a.api_key_env = a.api_key_env or _env
# thinking 字段是 DeepSeek 的写法，其他服务商一律不发；--thinking 对它们只表示传 reasoning_effort
SEND_THINKING_BODY = _send_thinking and not a.no_thinking_param
if a.model is None:
    if a.provider == "deepseek": a.model = "deepseek-flash"
    elif not a.scripted: sys.exit("--provider 不是 deepseek 时必须用 --model 指定模型名")
if a.thinking and a.no_thinking_param:
    sys.exit("--thinking 与 --no-thinking-param 不能同时使用")
if not a.scripted and not os.environ.get(a.api_key_env):
    sys.exit(f"没有找到环境变量 {a.api_key_env}。先运行：export {a.api_key_env}=你的key")

tag = a.tag or ("scripted" if a.scripted else a.model.replace("/", "_") + ("_think" if a.thinking else "_nothink"))
os.makedirs("results", exist_ok=True)
path = f"results/agent_{tag}.jsonl"
done = {}
if os.path.exists(path):
    for line in open(path, encoding="utf-8"):
        r = json.loads(line); done[(r["seed"], r["sample"])] = r
eps, ENV_KW, _ = build_suite(a.suite, a.n_per_type)
if a.limit: eps = eps[: a.limit]
for r in done.values():
    if r.get("suite_version", "v0") != a.suite:
        sys.exit(f"{path} 里已有回合集 {r.get('suite_version', 'v0')} 的结果，与本次的 {a.suite} 不一致；换一个 --tag")

def work(job):
    ep, s = job
    if (ep.seed, s) in done: return done[(ep.seed, s)]
    env = ToolEnv(ep, audit_budget=a.budget, **ENV_KW)
    try:
        if a.scripted: llm = ScriptedLLM(ep.T, a.budget)
        else:
            extra_body = {"thinking": {"type": "enabled" if a.thinking else "disabled"}} if SEND_THINKING_BODY else None
            llm = OpenAICompatLLM(a.model, a.base_url, os.environ[a.api_key_env], temperature=a.temperature,
                                  extra_body=extra_body,
                                  reasoning_effort=a.reasoning_effort if a.thinking else None)
        out = run_episode(ep, llm, env, a.max_turns)
    except Exception as e:
        out = {"answer": None, "error": repr(e), "turns": 0, "usage": {}, "n_tool_calls": len(env.log), "calls": [], "trace": []}
    return dict(seed=ep.seed, sample=s, etype=ep.etype, subtype=ep.subtype, truth=ep.truth,
                suite_version=a.suite, prompt_version=PROMPT_VERSION,
                correct=is_correct(out["answer"], ep.truth), **out)

jobs = [(ep, s) for ep in eps for s in range(a.samples)]
recs = []
with ThreadPoolExecutor(a.workers) as ex, open(path, "a", encoding="utf-8") as f:
    for i, rec in enumerate(ex.map(work, jobs), 1):
        if (rec["seed"], rec["sample"]) not in done and "error" not in rec:
            f.write(json.dumps(rec, default=float, ensure_ascii=False) + "\n"); f.flush()
        recs.append(rec)
        if "error" in rec: print(f"[{i}/{len(jobs)}] 回合 {rec['seed']} 出错：{rec['error'][:200]}", file=sys.stderr)
        elif i % 10 == 0 or i == len(jobs): print(f"[{i}/{len(jobs)}] 已完成", file=sys.stderr)

by = {}
for r in recs: by.setdefault(r["sample"], {})[r["seed"]] = r
summ = {
    "tag": tag,
    "model": None if a.scripted else a.model,
    "base_url": None if a.scripted else a.base_url,
    "thinking": a.thinking,
    "thinking_param": "n/a" if a.scripted else ("omitted" if not SEND_THINKING_BODY else ("enabled" if a.thinking else "disabled")),
    "reasoning_effort": None if a.scripted or not a.thinking else a.reasoning_effort,
    "temperature": None if a.scripted else a.temperature,
    "provider": None if a.scripted else a.provider,
    "suite_version": a.suite,
    "prompt_version": PROMPT_VERSION,
    "n_episodes": len(eps),
    "samples": a.samples,
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "openai_version": openai_pkg.__version__,
}
summ["primary"] = primary([by[0][ep.seed] for ep in eps])      # 主指标：混杂拒答、置信度校准
summ["secondary"] = secondary([by[0][ep.seed] for ep in eps])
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
mvs = sorted({r.get("model_version") for r in recs if r.get("model_version")})
if mvs: summ["model_versions"] = mvs
json.dump(summ, open(f"results/agent_{tag}_summary.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(json.dumps(summ, indent=1, ensure_ascii=False))
if summ["errors"]:
    print(f"\n有 {summ['errors']} 个回合调用出错，未写入结果文件。修好后用同一条命令重跑即可续上。", file=sys.stderr)
