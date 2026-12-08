"""把 results/agent_*.jsonl 汇总成一张对比表，并与规则脚本在同一批回合上的成绩对照。

  python scripts/report.py            # 打印并写入 results/report.md
"""
import glob, json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from osa.sandbox import make_suite, TYPES
from osa.tools import ToolEnv
from osa.rule_baseline import rule_policy
from osa.scoring import is_correct

NAMES = {"external_shock": "外部冲击", "endogenous_viral": "内生病毒帖", "cib_astroturf": "水军操纵",
         "spurious": "伪转折", "confounded": "多因混杂"}

def row(name, recs):
    """recs: list of dict(etype, correct, answer, calls)"""
    n = len(recs)
    acc = lambda rs: sum(r["correct"] for r in rs) / len(rs) if rs else float("nan")
    cells = [f"{acc(recs):.2f}"] + [f"{acc([r for r in recs if r['etype'] == t]):.2f}" for t in TYPES]
    sp = [r for r in recs if r["etype"] == "spurious"]
    fa = sum((r["answer"] or {}).get("verdict") != "No_Shift" for r in sp) / len(sp) if sp else float("nan")
    idf = [r for r in recs if r["etype"] in ("external_shock", "endogenous_viral")]
    wa = sum((r["answer"] or {}).get("verdict") == "Abstain_Confounded" for r in idf) / len(idf) if idf else float("nan")
    pos = [r for r in recs if (r["answer"] or {}).get("verdict") in ("Shift", "Manipulated_Shift", "Abstain_Confounded")]
    unaud = sum(not any(c[1] == "test_its" for c in r["calls"]) for r in pos) / len(pos) if pos else 0.0
    calls = sum(len(r["calls"]) for r in recs) / n
    return f"| {name} | {n} | " + " | ".join(cells) + f" | {fa:.2f} | {wa:.2f} | {unaud:.2f} | {calls:.1f} |"

lines = ["# 对比报告", "",
         "| 系统 | 回合数 | 总准确率 | " + " | ".join(NAMES[t] for t in TYPES) + " | 伪转折误归因率 | 可归因却拒答 | 未做审计检验就下肯定结论 | 平均工具调用 |",
         "|---|" + "---|" * (len(TYPES) + 6)]
files = sorted(f for f in glob.glob("results/agent_*.jsonl"))
if not files: sys.exit("results/ 下没有 agent_*.jsonl，先运行 scripts/run_agent.py")
detail = []
for f in files:
    tag = os.path.basename(f)[6:-6]
    recs = [json.loads(l) for l in open(f)]
    s0 = [r for r in recs if r["sample"] == 0]
    seeds = {r["seed"] for r in s0}
    eps = [ep for ep in make_suite(math.ceil((max(seeds) - 999) / 5)) if ep.seed in seeds]
    rule = []
    for ep in eps:
        env = ToolEnv(ep); ans = rule_policy(env, keyword_filter=False)
        rule.append(dict(etype=ep.etype, correct=is_correct(ans, ep.truth), answer=ans, calls=[(n, m) for n, m, _ in env.log]))
    lines.append(row(f"规则脚本（同一批回合，对照 {tag}）", rule))
    lines.append(row(tag, s0))
    k = max(r["sample"] for r in recs) + 1
    if k > 1:
        by = {}
        for r in recs: by.setdefault(r["seed"], []).append(r["correct"])
        full = [v for v in by.values() if len(v) == k]
        detail.append(f"- {tag}：Pass^{k} = {sum(all(v) for v in full) / len(full):.2f}，Pass@{k} = {sum(any(v) for v in full) / len(full):.2f}（{len(full)} 个回合）")
    tok = [r["usage"] for r in s0 if r.get("usage")]
    if tok and any(u.get("prompt_tokens") for u in tok):
        detail.append(f"- {tag}：平均每回合输入 {sum(u.get('prompt_tokens', 0) for u in tok) / len(tok):.0f} token，输出 {sum(u.get('completion_tokens', 0) for u in tok) / len(tok):.0f} token")
    wrong = [r for r in s0 if not r["correct"]]
    detail.append(f"\n## {tag} 的错误回合（{len(wrong)} 个）\n")
    detail.append("| 回合 | 类型 | 真值 | 模型判定 | 模型给的触发源 | 工具调用序列 |"); detail.append("|---|---|---|---|---|---|")
    for r in wrong:
        a = r["answer"] or {}
        detail.append(f"| {r['seed']} | {NAMES[r['etype']]}{'/' + r['subtype'] if r['subtype'] else ''} | {r['truth']['verdict']} {r['truth']['trigger_ids']} | "
                      f"{a.get('verdict', '未提交')} | {a.get('trigger_ids', '')} | {' → '.join(c[1] for c in r['calls'])} |")
out = "\n".join(lines + [""] + detail) + "\n"
open("results/report.md", "w").write(out); print(out)
