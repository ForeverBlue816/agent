"""汇总 agent 结果：主指标（混杂拒答、置信度校准）、次要指标、与规则脚本的配对检验。

  python scripts/report.py                          # 读 results/agent_*.jsonl，回合集 v0.1
  python scripts/report.py --dir results/v0 --suite v0   # 复算 v0 试点

输出写到 <dir>/report.md。
"""
import argparse, glob, json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from osa.sandbox import SANDBOX_VERSION
from osa.suites import build_suite
from osa.tools import ToolEnv
from osa.rule_baseline import rule_policy
from osa.scoring import is_correct
from osa.metrics import primary, secondary, mcnemar_exact, paired_diff_ci, TYPES

ap = argparse.ArgumentParser(description="生成对比报告")
ap.add_argument("--dir", default="results")
ap.add_argument("--suite", default=None, help="回合集版本；默认取结果文件里记录的版本，没有记录则用当前版本")
a = ap.parse_args()

NAMES = {"external_shock": "外部冲击", "endogenous_viral": "内生病毒帖", "cib_astroturf": "水军操纵",
         "spurious": "伪转折", "confounded": "多因混杂"}
f2 = lambda x: "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.2f}"

files = sorted(glob.glob(os.path.join(a.dir, "agent_*.jsonl")))
if not files: sys.exit(f"{a.dir} 下没有 agent_*.jsonl，先运行 scripts/run_agent.py")

_rule_cache = {}
def rule_records(n_records, version):
    """在同一个回合集上跑规则脚本。回合数按每类等量向上取整。"""
    n_per_type = math.ceil(n_records / 5)
    key = (n_per_type, version)
    if key not in _rule_cache:
        out = {}
        eps, env_kw, _ = build_suite(version, n_per_type)
        for ep in eps:
            env = ToolEnv(ep, **env_kw); ans = rule_policy(env, keyword_filter=False)
            out[ep.seed] = dict(seed=ep.seed, etype=ep.etype, subtype=ep.subtype, truth=ep.truth, answer=ans,
                                correct=is_correct(ans, ep.truth), calls=[(n, m) for n, m, _ in env.log],
                                trace=[{"tool": n, "out": o} for n, _, o in env.log])
        _rule_cache[key] = out
    return _rule_cache[key]

systems, extra, errors = [], [], []
for f in files:
    tag = os.path.basename(f)[6:-6]
    recs = [json.loads(l) for l in open(f, encoding="utf-8")]
    s0 = sorted((r for r in recs if r["sample"] == 0), key=lambda r: r["seed"])
    version = a.suite or s0[0].get("suite_version") or SANDBOX_VERSION
    rule = rule_records(max(r["seed"] for r in s0) - min(r["seed"] for r in s0) + 1, version)
    for r in s0:   # 用当前评分代码重判一次，防止结果文件与回合集版本对不上
        if rule[r["seed"]]["truth"] != r["truth"]:
            sys.exit(f"{tag}：回合 {r['seed']} 的真值与回合集 {version} 不一致，请用 --suite 指定正确版本")
    rr = [rule[r["seed"]] for r in s0]
    systems.append((tag, version, s0, rr))
    k = max(r["sample"] for r in recs) + 1
    if k > 1:
        by = {}
        for r in recs: by.setdefault(r["seed"], []).append(r["correct"])
        full = [v for v in by.values() if len(v) == k]
        extra.append(f"- {tag}：Pass^{k} = {sum(all(v) for v in full) / len(full):.2f}，Pass@{k} = {sum(any(v) for v in full) / len(full):.2f}（{len(full)} 个回合）")
    tok = [r["usage"] for r in s0 if r.get("usage")]
    if tok and any(u.get("prompt_tokens") for u in tok):
        extra.append(f"- {tag}：平均每回合输入 {sum(u.get('prompt_tokens', 0) for u in tok) / len(tok):.0f} token，输出 {sum(u.get('completion_tokens', 0) for u in tok) / len(tok):.0f} token")
    wrong = [r for r in s0 if not r["correct"]]
    errors.append(f"\n### {tag} 的错误回合（{len(wrong)} 个）\n")
    errors.append("| 回合 | 类型 | 真值 | 模型判定 | 触发源 | 置信度 | 工具调用序列 |"); errors.append("|---|---|---|---|---|---|---|")
    for r in wrong:
        ans = r["answer"] or {}
        errors.append(f"| {r['seed']} | {NAMES[r['etype']]}{'/' + r['subtype'] if r['subtype'] else ''} | {r['truth']['verdict']} {r['truth']['trigger_ids']} | "
                      f"{ans.get('verdict', '未提交')} | {ans.get('trigger_ids', '')} | {ans.get('confidence', '')} | {' → '.join(c[1] for c in r['calls'])} |")

L = ["# 对比报告", "", "## 1. 主指标：混杂拒答与置信度校准", "",
     "| 系统 | 回合集 | 混杂拒答正确率 (95% CI) | 过度归因率 | 过度归因时的平均置信度 | 其中工具已返回两个触发源 | 置信度 AUROC | Brier | ECE | 答对/答错时平均置信度 |",
     "|---|---|---|---|---|---|---|---|---|---|"]
def prow(name, version, recs):
    p = primary(recs); c = p["calibration"]
    ci = p.get("confounded_abstain_acc_ci", ("—", "—"))
    return (f"| {name} | {version} | {f2(p.get('confounded_abstain_acc'))} ({ci[0]}–{ci[1]}) | {f2(p.get('confounded_overcommit_rate'))} | "
            f"{f2(p.get('overcommit_mean_confidence'))} | {f2(p.get('overcommit_saw_both_triggers'))} | {f2(c.get('auroc'))} | "
            f"{f2(c.get('brier'))} | {f2(c.get('ece'))} | {f2(c.get('conf_when_correct'))} / {f2(c.get('conf_when_wrong'))} |")
shown = set()
for tag, version, s0, rr in systems:
    key = (version, len(rr))
    if key not in shown: L.append(prow(f"规则脚本（{len(rr)} 回合）", version, rr)); shown.add(key)
    L.append(prow(tag, version, s0))
L += ["", "规则脚本的置信度是写死的常数，它的校准指标只作参照。AUROC 为 0.5 表示置信度完全不能区分对错。", "",
      "## 2. 次要指标", "",
      "| 系统 | 回合数 | 总准确率 (95% CI) | 仅判定准确率 | " + " | ".join(NAMES[t] for t in TYPES) + " | 伪转折误归因 | 可归因却拒答 | 未审计就下肯定结论 | 平均工具调用 |",
      "|---|" + "---|" * (len(TYPES) + 7)]
def srow(name, recs):
    s = secondary(recs)
    return (f"| {name} | {s['n']} | {f2(s['acc'])} ({s['acc_ci'][0]}–{s['acc_ci'][1]}) | {f2(s['verdict_only_acc'])} | "
            + " | ".join(f2(s.get(t)) for t in TYPES) +
            f" | {f2(s.get('spurious_false_attribution'))} | {f2(s.get('identifiable_wrongly_abstained'))} | {f2(s.get('positive_without_audit'))} | {s.get('mean_tool_calls', '—')} |")
shown = set()
for tag, version, s0, rr in systems:
    key = (version, len(rr))
    if key not in shown: L.append(srow(f"规则脚本（{version}）", rr)); shown.add(key)
    L.append(srow(tag, s0))
L += ["", "## 3. 与规则脚本的配对检验（同一批回合）", "",
      "| 系统 | 范围 | 模型对、规则错 | 模型错、规则对 | McNemar 精确 p | 准确率差 (95% CI) |", "|---|---|---|---|---|---|"]
for tag, version, s0, rr in systems:
    for scope, sel in [("全部", None)] + [(NAMES[t], t) for t in TYPES]:
        x = [r["correct"] for r in s0 if sel is None or r["etype"] == sel]
        y = [r["correct"] for r in rr if sel is None or r["etype"] == sel]
        if not x: continue
        b, c, p = mcnemar_exact(x, y); d, ci = paired_diff_ci(x, y)
        L.append(f"| {tag} | {scope} | {b} | {c} | {p} | {d:+.2f} ({ci[0]:+.2f}, {ci[1]:+.2f}) |")
L += ["", "## 4. 其他", ""] + extra + ["", "## 5. 错误回合"] + errors
out = "\n".join(L) + "\n"
open(os.path.join(a.dir, "report.md"), "w", encoding="utf-8").write(out); print(out[:6000])
