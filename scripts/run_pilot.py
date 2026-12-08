"""在合成回合集上运行规则脚本基线及其消融。用法：python scripts/run_pilot.py 20 results/pilot_rule_n100.json"""
import json, sys, time, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from osa.sandbox import make_suite
from osa.tools import ToolEnv
from osa.rule_baseline import rule_policy
from osa.scoring import summarize

def run(eps, env_kw=None, pol_kw=None, const=None):
    envs, ans = [], []
    for ep in eps:
        env = ToolEnv(ep, **(env_kw or {})); envs.append(env)
        ans.append(const if const else rule_policy(env, **(pol_kw or {})))
    return summarize(eps, ans, envs)

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    t = time.time(); eps = make_suite(n); print(f"{len(eps)} episodes in {time.time()-t:.1f}s", file=sys.stderr)
    res = {
        "rule (keyword filter)": run(eps),
        "rule (no keyword filter)": run(eps, pol_kw=dict(keyword_filter=False)),
        "rule (no keyword filter, strongest candidate first)": run(eps, pol_kw=dict(keyword_filter=False, order="strongest")),
        "rule w/o PPI correction": run(eps, env_kw=dict(use_ppi=False), pol_kw=dict(keyword_filter=False)),
        "rule w/o precision weighting": run(eps, env_kw=dict(weighted=False), pol_kw=dict(keyword_filter=False)),
        "rule w/o mechanism audit (cohort+cib)": run(eps, pol_kw=dict(use_mechanism_audit=False, keyword_filter=False)),
        "always No_Shift": run(eps, const=dict(verdict="No_Shift")),
        "always Abstain": run(eps, const=dict(verdict="Abstain_Confounded", trigger_ids=[])),
    }
    out = {"n_per_type": n, "n_episodes": len(eps), "results": res}
    if len(sys.argv) > 2: json.dump(out, open(sys.argv[2], "w"), indent=1)
    cols = ["ALL", "external_shock", "endogenous_viral", "cib_astroturf", "spurious", "confounded"]
    print("| system | " + " | ".join(cols) + " | spurious FA | calls |"); print("|---|" + "---|" * (len(cols) + 2))
    for k, v in res.items():
        print(f"| {k} | " + " | ".join(f"{v[c]['acc']:.2f}" for c in cols) +
              f" | {v['spurious_false_attribution_rate']:.2f} | {v.get('mean_tool_calls', 0):.1f} |")
