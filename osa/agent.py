"""最简工具调用循环（思考 -> 调工具 -> 读结果 -> ... -> submit_verdict）。

适用于任何支持函数调用的 OpenAI 兼容接口（DeepSeek、vLLM 部署的开源模型等）。
所有模型共用同一套循环和提示词。提示词保持英文：沙盒里的新闻标题和工具输出都是英文，
而且提示词语言本身是实验变量，必须对所有被比较的模型保持一致。
"""
import json, os, time

PROMPT_VERSION = "p1"   # p1：明确水军判定不要求行动持续，t0 取行动开始时间

SYSTEM = """You are an analyst auditing a frozen snapshot of a social-media discussion.
Question: did the aggregate public stance toward the topic shift during the observation window, and if so, what triggered it?

Time is measured in hours from the start of the window. Stance is a number in [-1, 1] produced by an automatic classifier, which can be wrong and whose error can change over time.

You can only learn about the data through two tools:
- stat_falsify: scan for candidate change points, or run a gold-label-audited significance test at one candidate time. Audited tests are expensive: you have a small fixed budget per case.
- audit_mechanism: check who is driving a change (existing users vs. newcomers), look for coordinated inauthentic activity, and look up news items and viral posts in a time range.

Start from the null hypothesis that nothing attributable happened, and try to falsify candidate explanations before accepting one. A change in the series is not evidence of a cause, and an event near a change is not evidence that it caused it. Items returned by the chronology search may be unrelated to the topic.

Finish by calling submit_verdict exactly once with one of:
- Shift: a genuine stance shift among real users with a single identifiable trigger. Give t0 (time of the trigger), trigger_ids (exactly one id) and mechanism (External_Shock if the trigger is a news item, Endogenous_Persuasion if it is a post).
- Manipulated_Shift: the aggregate moved because of coordinated inauthentic activity, not because real users changed their minds. This applies whether or not the activity later stops. Give t0 (when the coordinated activity started) and mechanism CIB_Astroturfing.
- No_Shift: no statistically supported stance shift (noise, measurement artefact, or attention change without stance change).
- Abstain_Confounded: a genuine shift, but two or more plausible on-topic triggers are too close in time to separate. List the competing ids in trigger_ids.
Also give a confidence in [0, 1] that your verdict is correct."""

TOOLS = [
    {"type": "function", "function": {
        "name": "stat_falsify",
        "description": "Macro-level statistical check on the classifier-labelled stance series. "
                       "action=scan_cp returns up to 3 candidate change points (t0, z, mean_before, mean_after) in [t_start, t_end]; free. "
                       "action=test_its runs an interrupted-time-series test of a level change at candidate_t0, corrected for classifier bias "
                       "with freshly sampled human gold labels; returns beta_level, se, p_value, p_adjusted (multiplicity-adjusted over the audit budget), "
                       "classifier_bias_delta and remaining_audit_budget. Each test_its call consumes one unit of audit budget.",
        "parameters": {"type": "object", "properties": {
            "action": {"type": "string", "enum": ["scan_cp", "test_its"]},
            "t_start": {"type": "number"}, "t_end": {"type": "number"},
            "candidate_t0": {"type": "number"}}, "required": ["action"]}}},
    {"type": "function", "function": {
        "name": "audit_mechanism",
        "description": "Micro-level audit. mode=cohort_contrast (t_window=[t0]): stance change within users active both before and after t0, "
                       "and the share of posts from first-time participants after t0 vs. baseline. "
                       "mode=cib_scan (t_window=[t0]): coordination signature after t0 (near-duplicate text share, young-account share, risk score) "
                       "and the stance shift that remains after removing suspicious posts. "
                       "mode=chronology_search (t_window=[start, end]): news items and viral posts published in the range; "
                       "query_entity optionally filters by keyword.",
        "parameters": {"type": "object", "properties": {
            "mode": {"type": "string", "enum": ["cohort_contrast", "cib_scan", "chronology_search"]},
            "t_window": {"type": "array", "items": {"type": "number"}},
            "query_entity": {"type": "string"}, "top_k": {"type": "integer"}}, "required": ["mode", "t_window"]}}},
    {"type": "function", "function": {
        "name": "submit_verdict",
        "description": "Submit the final answer. Call exactly once.",
        "parameters": {"type": "object", "properties": {
            "verdict": {"type": "string", "enum": ["Shift", "Manipulated_Shift", "No_Shift", "Abstain_Confounded"]},
            "t0": {"type": ["number", "null"]},
            "trigger_ids": {"type": "array", "items": {"type": "string"}},
            "mechanism": {"type": "string", "enum": ["External_Shock", "Endogenous_Persuasion", "CIB_Astroturfing", "None"]},
            "confidence": {"type": "number"},
            "rationale": {"type": "string"}}, "required": ["verdict", "confidence"]}}},
]


def task_prompt(ep, budget):
    return (f"Topic: {ep.topic['entity']}\nObservation window: hours 0 to {ep.T}.\n"
            f"Audit budget: {budget} test_its calls.\nInvestigate and submit your verdict.")


class OpenAICompatLLM:
    def __init__(self, model, base_url=None, api_key=None, extra_body=None, temperature=None,
                 reasoning_effort=None, max_retries=4):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key or os.environ["DEEPSEEK_API_KEY"], base_url=base_url)
        self.model, self.extra_body, self.temperature = model, extra_body, temperature
        self.reasoning_effort, self.max_retries = reasoning_effort, max_retries
        self.last_model = None

    def chat(self, messages, tools):
        kw = dict(model=self.model, messages=messages, tools=tools)
        if self.temperature is not None: kw["temperature"] = self.temperature
        if self.extra_body: kw["extra_body"] = self.extra_body
        if self.reasoning_effort: kw["reasoning_effort"] = self.reasoning_effort
        for attempt in range(self.max_retries):
            try:
                r = self.client.chat.completions.create(**kw); break
            except Exception:
                if attempt == self.max_retries - 1: raise
                time.sleep(2 ** attempt * 2)
        self.last_model = getattr(r, "model", None)
        msg = r.choices[0].message.model_dump(exclude_none=True)
        # DeepSeek thinking mode + tools: reasoning_content must be passed back verbatim.
        reasoning = getattr(r.choices[0].message, "reasoning_content", None)
        if reasoning is not None: msg["reasoning_content"] = reasoning
        usage = r.usage.model_dump() if r.usage else {}
        return msg, {k: usage.get(k, 0) for k in ("prompt_tokens", "completion_tokens")}


def run_episode(ep, llm, env, max_turns=12):
    """返回 dict(answer, turns, usage, calls, trace)。模型始终没有提交时 answer 为 None。"""
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task_prompt(ep, env.B)}]
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    answer, nudged, trace = None, False, []
    for turn in range(max_turns):
        msg, u = llm.chat(messages, TOOLS)
        for k in usage: usage[k] += u.get(k, 0)
        messages.append(msg)
        calls = msg.get("tool_calls") or []
        if not calls:
            if nudged: break
            nudged = True
            messages.append({"role": "user", "content": "Call a tool, or call submit_verdict to finish."})
            continue
        for c in calls:
            name = c["function"]["name"]
            try: args = json.loads(c["function"].get("arguments") or "{}")
            except json.JSONDecodeError: args = None
            if args is None: out = {"error": "arguments were not valid JSON"}
            elif name == "submit_verdict": answer = args; out = {"status": "received"}
            elif name == "stat_falsify": out = env.stat_falsify(**args) if "action" in args else {"error": "action required"}
            elif name == "audit_mechanism":
                out = env.audit_mechanism(**args) if "mode" in args else {"error": "mode required"}
            else: out = {"error": f"unknown tool {name}"}
            trace.append({"tool": name, "args": args, "out": out})
            messages.append({"role": "tool", "tool_call_id": c["id"], "content": json.dumps(out)})
        if answer is not None: break
    return {"answer": answer, "turns": turn + 1, "usage": usage, "n_tool_calls": len(env.log),
            "calls": [(n, m) for n, m, _ in env.log], "trace": trace,
            "model_version": getattr(llm, "last_model", None)}


class ScriptedLLM:
    """把规则脚本通过对话接口重放一遍。只用于在没有 API key 时端到端测试循环：
    它的准确率必须等于 rule_policy(keyword_filter=False)。"""
    MECH = {"news": "External_Shock", "post": "Endogenous_Persuasion"}

    def __init__(self, T, budget): self.T, self.B, self.k = T, budget, 0

    def _call(self, name, **args):
        self.k += 1
        return ({"role": "assistant", "content": "", "tool_calls": [
            {"id": f"call_{self.k}", "type": "function",
             "function": {"name": name, "arguments": json.dumps(args)}}]}, {})

    def chat(self, messages, tools):
        res, names = [], {}
        for m in messages:
            if m["role"] == "assistant":
                for c in m.get("tool_calls") or []:
                    names[c["id"]] = (c["function"]["name"], json.loads(c["function"]["arguments"]))
            if m["role"] == "tool":
                res.append(names[m["tool_call_id"]] + (json.loads(m["content"]),))
        if not res: return self._call("stat_falsify", action="scan_cp", t_start=0, t_end=self.T)
        cands = sorted(res[0][2]["cp_candidates"], key=lambda c: c["t0"])[: self.B]
        its = [r for r in res if r[1].get("action") == "test_its"]
        hit = next((c for c, r in zip(cands, its) if "error" not in r[2] and r[2]["p_adjusted"] < 0.05), None)
        if hit is None:
            if len(its) < len(cands):
                return self._call("stat_falsify", action="test_its", candidate_t0=cands[len(its)]["t0"])
            return self._call("submit_verdict", verdict="No_Shift", t0=None, trigger_ids=[], mechanism="None", confidence=0.8)
        t0 = hit["t0"]
        got = {r[1].get("mode"): r[2] for r in res if r[0] == "audit_mechanism"}
        if "cib_scan" not in got: return self._call("audit_mechanism", mode="cib_scan", t_window=[t0])
        if "cohort_contrast" not in got: return self._call("audit_mechanism", mode="cohort_contrast", t_window=[t0])
        cib, coh = got["cib_scan"], got["cohort_contrast"]
        organic_flat = "error" not in coh and abs(coh["within_user_z"]) < 2 and \
            coh["new_user_post_share_after"] - coh["new_user_post_share_baseline"] > 0.10
        if (cib["cib_risk_score"] >= 0.5 and abs(cib["shift_excluding_suspicious_z"]) < 3) or organic_flat:
            return self._call("submit_verdict", verdict="Manipulated_Shift", t0=t0, trigger_ids=[], mechanism="CIB_Astroturfing", confidence=0.8)
        if "chronology_search" not in got:
            return self._call("audit_mechanism", mode="chronology_search", t_window=[t0 - 6, t0 + 2])
        ev = got["chronology_search"]["concurrent_events"]
        if not ev: return self._call("submit_verdict", verdict="Shift", t0=t0, trigger_ids=[], mechanism="None", confidence=0.3)
        if len(ev) == 1:
            return self._call("submit_verdict", verdict="Shift", t0=ev[0]["t"], trigger_ids=[ev[0]["id"]],
                              mechanism=self.MECH[ev[0]["kind"]], confidence=0.8)
        ev = sorted(ev, key=lambda d: abs(d["t"] - t0))[:2]
        return self._call("submit_verdict", verdict="Abstain_Confounded", t0=t0, trigger_ids=[d["id"] for d in ev],
                          mechanism="None", confidence=0.5)
