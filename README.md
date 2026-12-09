# 舆论转折归因 agent

任务：给定一个话题下一段冻结的讨论流，判断公众立场有没有转折、由什么触发，并在证据不足时拒答。

| 判定 | 含义 |
|---|---|
| `Shift` | 真实用户的立场转折，有唯一可识别的触发源 |
| `Manipulated_Shift` | 总体均值变了，但原因是协同水军 |
| `No_Shift` | 没有统计上成立的转折（噪声、测量假象、只有热度变化） |
| `Abstain_Confounded` | 有真实转折，但两个以上触发源时间太近，分不开 |

agent 只能通过两个工具了解数据：`stat_falsify`（变点扫描、带金标审计的显著性检验）和 `audit_mechanism`（新老用户对照、水军扫描、同期事件检索）。

## 当前状态（v0.1）

- 合成沙盒 v0 上跑过 DeepSeek 试点：整体与规则脚本无显著差异；有信号的地方是**多因混杂时不拒答**。详见 `RESULTS.md`。
- v0.1 修了沙盒的重复标题问题，把**混杂拒答和置信度校准**升为主指标，加了配对检验、多服务商支持。
- 新增真实数据链路：脱敏、验收、立场标注、在真实背景上构造回合。**以后大模型的测试应当在抓取并脱敏的数据上做**，合成沙盒只用来检查代码。
- 还没有做的：v0.1 上的大模型结果；达标的真实数据；人工标注。

## 主指标

1. **混杂拒答正确率**和**过度归因率**（有两个触发源却只选一个）。
2. **置信度校准**：AUROC（置信度能否区分对错）、Brier 分数、ECE。

总准确率、分类型准确率、伪转折误归因率是次要指标。与规则脚本的比较一律用同一批回合上的配对检验（McNemar 精确检验加自助法置信区间）。

## 怎么跑

### 环境

```bash
pip install -r requirements.txt
cp .env.example .env        # 填入 key；.env 不会进仓库
python scripts/run_agent.py --scripted --n-per-type 20 --tag selftest   # 不需要 key，"acc" 应为 0.79
```

### A. 真实背景上的测试（主线）

前提：按 `DATA.md` 采集、脱敏、验收通过。

```bash
python scripts/deidentify_event.py --event-dir data/<事件> --out data/<事件>_deid
python scripts/validate_event.py   --event-dir data/<事件>_deid
python scripts/label_stance.py     --event-dir data/<事件>_deid --provider deepseek --model deepseek-flash
python scripts/run_agent.py --suite real:data/<事件A>_deid,data/<事件B>_deid:bin=3 --n-per-type 100 --tag flash_real
python scripts/report.py
```

`real:` 后面可以列多个脱敏事件目录，回合会轮流取自各个背景。`bin=` 是时间粒度（小时），用验收脚本建议的值。
注入背景必须是没有真实转折的时间窗，用 `osa.realbg.null_check` 检查。

### B. 合成沙盒（只用于检查代码和对照）

```bash
python scripts/run_agent.py --model deepseek-flash --n-per-type 100 --tag flash_v01          # 500 回合
python scripts/run_agent.py --provider openai --model <模型名> --n-per-type 100 --tag openai_v01
python scripts/report.py
```

`--provider` 可选 deepseek、openai、gemini、anthropic、qwen、openrouter、vllm；模型名用 `python scripts/list_models.py --provider <名字>` 查。
除 deepseek 外的预设都没有对着真实接口测过。至少加一个非 DeepSeek 的模型。

### C. 复算 v0 试点

```bash
python scripts/report.py --dir results/v0 --suite v0
```

## 目录

| 路径 | 内容 |
|---|---|
| `osa/sandbox.py` | 合成回合（v0、v0.1） |
| `osa/realbg.py` | 真实背景上的半合成回合 |
| `osa/suites.py` | 回合集规格：`v0`、`v0.1`、`real:...` |
| `osa/tools.py` | 两个工具，支持 1/3/6 小时粒度 |
| `osa/agent.py` | agent 循环、提示词（p1）、工具定义 |
| `osa/metrics.py` | 主指标、校准、配对检验 |
| `osa/rule_baseline.py` | 规则脚本基线 |
| `data_pipeline/` | 采集（Reddit、GDELT、Hacker News）、脱敏、语言判别、验收口径 |
| `scripts/` | 运行、报告、采集、脱敏、验收、立场标注、标注表 |
| `sims/` | 三组统计仿真 |
| `results/v0/` | DeepSeek 试点的逐回合轨迹和复算报告 |
| `results/` | v0.1 规则基线 |
| `DATA.md` | 给抓取 agent 的采集说明（中英文、多平台、脱敏） |

## 数据与隐私

- 原文、作者哈希、id 对照表不进仓库（`.gitignore` 已拦截 `data/` 和所有 `.parquet`）。
- 只有脱敏目录可以送进大模型接口；`label_stance.py` 会拒绝未脱敏的目录。
- 能提交的只有每个事件的 `event.yaml`、`acceptance.json`、`deidentify_report.json`。

## 与方案文档不同的地方

- 变点扫描用按帖子数加权的局部两样本扫描，不是 Dm-BOCD。
- 多重检验：每回合 3 次审计检验的硬预算，p 值按预算做 Bonferroni 校正；e 值只报告，不参与判定。
- 真实背景上的回合是半合成的：背景真实，效应是注入的。
- 提示词是英文的，对所有被比较的模型保持一致。
