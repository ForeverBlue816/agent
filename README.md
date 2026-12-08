# 舆论转折归因 agent：试点代码 (v0)

这个仓库是项目第 0–1 步的代码：统计检验的仿真、两个工具、合成沙盒、规则脚本基线，以及一个可以接任何模型的 agent 循环。

**当前状态：试点。** 沙盒完全是模拟的，只用来在真实数据到位之前测试工具、评分和 agent 循环。在它上面的成绩不能说明真实社交媒体上的情况。已经跑完的结果见 `RESULTS.md`，还没有任何大模型跑过。

## 你现在要做的事

### 第 1 步：准备环境（5 分钟）

```bash
git clone https://github.com/ForeverBlue816/agent && cd agent
pip install -r requirements.txt
python scripts/run_agent.py --scripted --n-per-type 20 --tag selftest   # 不需要 key
```

最后一条命令输出里 `"ALL"` 的 `acc` 应该是 **0.83**。不是这个数说明环境有问题，先别往下走。

### 第 2 步：冒烟测试 DeepSeek（5 个回合）

```bash
export DEEPSEEK_API_KEY=你的key
python scripts/run_agent.py --model deepseek-v4-pro --limit 5 --tag smoke
```

通过标准：`errors` 为 0，`no_answer_rate` 为 0，`mean_tool_calls` 大于 0。

这条调用路径我没有对着真实接口测过，可能遇到的问题：

| 现象 | 处理 |
|---|---|
| 报错里提到 `reasoning_content` | 命令后面加 `--drop-reasoning` |
| 模型名不存在 | 换成 `deepseek-v4-flash`，或查 DeepSeek 文档里当前的模型名 |
| `no_answer_rate` 大于 0 | 模型没有调用 `submit_verdict`，把 `--max-turns` 加到 16 再试 |
| 限流 (429) | `--workers 1` |

冒烟测试会打印 `mean_prompt_tokens` 和 `mean_completion_tokens`，乘以 100 就是正式跑一遍的 token 量，可以据此估费用。

### 第 3 步：正式跑（三组）

```bash
# A. 非思考模式，100 回合
python scripts/run_agent.py --model deepseek-v4-pro --n-per-type 20

# B. 思考模式，100 回合 × 3 次采样（用来算 Pass^3）
python scripts/run_agent.py --model deepseek-v4-pro --thinking --n-per-type 20 --samples 3

# C. 小模型对照
python scripts/run_agent.py --model deepseek-v4-flash --n-per-type 20
```

中途断了直接重跑同一条命令，会从断点续上。

### 第 4 步：出报告并提交

```bash
python scripts/report.py                 # 生成 results/report.md
git add results && git commit -m "DeepSeek 试点结果" && git push
```

推上来之后告诉我，我来读 `results/report.md` 和逐回合的轨迹。

### 怎么读结果

规则脚本在这 100 个回合上的准确率是 0.83。重点看 `report.md` 里的四列：

| 指标 | 含义 | 规则脚本 |
|---|---|---|
| 总准确率 | 判定、时间、触发源全对 | 0.83 |
| 伪转折误归因率 | 本来没有转折，却给出了归因 | 0.00 |
| 可归因却拒答 | 本来只有一个触发源，却说"分不清" | 0.28 |
| 未做审计检验就下肯定结论 | 没调 `test_its` 就说有转折 | 0.00 |

三种可能的结果，以及各自意味着什么：

1. **DeepSeek 不超过 0.83。** 在合成沙盒上 agent 没有优势。不必调提示词，直接等真实数据。
2. **DeepSeek 明显更高，提升主要来自"可归因却拒答"下降。** 这符合预期：规则脚本读不懂新闻标题，分不出无关新闻。但这个缺口是我在沙盒里设计进去的，只能说明代码通了。
3. **DeepSeek 的"伪转折误归因率"或"未做审计就下结论"明显高于 0。** 这是方案的核心假设（大模型缺乏证伪纪律）的第一个实证信号，值得把这些回合的轨迹逐条看一遍。

另外，如果零样本总准确率已经到 0.95 以上，说明沙盒太容易，训练没有提升空间，需要先加难度。

### 同时进行的两件事

- **数据采集**：把 `DATA.md` 交给你的爬取 agent，先采 10 个事件。这是整个项目的关键路径，合成沙盒上的任何结果都替代不了它。
- **人工立场标注**：每个事件 300 条、两人标注。没有它，真实数据上的偏差校正无法进行。

## 目录

| 路径 | 内容 |
|---|---|
| `sims/` | 三组蒙特卡洛仿真（夜间稀疏离群、分类器漂移与 PPI 校正、多重检验） |
| `osa/sandbox.py` | 合成回合，五类，带真值 |
| `osa/tools.py` | `stat_falsify` 和 `audit_mechanism`，v0 |
| `osa/rule_baseline.py` | 规则脚本基线 |
| `osa/agent.py` | agent 循环、提示词、工具定义 |
| `osa/scoring.py` | 评分 |
| `scripts/run_pilot.py` | 规则基线及消融 |
| `scripts/run_agent.py` | 运行大模型 agent |
| `scripts/report.py` | 汇总对比报告 |
| `results/` | 已跑出的原始结果 |

## 任务定义

给定一个话题下一段冻结的帖子流，判定四选一：

| 判定 | 含义 |
|---|---|
| `Shift` | 真实用户的立场发生了转折，且有唯一可识别的触发源 |
| `Manipulated_Shift` | 总体均值变了，但原因是协同水军，真实用户没变 |
| `No_Shift` | 没有统计上成立的立场转折（噪声、测量假象、只有热度变化） |
| `Abstain_Confounded` | 有真实转折，但两个以上触发源时间太近，分不开 |

每个回合最多做 3 次带金标审计的显著性检验，这是 agent 需要节省的预算。

## 用开源模型跑

用 vLLM 部署后，同一个脚本换个地址即可：

```bash
export VLLM_KEY=EMPTY
python scripts/run_agent.py --base-url http://localhost:8000/v1 --api-key-env VLLM_KEY --model Qwen/Qwen3.8-27B
```

## v0 与方案文档不同的地方

- 变点扫描用的是按帖子数加权的局部两样本扫描，不是 Dm-BOCD。
- 多重检验：每回合 3 次审计检验的硬预算，p 值按预算做 Bonferroni 校正。无论 agent 怎样挑选检验对象，这个校正都有效。e 值只报告，不参与判定。
- 沙盒里的"金标"是模拟的真实立场。换成真实数据后必须是人工标注。
- 提示词是英文的。沙盒里的新闻标题和工具输出都是英文，而且提示词语言必须对所有被比较的模型保持一致。
