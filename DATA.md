# 数据采集说明（v2：中英文、多平台、带脱敏）

这份说明交给负责抓取的 agent 执行。目标是用真实讨论流替换合成沙盒，让大模型的测试在抓取的数据上进行。

## 0. 这批数据要做两件事

| 用途 | 需要什么样的时间窗 | 怎么用 |
|---|---|---|
| A. 注入背景 | **没有真实转折**的平静时段 | 在真实背景上注入五类情景，真值确定（`osa/realbg.py`） |
| B. 真实事件 | 有精确时间戳触发事件的时段 | 不注入，直接评测，真值来自外部记录和人工标注 |

两类都要采。A 类决定能不能训练和大规模评测，数量要求更高。

## 1. 硬性规则

- 只采公开数据。不登录，不用 cookie，不逆向签名或绕过反爬，不进私有群组。
- 遵守各平台条款和速率限制；每个平台开始前先确认它当前对研究用途的条款。
- 作者标识在抓取时就做加盐哈希，原始用户名不落盘。
- 采完必须跑二次脱敏（第 6 节），**只有脱敏目录可以用于实验或送进大模型接口**。
- 原文、作者哈希、id 对照表一律不进任何仓库。能提交的只有：`event.yaml`、`acceptance.json`、`deidentify_report.json` 和汇总统计。

## 2. 选哪些事件

必须满足：

1. **与被评测的模型和 AI 公司无关。** 不要选 DeepSeek、OpenAI、Qwen 等模型发布或相关政策事件。
2. **中文和英文社区都有讨论。** 例如跨国消费品召回、国际体育赛事的争议判罚、全球发售的游戏或影视作品、国际组织或大公司的公告。
3. **至少出现在 3 个平台上。**
4. **发生在 2026 年年中之后**，被评测模型不可能从训练数据里知道结果。
5. 触发事件有可核实的精确时间（到小时），并附来源链接。

每个事件配一个**同话题的平静时段**作为注入背景（同样的社区和关键词，前后两周没有已知事件）。

数量：试点 5 个事件 + 5 个平静时段；论文 30–50 个事件，平静时段不少于事件数。

## 3. 平台

不同平台来源的信息越多越好：同一个转折是否在多个平台同时出现，本身就是区分真实转折和单平台操纵的证据。

| 级别 | 平台 | 语言 | 获取方式 | 状态 |
|---|---|---|---|---|
| A | Reddit | 英文为主，有中文子版块 | Arctic Shift：月度数据包、按子版块下载工具、API | 已跑通（`data_pipeline/arctic.py`） |
| A | Hacker News | 英文 | Algolia 搜索接口，无需 key | 参考实现已写（`data_pipeline/hackernews.py`），未实测 |
| A | Bluesky | 英文为主，有中文用户 | Jetstream 回放或公开的 firehose 存档；帖子自带语言字段 | 待实现 |
| A | Telegram 公开频道 | 中英文 | 官方 API 的客户端库，只采公开频道 | 待实现 |
| A | Mastodon 等联邦宇宙实例 | 中英文 | 各实例的公共时间线和话题标签接口 | 待确认各实例政策 |
| A | V2EX | 中文 | 官方 API | 待确认 |
| A | PTT | 繁体中文 | 公开网页版 | 待确认 |
| B | YouTube 评论 | 中英文 | 官方 Data API，需申请 key，有配额 | 可选 |
| C | 微博、知乎、小红书、抖音、X、B 站评论 | — | 需要登录或接口带签名校验 | **不抓**；只用已公开发布的研究数据集 |

中文的开放数据比英文少得多。如果某个事件的中文切题帖达不到 3,000 条，如实报告，不要用 C 级平台凑数。

**新平台的适配器只需要做一件事**：产出与下面第 4 节字段一致的行。`data_pipeline/hackernews.py` 是参考写法。

## 4. 每个事件目录

```
data/<事件简称>/            # 原始采集目录，只留在本地
  event.yaml
  posts.parquet
  news.jsonl
  raw/
data/<事件简称>_deid/       # 脱敏目录，实验只用这个
  event.yaml  posts.parquet  news.jsonl
  deidentify_report.json  acceptance.json
  stance.parquet            # 立场标注
```

`posts.parquet` 的列：

| 列名 | 说明 |
|---|---|
| post_id, thread_id, parent_id | 平台 id 加平台前缀（如 `hn_123`）；脱敏后变为哈希 |
| platform | reddit / hackernews / bluesky / telegram / mastodon / v2ex / ptt / youtube |
| community | 子版块、频道、实例或看板 |
| author_hash | 加盐 SHA-256；已注销账号留空 |
| created_utc | 秒 |
| text | 原始文本，不清洗（脱敏在后面做） |
| lang | zh / en / other；平台不提供时留空，脱敏脚本会自动判别 |
| score, n_replies, n_reposts | 平台提供的互动数据 |
| author_first_seen_utc | 该作者在所采数据内最早一条帖子的时间 |
| author_created_utc | 账号注册时间；平台不提供则留空 |
| on_topic | 是否切题 |

`event.yaml`：`topic_entity`、`aliases`（**中英文别名都要列**）、`communities`、`languages`、`window_start_utc`、`window_end_utc`、`pre_window_days`、
`candidate_triggers`（time_utc、description、source_url）、`expected_type`（shock / viral / campaign / null / multi-trigger）、`notes`。

`news.jsonl`：`news_id`、`published_utc`、`title`、`source`、`url`、`on_topic`、`lang`。中英文新闻都要，另外每天 20 条无关头条作干扰项。

## 5. 流程：先探测，再全采

1. **探测（每个候选事件 10 分钟以内）**：只查每个平台、每种语言每天的切题帖数量，不下载正文。预计达不到第 7 节最低线的事件直接放弃。
2. **全采**：时间窗至少 14 天，转折点在中间三分之一；窗口前再采 14 天作为用户历史。整个社区的流都采，不按关键词过滤。
3. **评论要采全**：对时间窗内所有切题帖逐帖拉评论树。上一轮只有 8,302 条评论，是规模不够的主要原因。
4. **标记切题**：中英文别名命中，或属于切题帖下面的回复。
5. **构建** `posts.parquet`、`news.jsonl`。
6. **脱敏**（第 6 节）。
7. **验收**（第 7 节）。不达标就扩社区、扩平台，或者换事件。
8. **立场标注**：`python scripts/label_stance.py --event-dir data/<事件>_deid --provider <服务商> --model <模型>`。
9. **生成人工标注表**：从脱敏目录抽样，见第 8 节。

## 6. 脱敏

```bash
python scripts/deidentify_event.py --event-dir data/<事件> --out data/<事件>_deid
```

这一步做四件事：

- 正文里的 @用户名、u/用户名、邮箱、手机号、身份证号、IP、微信和 QQ 号、长数字串换成占位符；链接只保留域名。
- 帖子 id 换成加盐哈希。原始 id 的对照表写在原始目录的 `id_map.parquet`，只留在本地。
- 已删除帖子的占位正文清空。
- 不复制 `raw/`。

脱敏后 `deidentify_report.json` 里的 `rows_with_residual_pii` 必须是 0。

## 7. 验收口径

```bash
python scripts/validate_event.py --event-dir data/<事件>_deid
```

**是否达标以这个脚本的输出为准，不以总行数为准。** 只数时间窗内的切题帖。

| 项目 | 目标 | 最低 |
|---|---|---|
| 时间窗内切题帖数 | 20,000 | 8,000 |
| 切题帖不少于 1,500 条的平台数 | 3 | 2 |
| 双语事件：中文、英文切题帖各自的数量 | 3,000 | 如实报告 |
| 每个时间格的切题帖中位数（决定时间粒度 1、3 或 6 小时） | 30 条/小时 | 30 条/6 小时 |
| 触发点两侧都活跃的作者（前 72 小时到前 6 小时，后 48 小时内，只算切题帖） | 300 | 150 |
| 脱敏后残留个人信息的行数 | 0 | 0 |
| 双人标注完成条数 | 300 | 300 |

上一轮事件 1（DeepSeek V4.1 Flash）按这个口径的结果：切题帖 4,906、平台 1 个、两侧活跃作者 118 和 127，都不达标。

## 8. 人工标注

- 从**脱敏目录**抽 300 条切题帖（按天、按平台、按语言分层），两名标注者各标一遍。
- 立场是对 `topic_entity` 的态度：-1 反对，0 中立或无关，+1 支持。
- 中文帖由中文母语者标，英文帖由英文熟练者标。
- 两份标注表都填完后，验收脚本会自动算一致性（Cohen κ，要求不低于 0.6）。

## 9. 每个事件交付什么

提交到仓库的只有三个文件：`event.yaml`、`acceptance.json`、`deidentify_report.json`。其余留在本地或内部存储。
