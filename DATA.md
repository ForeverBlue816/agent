# 数据采集说明

目标：用真实讨论流替换模拟的背景流，每个事件一个文件夹。
只采公开数据。不进私有群组，不抓需要登录才能看的内容，遵守各数据源的条款和速率限制。
作者标识在入库时做加盐 SHA-256 哈希，不保存显示名。

## 每个事件文件夹的内容

```
data/<事件简称>/
  event.yaml        # 元数据，见下
  posts.parquet     # 每条帖子或评论一行
  news.jsonl        # 同期带时间戳的新闻条目
  gold_sample.csv   # 之后生成：抽出来做人工立场标注的 post_id 列表
```

`posts.parquet` 的列：

| 列名 | 类型 | 说明 |
|---|---|---|
| post_id | str | 平台原始 id |
| platform | str | reddit / bluesky / telegram |
| thread_id, parent_id | str | 回复结构；顶层帖的 parent_id 为空 |
| author_hash | str | 账号 id 的加盐哈希 |
| created_utc | int | 秒 |
| text | str | 原始文本，不做清洗 |
| lang | str | 有则填 |
| score, n_replies, n_reposts | int | 平台提供的互动数据 |
| author_first_seen_utc | int | 该作者在所采社区内最早一条帖子的时间（自行计算） |
| author_created_utc | int 或空 | 账号注册时间，平台提供才填 |
| community | str | 子版块 / 频道 / feed |

`event.yaml` 的字段：`topic_entity`、`aliases`（列表）、`communities`、`window_start_utc`、`window_end_utc`、
`candidate_triggers`（列表，每项含 time_utc、description、source_url）、
`expected_type`（shock / viral / campaign / null / multi-trigger / unknown）、`notes`。

`news.jsonl` 的字段：`news_id`、`published_utc`、`title`、`source`、`url`、`on_topic`（布尔，之后再填）。

## 每个事件的规模

- 时间窗至少 14 天，疑似转折点落在中间三分之一。窗口之前再多采 14 天作为用户历史（区分老用户和新涌入用户要用）。
- 窗口内至少 20,000 条帖子；在候选转折点两侧都发过帖的作者至少 500 人。
- 数量目标：试点 10 个事件，论文 30–50 个。

## 选哪些事件

1. 有精确时间戳的外部触发事件（法院裁决、召回公告、官方声明、财报电话会）。
2. 由某条帖子或讨论串引发、而非由新闻引发的事件。
3. 同一话题下没有已知事件的平静时段（空窗口），数量与第 1 类相当。
4. 两个触发事件相隔只有几小时的时段。
5. 2026 年年中之后的事件，这样被评测的模型不可能从训练数据里知道结果。
6. 有公开记录的协同操纵行动，仅当存在带标签的公开数据集时才采。

## 数据源

| 数据源 | 用途 | 获取方式 |
|---|---|---|
| Reddit（经 Arctic Shift） | 主要背景流，有完整历史 | 月度全量包（种子下载）、按子版块的下载工具，或 arctic-shift.photon-reddit.com 的 API；代码在 github.com/ArthurHeitmann/arctic_shift |
| Bluesky | 近期事件（晚于模型知识截止日） | Jetstream WebSocket 实时采集（无需 key）；历史数据用 Jetstream 回放或公开的 firehose 存档 |
| Telegram 公开频道 | 跨平台测试集 | 官方 API 的客户端库，只采公开频道 |
| GDELT | `news.jsonl` | 按实体和日期范围查询 |
| 维基百科"新闻动态"页 | `event.yaml` 里的候选触发事件 | 按日期查 |

v0 不采：X 和微博（没有开放的批量访问）。

## 爬取 agent 的逐事件流程

1. 确定话题实体、别名、社区和时间窗，写 `event.yaml`。
2. 把所选社区在"时间窗 + 前置 14 天"内的全部帖子和评论拉下来。采集时不要按关键词过滤，保留整个社区的流。
3. 事后标记切题帖子：关键词或别名命中，加上讨论串归属（切题帖子下面的回复也算切题）。
4. 哈希作者，计算 `author_first_seen_utc`，写 `posts.parquet`。
5. 拉取同期关于该实体及别名的新闻；另外每天再拉 20 条报道量最大的无关头条，作为干扰项。
6. 输出一份小结：每小时发帖量曲线、两侧都活跃的作者数、被删除或移除帖子的比例。

## 人工标注（任何真实数据结果的前提）

对话题实体的立场，三档。每个事件抽 300 条（按天分层），两名标注者，报告一致性。
带审计的显著性检验抽取的金标就来自这里。

## 开始之前要确认

各数据源当前对研究用途和再分发的条款。发布时只放帖子 id 和派生统计量，不放原文。
