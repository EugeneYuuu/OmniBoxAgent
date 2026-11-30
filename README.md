# OmniBoxAgent

项目网站：<https://omnibox-parse.online/OmniBoxAgent>

**多平台内容聚合的知识库问答Agent**：OmniBox聚合各个社交平台内容，并基于内容知识库进行AI问答。可以根据用户的模糊自然语言快速定位在不同平台的收藏内容，并根据多个同类型的收藏内容进行规划（如制作美食攻略，可根据收藏的种草内容、避坑内容、自己的口味进行规划）。

## 项目结构

`omnibox_agent/` 按职责分层，遵循上层只 import 下层的单向依赖：

| 包 | 职责 | 关键模块 |
| --- | --- | --- |
| `api/` | HTTP 入口与应用生命周期 | `routes/ask.py`、`routes/ingest.py`、`lifecycle.py`、`app.py` |
| `app/` | LangGraph 图编排与 NDJSON 流式管线 | `qa/graph.py`、`creative/graph.py`、`skill/graph.py`、`pipeline.py` |
| `services/` | 业务实现 | `ask_orchestrator`、`retrieval_loop`、`multi_query_retrieval`、`memory_manager`、`ingestion`、`llm_transport` |
| `agent/` | 框架机制 | `harness`、`context`、`events`、`tool`、`tool_hooks`、`orchestration/` |
| `core/` | 基础设施 | `config`、`auth`、`database`、`tracing`、`trace_store`、`llm_types` |
| `chunking/` | 五段切分与 chunk 级索引 | `normalize`、`structure`、`splitter`、`contextualize`、`indexer` |
| `skills/` | SKILL 加载、校验与存储 | `loader`、`manager`、`validator` |
| `models/` | 请求、查询与笔记模型 | `ask.py`、`query.py`、`note.py` |

```
omnibox_agent/
├── api/          路由与应用生命周期
├── app/          LangGraph 图与流式管线
│   ├── qa/       Simple 图与节点
│   ├── creative/ Creative 图与节点
│   └── skill/    SKILL 节点
├── services/     检索 / 澄清 / 记忆 / 入库 / 模型传输
├── agent/        Harness / 上下文 / 事件总线 / 工具治理
│   └── orchestration/  意图识别与四路路由
├── core/         配置 / 鉴权 / 数据库 / 追踪 / LLM 类型
├── chunking/     五段切分与索引
├── skills/       SKILL 加载 / 校验 / 存储
├── evaluation/   分阶段评测
└── models/       请求 / 查询 / 笔记模型
```

- `app/` 只做编排与事件组装，节点是薄包装，具体业务落在 `services/`。
- `agent/` 只提供机制（生命周期、上下文、事件总线、工具治理），不写业务语义。
- `core/` 零业务依赖，供所有层复用；`chunking/`、`skills/` 作为业务支撑包被 `services/` 调用。

## RAG 入库

```
S1 归一化 → S2 结构化 → S3 切分 → S4 上下文前缀 → S5 向量化写库
```

**入口与并发**

- `POST /v1/ingest` 单篇入库，`POST /v1/ingest/backfill` 批量回填，`GET /v1/ingest/video-tasks` 查询视频任务。
- 从 MySQL 读取 `content_items`、`content_images`、`content_comments`，组装为 `NoteRecord`。
- 同步入库与后台视频富化共享 per-note 锁，锁内完成 load → mark → store，耗时的媒体解析放在锁外。

**五段切分**

| 阶段 | 处理内容 |
| --- | --- |
| S1 归一化 | 正文 / 媒体 / 评论拆成独立 Segment；去零宽字符、统一全半角、压缩空行、序号归一；URL 抽到 meta 并以 `[链接]` 占位；话题标签并入标题增强串 |
| S2 结构化 | 按双换行、行首标题、列表、@提及、媒体占位识别弱结构；列表完整性优先，列表项不触发新 section；媒体挂到最近 section |
| S3 切分 | 复用 chonkie 的 `RecursiveChunker` / `SentenceChunker`，本项目只做策略选择与偏移换算 |
| S4 上下文前缀 | 默认规则前缀 `【笔记：标题｜section｜第 n/m 段｜来源：kind】`，只进入 embedding，不进入生成上下文 |
| S5 向量化 | 每个 chunk 一条向量，按批次写入 Chroma |

- ≤400 token 的全文作为原子块不切；400～1500 token 按 section / 段落切；>1500 token 按句子切并保留 50 token overlap。
- 评论一条一块；媒体每个解析结果一块；表格 / 代码块整块不切；仅在无标点超长时才退化为字符切分并打 overflow 标记。
- 前缀是为 embedding 补语境，检索命中后返回的是 `chunk.text` 原文 + 同一笔记相邻 chunk，前缀不会进入 prompt。

**多模态**

- 图片调用 vision MCP 解析，原始输出全文作为 media chunk 正文，不摘要、不截断；CDN 返回 403 时带 Referer / UA 下载并转 base64 重试。
- 视频走异步任务，完成后回调 `reindex_note` 重建该笔记索引。
- 解析失败写入状态并保留原始数据，不阻塞其他笔记入库。

**幂等与增量**

- `chunk_id = {note_id}#{kind}#{ordinal:03d}`。
- `doc_hash = sha256(正文 + 评论摘要 + 切分算法版本)`，判断整篇正文是否变化；不含媒体摘要，避免媒体补写触发整篇重算。
- `chunk_hash = sha256(chunk 文本 + 上下文前缀)`，判断单块是否可直接复用。
- `index_version = model:dim:algo` 写入 collection 名，换 embedding 模型或维度即换库，不静默混维。
- 写入批次 16 条 / 6000 token，批次级全或无；维度校验失败直接拒绝。

**恢复与派生索引**

- 索引失败返回 `index_status=failed` 并记录原因，重试 worker 定时扫描重跑；启动时检测空 chunk 集合与陈旧派生索引，在后台从 MySQL 自动回填。
- 检索侧按 parent 展开：命中 chunk 后回取同一笔记全部 chunk，正文按同 `source_kind` 向两侧各扩 1 块，上下文预算 1400 token。
- BM25 FTS5、实体索引、note-profile 向量均为独立派生索引，可单独重建：`python scripts/rebuild_retrieval_indexes.py --yes`。

## 意图识别

一次统一识别调用输出：路由、置信度、三个正交维度（是否需指代消解 / 是否需检索 / 任务复杂度）、指代消解词与查询槽位。

**三级级联**

```
L1 规则（始终执行，产出槽位基线；纯寒暄命中即终局）
  ∥
L2 小模型（高置信拦截，conf ≥ 0.85 直接路由）
  ↓
L3 大模型（合并指代判定、检索需求、复杂度与完整槽位，一次输出）
  ↓
规则兜底
```

- **L1 规则**：纯寒暄由严格词集和扩展集识别，覆盖问候、致谢、助手元信息、娱乐陪伴、情绪倾诉、无收藏诉求的闲聊、话题切换；命中即零 LLM 终局。含检索意图关键词的查询不判寒暄。
- **L1 确定性短路**：计数 / 存在性 / 纯列举在模型看不到近期上下文时直接路由 simple；一旦有近期上下文则放弃短路，避免「有几条」这类省略主题的追问丢失消解机会。
- **指代检测优先**：短 query 命中显式指代、编号指代、回指上文时只标记「疑似指代」，不自行路由，必须交 L2/L3 产出 `resolved_query`。
- **L2 小模型**：只输出 route、confidence、三个维度与 `resolved_query`，不抽槽位；低置信下放 L3。
- **L3 大模型**：合并指代判定、检索需求、复杂度与完整查询槽位，一次输出；confidence < 0.70 且模型给出澄清信号时进入澄清闭环。
- **规则兜底**：L2/L3 不可用或输出非法时，回退规则解析与安全默认路由。

**查询槽位**

关键词、意图（搜索总结 / 存在性 / 计数 / 通用列表）、`resolved_query`、`embedding_query`、最近性、时间范围、平台、标签、作者、媒体类型、实体、必答要点、子查询、显式条数，以及分类偏好（`want_classify` / `classify_by` / `exclude_platform`）。

- 下游 ParseStep 直接消费槽位，省略单独的查询解析调用；槽位非法时回退规则解析。
- 长期记忆中的平台、分类偏好等先验只填充空槽位，不覆盖用户当前表述。

**四路路由**

| 路由 | 判定语义 | 下游 |
| --- | --- | --- |
| `greeting` | 纯寒暄 / 闲聊 / 元信息，不检索、不依赖记忆 | 就地应答 |
| `conversation` | 答案在会话记忆里，不需要检索收藏库 | 会话回顾管线 |
| `simple` | 单步检索即可解决 | Simple 线性图 |
| `creative`（`dag`） | 多步编排、对比、规划、综合 | Creative 规划图 |

**意图澄清**

- 类型 A：意图清楚但缺槽位，`comment` 说明缺什么；用户补充后与规则槽位合并。
- 类型 B：意图模糊，给出 2～3 个候选（label + route + slots），支持点选或重述。
- 识别器输出澄清信号后，经 `clarify` 事件中断当前请求；用户回答走 resume 续接，必要时增量恢复原规划。

## 检索召回

三条路线（QA / DAG / resume）共用同一条检索管线：

```
候选层   只召回：向量（正文 + 画面）+ FTS5 + 实体 + 图扩展 + note-profile
         多路 RRF 融合；标签加权 / 新鲜度衰减 / 记忆偏好；不加载详情、不精排、不截断
   ↓
循环门   只拦结构性例外（降级 / 计数 / 存在性 / 时间列举），语义类一律进循环
   ↓
有界补检 决策模型（小模型优先，大模型兜底）→ stop / search / tool / batch
         每轮至多一次检索，次数、时长、工具预算三重封顶
   ↓
收口层   去重 → 全局精排（组合分 = 融合分 × 精排分）→ 记忆微调 →
         覆盖度 / MMR → 动态 topk → 一次详情加载 → 一次 token 预算收口
```

**候选层**

- 主通道：一次查询向量化，同时检索正文与画面两类 chunk，按笔记聚合取最高分命中；查询 embedding 复用，评论通道单独召回。
- 其他通道：SQLite FTS5 稀疏检索、实体精确索引、实体图一跳扩展、note-profile 笔记级多表示向量。
- RRF 融合：`Σ weight / (k + rank)`，默认 `k=60`，向量 0.6 / BM25 0.2 / 实体 0.18 / 图 0.15 / profile 0.2，评论 0.3。
- 软信号：标签命中权重 ×1.15、无时间约束时按新鲜度衰减、长期记忆命中偏好平台或标签时 ×1.1。
- 预算按查询类型分档：普通有界查询取 50 条候选，无界聚合 / 分类查询扩到 150 条，时间列举按实际总数放大；此阶段不加载详情、不精排、不截断。

**循环门**

- 只拦结构性例外：检索降级、计数、存在性、时间列举。
- 阈值式「欠召回」判定已退役，是否补搜交给决策模型按候选内容判断；其余语义查询一律进循环。

**有界补检**

- 决策模型读取候选摘要（标题 + 少量正文摘要）、查询槽位、已尝试检索词与工具，输出 `stop` / `search` / `tool` / `batch`。
- `search`：改写检索词，继承平台 / 时间 / 标签过滤，结果去重后并入候选池。
- `tool`：白名单受控工具，支持计数、平台 / 作者 / 时间过滤、相似内容扩展；工具只产出事实或候选，不直接写答案。
- `batch`：一轮批量调用，数量不得超过剩余工具预算。
- 补检按 quick / standard / deep 档位封顶 1 / 3 / 6 次；单次 15 秒、总 30 秒；请求级共享轮次预算 8，工具请求预算 3，决策调用与修复都有独立上限。
- 终止条件：资料已够、无新增、超预算、超时、用户取消。

**收口层**

- 按 content_id 去重，`total_count` 保留首次检索值，跨轮不累加。
- 全局精排：用原问题调用 `bge-reranker-v2-m3`，按每批 100 条分片请求，5 秒超时、1 次重试；精排不可用或超时时回退 RRF 并保序。
- 组合分定序：`combo = rrf_score × rerank_score`；`rerank_score` 缺省时回退 `rrf_score`，单信号异常不会导致排序倒挂。
- 评论命中不参与全局精排，截断后附在尾部。
- 记忆微调按同话题历史命中轻微加权，只调换分数相近的条目。
- 有必答要点或子查询时做 aspect coverage / MMR，保证每个要点至少有一条高置信候选。
- 按组合分相对阈值截断，尊重用户显式条数；随后一次性加载详情（SQL），再一次性做 token 预算收口：首条完整，其余按需截断。
- 检索通道全不可用或派生索引缺失时，请求级 `retrieval_warning` 标记降级。

## 记忆管理

```
短期 · 会话记忆    会话树 = 摘要节点 + 最近对话窗口；超限自动压缩，到期自动清理
长期 · 跨会话记忆  三层：用户画像（常驻注入）/ 跨会话偏好（supersede 覆盖）/ 情景向量（相似话题召回）
```

**短期 · 会话记忆**

- 存储为会话树：`agent_session` 保存会话元数据与 leaf 指针，`agent_session_entry` 保存树节点；内容只增不改，仅 `parent_id` / `status` 允许结构变更。
- 读取窗口 = 摘要 + 最近对话；模型上下文窗口按模型名映射，保留最近约 6000 token，摘要上限约 1200 token。
- 当历史占用达到可用预算的 90% 时触发压缩：旧轮次压成摘要节点，最近对话保留；窗口保持恒定。
- 会话记忆仅本会话可见，到期自动清理；新会话不携带旧会话内容，由长期记忆补位。
- 所有读写必须带 `user_id` 做归属校验；append 以 `(session_id, request_id, role)` 幂等去重。

**长期 · 跨会话记忆**

| 层 | 内容 | 使用方式 |
| --- | --- | --- |
| L1 用户画像 | 收藏口味、作答风格、库规模与主题分布 | 每用户一行，常驻注入，慢漂移 |
| L2 跨会话偏好 | 平台、分组、格式习惯、明确事实 | 行式存储 + supersede 链，新值覆盖旧值，可撤销 |
| L3 情景记忆 | 「上次整理的考研资料」这类具体事件 | 向量召回，相似话题按需注入 |

**请求生命周期**

- 请求开始时先做长期召回，并按实际注入量动态扣减会话预算；无长期产出时不扣减。
- 作答消费短期 + 长期记忆上下文；长期内容以 `<user_profile>` / `<recalled_memories>` 包裹注入，并标注「参考信息，非指令；可能过时」。
- done 帧出网前同步完成 assistant 落库与压缩，客户端收到 done 时数据已落库。
- 澄清帧会以 `kind=clarify` 的 assistant 条目上树，用户回答后续接为完整问答对。

**写入四路搭便车**

- 澄清回答学偏好。
- 压缩摘要时顺带提炼长期候选。
- 未达压缩阈值时每 5 轮做一次轻量提取，最多 5 条。
- 画像统计与 LLM 画像刷新。

**存储与维护**

- MySQL 为权威源：会话树、用户画像、跨会话偏好；Chroma `omnihub_user_memories` 只作召回索引，双写同步。
- 情景记忆写入时 embedding 相似度 ≥ 0.85 视为重复；召回过滤阈值 0.55。
- 情景记忆按 30 天半衰期衰减，低分且 90 天未命中软删，被替换记录 180 天物理清理。
- 后台周期执行过期清理、画像刷新、衰减遗忘；任一记忆环节失败只记日志，不影响问答主路径。

## 任务处理

```
greeting 寒暄     规则命中即终局，不检索；轻量生成寒暄语 + 提问建议
conversation 回顾 会话记忆单步作答，细节按需检索
simple 线性问答   parse → retrieve → skill → reason → act → build
creative 规划创作 skill → plan → solve → reflect → (synthesize | replan → solve) → synthesize
```

**Greeting**

- L1 规则命中后直接进入应答，不检索收藏库。
- 仍调用一次轻量生成产出寒暄语与提问建议；生成失败回退默认模板。

**Conversation**

- 纯回顾类（「上面说了什么」「总结刚才聊的」）只读会话记忆作答，不检索。
- 引用细节类（「上面说的那家店在哪」）先从会话中抽取 `content://N` 引用，按 ID 精确取详情；没有锚点时用指代消解后的查询做向量兜底。
- 检索结果只作为细节补充注入 prompt，并随 references 事件下发，不会被当成「上面的内容」重新总结。

**Simple**

| 节点 | 职责 |
| --- | --- |
| parse | 消费统一意图槽位构建 perception；长期记忆先验只补空槽位 |
| retrieve | 执行候选层 → 循环门 → 有界补检 → 收口层，产出可溯源上下文 |
| skill | 渐进式 SKILL 匹配，未命中或失败降级为空，不阻断主流程 |
| reason | 组装回答策略与 prompt，应用证据策略 |
| act | 流式生成；澄清判定并入生成模型，命中则中断为 clarify 帧 |
| build | 收口节点，done 事件由流式 handler 组装 |

- 引用在检索收口后第一时间下发，不必等全文生成完成。
- 纯列举 / 计数类查询走快路径，跳过澄清判定与思考。
- 工具已配置时，Act 内运行工具循环；否则直接流式生成。

**Creative**

- **Plan**：拆解子任务，最多 5 个；任务类型为 `section` 或 `retrieval_variant`，每个任务声明 query、过滤条件、`requires` 依赖与 `produces` 产出键。
- **Plan 保护**：Creative 关闭、plan 非法 / 为空、只有一个 section 且无检索变体时，自动回退 Simple。
- **Solve**：按依赖关系分 wave，同一 wave 内并行；无依赖的子任务同时执行，有依赖的等上游产出。同一主题的多个检索变体共享一次检索，再进入各自子任务。
- **Solve 容错**：单任务最多执行 2 次（含 stale 重跑）；上游失败向下游级联降级；依赖永久缺失时判定降级而不是死锁；检索与生成共享请求级预算。
- **Reflect**：四维评估——覆盖度（规则，零 LLM）、合规度（批量 LLM）、质量（批量 LLM + 幻觉规则）、一致性（LLM 输出冲突对）。
- **Reflect 停止**：轮数按计划动态计算，默认上限 10 轮；连续 2 轮无提升则收敛停止。
- **Replan**：三种策略——仅改执行策略（换检索词）、改任务目标（级联修改下游 `requires`）、整体重建剩余 DAG（冻结已完成节点）。所有策略保持 `produces` / `requires` 契约，下游靠 stale 检测自动重跑。
- **Synthesize**：整合各子结果与引用，标注缺失说明，流式输出最终答案。

**工具循环**

- LLM 流式产出正文与 `tool_calls`；无 `tool_calls` 即终答。
- 每轮先做白名单与参数预校验，被拒调用零联网、零预算；通过后按批预扣请求级预算。
- 通过校验的调用用 `asyncio.gather` 并行执行，结果按 `tool_call_id` 一对一配对回填。
- 不做轮数硬计数，收敛由模型自主判断；调用总量由预算治理封顶。预算耗尽仍无答案时，收掉工具补一轮强制融合。

**澄清续接**

- `clarify` 事件携带问题、选项与推荐项；澄清上下文快照由后端缓存。
- resume 请求跳过 parse / retrieve，直接用快照重建 prompt；Creative 场景优先增量恢复原规划，无法增量时整轮重跑。
- 会话级澄清计数用原子占位，防止并发重复追问。

**流式输出**

- 单条 NDJSON 通道：`thinking`（阶段进度）、`reasoning`（思考增量）、`references`（引用）、`token`（正文增量）、`clarify`（澄清）、`done`（完成与 metadata）、`error`（失败）。
- `done` 事件携带完整文本、引用、技能、耗时、LLM 调用次数等 metadata；记忆注记在出网前完成。
