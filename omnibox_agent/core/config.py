"""Application configuration via environment variables / .env."""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass
class MySQLConfig:
    host: str = "127.0.0.1"
    port: int = 3306
    user: str = "omnibox_agent"
    password: str = ""
    database: str = "omnihub"

    @property
    def url(self) -> str:
        return f"mysql+pymysql://{self.user}:{self.password}@{self.host}:{self.port}/{self.database}"


@dataclass
class ChromaConfig:
    mode: str = "embedded"  # "embedded" or "http"
    persist_dir: str = "./chroma_data"
    collection_name: str = "omnihub_items"
    host: str = "127.0.0.1"
    port: int = 8000


@dataclass
class EmbeddingConfig:
    base_url: str = "https://open.bigmodel.cn/api/paas/v4"
    model: str = "embedding-3"
    dimension: int = 2048
    api_key: str = ""


@dataclass
class DefaultLLMConfig:
    """平台统一 LLM 配置（全系统唯一模型入口）。

    所有模型调用（意图识别、作答、DAG、记忆、摄取等）默认走此配置；
    仅平台内部特例（意图 L2 小模型、技能选择器）可用独立端点覆盖。
    api_key 为空 = 未配置，LLM 调用直接报错。
    """
    api_key: str = ""
    base_url: str = "https://api.siliconflow.cn/v1"
    model: str = "deepseek-ai/DeepSeek-V4-Flash"
    # Pi 式瞬态重试（对齐 PiAgent retryAssistantCall：瞬态错误分类 +
    # 指数退避有界重试；配额/鉴权类确定性错误立即失败）。仅作用于
    # stream_chat_with_tools（Agent-Reach 工具循环），且只在尚未向用户
    # 推过任何文本/思考时才重试（防重复输出）。
    transient_max_retries: int = 2
    transient_base_delay_ms: int = 1000


@dataclass
class AgentConfig:
    host: str = "0.0.0.0"
    port: int = 8100


@dataclass
class SyncConfig:
    batch_size: int = 50


@dataclass
class RetrievalConfig:
    top_n: int = 5
    # 粗召回 topk（第一阶段，向量召回）：100。这是语义相似度召回预算，
    # 决定进 RRF 融合的候选数量上限。时间列举类查询会被全库召回覆盖以保新收藏。
    candidate_n: int = 100
    recency_top_n: int = 50
    # 精召回 topk（第二阶段，排序后截取）：20~50。粗召回融合并排序后，
    # 用户未显式指定条数时按此截取进入门控/生成。用户问题自带 topk（limit_count）
    # 时优先使用用户值，覆盖本默认。
    refine_top_n: int = 20
    # Unbounded mode (used when the user did NOT ask for a specific count or
    # time window — e.g. aggregation / summary queries). Widens recall so the
    # generator can see the whole主题范畴 instead of being capped at top_n.
    unbounded_top_n: int = 100
    unbounded_candidate_n: int = 150
    # Max number of reference items shown to the user (display only; the
    # generator may receive more via the unbounded path).
    reference_display_limit: int = 20
    rrf_k: int = 60
    rrf_vector_weight: float = 0.8
    rrf_bm25_weight: float = 0.2
    # Comment supplement channel: comment vectors join the SAME retrieval
    # pipeline step as main/media, but with an INDEPENDENT top-k budget
    # (comment_candidate_n) — they are never squeezed by the primary
    # candidate_n pool. They enter RRF weighted below rrf_vector_weight and
    # marked is_comment_match, so they can supplement the candidate pool but
    # can never displace main/media matches in ranking.
    # Set RRF_COMMENT_WEIGHT=0 to disable the comment channel entirely.
    rrf_comment_weight: float = 0.3
    # 评论补充通道独立召回预算（用户指令：评论向量不要限制 top-k）。
    # 仅作 ChromaDB 查询的必要 n_results 值，不与主通道共享 top-k；
    # 命中后仍经 RRF 降权 + gate + token 预算收口。
    comment_candidate_n: int = 200
    # 默认不限制 top-k（用户指令）：无显式条数限制时按用户库全量召回。
    # 仅作 ChromaDB 查询必要的 n_results 防御上限（取 min(库向量总数, 该值)），
    # 要真正覆盖更大库就调大该值。
    retrieval_max_candidates: int = 5000
    # ── RAG 两阶段检索 · 精召回（云端 rerank，RAG_TWO_STAGE_RETRIEVAL_DESIGN.md §6）──
    # 精排开关，关闭等价老 RRF 排序；api_key 为空时检索层会短路视为 disabled。
    rerank_enabled: bool = True
    rerank_api_url: str = "https://api.siliconflow.cn"
    rerank_api_key: str = ""
    # bge-reranker-v2-m3 标准版（用户决策 2026-09-07 回退：Pro 版 10 query
    # 边界样本实测 70 条仅 1 条判定分歧且方向反向，无可度量收益，成本无差异）。
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    # 精排候选上限（自设防线值：官方未标注 documents 上限，真实约束是 TPM 计费）。
    # 门控同时要求 limit_count ≤ 该值，防止"rerank 前 100 + RRF 余量"混合序。
    rerank_max_candidates: int = 100
    # HTTP 显式超时：retrieve_pipeline 跑在 run_blocking 有界线程池（8 ticket），
    # 无超时的慢调用会占住线程位（ExecutorBusyError 风险，§4.9）。
    rerank_timeout_s: float = 5.0
    # 精排置信度阈值（relevance_score 0~1）：低于此分的候选视为与查询不相关，
    # 在收口层直接剔除——不进引用角标、不给 LLM（"低置信不召回"，用户决策）。
    # 仅对本次真正走精排的候选生效（rerank 失败回退 RRF 时无此分，fail-open
    # 保持现状）；0 = 不启用（历史行为）。
    rerank_threshold: float = 0.02
    # 精排后相对截断：即使候选都过绝对阈值（泛化 query 大量弱相关命中也会过
    # 0.02），也只保留相对最强的 top N——砍掉长尾弱相关，控制 fused/引用规模。
    # 0 = 不截断（只靠绝对阈值）。
    # ⚠️ 2026-09-07 起被 rerank_combo_cutoff 取代（组合分相对截断）：
    #   绝对阈值（0.02）在 embedding-3 窄带相似度下失效——相关 rerank 分与
    #   无关 rerank 分都被压在 0.4~0.9 且互相重叠，0.02 挡不住泛化 query 的
    #   无关尾；固定 top N 又无法随池规模自适应。保留字段仅兼容旧 env。
    rerank_keep_top_n: int = 50
    # 组合分相对截断系数（用户决策 2026-09-07，取代 rerank_threshold +
    # rerank_keep_top_n）：combo = rrf_score × rerank_score，保留
    # combo ≥ max(combo) × 该值 的候选，其余剔除。相对截断按本池最强信号
    # 自适应，5 query 实测（巴厘岛/上海面/蔚来/巴厘岛美食/塞尔达）：
    # 保留 7~16 条、无关混入 ≈ 1 条。0 = 不截断（保留全量，历史行为）。
    rerank_combo_cutoff: float = 0.10
    # 单文档送精排的字符截断，控 input_tokens 计费。
    rerank_doc_max_chars: int = 2000
    # 失败重试次数上限（指数退避）。必须严格限死——重试会让单个请求占住
    # 共享线程池 ticket 远超 rerank_timeout_s（§4.9 线程池竞争约束）。
    rerank_max_retries: int = 1
    tag_boost_factor: float = 0.15
    freshness_lambda: float = 0.01


@dataclass
class McpServerConfig:
    """Configuration for a single MCP server connection."""
    name: str = ""
    transport: str = "stdio"  # "stdio" or "sse"
    command: str = ""         # for stdio
    args: list[str] = field(default_factory=list)  # for stdio
    url: str = ""             # for sse
    env: dict[str, str] = field(default_factory=dict)  # for stdio subprocess env


@dataclass
class MCPConfig:
    """MCP client configuration -- agent connects to external MCP servers as a client."""
    enabled: bool = False
    servers: list[McpServerConfig] = field(default_factory=list)
    result_max_chars: int = 2000
    tool_timeout_s: float = 10.0


@dataclass
class CircuitBreakerConfig:
    """Per-base_url circuit breaker configuration."""
    failure_threshold: int = 5
    open_seconds: int = 30
    half_open_max_requests: int = 1
    max_breakers: int = 128


@dataclass
class IngestionConfig:
    """v4.1 Layer 0 ingestion pipeline configuration."""
    summary_budget: int = 300            # 摘要长度预算(字), 超 300 字才调 LLM 摘要
    mcp_daily_budget: int = 2000         # 每日 MCP 调用上限, 超限熔断转排队
    max_concurrent_mcp: int = 0          # MCP 并发上限；0=不限制（对齐 Pi agent-loop）
    video_poll_interval: float = 2.0     # 后台轮询间隔(秒), 任务无超时, 轮询至成功/失败
    video_max_consecutive_errors: int = 8  # 视频任务连续异常上限, 超过则放弃该任务
    index_version: str = "v4"            # 索引格式版本, 格式/模型变更时递增触发全库重建
    mcp_retry_max: int = 2              # MCP 调用重试次数(指数退避)


@dataclass
class GateConfig:
    """v4.1 Layer 2 quality gate configuration."""
    enabled: bool = True                  # Gate on/off (rollback switch)
    max_ondemand_images: int = 6         # 查询期补解析图片数上限
    refinement_min_chars: int = 300      # CRAG 知识精炼触发阈值(字)
    refinement_fallback_mode: str = "keep_full"  # 无句子通过阈值时的兜底模式
    gate_retry_max: int = 2             # 批量判定 JSON 解析失败重试次数
    # Skip the (expensive, and for very large sets useless) relevance judge
    # when the candidate set exceeds this size — keep everything and let
    # refinement + budget fit proceed (e.g. unbounded aggregation queries).
    max_judge_docs: int = 120
    # ── 评论区兜底（comment fallback drill）──
    # 用户原则：内容正文找不到问题的语义时（judge 无 relevant、仅
    # topic_relevant），再去该内容的评论向量找。0 = 关闭兜底（回滚开关）。
    comment_drill_max_items: int = 5     # 最多为前 N 条条目附评论文本
    comment_drill_max_chars: int = 400   # 每条评论文本注入截断（字符）


@dataclass
class CreativeConfig:
    """v4.1 creative task Plan-Solve-Reflect configuration."""
    mode: str = "on"                    # off / whitelist / all
    absolute_max_rounds: int = 10        # 轮数天花板
    convergence_patience: int = 2        # 连续 N 轮无改善则止损
    rerun_cap: int = 2                   # 单任务最大执行次数(含 stale 重跑)
    # solve 写章节的思考预算（token）：>0 = 预算档思考；0 = 关思考
    #（creative_solver 按此切换 thinking_budget / no_thinking）。
    # 沿革：真实案例实测思考是素材不足场景最便宜的内联防编造护栏，曾定档
    # 1024→512；2026-08-31 用户决策直接关思考（时延优先，防编造改由
    # prompt 规则与外部采纳规则承担），保留 >0 档位作回滚开关。
    solve_thinking_budget: int = 0


@dataclass
class GenerationConfig:
    """v4.1 Layer 3 generation configuration."""
    context_token_budget: int = 3000     # 检索内容注入上限（bounded 查询）
    synthesize_token_budget: int = 12000  # 合成输入上限
    # 合成输出上限（no_thinking 后无需为思考预留；6144 ≈ 万汉字级长文够用）
    synthesize_max_tokens: int = 6144
    # DAG sub-agent 单 section 详情注入上限（独立于 simple QA 的 context_token_budget，
    # 避免调大公共值波及 simple QA；配合 fit_budget top_k_complete 保前 N 条完整）
    creative_context_token_budget: int = 12000
    # Wider budget used for unbounded aggregation / summary queries so the
    # whole主题范畴 actually reaches the LLM after the gate.
    unbounded_context_token_budget: int = 12000


@dataclass
class SkillConfig:
    """SKILL 渐进式加载配置（docs/skill-support-design.md §7）。

    - enabled: 灰度开关，关闭时 skill 节点零开销降级
    - dir: 技能根目录（默认 ./skills）
    - match_mode: keyword | embedding | hybrid | llm
    - max_inject: 最多注入的技能数
    - max_instruction_chars: 所有命中技能指令（含资源）拼接后的总字符上限
    - select_top_k: Level1 收敛后送入 Level2 的候选数上限
    - similarity_threshold: Level1 余弦相似度阈值
    - allowed_source_roots: source 模式允许的源目录根（默认 [dir]）
    - admin_key: 管理侧鉴权密钥，空则写操作默认拒绝（fail-closed）
    - max_resource_chars: 单个资源文件注入上限（§4.7）
    - selector_*: Level2 LLM 仲裁规格，留空回退 evaluator
    """
    enabled: bool = False
    dir: str = "./skills"
    match_mode: str = "hybrid"            # keyword | embedding | hybrid | llm
    max_inject: int = 3
    max_instruction_chars: int = 6000     # 所有命中技能拼接后的总字符上限
    select_top_k: int = 6                 # Level2 候选数上限（= max_inject × 2）
    similarity_threshold: float = 0.5     # Level1 余弦相似度阈值
    keyword_min_hits: int = 1             # Level0 命中的最小信心下限（keyword 模式的置信保障）
    max_dep_depth: int = 5                 # 技能间依赖的最大嵌套深度（防循环/过深）
    allowed_source_roots: list[str] = field(default_factory=lambda: [])
    admin_key: str = ""                   # 管理侧鉴权密钥，空则写操作默认拒绝
    max_resource_chars: int = 2000        # 单个资源文件注入上限
    selector_model: str = ""
    selector_base_url: str = ""
    selector_api_key: str = ""


@dataclass
class CorsConfig:
    """CORS configuration (issue #11)."""
    allow_origins: list[str] = field(default_factory=lambda: ["*"])
    allow_credentials: bool = True
    allow_methods: list[str] = field(default_factory=lambda: ["*"])
    allow_headers: list[str] = field(default_factory=lambda: ["*"])


@dataclass
class RateLimitConfig:
    """API rate limiting configuration (issue #15)."""
    enabled: bool = True
    requests_per_minute: int = 60       # /v1/ask/stream 每分钟上限
    ingest_per_minute: int = 30          # /v1/ingest 每分钟上限
    admin_per_minute: int = 30           # /admin/* 每分钟上限（无 token 鉴权，靠限流兜底）


@dataclass
class PipelineConfig:
    """Pipeline budget/behavior configuration (no timeouts — not time-limited)."""
    min_query_length: int = 2
    max_sub_queries: int = 8
    max_tool_rounds: int = 3


@dataclass
class ClarifyConfig:
    """Ask 中间澄清（Clarify）机制配置（docs/clarify-mid-ask-design.md）。

    - enabled: 是否启用澄清判定（灰度开关，后端亦可通过 meta.clarifySupported
      与 X-Clarify-Enabled 请求头透传控制）
    - max_total_per_stream: 同一 Stream（同一 clarify_session_id 的整个问答链路）
      内最多允许的总澄清次数；达到上限后，无论哪个澄清点都强制兜底作答。
      （max_per_ask 为 v2 起废弃的兼容字段，不再参与上限计算）
    - max_per_phase_qa: Simple QA 管线同一澄清点（Reason 节点）内最多允许连续澄清次数
    - max_per_phase_dag: DAG/Creative 管线每个节点（Plan/Reflect/Synthesize 各算一个
      独立计数点）内最多允许连续澄清次数
    - confidence_threshold: LLM 判定置信度阈值，低于该值视为不需要澄清
    - reflect_force_*: Reflect 阶段强制澄清——replan 多轮（默认 ≥2 轮，即 round≥3，
      与 max_rounds 钳制）仍有 poor/conflicts 时绕过 confidence 门控强制触发，
      LLM 仅负责措辞；计数上限仍生效（见 judge_dag_clarification 的 forced 参数）
    """
    enabled: bool = True
    max_per_ask: int = 5                  # ← v2 起废弃：仅向后兼容旧调用方，不再参与上限计算
    max_total_per_stream: int = 5         # ← 新权威：整流上限 5
    max_per_phase_qa: int = 3             # Simple: 单节点最多 3
    max_per_phase_dag: int = 2            # DAG: plan/reflect/synthesize 各点最多2
    confidence_threshold: float = 0.6
    judge_max_tokens: int = 1024
    # Reflect 强制澄清（v3）：replan 多轮仍有 poor/conflicts 时，规则先行强制触发
    # —— 绕过 confidence 门控，LLM 只负责措辞；两层计数上限（total/phase）仍然生效
    reflect_force_enabled: bool = True
    # round N 的 reflect 发生在 N-1 次 replan 之后：3 = 严格"已重规划 2 轮"。
    # 运行时与 max_rounds 钳制（max_rounds=2 → 最后一轮 reflect 也触发；=1 → 永不触发），
    # 且下限为 2，保证零次 replan 时不追问
    reflect_force_min_rounds: int = 3
    reflect_force_on_poor: bool = True       # quality=poor 的任务 ≥1 → 触发
    reflect_force_on_conflicts: bool = True  # conflicts ≥1 → 触发（replan 修不了，交用户裁决）

    def effective_max_total(self) -> int:
        """整流上限（v2/R2 修复）：直接返回 max_total_per_stream。

        旧实现取 max(max_per_ask, max_total_per_stream)，导致收紧配置永远被旧字段
        顶回（如设 CLARIFY_MAX_TOTAL_PER_STREAM=3 仍得 5）——上限无法调小。
        """
        return self.max_total_per_stream


# 模型上下文窗口映射（保守值；未命中用 MemoryConfig.default_window_tokens）。
# 用户自带模型窗口各异，Compaction 触发与上下文预算按此映射，避免小窗口模型溢出。
MODEL_WINDOWS: dict[str, int] = {
    "glm-5": 128000,
    "deepseek-v4-flash": 384000,
    "deepseek-v4-pro": 384000,
    "deepseek-ai/DeepSeek-V4-Flash": 384000,  # SiliconFlow 格式（统一兜底模型）
}


@dataclass
class MemoryConfig:
    """Agent 侧记忆系统（Session Tree + Compaction）配置（MEMORY_SYSTEM_DESIGN.md v1.1 §6
    + MEMORY_HARNESS_INTEGRATION_DESIGN.md V2.0 §4.2 / §13.3）。

    - enabled: ⚠️ V2.0 起默认开（原灰度默认关）；env MEMORY_ENABLED，false=部署层熔断。
    - whitelist_users: V2.0 废弃（由 flag 平台取代，§17）——读入仅记 warning，不参与判定。
    - reply_max_tokens: 必须 ≥ 生成侧 stream_chat 的 max_tokens（4096），否则回复溢出窗口。
    - keep_recent_tokens + max_summary_tokens 之和必须 < context_budget。
    - cleanup_interval_hours / cleanup_enabled: harness 托管的后台清理（§6.5 所有权）。
    - long_term_*: 长期记忆（L1 画像 / L2 偏好 / L3 向量，第二部分 §13.3）。
    """
    enabled: bool = True              # ⚠️ V2.0 默认开（原 False）；env: MEMORY_ENABLED，false=部署层熔断
    whitelist_users: list[str] = field(default_factory=list)   # 废弃：读入仅记 warning，不参与判定（§17）
    default_window_tokens: int = 384000
    reply_max_tokens: int = 4096
    reserve_tokens: int = 500
    keep_recent_tokens: int = 6000
    max_summary_tokens: int = 1200
    compact_threshold: float = 0.9
    qu_history_hours: int = 12
    cleanup_interval_hours: int = 24   # 后台清理周期（harness 托管，替代手动脚本）；load_config 中 max(1,...) 兜底
    cleanup_enabled: bool = True       # 进程内清理开关；false 时交回 cron/后端 @Scheduled 托管（§6.5）
    # —— 以下为第二部分长期记忆配置（§13.3）——
    long_term_enabled: bool = True     # env: MEMORY_LONG_TERM_ENABLED（默认开；false=部署层熔断）
    long_term_reserve: int = 800       # 注入预算（token，三层合计硬上限）
    lt_extract_interval: int = 5       # 未达压缩阈值时每 N 轮轻量提取
    lt_batch_users: int = 100          # 周期任务单批用户数

    async def is_enabled_for(self, user_id: str | None) -> bool:
        """用户级判定：薄代理 → await flag_service.is_enabled(uid, "memory_session")（§17）。

        flag 平台未落地（模块不存在）时回退 self.enabled（env kill 语义，§13.3）。
        注：flag_service.is_enabled 含 DB I/O 为 async，本代理必须 async 且调用方 await——
        直接返回协程对象会被 bool() 判恒真，导致用户级关闭静默失效。
        """
        if self.whitelist_users:
            import logging as _logging
            _logging.getLogger(__name__).warning(
                "MEMORY_WHITELIST_USERS is deprecated (V2.0, replaced by flag platform); ignored")
        try:
            from omnibox_agent.services.flag_service import is_enabled as flag_is_enabled
            return await flag_is_enabled(user_id or "", "memory_session")
        except (ImportError, ModuleNotFoundError):
            return self.enabled

    async def is_enabled_for_lt(self, user_id: str | None) -> bool:
        """长期记忆用户级判定：await flag_service.is_enabled(uid, "memory_long_term")（§17）。

        开发期 fallback:flag_service 未实现时返回 self.long_term_enabled（纯 env kill 语义）。
        """
        try:
            from omnibox_agent.services.flag_service import is_enabled as flag_is_enabled
            return await flag_is_enabled(user_id or "", "memory_long_term")
        except (ImportError, ModuleNotFoundError):
            return self.long_term_enabled

    def window_for(self, model_name: str | None) -> int:
        return MODEL_WINDOWS.get(model_name or "", self.default_window_tokens)

    def context_budget_for(self, model_name: str | None,
                           long_term_tokens: int = 0) -> int:
        """历史+摘要可占用的窗口预算 = 窗口 - 回复预留 - 安全余量 - 长期记忆实际注入（§6 / §12.3）。

        长期记忆按**实际注入**扣减（min(long_term_tokens, long_term_reserve)）：
        无长期产出时预算与会话记忆现状一致（零副作用），不是开关级全局扣减。
        """
        w = self.window_for(model_name)
        return (w - self.reply_max_tokens - self.reserve_tokens
                - min(max(0, long_term_tokens), self.long_term_reserve))

    def should_compact_at(self, model_name: str | None,
                          long_term_tokens: int = 0) -> int:
        """触发压缩的 token 阈值：context_budget × compact_threshold（含 LT 扣减，§12.3）。"""
        return int(self.context_budget_for(model_name, long_term_tokens) * self.compact_threshold)


@dataclass
class IntentRouterConfig:
    """统一意图识别器 L2 小模型层（阶段二 · 上级联 L2，技术方案 §4.2 / §12.3）。

    - enabled    : L2 级联总开关（灰度 / 事故熔断；false = 直接走 L3，等价于
                   阶段一纯 L1+L3 行为，零回归风险）。
    - model_name / base_url / api_key：L2 **系统 key** 客户端。复用 rerank 的
                   SiliconFlow key 作默认，但强制走独立客户端（不复用
                   query_understanding._call_qu_api 的硬用户-key 断言）。
    - l2_accept  : L2 接受阈值（§5.4 占位 0.85；§5.6 实证测定回填）。
                   L2 conf ≥ 此值 → 直接路由（合并 L2 route + L1 slots）；
                   否则下放 L3 完整抽取。
    - l3_accept  : L3 裁决阈值（§5.4 占位 0.70），L3 conf < 此值且模型产出澄清信号
                    （comment / candidates）时走澄清闭环（阶段三）。
    - clarify_enabled：意图识别澄清闭环总开关（阶段三 · 灰度用）。
                    false → L3 低置信也直接路由（不澄清），等价于阶段二行为。
    """

    enabled: bool = True
    model_name: str = "Qwen/Qwen3.5-4B"
    base_url: str = "https://api.siliconflow.cn/v1"
    api_key: str = ""
    l2_accept: float = 0.85
    l3_accept: float = 0.70
    clarify_enabled: bool = True


@dataclass
class ReasoningConfig:
    """模型思考流推送（二期 3.6 reasoning 事件）。"""

    stream_enabled: bool = True     # 总开关：false 时不挂回调，零事件零开销
    flush_ms: int = 200             # 合帧节流：时间窗
    flush_chars: int = 64           # 合帧节流：字符数
    max_chars: int = 8192           # 单次调用思考总量上限，超出截断置 truncated


@dataclass
class RetrievalLoopConfig:
    """P0 有界迭代检索循环调优参数（RAG-Agent三阶段升级方案 §7）。

    不设启停开关：检索循环实现后即为默认行为，回滚通过代码回滚完成（§2.5）。
    """

    max_additional_searches: int = 1        # QA / DAG 单请求补检次数上限
    resume_max_additional_searches: int = 1  # resume 场景补检上限（§8.2）
    max_results_per_search: int = 5         # 单次补检并入合并池的候选条数上限
    decision_max_tokens: int = 512          # 决策 LLM max_tokens
    # 决策模型小模型优先（用户决策 2026-09-07）：decide_next_action 先用
    # intent_router 的 4B 小模型（复用其系统 key），格式非法时回退默认大模型。
    # 决策任务（四选一动作 + 一句话改写）形态简单，实测 4B 动作一致率 87.5%。
    decision_small_model_enabled: bool = True
    per_search_deadline_s: int = 15         # 单轮（决策+检索）超时
    total_deadline_s: int = 30              # 整个循环超时
    # ⚠️ 2026-09-07 起退役（用户决策）：loop_gate_hit 不再用条数/相似度阈值，
    # 一律交 decide_next_action 的 LLM 判断召回充分性。字段保留仅兼容旧 env。
    candidate_floor: int = 3                # [已废弃] 质量门：候选数下限
    similarity_floor: float = 0.30          # [已废弃] 质量门：相似度下限
    finalize_max_items: int = 50            # 收口截断上限，约束 SQL 详情行数（§4）


@dataclass
class QueryDecompositionConfig:
    """P1 多查询召回调优参数（RAG-Agent三阶段升级方案 §16）。

    多路召回计划由调用方构造（DAG variant / P2 批次），不设前置
    "是否分解"判定调用，也不设启停开关（§2.5）。
    """

    max_subqueries: int = 3               # 并行召回池上限（含 DAG variant 池，§15.1）


@dataclass
class RetrievalToolsConfig:
    """P2 受控工具集调优参数（RAG-Agent三阶段升级方案 §17–§19）。

    不设启停开关：工具集实现后即为默认行为，回滚通过代码回滚完成（§2.5）。
    """

    request_budget_max: int = 3          # 单请求工具动作上限（RequestToolBudget，§17.1）
    governance_max_concurrent: int = 0   # 共享治理实例并发上限；0=不限制（对齐 Pi agent-loop）
    governance_daily_budget: int = 2000   # 共享治理实例日预算
    topic_boost_factor: float = 1.05     # 话题检索记忆排序微调系数（§19，软信号）
    cache_ttl_s: float = 3600.0          # 检索缓存 TTL（与 rerank 分数缓存同口径，§19）
    cache_max_entries: int = 256          # 检索缓存 key 上限


@dataclass
class AgentReachConfig:
    """Agent-Reach 外部能力工具接入配置（Agent-Reach工具接入技术方案 §2.3）。

    无独立 enabled 开关——启用与否由「配置是否存在」决定：
      - mode="http" 且 base_url 非空 → Agent-Reach 网关（3 能力全支持）
      - mode="exa" 且 api_key 非空   → 直连 Exa（仅 search，零网关）
      - mode="cli"                   → 本机直连平台 CLI（无网关）：
        bili-cli（详情/搜索）；search/fetch 走 Exa——有 api_key
        走官方 REST，无 key 走 Exa 官方 MCP 免key端点（全功能零 key 可用）
      - 其余（mode 空/未知/凭据缺）  → 未启用，Act 不挂 tools，零行为变化

    一切数值参数均为初始值，上线后经 ask_trace + journalctl 观测，
    用真实案例多组对照修订（方案 §0 参数口径）。
    """

    mode: str = ""                       # "" | "http" | "exa" | "cli"
    base_url: str = ""                   # mode=http：Agent-Reach 网关（POST {base}/v1/{action}）
    api_key: str = ""                    # Exa API key：mode=exa 必需；mode=cli 可选
    #                                    （有走官方 REST，无走免key MCP 端点）
    bili_bin: str = "bili"               # mode=cli：bili-cli 可执行（PATH 名或绝对路径）
    timeout_s: float = 8.0               # 单次外部调用超时（http 走 httpx.Timeout；
    #                                      cli 子进程超时在 client 内转 RuntimeError）
    max_results: int = 5                 # search 默认返回条数（上限 10）
    result_max_chars: int = 400          # 单条结果注入字符上限
    max_total_chars: int = 2000          # 单次工具调用注入总字符上限
    governance_max_concurrent: int = 0   # 独立治理实例并发上限；0=不限制（对齐 Pi agent-loop）
    governance_daily_budget: int = 200   # 独立治理实例日预算（外部计费 + 平台频率保护）
    request_budget: int = 8              # 作答工具循环专属请求级预算（与检索工具预算
    #                                      分离：实测单请求最坏 7 fetch + 1 amap，
    #                                      成本兜底在治理日预算 200）
    amap_key: str = ""                   # 高德 Web服务 key：非空即挂 agent_reach_amap
    #                                    （POI 位置搜索，与 mode 正交，无免key通道）


@dataclass
class Config:
    mysql: MySQLConfig = field(default_factory=MySQLConfig)
    chroma: ChromaConfig = field(default_factory=ChromaConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    default_llm: DefaultLLMConfig = field(default_factory=DefaultLLMConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    sync: SyncConfig = field(default_factory=SyncConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    mcp: MCPConfig = field(default_factory=MCPConfig)
    circuit_breaker: CircuitBreakerConfig = field(default_factory=CircuitBreakerConfig)
    cors: CorsConfig = field(default_factory=CorsConfig)
    rate_limit: RateLimitConfig = field(default_factory=RateLimitConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
    fingerprint_salt: str = "omnihub-ask-agent-v1"
    ingestion: IngestionConfig = field(default_factory=IngestionConfig)
    gate: GateConfig = field(default_factory=GateConfig)
    creative: CreativeConfig = field(default_factory=CreativeConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    clarify: ClarifyConfig = field(default_factory=ClarifyConfig)
    skills: SkillConfig = field(default_factory=SkillConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    reasoning: "ReasoningConfig" = field(default_factory=lambda: ReasoningConfig())
    retrieval_loop: "RetrievalLoopConfig" = field(default_factory=lambda: RetrievalLoopConfig())
    query_decomposition: "QueryDecompositionConfig" = field(default_factory=lambda: QueryDecompositionConfig())
    retrieval_tools: "RetrievalToolsConfig" = field(default_factory=lambda: RetrievalToolsConfig())
    intent_router: "IntentRouterConfig" = field(default_factory=IntentRouterConfig)
    agent_reach: "AgentReachConfig" = field(default_factory=lambda: AgentReachConfig())


def load_config() -> Config:
    """Load configuration from environment variables."""
    return Config(
        mysql=MySQLConfig(
            host=os.getenv("MYSQL_HOST", "127.0.0.1"),
            port=int(os.getenv("MYSQL_PORT", "3306")),
            user=os.getenv("MYSQL_USER", "omnibox_agent"),
            password=os.getenv("MYSQL_PASSWORD", ""),
            database=os.getenv("MYSQL_DATABASE", "omnihub"),
        ),
        chroma=ChromaConfig(
            mode=os.getenv("CHROMA_MODE", "embedded"),
            persist_dir=os.getenv("CHROMA_PERSIST_DIR", "./chroma_data"),
            collection_name=os.getenv("CHROMA_COLLECTION_NAME", "omnihub_items"),
            host=os.getenv("CHROMA_HOST", "127.0.0.1"),
            port=int(os.getenv("CHROMA_PORT", "8000")),
        ),
        embedding=EmbeddingConfig(
            base_url=os.getenv("EMBEDDING_BASE_URL", "https://open.bigmodel.cn/api/paas/v4"),
            model=os.getenv("EMBEDDING_MODEL", "embedding-3"),
            dimension=int(os.getenv("EMBEDDING_DIMENSION", "2048")),
            api_key=os.getenv("EMBEDDING_API_KEY", ""),
        ),
        default_llm=DefaultLLMConfig(
            api_key=os.getenv("DEFAULT_LLM_API_KEY", ""),
            base_url=os.getenv("DEFAULT_LLM_BASE_URL", "https://api.siliconflow.cn/v1"),
            model=os.getenv("DEFAULT_LLM_MODEL", "deepseek-ai/DeepSeek-V4-Flash"),
            transient_max_retries=int(os.getenv("DEFAULT_LLM_TRANSIENT_MAX_RETRIES", "2")),
            transient_base_delay_ms=int(os.getenv("DEFAULT_LLM_TRANSIENT_BASE_DELAY_MS", "1000")),
        ),
        agent=AgentConfig(
            host=os.getenv("AGENT_HOST", "0.0.0.0"),
            port=int(os.getenv("AGENT_PORT", "8100")),
        ),
        sync=SyncConfig(
            batch_size=int(os.getenv("VECTOR_SYNC_BATCH_SIZE", "50")),
        ),
        retrieval=RetrievalConfig(
            top_n=int(os.getenv("RETRIEVAL_TOP_N", "5")),
            candidate_n=int(os.getenv("RETRIEVAL_CANDIDATE_N", "100")),
            recency_top_n=int(os.getenv("RECENCY_TOP_N", "50")),
            refine_top_n=int(os.getenv("RETRIEVAL_REFINE_TOP_N", "20")),
            unbounded_top_n=int(os.getenv("RETRIEVAL_UNBOUNDED_TOP_N", "100")),
            unbounded_candidate_n=int(os.getenv("RETRIEVAL_UNBOUNDED_CANDIDATE_N", "150")),
            reference_display_limit=int(os.getenv("RETRIEVAL_REFERENCE_DISPLAY_LIMIT", "20")),
            rrf_k=int(os.getenv("RRF_K", "60")),
            rrf_vector_weight=float(os.getenv("RRF_VECTOR_WEIGHT", "0.6")),
            rrf_bm25_weight=float(os.getenv("RRF_BM25_WEIGHT", "0.4")),
            rrf_comment_weight=float(os.getenv("RRF_COMMENT_WEIGHT", "0.3")),
            comment_candidate_n=int(os.getenv("RETRIEVAL_COMMENT_CANDIDATE_N", "200")),
            retrieval_max_candidates=int(os.getenv("RETRIEVAL_MAX_CANDIDATES", "5000")),
            # RAG 精召回（rerank）：api_key 优先读 SILICONFLOW_API_KEY（与
            # SiliconFlow 官方变量名对齐），也可用 RERANK_API_KEY 显式覆盖。
            rerank_enabled=os.getenv("RERANK_ENABLED", "true").lower() == "true",
            rerank_api_url=os.getenv("RERANK_API_URL", "https://api.siliconflow.cn"),
            rerank_api_key=os.getenv("RERANK_API_KEY") or os.getenv("SILICONFLOW_API_KEY", ""),
            rerank_model=os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3"),
            rerank_max_candidates=int(os.getenv("RERANK_MAX_CANDIDATES", "100")),
            rerank_timeout_s=float(os.getenv("RERANK_TIMEOUT_S", "5.0")),
            rerank_threshold=_parse_float_env(os.getenv("RETRIEVAL_RERANK_THRESHOLD"), 0.02),
            rerank_keep_top_n=int(os.getenv("RERANK_KEEP_TOP_N", "50")),
            rerank_combo_cutoff=_parse_float_env(os.getenv("RERANK_COMBO_CUTOFF"), 0.10),
            rerank_doc_max_chars=int(os.getenv("RERANK_DOC_MAX_CHARS", "2000")),
            rerank_max_retries=int(os.getenv("RERANK_MAX_RETRIES", "1")),
            tag_boost_factor=float(os.getenv("TAG_BOOST_FACTOR", "0.15")),
            freshness_lambda=float(os.getenv("FRESHNESS_LAMBDA", "0.01")),
        ),
        mcp=MCPConfig(
            enabled=os.getenv("MCP_ENABLED", "false").lower() == "true",
            servers=_parse_mcp_servers(os.getenv("MCP_SERVERS", "")),
            result_max_chars=int(os.getenv("MCP_RESULT_MAX_CHARS", "2000")),
            tool_timeout_s=float(os.getenv("MCP_TOOL_TIMEOUT_S", "10.0")),
        ),
        circuit_breaker=CircuitBreakerConfig(
            failure_threshold=int(os.getenv("CB_FAILURE_THRESHOLD", "5")),
            open_seconds=int(os.getenv("CB_OPEN_SECONDS", "30")),
        ),
        cors=CorsConfig(
            allow_origins=_parse_cors_origins(os.getenv("CORS_ALLOW_ORIGINS", "*")),
            allow_credentials=os.getenv("CORS_ALLOW_CREDENTIALS", "true").lower() == "true",
            allow_methods=_parse_list_env(os.getenv("CORS_ALLOW_METHODS", "*")),
            allow_headers=_parse_list_env(os.getenv("CORS_ALLOW_HEADERS", "*")),
        ),
        rate_limit=RateLimitConfig(
            enabled=os.getenv("RATE_LIMIT_ENABLED", "true").lower() == "true",
            requests_per_minute=int(os.getenv("RATE_LIMIT_RPM", "60")),
            ingest_per_minute=int(os.getenv("RATE_LIMIT_INGEST_RPM", "30")),
            admin_per_minute=int(os.getenv("RATE_LIMIT_ADMIN_RPM", "30")),
        ),
        pipeline=PipelineConfig(
            min_query_length=int(os.getenv("PIPELINE_MIN_QUERY_LENGTH", "2")),
            max_sub_queries=int(os.getenv("PIPELINE_MAX_SUB_QUERIES", "8")),
            max_tool_rounds=int(os.getenv("PIPELINE_MAX_TOOL_ROUNDS", "3")),
        ),
        skills=SkillConfig(
            enabled=os.getenv("SKILL_ENABLED", "false").lower() == "true",
            dir=os.getenv("SKILL_DIR", "./skills"),
            match_mode=os.getenv("SKILL_MATCH_MODE", "hybrid"),
            max_inject=int(os.getenv("SKILL_MAX_INJECT", "3")),
            max_instruction_chars=int(os.getenv("SKILL_MAX_INSTRUCTION_CHARS", "6000")),
            select_top_k=int(os.getenv("SKILL_SELECT_TOP_K", "6")),
            similarity_threshold=float(os.getenv("SKILL_SIMILARITY_THRESHOLD", "0.5")),
            keyword_min_hits=int(os.getenv("SKILL_KEYWORD_MIN_HITS", "1")),
            max_dep_depth=int(os.getenv("SKILL_MAX_DEP_DEPTH", "5")),
            allowed_source_roots=_parse_list_env(os.getenv("SKILL_ALLOWED_SOURCE_ROOTS", "")),
            admin_key=os.getenv("SKILL_ADMIN_KEY", ""),
            max_resource_chars=int(os.getenv("SKILL_MAX_RESOURCE_CHARS", "2000")),
            selector_model=os.getenv("SKILL_SELECTOR_MODEL", ""),
            selector_base_url=os.getenv("SKILL_SELECTOR_BASE_URL", ""),
            selector_api_key=os.getenv("SKILL_SELECTOR_API_KEY", ""),
        ),
        fingerprint_salt=os.getenv("FINGERPRINT_SALT", "omnihub-ask-agent-v1"),
        ingestion=IngestionConfig(
            summary_budget=int(os.getenv("INGESTION_SUMMARY_BUDGET", "300")),
            mcp_daily_budget=int(os.getenv("MCP_DAILY_BUDGET", "2000")),
            max_concurrent_mcp=int(os.getenv("MAX_CONCURRENT_MCP", "0")),
            video_poll_interval=float(os.getenv("VIDEO_POLL_INTERVAL", "2")),
            video_max_consecutive_errors=int(os.getenv("VIDEO_MAX_CONSECUTIVE_ERRORS", "8")),
            index_version=os.getenv("INDEX_VERSION", "v4"),
            mcp_retry_max=int(os.getenv("MCP_RETRY_MAX", "2")),
        ),
        gate=GateConfig(
            enabled=os.getenv("GATE_ENABLED", "true").lower() == "true",
            max_ondemand_images=int(os.getenv("MAX_ONDEMAND_IMAGES", "6")),
            refinement_min_chars=int(os.getenv("REFINEMENT_MIN_CHARS", "300")),
            refinement_fallback_mode=os.getenv("REFINEMENT_FALLBACK_MODE", "keep_full"),
            gate_retry_max=int(os.getenv("GATE_RETRY_MAX", "2")),
            max_judge_docs=int(os.getenv("GATE_MAX_JUDGE_DOCS", "120")),
        ),
        creative=CreativeConfig(
            mode=os.getenv("CREATIVE_MODE", "on"),
            absolute_max_rounds=int(os.getenv("ABSOLUTE_MAX_ROUNDS", "10")),
            convergence_patience=int(os.getenv("CONVERGENCE_PATIENCE", "2")),
            rerun_cap=int(os.getenv("RERUN_CAP", "2")),
            solve_thinking_budget=int(os.getenv("CREATIVE_SOLVE_THINKING_BUDGET", "0")),
        ),
        generation=GenerationConfig(
            context_token_budget=int(os.getenv("CONTEXT_TOKEN_BUDGET", "3000")),
            synthesize_token_budget=int(os.getenv("SYNTHESIZE_TOKEN_BUDGET", "15000")),
            synthesize_max_tokens=int(os.getenv("SYNTHESIZE_MAX_TOKENS", "6144")),
            creative_context_token_budget=int(os.getenv("CREATIVE_CONTEXT_TOKEN_BUDGET", "15000")),
            unbounded_context_token_budget=int(os.getenv("UNBOUNDED_CONTEXT_TOKEN_BUDGET", "12000")),
        ),
        clarify=ClarifyConfig(
            enabled=os.getenv("CLARIFY_ENABLED", "true").lower() == "true",
            max_per_ask=int(os.getenv("CLARIFY_MAX_PER_ASK", "5")),
            max_total_per_stream=int(os.getenv("CLARIFY_MAX_TOTAL_PER_STREAM", "5")),
            max_per_phase_qa=int(os.getenv("CLARIFY_MAX_PER_PHASE_QA", "3")),
            max_per_phase_dag=int(os.getenv("CLARIFY_MAX_PER_PHASE_DAG", "2")),
            confidence_threshold=float(os.getenv("CLARIFY_CONFIDENCE_THRESHOLD", "0.6")),
            judge_max_tokens=int(os.getenv("CLARIFY_JUDGE_MAX_TOKENS", "1024")),
        ),
        memory=MemoryConfig(
            enabled=os.getenv("MEMORY_ENABLED", "true").lower() == "true",
            whitelist_users=_parse_list_env(os.getenv("MEMORY_WHITELIST_USERS", "")),
            default_window_tokens=int(os.getenv("MEMORY_DEFAULT_WINDOW_TOKENS", "32768")),
            reply_max_tokens=int(os.getenv("MEMORY_REPLY_MAX_TOKENS", "4096")),
            reserve_tokens=int(os.getenv("MEMORY_RESERVE_TOKENS", "500")),
            keep_recent_tokens=int(os.getenv("MEMORY_KEEP_RECENT_TOKENS", "6000")),
            max_summary_tokens=int(os.getenv("MEMORY_MAX_SUMMARY_TOKENS", "1200")),
            compact_threshold=float(os.getenv("MEMORY_COMPACT_THRESHOLD", "0.9")),
            qu_history_hours=int(os.getenv("MEMORY_QU_HISTORY_HOURS", "12")),
            cleanup_interval_hours=max(1, int(os.getenv("MEMORY_CLEANUP_INTERVAL_HOURS", "24"))),
            cleanup_enabled=os.getenv("MEMORY_CLEANUP_ENABLED", "true").lower() == "true",
            long_term_enabled=os.getenv("MEMORY_LONG_TERM_ENABLED", "true").lower() == "true",
            long_term_reserve=int(os.getenv("MEMORY_LONG_TERM_RESERVE", "800")),
            lt_extract_interval=int(os.getenv("MEMORY_LT_EXTRACT_INTERVAL", "5")),
            lt_batch_users=int(os.getenv("MEMORY_LT_BATCH_USERS", "100")),
        ),
        reasoning=ReasoningConfig(
            stream_enabled=os.getenv("REASONING_STREAM_ENABLED", "true").lower() == "true",
            flush_ms=int(os.getenv("REASONING_FLUSH_MS", "200")),
            flush_chars=int(os.getenv("REASONING_FLUSH_CHARS", "64")),
            max_chars=int(os.getenv("REASONING_MAX_CHARS", "8192")),
        ),
        retrieval_loop=RetrievalLoopConfig(
            max_additional_searches=int(os.getenv("RETRIEVAL_LOOP_MAX_ADDITIONAL_SEARCHES", "1")),
            resume_max_additional_searches=int(os.getenv("RETRIEVAL_LOOP_RESUME_MAX_ADDITIONAL_SEARCHES", "1")),
            max_results_per_search=int(os.getenv("RETRIEVAL_LOOP_MAX_RESULTS_PER_SEARCH", "5")),
            decision_max_tokens=int(os.getenv("RETRIEVAL_LOOP_DECISION_MAX_TOKENS", "512")),
            decision_small_model_enabled=os.getenv("RETRIEVAL_LOOP_SMALL_MODEL", "true").lower() == "true",
            per_search_deadline_s=int(os.getenv("RETRIEVAL_LOOP_PER_SEARCH_DEADLINE_S", "15")),
            total_deadline_s=int(os.getenv("RETRIEVAL_LOOP_TOTAL_DEADLINE_S", "30")),
            candidate_floor=int(os.getenv("RETRIEVAL_LOOP_CANDIDATE_FLOOR", "3")),
            similarity_floor=_parse_float_env(os.getenv("RETRIEVAL_LOOP_SIMILARITY_FLOOR"), 0.30),
            finalize_max_items=int(os.getenv("RETRIEVAL_LOOP_FINALIZE_MAX_ITEMS", "50")),
        ),
        query_decomposition=QueryDecompositionConfig(
            max_subqueries=int(os.getenv("QUERY_DECOMPOSITION_MAX_SUBQUERIES", "3")),
        ),
        retrieval_tools=RetrievalToolsConfig(
            request_budget_max=int(os.getenv("RETRIEVAL_TOOLS_REQUEST_BUDGET_MAX", "3")),
            governance_max_concurrent=int(os.getenv("RETRIEVAL_TOOLS_GOVERNANCE_MAX_CONCURRENT", "0")),
            governance_daily_budget=int(os.getenv("RETRIEVAL_TOOLS_GOVERNANCE_DAILY_BUDGET", "2000")),
            topic_boost_factor=_parse_float_env(os.getenv("RETRIEVAL_TOOLS_TOPIC_BOOST_FACTOR"), 1.05),
            cache_ttl_s=_parse_float_env(os.getenv("RETRIEVAL_TOOLS_CACHE_TTL_S"), 3600.0),
            cache_max_entries=int(os.getenv("RETRIEVAL_TOOLS_CACHE_MAX_ENTRIES", "256")),
        ),
        intent_router=IntentRouterConfig(
            enabled=os.getenv("INTENT_L2_ENABLED", "true").lower() == "true",
            model_name=os.getenv("INTENT_SMALL_MODEL_NAME", "Qwen/Qwen3.5-4B"),
            base_url=os.getenv("INTENT_SMALL_MODEL_BASE_URL", "https://api.siliconflow.cn/v1"),
            # L2 走系统 key：默认复制自 rerank 的 SILICONFLOW_API_KEY（反馈 #5）。
            api_key=os.getenv("INTENT_SMALL_MODEL_API_KEY") or os.getenv("SILICONFLOW_API_KEY", ""),
            l2_accept=_parse_float_env(os.getenv("INTENT_L2_ACCEPT"), 0.85),
            l3_accept=_parse_float_env(os.getenv("INTENT_L3_ACCEPT"), 0.70),
            clarify_enabled=os.getenv("INTENT_CLARIFY_ENABLED", "true").lower() == "true",
        ),
        agent_reach=AgentReachConfig(
            mode=os.getenv("AGENT_REACH_MODE", "").strip(),
            base_url=os.getenv("AGENT_REACH_BASE_URL", "").strip(),
            api_key=os.getenv("AGENT_REACH_API_KEY", "").strip(),
            bili_bin=os.getenv("AGENT_REACH_BILI_BIN", "bili").strip() or "bili",
            timeout_s=_parse_float_env(os.getenv("AGENT_REACH_TIMEOUT_S"), 8.0),
            max_results=int(os.getenv("AGENT_REACH_MAX_RESULTS", "5")),
            result_max_chars=int(os.getenv("AGENT_REACH_RESULT_MAX_CHARS", "400")),
            max_total_chars=int(os.getenv("AGENT_REACH_MAX_TOTAL_CHARS", "2000")),
            governance_max_concurrent=int(os.getenv("AGENT_REACH_GOVERNANCE_MAX_CONCURRENT", "0")),
            governance_daily_budget=int(os.getenv("AGENT_REACH_GOVERNANCE_DAILY_BUDGET", "200")),
            request_budget=int(os.getenv("AGENT_REACH_REQUEST_BUDGET", "8")),
            amap_key=os.getenv("AGENT_REACH_AMAP_KEY", "").strip(),
        ),
    )



def _parse_mcp_servers(raw: str) -> list[McpServerConfig]:
    """Parse MCP_SERVERS env var as JSON list of server configs.

    Example:
      MCP_SERVERS='[{"name":"filesystem","transport":"stdio","command":"npx","args":["-y","@modelcontextprotocol/server-filesystem","/tmp"]}]'
    """
    if not raw or not raw.strip():
        return []
    try:
        data = json.loads(raw)
        if not isinstance(data, list):
            return []
        servers = []
        for item in data:
            if not isinstance(item, dict):
                continue
            env = item.get("env", {})
            if not isinstance(env, dict):
                env = {}
            servers.append(McpServerConfig(
                name=item.get("name", ""),
                transport=item.get("transport", "stdio"),
                command=item.get("command", ""),
                args=item.get("args", []),
                url=item.get("url", ""),
                env={str(k): str(v) for k, v in env.items()},
            ))
        return servers
    except (json.JSONDecodeError, TypeError) as e:
        import logging
        logging.getLogger(__name__).warning("Failed to parse MCP_SERVERS: %s", e)
        return []


def _parse_cors_origins(raw: str) -> list[str]:
    """Parse CORS_ALLOW_ORIGINS: comma-separated or '*' for all."""
    if raw.strip() == "*":
        return ["*"]
    return [o.strip() for o in raw.split(",") if o.strip()]


def _parse_list_env(raw: str) -> list[str]:
    """Parse a comma-separated env var into list, '*' means all."""
    if raw.strip() == "*":
        return ["*"]
    return [item.strip() for item in raw.split(",") if item.strip()]


def _parse_float_env(raw: str | None, default: float) -> float:
    """Parse a float env var with a safe default (bad value → default)."""
    if raw is None:
        return default
    try:
        return float(raw)
    except (ValueError, TypeError):
        import logging
        logging.getLogger(__name__).warning(
            "Invalid float env value %r, using default %s", raw, default)
        return default


# Singleton
_config: Config | None = None


def get_config() -> Config:
    global _config
    if _config is None:
        _config = load_config()
    return _config
