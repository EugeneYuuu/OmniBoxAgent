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
    mode: str = "embedded"
    persist_dir: str = "./chroma_data"
    vector_collection: str = ""
    host: str = "127.0.0.1"
    port: int = 8000


@dataclass
class EmbeddingConfig:
    base_url: str = "https://open.bigmodel.cn/api/paas/v4"
    model: str = "embedding-3"
    dimension: int = 2048
    api_key: str = ""
    max_concurrency: int = 4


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
    transient_max_retries: int = 2
    transient_base_delay_ms: int = 1000


@dataclass
class FallbackLLMConfig:
    """备用 LLM 端点（主端点确定性失败时的回落目标）。

    留空 = 未配置，回落关闭（行为与历史完全一致）。仅在主端点给出
    额度耗尽 / 鉴权失败 / 端点下线这类"不会自愈"的信号时启用，且只在
    本次调用尚未向用户推过任何内容时切换。

    备用端点必须是 OpenAI 兼容 wire 协议（chat/completions + SSE）；
    思考参数由 apply_thinking 按 base_url 自动分发，无需额外声明型号。
    """
    base_url: str = ""
    model: str = ""
    api_key: str = ""
    cooldown_s: int = 300

    @property
    def configured(self) -> bool:
        return bool(self.base_url and self.model and self.api_key)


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
    candidate_n: int = 50
    recency_top_n: int = 50
    refine_top_n: int = 20
    unbounded_top_n: int = 100
    unbounded_candidate_n: int = 150
    reference_display_limit: int = 20
    rrf_k: int = 60
    rrf_vector_weight: float = 0.6
    rrf_bm25_weight: float = 0.2
    rrf_entity_weight: float = 0.18
    rrf_graph_weight: float = 0.15
    rrf_profile_weight: float = 0.2
    rrf_bm25_enabled: bool = True
    rrf_bm25_top_n: int = 60
    rrf_bm25_rerank_floor: float = 0.25
    max_query_tokens: int = 512
    rrf_comment_weight: float = 0.3
    comment_candidate_n: int = 200
    retrieval_max_candidates: int = 5000
    rerank_enabled: bool = True
    rerank_api_url: str = "https://api.siliconflow.cn"
    rerank_api_key: str = ""
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_max_candidates: int = 100
    rerank_timeout_s: float = 5.0
    rerank_threshold: float = 0.02
    rerank_keep_top_n: int = 50
    rerank_combo_cutoff: float = 0.10
    rerank_doc_max_chars: int = 2000
    rerank_max_retries: int = 1
    tag_boost_factor: float = 0.15
    freshness_lambda: float = 0.01


@dataclass
class McpServerConfig:
    """Configuration for a single MCP server connection."""
    name: str = ""
    transport: str = "stdio"
    command: str = ""
    args: list[str] = field(default_factory=list)
    url: str = ""
    env: dict[str, str] = field(default_factory=dict)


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
    mcp_daily_budget: int = 2000
    max_concurrent_mcp: int = 0
    media_parse_concurrency: int = 3
    video_poll_interval: float = 2.0
    video_max_consecutive_errors: int = 8
    mcp_retry_max: int = 2


@dataclass
class ChunkingConfig:
    """切片与向量化配置（docs/rag-slice-index-redesign.md §2）。

    这是**唯一**的向量写入形态：笔记入库 → 切分 → chunk 级索引。旧的「一篇
    笔记三条整篇向量」（`#main` / `#media` / `#comments`）已废除，没有开关。
    集合名带 `index_version`（模型 + 维度 + 切分算法版本），换其一即换库。

    阈值口径：全部走 chunking.tokenizer.count_tokens（中 1.0 / 英 0.3 加权），
    与 L-1 尺寸统计同口径。数值均为本项目的**配置**，不是行业基线，
    合格线须靠 §4.3 消融实验标定。
    """

    algo_version: str = "chunk-v3"
    atomic_max_tokens: int = 400
    long_doc_tokens: int = 1500
    target_max_tokens: int = 500
    max_chunk_tokens: int = 900
    overlap_tokens: int = 50
    short_tokens: int = 20
    max_comments: int = 0
    media_min_chars: int = 8
    context_prefix_mode: str = "rule"
    llm_prefix_min_doc_tokens: int = 1500
    llm_prefix_min_chunk_tokens: int = 120
    llm_prefix_max_per_note: int = 20
    embed_batch_size: int = 16
    embed_batch_max_tokens: int = 6000
    embed_max_chunk_tokens: int = 2048
    index_collection_prefix: str = "omnihub_items"
    auto_backfill_on_empty: bool = False
    auto_backfill_limit: int = 200
    retry_max: int = 2
    retry_worker_enabled: bool = True
    retry_poll_seconds: int = 30
    retry_batch_size: int = 20
    context_max_tokens: int = 1400
    neighbor_chunks: int = 1


@dataclass
class CreativeConfig:
    """v4.1 creative task Plan-Solve-Reflect configuration."""
    mode: str = "on"
    absolute_max_rounds: int = 10
    convergence_patience: int = 2
    rerun_cap: int = 2
    solve_thinking_budget: int = 0


@dataclass
class GenerationConfig:
    """v4.1 Layer 3 generation configuration."""
    context_token_budget: int = 12000
    synthesize_token_budget: int = 12000
    synthesize_max_tokens: int = 6144
    creative_context_token_budget: int = 12000
    unbounded_context_token_budget: int = 12000


@dataclass
class ResponseRuntimeConfig:
    """Explicit response tiers and the research/writer time split."""

    quick_research_budget_s: float = 90.0
    quick_writer_reserve_s: float = 12.0
    quick_max_additional_searches: int = 1
    standard_research_budget_s: float = 240.0
    standard_writer_reserve_s: float = 12.0
    standard_max_additional_searches: int = 3
    deep_research_budget_s: float = 450.0
    deep_writer_reserve_s: float = 12.0
    deep_max_additional_searches: int = 6
    max_parallel_sections: int = 3
    retrieval_cache_schema: str = "creative-retrieval-v1"
    local_revision_enabled: bool = True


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
    match_mode: str = "hybrid"
    max_inject: int = 3
    max_instruction_chars: int = 6000
    select_top_k: int = 6
    similarity_threshold: float = 0.5
    keyword_min_hits: int = 1
    max_dep_depth: int = 5
    allowed_source_roots: list[str] = field(default_factory=lambda: [])
    admin_key: str = ""
    max_resource_chars: int = 2000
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
    requests_per_minute: int = 60
    ingest_per_minute: int = 30
    admin_per_minute: int = 30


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
    - max_per_phase_qa: Simple QA 管线同一澄清点（Reason 节点）内最多允许连续澄清次数
    - max_per_phase_dag: DAG/Creative 管线每个节点（Plan/Reflect/Synthesize 各算一个
      独立计数点）内最多允许连续澄清次数
    - confidence_threshold: LLM 判定置信度阈值，低于该值视为不需要澄清
    - reflect_force_*: Reflect 阶段强制澄清——replan 多轮（默认 ≥2 轮，即 round≥3，
      与 max_rounds 钳制）仍有 poor/conflicts 时绕过 confidence 门控强制触发，
      LLM 仅负责措辞；计数上限仍生效（见 judge_dag_clarification 的 forced 参数）
    """
    enabled: bool = True
    max_per_ask: int = 5
    max_total_per_stream: int = 5
    max_per_phase_qa: int = 3
    max_per_phase_dag: int = 2
    confidence_threshold: float = 0.6
    judge_max_tokens: int = 1024
    reflect_force_enabled: bool = True
    reflect_force_min_rounds: int = 3
    reflect_force_on_poor: bool = True
    reflect_force_on_conflicts: bool = True

    def effective_max_total(self) -> int:
        """整流上限：直接返回 max_total_per_stream。"""
        return self.max_total_per_stream


MODEL_WINDOWS: dict[str, int] = {
    "glm-5": 128000,
    "deepseek-v4-flash": 384000,
    "deepseek-v4-pro": 384000,
    "deepseek-ai/DeepSeek-V4-Flash": 384000,
}


@dataclass
class MemoryConfig:
    """Agent 侧记忆系统（Session Tree + Compaction）配置（MEMORY_SYSTEM_DESIGN.md v1.1 §6
    + MEMORY_HARNESS_INTEGRATION_DESIGN.md V2.0 §4.2 / §13.3）。

    - enabled: ⚠️ V2.0 起默认开（原灰度默认关）；env MEMORY_ENABLED，false=部署层熔断。
    - whitelist_users: 读入仅记 warning，不参与判定。
    - reply_max_tokens: 必须 ≥ 生成侧 stream_chat 的 max_tokens（4096），否则回复溢出窗口。
    - keep_recent_tokens + max_summary_tokens 之和必须 < context_budget。
    - cleanup_interval_hours / cleanup_enabled: harness 托管的后台清理（§6.5 所有权）。
    - long_term_*: 长期记忆（L1 画像 / L2 偏好 / L3 向量，第二部分 §13.3）。
    """
    enabled: bool = True
    whitelist_users: list[str] = field(default_factory=list)
    default_window_tokens: int = 384000
    reply_max_tokens: int = 4096
    reserve_tokens: int = 500
    keep_recent_tokens: int = 6000
    max_summary_tokens: int = 1200
    compact_threshold: float = 0.9
    qu_history_hours: int = 12
    cleanup_interval_hours: int = 24
    cleanup_enabled: bool = True
    long_term_enabled: bool = True
    long_term_reserve: int = 800
    lt_extract_interval: int = 5
    lt_batch_users: int = 100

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

    stream_enabled: bool = True
    flush_ms: int = 200
    flush_chars: int = 64
    max_chars: int = 8192


@dataclass
class RetrievalLoopConfig:
    """P0 有界迭代检索循环调优参数（RAG-Agent三阶段升级方案 §7）。

    不设启停开关：检索循环实现后即为默认行为，回滚通过代码回滚完成（§2.5）。
    """

    max_additional_searches: int = 6
    max_results_per_search: int = 15
    decision_max_tokens: int = 512
    decision_small_model_enabled: bool = True
    per_search_deadline_s: int = 15
    total_deadline_s: int = 30
    finalize_max_items: int = 50
    decision_small_model_name: str = "Qwen/Qwen3.5-4B"
    decision_small_model_base_url: str = "https://api.siliconflow.cn/v1"
    decision_small_model_api_key: str = ""
    request_round_budget: int = 8
    decision_repair_budget: int = 1
    decision_max_calls: int = 2
    chunk_gain_enabled: bool = True
    brief_body_items: int = 5
    brief_body_tokens: int = 300
    brief_title_items: int = 8
    brief_total_tokens: int = 2400


@dataclass
class AnswerGuardConfig:
    enabled: bool = True


@dataclass
class QueryDecompositionConfig:
    """P1 多查询召回调优参数（RAG-Agent三阶段升级方案 §16）。

    多路召回计划由调用方构造（DAG variant / P2 批次），不设前置
    "是否分解"判定调用，也不设启停开关（§2.5）。
    """

    max_subqueries: int = 3


@dataclass
class RetrievalToolsConfig:
    """P2 受控工具集调优参数（RAG-Agent三阶段升级方案 §17–§19）。

    不设启停开关：工具集实现后即为默认行为，回滚通过代码回滚完成（§2.5）。
    """

    request_budget_max: int = 3
    governance_max_concurrent: int = 0
    governance_daily_budget: int = 2000
    topic_boost_factor: float = 1.05
    cache_ttl_s: float = 3600.0
    cache_max_entries: int = 256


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

    mode: str = ""
    base_url: str = ""
    api_key: str = ""
    bili_bin: str = "bili"
    timeout_s: float = 8.0
    max_results: int = 5
    result_max_chars: int = 400
    max_total_chars: int = 2000
    governance_max_concurrent: int = 0
    governance_daily_budget: int = 200
    request_budget: int = 8
    amap_key: str = ""


@dataclass
class Config:
    mysql: MySQLConfig = field(default_factory=MySQLConfig)
    chroma: ChromaConfig = field(default_factory=ChromaConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    default_llm: DefaultLLMConfig = field(default_factory=DefaultLLMConfig)
    fallback_llm: FallbackLLMConfig = field(default_factory=FallbackLLMConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    sync: SyncConfig = field(default_factory=SyncConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    mcp: MCPConfig = field(default_factory=MCPConfig)
    circuit_breaker: CircuitBreakerConfig = field(default_factory=CircuitBreakerConfig)
    cors: CorsConfig = field(default_factory=CorsConfig)
    rate_limit: RateLimitConfig = field(default_factory=RateLimitConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
    ingestion: IngestionConfig = field(default_factory=IngestionConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    creative: CreativeConfig = field(default_factory=CreativeConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    response_runtime: ResponseRuntimeConfig = field(default_factory=ResponseRuntimeConfig)
    clarify: ClarifyConfig = field(default_factory=ClarifyConfig)
    skills: SkillConfig = field(default_factory=SkillConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    reasoning: "ReasoningConfig" = field(default_factory=lambda: ReasoningConfig())
    retrieval_loop: "RetrievalLoopConfig" = field(default_factory=lambda: RetrievalLoopConfig())
    answer_guard: AnswerGuardConfig = field(default_factory=AnswerGuardConfig)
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
            vector_collection=os.getenv("VECTOR_COLLECTION", ""),
            host=os.getenv("CHROMA_HOST", "127.0.0.1"),
            port=int(os.getenv("CHROMA_PORT", "8000")),
        ),
        embedding=EmbeddingConfig(
            base_url=os.getenv("EMBEDDING_BASE_URL", "https://open.bigmodel.cn/api/paas/v4"),
            model=os.getenv("EMBEDDING_MODEL", "embedding-3"),
            dimension=int(os.getenv("EMBEDDING_DIMENSION", "2048")),
            max_concurrency=int(os.getenv("EMBEDDING_MAX_CONCURRENCY", "4")),
            api_key=os.getenv("EMBEDDING_API_KEY", ""),
        ),
        default_llm=DefaultLLMConfig(
            api_key=os.getenv("DEFAULT_LLM_API_KEY", ""),
            base_url=os.getenv("DEFAULT_LLM_BASE_URL", "https://api.siliconflow.cn/v1"),
            model=os.getenv("DEFAULT_LLM_MODEL", "deepseek-ai/DeepSeek-V4-Flash"),
            transient_max_retries=int(os.getenv("DEFAULT_LLM_TRANSIENT_MAX_RETRIES", "2")),
            transient_base_delay_ms=int(os.getenv("DEFAULT_LLM_TRANSIENT_BASE_DELAY_MS", "1000")),
        ),
        fallback_llm=FallbackLLMConfig(
            base_url=os.getenv("FALLBACK_LLM_BASE_URL", ""),
            model=os.getenv("FALLBACK_LLM_MODEL", ""),
            api_key=os.getenv("FALLBACK_LLM_API_KEY", ""),
            cooldown_s=int(os.getenv("FALLBACK_LLM_COOLDOWN_S", "300")),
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
            candidate_n=int(os.getenv("RETRIEVAL_CANDIDATE_N", "50")),
            recency_top_n=int(os.getenv("RECENCY_TOP_N", "50")),
            refine_top_n=int(os.getenv("RETRIEVAL_REFINE_TOP_N", "20")),
            unbounded_top_n=int(os.getenv("RETRIEVAL_UNBOUNDED_TOP_N", "100")),
            unbounded_candidate_n=int(os.getenv("RETRIEVAL_UNBOUNDED_CANDIDATE_N", "150")),
            reference_display_limit=int(os.getenv("RETRIEVAL_REFERENCE_DISPLAY_LIMIT", "20")),
            rrf_k=int(os.getenv("RRF_K", "60")),
            rrf_vector_weight=float(os.getenv("RRF_VECTOR_WEIGHT", "0.6")),
            rrf_bm25_weight=float(os.getenv("RRF_BM25_WEIGHT", "0.2")),
            rrf_entity_weight=float(os.getenv("RRF_ENTITY_WEIGHT", "0.18")),
            rrf_graph_weight=float(os.getenv("RRF_GRAPH_WEIGHT", "0.15")),
            rrf_profile_weight=float(os.getenv("RRF_PROFILE_WEIGHT", "0.2")),
            rrf_bm25_enabled=os.getenv("RRF_BM25_ENABLED", "true").lower() == "true",
            rrf_bm25_top_n=int(os.getenv("RRF_BM25_TOP_N", "60")),
            rrf_bm25_rerank_floor=_parse_float_env(os.getenv("RRF_BM25_RERANK_FLOOR"), 0.25),
            rrf_comment_weight=float(os.getenv("RRF_COMMENT_WEIGHT", "0.3")),
            comment_candidate_n=int(os.getenv("RETRIEVAL_COMMENT_CANDIDATE_N", "200")),
            retrieval_max_candidates=int(os.getenv("RETRIEVAL_MAX_CANDIDATES", "5000")),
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
        ingestion=IngestionConfig(
            mcp_daily_budget=int(os.getenv("MCP_DAILY_BUDGET", "2000")),
            max_concurrent_mcp=int(os.getenv("MAX_CONCURRENT_MCP", "0")),
            media_parse_concurrency=int(os.getenv("MEDIA_PARSE_CONCURRENCY", "3")),
            video_poll_interval=float(os.getenv("VIDEO_POLL_INTERVAL", "2")),
            video_max_consecutive_errors=int(os.getenv("VIDEO_MAX_CONSECUTIVE_ERRORS", "8")),
            mcp_retry_max=int(os.getenv("MCP_RETRY_MAX", "2")),
        ),
        chunking=ChunkingConfig(
            algo_version=os.getenv("CHUNK_ALGO_VERSION", "chunk-v3"),
            atomic_max_tokens=int(os.getenv("CHUNKING_ATOMIC_MAX_TOKENS", "400")),
            long_doc_tokens=int(os.getenv("CHUNKING_LONG_DOC_TOKENS", "1500")),
            target_max_tokens=int(os.getenv("CHUNKING_TARGET_MAX_TOKENS", "500")),
            max_chunk_tokens=int(os.getenv("CHUNKING_MAX_CHUNK_TOKENS", "900")),
            overlap_tokens=int(os.getenv("CHUNKING_OVERLAP_TOKENS", "50")),
            short_tokens=int(os.getenv("CHUNKING_SHORT_TOKENS", "20")),
            max_comments=int(os.getenv("CHUNKING_MAX_COMMENTS", "0")),
            media_min_chars=int(os.getenv("CHUNKING_MEDIA_MIN_CHARS", "8")),
            context_prefix_mode=os.getenv("CHUNKING_CONTEXT_PREFIX_MODE", "rule"),
            llm_prefix_min_doc_tokens=int(os.getenv("CHUNKING_LLM_PREFIX_MIN_DOC_TOKENS", "1500")),
            llm_prefix_min_chunk_tokens=int(os.getenv("CHUNKING_LLM_PREFIX_MIN_CHUNK_TOKENS", "120")),
            llm_prefix_max_per_note=int(os.getenv("CHUNKING_LLM_PREFIX_MAX_PER_NOTE", "20")),
            embed_batch_size=int(os.getenv("CHUNKING_EMBED_BATCH_SIZE", "16")),
            embed_batch_max_tokens=int(os.getenv("CHUNKING_EMBED_BATCH_MAX_TOKENS", "6000")),
            embed_max_chunk_tokens=int(os.getenv("CHUNKING_EMBED_MAX_CHUNK_TOKENS", "2048")),
            index_collection_prefix=os.getenv("CHUNKING_COLLECTION_PREFIX", "omnihub_items"),
            auto_backfill_on_empty=os.getenv("CHUNKING_AUTO_BACKFILL", "false").lower() in ("1", "true", "yes"),
            auto_backfill_limit=int(os.getenv("CHUNKING_AUTO_BACKFILL_LIMIT", "200")),
            retry_max=int(os.getenv("CHUNKING_RETRY_MAX", "2")),
            retry_worker_enabled=os.getenv("CHUNKING_RETRY_WORKER", "true").lower() in ("1", "true", "yes"),
            retry_poll_seconds=int(os.getenv("CHUNKING_RETRY_POLL_SECONDS", "30")),
            retry_batch_size=int(os.getenv("CHUNKING_RETRY_BATCH_SIZE", "20")),
            context_max_tokens=int(os.getenv("CHUNKING_CONTEXT_MAX_TOKENS", "1400")),
            neighbor_chunks=int(os.getenv("CHUNKING_NEIGHBOR_CHUNKS", "1")),
        ),
        creative=CreativeConfig(            mode=os.getenv("CREATIVE_MODE", "on"),
            absolute_max_rounds=int(os.getenv("ABSOLUTE_MAX_ROUNDS", "10")),
            convergence_patience=int(os.getenv("CONVERGENCE_PATIENCE", "2")),
            rerun_cap=int(os.getenv("RERUN_CAP", "2")),
            solve_thinking_budget=int(os.getenv("CREATIVE_SOLVE_THINKING_BUDGET", "0")),
        ),
        generation=GenerationConfig(
            context_token_budget=int(os.getenv("CONTEXT_TOKEN_BUDGET", "12000")),
            synthesize_token_budget=int(os.getenv("SYNTHESIZE_TOKEN_BUDGET", "15000")),
            synthesize_max_tokens=int(os.getenv("SYNTHESIZE_MAX_TOKENS", "6144")),
            creative_context_token_budget=int(os.getenv("CREATIVE_CONTEXT_TOKEN_BUDGET", "12000")),
            unbounded_context_token_budget=int(os.getenv("UNBOUNDED_CONTEXT_TOKEN_BUDGET", "12000")),
        ),
        response_runtime=ResponseRuntimeConfig(
            quick_research_budget_s=float(os.getenv(
                "RESPONSE_QUICK_RESEARCH_BUDGET_S", "90")),
            quick_writer_reserve_s=float(os.getenv(
                "RESPONSE_QUICK_WRITER_RESERVE_S", "12")),
            quick_max_additional_searches=max(0, int(os.getenv(
                "RESPONSE_QUICK_MAX_ADDITIONAL_SEARCHES", "1"))),
            standard_research_budget_s=float(os.getenv(
                "RESPONSE_STANDARD_RESEARCH_BUDGET_S", "240")),
            standard_writer_reserve_s=float(os.getenv(
                "RESPONSE_STANDARD_WRITER_RESERVE_S", "12")),
            standard_max_additional_searches=max(0, int(os.getenv(
                "RESPONSE_STANDARD_MAX_ADDITIONAL_SEARCHES", "3"))),
            deep_research_budget_s=float(os.getenv(
                "RESPONSE_DEEP_RESEARCH_BUDGET_S", "450")),
            deep_writer_reserve_s=float(os.getenv(
                "RESPONSE_DEEP_WRITER_RESERVE_S", "12")),
            deep_max_additional_searches=max(0, int(os.getenv(
                "RESPONSE_DEEP_MAX_ADDITIONAL_SEARCHES", "6"))),
            max_parallel_sections=max(1, int(os.getenv(
                "RESPONSE_MAX_PARALLEL_SECTIONS", "3"))),
            retrieval_cache_schema=os.getenv(
                "RESPONSE_RETRIEVAL_CACHE_SCHEMA", "creative-retrieval-v1"),
            local_revision_enabled=os.getenv(
                "RESPONSE_LOCAL_REVISION_ENABLED", "true").lower() == "true",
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
            max_additional_searches=int(os.getenv("RETRIEVAL_LOOP_MAX_ADDITIONAL_SEARCHES", "6")),
            max_results_per_search=int(os.getenv("RETRIEVAL_LOOP_MAX_RESULTS_PER_SEARCH", "15")),
            decision_max_tokens=int(os.getenv("RETRIEVAL_LOOP_DECISION_MAX_TOKENS", "512")),
            decision_small_model_enabled=os.getenv("RETRIEVAL_LOOP_SMALL_MODEL", "true").lower() == "true",
            per_search_deadline_s=int(os.getenv("RETRIEVAL_LOOP_PER_SEARCH_DEADLINE_S", "15")),
            total_deadline_s=int(os.getenv("RETRIEVAL_LOOP_TOTAL_DEADLINE_S", "30")),
            finalize_max_items=int(os.getenv("RETRIEVAL_LOOP_FINALIZE_MAX_ITEMS", "50")),
            decision_small_model_name=os.getenv("RETRIEVAL_LOOP_DECISION_MODEL_NAME",
                                                os.getenv("INTENT_SMALL_MODEL_NAME", "Qwen/Qwen3.5-4B")),
            decision_small_model_base_url=os.getenv("RETRIEVAL_LOOP_DECISION_MODEL_BASE_URL",
                                                    os.getenv("INTENT_SMALL_MODEL_BASE_URL",
                                                              "https://api.siliconflow.cn/v1")),
            decision_small_model_api_key=(os.getenv("RETRIEVAL_LOOP_DECISION_MODEL_API_KEY")
                                          or os.getenv("INTENT_SMALL_MODEL_API_KEY")
                                          or os.getenv("SILICONFLOW_API_KEY", "")),
            request_round_budget=int(os.getenv("RETRIEVAL_LOOP_REQUEST_ROUND_BUDGET", "8")),
            decision_repair_budget=int(os.getenv("RETRIEVAL_LOOP_DECISION_REPAIR_BUDGET", "1")),
            decision_max_calls=int(os.getenv("RETRIEVAL_LOOP_DECISION_MAX_CALLS", "2")),
            chunk_gain_enabled=os.getenv("RETRIEVAL_LOOP_CHUNK_GAIN_ENABLED", "true").lower() == "true",
            brief_body_items=int(os.getenv("RETRIEVAL_LOOP_BRIEF_BODY_ITEMS", "5")),
            brief_body_tokens=int(os.getenv("RETRIEVAL_LOOP_BRIEF_BODY_TOKENS", "300")),
            brief_title_items=int(os.getenv("RETRIEVAL_LOOP_BRIEF_TITLE_ITEMS", "8")),
            brief_total_tokens=int(os.getenv("RETRIEVAL_LOOP_BRIEF_TOTAL_TOKENS", "2400")),
        ),
        answer_guard=AnswerGuardConfig(
            enabled=os.getenv("ANSWER_GUARD_ENABLED", "true").lower() == "true",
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


_config: Config | None = None


def get_config() -> Config:
    global _config
    if _config is None:
        _config = load_config()
    return _config
