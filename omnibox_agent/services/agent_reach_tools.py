"""Agent-Reach 工具定义与执行器（Agent-Reach工具接入技术方案 §2.5）。

三个工具以 OpenAI function schema 定义，经 Act 作答阶段的工具循环暴露给
作答模型（模型自主判定调用）；执行器五段流程：

    ① 参数校验 → ② 铁律硬校验（零命中禁止联网，先于一切外部调用）
    → ③ 治理（独立 ToolGovernance：日预算/并发/审计）
    → ④ AgentReachClient（exa 直连 / http 网关）
    → ⑤ 归一化 + 字符截断 + 标注非收藏来源

对外两个入口：
  - pre_validate_agent_reach_tool：①② 段预校验（零联网、零预算），供
    Act 工具循环在批预扣预算之前分割「通过/拒绝」；
  - run_agent_reach_tool：完整执行，返回回喂作答模型的 tool message 文本。

失败语义（fail-open 红线）：一切异常收敛为错误 tool message，绝不抛
infra 异常，收藏库主路径零影响。

§2.3 的启用判定/工具可见性（AGENT_REACH_MODE_ACTIONS /
agent_reach_configured / agent_reach_tool_defs）也住本模块——
工具可见性依赖本文件的 AGENT_REACH_TOOL_DEFS，住 services 层避免
core → services 的反向依赖。
"""

from __future__ import annotations

import logging
import re
from typing import Any

from omnibox_agent.agent.tool import AgentTool
from omnibox_agent.agent.tool_hooks import (
    ToolGovernance,
    ToolRetryExhaustedError,
    ToolVetoError,
)
from omnibox_agent.core.config import Config, get_config
from omnibox_agent.core.llm_types import ToolDefinition
from omnibox_agent.services.agent_reach_client import (
    AgentReachClient,
    _is_bilibili_target,
)

log = logging.getLogger(__name__)


# ── §2.3 启用判定 + 工具可见性（按 mode 能力集裁剪） ────────────────────

# 工具可见性随 mode 裁剪：不把当前模式用不了的工具暴露给模型
# （exa = 零网关只有 search；cli = 本机直连平台 CLI，二期主路线，3 动作；
#  http = 预留网关。cli 的 search/fetch 无 Exa key 时走免费免key 的
#  Exa 官方 MCP 端点，故无需再按凭据裁剪。）
AGENT_REACH_MODE_ACTIONS: dict[str, tuple[str, ...]] = {
    "exa": ("search",),
    "http": ("search", "fetch", "bili"),
    "cli": ("search", "fetch", "bili"),
}


def agent_reach_configured(cfg: Config) -> bool:
    """启用判定：mode 非空且对应凭据齐全。否则 Act 不挂 tools，零行为变化。"""
    mode = (cfg.agent_reach.mode or "").strip().lower()
    if mode == "http":
        return bool((cfg.agent_reach.base_url or "").strip())
    if mode == "exa":
        return bool((cfg.agent_reach.api_key or "").strip())
    if mode == "cli":
        return True   # 无需凭据；bili-cli 缺失在运行时友好报错（fail-open）
    return False


def agent_reach_tool_defs(cfg: Config) -> list[dict]:
    """当前 mode 能力集对应的 OpenAI function 定义列表（tools 参数）。"""
    mode = (cfg.agent_reach.mode or "").strip().lower()
    defs: list[dict] = []
    for action in AGENT_REACH_MODE_ACTIONS.get(mode, ()):
        name = f"agent_reach_{action}"
        if name not in AGENT_REACH_TOOL_DEFS:
            continue
        # cli 模式的 search/fetch：有 Exa key 走官方 REST，无 key 走
        # Exa 官方 MCP 免key端点（实测可达），故无需按凭据裁剪
        defs.append(AGENT_REACH_TOOL_DEFS[name].to_dict())
    if (cfg.agent_reach.amap_key or "").strip():
        # 高德 POI：与 mode 正交（直连高德 REST），有 key 即挂；无 key
        # 不暴露（无免key通道），由工具描述引导模型在位置类查询时选用
        defs.append(AGENT_REACH_TOOL_DEFS["agent_reach_amap"].to_dict())
    return defs


def ensure_agent_reach_budget(holder: dict | None):
    """作答工具循环专属请求级预算（与检索工具预算分离）。

    原复用 `ensure_request_tool_budget`（≤3，且与检索补检共享）在
    fetch 多发轮被整批吃光，导致后续轮 search/amap 静默饿死（实测：
    7 fetch 占满预算 → amap 一次未执行）。外部调用成本兜底在独立
    治理日预算（200），请求级上限只防单请求失控。挂载键独立
    （"agent_reach_budget"），QA 循环与 DAG solve 同一请求内共享。
    """
    from omnibox_agent.services.retrieval_tool_dispatcher import RequestToolBudget

    if holder is None:
        return RequestToolBudget(max=int(get_config().agent_reach.request_budget))
    budget = holder.get("agent_reach_budget")
    if budget is None:
        budget = RequestToolBudget(max=int(get_config().agent_reach.request_budget))
        holder["agent_reach_budget"] = budget
    return budget


# 融合轮泄漏的工具调用标记起点（实测 qwen 以 ｜DSML｜… 文本形式补发
# 未执行的工具调用；出现即截断，标记后的内容不是给人看的正文）。
_TOOL_MARKUP_MARKERS = ("｜DSML｜", "<｜DSML｜", "<tool_call>", "<tool_calls>")
_TOOL_MARKUP_MAX_LEN = max(len(m) for m in _TOOL_MARKUP_MARKERS)


def first_tool_markup_pos(text: str) -> int:
    """最早出现的泄漏工具调用标记位置；无则 -1（供流式出口跨块检测）。"""
    pos = -1
    for marker in _TOOL_MARKUP_MARKERS:
        idx = text.find(marker)
        if idx >= 0 and (pos < 0 or idx < pos):
            pos = idx
    return pos


def truncate_tool_markup_leak(text: str) -> str:
    """截断融合轮文本里泄漏的工具调用标记及其后续内容。"""
    idx = first_tool_markup_pos(text)
    if idx >= 0:
        text = text[:idx]
    return text.rstrip()


# ── 工具定义（OpenAI function schema，§2.5） ────────────────────────────

AGENT_REACH_TOOL_DEFS: dict[str, ToolDefinition] = {
    "agent_reach_search": ToolDefinition(
        name="agent_reach_search",
        description=(
            "Agent-Reach 全网/平台搜索：补充候选收藏内容中缺失或空洞的关键信息。"
            "判断是否调用本工具的依据是「信息是否足以完整回答」，而非「召回条数多少」："
            "即使召回了多条内容，只要关键事实维度缺失或空洞（如地点只有名字没有位置/避坑/"
            "价格/同价位更高性价比推荐、缺少最新政策或动态等），就应调用本工具补齐。"
            "反之，即使只召回一两条，但信息已样样俱全，则无需调用。"
            "候选池为空（知识库零命中）时禁止调用。"
        ),
        parameters={"type": "object", "properties": {
            "query": {"type": "string", "description": "搜索词（中文可用）"},
            "platform": {"type": "string", "description":
                         "可选：目标平台（xiaohongshu/bilibili/weibo/zhihu/reddit/...，"
                         "http 网关模式透传）"},
            "count": {"type": "integer", "description": "返回条数（默认 5，上限 10）"},
        }, "required": ["query"]},
    ),
    "agent_reach_fetch": ToolDefinition(
        name="agent_reach_fetch",
        description=(
            "Agent-Reach 读链接：读取指定收藏内容链接的完整正文/详情"
            "（收藏的是外链/视频简介时用）。给出候选内容的 content_id，"
            "执行器解析其 original_url。"
            "仅当上下文注入的摘要/正文片段不足以判断或回答时才调用；"
            "每轮只挑与问题最相关的少量条目（建议不超过 3 条），"
            "不要批量读取全部候选。"
        ),
        parameters={"type": "object", "properties": {
            "content_id": {"type": "integer", "description":
                           "当前候选收藏内容的 content_id（优先；执行器解析其 original_url；"
                           "与 url 二选一）"},
            "url": {"type": "string", "description":
                    "内容链接（仅接受候选内容的 original_url；给 content_id 时可省略）"},
        }, "required": []},
    ),
    "agent_reach_bili": ToolDefinition(
        name="agent_reach_bili",
        description=(
            "Agent-Reach B站视频补充：当前候选收藏内容来源为 B站时，"
            "获取视频详情（UP主/播放/简介）或搜索同主题视频补充。"
        ),
        parameters={"type": "object", "properties": {
            "content_id": {"type": "integer", "description":
                           "当前候选收藏内容的 content_id（B站来源；与 url/bvid 三选一，优先）"},
            "url": {"type": "string", "description": "B站视频链接（bilibili.com/video/BVxxx）"},
            "bvid": {"type": "string", "description": "B站视频 BV 号"},
            "query": {"type": "string", "description":
                      "可选：搜索同主题 B站视频补充（候选池非空时才允许）"},
            "count": {"type": "integer", "description": "搜索结果条数（默认 5，上限 10）"},
        }, "required": []},
    ),
    "agent_reach_amap": ToolDefinition(
        name="agent_reach_amap",
        description=(
            "高德地图地点搜索（POI）：查询店铺/场馆/商家/机构等地点的位置信息——"
            "具体地址、地理位置、电话、营业时间、所在商圈/行政区。"
            "当收藏内容提到某个具体店铺或地点、但其位置信息缺失或不完整"
            "（如只写了路名/商圈而没有具体地址）时，优先用本工具核实位置。"
            "判断依据是「信息是否缺失」而非「条数多少」：即使召回多条，"
            "只要位置/电话/营业时间等维度缺失就应调用；信息齐全则无需调用。"
            "若对话历史中对该地点已有过「查不到/建议自查地图」之类的旧结论，"
            "注意那些回答可能产生于本工具可用之前、并不可信；再次被问及位置时"
            "必须调用本工具重新核实，不得直接沿用历史结论。"
            "用户常用简称/昵称/部分名称指代地点（如只提店名的一部分），"
            "调用前必须先从收藏内容中找到该地点的完整正式名称与所在城市，"
            "回填后再发起查询，不要直接拿用户的简称去搜。"
            "注意：条目「标题」里没有店名，不代表收藏里没提过这个地点——"
            "完整正式名称常在条目的「地点提及」字段或摘要/正文里（如笔记中"
            "📍开头的定位行，多在摘要靠后位置）。判断前必须逐条查看召回条目"
            "的地点提及/摘要/正文字段；确实找不到完整名称时，"
            "可先用 agent_reach_fetch 读取最相关候选的正文确认，再调用本工具。"
            "泛化的网络资讯、新闻、攻略类查询不要用本工具（用 agent_reach_search）；"
            "候选池为空（知识库零命中）时禁止调用。"
        ),
        parameters={"type": "object", "properties": {
            "query": {"type": "string", "description":
                      "地点完整名称关键词（店铺名/场馆名/POI 名称，中文可用）；"
                      "用户用简称/昵称指代时，必须先从收藏内容回填完整正式名称再传入，"
                      "不要直接传简称"},
            "city": {"type": "string", "description":
                     "地点所在城市（收藏内容提到城市/区域时必须回填填入，"
                     "可大幅提高精度、避免搜到外地同名店）"},
            "count": {"type": "integer", "description": "返回条数（默认 5，上限 10）"},
        }, "required": ["query"]},
    ),
}


# ── 铁律文案（§2.2：零命中禁止联网） ────────────────────────────────────

_ZERO_HIT_MSG = (
    "知识库未检索到相关主题内容，禁止联网搜索凑答案；"
    "Agent-Reach 仅补充知识库已有内容的信息不足。"
    "请基于已有信息作答（若无相关内容可直接说明收藏中暂无相关内容）。"
)

_ALLOWED_KEYS: dict[str, set[str]] = {
    "agent_reach_search": {"query", "platform", "count"},
    "agent_reach_fetch": {"content_id", "url"},
    "agent_reach_bili": {"content_id", "url", "bvid", "query", "count"},
    "agent_reach_amap": {"query", "city", "count"},
}

_BVID_RE = re.compile(r"^BV[0-9A-Za-z]+$")


class _ValidationReject(RuntimeError):
    """①② 段业务拒绝（执行器内防御性复验命中时抛出，外层转错误 tool message）。"""


# ── 候选池 / content_map 读取（收口层注入，执行器不自行解析） ────────────

def _retrieval_artifacts(ctx: Any) -> tuple[set[int], dict[int, dict]]:
    """返回 (候选池, content_map)。

    候选池 = fused_items 的 content_id 集合——比 content_map 更严
    （§2.10：收口层 fit_budget 在详情加载之后截断，content_map 键 ⊇ 候选池）。
    content_id 统一 int() 归一化（fused_items 可能 str/int 混用，§2.5 ②）。
    检索降级（artifacts["retrieval"] 为 None/缺失）→ 候选池视为空，按铁律拒绝。
    """
    retrieval = None
    if ctx is not None:
        artifacts = getattr(ctx, "artifacts", None) or {}
        retrieval = artifacts.get("retrieval")
    if retrieval is None:
        return set(), {}
    pool: set[int] = set()
    for item in (getattr(retrieval, "fused_items", None) or []):
        try:
            pool.add(int(item.get("content_id")))
        except (TypeError, ValueError):
            continue
    content_map = getattr(retrieval, "content_map", None) or {}
    return pool, content_map


def _clamp_count(raw: Any, default: int, upper: int) -> int:
    """count 钳制：非法/缺省 → 默认值；> 上限 → 上限；< 1 → 1。"""
    if raw in (None, ""):
        return default
    try:
        n = int(raw)
    except (TypeError, ValueError):
        return default
    return max(1, min(n, upper))


def _resolve_candidate_target(
    args: dict, pool: set[int], content_map: dict[int, dict],
) -> tuple[dict | None, str | None]:
    """fetch/bili 的目标解析：content_id 优先 → content_map.original_url。

    【现状】build_system_prompt 从不渲染 original_url，作答模型无从得知候选链接，
    故 url 仅作兜底（只接受候选池内某条的 original_url）。
    """
    cid_raw = args.get("content_id")
    url_raw = str(args.get("url") or "").strip()
    if cid_raw in (None, "") and not url_raw:
        return None, "必须给出 content_id 或 url"
    if not pool:
        return None, _ZERO_HIT_MSG
    if cid_raw not in (None, ""):
        try:
            cid = int(cid_raw)
        except (TypeError, ValueError):
            return None, f"content_id 无效：{cid_raw}（须为正整数）"
        if cid <= 0 or cid not in pool:
            return None, (f"content_id {cid} 不在当前候选池中；"
                          "只能针对本次检索命中的收藏内容操作")
        detail = content_map.get(cid) or {}
        original_url = str(detail.get("original_url") or "").strip()
        if not original_url:
            return None, "该收藏无原始链接，无法读取正文"
        return {
            "content_id": cid,
            "url": original_url,
            "platform": str(detail.get("platform") or ""),
        }, None
    for cid in pool:
        detail = content_map.get(cid) or {}
        if str(detail.get("original_url") or "").strip() == url_raw:
            return {
                "content_id": cid,
                "url": url_raw,
                "platform": str(detail.get("platform") or ""),
            }, None
    return None, "该链接不属于当前候选池中的任何候选；请改传命中候选的 content_id"


def _cli_platform_guard(target: dict) -> str | None:
    """cli 直连模式静态守卫：上游仅 B站有抓取能力，非 B站目标预校验拒绝。

    属能力面静态判定（非运行时故障），放 ② 段：零联网、零预算、
    原因明确回喂模型；client 侧保留防御性复验（纵深）。
    """
    cfg = get_config().agent_reach
    if (cfg.mode or "").strip().lower() != "cli":
        return None
    if _is_bilibili_target(target.get("url"), target.get("platform")):
        return None
    return ("该候选非 B站来源，当前直连模式仅支持 B站目标的详情抓取；"
            "请基于用户收藏内容作答。")


# ── ①② 段：参数校验 + 铁律硬校验（零联网、零预算） ─────────────────────

def _validate_and_canonicalize(
    tool: str, args: Any, ctx: Any,
) -> tuple[dict | None, str | None]:
    """返回 (canonical_args, None) 或 (None, 错误文本)。"""
    if tool not in _ALLOWED_KEYS:
        return None, f"未知工具：{tool or '（空）'}"
    if not isinstance(args, dict):
        return None, "工具参数必须是 JSON 对象（arguments 解析失败）"
    unknown = [k for k in args if k not in _ALLOWED_KEYS[tool]]
    if unknown:
        return None, (f"未知参数：{', '.join(sorted(unknown))}"
                      f"（允许：{sorted(_ALLOWED_KEYS[tool])}）")

    cfg = get_config().agent_reach
    pool, content_map = _retrieval_artifacts(ctx)

    if tool == "agent_reach_search":
        query = str(args.get("query") or "").strip()
        if not query:
            return None, "query 不能为空"
        if not pool:                      # 铁律：零命中禁止联网
            return None, _ZERO_HIT_MSG
        out: dict[str, Any] = {
            "query": query,
            "count": _clamp_count(args.get("count"), cfg.max_results, 10),
        }
        platform = str(args.get("platform") or "").strip()
        if platform:
            out["platform"] = platform
        return out, None

    if tool == "agent_reach_amap":
        query = str(args.get("query") or "").strip()
        if not query:
            return None, "query 不能为空"
        if not pool:                      # 铁律：零命中禁止联网
            return None, _ZERO_HIT_MSG
        out = {
            "query": query,
            "count": _clamp_count(args.get("count"), cfg.max_results, 10),
        }
        city = str(args.get("city") or "").strip()
        if city:
            out["city"] = city
        return out, None

    if tool == "agent_reach_fetch":
        return _resolve_candidate_target(args, pool, content_map)

    if tool == "agent_reach_bili":
        query = str(args.get("query") or "").strip()
        bvid = str(args.get("bvid") or "").strip()
        has_target = (args.get("content_id") not in (None, "")
                      or str(args.get("url") or "").strip())
        if not has_target and not query and not bvid:
            return None, "必须给出 content_id / url / bvid / query 之一"
        if not pool:                      # 铁律：零命中禁止联网（含 bvid/query 形态）
            return None, _ZERO_HIT_MSG
        if has_target:
            target, err = _resolve_candidate_target(args, pool, content_map)
            if err is not None or target is None:
                return None, err
            guard = _cli_platform_guard(target)
            if guard is not None:
                return None, guard
            if query:
                target["query"] = query   # 详情 + 同主题搜索可并要
            target["count"] = _clamp_count(args.get("count"), cfg.max_results, 10)
            return target, None
        if bvid:
            if not _BVID_RE.match(bvid):
                return None, f"bvid 无效：{bvid}（须为 BV 开头的 B站视频号）"
            return {"bvid": bvid,
                    "count": _clamp_count(args.get("count"), cfg.max_results, 10)}, None
        return {"query": query,
                "count": _clamp_count(args.get("count"), cfg.max_results, 10)}, None

    return None, f"未知工具：{tool}"


def pre_validate_agent_reach_tool(tool: str, args: Any, ctx: Any) -> str | None:
    """预校验暴露（§2.5 附加契约）：①参数校验 + ②铁律硬校验，零联网、零预算。

    拒绝 → 返回错误文本（以 tool message 回喂作答模型）；通过 → 返回 None
    （canonical args 由 run_agent_reach_tool 内部重算，幂等）。供 Act 工具
    循环在批预扣预算之前分割「通过/拒绝」。
    """
    _canonical, err = _validate_and_canonicalize(tool, args, ctx)
    return err


# ── ③④⑤ 段：治理 + 外部调用 + 归一化截断 ────────────────────────────────

_governance: ToolGovernance | None = None
_agent_tools: dict[str, AgentTool] | None = None


def _get_governance() -> ToolGovernance:
    """独立治理实例（§2.10：不复用检索治理，日预算 200 封顶外部计费）。

    惰性建：ToolGovernance 的 semaphore 绑定首个使用它的 event loop。
    """
    global _governance
    if _governance is None:
        cfg = get_config().agent_reach
        _governance = ToolGovernance(
            label="agent_reach",
            max_concurrent=cfg.governance_max_concurrent,
            daily_budget=cfg.governance_daily_budget,
            max_retries=0,   # 外部平台调用不重试（成本 + 平台频率保护）
        )
    return _governance


def _clip(text: str, limit: int) -> str:
    text = (text or "").strip()
    if limit > 0 and len(text) > limit:
        return text[:limit] + "…"
    return text


def _format_items(result: dict, cfg, header: str) -> str:
    """search/bili 类条目结果 → 带来源标注的 tool message 文本（字符有界）。"""
    items = result.get("items") or []
    if not items:
        return header + "\n未检索到相关外部内容。"
    lines: list[str] = []
    used = 0
    for it in items:
        if not isinstance(it, dict):
            continue
        title = _clip(str(it.get("title") or "（无标题）"), 80)
        url = str(it.get("url") or "").strip()
        snippet = _clip(str(it.get("snippet") or ""), cfg.result_max_chars)
        platform = str(it.get("platform") or "web")
        head = f"- [{title}]({url})（{platform}）" if url else f"- {title}（{platform}）"
        line = head + (f"\n  {snippet}" if snippet else "")
        if used + len(line) > cfg.max_total_chars:
            lines.append("（已达字符上限，其余条目省略）")
            break
        lines.append(line)
        used += len(line)
    return header + "\n" + "\n".join(lines)


def _format_search_result(result: dict, cfg) -> str:
    return _format_items(
        result, cfg,
        "【联网搜索补充信息】（来源为互联网，不属于用户收藏库，仅供参考；"
        "引用必须以 Markdown 链接给出 URL 出处，不得冒充用户收藏）")


def _format_bili_result(result: dict, cfg) -> str:
    return _format_items(
        result, cfg,
        "【B站视频补充信息】（来源为哔哩哔哩，不属于用户收藏库，仅供参考；"
        "引用必须以 Markdown 链接给出 URL 出处，不得冒充用户收藏）")


def _format_amap_result(result: dict, cfg) -> str:
    return _format_items(
        result, cfg,
        "【高德地图位置补充信息】（来源为高德地图 POI 检索，不属于用户收藏库，"
        "仅供参考；引用以高德地图链接给出位置出处，不得冒充用户收藏）")


def _format_fetch_result(result: dict, cfg, content_id: Any) -> str:
    header = (f"【收藏内容（content_id={content_id}）正文补充】"
              "（读取自该收藏的原始链接，来源为外部平台，仅供参考；"
              "引用必须以 Markdown 链接给出 URL 出处）")
    items = result.get("items") or []
    body = ""
    url = ""
    if items and isinstance(items[0], dict):
        body = _clip(str(items[0].get("snippet") or ""),
                     max(200, cfg.max_total_chars - 160))
        url = str(items[0].get("url") or "").strip()
    if not body:
        return header + "\n未能读取该链接正文。"
    return header + "\n" + body + (f"\n来源链接：{url}" if url else "")


async def _execute_tool(name: str, canonical: dict, ctx: Any) -> str:
    """④ AgentReachClient + ⑤ 归一化截断。失败抛异常（治理/外层收敛）。"""
    cfg = get_config().agent_reach
    client = AgentReachClient(cfg)
    if name == "agent_reach_search":
        result = await client.invoke(
            "search", query=canonical.get("query"),
            platform=canonical.get("platform"),
            count=canonical.get("count"))
        return _format_search_result(result, cfg)
    if name == "agent_reach_fetch":
        result = await client.invoke("fetch", url=canonical.get("url"))
        return _format_fetch_result(result, cfg, canonical.get("content_id"))
    if name == "agent_reach_bili":
        result = await client.invoke(
            "bili", url=canonical.get("url"), bvid=canonical.get("bvid"),
            query=canonical.get("query"), count=canonical.get("count"))
        return _format_bili_result(result, cfg)
    if name == "agent_reach_amap":
        result = await client.invoke(
            "amap", query=canonical.get("query"),
            city=canonical.get("city"), count=canonical.get("count"))
        return _format_amap_result(result, cfg)
    raise _ValidationReject(f"未知工具：{name}")


def _make_executor(name: str):
    async def executor(args: dict, context: dict | None) -> str:
        ctx = (context or {}).get("agent_ctx")
        # 防御性复验（正常流程已由 pre_validate 过滤，此处幂等重算）
        canonical, err = _validate_and_canonicalize(name, args, ctx)
        if err is not None:
            raise _ValidationReject(err)
        return await _execute_tool(name, canonical, ctx)
    return executor


def _get_agent_tools() -> dict[str, AgentTool]:
    global _agent_tools
    if _agent_tools is None:
        governance = _get_governance()
        cfg = get_config().agent_reach
        _agent_tools = {
            name: AgentTool(
                definition=AGENT_REACH_TOOL_DEFS[name],
                executor=_make_executor(name),
                budget={"daily_limit": cfg.governance_daily_budget,
                        "max_concurrent": cfg.governance_max_concurrent,
                        "timeout_s": cfg.timeout_s},
                audit={"source": "agent_reach"},
                hook=governance,
            )
            for name in AGENT_REACH_TOOL_DEFS
        }
    return _agent_tools


# ── 对外执行入口 ────────────────────────────────────────────────────────

async def run_agent_reach_tool(tool: str, args: Any, ctx: Any) -> str:
    """执行一次 Agent-Reach 工具调用，返回回喂作答模型的 tool message 文本。

    五段流程（§2.5）：①② 复验 → ③ 治理（tool_start/tool_done 事件、日预算、
    并发上限）→ ④ 外部调用 → ⑤ 归一化截断。

    fail-open：一切异常收敛为错误 tool message，绝不抛 infra 异常。
    """
    agent_tool = _get_agent_tools().get(tool)
    if agent_tool is None:
        return f"未知工具：{tool or '（空）'}"
    try:
        return await agent_tool.run(
            args if isinstance(args, dict) else {}, {"agent_ctx": ctx})
    except ToolVetoError:
        log.warning("agent_reach tool %s vetoed (daily budget)", tool)
        return ("[Agent-Reach 调用受限] 工具日预算已耗尽，本次调用未执行；"
                "请基于用户收藏内容作答。")
    except Exception as e:  # noqa: BLE001 —— fail-open 红线：一切异常收敛
        if isinstance(e, ToolRetryExhaustedError) and e.last_error is not None:
            e = e.last_error
        if isinstance(e, _ValidationReject):
            return str(e)
        log.warning("agent_reach tool %s failed: %r", tool, e)
        return ("[Agent-Reach 调用失败] 外部服务暂不可用（超时或错误），"
                "请基于用户收藏内容作答。")
