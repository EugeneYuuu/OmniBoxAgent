"""统一意图识别器（L1 规则 ∥ L2 小模型 → L3 大模型 级联）。

背景（意图识别与路由技术方案，§12.3）：
  原 judge_conversation_referential（D1/D2 指代）+ classify_complexity（D3
  复杂度，已随复杂度分类下线）+ parse_query（QU 槽位）三处 LLM 调用被合并为
  一次「统一意图识别器」调用，一次输出 路由(route) + 置信度(confidence) +
  三个正交维度标志 (needs_resolution/needs_retrieval/task_complexity) +
  指代消解词(resolved_query) + 14 字段 QU 槽位(slots)。下游消费等价键
  （_conv_referential / _conv_need_retrieval / _conv_resolved_query）实现「零改动」。

级联（阶段二）：
  - L1：始终跑 query_understanding._rule_parse 产出 slots 基线（高置信路径 /
        兜底用）；纯寒暄由 L1 规则（含扩集）命中即终局：不检索、识别零 LLM——寒暄语仍由调用方 generate_greeting 做一次轻量生成（失败回退默认模板）；规则漏判的寒暄照常进 L2/L3，模型判 GREETING 即终局。
  - L2：intent_router 系统 key 小模型（Qwen3.5-4B）做高置信拦截，
        conf ≥ 接受阈值 → 直接路由（合并 L2 route + L1 slots）。
  - L3：平台统一大模型，合并 judge+classify+QU 判定，一次输出
        UnifiedIntentResult；L2 低置信 / 不可用时下放。阶段三澄清闭环已接入。
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

from omnibox_agent.agent.orchestration.router import IntentRoute
from omnibox_agent.core.config import get_config
from omnibox_agent.models.query import Intent, QueryUnderstandingResult

log = logging.getLogger(__name__)


async def _emit_intent(route: Any, source: str, confidence: float,
                       needs_retrieval: bool, intent: Any, task_complexity: Any) -> None:
    """发布意图识别结果事件（事件驱动观测；订阅方如 LogSubscriber 落日志）。"""
    try:
        from omnibox_agent.agent.events import current_request_id, emit
        await emit("intent", phase="ask", request_id=current_request_id(),
                   route=str(route), source=source, confidence=confidence,
                   needs_retrieval=bool(needs_retrieval),
                   intent=str(intent), task_complexity=str(task_complexity))
    except Exception:
        pass




# ── 统一输出结构 ────────────────────────────────────────────────────────────

@dataclass
class UnifiedIntentResult:
    """统一意图识别器的单次输出（技术方案 §9.1）。

    slots 为 14 字段 QU 槽位（= QueryUnderstandingResult），下游 ParseStep
    直接据此构造 perception，跳过单独的 parse_query LLM 调用（防御：非法则回退）。
    """

    route: IntentRoute
    confidence: float = 1.0
    needs_resolution: bool = False   # D1：脱离上下文是否读不懂（需指代消解）
    needs_retrieval: bool = True     # D2：是否需检索收藏库 / 调工具
    task_complexity: str = "single"  # D3：single | multi
    resolved_query: str = ""         # 指代消解后的可检索查询词（L3 内联产出）
    slots: QueryUnderstandingResult | None = None  # 14 字段 QU 槽位
    comment: str = ""                # 澄清说明（阶段三用，阶段一恒空）
    candidates: list[dict] = field(default_factory=list)  # 阶段三用，阶段一恒空
    source: str = "l3"               # 命中来源：l1 | l2 | l3 | rule_fallback（观测用）
    # ── 阶段三 · 意图识别澄清闭环（§5.2 / §6）──
    # L3 低置信（conf < intent_l3_accept）且模型产出澄清信号（comment/candidates）
    # 时置 needs_clarify=True，触发澄清而非直接路由：
    #   clarify_type="A" → 意图清楚仅缺槽位，comment 说明缺什么（用户补充后规则合并）
    #   clarify_type="B" → 意图模糊，candidates 列 2~3 个候选（B1 点选 / B2 重述）
    needs_clarify: bool = False
    clarify_type: str = ""           # "A" | "B" | ""（未澄清）
    clarify_comment: str = ""        # 类型 A 的澄清问题（追问缺失槽位）
    clarify_candidates: list[dict] = field(default_factory=list)  # 类型 B 的候选（label+route+slots）

    def to_dict(self) -> dict:
        return {
            "route": self.route.value,
            "confidence": self.confidence,
            "needs_resolution": self.needs_resolution,
            "needs_retrieval": self.needs_retrieval,
            "task_complexity": self.task_complexity,
            "resolved_query": self.resolved_query,
            "slots": self.slots.model_dump() if self.slots is not None else None,
            "comment": self.comment,
            "candidates": self.candidates,
            "source": self.source,
            "needs_clarify": self.needs_clarify,
            "clarify_type": self.clarify_type,
            "clarify_comment": self.clarify_comment,
            "clarify_candidates": self.clarify_candidates,
        }


# ── L1 寒暄规则（确定性，零成本） ──────────────────────────────────────────

# 纯寒暄/问候/致谢词集合（去掉标点/空白后整个 query 必须仅由这些词组成，
# 否则视为含任务内容，交 L3 判定）。
_GREETING_WORDS = {
    "你好", "您好", "你好呀", "您好呀", "嗨", "哈喽", "哈啰", "哈喽", "hi", "hello",
    "hey", "在吗", "在不在", "有人吗", "早上好", "上午好", "下午好", "晚上好",
    "晚安", "谢谢", "感谢", "多谢", "辛苦了", "好久不见", "久等了", "嘿",
}
_GREETING_POLITE = {"呀", "啊", "哦", "啦", "呢", "哈", "嘛", "嘞", "哟", "诶"}
_STRIP_RE = re.compile(r"[\s，,。.!！?？~～、；;:：'（）()\[\]【】]+")


def _rule_is_greeting(query: str) -> bool:
    """L1 纯寒暄判定：整个 query 仅由寒暄/礼貌词构成。

    命中即终局（greeting 路线，不检索；路由后由 generate_greeting 调 LLM 生成寒暄+提问模板）。含任务内容（找/收藏/帮/
    怎么/什么…）的 query 不命中，交 L3。
    """
    q = (query or "").strip().lower()
    if not q:
        return False
    q = _STRIP_RE.sub("", q)
    if not q:
        return False
    # 长度上限：正常寒暄不会很长；过长视为含内容
    if len(q) > 24:
        return False
    # 逐 token 拆解：把连续礼貌后缀拆出后，主体必须是寒暄词
    rest = q
    while rest:
        matched = False
        for w in _GREETING_WORDS:
            if rest == w or rest.startswith(w):
                rest = rest[len(w):]
                matched = True
                break
        if not matched:
            # 尝试剥离一个礼貌后缀再继续
            stripped = False
            for p in _GREETING_POLITE:
                if rest.startswith(p):
                    rest = rest[len(p):]
                    stripped = True
                    break
            if not stripped:
                # 剩余片段既非寒暄词也非礼貌后缀 → 含任务内容
                if rest:
                    return False
                break
    return True


# 寒暄扩集规则（实际在 recognize_intent 的 L1 段短路，见 _rule_is_greeting_extended）：
# 覆盖 L1 严格规则漏判、但明显「无检索诉求」的寒暄——助手元信息询问 / 娱乐陪伴 /
# 情绪倾诉 / 无收藏诉求的观点闲聊 / 话题切换。命中即视为 greeting，进入 L2/L3 之前
# 零成本短路，避免被误路由到 ask/dag 触发无谓检索（对应四管线测试 g12–g20）。
# 仅作「无检索意图」的强信号，不替代 L1 严格规则（L1 仍零成本优先命中）。
_GREETING_EXT_RE = [
    # 助手元信息询问
    re.compile(r"^(你是谁|你叫什么名字?|你叫什么|你的名字|"
               r"你是什么(助手|机器人|ai|人工智能|程序|模型)|"
               r"你是(机器人|ai|人工智能|程序|模型)吗)$"),
    re.compile(r"^你能?(做|帮|提供|干)什么$"),
    re.compile(r"^你会做什么$"),
    re.compile(r"^你有什么(功能|用(处)?|本事)$"),
    re.compile(r"^你怎么用$"),
    # 娱乐 / 陪伴闲聊
    re.compile(r"^讲(个|一[段个])?(笑话|故事|段子)$"),
    re.compile(r"^唱(首|个|一[首支])?歌$"),
    re.compile(r"^陪我(聊天|聊会儿|聊会儿天|聊会|说说话|说会儿|说会|玩会儿|玩会)$"),
    re.compile(r"^(我?好?无聊(啊|呀|呢|哦|啦|哈)?|无聊死了)$"),
    re.compile(r"^我?心情(不)?(太)?好$"),
    re.compile(r"^今天心情(不)?(太)?好$"),
    # 无收藏诉求的观点闲聊（仅限明确的 AI/机器/未来等抽象议题，避免误伤「你觉得这家店怎样」）
    re.compile(r"^(你觉得|我觉得|你认为|你以为|我想问你|你怎么看|你怎么看待|你怎么想).{0,30}"
               r"(人工智能|ai|机器人|机器|大模型|chatgpt|未来)"),
    re.compile(r"^人工智能(会|能|会不会).{0,20}(取代|代替|超越)"),
    re.compile(r"^机器人(会|能|会不会).{0,20}(取代|代替|超越)"),
    re.compile(r"^你怎么(看|看待|想|认为)人工智能"),
    # 话题切换
    re.compile(r"^(聊点?别的|说点?别的|换个?话题|我们聊点?别的吧?|换个话题吧?)$"),
]

# 检索意图关键词：命中即视为「有任务内核」，即使表层像寒暄也必须走检索路线
# （保护四管线对照组 n01–n05：寒暄外壳 + 任务内核不得判 greeting）。
_RETRIEVAL_HINT_RE = re.compile(
    r"(收藏|找一?下|找找|查一?下|搜一?下|搜搜|查查|推荐|总结|盘点|整理|"
    r"多少(条|个|篇)?|几个|有哪些|有啥|列出来|列一?下|对比|攻略|报告|分析|"
    r"帮我找|我想找|我想知道|帮我看|帮我查)"
)


def _rule_is_greeting_extended(query: str) -> bool:
    """寒暄扩集识别：覆盖 L1 严格规则漏判的明显寒暄，且无任何检索意图。

    实际调用点在 recognize_intent 的 L1 段（进 L2/L3 之前，source=l1_greeting）；
    L2/L3 分支对同一规则保留调用作防御兜底（因 L1 命中即返回，理论上冗余）。
    识别零 LLM——不替代 L1 零成本严格规则。
    """
    q = (query or "").strip().lower()
    if not q:
        return False
    q = _STRIP_RE.sub("", q)
    if not q:
        return False
    # 含检索意图关键词 → 有任务内核，排除
    if _RETRIEVAL_HINT_RE.search(q):
        return False
    # 剥离尾部礼貌/语气词后再匹配（如「讲个笑话听听」「陪我聊会儿天吧」）
    qc = q
    _TAIL = _GREETING_POLITE | {"吧", "呗", "噢", "喔", "听", "听听"}
    while qc and qc[-1] in _TAIL:
        qc = qc[:-1]
    if not qc:
        return False
    for rx in _GREETING_EXT_RE:
        if rx.match(qc):
            return True
    return False


# ── L1 规则槽位（基线 / 兜底） ────────────────────────────────────────────

def _rule_parse_slots(query: str) -> QueryUnderstandingResult:
    """L1 始终跑 _rule_parse 产出 slots 基线（高置信路径 / 兜底）。"""
    from omnibox_agent.services.query_understanding import _rule_parse
    return _rule_parse(query)


# ── L1 确定性判定（高置信拦截，阶段二新增） ──────────────────────────────────

# 显式指代 / 省略主语 / 编号指代 / 回指上文：脱离上下文读不懂，必须交由 L2/L3
# 做指代消解（resolved_query）。命中即标记「疑似指代」，不自行路由。
_ANAPHORA_RE = re.compile(
    r"(它|它们|它们|这个|那个|这些|那些|这|那|这儿|那儿|这边|那边|"
    r"上面|上边|前面|前边|以下|以下|刚才|刚刚|上次|上回|上一次|之前|"
    r"这次|这回|这轮|本轮|前一?轮前?一?段|前一?条|上一?条|上一条?|"
    r"第一个|第二个|第三个|第四个|第五个|第六个|第七个|第八个|第九个|第十个|"
    r"第[一二三四五六七八九十]+个|"
    r"第一?点|第二?点|第三?点|第四?点|第五?点|第[一二三四五六七八九十]+点|"
    r"第一?条|第二?条|第三?条|第[一二三四五六七八九十]+条|"
    r"前者|后者|另一边|另一种|另外一种|另一种|之前的|上面的|上面的那)"
)


def _rule_l1_decide(query: str, slots: QueryUnderstandingResult,
                    history: list[dict] | None = None) -> tuple[IntentRoute | None, bool]:
    """L1 确定性判定（§4.1）。

    返回 (确定性路由, 疑似指代)：
      - (route, False)：命中高频确定信号（count/exist/list 固定话术）且
        **模型侧看不到任何近期上下文** → 直接路由 ask，丢弃 L2（零 LLM 调用）。
      - (None, True)：命中显式指代 / 省略主语 / 编号指代 → 标记疑似指代，
        必须等 L2 出 resolved_query 才能路由（不自行消解）。
      - (None, False)：无确定信号、非指代；或有确定信号但存在近期上下文
        （可能省略主题）→ 交给 L2 判定（高置信走 L2，低置信再下放 L3）。

    ⚠️ 两处保守设计：
      1) 疑似指代检查优先于通用列表判定：避免「那家店」(3 字→GENERAL_LIST 误判)
         被当成确定性列表而漏掉指代消解。
      2) 确定性意图的短路**仅在模型侧看不到任何近期上下文时生效**（首轮，
         或历史全超 12h 窗口）。有近期上下文时一律放弃短路——省略主题的
         query（「有哪些推荐的」「有几条」）不含任何指代词，正则拦不住，
         一旦短路就永远走不到 L2 / L3 的消解（实测 badcase：先问「我收藏的
         AI 内容有哪些」再问「有几条」→ 数的是全库而非 AI 主题）。
    """
    q = (query or "").strip()
    # 1) 疑似指代优先：短 query + 含指代词 → 交给 L2 消解
    if len(q) <= 24 and _ANAPHORA_RE.search(q):
        return None, True
    # 2) 确定性意图：count / exist_check / general_list（规则已抽准）→ 直接 ask
    if slots.intent in (Intent.COUNT, Intent.EXIST_CHECK, Intent.GENERAL_LIST):
        # 仅在模型侧看不到近期上下文时才短路。有上下文就可能省略主题，
        # 而省略主题不含指代词、正则拦不住，短路即永久丢失消解机会。
        if _has_recent_context(history):
            return None, False
        return IntentRoute.ASK, False
    return None, False


def _has_recent_context(history: list | None) -> bool:
    """模型侧（L2/L3）能否看到近期上下文——决定 L1 敢不敢短路。

    优先按 12h 时间窗精确判断，与 L2/L3 的上下文可见性口径一致
    （同一个 _filter_recent_history）。

    ⚠️ 退化分支：历史条目缺 ts 时时间窗判不了，退化为「有历史即视为有
    上下文」——保守放弃短路。原因：session_store.merge_history 补进来的
    前端注入条目只有 role/content/kind/meta、不带 ts（:582-584），而
    _filter_recent_history 会静默丢弃无 ts 条目。若此处也跟着判空，fresh
    session 回退到注入 history 的场景（memory_manager.py:326-330）会永远
    短路，本次修复完全失效。宁可多跑一次 L2，也不能让省略主题的 query
    永久丢失消解机会。
    """
    if not history:
        return False
    if _filter_recent_history(history):
        return True
    return not any(isinstance(m, dict) and m.get("ts") for m in history)


# ── L2 小模型（系统 key，只出路由 + 三正交维度 + resolved_query） ─────────────

@dataclass
class _L2Result:
    """L2 轻量输出（§4.2）：route + confidence + D1/D2/D3 标志 + resolved_query。

    槽位（slots）由 L1 _rule_parse 提供，L2 不产出。
    """
    route: IntentRoute
    confidence: float = 0.0
    needs_resolution: bool = False
    needs_retrieval: bool = True
    task_complexity: str = "single"
    resolved_query: str = ""


_L2_TOOL = {
    "type": "function",
    "function": {
        "name": "output_intent",
        "description": (
            "意图路由识别（轻量）：仅输出路由路线(route)、自评估置信度(confidence)、"
            "三个正交维度标志(needs_resolution/needs_retrieval/task_complexity)与"
            "指代消解词(resolved_query)。不要抽取 14 字段查询槽位。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "route": {
                    "type": "string",
                    "enum": ["greeting", "conversation", "ask", "dag"],
                    "description": "greeting=寒暄(不检索); conversation=会话指代纯回顾(不需检索); ask=简单单步检索; dag=复杂多步编排",
                },
                "confidence": {
                    "type": "number",
                    "description": "0~1 自评估置信度",
                },
                "needs_resolution": {
                    "type": "boolean",
                    "description": "D1：该 query 脱离上下文是否读不懂（需指代消解）",
                },
                "needs_retrieval": {
                    "type": "boolean",
                    "description": "D2：是否需要检索收藏库 / 调工具",
                },
                "task_complexity": {
                    "type": "string",
                    "enum": ["single", "multi"],
                    "description": "D3：单步(single) or 多步(multi)",
                },
                "resolved_query": {
                    "type": "string",
                    "description": "D1 消解后的可独立检索查询词；不需消解则为空字符串",
                },
            },
            "required": [
                "route", "confidence", "needs_resolution",
                "needs_retrieval", "task_complexity", "resolved_query",
            ],
        },
    },
}


_L2_SYSTEM_PROMPT = """你是 用户收藏内容知识库智能助手 的路由识别器（轻量小模型）。用户基于私人收藏库提问，你输出：路由路线(route)、自评估置信度(confidence)、三个正交维度标志(needs_resolution/needs_retrieval/task_complexity)，以及 needs_resolution=true 时的指代消解词(resolved_query)。不做完整 14 字段查询理解槽位抽取（keywords/embedding_query/time_range/platform/tags/recency/limit_count/intent/want_classify 等由 L3 负责）。

【四路线】
- greeting：纯寒暄/问候/致谢/闲聊/助手元信息询问（如「你是谁」「你叫什么名字」「你能做什么」）/娱乐陪伴（「讲个笑话」「陪我聊会儿天」）/情绪倾诉（「今天心情不太好」）/无收藏诉求的观点闲聊（「你觉得人工智能会取代人类吗」）/话题切换（「我们聊点别的吧」）。——只要用户没有检索自己收藏库的真实诉求，就判 greeting；不检索、不依赖记忆。
- conversation：会话指代纯回顾——答案就在最近对话自身、不需检索收藏库（如「上面说了什么」「总结我们刚才聊的」）。⚠️ 仅当 needs_retrieval=false 时才能判 conversation；若仍需检索收藏内容（如「上面说的那家店在哪」），必须判 ask 或 dag 并给出 resolved_query。
- ask：简单路线——需检索收藏库、单次解决（事实查询/存在性/计数/列举/单主题检索）。
- dag：复杂路线——需多步编排/规划/综合（对比分析/攻略/报告/深度分析）。

【三个正交维度】
- needs_resolution：query 脱离上下文是否读不懂（含指代词/省略主语/编号指代/回指上文某部分）。读不懂=true。
- needs_retrieval：靠已有信息能否答，还是需查收藏库/调工具。需查=true。
- task_complexity：单次解决=single，需多步编排/规划/综合=multi。

【关键：有历史上下文 ≠ 会话指代】
- 多轮对话中用户的新问题可能完全独立（需检索），也可能依赖上文。
- 仅当答案就在会话记忆里、不需检索新内容时，才判 route=conversation（needs_retrieval=false）。
- 若会话指代但仍需检索（如「上面提到的那家店在哪」「第三点有哪些推荐的」），route 应为 ask 或 dag（按 D3），needs_resolution=true 且 resolved_query 给出消解后的可检索词。

【指代消解】
- needs_resolution=true 时必须给出 resolved_query：结合最近对话把编号/指代消解成**可独立检索的查询词**（如「第三点有哪些推荐的」+ 上轮「1.美食 2.旅行 3.AI/职场」→「AI/职场 相关收藏推荐」）。
- 禁止保留「第几点」「那个」等指代原文；编号必须消解成主题词。
- needs_resolution=false 时 resolved_query 为空字符串。

【主题延续（省略主语 / 省略主题）】
- 最近对话已确立主题、而当前问题省略了它（如先问「我收藏的 AI 内容有哪些」再问「有几条」「有哪些推荐的」「再说说」），
  即使 query 不含「这个/那个/第几点」等指代词，也必须判 needs_resolution=true。
- 此时 resolved_query 必须**补回被省略的历史主题**（如「有几条」→「AI 相关收藏 有几条」），
  禁止只保留当前维度词而丢掉历史主题。
- 最近对话为空（无上文）时不存在省略，按字面判定，不要臆造主题。

【置信度校准——必须按可观测信号给分，禁止一律填 0.95】
confidence 表示「你有多大把握这条 route 判对」，必须随信号强弱浮动，不得恒为 0.95：
  · 0.90~0.99（高把握）：单意图且信号明确——
       - 纯寒暄/元信息/闲聊 → greeting，0.95~0.99
       - 明确计数/存在性/平台过滤/单主题检索，以及「归类/总结/盘点/列举收藏信息」（仅检索后归纳呈现已有内容，不产出新文档） → ask，0.92~0.96
       - 明确多步编排/生成新文档（含「攻略/对比/逐日/体系化/用户画像/预算/深度分析/报告/城市地图/必吃清单」等） → dag，0.90~0.97
  · 0.60~0.78（中把握，需指代消解）：query 含指代词/编号/省略主语（它/这个/上面/第一点/第二步/那家/OPS），脱离上下文读不懂 → needs_resolution=true；此时无论最终 route 为何，confidence 不得超过 0.78（你并未真正读懂原意）。
  · 0.50~0.70（低把握，路线模糊）：query 明确要求「写攻略/报告/对比/分析并给建议」等二次加工、但又像单次检索时 → confidence 0.5~0.7（如「挑一家本周末去的咖啡馆并给理由」可 ask 可 dag）。注意：「归类/总结/盘点已有收藏」本质是无二次加工的单次检索呈现 → 一律判 ask（0.85~0.95），不要因含「总结/归类」词就降为模糊。
  · <0.50（很低）：完全无法确定路线 → 0.4~0.5。
示例：
  - 「我收藏了多少条美食」 → route=ask, confidence=0.96（信号明确）
  - 「上面说的那家店在哪」 → route=ask, needs_resolution=true, confidence=0.70（指代未消解）
  - 「刚才你总结的第一点什么意思」 → route=conversation, needs_resolution=true, confidence=0.72（指代未消解）
  - 上文谈过 AI 收藏，「有几条」 → route=ask, needs_resolution=true, resolved_query="AI 相关收藏 有几条", confidence=0.72（省略主题，非指代词）
  - 上文谈过 AI 收藏，「有哪些推荐的」 → route=ask, needs_resolution=true, resolved_query="AI 相关收藏推荐", confidence=0.72（主题延续）
  - 「把我的收藏按主题归类一下」 → route=ask, confidence=0.92（归类=归纳呈现已有收藏，非生成新文档）
  - 「帮我总结收藏里静安咖啡馆的信息」 → route=ask, confidence=0.92（仅归纳呈现已有收藏，非多步综合）
  - 「帮我从收藏里挑一家本周末去的咖啡馆」 → route=dag, confidence=0.68（挑一家可 ask 可 dag，模糊）

严格调用 output_intent 工具输出全部字段。"""


def _build_l2_messages(query: str, history: list[dict]) -> list[dict]:
    """构造 L2 系统 + 用户消息（轻量，含最近对话供指代消解）。"""
    from omnibox_agent.services.system_context import time_qu_hint

    today_hint = time_qu_hint()
    system = _L2_SYSTEM_PROMPT.replace("{TIME_HINT}", today_hint) if "{TIME_HINT}" in _L2_SYSTEM_PROMPT else _L2_SYSTEM_PROMPT

    msgs = [{"role": "system", "content": system}]

    # 最近对话上下文（限 12h、约 2000 字，对齐 L3 _build_l3_messages 与
    # parse_query 行为）。原为 1200/每条 150：4B 小模型上下文理解本就弱于
    # 大模型，再少给 40% 素材会在长回答场景下截断被指代的那条（模型看不到
    # 残缺却仍可能给高 conf，从而逃过下放 L3），故与 L3 拉齐。
    recent = _filter_recent_history(history) if history else []
    if recent:
        ctx_parts = []
        total = 0
        for m in reversed(recent):
            c = (m.get("content") or "")
            if len(c) > 200:
                c = c[:200]
            line = f"[{m.get('role', 'user')}]: {c}"
            if total + len(line) > 2000:
                break
            ctx_parts.insert(0, line)
            total += len(line)
        if ctx_parts:
            msgs.append({"role": "user", "content": "【最近对话上下文】\n" + "\n".join(ctx_parts)})

    msgs.append({"role": "user", "content": f"【用户问题】\n{query}"})
    return msgs


def _parse_l2_data(data: dict, query: str) -> _L2Result | None:
    """把 L2 输出的扁平字段解析为 _L2Result（function calling / JSON 通用）。"""
    if not isinstance(data, dict) or not data.get("route"):
        return None
    raw_route = str(data["route"]).strip().lower()
    try:
        route = IntentRoute(raw_route)
    except ValueError:
        route = IntentRoute.ASK

    confidence = float(data.get("confidence", 0.0) or 0.0)
    if not (0.0 <= confidence <= 1.0):
        confidence = 0.0

    task_complexity = str(data.get("task_complexity", "single") or "single").strip().lower()
    if task_complexity not in ("single", "multi"):
        task_complexity = "single"

    resolved_query = str(data.get("resolved_query") or "").strip()

    return _L2Result(
        route=route,
        confidence=confidence,
        needs_resolution=bool(data.get("needs_resolution", False)),
        needs_retrieval=bool(data.get("needs_retrieval", True)),
        task_complexity=task_complexity,
        resolved_query=resolved_query,
    )


async def _call_l2(query: str, history: list[dict]) -> _L2Result | None:
    """L2 小模型（系统 key，§4.2）：只出 route + conf + D 标志 + resolved_query。

    走 intent_router 系统 key 独立客户端。优先 function calling（tool_choice
    强制指名）；模型拒绝 tools（400/422）→ on_reject="raise" 落 JSON 模式兜底。

    无系统 key → 直接返回 None（调用方下放 L3，等价于阶段一纯 L1+L3 行为）。
    """
    from omnibox_agent.services.llm_langchain import (
        ToolRejectError, call_with_tools, generate,
    )

    cfg = get_config().intent_router
    if not cfg.enabled:
        log.info("L2 intent: disabled (INTENT_L2_ENABLED=false), skipping -> L3")
        return None
    if not cfg.api_key:
        log.info("L2 intent: no system key configured, skipping -> L3")
        return None

    # 独立系统-key 客户端：仅本函数内构造（L2 小模型，非统一大模型）。
    l2_ai_config = {
        "modelName": cfg.model_name,
        "baseUrl": cfg.base_url,
        "apiKey": cfg.api_key,
    }
    messages = _build_l2_messages(query, history)

    # --- Layer 1: function calling ---
    try:
        reply = await call_with_tools(
            messages,
            tools=[_L2_TOOL],
            ai_config=l2_ai_config,
            tool_choice={"type": "function", "function": {"name": "output_intent"}},
            temperature=0.0,
            max_tokens=256,
            no_thinking=True,
            on_reject="raise",
        )
        for tc in reply.tool_calls or []:
            args = tc.get("arguments", "{}")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except (json.JSONDecodeError, TypeError):
                    args = {}
            res = _parse_l2_data(args, query)
            if res is not None:
                return res
        log.warning("L2 intent: tool_choice returned no usable tool_calls, falling back to JSON")
    except ToolRejectError as e:
        log.info("L2 intent: model rejected tool_choice (status=%d), JSON fallback", e.status_code)
    except Exception as e:
        log.warning("L2 intent function-calling failed: %r, JSON fallback", e)

    # --- Layer 2: JSON 兜底 ---
    try:
        json_instruction = (
            "请直接输出 JSON（不要调用工具），字段与 output_intent 工具一致："
            '{"route":"greeting|conversation|ask|dag","confidence":0.0~1.0,'
            '"needs_resolution":false,"needs_retrieval":true,"task_complexity":"single|multi",'
            '"resolved_query":""}'
        )
        json_messages = messages + [{"role": "user", "content": json_instruction}]
        content = await generate(
            json_messages,
            ai_config=l2_ai_config,
            temperature=0.0,
            max_tokens=256,
            no_thinking=True,
            response_format={"type": "json_object"},
        )
        data = _extract_json(content)
        if isinstance(data, dict) and data.get("route"):
            return _parse_l2_data(data, query)
    except Exception as e:
        log.warning("L2 intent JSON fallback failed: %r", e)

    return None


# ── L3 大模型（合并 judge + classify + QU） ───────────────────────────────

# function calling schema（扁平结构：route + D 标志 + 14 字段槽位）。
# 与 JSON 兜底模式共用同一组字段，解析器对两者统一处理（见 _parse_l3_data）。
_INTENT_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "output_intent",
        "description": (
            "统一意图识别：一次输出路由(route)、置信度(confidence)、三个正交维度"
            "标志(needs_resolution/needs_retrieval/task_complexity)、指代消解词"
            "(resolved_query) 与 14 字段查询理解槽位。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "route": {
                    "type": "string",
                    "enum": ["greeting", "conversation", "ask", "dag"],
                    "description": "greeting=寒暄(不检索); conversation=会话指代纯回顾(不需检索); ask=简单单步检索; dag=复杂多步编排",
                },
                "confidence": {
                    "type": "number",
                    "description": "0~1 自评估置信度",
                },
                "needs_resolution": {
                    "type": "boolean",
                    "description": "D1：该 query 脱离上下文是否读不懂（需指代消解）",
                },
                "needs_retrieval": {
                    "type": "boolean",
                    "description": "D2：是否需要检索收藏库 / 调工具",
                },
                "task_complexity": {
                    "type": "string",
                    "enum": ["single", "multi"],
                    "description": "D3：单步(single) or 多步(multi)",
                },
                "resolved_query": {
                    "type": "string",
                    "description": "D1 消解后的可独立检索查询词；不需消解则为空字符串",
                },
                "intent": {
                    "type": "string",
                    "enum": ["search_and_summarize", "exist_check", "count", "general_list"],
                    "description": "正交语义意图：默认 search_and_summarize",
                },
                "keywords": {"type": "array", "items": {"type": "string"}},
                "embedding_query": {"type": "string", "description": "去功能词后的干净检索词"},
                "recency": {"type": "boolean", "description": "是否要求按收藏时间排序(最近/最新)"},
                "time_range_start": {"type": ["string", "null"], "description": "YYYY-MM-DD 或 null"},
                "time_range_end": {"type": ["string", "null"], "description": "YYYY-MM-DD 或 null"},
                "platform": {
                    "type": ["string", "null"],
                    "description": "douyin/kuaishou/xiaohongshu/bilibili/weibo/zhihu/wechat/toutiao 或 null",
                },
                "tags": {"type": "array", "items": {"type": "string"}},
                "author": {"type": ["string", "null"], "description": "明确提到的作者/博主/UP主"},
                "content_kind": {
                    "type": ["string", "null"],
                    "enum": ["text", "image", "video", "mixed", None],
                    "description": "用户明确要求的内容类型",
                },
                "entities": {"type": "array", "items": {"type": "string"}},
                "required_aspects": {"type": "array", "items": {"type": "string"}},
                "subqueries": {"type": "array", "items": {"type": "string"}},
                "explicit_limit": {"type": "boolean", "description": "是否明确有界查询(计数/时间窗/指定条数)"},
                "limit_count": {"type": ["integer", "null"], "description": "用户显式指定条数，未指定为 null"},
                "want_classify": {"type": "boolean", "description": "用户是否要求分类/盘点/梳理收藏"},
                "classify_by": {
                    "type": ["string", "null"],
                    "enum": ["platform", "theme", "tag", "type", "topic", "content", None],
                    "description": "分类维度；未指定为 null",
                },
                "exclude_platform": {"type": "boolean", "description": "用户是否明确说不要按平台分类"},
                "comment": {"type": "string", "description": "如需澄清的说明，无则空字符串"},
                "candidates": {
                    "type": "array",
                    "description": (
                        "（仅澄清类型 B 输出）意图模糊时列 2~3 个接近理解的业务候选，"
                        "每候选含 label(自然语言，对用户可见) + route + 可选 resolved_query/"
                        "intent/keywords 供点选后直接执行；confidence ≥ 阈值时不填"
                    ),
                    "items": {
                        "type": "object",
                        "properties": {
                            "label": {"type": "string", "description": "用户可见的自然语言业务描述"},
                            "route": {"type": "string", "enum": ["greeting", "conversation", "ask", "dag"]},
                            "reason": {"type": "string", "description": "为什么可能是这个意图"},
                            "intent": {"type": "string", "enum": ["search_and_summarize", "exist_check", "count", "general_list"]},
                            "keywords": {"type": "array", "items": {"type": "string"}},
                            "resolved_query": {"type": "string", "description": "该候选对应的可检索查询词"},
                        },
                        "required": ["label", "route"],
                    },
                },
            },
            "required": [
                "route", "confidence", "needs_resolution", "needs_retrieval",
                "task_complexity", "resolved_query", "intent", "keywords",
                "embedding_query", "recency", "platform", "tags",
                "explicit_limit", "want_classify", "classify_by", "exclude_platform",
            ],
        },
    },
}


_L3_SYSTEM_PROMPT = """你是 用户收藏内容知识库智能助手 的统一意图识别器。用户基于自己的私人收藏库提问，你需要一次性判断：路由路线、三个正交维度（D1 指代完备性 / D2 检索需求 / D3 任务复杂度）、指代消解词，以及 14 字段查询理解槽位。

{TIME_HINT}
【四路线定义】
- greeting：纯寒暄/问候/致谢/闲聊（如「你好」「谢谢」）、助手元信息询问（「你是谁」「你叫什么名字」「你能做什么」）、娱乐陪伴（「讲个笑话」「陪我聊会儿天」）、情绪倾诉（「今天心情不太好」）、无收藏诉求的观点闲聊（「你觉得人工智能会取代人类吗」）、话题切换（「我们聊点别的吧」）——只要用户没有检索自己收藏库的真实诉求，就判 greeting；不检索、不依赖记忆。
- conversation：会话指代纯回顾——用户问的是上一轮回答/最近对话自身的内容（如「总结上面的内容」「上面说了什么」），且不需要检索收藏库获取新内容。
- ask：简单路线——需检索收藏库、单次解决（事实查询/存在性/计数/列举/单主题检索）。
- dag：复杂路线——需多步编排/规划/跨文档综合（对比分析/攻略/报告/深度分析/用户画像/预算清单）。

【简单↔复杂边界（避免误判）】
- 「归类 / 总结 / 盘点 / 列举 / 梳理」**已有收藏信息**（仅检索后归纳呈现，无二次加工）→ ask（single）。如「把我的收藏按主题归类一下」「总结收藏里静安咖啡馆的信息」「盘点我收藏的美食」都判 ask。
- 「攻略 / 报告 / 对比 / 深度分析 / 用户画像 / 预算清单 / 体系化大纲 / 给建议」等需要**生成新文档或多步综合** → dag（multi）。如「写一份巴厘岛攻略」「对比小红书和大众点评」「分析我的口味偏好并给建议」。
- 区分要点：看 query 是否要求产出**新的结构化成果/多步推理**；只是整理呈现收藏本身 → ask。

【三个正交维度】
- D1 needs_resolution：query 脱离上下文是否读不懂（含指代词/省略主语/编号指代/回指上文某部分）。读不懂=true。
- D2 needs_retrieval：靠已有信息能否答，还是需查收藏库/调工具。需查=true。
- D3 task_complexity：单次解决=single，需多步编排/规划/综合=multi。

【关键：有历史上下文 ≠ 会话指代】
- 多轮对话中，用户的新问题可能完全独立（需检索），也可能依赖上文。
- 仅当答案就在会话记忆里、不需检索新内容时，才判 route=conversation。
- 若会话指代但仍需检索（如「上面提到的那家店在哪」「第三点有哪些推荐的」），route 应为 ask 或 dag（按 D3），D1=true 且 resolved_query 给出消解后的可检索词。

【指代消解】
- needs_resolution=true 时必须给出 resolved_query：结合最近对话把编号/指代消解成**可独立检索的查询词**（如「第三点有哪些推荐的」+ 上轮「1.美食 2.旅行 3.AI/职场」→「AI/职场 相关收藏推荐」）。
- 禁止保留「第几点」「那个」等指代原文；编号必须消解成主题词。
- needs_resolution=false 时 resolved_query 为空字符串。

【14 字段槽位（= 查询理解 QU）】
- intent：search_and_summarize(默认) / exist_check(有没有) / count(多少/几个) / general_list(我收藏了什么)。
- keywords：核心关键词数组。
- embedding_query：去除「帮我找/有没有/收藏的」等功能词后的干净检索词。
- recency：用户明确要求按收藏时间排序（最近/最新）时为 true，此时 time_range 通常为 null。
- time_range_start/end：仅当用户明确给出时间范围（最近一周/上个月/今天/昨天）时填 YYYY-MM-DD，否则 null。相对时间必须按当前日期换算成绝对日期。
- platform：douyin/kuaishou/xiaohongshu/bilibili/weibo/zhihu/wechat/toutiao 或 null。
- tags：用户指定标签数组。
- author：仅当用户明确提到作者、博主、UP主或账号名时填写，否则 null。
- content_kind：仅在用户明确要求视频、图文、图片或混合内容时填写。
- entities：问题中需要精确命中的地点、店名、产品、品牌、人物；不得臆造。
- required_aspects：问题要求回答覆盖的方面，如价格、地址、营业时间、口味、优缺点、插座。
- subqueries：1~2 条互补检索词，补充同义表达或问题方面，不得与 embedding_query 完全相同。
- explicit_limit：明确有界查询（计数/时间窗/指定条数）为 true，聚合/总结类为 false。
- limit_count：用户显式指定条数（如「给我10条」），未指定为 null。
- want_classify / classify_by / exclude_platform：用户是否要求分类/盘点，及其维度（theme/tag/type/platform/topic/content），exclude_platform=true 时 classify_by 留 null。

【主题延续】当前问题若省略了前面对话已确立的主题，resolved_query 与 embedding_query 必须补全省略的主题，禁止只保留当前维度词而丢掉历史主题。

【低置信澄清（重要）】当你对"走哪条路线 / 缺什么关键信息"没有把握时（self-confidence < 0.7），**不要强行路由**，改为输出澄清信号让系统向用户追问：
  - 若意图基本清楚、只是缺一个槽位（如不知道按时间/平台/主题哪个维度）→ comment 写一句自然语言澄清问题（如"你想按什么维度盘点：主题、标签还是平台？"），route 仍按你的最佳判断填，candidates 留空。
  - 若意图模糊、几种理解都接近 → candidates 列 2~3 个候选，每候选含 label(用户可见的自然语言，如"帮你数一数收藏里有多少条相关内容") + route + 可选 resolved_query/intent/keywords（供用户点选后直接执行）；comment 留空。
  - confidence ≥ 0.7 且路线明确时：正常路由，comment 与 candidates 都留空。
禁止在 confidence < 0.7 时仍只输出 route 而无任何澄清信号——低置信必须伴随 comment 或 candidates 之一。

严格调用 output_intent 工具输出全部字段；comment/candidates 无澄清需求时为空。"""


def _build_l3_messages(query: str, history: list[dict]) -> list[dict]:
    """构造 L3 系统 + 用户消息（合并 judge + classify + QU 指令）。"""
    from omnibox_agent.services.system_context import time_qu_hint

    today_hint = time_qu_hint()
    system = _L3_SYSTEM_PROMPT.replace("{TIME_HINT}", today_hint)

    msgs = [{"role": "system", "content": system}]

    # 最近对话上下文（限 12h、约 2000 字，对齐 parse_query 行为）
    recent = _filter_recent_history(history) if history else []
    if recent:
        ctx_parts = []
        total = 0
        for m in reversed(recent):
            c = (m.get("content") or "")
            if len(c) > 200:
                c = c[:200]
            line = f"[{m.get('role', 'user')}]: {c}"
            if total + len(line) > 2000:
                break
            ctx_parts.insert(0, line)
            total += len(line)
        if ctx_parts:
            msgs.append({"role": "user", "content": "【最近对话上下文】\n" + "\n".join(ctx_parts)})

    msgs.append({"role": "user", "content": f"【用户问题】\n{query}"})
    return msgs


def _filter_recent_history(history: list[dict]) -> list[dict]:
    """过滤最近 12h 内的对话（对齐 parse_query._filter_recent_history）。"""
    from datetime import datetime, timedelta, timezone
    CST = timezone(timedelta(hours=8))
    now = datetime.now(CST)
    cutoff = now - timedelta(hours=12)
    recent = []
    for msg in history:
        ts = msg.get("ts")
        if ts:
            try:
                mt = datetime.fromtimestamp(ts / 1000, tz=CST)
                if mt >= cutoff:
                    recent.append(msg)
            except (ValueError, OSError, TypeError):
                pass
    recent.sort(key=lambda m: m.get("ts", 0))
    return recent


def _parse_date_safe(v: Any) -> Any:
    from omnibox_agent.services.query_understanding import _parse_date
    return _parse_date(v)


def _parse_l3_data(data: dict, query: str) -> UnifiedIntentResult:
    """把 L3 输出的扁平字段解析为 UnifiedIntentResult（function calling / JSON 通用）。"""
    raw_route = str(data.get("route", "ask") or "ask").strip().lower()
    try:
        route = IntentRoute(raw_route)
    except ValueError:
        route = IntentRoute.ASK

    needs_resolution = bool(data.get("needs_resolution", False))
    needs_retrieval = bool(data.get("needs_retrieval", True))
    task_complexity = str(data.get("task_complexity", "single") or "single").strip().lower()
    if task_complexity not in ("single", "multi"):
        task_complexity = "single"
    resolved_query = str(data.get("resolved_query") or "").strip()

    intent_str = str(data.get("intent", "search_and_summarize") or "search_and_summarize")
    from omnibox_agent.services.query_understanding import _normalize_intent
    intent = _normalize_intent(intent_str)

    start = _parse_date_safe(data.get("time_range_start"))
    end = _parse_date_safe(data.get("time_range_end"))

    classify_by = data.get("classify_by")
    if classify_by not in ("platform", "theme", "tag", "type", "topic", "content"):
        classify_by = None
    exclude_platform = bool(data.get("exclude_platform", False))
    if exclude_platform and classify_by == "platform":
        classify_by = None

    limit_count = data.get("limit_count")
    if limit_count is not None:
        try:
            limit_count = int(limit_count)
        except (ValueError, TypeError):
            limit_count = None

    slots = QueryUnderstandingResult(
        keywords=list(data.get("keywords") or []) or [],
        intent=intent,
        resolved_query=resolved_query or query,
        embedding_query=str(data.get("embedding_query") or "").strip() or query,
        recency=bool(data.get("recency", False)),
        time_range_start=start,
        time_range_end=end,
        platform=data.get("platform"),
        tags=list(data.get("tags") or []) or [],
        author=str(data.get("author") or "").strip() or None,
        content_kind=(
            str(data.get("content_kind") or "").strip().lower() or None
        ),
        entities=[
            str(value).strip()
            for value in (data.get("entities") or [])
            if str(value).strip()
        ][:12],
        required_aspects=[
            str(value).strip()
            for value in (data.get("required_aspects") or [])
            if str(value).strip()
        ][:8],
        subqueries=[
            str(value).strip()
            for value in (data.get("subqueries") or [])
            if str(value).strip()
        ][:3],
        explicit_limit=bool(data.get("explicit_limit", False)),
        limit_count=limit_count,
        want_classify=bool(data.get("want_classify", False)),
        classify_by=classify_by,
        exclude_platform=exclude_platform,
    )
    if slots.content_kind not in ("text", "image", "video", "mixed"):
        slots.content_kind = None

    # 确定性后置覆盖（对齐 parse_query 行为，防 LLM 漏填时间窗 / 误判 recency）：
    # 1) 查询含显式时间表达 → 一律以规则精确换算的窗口为准。
    from omnibox_agent.services.query_understanding import (
        _parse_time_window, _detect_recency, _is_analysis_query, _detect_intent,
        Intent,
    )
    rs, re_ = _parse_time_window(query)
    if rs is not None or re_ is not None:
        slots.time_range_start = rs
        slots.time_range_end = re_
        slots.explicit_limit = True
    # 2) 分析/聚合类查询不应被当作 recency（除非含显式 recency 关键词）。
    if not _detect_recency(query) and _is_analysis_query(query):
        slots.recency = False
    # 3) 显式数量/存在/列举信号优先于 L3 的自由分类，避免
    #    「收藏里有关于咖啡的内容吗」被模型输出成 search_and_summarize。
    rule_intent = _detect_intent(query)
    if rule_intent in (Intent.COUNT, Intent.EXIST_CHECK, Intent.GENERAL_LIST):
        slots.intent = rule_intent
        if rule_intent in (Intent.COUNT, Intent.EXIST_CHECK):
            slots.explicit_limit = True

    confidence = float(data.get("confidence", 0.0) or 0.0)
    if not (0.0 <= confidence <= 1.0):
        confidence = 0.0

    # 阶段三：澄清候选（类型 B）解析——归一 route + 仅保留带 label 的候选。
    raw_cands = data.get("candidates") or []
    candidates = []
    if isinstance(raw_cands, list):
        for c in raw_cands:
            if not isinstance(c, dict) or not c.get("label"):
                continue
            cc = dict(c)
            cr = str(cc.get("route") or "ask").strip().lower()
            try:
                cc["route"] = IntentRoute(cr).value
            except ValueError:
                cc["route"] = IntentRoute.ASK.value
            candidates.append(cc)

    return UnifiedIntentResult(
        route=route,
        confidence=confidence,
        needs_resolution=needs_resolution,
        needs_retrieval=needs_retrieval,
        task_complexity=task_complexity,
        resolved_query=resolved_query,
        slots=slots,
        comment=str(data.get("comment") or ""),
        candidates=list(data.get("candidates") or []) or [],
        clarify_candidates=candidates,
    )


async def _call_l3(query: str, history: list[dict]) -> UnifiedIntentResult | None:
    """L3 大模型：合并 judge + classify + QU，一次输出 UnifiedIntentResult。

    策略（反馈 #7 兼容）：优先 function calling（tool_choice 强制指名）；
    模型拒绝 tools（400/422）时 on_reject="raise" 落 JSON 模式兜底。
    """
    from omnibox_agent.services.llm_langchain import (
        ToolRejectError, call_with_tools, generate,
    )

    messages = _build_l3_messages(query, history)

    # --- Layer 1: function calling ---
    try:
        reply = await call_with_tools(
            messages,
            tools=[_INTENT_TOOL],
            tool_choice={"type": "function", "function": {"name": "output_intent"}},
            temperature=0.0,
            max_tokens=2048,
            no_thinking=True,
            on_reject="raise",
        )
        for tc in reply.tool_calls or []:
            args = tc.get("arguments", "{}")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except (json.JSONDecodeError, TypeError):
                    args = {}
            if isinstance(args, dict) and args.get("route"):
                return _parse_l3_data(args, query)
        log.warning("L3 intent: tool_choice returned no usable tool_calls, falling back to JSON")
    except ToolRejectError as e:
        log.info("L3 intent: model rejected tool_choice (status=%d), JSON fallback", e.status_code)
    except Exception as e:
        log.warning("L3 intent function-calling failed: %r, JSON fallback", e)

    # --- Layer 2: JSON 兜底 ---
    try:
        json_instruction = (
            "请直接输出 JSON（不要调用工具），字段与 output_intent 工具一致："
            '{"route":"greeting|conversation|ask|dag","confidence":0.0~1.0,'
            '"needs_resolution":false,"needs_retrieval":true,"task_complexity":"single|multi",'
            '"resolved_query":"","intent":"search_and_summarize|exist_check|count|general_list",'
            '"keywords":[],"embedding_query":"","recency":false,"time_range_start":null,'
            '"time_range_end":null,"platform":null,"tags":[],"author":null,'
            '"content_kind":null,"entities":[],"required_aspects":[],"subqueries":[],'
            '"explicit_limit":false,'
            '"limit_count":null,"want_classify":false,"classify_by":null,'
            '"exclude_platform":false,"comment":"","candidates":[]}'
        )
        json_messages = messages + [{"role": "user", "content": json_instruction}]
        content = await generate(
            json_messages,
            temperature=0.0,
            max_tokens=2048,
            no_thinking=True,
            response_format={"type": "json_object"},
        )
        data = _extract_json(content)
        if isinstance(data, dict) and data.get("route"):
            return _parse_l3_data(data, query)
    except Exception as e:
        log.warning("L3 intent JSON fallback failed: %r", e)

    return None


def _extract_json(text: str) -> Any:
    if not text:
        return None
    t = text.strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    import re as _re
    m = _re.search(r"\{.*\}", t, _re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    return None


def _rule_fallback(query: str) -> UnifiedIntentResult:
    """L3 全失败时的规则兜底：路由默认 ask，slots 来自 _rule_parse。"""
    return UnifiedIntentResult(
        route=IntentRoute.ASK,
        confidence=0.0,
        needs_resolution=False,
        needs_retrieval=True,
        task_complexity="single",
        resolved_query="",
        slots=_rule_parse_slots(query),
    )


# ── 统一入口 ────────────────────────────────────────────────────────────

async def recognize_intent(
    query: str,
    history: list[dict] | None = None,
) -> UnifiedIntentResult:
    """统一意图识别器（阶段二：L1 规则 ∥ L2 小模型 →（低置信才）L3 大模型）。

    级联执行（技术方案 §3 / §12.3 阶段二）：
      - L1 寒暄快筛命中 → 终局 greeting（不检索、不调 L2；识别零 LLM——寒暄语仍由调用方 generate_greeting 生成一次，失败回退默认模板）。
      - L1 确定性意图（count/exist/list 固定话术）→ 直接路由 ask（丢弃 L2）。
      - L1 标记「疑似指代」或「无确定信号」→ 跑 L2（系统 key 小模型）。
          · L2 conf ≥ intent_l2_accept → 合并 L2 route + L1 slots（若含
            resolved_query 则以其重跑 _rule_parse 覆盖 slots，实现坑 #1）；
          · L2 conf < 接受阈值 / L2 不可用 → 下放 L3（平台统一模型）完整抽取。
      - L3 失败 → 规则兜底（route=ask）。

    L1（同步 _rule_parse）与 L2（异步）并行启动：L1 先出 slots 基线，确定
    性命中可立即丢弃 L2 任务；否则 await L2。

    source 字段记录命中层级（l1 / l2 / l3 / rule_fallback），供观测与追踪。
    调用方负责把结果写入 request_input["_unified_intent"] 并回填兼容键
    （_conv_referential / _conv_need_retrieval / _conv_resolved_query）。
    """
    import asyncio

    q = (query or "").strip()

    # L1 寒暄快筛：命中即终局（不检索、不调 L2；识别零 LLM——寒暄语仍由调用方 generate_greeting 生成一次，失败回退默认模板）
    if _rule_is_greeting(q):
        log.info("Unified intent (L1 greeting): %r", q[:40])
        return UnifiedIntentResult(
            route=IntentRoute.GREETING,
            confidence=1.0,
            needs_resolution=False,
            needs_retrieval=False,
            task_complexity="single",
            resolved_query="",
            slots=_rule_parse_slots(q),
            source="l1",
        )

    # L1 寒暄扩集：覆盖严格规则漏判、但明显无检索诉求的寒暄（助手元信息 / 娱乐陪伴 /
    # 观点闲聊 / 话题切换）→ 识别零 LLM 即终局 greeting，不进 L2/L3（应答仍由
    # 调用方 generate_greeting 生成一次，失败回退默认模板）。关键：必须在下方
    # L1 确定性判定之前拦截——否则「你是谁」会被 _rule_parse 判为 GENERAL_LIST、
    # 经 _rule_l1_decide 误路由到 ask，触发无谓检索（对应四管线 g12–g20）。
    if _rule_is_greeting_extended(q):
        log.info("Unified intent (L1 greeting-ext): %r", q[:40])
        return UnifiedIntentResult(
            route=IntentRoute.GREETING,
            confidence=1.0,
            needs_resolution=False,
            needs_retrieval=False,
            task_complexity="single",
            resolved_query="",
            slots=_rule_parse_slots(q),
            source="l1_greeting",
        )

    # L1 同步槽位基线（高置信路径 / 兜底）+ L2 异步并行启动
    l2_task = asyncio.ensure_future(_call_l2(q, history or []))
    l1_slots = _rule_parse_slots(q)
    l1_route, l1_anaphora = _rule_l1_decide(q, l1_slots, history or [])

    # L1 确定性命中（count/exist/list 固定话术，非指代，且无近期上下文）
    # → 直接路由，丢弃 L2。有近期上下文时 _rule_l1_decide 已放弃短路。
    if l1_route is not None and not l1_anaphora:
        l2_task.cancel()
        try:
            await l2_task  # 已取消 → CancelledError，吞掉
        except asyncio.CancelledError:
            pass
        log.info("Unified intent (L1 deterministic): route=%s intent=%s",
                 l1_route.value, l1_slots.intent.value)
        await _emit_intent(l1_route.value, "l1", 1.0, True, l1_slots.intent.value, "single")
        return UnifiedIntentResult(
            route=l1_route,
            confidence=1.0,
            needs_resolution=False,
            needs_retrieval=True,
            task_complexity="single",
            resolved_query="",
            slots=l1_slots,
            source="l1",
        )

    # 其余（疑似指代 / 无确定信号）→ 等 L2 出 route+conf+resolved_query
    l2 = None
    try:
        l2 = await l2_task
    except asyncio.CancelledError:
        l2 = None

    cfg = get_config().intent_router

    # ── L2 寒暄识别（第二层）─────────────────────────────────────────────
    # 模型显式判 greeting，或规则扩集 _rule_is_greeting_extended 命中（覆盖 L1 严格
    # 规则漏判的助手元信息 / 娱乐陪伴 / 观点闲聊 / 话题切换）→ 直接 routing greeting，
    # 不走 l2_accept 高置信门槛。理由：寒暄误路由到 ask 会触发无谓检索，代价 >
    # ask 误路由到寒暄；故 greeting 在 L2 层「识别即路由」，优先于 ask/dag。
    if l2 is not None and (l2.route == IntentRoute.GREETING
                           or _rule_is_greeting_extended(q)):
        log.info("Unified intent (L2 greeting): rule_ext=%s l2_route=%s conf=%.2f",
                 _rule_is_greeting_extended(q),
                 l2.route.value if l2 else None,
                 l2.confidence if l2 is not None else 0.0)
        await _emit_intent("greeting", "l2_greeting",
                            (l2.confidence if l2 is not None else 1.0),
                            False, "greeting", "single")
        return UnifiedIntentResult(
            route=IntentRoute.GREETING,
            confidence=(l2.confidence if l2 is not None else 1.0),
            needs_resolution=False,
            needs_retrieval=False,
            task_complexity="single",
            resolved_query="",
            slots=l1_slots,
            source="l2_greeting",
        )

    # L2 高置信（ask/dag/conversation）→ 合并 L2 route + L1 slots
    if l2 is not None and l2.confidence >= cfg.l2_accept:
        # 实现坑 #1：L2 产 resolved_query（指代场景）→ 必须以其重跑 _rule_parse
        # 覆盖 slots，否则 slots 停留在 raw query 上、指代类召回质量差。
        resolved = (l2.resolved_query or "").strip()
        slots = _rule_parse_slots(resolved) if resolved else l1_slots
        log.info(
            "Unified intent (L2): route=%s conf=%.2f needs_retrieval=%s "
            "task_complexity=%s needs_resolution=%s resolved=%r",
            l2.route.value, l2.confidence, l2.needs_retrieval,
            l2.task_complexity, l2.needs_resolution, resolved[:40],
        )
        await _emit_intent(l2.route.value, "l2", l2.confidence,
                            l2.needs_retrieval,
                            getattr(slots, "intent", None), l2.task_complexity)
        return UnifiedIntentResult(
            route=l2.route,
            confidence=l2.confidence,
            needs_resolution=l2.needs_resolution,
            needs_retrieval=l2.needs_retrieval,
            task_complexity=l2.task_complexity,
            resolved_query=resolved,
            slots=slots,
            source="l2",
        )

    # L2 低置信 / 不可用 / 已判 greeting 兜底 → 下放 L3 完整抽取（平台统一模型）
    if l2 is not None:
        log.info("Unified intent: L2 conf=%.2f < accept=%.2f, fallback to L3",
                 l2.confidence, cfg.l2_accept)
    result = await _call_l3(q, history or [])
    if result is not None:
        result.source = "l3"
        # ── L3 寒暄识别（第三层）─────────────────────────────────────────
        # 模型判 greeting 或规则扩集命中 → 强制 greeting：不检索、不澄清。
        if result.route == IntentRoute.GREETING or _rule_is_greeting_extended(q):
            result.route = IntentRoute.GREETING
            result.needs_retrieval = False
            result.needs_resolution = False
            result.task_complexity = "single"
            result.needs_clarify = False
            result.clarify_candidates = None
            result.clarify_comment = None
            result.resolved_query = ""
            result.slots = l1_slots
            log.info("Unified intent (L3 greeting): rule_ext=%s",
                     _rule_is_greeting_extended(q))
        # 阶段三：L3 低置信 + 模型产出澄清信号（comment/candidates）→ 触发澄清闭环
        # （§5.2 / §6）。仅 ask/dag 可能澄清——greeting/conversation 永不澄清（无
        # 检索、无槽位缺失可言）；且仅当模型自身显式给出澄清信号才澄清，避免 conf
        # 校准偏差导致误澄清；否则按最佳判断路由（best-effort）。
        rc_cfg = get_config().intent_router
        if (rc_cfg.clarify_enabled
                and result.route in (IntentRoute.ASK, IntentRoute.DAG)
                and result.confidence < rc_cfg.l3_accept
                and (result.clarify_candidates or result.comment)):
            result.needs_clarify = True
            result.clarify_type = "B" if result.clarify_candidates else "A"
            result.clarify_comment = result.comment
            log.info(
                "Unified intent (L3) low-confidence -> clarify (type=%s) "
                "route=%s conf=%.2f candidates=%d",
                result.clarify_type, result.route.value, result.confidence,
                len(result.clarify_candidates or []),
            )
            await _emit_intent(result.route.value, "l3", result.confidence,
                               result.needs_retrieval,
                               getattr(result.slots, "intent", None),
                               result.task_complexity)
        else:
            log.info(
                "Unified intent (L3): route=%s conf=%.2f needs_retrieval=%s "
                "task_complexity=%s needs_resolution=%s",
                result.route.value, result.confidence, result.needs_retrieval,
                result.task_complexity, result.needs_resolution,
            )
            await _emit_intent(result.route.value, "l3", result.confidence,
                               result.needs_retrieval,
                               getattr(result.slots, "intent", None),
                               result.task_complexity)
        return result

    log.warning("Unified intent (L3) failed, rule fallback (route=ask)")
    fb = _rule_fallback(q)
    fb.source = "rule_fallback"
    await _emit_intent(fb.route.value, "rule_fallback", fb.confidence,
                       fb.needs_retrieval,
                       getattr(fb.slots, "intent", None), fb.task_complexity)
    return fb


# ── 阶段三 · 意图识别澄清闭环（§5.2 / §6 / §6.5） ──────────────────────────

def build_intent_clarify_event(intent: "UnifiedIntentResult", original_query: str) -> dict:
    """把低置信意图结果转成 clarify 事件帧（复用现有 clarify 事件格式，前端零改动）。

    澄清类型（§6.2）：
      - A（补槽位）：comment 追问缺失信息，自由输入补充。
      - B1（点选）：candidates 列 2~3 个自然语言候选，用户点选 → 映射回 route+slots。
      - B2（重述）：无候选无 comment → 请用户换种说法；前端发新 ask（resume 时不带
        clarifySessionId 或走 B2 分支重跑识别器）。

    resume_context 内嵌意图澄清缓存（intent_clarify 标记 + cached_route/slots/
    candidates/original_query），随 clarify 帧下发、后端回传，resume 时据此直接
    还原 _unified_intent（§12.4 #5），不再调识别器。
    """
    ictype = intent.clarify_type or "B"
    candidates = intent.clarify_candidates or []
    comment = (intent.clarify_comment or "").strip()

    if ictype == "A":
        question = comment or "为了更准确地回答，请补充一些信息："
        options: list[dict] = []
        importance = "high"
    elif ictype == "B" and candidates:
        question = "这个问题我有点拿不准方向，你更想要下面哪种？"
        options = [
            {"key": str(i), "label": c.get("label", ""), "description": c.get("reason", "")}
            for i, c in enumerate(candidates)
        ]
        importance = "high"
    else:  # B2 重述
        question = "我没太理解你的问题，可以换种说法或补充更多细节吗？"
        options = []
        importance = "high"

    resume_ctx = {
        "intent_clarify": True,
        "clarify_type": ictype,
        "cached_route": intent.route.value,
        # 注意：cached_slots 会内联进 clarify 事件经 json.dumps 序列化下发，
        # 必须用 model_dump(mode="json") 把 datetime(time_range_*) 等转成
        # ISO 字符串，否则 json.dumps 抛 TypeError 导致澄清帧整体失败。
        "cached_slots": (intent.slots.model_dump(mode="json")
                         if intent.slots is not None else None),
        "candidates": candidates,
        "original_query": original_query,
    }
    return {
        "question": question,
        "options": options,
        "recommendedKey": options[0]["key"] if options else None,
        "importance": importance,
        "allowCustomInput": True,
        "customInputPlaceholder": comment or "请补充，或换个说法…",
        "reason": "",
        "fallbackAnswer": "",
        "context": resume_ctx,
    }


def _slots_from_candidate(cand: dict, rq: str) -> "QueryUnderstandingResult":
    """类型 B1 候选 → 补全 14 字段 QU 槽位：以 resolved_query 跑规则基线，再用候选
    自带字段覆盖（实现坑 #2 同源：字段须与 QueryUnderstandingResult 对齐）。"""
    from omnibox_agent.services.query_understanding import _normalize_intent

    slots = _rule_parse_slots(rq)
    if not isinstance(cand, dict):
        return slots
    if cand.get("intent"):
        try:
            slots.intent = _normalize_intent(str(cand["intent"]))
        except Exception:
            pass
    if cand.get("keywords"):
        slots.keywords = list(cand["keywords"])
    if cand.get("platform"):
        slots.platform = cand["platform"]
    if cand.get("tags"):
        slots.tags = list(cand["tags"])
    if cand.get("embedding_query"):
        slots.embedding_query = str(cand["embedding_query"])
    if cand.get("recency") is not None:
        slots.recency = bool(cand["recency"])
    if cand.get("time_range_start") is not None:
        slots.time_range_start = _parse_date_safe(cand.get("time_range_start"))
    if cand.get("time_range_end") is not None:
        slots.time_range_end = _parse_date_safe(cand.get("time_range_end"))
    if cand.get("want_classify") is not None:
        slots.want_classify = bool(cand["want_classify"])
    if cand.get("classify_by"):
        slots.classify_by = cand["classify_by"]
    if cand.get("limit_count") is not None:
        try:
            slots.limit_count = int(cand["limit_count"])
        except (ValueError, TypeError):
            slots.limit_count = None
    if cand.get("explicit_limit") is not None:
        slots.explicit_limit = bool(cand["explicit_limit"])
    return slots


async def reconstruct_intent_from_clarify_resume(
    resume_context: dict,
    request_input: dict,
    history: list[dict] | None = None,
) -> "UnifiedIntentResult":
    """意图识别澄清 resume（§6.5）：跳过 L1/L2/L3，直接从澄清缓存还原 _unified_intent。

    - 类型 A（补槽位）：原始 query + 用户补充 → 重跑 _rule_parse 规则合并进 slots。
    - 类型 B1（点选）：按 answer_key 取 candidates[i] 的 route + slots 直接执行。
    - 类型 B2（重述）/ 无 answer_key：以用户回答重跑完整识别器（L1/L2/L3）。

    还原结果可能仍带 needs_clarify（B2 重述后模型仍低置信）→ 由调用方按
    IntentClarifyCounter 上限决定是否再澄清（§6.3 降级）。
    """
    rc = resume_context or {}
    ctype = rc.get("clarify_type")
    cached_route = rc.get("cached_route") or "ask"
    answer_key = request_input.get("answer_key")
    answer_text = (request_input.get("answer_text") or "").strip()
    original_query = rc.get("original_query") or request_input.get("query", "")

    # 类型 A：规则合并（原始 query + 用户补充）
    if ctype == "A":
        merged = f"{original_query} {answer_text}".strip() or original_query
        slots = _rule_parse_slots(merged)
        # 同步有效查询词，使下游管线/最终回答口径与澄清还原一致
        request_input["query"] = merged
        return UnifiedIntentResult(
            route=IntentRoute(cached_route),
            confidence=1.0,
            needs_resolution=False,
            needs_retrieval=True,
            task_complexity="single",
            resolved_query=merged,
            slots=slots,
            source="intent_clarify_resume",
        )

    # 类型 B1：点选候选 → 映射回 route + slots（不再调 LLM）
    if ctype == "B" and answer_key not in (None, ""):
        candidates = rc.get("candidates") or []
        cand = None
        try:
            cand = candidates[int(answer_key)]
        except (ValueError, IndexError, TypeError):
            cand = None
        if isinstance(cand, dict):
            route = cand.get("route") or cached_route
            rq = cand.get("resolved_query") or cand.get("label") or original_query
            slots = _slots_from_candidate(cand, rq)
            # 同步有效查询词为用户所选理解的自然语言描述
            request_input["query"] = cand.get("label") or rq
            return UnifiedIntentResult(
                route=IntentRoute(route),
                confidence=1.0,
                needs_resolution=False,
                needs_retrieval=True,
                task_complexity=cand.get("task_complexity") or "single",
                resolved_query=rq,
                slots=slots,
                source="intent_clarify_resume",
            )
        # 候选索引无效 → 落入 B2 重述路径

    # 类型 B2（重述）/ 兜底：以用户回答重跑完整识别器
    rephrased = answer_text or original_query
    request_input["query"] = rephrased
    log.info("Intent clarify resume (B2 rephrase) -> re-run recognizer on %r", rephrased[:40])
    return await recognize_intent(rephrased, history or [])


# ── 寒暄 LLM 分支（§1.5） ──────────────────────────────────────────────

_GREETING_SYSTEM = """你是一个私人收藏 AI 助手的问候接待模块。用户发来一句寒暄（问候、致谢、闲聊），你不需要检索他的收藏，只需：
1. 用一句自然、亲切的话回应（默认轻松友好）；
2. 给出 1~3 条他「可以怎样向助手提问」的具体示例，覆盖不同路线（计数 / 检索 / 对比 / 盘点），不要占位符。
严格输出 JSON：{"greeting":"寒暄语","suggestions":["示例1","示例2","示例3"]}"""

_DEFAULT_GREETING = {
    "greeting": "你好呀～我是你的私人收藏助手，随时帮你找收藏、做盘点、聊内容。",
    "suggestions": [
        "我收藏了多少条内容？",
        "帮我找最近收藏的美食探店",
        "把我的收藏按主题盘点一遍",
    ],
}


async def generate_greeting(query: str) -> dict:
    """寒暄路线 LLM（平台统一模型）：产出寒暄语 + 提问建议。

    失败（解析/异常）时返回默认寒暄，保证 greeting 事件始终可下发。
    """
    from omnibox_agent.services.llm_langchain import generate
    try:
        content = await generate(
            [
                {"role": "system", "content": _GREETING_SYSTEM},
                {"role": "user", "content": query or "你好"},
            ],
            temperature=0.7,
            max_tokens=512,
            no_thinking=True,
            response_format={"type": "json_object"},
        )
        data = _extract_json(content)
        if isinstance(data, dict) and data.get("greeting"):
            suggestions = data.get("suggestions") or []
            if not isinstance(suggestions, list):
                suggestions = []
            return {
                "greeting": str(data["greeting"]),
                "suggestions": [str(s) for s in suggestions][:3],
            }
    except Exception as e:
        log.warning("Greeting LLM failed: %r, using default", e)
    return dict(_DEFAULT_GREETING)


# ── 单次调用追问模板（随回答正文一并产出，前端 markdown 解析截断）──
# 标记格式：<!--SUGGESTIONS:["追问1","追问2"]-->  （1~3 条；无可衍生追问时为空数组）
# 前端 markdown 解析遇到 `<!--SUGGESTIONS` 即停止正文解析；后端 _split_suggestions 抽取并剥离。
_SUGGESTIONS_INSTRUCTION = (
    "\n\n【追问模板·硬性输出要求（必须执行）】回答正文结束后，必须另起一行、"
    "独占一行输出隐藏标记（这是回答的最后一行，前面留一个空行；严禁写进正文、"
    "严禁用代码块包裹、严禁在正文中提及或解释该标记）：\n"
    "<!--SUGGESTIONS:[\"追问1\",\"追问2\"]-->\n"
    "要求：\n"
    "1. 标记内为 JSON 字符串数组，基于本次回答内容给出用户最可能继续追问的"
    "1~3 条自然语言短问句（每条不超过 25 字，不加编号、不加引号、不加句号）；\n"
    "2. 即使本次回答无法衍生有效追问（如报错 / 拒答 / 回答为空 / 内容无意义），"
    "也必须输出 <!--SUGGESTIONS:[]-->，不允许省略标记；\n"
    "3. 缺少该标记视为格式错误，前端将无法展示追问建议。\n"
    "示例（正确输出）：回答正文……\n<!--SUGGESTIONS:[\"这家店人均多少？\",\"附近还有哪些分店？\"]-->"
)


def append_suggestions_instruction(messages: list[dict]) -> list[dict]:
    """在回答生成 messages 末尾追加单调用追问模板指令（追加到首个 system 消息）。

    用于 ask / conversation / dag 三条回答管线的生成调用前，避免额外 LLM 调用。
    """
    if not isinstance(messages, list) or not messages:
        return messages
    for m in messages:
        if m.get("role") == "system":
            m["content"] = (m.get("content") or "") + _SUGGESTIONS_INSTRUCTION
            return messages
    messages.append({"role": "system", "content": _SUGGESTIONS_INSTRUCTION})
    return messages
