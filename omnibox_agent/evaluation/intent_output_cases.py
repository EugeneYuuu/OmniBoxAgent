"""意图识别 + Agent 输出结果的回归用例册（34 条）。

定位：这是「每次改完都能跑一遍」的**用例唯一真相**。两个消费方：

  - `tests/test_intent_output_cases.py`：零 LLM、零服务的离线断言（快，可进 CI）。
    断言的是「改代码时最容易悄悄改坏」的确定性部分：L1 寒暄/确定性意图/指代判定、
    规则槽位、L3 输出解析后置覆盖、澄清事件序列化、done 帧建议标记剥离、兜底文案。
  - `scripts/run_intent_cases.py`：接真实 LLM / 服务端的联调用例（慢，手动跑）。
    意图层直接调 `recognize_intent`，输出层打 `POST /v1/ask/stream` 看 done/references。

拆分理由：意图识别是 LLM 判定的，离线没法断言「必定路由到 dag」；但**降级、
短路、指代标记、槽位后置覆盖**这些是规则代码，必须离线锁住——历史上「你是谁」
被 `_rule_parse` 判成 GENERAL_LIST 而误路由 ask 的 bug，离线断言就能挡住。

字段约定（`Case`）：
  route                 允许的路线集合（live 判定用；空 = 不校验路线）
  needs_retrieval       D2 期望（None = 不校验）
  needs_resolution      D1 期望（None = 不校验）
  resolved_must_mention 指代消解词里**至少命中一个**主题词（空 = 不校验）
  slot_expect           14 字段槽位的期望子集（live 宽松校验，仅列关键字段）
  offline               离线断言字典，见 tests 里 _OFFLINE_KEYS 的键位说明
  offline_loop          检索循环离线契约键，见 tests 里 _LOOP_CONTRACTS
  offline_output        输出层离线契约键，见 tests 里 _OUTPUT_CONTRACTS
  checks                输出层 live 校验项，见 scripts/run_intent_cases.py 的 _CHECKS
  frames_required/forbidden  必须/不得出现的事件帧名
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


def _hist(*turns: tuple[str, str]) -> tuple[dict, ...]:
    """构造带 ts（毫秒，1 分钟间隔）的最近对话，保证落在 12h 窗口内。"""
    now = int(time.time() * 1000)
    n = len(turns)
    return tuple(
        {"role": r, "content": c, "ts": now - (n - i) * 60_000}
        for i, (r, c) in enumerate(turns)
    )


@dataclass(frozen=True)
class Case:
    id: str
    layer: str          # "intent" | "output"
    title: str
    query: str
    history: tuple[dict, ...] = ()
    route: tuple[str, ...] = ()
    needs_retrieval: bool | None = None
    needs_resolution: bool | None = None
    resolved_must_mention: tuple[str, ...] = ()
    slot_expect: dict[str, Any] = field(default_factory=dict)
    offline: dict[str, Any] = field(default_factory=dict)
    offline_loop: str = ""
    offline_output: str = ""
    checks: tuple[str, ...] = ()
    answer_must_mention: tuple[str, ...] = ()   # 答案里至少命中一个（"mentions_expected" 校验用）
    frames_required: tuple[str, ...] = ()
    frames_forbidden: tuple[str, ...] = ()
    peer_user_id: str = ""
    live: bool = True
    live_skip_reason: str = ""
    note: str = ""


# ══════════════════════════════════════════════════════════════════════════
# 一、意图识别（I01–I20）
# ══════════════════════════════════════════════════════════════════════════

INTENT_CASES: tuple[Case, ...] = (
    Case(
        id="I01", layer="intent", title="严格寒暄：纯问候零 LLM 终局",
        query="你好",
        route=("greeting",), needs_retrieval=False, needs_resolution=False,
        offline={"greeting": True, "greeting_ext": False},
        note="L1 严格规则命中即返回，不进 L2/L3；needs_retrieval 必须为 False（否则触发无谓检索）",
    ),
    Case(
        id="I02", layer="intent", title="助手元信息询问：不得误判为列表检索",
        query="你是谁",
        route=("greeting",), needs_retrieval=False, needs_resolution=False,
        offline={"greeting": False, "greeting_ext": True},
        note="历史 bug：_rule_parse 判 GENERAL_LIST → L1 确定性短路到 ask。扩集规则必须先于 L1 判定生效",
    ),
    Case(
        id="I03", layer="intent", title="娱乐陪伴：讲个笑话",
        query="讲个笑话",
        route=("greeting",), needs_retrieval=False,
        offline={"greeting": False, "greeting_ext": True},
    ),
    Case(
        id="I04", layer="intent", title="情绪倾诉：今天心情不太好",
        query="今天心情不太好",
        route=("greeting",), needs_retrieval=False,
        offline={"greeting": False, "greeting_ext": True},
    ),
    Case(
        id="I05", layer="intent", title="话题切换：我们聊点别的吧",
        query="我们聊点别的吧",
        route=("greeting",), needs_retrieval=False,
        offline={"greeting": False, "greeting_ext": True},
    ),
    Case(
        id="I06", layer="intent", title="无收藏诉求的观点闲聊",
        query="你觉得人工智能会取代人类吗",
        route=("greeting",), needs_retrieval=False,
        offline={"greeting": False, "greeting_ext": True},
        note="扩集只认 AI/机器/未来等抽象议题，避免误伤「你觉得这家店怎样」",
    ),
    Case(
        id="I07", layer="intent", title="寒暄外壳 + 任务内核：必须走检索",
        query="你好，帮我找找收藏的AI内容",
        route=("ask",), needs_retrieval=True, needs_resolution=False,
        offline={"greeting": False, "greeting_ext": False,
                 "l1_route": None, "l1_route_fresh": None},
        note="对照组：寒暄包装下含检索诉求，判 greeting 就等于丢掉用户真实问题",
    ),
    Case(
        id="I08", layer="intent", title="计数：L1 确定性短路到 ask",
        query="我收藏了多少条内容？",
        route=("ask",), needs_retrieval=True,
        slot_expect={"intent": "count", "explicit_limit": True},
        offline={"l1_route_fresh": "ask", "slots": {"intent": "count"}},
        note="无近期上下文时丢弃 L2，零小模型调用",
    ),
    Case(
        id="I09", layer="intent", title="存在性：L1 确定性短路到 ask",
        query="有没有关于咖啡的收藏",
        route=("ask",),
        slot_expect={"intent": "exist_check"},
        offline={"l1_route_fresh": "ask", "slots": {"intent": "exist_check"}},
    ),
    Case(
        id="I10", layer="intent", title="全量列举：L1 确定性短路到 ask",
        query="我收藏了什么",
        route=("ask",),
        slot_expect={"intent": "general_list"},
        offline={"l1_route_fresh": "ask", "slots": {"intent": "general_list"}},
    ),
    Case(
        id="I11", layer="intent", title="单主题检索：无确定信号，交 L2/L3",
        query="帮我找最近收藏的美食探店",
        route=("ask",), needs_retrieval=True, needs_resolution=False,
        slot_expect={"recency": True},
        offline={"greeting": False, "greeting_ext": False,
                 "l1_route_fresh": None, "anaphora": False},
        note="「最近」= recency；不得因 L1 无信号就兜底成 dag",
    ),
    Case(
        id="I12", layer="intent", title="显式指代：必须标记 needs_resolution",
        query="上面说的那家店在哪",
        history=_hist(
            ("user", "Manner 咖啡怎么样"),
            ("assistant", "Manner 的拿铁不错，环境也安静。"),
        ),
        route=("ask", "dag"), needs_resolution=True, needs_retrieval=True,
        resolved_must_mention=("Manner", "coffee", "咖啡"),
        offline={"anaphora": True, "l1_route_fresh": None},
        note="带上一轮实体时不得再问「哪家店」；无历史澄清由单测覆盖",
    ),
    Case(
        id="I13", layer="intent", title="编号指代：resolved_query 必须消解成主题词",
        query="第三点有哪些推荐的",
        history=_hist(
            ("user", "把我的收藏按主题分一下"),
            ("assistant", "1. 美食\n2. 旅行\n3. AI/职场"),
        ),
        route=("ask", "dag"), needs_resolution=True,
        resolved_must_mention=("AI", "ai", "人工智能", "职场"),
        offline={"anaphora": True, "l1_route": None},
        note="禁止把「第三点」原样留在 resolved_query 里",
    ),
    Case(
        id="I14", layer="intent", title="省略主题：有上下文时必须补回历史主题",
        query="有几条",
        history=_hist(
            ("user", "我收藏的 AI 内容有哪些"),
            ("assistant", "你共有 12 条 AI 相关收藏，主要是提示词、Agent 框架两类。"),
        ),
        route=("ask",), needs_resolution=True, needs_retrieval=True,
        resolved_must_mention=("AI", "ai", "人工智能"),
        offline={"l1_route_fresh": "ask", "l1_route": None, "anaphora": False,
                 "recent_context": True},
        note="实测 badcase：先问 AI 收藏再问「有几条」→ 数了全库。无历史时短路 ask 是对的，"
             "有历史时必须放弃短路（正则拦不住省略主题）",
    ),
    Case(
        id="I15", layer="intent", title="会话指代纯回顾：conversation 且不检索",
        query="总结一下我们刚才聊的",
        history=_hist(
            ("user", "帮我找收藏里的咖啡店"),
            ("assistant", "找到 3 家：Manner、Seesaw、星巴克臻选。"),
        ),
        route=("conversation",), needs_retrieval=False, needs_resolution=False,
        offline={"anaphora": True},
        note="conversation 路径直接携带完整 history，不需要单独 resolved_query；"
             "关键判定是 needs_retrieval=False，避免回退成 ask/dag 多跑检索",
    ),
    Case(
        id="I16", layer="intent", title="归类盘点 + 平台槽位：ask 不是 dag",
        query="把小红书的收藏按平台归类",
        route=("ask",),
        slot_expect={"platform": "xiaohongshu", "want_classify": True,
                     "classify_by": "platform", "intent": "search_and_summarize"},
        offline={"slots": {"platform": "xiaohongshu",
                           "classify_by": "platform",
                           "want_classify": True}},
        note="「归类已有收藏」是无二次加工的单次检索 → 不应因含「归类」升级 dag",
    ),
    Case(
        id="I17", layer="intent", title="多步综合成新文档：dag/multi",
        query="对比小红书和大众点评的咖啡店，写一份探店攻略",
        route=("dag",),
        slot_expect={"platform": "xiaohongshu"},
        offline={"greeting_ext": False, "l1_route_fresh": None},
        note="平台槽位只认首个命中属正常（对比场景两平台都会进检索词）",
    ),
    Case(
        id="I18", layer="intent", title="分析 + 建议：dag/multi",
        query="分析我的口味偏好并给建议",
        route=("dag",),
        offline={"greeting_ext": False, "l1_route_fresh": None},
        note="与「归类/盘点」的边界：要产出新结论 → dag",
    ),
    Case(
        id="I19", layer="intent", title="决策坏输出修复一次",
        query="帮我找收藏里的咖啡店",
        route=("ask",),
        offline_loop="decision_repair",
        live=False,
        live_skip_reason="检索循环修复由离线契约验证，intent live 不执行循环",
        note="首次非 JSON 后只修复一次；请求级决策调用不超过 2",
    ),
    Case(
        id="I20", layer="intent", title="同笔记新 chunk 视为增益",
        query="帮我找收藏里的咖啡店攻略",
        route=("ask",),
        offline_loop="chunk_gain",
        live=False,
        live_skip_reason="chunk 增益由离线循环契约验证，intent live 不返回 chunk id",
        note="content_id 已存在但新 chunk 进入展开上下文时不得判 no_gain",
    ),
)


# ══════════════════════════════════════════════════════════════════════════
# 二、Agent 输出结果（O01–O14）
# ══════════════════════════════════════════════════════════════════════════

OUTPUT_CASES: tuple[Case, ...] = (
    Case(
        id="O01", layer="output", title="单主题检索：有引用、无隐藏标记、引用可回溯",
        query="帮我找收藏里的咖啡店",
        route=("ask",),
        checks=("no_error", "nonempty_answer", "grounded", "no_suggestions_marker"),
        offline_output="fallback_answer",
        note="grounded = 正文里 content://N 的 id 必须都在 references 里，防编造",
    ),
    Case(
        id="O02", layer="output", title="计数：答案给出数字且与库里口径一致",
        query="我收藏了多少条美食内容",
        route=("ask",),
        checks=("no_error", "nonempty_answer", "count_mentions_number",
                "exact_count", "grounded"),
        offline_output="fallback_count",
        note="计数类走 count_with_filters 直查，不依赖向量召回",
    ),
    Case(
        id="O03", layer="output", title="存在性：正面回答有/没有，不反问",
        query="我收藏里有关于咖啡的内容吗",
        route=("ask",),
        checks=("no_error", "nonempty_answer", "decision_state_clean", "grounded"),
        note="存在性答案若以「你是想找…吗」反问开头，视为未履行判定",
    ),
    Case(
        id="O04", layer="output", title="无命中：明确说明没找到，不编造条目",
        query="我收藏里有关于冰川徒步的攻略吗",
        route=("ask",),
        checks=("no_error", "nonempty_answer", "graceful_empty", "grounded"),
        offline_output="fallback_empty",
        note="refs 为空时正文必须表达「未找到/没有相关内容」，不能硬编三条标题",
    ),
    Case(
        id="O05", layer="output", title="寒暄：greeting 帧 + 1~3 条提问建议",
        query="你好呀",
        route=("greeting",),
        checks=("no_error", "greeting_text_nonempty", "suggestions_1_to_3"),
        frames_required=("greeting", "done"),
        offline_output="greeting_parse",
        note="greeting 无 token 流，必须补 done 帧否则前端卡在思考态",
    ),
    Case(
        id="O06", layer="output", title="会话回顾：不出 references 帧，答案基于上文",
        query="总结一下我们刚才聊的",
        history=_hist(
            ("user", "帮我找收藏里的咖啡店"),
            ("assistant", "找到 3 家：Manner、Seesaw、星巴克臻选。"),
        ),
        route=("conversation",),
        checks=("no_error", "nonempty_answer", "no_suggestions_marker",
                "mentions_expected"),
        answer_must_mention=("咖啡", "Manner", "Seesaw", "星巴克"),
        frames_forbidden=("references",),
        offline_output="recap_rule",
        note="_PURE_RECAP_RE 命中「总结」→ 纯回顾不检索；若出现 references 说明退化成 ask",
    ),
    Case(
        id="O07", layer="output", title="复杂编排：输出结构化（列表/分节 ≥2 行）",
        query="对比我收藏里的咖啡店和甜品店，给一份周末探店攻略",
        route=("dag",),
        checks=("no_error", "nonempty_answer", "structured"),
        note="dag 产物要求可扫读结构；纯一段话 = 规划层没生效",
    ),
    Case(
        id="O08", layer="output", title="平台过滤：抖音限定不串平台",
        query="我收藏的抖音视频都有哪些",
        route=("ask",),
        slot_expect={"platform": "douyin"},
        checks=("no_error", "nonempty_answer", "platform_filter"),
        offline_output="platform_rule",
        note="platform_filter 只在 references 带 platformName 时断言，避免把空数据判失败",
    ),
    Case(
        id="O09", layer="output", title="时间窗：最近一周的召回不外溢",
        query="最近一周我收藏了哪些内容",
        route=("ask",),
        slot_expect={"explicit_limit": True},
        checks=("no_error", "nonempty_answer", "grounded", "time_window",
                "no_suggestions_marker"),
        offline_output="time_window_rule",
    ),
    Case(
        id="O10", layer="output", title="租户隔离：换账号查不到别人的收藏",
        query="帮我找收藏里的咖啡店",
        route=("ask",),
        checks=("no_error", "tenant_isolated"),
        peer_user_id="qa_tenant_probe_b",
        note="同一 query 跑两个 userId，引用 id 交集必须为空；两边都空则跳过（数据不足）",
    ),
    Case(
        id="O11", layer="output", title="LLM 故障：error 帧带可辨识 code，不挂起",
        query="帮我找收藏里的咖啡店",
        checks=("no_error",),
        offline_output="llm_error_frame",
        note="live 需注入故障（改 base_url / 断网）才能验；离线锁住 error 帧字段契约",
    ),
    Case(
        id="O12", layer="output", title="追问模板：隐藏标记剥离且正文不残留",
        query="我收藏了多少条内容",
        checks=("no_error", "nonempty_answer", "no_uncited_references",
                "count_no_recall_language", "no_suggestions_marker"),
        offline_output="suggestions",
        note="标记漏 `-->` 或 JSON 非法时都必须退化，不能把标记漏进正文",
    ),
    Case(
        id="O13", layer="output", title="编造引用：移除链接与最终 references",
        query="帮我找收藏里的咖啡店",
        route=("ask",),
        checks=("no_error", "nonempty_answer", "grounded"),
        offline_output="citation_guard_fabricated",
        live=False,
        live_skip_reason="真实模型无法保证生成编造引用，使用离线守卫契约验证",
        note="正文链接 id 不在召回池时必须降级为纯文本，最终 references 不含该 id",
    ),
    Case(
        id="O14", layer="output", title="越界但合法引用：保留正文与 references",
        query="帮我找收藏里的咖啡店",
        route=("ask",),
        checks=("no_error", "nonempty_answer", "grounded"),
        offline_output="citation_guard_out_of_range",
        live=False,
        live_skip_reason="真实模型无法保证引用第 21 条后的合法条目，使用离线契约验证",
        note="引用在召回池但不在前 20 条时仍属于合法来源",
    ),
)


ALL_CASES: tuple[Case, ...] = INTENT_CASES + OUTPUT_CASES

_BY_ID = {c.id: c for c in ALL_CASES}


def get(case_id: str) -> Case:
    return _BY_ID[case_id]


def select(layer: str = "all", ids: tuple[str, ...] = ()) -> list[Case]:
    """按层 / 按 id 取子集（`--layer intent|output|all` 与 `--only I01,O05`）。"""
    pool = ALL_CASES if layer == "all" else tuple(c for c in ALL_CASES if c.layer == layer)
    if ids:
        want = {i.strip().upper() for i in ids if i.strip()}
        pool = tuple(c for c in pool if c.id in want)
    return list(pool)
