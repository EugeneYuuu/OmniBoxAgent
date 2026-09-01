"""ContextBuilder（二期 3.2 上下文构建管线）。

收敛 QA + conversation/resume/session 四条管线的 prompt 渲染：
  - build_system_prompt：检索上下文 → system prompt（自 ask_orchestrator
    机械迁入，函数体逐字保留；golden 测试 tests/test_context_builder_golden.py
    保证逐字节一致）。
  - apply_suffixes / build_qa_messages：ReasonStep 的 skills/session/
    long_term/conv_referential 拼接逻辑收敛于此。

覆盖边界：creative 各阶段入参非 AgentContext（results/variant_pool 等），
维持各自 stage 级 prompt 构建，不纳入本管线（技术方案 §3.2）。
"""

from __future__ import annotations

import json
import re
from typing import Any

from omnibox_agent.models.query import Intent, QueryUnderstandingResult


def _extract_location_mentions(text: str) -> list[str]:
    """提取文本中 📍 定位行（小红书等笔记惯例：📍后为店名/地点完整正式名称，
    常位于摘要靠后位置而标题不含店名）。单独渲染为字段，避免长文扫描漏读。"""
    if not text or "📍" not in text:
        return []
    found: list[str] = []
    # 真实换行与字面 "\n"（部分入库文本未反转义）都作为行分隔
    for line in re.split(r"\\n|\n", text):
        idx = line.find("📍")
        if idx < 0:
            continue
        seg = line[idx:].strip().strip("· \t")
        # 去掉话题标签与过长尾巴（定位行本身很短）
        seg = re.split(r"#[^#\s]*\[?话题", seg)[0].strip()
        if 1 < len(seg) <= 60 and seg not in found:
            found.append(seg)
    return found


def _parse_tags(tags_str: str) -> list[str]:
    """Parse tags from JSON array string or comma-separated string."""
    if not tags_str:
        return []
    try:
        parsed = json.loads(tags_str)
        if isinstance(parsed, list):
            return [str(t) for t in parsed]
    except (json.JSONDecodeError, TypeError):
        pass
    # Try comma-separated
    return [t.strip() for t in tags_str.split(",") if t.strip()]


def _lookup_detail(content_map: dict, cid: Any) -> dict:
    """content_map 查找（str/int 双 key 回退，BadCase#4 根因一）：
    Chroma metadata 的 content_id 为 str，MySQL id 为 int；不回退时
    向量召回条目取不到 detail，摘要/标签等字段整体丢失（实测 江一刀
    案例：模型看不到摘要里的店名，误判收藏中没提过该地点）。"""
    detail = content_map.get(cid)
    if detail is None and isinstance(cid, str) and cid.isdigit():
        detail = content_map.get(int(cid))
    return detail or {}


def build_system_prompt(
    qu_result: QueryUnderstandingResult,
    top_items: list[dict],
    content_map: dict[int, dict],
    total_count: int,
    platform_dist: dict[str, int],
    web_tools: bool = False,
) -> str:
    """Build enhanced system prompt with retrieval context.

    web_tools（Agent-Reach 启用时传 True）：放宽「严格基于收藏库」口径，
    否则作答模型会把工具返回的外部结果当「不属于收藏库」丢弃，回答
    「未找到相关信息」。未启用时输出与原版逐字节一致。
    """
    intent = qu_result.intent

    # 注入当前时间（CST）：统一从 system_context 取（P0 收口）。回答 LLM 需要
    # 知道"今天"是几号，才能判断条目收藏时间是否在今天/昨天/最近N天内。
    from omnibox_agent.services.system_context import time_fact

    if web_tools:
        parts = ["你是 用户收藏内容知识库智能助手，回答以用户的私人收藏库为主；"
                 "收藏不足以回答时，应采纳工具返回的外部互联网信息作为补充。\n"]
    else:
        parts = ["你是 用户收藏内容知识库智能助手，回答必须严格基于用户的私人收藏库。\n"]
    parts.append(time_fact())

    # Retrieval stats
    parts.append(f"【检索统计】共找到 {total_count} 条相关内容")
    # 检索时间范围：用户明确给了时间窗（今天/最近一周等）时告知本次检索的
    # 具体起止，LLM 据此核对条目收藏时间并组织回答。
    ts, te = qu_result.time_range_start, qu_result.time_range_end
    if ts is not None or te is not None:
        ts_s = ts.strftime("%Y-%m-%d %H:%M") if ts else "-"
        te_s = te.strftime("%Y-%m-%d %H:%M") if te else "-"
        parts.append(f"（检索时间范围：{ts_s} ~ {te_s}，仅返回该时间段内的收藏）")
    # 平台分布展示规则：
    #  - 用户明确排除平台分组（"不按平台分类"）→ 永不展示
    #  - 用户要求按主题/标签/类型等非平台维度分类 → 不展示（避免带偏）
    #  - 用户要求按平台分类，或只是普通计数/列举（无分类意图）→ 展示
    # 这样普通"我有多少收藏"仍保留平台分布，但分类场景不再默认按平台带偏。
    show_platform_dist = (
        bool(platform_dist)
        and not getattr(qu_result, "exclude_platform", False)
        and (
            getattr(qu_result, "classify_by", None) == "platform"
            or not getattr(qu_result, "want_classify", False)
        )
    )
    if show_platform_dist:
        dist_str = "，".join(f"{plat}: {cnt}条" for plat, cnt in sorted(platform_dist.items()))
        parts.append(f"（平台分布: {dist_str}）")
    parts.append("\n")

    # Items
    if top_items:
        parts.append("【召回到的相关条目】\n")
        for i, item in enumerate(top_items):
            cid = item["content_id"]
            detail = _lookup_detail(content_map, cid)
            title = detail.get("title") or item.get("title", "无标题")
            platform = detail.get("platform_name") or item.get("platform_name", "")
            author = detail.get("author_name") or item.get("author_name", "")
            summary = detail.get("summary") or item.get("summary") or ""
            collected = item.get("collected_at", "")
            tags = item.get("tags", "")

            # 📍 定位行单独提为字段（截断前从完整原文提取，防 400/300 截断
            # 把靠后的定位行砍掉）：店名/地点完整正式名称常在摘要靠后
            # （实测 江一刀 案例：标题不含店名，📍行在摘要第 156 字符，
            # 作答模型扫标题后误判"收藏里没提过"，拿简称查高德零命中）
            location_mentions = []
            for _src in (summary,
                         str(item.get("main_text") or ""),
                         str(item.get("media_text") or "")):
                for _loc in _extract_location_mentions(_src):
                    if _loc not in location_mentions:
                        location_mentions.append(_loc)

            # Truncate summary（400：小红书笔记常「先描述后📍定位」，
            # 200 会把店名/地点等关键实体截掉——实测 江一刀 案例店名在
            # 摘要 200 字符之后，模型看不到完整名称无法回填 amap 查询）
            if len(summary) > 400:
                summary = summary[:400]

            # 向量库 document：media 向量的图片解析内容（价目表、菜品名等）
            # 和 main 向量的正文。这些是向量库里实际嵌入的文本，比 MySQL summary
            # 更完整（summary 可能为空），渲染进 prompt 让 LLM 能看到图片解析结果。
            media_text = str(item.get("media_text") or "").strip()
            main_text = str(item.get("main_text") or "").strip()
            # main_text 和 summary 可能重复（都来自正文），只补充非重复部分
            if main_text and main_text != summary and summary not in main_text:
                if len(main_text) > 400:
                    main_text = main_text[:400]
            else:
                main_text = ""
            if media_text:
                # 截断：单条 media document 可能含多张图解析，取前 300 字符
                if len(media_text) > 300:
                    media_text = media_text[:300]

            # 评论区兜底检索：该条目正文未含问题答案语义（gate 判定无
            # relevant、仅 topic_relevant）时附上的评论全文。答案可能
            # 藏在评论区（如"地点在哪里"→评论里的地址），生成时须阅读。
            comments_text = str(item.get("comments_text") or "").strip()

            # 评论补充命中：正文未直接匹配查询，仅评论区提及。标注出来，
            # 让 LLM 知道该条目的正文可信度低于主/媒体命中。
            match_tag = "（评论补充命中：正文未直接匹配，仅评论区提及）" if item.get("is_comment_match") else ""

            parts.append(f"{i + 1}. [{platform} / @{author}] {title}{match_tag}")
            parts.append(f"  content_id: {cid}")
            if summary:
                parts.append(f"  摘要: {summary}")
            if location_mentions:
                parts.append(f"  地点提及: {'；'.join(location_mentions[:3])}")
            if main_text:
                parts.append(f"  正文: {main_text}")
            if media_text:
                parts.append(f"  图片解析: {media_text}")
            if comments_text:
                parts.append(f"  评论区: {comments_text}")
            if tags:
                parts.append(f"  标签: {tags}")
            parts.append(f"  收藏时间: {collected[:10]}")
            parts.append("")
    else:
        parts.append("【召回结果】未找到相关条目。\n")

    # 分类标签分布：当用户要求分类且非平台维度时，作为分组提示提供给 LLM。
    tag_dist: dict[str, int] = {}
    for _it in top_items:
        _d = _lookup_detail(content_map, _it.get("content_id"))
        _raw = _d.get("tags") or _it.get("tags", "")
        for _t in _parse_tags(_raw):
            if _t:
                tag_dist[_t] = tag_dist.get(_t, 0) + 1
    top_tags = sorted(tag_dist.items(), key=lambda x: -x[1])[:12]

    # Intent-specific instructions
    parts.append("【回答要求】")
    parts.append("- 使用 Markdown 格式回答，遵循以下排版规范：")
    parts.append("  * 标题：用 `##` 作主标题，`###` 作子标题，不要跳级；单条回答最多两层标题")
    parts.append("  * 列表：并列要点用 `-` 无序列表；有顺序/步骤用 `1.` 有序列表；列表项之间不空行")
    parts.append("  * 加粗：仅对关键结论、数字、平台名/作者名等需要强调的信息用 `**加粗**`，不要整句加粗")
    parts.append("  * 引用：引用条目原文用 `> ` 引用块，引用块内不再嵌套列表")
    parts.append("  * 代码/链接：路径、命令、ID 等用反引号 `` ` `` 包裹")
    parts.append("  * 分隔：不同主题之间用 `---` 分隔线隔开；段落之间空一行，保持留白")
    parts.append("  * 表格：分类统计、多维度对比优先用 Markdown 表格呈现")
    parts.append("  * 禁止：不输出 HTML 标签、不滥用代码块包裹普通文本、不为单句话加标题")
    parts.append("- **超链接规则（重要）**：当你在回答中提到具体的收藏条目时，必须使用 Markdown 超链接格式：")
    parts.append("  `[条目标题](content://条目的content_id)`")
    parts.append("  例如：`[收藏条目标题](content://123)` — 用户点击即可跳转到该条目详情页")
    parts.append("  注意：content_id 已在上方每个条目中标注，请使用真实的 content_id 值")
    parts.append("  对于非收藏条目的普通链接（如外部网址），仍使用 `[文本](url)` 格式")
    parts.append("- **正文格式（重要）**：不要在正文中用列表（`-` 或 `1.`）形式罗列收藏项目。")
    parts.append("  所有提到的收藏项目应该用内联 `[标题](content://content_id)` 格式在叙述中提及，")
    parts.append("  或者完全省略（因为小程序的胶囊会自动展示所有提到的项目）。")
    parts.append("  正文应该是一个连贯的叙述段落，而不是项目列表。分类介绍用文字描述，")
    parts.append("  不要用 `- **分类名**：item1、item2、item3` 这种形式。")
    if intent == Intent.EXIST_CHECK:
        parts.append(f"- 用户问\"有没有\"相关内容：共找到 {total_count} 条，请回答\"有\"或\"没有\"")
        parts.append("- 如果 total_count > 0，说\"有\"并列出前几条")
        parts.append("- 如果 total_count = 0，说\"未在你的收藏中找到相关内容\"")
    elif intent == Intent.COUNT:
        parts.append(f"- 用户问数量：直接回答共 {total_count} 条")
        if getattr(qu_result, "exclude_platform", False):
            parts.append("- 用户要求不按平台分类：不要展示平台分布，改为按主题/标签/内容类型补充说明")
        else:
            parts.append("- 如果用户问了平台分布，可以补充说明")
    elif intent == Intent.GENERAL_LIST:
        parts.append("- 这是泛化列举查询，请概括性介绍用户的收藏内容")
        parts.append("- 分类介绍时优先按主题/标签/内容类型分组，不要默认按平台分组")
    else:
        if web_tools:
            parts.append("- 以上述条目为主回答用户问题；条目不足以回答时，采纳工具返回的外部补充信息")
        else:
            parts.append("- 仅基于以上条目回答用户问题")
        parts.append("- 引用具体条目时，使用超链接格式 `[条目标题](content://content_id)` 而非纯序号标注")
        if not getattr(qu_result, "explicit_limit", False):
            # Unbounded aggregation / analysis queries (e.g. 口味/菜系偏好分析):
            # the whole召回集 reaches the LLM, so allow a fuller structured
            # analysis instead of the 300-char terse cap.
            parts.append("- 这是分析/聚合类问题，请基于召回的条目进行结构化分析，"
                         "可用表格/列表归纳偏好与规律，篇幅以内容充分为准")
        else:
            parts.append("- 控制在 800 字以内，简明扼要")
        if web_tools:
            parts.append("- **主动使用工具（重要）**：是否调用工具，判断依据是「信息是否足以完整回答」"
                         "而不是「召回条数是否够多」。即使命中了多条内容，只要关键信息维度缺失或空洞"
                         "（如地点缺具体位置/避坑点、商品缺价格或同价位更高性价比推荐、缺营业时间/"
                         "最新政策/最新动态等），就应主动调用工具到外部查询补齐；反之，"
                         "即使只召回一两条但信息已样样俱全，则无需调用。"
                         "查到的事实直接融入回答；不要不经查询就建议用户「自行搜索/查地图」。"
                         "仅当外部也查不到时，才如实说明并给出自查建议")
            parts.append("- **历史结论不可复用（重要）**：对话历史中之前的回答不等于「已经查过」——"
                         "尤其当历史回答以「暂无公开信息」「建议自行搜索/查地图App」等建议收尾时，"
                         "说明该问题当时并未真正查到答案（历史回答可能产生于外部工具可用之前，已经过时）；"
                         "本轮必须重新调用工具查询核实，不得以历史回答为据跳过查询；"
                         "作答时直接给出本轮查证的结论，不要先复述历史回答中的旧结论或「建议自查」类表述再纠正")
            parts.append("- **外部补充信息（重要）**：工具调用返回的内容来自外部互联网，不属于用户收藏；"
                         "当收藏条目不足以回答时，必须采纳这些信息融入回答，"
                         "不得以「不属于收藏库」为由丢弃或改答「未找到」；"
                         "引用时以普通外链 `[文本](url)` 注明来源，严禁使用 content:// 链接、"
                         "严禁表述为「你收藏的」，也不要提及工具调用过程本身")
            parts.append("- 仅当收藏条目与外部补充信息均无法回答时，才说\"未在你的收藏中找到相关信息\"")
            parts.append("- 不要编造未在条目或工具返回信息中出现的内容")
        else:
            parts.append("- 信息不足时直接说\"未在你的收藏中找到相关信息\"")
            parts.append("- 不要编造未在条目中出现的信息")
        parts.append("- 标记为『评论补充命中』的条目仅凭评论区命中，正文可能未直接涉及该主题；"
                     "引用时须以正文/摘要为准，评论信息只能作为辅助线索，不得当作条目正文内容描述")
        if any(item.get("comments_text") for item in top_items):
            parts.append("- 带『评论区』信息的条目：其正文被判定未直接回答问题，答案可能藏在评论区；"
                         "回答前务必阅读这些评论内容，若答案在评论中请如实引用并注明\"来自该条目的评论区\"，"
                         "不要因正文缺失而回答\"没有相关信息\"")

    # 分类指令：用户要求"将收藏分类"时，强制按主题/标签/内容类型分组，
    # 并在明确"不按平台分类"时禁止平台分组（覆盖上面的平台偏向）。
    classify_inst = _classify_instruction(qu_result, top_tags)
    if classify_inst:
        parts.append(classify_inst)

    return "\n".join(parts)


def _classify_instruction(qu_result: "QueryUnderstandingResult", top_tags: list) -> str | None:
    """Build a classification instruction honoring the user's grouping intent.

    Returns None when the user did NOT ask to classify. Otherwise instructs the
    LLM to group by theme/tag/type (never platform unless explicitly requested),
    and forbids platform grouping when the user said "不按平台分类".
    """
    if not getattr(qu_result, "want_classify", False):
        return None

    tag_hint = ""
    if top_tags:
        tag_str = "，".join(f"{t}: {c}" for t, c in top_tags)
        tag_hint = f" 可参考的标签分布（按条数降序）: {tag_str}。"

    if getattr(qu_result, "exclude_platform", False):
        return ("- 用户要求对收藏**分类**，且明确**不要按平台**分类。"
                "请改用【主题/标签/内容类型】等非平台维度对条目分组，"
                "禁止以平台作为分组依据，也不要展示平台分布表。"
                "先给出收藏总数，再按非平台维度分类列举，并给出每类条数。" + tag_hint)

    dim = getattr(qu_result, "classify_by", None)
    if dim == "theme":
        return "- 用户要求按【主题/话题】对收藏分类。先给总数，再按主题分组列举，不要按平台分组。" + tag_hint
    if dim == "tag":
        return "- 用户要求按【标签】对收藏分类。先给总数，再按标签分组列举，不要按平台分组。" + tag_hint
    if dim == "type":
        return "- 用户要求按【内容类型】对收藏分类（如美食/穿搭/数码等）。先给总数，再按内容类型分组列举，不要按平台分组。" + tag_hint
    if dim == "platform":
        return ("- 用户要求按【平台】对收藏分类。先给总数，再按平台分组列举"
                "（可配合上方平台分布）。")
    # 未指定维度：默认主题/标签，不要平台
    return ("- 用户要求对收藏**分类**但未指定维度。请默认按【主题/标签/内容类型】分组，"
            "不要按平台分组，也不要展示平台分布表。先给总数，再分类列举。" + tag_hint)


def apply_suffixes(system_prompt: str, ctx: Any) -> str:
    """把 skills / 会话摘要 / 长期记忆 / 会话指代 后缀拼进 system prompt。

    自 ReasonStep（qa/steps.py）收敛；各段未启用/缺失时返回原文（逐字节等价）。
    """
    from omnibox_agent.services.skill_service import build_skill_instructions
    from omnibox_agent.services.session_store import session_memory_suffix

    # §5.2：技能指令注入（非命中时 skills 为 None，行为不变）
    skills = ctx.artifacts.get("skills")
    if skills is not None and getattr(skills, "instructions", ""):
        system_prompt += build_skill_instructions(skills.instructions)

    # 记忆系统：会话摘要注入 system prompt（§4.3）
    session_context = ctx.input.get("session_context")
    if session_context:
        system_prompt += session_memory_suffix(session_context)

    # 长期记忆：L1 画像 + L2/L3 召回注入（§12.2）
    long_term = ctx.input.get("long_term")
    if long_term:
        from omnibox_agent.services.memory_manager import (
            user_profile_suffix, recalled_memories_suffix)
        system_prompt += user_profile_suffix(long_term)
        system_prompt += recalled_memories_suffix(long_term)

    # R10：会话指代查询的对应关系显式告知（否则 LLM 不理解"第三点"指什么）
    conv_resolved = (ctx.input.get("_conv_resolved_query") or "").strip()
    if ctx.input.get("_conv_referential") and conv_resolved:
        query = ctx.input.get("query", "")
        system_prompt += (
            f"\n\n【重要】用户的问题「{query}」是在问当前会话里之前提到的"
            f"内容（编号/指代）。该内容已被解析为「{conv_resolved}」，"
            "下方「召回到的相关条目」就是这一主题下用户收藏的真实内容。"
            "请直接基于这些条目回答/推荐，不要再说「找不到第三点/未指明」之类的话。\n"
        )
    return system_prompt


def build_qa_messages(ctx: Any, web_tools: bool = False) -> tuple[str, list[dict]]:
    """QA 主回答的完整 messages 组装（自 ReasonStep 收敛，逐字节等价）。

    返回 (system_prompt, messages)。web_tools=True（Agent-Reach 启用）时
    放宽收藏库口径，允许采纳外部工具结果。
    """
    from omnibox_agent.agent.context import RetrievalOutput
    from omnibox_agent.models.query import QueryUnderstandingResult as QUR

    perception = ctx.artifacts.get("perception")
    retrieval: RetrievalOutput = ctx.artifacts.get("retrieval", RetrievalOutput())
    query = ctx.input.get("query", "")

    if perception is None:
        perception = QUR(resolved_query=query)

    system_prompt = build_system_prompt(
        qu_result=perception,
        top_items=retrieval.fused_items,
        content_map=retrieval.content_map,
        total_count=retrieval.total_count,
        platform_dist=retrieval.platform_dist,
        web_tools=web_tools,
    )
    system_prompt = apply_suffixes(system_prompt, ctx)

    # ---- 历史注入：IR 管线（LLM 边界翻译，双层消息 §4） ----
    # session_context.recent 为 IR dict（含 kind/meta 富信息）；经
    # to_agent_messages → convert_to_llm 翻译回 wire——text/clarify 透传为
    # {role, content}，与改造前逐字节一致（golden 保证）。
    from omnibox_agent.services.message_pipeline import (
        convert_to_llm, to_agent_messages)

    messages = [{"role": "system", "content": system_prompt}]
    session_context = ctx.input.get("session_context")
    if session_context:
        # 去掉 recent 末尾的当前 query（append_user 已把本轮 query 挂进树，
        # 避免重复喂给 LLM；对齐 conversation 管线去重逻辑，pipeline.py §4.3）
        _recent = list(session_context.get("recent") or [])
        if _recent and _recent[-1].get("role") == "user" \
                and (_recent[-1].get("content") or "").strip() == query.strip():
            _recent = _recent[:-1]
        messages.extend(convert_to_llm(to_agent_messages(_recent)))
    # R10：会话指代查询无 session_context 时回退注入 history（最近 6 轮）
    if not session_context and ctx.input.get("_conv_referential"):
        _hist = [
            m for m in (ctx.input.get("history") or [])
            if isinstance(m, dict) and m.get("role") in ("user", "assistant")
            and (m.get("content") or "").strip()
        ]
        if _hist:
            messages.extend(convert_to_llm(to_agent_messages(_hist[-6:])))
    messages.append({"role": "user", "content": query})
    return system_prompt, messages
