"""独立 skill 节点（docs/skill-support-design.md §5.4），供 QA 与 Creative 子图共用。

skill_node 接受 ctx 入参的独立异步函数，不依赖具体 GraphState TypedDict。
非 critical：任何失败降级为空（ctx.artifacts["skills"] = None），绝不阻断主流程。

build_skill_instructions 已下沉 services/skill_service.py（二期 3.3 断环），
此处 re-export 维持旧 import 路径兼容。
"""

from __future__ import annotations

import logging
from typing import Any

from omnibox_agent.services.skill_service import build_skill_instructions  # noqa: F401

log = logging.getLogger(__name__)


async def skill_node(ctx: Any, query: str,
                     skill_manager: Any | None,
                     progress_cb=None) -> None:
    """执行渐进式技能匹配，结果写入 ctx.artifacts["skills"]。

    未命中 / 功能关闭 / 失败 → 置 None（ReasonStep 照常构建 prompt，行为不变）。
    用户级开关（F4，USER_FLAG_PLATFORM_DESIGN.md §4.5）：skill_injection flag
    关闭 → 跳过注入；默认 True，行为与现状一致（uid 取 ctx.input["user_id"]，
    QA/Creative 两子图的 ctx.input 同为 request_input）。
    """
    try:
        if skill_manager is None or not skill_manager.config.enabled:
            ctx.artifacts["skills"] = None
            return
        from omnibox_agent.services.flag_service import is_enabled as _flag_enabled
        uid = (ctx.input or {}).get("user_id") or ""
        if not await _flag_enabled(uid, "skill_injection"):
            ctx.artifacts["skills"] = None
            return
        if progress_cb:
            await progress_cb("skill", "正在匹配技能...")
        resolution = await skill_manager.resolve(query)
        ctx.artifacts["skills"] = resolution
    except Exception as e:
        log.warning("skill_node degraded to None: %s", e)
        ctx.artifacts["skills"] = None