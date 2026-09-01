"""Deprecated re-export shim（一期分层止血）。

唯一真相：omnibox_agent/app/creative/graph.py（原 agent/graph_creative.py
与其仅 1 行 import 不同的整份重复）。本文件仅保留一个版本周期的旧
import 路径兼容，之后整文件删除。

新代码一律 from omnibox_agent.app.creative.graph import ...
"""

from omnibox_agent.app.creative.graph import *  # noqa: F401,F403

# import * 导不出下划线名——显式逐名补齐，保持旧调用方可用
from omnibox_agent.app.creative.graph import (  # noqa: F401
    _plan_summary,
    _result_summary,
    _extract_topic_name,
    _detect_forced_clarify,
    _maybe_clarify,
    _progress,
    _route_after_plan,
    _route_after_reflect,
    _route_after_replan,
    _route_incremental_entry,
)
