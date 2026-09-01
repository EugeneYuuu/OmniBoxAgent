"""Deprecated re-export shim（一期分层止血）。

唯一真相：omnibox_agent/app/pipeline.py（原 agent/stream_pipeline.py 与其
仅 3 行 import 不同的整份重复）。本文件仅保留一个版本周期的旧 import
路径兼容，之后整文件删除。

新代码一律 from omnibox_agent.app.pipeline import ...
"""

from omnibox_agent.app.pipeline import *  # noqa: F401,F403

# import * 导不出下划线名——显式逐名补齐，保持旧调用方可用
from omnibox_agent.app.pipeline import (  # noqa: F401
    _build_ref_items,
    _extract_content_ids_from_messages,
    _dedup_queries,
    _conversation_topic_queries,
    _conversation_brief,
    _resolve_query_with_memory,
    _should_retrieve_for_conversation,
    _conditional_retrieve_for_conversation,
    _CreativeFallback,
    _stream_creative_run,
    _add_skill_metadata,
    _simple_resume,
    _map_abort_reason,
)
