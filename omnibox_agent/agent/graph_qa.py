"""Deprecated re-export shim（一期分层止血）。

唯一真相：omnibox_agent/app/qa/graph.py（原 agent/graph_qa.py 与其
byte-identical）。本文件仅保留一个版本周期的旧 import 路径兼容，
之后整文件删除。

新代码一律 from omnibox_agent.app.qa.graph import ...
"""

from omnibox_agent.app.qa.graph import *  # noqa: F401,F403

# import * 导不出下划线名——显式逐名补齐，保持旧调用方可用
from omnibox_agent.app.qa.graph import (  # noqa: F401
    _run_step,
    _progress,
    _progress_cb_for,
    _maybe_clarify_qa,
)
