"""Deprecated re-export shim（一期分层止血）。

唯一真相：omnibox_agent/app/skill/graph.py（原 agent/graph_skill.py 与其
byte-identical）。本文件仅保留一个版本周期的旧 import 路径兼容，
之后整文件删除。

新代码一律 from omnibox_agent.app.skill.graph import ...
"""

from omnibox_agent.app.skill.graph import *  # noqa: F401,F403

# 本模块无下划线公共名，无需额外逐名补齐
