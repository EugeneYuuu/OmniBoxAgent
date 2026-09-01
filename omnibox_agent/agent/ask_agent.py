"""Deprecated re-export shim（一期分层止血）。

唯一真相：omnibox_agent/app/qa/steps.py（原 agent/ask_agent.py 与其
byte-identical）。QA Step 延迟 import services.*（QU/clarify/Gate），属
应用编排层而非框架原语，故唯一归属为 app/qa/steps.py。本文件仅保留
一个版本周期的旧 import 路径兼容，之后整文件删除。

新代码一律 from omnibox_agent.app.qa.steps import ...
"""

from omnibox_agent.app.qa.steps import *  # noqa: F401,F403

# import * 导不出下划线名——显式逐名补齐，保持旧调用方可用
from omnibox_agent.app.qa.steps import (  # noqa: F401
    _fallback_answer,
    _extract_keywords,
    _clean_for_embedding,
)
