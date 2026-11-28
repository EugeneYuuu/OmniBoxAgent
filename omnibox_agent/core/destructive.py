"""破坏性操作的审批闸（对齐 inspect_ai 的 `tests/approval`：执行前拦截）。

为什么要有这层：本仓有一批"一条命令就能把线上索引清空"的入口——
`reset_collection`（删整库）、`prune_vectors.py --apply`（批量删向量）、
`dedupe_items.py --apply`（批量删行）。它们本身是对的（迁移、对账都要用），
但**默认不该被手滑跑起来**，也不该被 cron 里复制粘贴的旧命令跑起来。

设计取舍（三条，都是踩过坑的）：

1. **不拦业务路径**。同步时源被删要清向量，那是数据一致性要求；给 `delete_notes`
   加闸会把 pruning 一起关掉，结果是"删了源但向量还在"，比误删更难查。
   所以闸只装在**运维入口**：整库删除、批量 prune、批量去重。
2. **默认拒绝，显式放行**。环境变量 `OMNIHUB_DESTRUCTIVE_APPROVAL` 写允许的
   操作名（逗号/空格分隔，`*` = 全放行）；脚本另需 `--yes`。两道都要过，
   因为"环境变量在某台机器上导出了" 和 "这次真的要跑"是两件事。
3. **拒绝时给可执行的话**。异常信息里直接写放行命令，否则运维只会绕过
   guard（注释掉那一行），闸就变成摆设。

不做交互式确认：本仓的脚本常跑在 cron / CI / 无 TTY 环境，`input()` 会
直接 EOF 崩掉，失败方式比不问更糟。
"""

from __future__ import annotations

import os
from typing import Iterable

APPROVAL_ENV = "OMNIHUB_DESTRUCTIVE_APPROVAL"

# 操作名常量：调用方用这些，别用裸字符串（拼错会静默放行——见 `_normalize`）
OP_RESET_COLLECTION = "reset_collection"
OP_PRUNE_VECTORS = "prune_vectors"
OP_DEDUPE_ITEMS = "dedupe_items"

# 批量阈值：超过这个条数视为"批量破坏性"，需要审批。
# 取 50 的依据是单次用户收藏量级（一个人几千条，一次删 50 条以内不会造成
# 不可逆的运维事故；超过就必须是显式决定）。
BULK_THRESHOLD = 50


class ApprovalRequired(RuntimeError):
    """破坏性操作未获审批。"""

    def __init__(self, operation: str, detail: str = "") -> None:
        self.operation = operation
        self.detail = detail
        super().__init__(
            f"破坏性操作 {operation!r} 未获审批"
            + (f"（{detail}）" if detail else "")
            + f"。确认要执行请设 {APPROVAL_ENV}={operation}（或 `*`），"
            "脚本入口还需加 --yes。"
        )


def _normalize(items: Iterable[str]) -> set[str]:
    return {str(x).strip().lower() for x in items if str(x).strip()}


def approved_operations() -> set[str]:
    """当前环境放行的操作名集合（空集 = 全部拒绝）。"""
    raw = os.getenv(APPROVAL_ENV, "")
    return _normalize(raw.replace(";", ",").replace(" ", ",").split(","))


def is_approved(operation: str) -> bool:
    got = approved_operations()
    return "*" in got or _normalize([operation]).pop() in got


def require_approval(
    operation: str,
    *,
    approved: bool = False,
    targets: int = 0,
    threshold: int = 0,
    detail: str = "",
) -> None:
    """未获审批且超出安全阈值时抛 `ApprovalRequired`。

    Args:
        approved: 调用方显式放行（脚本的 `--yes`、或"这是业务路径"的判断）
        targets: 本次影响条数；`<= threshold` 视为小范围，不需要审批；
                 **`0` 一律放行**（没有东西可删时问审批，只会训练人无条件 --yes）
        threshold: 安全阈值；默认 0 = 除 0 条外都要审批（整库删除等就该这么严）
    """
    if approved or is_approved(operation):
        return
    if targets <= 0:
        return
    if targets <= threshold:
        return
    raise ApprovalRequired(
        operation,
        detail=detail or f"影响 {targets} 条",
    )


def approval_hint(operation: str) -> str:
    """给人类看的放行命令（脚本打印用）。"""
    return f"{APPROVAL_ENV}={operation} <命令> --yes"
