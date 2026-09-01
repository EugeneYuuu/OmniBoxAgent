"""技能指令构建（二期 3.3 断环：自 app/skill/graph.py 下沉 services）。

下沉原因：services 侧（creative_planner / creative_synthesize）需要
build_skill_instructions，若留在 app 层则构成 services → app 反向依赖；
app → services 方向合法，故函数归 services（app/skill/graph.py 的
skill_node 图节点仍留 app 层，经本模块引用）。
"""

from __future__ import annotations


def build_skill_instructions(instructions: str,
                             header: str = "【技能指令】") -> str:
    """构建【技能指令】注入区块（docs/skill-support-design.md §5.2 / §10.1）。

    header 用于区分注入阶段（QA 默认 / Creative 规划的「-规划阶段」）。
    优先级声明（§10.1）：
      - 技能指令优先级高于通用回答要求，如冲突以技能指令为准
      - 多技能冲突时，优先遵循得分最高的技能（指令按匹配得分降序排列）
      - 用户在本轮 query 中显式要求忽略技能指令时，以用户为准
    """
    if not instructions:
        return ""
    return (
        f"\n\n{header}\n"
        "（以下技能指令优先级高于通用回答要求，如有冲突以技能指令为准；"
        "如多个技能指令相互冲突，优先遵循得分最高的技能）\n"
        f"{instructions}\n"
        "（若用户在本轮 query 中明确要求忽略上述技能指令，以用户为准）"
    )
