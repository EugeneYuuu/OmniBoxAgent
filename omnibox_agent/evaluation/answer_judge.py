"""L2 答案层评估：LLM-as-a-Judge（**仅离线批跑，绝不在请求路径调用**）。

为什么必须离线：
  - 判官需要额外一次（或多次）LLM 调用，进请求路径会直接增加耗时与成本，
    违反"对生成质量、检索召回、耗时零影响"的约束；
  - 判官结论只用于评估与回归，不参与任何线上决策（不改答案、不改召回）。

评估维度（1~5 分）：
  - faithfulness：答案的 factual 断言是否都能在召回内容中找到依据（防幻觉）
  - relevance：是否真的回答了用户问的那个问题（答非所问检测）
  - grounding：引用是否与召回条目对得上（与 L0 的幻觉率互为佐证）
  - verdict：pass / fail（综合判定，供回归门禁使用）
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger(__name__)

_JUDGE_SYSTEM = """你是检索问答系统的答案质量评审员。你会拿到：用户问题、检索到的收藏条目（依据）、系统给出的答案。

请严格按以下维度打分（整数 1~5，5 最好）：
- faithfulness（忠实度）：答案中的事实性陈述是否都能在【检索到的条目】中找到依据。出现条目里没有的店名/价格/地点/结论即为不忠实，给 1~2 分。
- relevance（相关性）：答案是否正面回答了用户的问题。答非所问、只复述问题、过度泛化给低分。
- grounding（引用依据）：答案引用的条目是否与依据列表对得上；编造不存在的条目给 1 分。

只输出 JSON，不要其他文字：
{"faithfulness": <1-5>, "relevance": <1-5>, "grounding": <1-5>, "issues": ["<不超过3条，中文，每条不超过30字>"], "verdict": "pass|fail"}

判定规则：faithfulness>=4 且 relevance>=4 且 grounding>=4 → verdict="pass"，否则 "fail"。
答案明确说"未找到/没有相关信息"且依据列表确实为空或不相关时，不算失败，faithfulness 给 5。"""

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


@dataclass
class JudgeResult:
    """单条答案的判官结果。"""

    request_id: str = ""
    query: str = ""
    faithfulness: int = 0
    relevance: int = 0
    grounding: int = 0
    verdict: str = "unknown"
    issues: list[str] = field(default_factory=list)
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.verdict == "pass"


def _extract_json(text: str) -> dict:
    m = _JSON_RE.search(text or "")
    if not m:
        return {}
    try:
        data = json.loads(m.group(0))
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, TypeError):
        return {}


def _clamp_score(v: Any) -> int:
    try:
        n = int(v)
    except (TypeError, ValueError):
        return 0
    return max(1, min(5, n))


def build_judge_messages(
    query: str,
    answer: str,
    context_items: list[dict] | None = None,
) -> list[dict]:
    """构造判官消息（依据条目缺失时只评 relevance，并在 prompt 中说明）。"""
    lines: list[str] = []
    for it in (context_items or []):
        cid = it.get("id") or it.get("content_id")
        title = (it.get("title") or "").strip() or "无标题"
        summary = (it.get("summary") or "").strip()
        if len(summary) > 300:
            summary = summary[:300]
        lines.append(f"- [content_id={cid}] {title}" + (f"：{summary}" if summary else ""))
    context_block = "\n".join(lines) if lines else "（无依据条目：本次检索未召回任何内容）"

    user = (
        f"【用户问题】\n{query}\n\n"
        f"【检索到的条目（依据）】\n{context_block}\n\n"
        f"【系统答案】\n{answer}\n\n"
        "请按规则打分并只输出 JSON。"
    )
    return [
        {"role": "system", "content": _JUDGE_SYSTEM},
        {"role": "user", "content": user},
    ]


async def judge_answer(
    query: str,
    answer: str,
    context_items: list[dict] | None = None,
    *,
    request_id: str = "",
) -> JudgeResult:
    """对单条答案做 LLM 判定。**仅离线调用。**"""
    result = JudgeResult(request_id=request_id, query=query)
    if not answer or not answer.strip():
        result.error = "empty_answer"
        result.verdict = "fail"
        result.issues = ["答案为空"]
        return result

    try:
        from omnibox_agent.services.llm_langchain import generate

        content = await generate(
            build_judge_messages(query, answer, context_items),
            temperature=0.0,
            max_tokens=512,
            no_thinking=True,
            response_format={"type": "json_object"},
        )
        data = _extract_json(content)
        if not data:
            result.error = "unparsable"
            return result

        result.faithfulness = _clamp_score(data.get("faithfulness"))
        result.relevance = _clamp_score(data.get("relevance"))
        result.grounding = _clamp_score(data.get("grounding"))
        issues = data.get("issues") or []
        result.issues = [str(x)[:60] for x in issues][:3]
        verdict = str(data.get("verdict") or "").strip().lower()
        if verdict not in ("pass", "fail"):
            verdict = "pass" if (result.faithfulness >= 4
                                 and result.relevance >= 4
                                 and result.grounding >= 4) else "fail"
        result.verdict = verdict
        return result
    except Exception as e:
        log.warning("judge_answer failed (request_id=%s): %s", request_id, e)
        result.error = str(e)[:200]
        return result


def aggregate_judgments(results: list[JudgeResult]) -> dict[str, Any]:
    """聚合判官结果（跳过解析失败的样本）。"""
    valid = [r for r in results if not r.error and r.faithfulness]
    if not valid:
        return {"samples": len(results), "judged": 0}

    n = len(valid)

    def _avg(attr: str) -> float:
        return round(sum(getattr(r, attr) for r in valid) / n, 3)

    pass_n = sum(1 for r in valid if r.verdict == "pass")
    issue_counter: dict[str, int] = {}
    for r in valid:
        for i in r.issues:
            issue_counter[i] = issue_counter.get(i, 0) + 1

    return {
        "samples": len(results),
        "judged": n,
        "pass_rate": round(pass_n / n, 4),
        "avg_faithfulness": _avg("faithfulness"),
        "avg_relevance": _avg("relevance"),
        "avg_grounding": _avg("grounding"),
        "top_issues": sorted(issue_counter.items(), key=lambda x: -x[1])[:10],
    }
