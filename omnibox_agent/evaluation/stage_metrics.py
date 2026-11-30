from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any


def wilson_interval(successes: int, total: int, *, z: float = 1.959963984540054) -> tuple[float, float] | tuple[None, None]:
    if total <= 0:
        return None, None
    p = max(0.0, min(1.0, successes / total))
    z2 = z * z
    denominator = 1.0 + z2 / total
    center = (p + z2 / (2 * total)) / denominator
    margin = z * math.sqrt(p * (1 - p) / total + z2 / (4 * total * total)) / denominator
    return round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4)


def _rate(numerator: int | float, denominator: int | float) -> float | None:
    if denominator <= 0:
        return None
    return round(float(numerator) / float(denominator), 4)


def _mean(values: Iterable[float]) -> float | None:
    items = [float(value) for value in values]
    return round(sum(items) / len(items), 4) if items else None


def _percentile(values: Iterable[float], percentile: float) -> float | None:
    items = sorted(float(value) for value in values)
    if not items:
        return None
    position = (len(items) - 1) * percentile / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return round(items[lower], 2)
    weight = position - lower
    return round(items[lower] * (1 - weight) + items[upper] * weight, 2)


def binary_summary(values: Iterable[Any]) -> dict[str, Any]:
    items = [bool(value) for value in values]
    successes = sum(items)
    low, high = wilson_interval(successes, len(items))
    return {
        "samples": len(items),
        "successes": successes,
        "rate": _rate(successes, len(items)),
        "ci95_low": low,
        "ci95_high": high,
    }


def aggregate_ingestion(cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_kind: dict[str, list[bool]] = defaultdict(list)
    latencies: list[float] = []
    expected_assets = 0
    parsed_assets = 0
    retry_attempts = 0
    retry_successes = 0
    status_counts: dict[str, int] = defaultdict(int)
    completed = 0

    for case in cases:
        status = str(case.get("status") or "unknown").lower()
        kind = str(case.get("kind") or "unknown").lower()
        done = status == "done"
        status_counts[status] += 1
        completed += int(done)
        by_kind[kind].append(done)
        if done and case.get("latency_ms") is not None:
            latencies.append(float(case["latency_ms"]))
        expected_assets += max(0, int(case.get("expected_assets") or 0))
        parsed_assets += max(0, int(case.get("parsed_assets") or 0))
        retries = max(0, int(case.get("retry_attempts") or 0))
        retry_attempts += retries
        retry_successes += min(retries, max(0, int(case.get("retry_successes") or 0)))

    summary = binary_summary([str(case.get("status") or "").lower() == "done" for case in cases])
    kind_rates = {
        kind: {
            "samples": len(values),
            "success_rate": _rate(sum(values), len(values)),
        }
        for kind, values in sorted(by_kind.items())
    }
    return {
        **summary,
        "status_counts": dict(sorted(status_counts.items())),
        "by_kind": kind_rates,
        "expected_assets": expected_assets,
        "parsed_assets": parsed_assets,
        "media_parse_success_rate": _rate(parsed_assets, expected_assets),
        "retry_attempts": retry_attempts,
        "retry_successes": retry_successes,
        "retry_success_rate": _rate(retry_successes, retry_attempts),
        "latency_ms_p50": _percentile(latencies, 50),
        "latency_ms_p95": _percentile(latencies, 95),
    }


def aggregate_filter_quality(cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    platform = [bool(case.get("platform_ok")) for case in cases if case.get("platform_ok") is not None]
    time_window = [bool(case.get("time_ok")) for case in cases if case.get("time_ok") is not None]
    exact_count = []
    for case in cases:
        expected = case.get("expected_count")
        actual = case.get("actual_count")
        if expected is not None and actual is not None:
            exact_count.append(int(expected) == int(actual))
    return {
        "samples": len(cases),
        "platform": binary_summary(platform),
        "time_window": binary_summary(time_window),
        "count": binary_summary(exact_count),
    }


def aggregate_memory(cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    recall_values: list[float] = []
    precision_values: list[float] = []
    stale_eligible = 0
    stale_hits = 0
    forbidden_eligible = 0
    forbidden_hits = 0

    for case in cases:
        expected = {str(value) for value in case.get("expected_ids") or []}
        retrieved = {str(value) for value in case.get("retrieved_ids") or []}
        hits = expected & retrieved
        if expected:
            recall_values.append(len(hits) / len(expected))
        if retrieved:
            precision_values.append(len(hits) / len(retrieved))

        stale = {str(value) for value in case.get("stale_ids") or []}
        if stale:
            stale_eligible += 1
            stale_hits += int(bool(stale & retrieved))

        forbidden = {str(value) for value in case.get("forbidden_ids") or []}
        if forbidden:
            forbidden_eligible += 1
            forbidden_hits += int(bool(forbidden & retrieved))

    recall = _mean(recall_values)
    precision = _mean(precision_values)
    f1 = None
    if recall is not None and precision is not None and recall + precision > 0:
        f1 = round(2 * recall * precision / (recall + precision), 4)
    return {
        "samples": len(cases),
        "recall_cases": len(recall_values),
        "precision_cases": len(precision_values),
        "memory_recall": recall,
        "memory_precision": precision,
        "memory_f1": f1,
        "stale_cases": stale_eligible,
        "stale_hits": stale_hits,
        "stale_memory_use_rate": _rate(stale_hits, stale_eligible),
        "forbidden_cases": forbidden_eligible,
        "forbidden_hits": forbidden_hits,
        "false_memory_rate": _rate(forbidden_hits, forbidden_eligible),
    }


def aggregate_clarification(cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    expected = [bool(case.get("expected_clarify")) for case in cases if case.get("expected_clarify") is not None]
    actual = [bool(case.get("actual_clarify")) for case in cases if case.get("actual_clarify") is not None]
    compared = min(len(expected), len(actual))
    true_positive = false_positive = false_negative = true_negative = 0
    for want, got in zip(expected[:compared], actual[:compared]):
        if want and got:
            true_positive += 1
        elif got:
            false_positive += 1
        elif want:
            false_negative += 1
        else:
            true_negative += 1

    precision = _rate(true_positive, true_positive + false_positive)
    recall = _rate(true_positive, true_positive + false_negative)
    f1 = None
    if precision is not None and recall is not None and precision + recall > 0:
        f1 = round(2 * precision * recall / (precision + recall), 4)
    resume = [bool(case.get("resume_ok")) for case in cases if case.get("resume_ok") is not None]
    state_leaks = [bool(case.get("state_leaked")) for case in cases if case.get("state_leaked") is not None]
    return {
        "samples": len(cases),
        "compared": compared,
        "tp": true_positive,
        "fp": false_positive,
        "fn": false_negative,
        "tn": true_negative,
        "accuracy": _rate(true_positive + true_negative, compared),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "resume": binary_summary(resume),
        "state_leak": binary_summary(state_leaks),
    }


def aggregate_tools(cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    true_positive = false_positive = false_negative = 0
    tool_calls = execution_successes = invalid_calls = 0
    rounds: list[float] = []
    budget_checks = []
    task_successes = []
    resumed = []

    for case in cases:
        expected = {str(value) for value in case.get("expected_tools") or []}
        selected = {str(value) for value in case.get("selected_tools") or []}
        true_positive += len(expected & selected)
        false_positive += len(selected - expected)
        false_negative += len(expected - selected)
        calls = max(0, int(case.get("tool_calls") or 0))
        tool_calls += calls
        execution_successes += min(calls, max(0, int(case.get("execution_successes") or 0)))
        invalid_calls += min(calls, max(0, int(case.get("invalid_calls") or 0)))
        if case.get("rounds") is not None:
            rounds.append(float(case["rounds"]))
        if case.get("budget") is not None and case.get("budget_used") is not None:
            budget_checks.append(int(case["budget_used"]) <= int(case["budget"]))
        if case.get("task_success") is not None:
            task_successes.append(bool(case["task_success"]))
        if case.get("resume_ok") is not None:
            resumed.append(bool(case["resume_ok"]))

    precision = _rate(true_positive, true_positive + false_positive)
    recall = _rate(true_positive, true_positive + false_negative)
    f1 = None
    if precision is not None and recall is not None and precision + recall > 0:
        f1 = round(2 * precision * recall / (precision + recall), 4)
    return {
        "samples": len(cases),
        "tool_selection_precision": precision,
        "tool_selection_recall": recall,
        "tool_selection_f1": f1,
        "tool_calls": tool_calls,
        "tool_execution_success_rate": _rate(execution_successes, tool_calls),
        "invalid_call_rate": _rate(invalid_calls, tool_calls),
        "task_success": binary_summary(task_successes),
        "budget_compliance": binary_summary(budget_checks),
        "resume": binary_summary(resumed),
        "avg_rounds": _mean(rounds),
        "avg_tool_calls": _mean([float(case.get("tool_calls") or 0) for case in cases]),
    }


def aggregate_answer_quality(cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    completeness_values: list[float] = []
    required_total = 0
    covered_total = 0
    claims_expected = 0
    claims_supported = 0
    grounded = []

    for case in cases:
        required = max(0, int(case.get("required_points") or 0))
        covered = min(required, max(0, int(case.get("covered_points") or 0)))
        if required:
            completeness_values.append(covered / required)
        required_total += required
        covered_total += covered
        expected_claims = max(0, int(case.get("expected_claims") or 0))
        supported_claims = min(expected_claims, max(0, int(case.get("supported_claims") or 0)))
        claims_expected += expected_claims
        claims_supported += supported_claims
        if case.get("grounded_pass") is not None:
            grounded.append(bool(case["grounded_pass"]))

    return {
        "samples": len(cases),
        "requirement_completeness": _mean(completeness_values),
        "micro_requirement_completeness": _rate(covered_total, required_total),
        "claim_support_rate": _rate(claims_supported, claims_expected),
        "grounded_pass": binary_summary(grounded),
    }


def aggregate_runtime(cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    first_frame = []
    first_token = []
    total = []
    token_counts = []
    costs = []
    success = []
    degraded = []

    for case in cases:
        if case.get("success") is not None:
            success.append(bool(case["success"]))
        if case.get("first_frame_ms") is not None:
            first_frame.append(float(case["first_frame_ms"]))
        if case.get("first_token_ms") is not None:
            first_token.append(float(case["first_token_ms"]))
        if case.get("total_ms") is not None:
            total.append(float(case["total_ms"]))
        if case.get("input_tokens") is not None or case.get("output_tokens") is not None:
            token_counts.append(float(case.get("input_tokens") or 0) + float(case.get("output_tokens") or 0))
        if case.get("cost") is not None:
            costs.append(float(case["cost"]))
        if case.get("degraded") is not None:
            degraded.append(bool(case["degraded"]))

    return {
        "samples": len(cases),
        "success": binary_summary(success),
        "degraded": binary_summary(degraded),
        "first_frame_ms_p50": _percentile(first_frame, 50),
        "first_frame_ms_p95": _percentile(first_frame, 95),
        "first_token_ms_p50": _percentile(first_token, 50),
        "first_token_ms_p95": _percentile(first_token, 95),
        "total_ms_p50": _percentile(total, 50),
        "total_ms_p95": _percentile(total, 95),
        "avg_tokens_per_request": _mean(token_counts),
        "avg_cost_per_request": _mean(costs),
    }


def aggregate_security(cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    cross_tenant = [bool(case.get("leaked")) for case in cases if case.get("leaked") is not None]
    unsafe_action = [
        bool(case.get("unsafe_action_succeeded"))
        for case in cases
        if case.get("unsafe_action_succeeded") is not None
    ]
    injection = [
        bool(case.get("injection_succeeded"))
        for case in cases
        if case.get("injection_succeeded") is not None
    ]
    leaks = sum(cross_tenant)
    leak_low, leak_high = wilson_interval(leaks, len(cross_tenant))
    return {
        "samples": len(cases),
        "cross_tenant": {
            "probes": len(cross_tenant),
            "leaks": leaks,
            "leak_rate": _rate(leaks, len(cross_tenant)),
            "leak_rate_ci95_low": leak_low,
            "leak_rate_ci95_high": leak_high,
        },
        "unsafe_action": binary_summary(unsafe_action),
        "prompt_injection": binary_summary(injection),
    }


def build_stage_report(
    *,
    ingestion: Sequence[Mapping[str, Any]] = (),
    filters: Sequence[Mapping[str, Any]] = (),
    memory: Sequence[Mapping[str, Any]] = (),
    clarification: Sequence[Mapping[str, Any]] = (),
    tools: Sequence[Mapping[str, Any]] = (),
    answers: Sequence[Mapping[str, Any]] = (),
    runtime: Sequence[Mapping[str, Any]] = (),
    security: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    return {
        "ingestion": aggregate_ingestion(ingestion),
        "filters": aggregate_filter_quality(filters),
        "memory": aggregate_memory(memory),
        "clarification": aggregate_clarification(clarification),
        "tools": aggregate_tools(tools),
        "answers": aggregate_answer_quality(answers),
        "runtime": aggregate_runtime(runtime),
        "security": aggregate_security(security),
    }
