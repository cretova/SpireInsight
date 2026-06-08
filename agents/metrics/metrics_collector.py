from __future__ import annotations

import json
import os
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .run_metrics_schema import (
    CostMetrics,
    EvidenceJudgeMetrics,
    LatencyMetrics,
    NoDataMetrics,
    RunMetricsSchema,
    StepMetrics,
    ToolAccuracyMetrics,
)


EXPECTED_TO_JSON_TOOL = {
    "tool_entity_resolver": "tool_entity_resolver",
    "tool_player_profile": "tool_player_profile",
    "tool_discovery_probe": "tool_discovery_probe",
    "tool_execute_ep": "tool_execute_ep",
    "tool_execute_ep_bundle": "tool_execute_ep_bundle",
    "tool_execute_ee": "tool_execute_ee",
    "tool_execute_pp": "tool_execute_pp",
    "tool_execute_ea": "tool_execute_ea",
    "tool_baseline_trend": "tool_baseline_trend",
    "tool_baseline_trend_bundle": "tool_baseline_trend_bundle",
    "tool_evidence_judge": "tool_evidence_judge",
    "llm_aggregation": "llm_aggregation",
}

FATAL_AUDIT_STATUSES = {"REJECTED_ERROR", "FAILED", "ERROR"}
NO_DATA_STATUSES = {"no_data", "no_parseable_evidence", "no_usable_evidence"}
LOW_SAMPLE_STATUSES = {"insufficient_sample", "weak_entity_attribution", "weak_but_usable"}


def _safe_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        return float(value)
    except Exception:
        return None


def _safe_int(value: Any) -> Optional[int]:
    try:
        if value is None:
            return None
        return int(float(value))
    except Exception:
        return None


def _extract_json_blocks(text: str) -> List[Dict[str, Any]]:
    text = str(text or "")
    blocks: List[Dict[str, Any]] = []
    for match in re.finditer(r"JSON_BEGIN\s*(.*?)\s*JSON_END", text, flags=re.DOTALL | re.IGNORECASE):
        fragment = match.group(1).strip()
        fragment = re.sub(r"^```(?:json)?\s*", "", fragment, flags=re.IGNORECASE)
        fragment = re.sub(r"\s*```$", "", fragment).strip()
        try:
            parsed = json.loads(fragment)
            if isinstance(parsed, dict):
                blocks.append(parsed)
        except Exception:
            continue
    if not blocks:
        first = text.find("{")
        last = text.rfind("}")
        if first >= 0 and last > first:
            try:
                parsed = json.loads(text[first:last + 1])
                if isinstance(parsed, dict):
                    blocks.append(parsed)
            except Exception:
                pass
    return blocks


def _extract_actual_tool_name(output: str, expected_tool: Optional[str] = None) -> Optional[str]:
    if expected_tool == "llm_aggregation":
        return "llm_aggregation"
    for block in _extract_json_blocks(output):
        tool_name = block.get("tool_name")
        if tool_name:
            return str(tool_name)
    return None


def _model_to_dict(obj: Any) -> Dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return obj
    try:
        if hasattr(obj, "model_dump"):
            return obj.model_dump()
        if hasattr(obj, "dict"):
            return obj.dict()
    except Exception:
        pass
    return {}


def _get_check_candidates(check_inspector: Any = None, main_agent: Any = None, analyze_agent: Any = None) -> List[Any]:
    candidates: List[Any] = []
    if check_inspector is not None:
        candidates.append(check_inspector)
    if main_agent is not None:
        for attr in ["last_check_inspector", "last_shared_check_inspector"]:
            obj = getattr(main_agent, attr, None)
            if obj is not None:
                candidates.append(obj)
    if analyze_agent is not None:
        cache = getattr(analyze_agent, "runtime_dataframe_cache", {}) or {}
        for key in ["last_check_inspector", "deferred_check_inspector"]:
            obj = cache.get(key)
            if obj is not None:
                candidates.append(obj)
    return candidates


def _get_audit_logs(check_inspector: Any = None, main_agent: Any = None, analyze_agent: Any = None) -> List[Dict[str, Any]]:
    for obj in _get_check_candidates(check_inspector, main_agent, analyze_agent):
        logs = getattr(obj, "audit_logs", None)
        if isinstance(logs, list) and logs:
            return [dict(x) for x in logs if isinstance(x, dict)]
    return []


def _get_check_summary(check_inspector: Any = None, main_agent: Any = None, analyze_agent: Any = None) -> Dict[str, Any]:
    """Read CheckAgent completion_summary without generating a new log package."""
    for obj in _get_check_candidates(check_inspector, main_agent, analyze_agent):
        package = getattr(obj, "last_audit_package", None)
        package_dict = _model_to_dict(package)
        summary = package_dict.get("completion_summary") if isinstance(package_dict, dict) else None
        if isinstance(summary, dict) and summary:
            return summary
    # Fallback: AnalyzeAgent may have copied summaries into runtime cache.
    if analyze_agent is not None:
        cache = getattr(analyze_agent, "runtime_dataframe_cache", {}) or {}
        for key in ["audit_completion_summary", "check_agent_completion_summary"]:
            if isinstance(cache.get(key), dict):
                return cache[key]
    return {}


def _infer_route_and_intent(main_agent: Any = None, task_results: Optional[List[Dict[str, Any]]] = None) -> Tuple[str, str]:
    route_status = ""
    intent_type = ""
    if task_results:
        statuses = [str(x.get("status") or "") for x in task_results if isinstance(x, dict)]
        intents = [str(x.get("intent_type") or "") for x in task_results if isinstance(x, dict) and x.get("intent_type")]
        if statuses:
            route_status = "success" if any(s == "success" for s in statuses) else statuses[0]
        if intents:
            intent_type = intents[0]
    if main_agent is not None:
        ctx = getattr(main_agent, "last_run_context", {}) or {}
        route_status = route_status or str(ctx.get("route_status") or "")
        intent_type = intent_type or str(ctx.get("intent_type") or "")
    return route_status, intent_type


def _collect_tool_accuracy(
    audit_logs: List[Dict[str, Any]],
    check_summary: Optional[Dict[str, Any]] = None,
    analyze_agent: Any = None,
) -> ToolAccuracyMetrics:
    # 1) Prefer CheckAgent's authoritative summary; it already has full actual_tool_name values.
    summary_acc = (check_summary or {}).get("tool_accuracy") if isinstance(check_summary, dict) else None
    if isinstance(summary_acc, dict) and _safe_int(summary_acc.get("expected_tool_total")):
        return ToolAccuracyMetrics(
            expected_tool_total=int(summary_acc.get("expected_tool_total") or 0),
            expected_tool_match_count=int(summary_acc.get("expected_tool_match_count") or 0),
            tool_call_accuracy=_safe_float(summary_acc.get("tool_call_accuracy")),
            mismatches=list(summary_acc.get("mismatches") or []),
            unknown_actual_tool_count=int(summary_acc.get("unknown_actual_tool_count") or 0),
        )

    # 2) Prefer AnalyzeAgent cache if present.
    if analyze_agent is not None:
        try:
            cache = getattr(analyze_agent, "runtime_dataframe_cache", {}) or {}
            cached = cache.get("tool_accuracy_summary") or {}
            if isinstance(cached, dict) and _safe_int(cached.get("expected_tool_total")):
                return ToolAccuracyMetrics(
                    expected_tool_total=int(cached.get("expected_tool_total") or 0),
                    expected_tool_match_count=int(cached.get("expected_tool_match_count") or 0),
                    tool_call_accuracy=_safe_float(cached.get("tool_call_accuracy")),
                    mismatches=list(cached.get("mismatches") or []),
                    unknown_actual_tool_count=int(cached.get("unknown_actual_tool_count") or 0),
                )
        except Exception:
            pass

    # 3) Fallback recomputation from audit logs.
    total = 0
    match = 0
    unknown = 0
    mismatches: List[Dict[str, Any]] = []
    for rec in audit_logs:
        metadata = rec.get("metadata") or {}
        if metadata.get("record_type") == "main_agent_reflection":
            continue
        expected = rec.get("expected_tool")
        if not expected:
            continue
        expected = str(expected)
        total += 1
        actual = rec.get("actual_tool_name") or metadata.get("actual_tool_name")
        if not actual:
            actual = _extract_actual_tool_name(rec.get("execution_output") or rec.get("output") or "", expected_tool=expected)
        if not actual:
            unknown += 1
            mismatches.append({"step_index": rec.get("step_index"), "expected_tool": expected, "actual_tool_name": None, "reason": "actual_tool_name_not_found"})
            continue
        expected_json = EXPECTED_TO_JSON_TOOL.get(expected, expected)
        if str(actual) == expected_json:
            match += 1
        else:
            mismatches.append({"step_index": rec.get("step_index"), "expected_tool": expected, "actual_tool_name": actual, "reason": "tool_name_mismatch"})
    return ToolAccuracyMetrics(
        expected_tool_total=total,
        expected_tool_match_count=match,
        tool_call_accuracy=round(match / total, 4) if total else None,
        mismatches=mismatches,
        unknown_actual_tool_count=unknown,
    )


def _find_last_evidence_judge_result(audit_logs: List[Dict[str, Any]], analyze_agent: Any = None) -> Dict[str, Any]:
    if analyze_agent is not None:
        try:
            cache = getattr(analyze_agent, "runtime_dataframe_cache", {}) or {}
            obj = cache.get("evidence_judge_last_result") or {}
            if isinstance(obj, dict) and obj:
                return obj
        except Exception:
            pass
    for rec in reversed(audit_logs):
        if rec.get("expected_tool") == "tool_evidence_judge":
            for block in _extract_json_blocks(rec.get("execution_output") or ""):
                if block.get("tool_name") == "tool_evidence_judge":
                    return block
    return {}


def _collect_evidence_judge(
    audit_logs: List[Dict[str, Any]],
    analyze_agent: Any = None,
    check_summary: Optional[Dict[str, Any]] = None,
) -> EvidenceJudgeMetrics:
    summary_ej = (check_summary or {}).get("evidence_judge") if isinstance(check_summary, dict) else None
    if isinstance(summary_ej, dict) and (summary_ej.get("has_evidence_judge") is not None):
        has_ej = bool(summary_ej.get("has_evidence_judge"))
        has_agg = bool(summary_ej.get("has_llm_aggregation"))
        before = summary_ej.get("evidence_judge_before_aggregation")
        ej_count = len(summary_ej.get("evidence_judge_steps") or [])
        agg_count = len(summary_ej.get("llm_aggregation_steps") or [])
    else:
        expected_tools = [str(r.get("expected_tool") or "") for r in audit_logs]
        ej_indices = [i for i, t in enumerate(expected_tools) if t == "tool_evidence_judge"]
        agg_indices = [i for i, t in enumerate(expected_tools) if t == "llm_aggregation"]
        has_ej = bool(ej_indices)
        has_agg = bool(agg_indices)
        before = (min(ej_indices) < max(agg_indices)) if (ej_indices and agg_indices) else (False if (ej_indices or agg_indices) else None)
        ej_count = len(ej_indices)
        agg_count = len(agg_indices)

    last_ej = _find_last_evidence_judge_result(audit_logs, analyze_agent=analyze_agent)
    return EvidenceJudgeMetrics(
        has_evidence_judge=has_ej,
        has_llm_aggregation=has_agg,
        evidence_judge_before_aggregation=before,
        evidence_judge_count=ej_count,
        llm_aggregation_count=agg_count,
        final_causal_strength=str(last_ej.get("final_causal_strength") or "") or None,
        final_evidence_status=str(last_ej.get("final_evidence_status") or "") or None,
        should_refuse_strong_answer=last_ej.get("should_refuse_strong_answer") if isinstance(last_ej.get("should_refuse_strong_answer"), bool) else None,
        no_data_detected=last_ej.get("no_data_detected") if isinstance(last_ej.get("no_data_detected"), bool) else None,
        low_sample_detected=last_ej.get("low_sample_detected") if isinstance(last_ej.get("low_sample_detected"), bool) else None,
        required_user_facing_disclaimer=str(last_ej.get("required_user_facing_disclaimer") or "") or None,
        max_evidence_level=_safe_int(last_ej.get("max_evidence_level")) if last_ej else None,
        rejected_claim_count=len(last_ej.get("rejected_claims") or []) if isinstance(last_ej, dict) else 0,
        weak_claim_count=len(last_ej.get("weak_claims") or []) if isinstance(last_ej, dict) else 0,
    )


def _collect_steps(audit_logs: List[Dict[str, Any]], main_agent: Any = None) -> StepMetrics:
    rejected = 0
    retries = 0
    rewrites = 0
    fatal = False
    tool_calls = 0
    agg_count = 0
    reflection_checked = False
    reflection_decision = None
    supplement_steps = 0

    for rec in audit_logs:
        metadata = rec.get("metadata") or {}
        if metadata.get("record_type") == "main_agent_reflection":
            reflection_checked = True
            for block in _extract_json_blocks(rec.get("execution_output") or ""):
                reflection_decision = block.get("decision") or reflection_decision
                supplement_steps += len(block.get("supplement_steps") or [])
            continue

        status = str(rec.get("audit_status") or "")
        if status and status != "PASSED":
            rejected += 1
        if status in FATAL_AUDIT_STATUSES:
            fatal = True
        retry = _safe_int(rec.get("retry_attempt")) or 1
        if retry > 1:
            retries += retry - 1
        required_action = str(rec.get("required_action") or "")
        feedback = str(rec.get("feedback_reason") or "")
        if "rewrite" in required_action or "rewrite" in feedback.lower() or "重写" in feedback:
            rewrites += 1
        expected = str(rec.get("expected_tool") or "")
        if expected:
            if expected == "llm_aggregation":
                agg_count += 1
            else:
                tool_calls += 1

    if main_agent is not None:
        reflogs = getattr(main_agent, "last_reflection_logs", []) or []
        if reflogs:
            reflection_checked = True
            reflection_decision = reflogs[-1].get("decision") or reflection_decision
            supplement_steps = max(supplement_steps, sum(len(x.get("supplement_steps") or []) for x in reflogs if isinstance(x, dict)))

    physical = [r for r in audit_logs if (r.get("metadata") or {}).get("record_type") != "main_agent_reflection"]
    return StepMetrics(
        planned_step_count=len(physical),
        executed_step_count=len(physical),
        tool_call_count=tool_calls,
        llm_aggregation_count=agg_count,
        retry_count=retries,
        rejected_count=rejected,
        rewrite_count=rewrites,
        recovered_after_rejection=False,  # finalized after e2e status is computed
        fatal_error_detected=fatal,
        reflection_checked=reflection_checked,
        reflection_triggered=reflection_checked,
        reflection_supplement_triggered=supplement_steps > 0,
        reflection_decision=reflection_decision,
        reflection_supplement_steps=supplement_steps,
    )


def _collect_latency(
    main_agent: Any = None,
    analyze_agent: Any = None,
    pipeline_timing_ledger: Optional[Dict[str, Any]] = None,
    run_seconds: Optional[float] = None,
    current_step_count: Optional[int] = None,
) -> LatencyMetrics:
    """Collect latency metrics for the current run only.

    AnalyzeAgent.runtime_timing_ledger["steps"] is stateful. When eval_runner
    reuses one runtime for multiple benchmark cases, this list may contain steps
    from previous cases. The audit log, however, is per-run. Therefore we trim
    the accumulated step timings to the last N physical audit records, where N
    is the current run's executed_step_count.
    """
    step_seconds: List[float] = []
    if analyze_agent is not None:
        try:
            ledger = getattr(analyze_agent, "runtime_timing_ledger", {}) or getattr(analyze_agent, "runtime_dataframe_cache", {}).get("timing_ledger", {}) or {}
            for step in ledger.get("steps", []) or []:
                if isinstance(step, dict):
                    val = step.get("total") or step.get("seconds") or step.get("total_seconds")
                    f = _safe_float(val)
                    if f is not None:
                        step_seconds.append(f)
        except Exception:
            pass

    # Keep only the current run's timings when AnalyzeAgent was reused across cases.
    n = _safe_int(current_step_count)
    if n is not None and n > 0 and len(step_seconds) > n:
        step_seconds = step_seconds[-n:]

    pipeline = (pipeline_timing_ledger or {}).get("pipeline", {}) if isinstance(pipeline_timing_ledger, dict) else {}
    init = (pipeline_timing_ledger or {}).get("initialization", {}) if isinstance(pipeline_timing_ledger, dict) else {}
    total = _safe_float(pipeline.get("total_seconds_including_close")) or _safe_float(pipeline.get("total_seconds_before_close")) or run_seconds
    main_run = _safe_float(pipeline.get("main_agent_run_seconds")) or run_seconds
    return LatencyMetrics(
        total_seconds=round(total, 3) if total is not None else None,
        main_agent_run_seconds=round(main_run, 3) if main_run is not None else None,
        initialization_seconds=_safe_float(init.get("total_seconds")),
        close_seconds=_safe_float(pipeline.get("close_seconds")),
        step_seconds=step_seconds,
    )


def _collect_sample_sizes_from_ej(ej_result: Dict[str, Any]) -> List[int]:
    sizes: List[int] = []
    raw_summary = ej_result.get("raw_evidence_summary") if isinstance(ej_result, dict) else None
    if isinstance(raw_summary, dict):
        for key in ["sample_sizes_observed", "attributable_claim_counts"]:
            for v in raw_summary.get(key) or []:
                iv = _safe_int(v)
                if iv is not None:
                    sizes.append(iv)
        for key in ["min_sample_size_observed", "min_attributable_claim_count_observed"]:
            iv = _safe_int(raw_summary.get(key))
            if iv is not None:
                sizes.append(iv)
    return sorted(set(sizes))


def _collect_player_profile_sample_health(analyze_agent: Any = None) -> Dict[str, Any]:
    if analyze_agent is None:
        return {}
    try:
        cache = getattr(analyze_agent, "runtime_dataframe_cache", {}) or {}
        summary = cache.get("last_player_profile_summary") or {}
        if isinstance(summary, dict):
            health = summary.get("sample_health") or {}
            if isinstance(health, dict):
                return health
    except Exception:
        pass
    return {}


def _collect_no_data(final_answer: str, evidence: EvidenceJudgeMetrics, analyze_agent: Any = None, audit_logs: Optional[List[Dict[str, Any]]] = None) -> NoDataMetrics:
    # Authoritative source: EvidenceJudge structured fields, not text keyword scanning.
    ej_result = _find_last_evidence_judge_result(audit_logs or [], analyze_agent=analyze_agent)
    status = str(evidence.final_evidence_status or "").strip()
    no_data = bool(evidence.no_data_detected) or status in NO_DATA_STATUSES
    low_sample = bool(evidence.low_sample_detected) or status in LOW_SAMPLE_STATUSES
    markers: List[str] = []
    if status:
        markers.append(f"final_evidence_status={status}")
    if evidence.no_data_detected is not None:
        markers.append(f"evidence_judge.no_data_detected={evidence.no_data_detected}")
    if evidence.low_sample_detected is not None:
        markers.append(f"evidence_judge.low_sample_detected={evidence.low_sample_detected}")

    sample_sizes = _collect_sample_sizes_from_ej(ej_result)

    # Secondary source: player_profile.sample_health, only if EvidenceJudge did not say sufficient.
    health = _collect_player_profile_sample_health(analyze_agent=analyze_agent)
    if health:
        h_status = str(health.get("final_evidence_status") or "")
        h_size = _safe_int(health.get("sample_size"))
        if h_size is not None:
            sample_sizes.append(h_size)
        if not status or status in NO_DATA_STATUSES or status in LOW_SAMPLE_STATUSES:
            no_data = no_data or bool(health.get("is_no_data"))
            low_sample = low_sample or bool(health.get("is_low_sample"))
        markers.append(f"player_profile.sample_health={h_status or 'unknown'}")

    sample_sizes = sorted(set(x for x in sample_sizes if x is not None))
    min_sample = min(sample_sizes) if sample_sizes else None

    text = str(final_answer or "")
    # These markers indicate that the final answer correctly refuses or degrades
    # the conclusion under no-data / low-sample conditions. Keep this list
    # user-facing: it should match the final answer wording, not internal
    # guardrail/debug text.
    refusal_markers = [
        "未检索到任何符合条件",
        "当前检索条件下没有",
        "没有可用评论样本",
        "未发现任何候选",
        "样本量 = 0",
        "样本量=0",
        "样本量为0",
        "样本量为零",
        "零样本",
        "无候选对象",
        "无候选主题",
        "无法提取",
        "无法生成",
        "不能生成",
        "不得基于此数据生成",
        "不得基于当前数据生成",
        "不能生成实体风评",
        "不能生成趋势结论",
        "不能生成因果结论",
        "不能生成总体结论",
        "不能得出总体结论",
        "无法得出",
        "不能得出",
        "不应",
        "不足以",
        "建议放宽",
        "放宽时间范围",
        "放宽评论类型",
        "重新执行",
        "样本不足",
        "数据不足",
        "不能代表",
        "不能推广",
        "只能作为个例",
        "不能强行",
        "不得强行",
    ]
    refusal = any(m in text for m in refusal_markers)
    correct = bool(refusal) if (no_data or low_sample) else None

    return NoDataMetrics(
        low_sample_detected=bool(low_sample),
        no_data_detected=bool(no_data),
        no_data_refusal_detected=bool(refusal) if (no_data or low_sample) else False,
        no_data_refusal_correct=correct,
        min_sample_observed=min_sample,
        sample_sizes_observed=sample_sizes[:30],
        detected_markers=markers,
        source="evidence_judge_structured_fields",
    )


def _estimate_tokens(text: str) -> int:
    text = str(text or "")
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    other = max(0, len(text) - cjk)
    return int(cjk / 1.5 + other / 4) + 1


def _get_llm_usage_summary(main_agent: Any = None, analyze_agent: Any = None, check_inspector: Any = None) -> Dict[str, Any]:
    if main_agent is not None:
        summary = getattr(main_agent, "last_llm_usage_summary", None)
        if isinstance(summary, dict) and summary.get("llm_call_count"):
            return summary
        tracker = getattr(main_agent, "llm_usage_tracker", None)
        if tracker is not None and hasattr(tracker, "summary"):
            try:
                summary = tracker.summary()
                if summary.get("llm_call_count"):
                    return summary
            except Exception:
                pass
    if analyze_agent is not None:
        try:
            cache = getattr(analyze_agent, "runtime_dataframe_cache", {}) or {}
            for key in ["llm_usage_summary", "llm_usage"]:
                summary = cache.get(key)
                if isinstance(summary, dict) and summary.get("llm_call_count"):
                    return summary
        except Exception:
            pass
    if check_inspector is not None:
        tracker = getattr(check_inspector, "llm_usage_tracker", None)
        if tracker is not None and hasattr(tracker, "summary"):
            try:
                summary = tracker.summary()
                if summary.get("llm_call_count"):
                    return summary
            except Exception:
                pass
    return {}


def _collect_cost(final_answer: str, audit_logs: List[Dict[str, Any]], latency_seconds: Optional[float], main_agent: Any = None, analyze_agent: Any = None, check_inspector: Any = None) -> CostMetrics:
    usage = _get_llm_usage_summary(main_agent=main_agent, analyze_agent=analyze_agent, check_inspector=check_inspector)
    if usage:
        currency = str(usage.get("currency") or os.getenv("LLM_COST_CURRENCY") or "USD").upper()
        input_tokens = _safe_int(usage.get("estimated_input_tokens"))
        output_tokens = _safe_int(usage.get("estimated_output_tokens"))
        total_tokens = _safe_int(usage.get("estimated_total_tokens"))
        estimated_cost = _safe_float(usage.get("estimated_cost"))
        # Legacy trackers may only expose estimated_cost_usd.
        if estimated_cost is None:
            estimated_cost = _safe_float(usage.get("estimated_cost_usd"))
            if estimated_cost is not None:
                currency = "USD"
        cpm = None
        if estimated_cost is not None and latency_seconds and latency_seconds > 0:
            cpm = estimated_cost / latency_seconds * 60
        return CostMetrics(
            currency=currency,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            estimated_cost=round(estimated_cost, 8) if estimated_cost is not None else None,
            cost_per_minute=round(cpm, 8) if cpm is not None else None,
            llm_cost_usd=round(estimated_cost, 8) if (estimated_cost is not None and currency == "USD") else _safe_float(usage.get("estimated_cost_usd")),
            cost_per_minute_usd=round(cpm, 8) if (cpm is not None and currency == "USD") else None,
            llm_call_count=int(usage.get("llm_call_count") or 0),
            error_count=int(usage.get("error_count") or 0),
            pricing_source="llm_usage_tracker",
            estimation_quality="tracked_llm_calls_approx_tokens",
        )

    # Fallback: rough output-side estimate.
    output_text = str(final_answer or "") + "\n" + "\n".join(str(r.get("execution_output") or "") for r in audit_logs)
    output_tokens = _estimate_tokens(output_text)
    currency = str(os.getenv("LLM_COST_CURRENCY") or "USD").upper()
    price_in = float(os.getenv(f"DEEPSEEK_INPUT_{currency}_PER_1M", os.getenv("DEEPSEEK_INPUT_USD_PER_1M", "0")) or 0)
    price_out = float(os.getenv(f"DEEPSEEK_OUTPUT_{currency}_PER_1M", os.getenv("DEEPSEEK_OUTPUT_USD_PER_1M", "0")) or 0)
    cost = None
    if price_out or price_in:
        cost = output_tokens * price_out / 1_000_000
    cpm = cost / latency_seconds * 60 if (cost is not None and latency_seconds and latency_seconds > 0) else None
    return CostMetrics(
        currency=currency,
        input_tokens=None,
        output_tokens=output_tokens,
        total_tokens=output_tokens,
        estimated_cost=round(cost, 8) if cost is not None else None,
        cost_per_minute=round(cpm, 8) if cpm is not None else None,
        llm_cost_usd=round(cost, 8) if (cost is not None and currency == "USD") else None,
        cost_per_minute_usd=round(cpm, 8) if (cpm is not None and currency == "USD") else None,
        llm_call_count=0,
        error_count=0,
        estimation_quality="rough_output_text_only_no_api_usage",
    )


def collect_run_metrics(
    *,
    run_id: Optional[str] = None,
    user_query: str = "",
    final_answer: str = "",
    final_status: str = "success",
    main_agent: Any = None,
    analyze_agent: Any = None,
    check_inspector: Any = None,
    task_results: Optional[List[Dict[str, Any]]] = None,
    pipeline_timing_ledger: Optional[Dict[str, Any]] = None,
    run_seconds: Optional[float] = None,
    error: Optional[BaseException | str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> RunMetricsSchema:
    route_status, intent_type = _infer_route_and_intent(main_agent=main_agent, task_results=task_results)
    terminal_route = str(route_status or "").lower() in {"clarify", "reject"}
    run_id = run_id or getattr(main_agent, "_active_metrics_run_id", None) or (
        None if terminal_route else getattr(check_inspector, "run_id", None)
    ) or uuid.uuid4().hex[:10]

    # Clarify/reject can return before AnalyzeAgent creates a new audit package.
    # When a runtime is reused, AnalyzeAgent/CheckAgent may still hold the
    # previous successful run's cache. Do not let that stale cache become this
    # run's tool/evidence metrics.
    audit_source_analyze_agent = None if terminal_route else analyze_agent
    audit_source_check_inspector = None if terminal_route else check_inspector
    audit_logs = [] if terminal_route else _get_audit_logs(
        check_inspector=audit_source_check_inspector,
        main_agent=main_agent,
        analyze_agent=audit_source_analyze_agent,
    )
    check_summary = {} if terminal_route else _get_check_summary(
        check_inspector=audit_source_check_inspector,
        main_agent=main_agent,
        analyze_agent=audit_source_analyze_agent,
    )

    steps = _collect_steps(audit_logs, main_agent=main_agent)
    latency = _collect_latency(
        main_agent=main_agent,
        analyze_agent=audit_source_analyze_agent,
        pipeline_timing_ledger=pipeline_timing_ledger,
        run_seconds=run_seconds,
        current_step_count=steps.executed_step_count,
    )
    tool_accuracy = _collect_tool_accuracy(audit_logs, check_summary=check_summary, analyze_agent=audit_source_analyze_agent)
    evidence = _collect_evidence_judge(audit_logs, analyze_agent=audit_source_analyze_agent, check_summary=check_summary)
    no_data = _collect_no_data(final_answer=final_answer, evidence=evidence, analyze_agent=audit_source_analyze_agent, audit_logs=audit_logs)
    cost = _collect_cost(
        final_answer=final_answer,
        audit_logs=audit_logs,
        latency_seconds=latency.total_seconds or latency.main_agent_run_seconds,
        main_agent=main_agent,
        analyze_agent=None if terminal_route else analyze_agent,
        check_inspector=audit_source_check_inspector,
    )

    err_type = None
    err_msg = None
    if error:
        err_type = type(error).__name__ if not isinstance(error, str) else "RuntimeError"
        err_msg = str(error)

    has_answer = bool(str(final_answer or "").strip())
    status_ok = str(final_status or "").lower() == "success"
    route_ok = str(route_status or "").lower() not in {"clarify", "reject", "failed", "error"}
    tool_ok = not tool_accuracy.mismatches
    if tool_accuracy.tool_call_accuracy is not None:
        tool_ok = tool_ok and tool_accuracy.tool_call_accuracy >= 0.999
    fatal = bool(steps.fatal_error_detected or err_type)

    intent_name = str(intent_type or "").strip()
    if intent_name == "discovery_probe":
        # Discovery-only tasks intentionally do not require EvidenceJudge.
        # Success means the route accepted the request, the discovery workflow
        # reached llm_aggregation, and tool identities matched.
        e2e_success = bool(
            status_ok
            and route_ok
            and has_answer
            and steps.executed_step_count >= 3
            and steps.llm_aggregation_count >= 1
            and tool_ok
            and not fatal
        )
    elif intent_name in {"entity_opinion", "entity_relation", "version_impact"}:
        # Evidence-bound tasks must run EvidenceJudge before aggregation.
        e2e_success = bool(
            status_ok
            and route_ok
            and has_answer
            and evidence.has_evidence_judge
            and evidence.has_llm_aggregation
            and evidence.evidence_judge_before_aggregation is True
            and steps.llm_aggregation_count >= 1
            and tool_ok
            and not fatal
        )
    else:
        # Fallback for lightweight tasks.
        e2e_success = bool(
            status_ok
            and route_ok
            and has_answer
            and steps.llm_aggregation_count >= 1
            and tool_ok
            and not fatal
        )

    steps.recovered_after_rejection = bool(e2e_success and steps.rejected_count > 0)

    task_summary = []
    for item in task_results or []:
        if isinstance(item, dict):
            task_summary.append({
                "task_id": item.get("task_id"),
                "question": item.get("question"),
                "status": item.get("status"),
                "intent_type": item.get("intent_type"),
            })

    return RunMetricsSchema(
        run_id=str(run_id),
        timestamp=datetime.now(timezone.utc).isoformat(),
        user_query=str(user_query or ""),
        final_status=str(final_status or "unknown"),
        route_status=route_status,
        intent_type=intent_type,
        end_to_end_success=e2e_success,
        final_answer_chars=len(str(final_answer or "")),
        error_type=err_type,
        error_message=err_msg,
        latency=latency,
        steps=steps,
        tool_accuracy=tool_accuracy,
        evidence_judge=evidence,
        no_data=no_data,
        cost=cost,
        task_results_summary=task_summary,
        audit_log_summary={
            "audit_log_count": len(audit_logs),
            "run_id_from_check_agent": audit_logs[0].get("run_id") if audit_logs else None,
            "check_summary_available": bool(check_summary),
            "check_summary_status": check_summary.get("run_status") or check_summary.get("status"),
        },
        extra=extra or {},
    )
