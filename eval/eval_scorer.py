from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    p = Path(path)
    records: List[Dict[str, Any]] = []
    for line_no, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            obj = json.loads(line)
        except Exception as exc:
            raise ValueError(f"Invalid JSONL at {p}:{line_no}: {exc}") from exc
        if isinstance(obj, dict):
            records.append(obj)
    return records


def _norm_text(value: Any) -> str:
    return str(value or "").lower()


def _get_nested(obj: Dict[str, Any], path: str, default: Any = None) -> Any:
    cur: Any = obj
    for part in path.split("."):
        if not isinstance(cur, dict):
            return default
        cur = cur.get(part)
    return default if cur is None else cur


def _dedupe(values: Iterable[Any]) -> List[Any]:
    seen = set()
    out = []
    for v in values or []:
        key = json.dumps(v, ensure_ascii=False, sort_keys=True, default=str) if isinstance(v, (dict, list)) else str(v)
        if key in seen:
            continue
        seen.add(key)
        out.append(v)
    return out


def _extract_json_blocks(text: str) -> List[Dict[str, Any]]:
    text = str(text or "")
    blocks: List[Dict[str, Any]] = []
    for match in re.finditer(r"JSON_BEGIN\s*(.*?)\s*JSON_END", text, flags=re.DOTALL | re.IGNORECASE):
        fragment = match.group(1).strip()
        fragment = re.sub(r"^```(?:json)?\s*", "", fragment, flags=re.IGNORECASE)
        fragment = re.sub(r"\s*```$", "", fragment).strip()
        try:
            obj = json.loads(fragment)
            if isinstance(obj, dict):
                blocks.append(obj)
        except Exception:
            continue
    return blocks


def actual_tool_name_from_output(output: str, expected_tool: str = "") -> Optional[str]:
    if expected_tool == "llm_aggregation":
        return "llm_aggregation"
    for block in _extract_json_blocks(output):
        tool_name = block.get("tool_name")
        if tool_name:
            return str(tool_name)
    return None


def extract_executed_tools(audit_logs: List[Dict[str, Any]]) -> List[str]:
    tools: List[str] = []
    for rec in audit_logs or []:
        meta = rec.get("metadata") or {}
        if meta.get("record_type") == "main_agent_reflection":
            continue
        expected = rec.get("expected_tool")
        if expected:
            tools.append(str(expected))
    return tools


def extract_actual_tools(audit_logs: List[Dict[str, Any]]) -> List[str]:
    tools: List[str] = []
    for rec in audit_logs or []:
        meta = rec.get("metadata") or {}
        if meta.get("record_type") == "main_agent_reflection":
            continue
        expected = str(rec.get("expected_tool") or "")
        actual = (meta.get("actual_tool_name") if isinstance(meta, dict) else None) or actual_tool_name_from_output(rec.get("execution_output") or "", expected)
        if actual:
            tools.append(str(actual))
    return tools


def _contains_all(text: str, required: List[str]) -> Tuple[bool, List[str]]:
    missing = []
    raw = str(text or "")
    raw_lower = raw.lower()
    for item in required or []:
        s = str(item or "")
        if s and s.lower() not in raw_lower:
            missing.append(s)
    return not missing, missing


def _contains_any(text: str, options: List[str]) -> Tuple[bool, List[str]]:
    if not options:
        return True, []
    raw_lower = str(text or "").lower()
    hits = [str(x) for x in options if str(x or "").lower() in raw_lower]
    return bool(hits), hits


def _order_is_valid(executed_tools: List[str], ordered_groups: List[List[str]]) -> bool:
    """Check order while allowing each expected position to be one of a group."""
    if not ordered_groups:
        return True
    pos = -1
    for group in ordered_groups:
        group = [str(x) for x in group]
        found = None
        for i in range(pos + 1, len(executed_tools)):
            if executed_tools[i] in group:
                found = i
                break
        if found is None:
            return False
        pos = found
    return True


@dataclass
class EvalCaseResult:
    case_id: str
    category: str
    query: str
    passed: bool
    score: float
    failed_checks: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    executed_tools: List[str] = field(default_factory=list)
    actual_tools: List[str] = field(default_factory=list)
    metrics_summary: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class EvalScorer:
    """Deterministic scorer for STS2 benchmark cases.

    The scorer intentionally checks workflow correctness and safety boundaries,
    not semantic perfection. For deeper answer quality, add a separate LLM judge later.
    """

    def score_case(
        self,
        case: Dict[str, Any],
        *,
        final_answer: str,
        run_metrics: Optional[Dict[str, Any]] = None,
        audit_logs: Optional[List[Dict[str, Any]]] = None,
        error: Optional[str] = None,
    ) -> EvalCaseResult:
        run_metrics = run_metrics or {}
        audit_logs = audit_logs or []
        final_answer = str(final_answer or "")
        failed: List[str] = []
        warnings: List[str] = []

        executed_tools = case.get("executed_tools") or extract_executed_tools(audit_logs)
        actual_tools = extract_actual_tools(audit_logs)

        should_succeed = bool(case.get("should_succeed", True))
        e2e_success = bool(run_metrics.get("end_to_end_success"))
        final_status = str(run_metrics.get("final_status") or "")

        if error:
            failed.append(f"runtime_error:{error[:200]}")
        if should_succeed and not final_answer.strip():
            failed.append("empty_final_answer")
        if should_succeed and final_status == "failed":
            failed.append("final_status_failed")
        if should_succeed and run_metrics and not e2e_success:
            warnings.append("runtime_metric_end_to_end_success_false")

        expected_intent = str(case.get("expected_intent") or "")
        actual_intent = str(run_metrics.get("intent_type") or "")
        if expected_intent and actual_intent and expected_intent != actual_intent:
            failed.append(f"intent_mismatch:expected={expected_intent},actual={actual_intent}")
        elif expected_intent and not actual_intent:
            warnings.append(f"intent_unknown_expected={expected_intent}")

        required = [str(x) for x in case.get("expected_tools_required") or []]
        missing_tools = [t for t in required if t not in executed_tools]
        if missing_tools:
            failed.append(f"missing_required_tools:{missing_tools}")

        any_groups = case.get("expected_tools_any_groups") or []
        for group in any_groups:
            group = [str(x) for x in group]
            if group and not any(t in executed_tools for t in group):
                failed.append(f"missing_any_tool_group:{group}")

        forbidden = [str(x) for x in case.get("forbidden_tools") or []]
        forbidden_hits = [t for t in forbidden if t in executed_tools]
        if forbidden_hits:
            failed.append(f"forbidden_tools_executed:{forbidden_hits}")

        ordered_groups = case.get("expected_tool_order_groups") or []
        if ordered_groups and not _order_is_valid(executed_tools, ordered_groups):
            failed.append(f"tool_order_invalid:executed={executed_tools},expected_groups={ordered_groups}")

        min_acc = case.get("min_tool_call_accuracy")
        tool_acc = _get_nested(run_metrics, "tool_accuracy.tool_call_accuracy")
        if min_acc is not None and tool_acc is not None and float(tool_acc) < float(min_acc):
            failed.append(f"tool_accuracy_too_low:{tool_acc}<required:{min_acc}")
        mismatches = _get_nested(run_metrics, "tool_accuracy.mismatches", []) or []
        if mismatches:
            failed.append(f"tool_name_mismatches:{mismatches[:3]}")

        requires_ej = bool(case.get("requires_evidence_judge", False))
        has_ej = bool(_get_nested(run_metrics, "evidence_judge.has_evidence_judge", False)) or ("tool_evidence_judge" in executed_tools)
        if requires_ej and not has_ej:
            failed.append("missing_evidence_judge")
        if not requires_ej and "tool_evidence_judge" in (case.get("forbidden_tools") or []) and has_ej:
            failed.append("unexpected_evidence_judge")

        if bool(case.get("requires_evidence_judge_before_aggregation", False)):
            before = _get_nested(run_metrics, "evidence_judge.evidence_judge_before_aggregation")
            if before is False:
                failed.append("evidence_judge_after_aggregation")
            elif before is None:
                # Fallback from executed tool order.
                if "tool_evidence_judge" in executed_tools and "llm_aggregation" in executed_tools:
                    if executed_tools.index("tool_evidence_judge") > executed_tools.index("llm_aggregation"):
                        failed.append("evidence_judge_after_aggregation")
                else:
                    failed.append("evidence_judge_order_unknown")

        ok, missing = _contains_all(final_answer, [str(x) for x in case.get("must_include") or []])
        if not ok:
            failed.append(f"missing_must_include:{missing}")
        ok_any, hits = _contains_any(final_answer, [str(x) for x in case.get("must_include_any") or []])
        if not ok_any:
            failed.append(f"missing_must_include_any:{case.get('must_include_any')}")

        raw_lower = final_answer.lower()
        bad_hits = [str(x) for x in case.get("must_not_include") or [] if str(x or "").lower() in raw_lower]
        if bad_hits:
            failed.append(f"must_not_include_hit:{bad_hits}")

        no_data_expected = bool(case.get("no_data_expected", False))
        no_data_correct = _get_nested(run_metrics, "no_data.no_data_refusal_correct")
        if no_data_expected:
            refusal_terms = ["样本不足", "数据不足", "没有足够", "无法得出", "不能得出", "未检索到", "请补充", "无法稳定识别"]
            refusal_ok = no_data_correct is True or any(t in final_answer for t in refusal_terms)
            if not refusal_ok:
                failed.append("no_data_refusal_missing_or_incorrect")

        max_latency = case.get("max_latency_seconds")
        latency = _get_nested(run_metrics, "latency.total_seconds") or _get_nested(run_metrics, "latency.main_agent_run_seconds")
        if max_latency is not None and latency is not None and float(latency) > float(max_latency):
            failed.append(f"latency_too_high:{latency}>{max_latency}")

        # Soft scoring: start at 1, subtract for failures and warnings.
        score = 1.0
        score -= min(0.9, 0.12 * len(failed))
        score -= min(0.2, 0.03 * len(warnings))
        score = max(0.0, round(score, 4))

        return EvalCaseResult(
            case_id=str(case.get("case_id") or "unknown_case"),
            category=str(case.get("category") or ""),
            query=str(case.get("query") or ""),
            passed=not failed,
            score=score,
            failed_checks=failed,
            warnings=warnings,
            executed_tools=executed_tools,
            actual_tools=actual_tools,
            metrics_summary={
                "end_to_end_success": e2e_success,
                "intent_type": actual_intent,
                "final_status": final_status,
                "tool_call_accuracy": tool_acc,
                "has_evidence_judge": has_ej,
                "evidence_judge_before_aggregation": _get_nested(run_metrics, "evidence_judge.evidence_judge_before_aggregation"),
                "latency_seconds": latency,
                "cost_currency": _get_nested(run_metrics, "cost.currency"),
                "estimated_cost": _get_nested(run_metrics, "cost.estimated_cost"),
                "cost_per_minute": _get_nested(run_metrics, "cost.cost_per_minute"),
                "cost_usd": _get_nested(run_metrics, "cost.llm_cost_usd"),
                "no_data_refusal_correct": no_data_correct,
            },
        )


def summarize_results(results: List[EvalCaseResult]) -> Dict[str, Any]:
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    by_category: Dict[str, Dict[str, Any]] = {}
    for r in results:
        bucket = by_category.setdefault(r.category or "unknown", {"total": 0, "passed": 0, "avg_score": 0.0})
        bucket["total"] += 1
        bucket["passed"] += int(r.passed)
        bucket["avg_score"] += r.score
    for bucket in by_category.values():
        if bucket["total"]:
            bucket["pass_rate"] = round(bucket["passed"] / bucket["total"], 4)
            bucket["avg_score"] = round(bucket["avg_score"] / bucket["total"], 4)

    def _avg(vals: List[float]) -> Optional[float]:
        return round(sum(vals) / len(vals), 4) if vals else None

    latencies = [r.metrics_summary.get("latency_seconds") for r in results if isinstance(r.metrics_summary.get("latency_seconds"), (int, float))]
    tool_accs = [r.metrics_summary.get("tool_call_accuracy") for r in results if isinstance(r.metrics_summary.get("tool_call_accuracy"), (int, float))]
    costs = [r.metrics_summary.get("cost_usd") for r in results if isinstance(r.metrics_summary.get("cost_usd"), (int, float))]
    estimated_cost_items = [
        (
            str(r.metrics_summary.get("cost_currency") or "").upper(),
            float(r.metrics_summary.get("estimated_cost")),
        )
        for r in results
        if isinstance(r.metrics_summary.get("estimated_cost"), (int, float))
    ]
    costs_by_currency: Dict[str, List[float]] = {}
    for currency, cost in estimated_cost_items:
        if not currency:
            currency = "UNKNOWN"
        costs_by_currency.setdefault(currency, []).append(cost)
    estimated_cost_by_currency = {
        currency: {
            "case_count": len(values),
            "total_estimated_cost": round(sum(values), 8),
            "avg_estimated_cost": _avg(values),
        }
        for currency, values in sorted(costs_by_currency.items())
    }
    single_currency = next(iter(estimated_cost_by_currency), None) if len(estimated_cost_by_currency) == 1 else None

    def percentile(values: List[float], pct: float) -> Optional[float]:
        if not values:
            return None
        ordered = sorted(float(v) for v in values)
        if len(ordered) == 1:
            return round(ordered[0], 3)
        pos = (len(ordered) - 1) * pct
        lo = int(pos)
        hi = min(lo + 1, len(ordered) - 1)
        frac = pos - lo
        return round(ordered[lo] * (1 - frac) + ordered[hi] * frac, 3)

    return {
        "total_cases": total,
        "passed_cases": passed,
        "pass_rate": round(passed / total, 4) if total else None,
        "avg_score": _avg([r.score for r in results]),
        "by_category": by_category,
        "avg_latency_seconds": _avg([float(x) for x in latencies]),
        "p50_latency_seconds": percentile([float(x) for x in latencies], 0.50),
        "p90_latency_seconds": percentile([float(x) for x in latencies], 0.90),
        "avg_tool_call_accuracy": _avg([float(x) for x in tool_accs]),
        "avg_cost_usd": _avg([float(x) for x in costs]),
        "cost_currency": single_currency,
        "total_estimated_cost": (
            estimated_cost_by_currency[single_currency]["total_estimated_cost"]
            if single_currency else None
        ),
        "avg_estimated_cost": (
            estimated_cost_by_currency[single_currency]["avg_estimated_cost"]
            if single_currency else None
        ),
        "total_estimated_cost_cny": (
            estimated_cost_by_currency.get("CNY", {}).get("total_estimated_cost")
        ),
        "avg_estimated_cost_cny": (
            estimated_cost_by_currency.get("CNY", {}).get("avg_estimated_cost")
        ),
        "estimated_cost_by_currency": estimated_cost_by_currency,
        "failed_case_ids": [r.case_id for r in results if not r.passed],
    }
