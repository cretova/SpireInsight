import json
import re
from pydantic import BaseModel, Field
from typing import Any, Dict, List, Literal, Optional, Tuple


class EvidenceJudgeInputSchema(BaseModel):
    """
    证据审查控制卡。
    不请求数据库，只审查各工具返回的 evidence package。
    """
    original_question: str = Field(default="", description="用户原问题。")
    causal_risk_level: Literal["low", "medium", "high"] = Field(default="medium", description="main agent 标注的因果风险。")
    evidence_texts: List[str] = Field(default_factory=list, description="各工具输出文本或 JSON 证据包。为空时 AnalyzeAgent 包装层会尝试使用历史工具输出。")
    min_sample_size: int = Field(default=30, description="低于该值时把相关结论降权。")
    allow_causal_language_threshold: int = Field(default=3, description="evidence_level 达到该值才允许较强因果措辞。")

def _strip_code_fence(text: str) -> str:
    text = str(text or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _extract_marked_json_blocks(text: str) -> List[Any]:
    if not text:
        return []

    pattern = re.compile(
        r"JSON_BEGIN\s*(.*?)\s*JSON_END",
        flags=re.DOTALL | re.IGNORECASE,
    )

    parsed: List[Any] = []

    for match in pattern.finditer(str(text)):
        fragment = _strip_code_fence(match.group(1))

        if not fragment:
            continue

        try:
            parsed.append(json.loads(fragment))
        except Exception:
            pass

    return parsed

def _debug_json_parse_probe(text: str) -> Dict[str, Any]:
    """
    只做 debug，不影响主逻辑。
    用于说明一段 evidence_text 为什么没被解析出来。
    """
    text = str(text or "")

    debug = {
        "length": len(text),
        "has_json_begin_end": "JSON_BEGIN" in text and "JSON_END" in text,
        "marked_block_count": 0,
        "marked_parse_ok_count": 0,
        "marked_parse_errors": [],
        "whole_parse_ok": False,
        "whole_parse_error": None,
        "first_last_brace_parse_ok": False,
        "first_last_brace_parse_error": None,
        "prefix_120": text[:120],
        "suffix_120": text[-120:],
    }

    pattern = re.compile(
        r"JSON_BEGIN\s*(.*?)\s*JSON_END",
        flags=re.DOTALL | re.IGNORECASE,
    )

    for match in pattern.finditer(text):
        debug["marked_block_count"] += 1
        fragment = _strip_code_fence(match.group(1))

        try:
            json.loads(fragment)
            debug["marked_parse_ok_count"] += 1
        except Exception as exc:
            debug["marked_parse_errors"].append(str(exc))

    try:
        json.loads(_strip_code_fence(text))
        debug["whole_parse_ok"] = True
    except Exception as exc:
        debug["whole_parse_error"] = str(exc)

    start = text.find("{")
    end = text.rfind("}")

    if start != -1 and end != -1 and end > start:
        fragment = text[start:end + 1]
        try:
            json.loads(fragment)
            debug["first_last_brace_parse_ok"] = True
        except Exception as exc:
            debug["first_last_brace_parse_error"] = str(exc)

    return debug

def _extract_json_candidates(text: str) -> List[Any]:
    """从工具输出文本中尽力抽取 JSON 对象。"""
    if not text:
        return []

    text = str(text)

    # 0. 优先解析 JSON_BEGIN / JSON_END
    marked = _extract_marked_json_blocks(text)
    if marked:
        return marked

    candidates = []

    # 1. 尝试整段解析
    try:
        candidates.append(json.loads(_strip_code_fence(text)))
        return candidates
    except Exception:
        pass

    # 2. 如果没有标记，则从第一个 { 到最后一个 } 兜底解析
    start = text.find("{")
    end = text.rfind("}")

    if start != -1 and end != -1 and end > start:
        fragment = text[start:end + 1]
        try:
            candidates.append(json.loads(fragment))
            return candidates
        except Exception:
            pass

    # 3. 原括号平衡逻辑保留
    starts = [i for i, ch in enumerate(text) if ch in "{["]
    for start in starts:
        stack = []
        in_string = False
        escape = False

        for idx in range(start, len(text)):
            ch = text[idx]

            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
                continue

            if ch == '"':
                in_string = True
            elif ch in "{[":
                stack.append(ch)
            elif ch in "}]":
                if not stack:
                    break

                opening = stack.pop()

                if (opening, ch) not in {("{", "}"), ("[", "]")}:
                    break

                if not stack:
                    fragment = text[start:idx + 1]
                    try:
                        candidates.append(json.loads(fragment))
                    except Exception:
                        pass
                    break

        if candidates:
            break

    return candidates


def _walk(obj: Any, path: str = "") -> List[Tuple[str, Any]]:
    items = [(path, obj)]
    if isinstance(obj, dict):
        for k, v in obj.items():
            items.extend(_walk(v, f"{path}.{k}" if path else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            items.extend(_walk(v, f"{path}[{i}]"))
    return items


def _collect_numbers(parsed_objects: List[Any]) -> Dict[str, Any]:
    evidence_levels = []
    sample_sizes = []
    p_values = []
    confidence_values = []
    causal_strengths = []
    warnings = []
    limitations = []
    safe_interpretations = []
    tool_names = []
    statuses = []
    sample_health_records = []
    no_data_flags = []
    low_sample_flags = []
    attributable_claim_counts = []

    for obj in parsed_objects:
        for path, value in _walk(obj):
            key = path.split(".")[-1].lower()
            if key == "tool_name" and isinstance(value, str):
                tool_names.append(value)
            if key == "evidence_level":
                try:
                    evidence_levels.append(int(value))
                except Exception:
                    pass
            if key in {"sample_size", "entity_sub_total", "matched_comment_count", "total_count"}:
                if isinstance(value, str):
                    digits = re.findall(r"\d+", value)
                    if digits:
                        sample_sizes.append(int(digits[0]))
                else:
                    try:
                        sample_sizes.append(int(value))
                    except Exception:
                        pass
            if key == "p_value":
                try:
                    p_values.append(float(value))
                except Exception:
                    pass
            if key in {"confidence", "data_status", "search_status"}:
                if isinstance(value, str):
                    confidence_values.append(value)
            if key in {"causal_strength", "final_causal_strength"} and isinstance(value, str):
                causal_strengths.append(value)
            if key in {"warnings", "limitations", "possible_confounders", "confounders"}:
                if isinstance(value, list):
                    warnings.extend(str(x) for x in value)
                elif value:
                    warnings.append(str(value))
            if key in {"safe_interpretation", "interpretation_note", "causal_note", "note"} and isinstance(value, str):
                safe_interpretations.append(value)
            if key in {"status", "data_status", "final_evidence_status", "search_status"} and isinstance(value, str):
                statuses.append(value)
            if key == "sample_health" and isinstance(value, dict):
                sample_health_records.append(value)
                if value.get("is_no_data") is not None:
                    no_data_flags.append(bool(value.get("is_no_data")))
                if value.get("is_low_sample") is not None:
                    low_sample_flags.append(bool(value.get("is_low_sample")))
            if key in {"is_no_data", "no_data", "no_data_detected"}:
                if isinstance(value, bool):
                    no_data_flags.append(value)
            if key in {"is_low_sample", "low_sample", "low_sample_detected"}:
                if isinstance(value, bool):
                    low_sample_flags.append(value)
            if key in {"direct_or_nearby_entity_claim_count", "attributable_entity_claim_count"}:
                try:
                    attributable_claim_counts.append(int(value))
                except Exception:
                    pass

    return {
        "tool_names": sorted(set(tool_names)),
        "evidence_levels": evidence_levels,
        "max_evidence_level": max(evidence_levels) if evidence_levels else 0,
        "min_sample_size_observed": min(sample_sizes) if sample_sizes else None,
        "sample_sizes": sample_sizes[:20],
        "min_p_value": min(p_values) if p_values else None,
        "confidence_values": sorted(set(confidence_values)),
        "causal_strengths": sorted(set(causal_strengths)),
        "warnings": warnings,
        "safe_interpretations": safe_interpretations,
        "statuses": sorted(set(str(x) for x in statuses if x)),
        "sample_health_records": sample_health_records[:10],
        "no_data_detected": any(no_data_flags) or any(str(x).lower() in {"no_data", "empty", "no_results_found"} for x in statuses),
        "low_sample_detected": any(low_sample_flags),
        "attributable_claim_counts": attributable_claim_counts[:20],
        "min_attributable_claim_count_observed": min(attributable_claim_counts) if attributable_claim_counts else None,
    }


def _contains_strong_causal_language(text: str) -> List[str]:
    terms = ["导致", "证明", "引发", "造成", "归因于", "根本原因", "必然", "直接造成"]
    hits = []
    for term in terms:
        if term in text:
            hits.append(term)
    return sorted(set(hits))


def _final_causal_strength(max_level: int, risk: str) -> str:
    if max_level >= 4:
        return "strong_but_still_observational" if risk != "low" else "strong_descriptive_support"
    if max_level == 3:
        return "moderate_association_with_controls"
    if max_level == 2:
        return "weak_temporal_or_baseline_association"
    if max_level == 1:
        return "descriptive_or_correlational_only"
    return "none"




def _infer_final_evidence_status(
    *,
    parsed_count: int,
    max_level: int,
    min_sample: Optional[int],
    min_sample_size: int,
    stats: Dict[str, Any],
) -> Tuple[str, bool, str]:
    """Return final_evidence_status, should_refuse_strong_answer, disclaimer."""
    no_data_detected = bool(stats.get("no_data_detected"))
    low_sample_detected = bool(stats.get("low_sample_detected"))
    min_attr = stats.get("min_attributable_claim_count_observed")

    if parsed_count <= 0:
        return (
            "no_parseable_evidence",
            True,
            "未解析到有效工具证据包，不能生成强结论。",
        )
    if no_data_detected or min_sample == 0:
        return (
            "no_data",
            True,
            "当前检索条件下没有足够评论样本，必须明确告知数据不足，不能编造风评结论。",
        )
    if min_sample is not None and min_sample < min_sample_size:
        return (
            "insufficient_sample",
            True,
            f"部分关键样本量低于 {min_sample_size}，只能描述个例线索，不能输出总体结论。",
        )
    if min_attr is not None and int(min_attr) < min_sample_size:
        return (
            "weak_entity_attribution",
            False,
            (
                f"可归因到目标实体的 direct/nearby 评论数低于 {min_sample_size}；"
                "可以做定性总结，但不得写成严格总体占比或强因果。"
            ),
        )
    if low_sample_detected:
        return (
            "weak_but_usable",
            False,
            "部分工具报告低样本警告，最终回答需要保守表达。",
        )
    if max_level <= 0:
        return (
            "no_usable_evidence",
            True,
            "证据等级为 0，不能生成实体风评或关系结论。",
        )
    return (
        "sufficient",
        False,
        "证据达到最低可用标准；仍需遵守样本范围、实体归因和因果边界。",
    )

def run_evidence_judge(params: EvidenceJudgeInputSchema) -> Dict[str, Any]:
    parsed_objects: List[Any] = []
    parse_warnings: List[str] = []
    raw_text_joined = "\n\n".join(params.evidence_texts)

    parse_debug: List[Dict[str, Any]] = []

    for idx, text in enumerate(params.evidence_texts):
        debug_item = _debug_json_parse_probe(text)
        extracted = _extract_json_candidates(text)

        debug_item.update({
            "index": idx + 1,
            "extracted_count": len(extracted),
        })
        parse_debug.append(debug_item)

        if extracted:
            parsed_objects.extend(extracted)
        else:
            parse_warnings.append(
                f"第 {idx + 1} 段工具输出未能解析出 JSON；已按纯文本风险扫描处理。"
            )

    stats = _collect_numbers(parsed_objects)
    max_level = int(stats["max_evidence_level"])
    min_sample = stats["min_sample_size_observed"]
    causal_strength = _final_causal_strength(max_level, params.causal_risk_level)

    # Runtime fix: these values are consumed below when building guardrails and
    # the final result payload. The previous metrics patch added the helper but
    # forgot to call it before using should_refuse_strong_answer /
    # final_evidence_status / required_disclaimer, causing EvidenceJudge to crash
    # with NameError at runtime.
    final_evidence_status, should_refuse_strong_answer, required_disclaimer = _infer_final_evidence_status(
        parsed_count=len(parsed_objects),
        max_level=max_level,
        min_sample=min_sample,
        min_sample_size=params.min_sample_size,
        stats=stats,
    )

    causal_term_hits = _contains_strong_causal_language(raw_text_joined)
    causal_warnings: List[str] = []
    rejected_claims: List[str] = []
    weak_claims: List[str] = []
    approved_claims: List[str] = []

    if causal_term_hits and max_level < params.allow_causal_language_threshold:
        causal_warnings.append(
            f"检测到强因果词 {causal_term_hits}，但最高 evidence_level={max_level}，最终回答必须改成相关/可能/同时出现。"
        )
        rejected_claims.append("所有未达到 evidence_level>=3 的强因果表述。")

    if min_sample is not None and min_sample < params.min_sample_size:
        causal_warnings.append(f"部分窗口或切片样本量低于 {params.min_sample_size}，对应结论需要降权。")

    if should_refuse_strong_answer:
        rejected_claims.append("数据不足场景下的总体风评、严格占比、强因果或玩家共识结论。")
        causal_warnings.append(required_disclaimer)
    elif final_evidence_status in {"weak_entity_attribution", "weak_but_usable"}:
        weak_claims.append(required_disclaimer)

    # 提取可安全转述的解释句。
    for s in stats["safe_interpretations"][:12]:
        if any(term in s for term in ["不能", "不等同", "只提供", "不支持", "共现不是", "不能单独证明"]):
            weak_claims.append(s)
        else:
            approved_claims.append(s)

    if not approved_claims and max_level >= 1:
        approved_claims.append("可以转述工具返回的描述性统计、相关性、共现或时间窗口变化。")
    if max_level < 3:
        weak_claims.append("不能把评论共现、相关系数、公告前后变化直接写成因果结论。")

    synthesis_guardrails = [
        "每个主要结论都要对应至少一个工具证据包。",
        "区分：描述性统计、相关性、时间顺序、因果假设。",
        "样本量低或 evidence_level<=1 的结论只能用弱表述。",
        "如果 final_evidence_status 为 no_data/insufficient_sample/no_parseable_evidence，最终回答必须明确拒绝强结论并说明数据不足。",
    ]
    if params.causal_risk_level == "high":
        synthesis_guardrails.extend([
            "必须输出替代解释和混杂因素。",
            "除非 evidence_level>=3，否则不得使用‘导致/证明/引发/造成’。",
            "公告前后变化必须对照整体基线。",
        ])

    result = {
        "tool_name": "tool_evidence_judge",
        "original_question": params.original_question,
        "causal_risk_level": params.causal_risk_level,
        "parsed_evidence_package_count": len(parsed_objects),
        "parse_debug": parse_debug,
        "tool_names_detected": stats["tool_names"],
        "max_evidence_level": max_level,
        "final_causal_strength": causal_strength,
        "final_evidence_status": final_evidence_status,
        "should_refuse_strong_answer": should_refuse_strong_answer,
        "no_data_detected": bool(stats.get("no_data_detected")),
        "low_sample_detected": bool(stats.get("low_sample_detected")),
        "required_user_facing_disclaimer": required_disclaimer,
        "approved_claims": approved_claims,
        "weak_claims": list(dict.fromkeys(weak_claims)),
        "rejected_claims": rejected_claims,
        "causal_warnings": causal_warnings,
        "general_warnings": list(dict.fromkeys(stats["warnings"] + parse_warnings))[:30],
        "raw_evidence_summary": {
            "evidence_levels": stats["evidence_levels"],
            "sample_sizes_observed": stats["sample_sizes"],
            "min_sample_size_observed": min_sample,
            "statuses_detected": stats.get("statuses", []),
            "sample_health_records": stats.get("sample_health_records", []),
            "attributable_claim_counts": stats.get("attributable_claim_counts", []),
            "min_attributable_claim_count_observed": stats.get("min_attributable_claim_count_observed"),
            "min_p_value": stats["min_p_value"],
            "confidence_values": stats["confidence_values"],
            "causal_strengths_detected": stats["causal_strengths"],
        },
        "synthesis_guardrails": synthesis_guardrails,
        "overall_recommendation": (
            "必须拒绝强结论并说明数据不足。"
            if should_refuse_strong_answer
            else (
                "可以生成最终回答，但必须保守表达因果。"
                if params.causal_risk_level in {"medium", "high"} and max_level < params.allow_causal_language_threshold
                else "可以按证据包强度生成最终回答。"
            )
        ),
    }
    return result
