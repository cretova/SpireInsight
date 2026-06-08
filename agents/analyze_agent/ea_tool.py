"""
EA tool for AnalyzeAgent, integrated with search_agent.search_kb.

EA = Entity-Announcement temporal association evidence.
It retrieves announcement candidates from search_kb, builds before/after review
windows, and returns cautious temporal evidence. It never claims causality by
itself.

Important boundary
------------------
- search_kb owns Dify knowledge-base retrieval, English keyword lookup, and
  announcement-date parsing from file names.
- EA owns comment-window retrieval and before/after metric computation.
- baseline_trend owns global baseline comparison.
- evidence_judge owns final causal-language guardrails.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd
from pydantic import BaseModel, Field


class EAInputSchema(BaseModel):
    """维度 EA - 版本公告时序关联控制卡。与 AnalyzeAgent.tool_execute_ea 对齐。"""

    target_entities: List[str] = Field(default_factory=list, description="目标中文实体名称列表。")
    window_days: int = Field(default=7, description="公告前后窗口天数。")
    top_k_announcements: int = Field(default=10, description="公告知识库检索数量。")
    max_nodes: int = Field(default=5, description="最多分析多少个公告时间点。")
    include_baseline: bool = Field(default=True, description="是否附带整体基线提示；完整基线建议由 tool_baseline_trend 完成。")
    min_samples_per_window: int = Field(default=10, description="单窗口最低样本量警戒线。")
    top_review_examples: int = Field(default=3, description="每个窗口保留多少条高赞样例。")


def _top_window_review_evidence(
    df_target: pd.DataFrame,
    entity_zhs: str,
    top_n: int = 3,
) -> List[Dict[str, Any]]:
    if df_target is None or df_target.empty:
        return []

    df = df_target.copy()

    if "votes_up" in df.columns:
        df["votes_up"] = pd.to_numeric(df["votes_up"], errors="coerce").fillna(0)
        df = df.sort_values(by="votes_up", ascending=False)

    text_col = "original_text" if "original_text" in df.columns else df.columns[0]

    evidence = []

    for _, row in df.head(top_n).iterrows():
        text = str(row.get(text_col, "") or "")

        evidence.append({
            "review_id": row.get("id", None),
            "votes_up": int(row.get("votes_up", 0) or 0),
            "review_recommendation": (
                "positive_game_review"
                if bool(row.get("is_positive", False))
                else "negative_game_review"
            ),
            "matched_entity": entity_zhs,
            "entity_local_context": _extract_local_context_for_terms(text, [entity_zhs]),
            "entity_claim_relation": "temporal_window_entity_context_not_causal",
            "safe_interpretation": (
                "该评论位于公告前/后窗口，并提到目标实体；"
                "只能作为时序关联证据，不能单独证明公告导致评论变化。"
            ),
            "raw_text_excerpt": text[:320],
        })

    return evidence


def _extract_local_context_for_terms(text: str, terms: List[str], window: int = 32) -> str:
    """Extract a short local text snippet around the first matched term."""
    if not text or not terms:
        return ""
    normalized = str(text)
    lower_text = normalized.lower()
    for term in terms:
        if not term:
            continue
        term_text = str(term)
        idx = lower_text.find(term_text.lower())
        if idx >= 0:
            start = max(0, idx - window)
            end = min(len(normalized), idx + len(term_text) + window)
            prefix = "..." if start > 0 else ""
            suffix = "..." if end < len(normalized) else ""
            return f"{prefix}{normalized[start:end].strip()}{suffix}"
    return normalized[: window * 2].strip()


def _safe_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, default=str)


def _safe_dt_from_date_text(value: Any) -> Optional[datetime]:
    """Parse YYYY-MM-DD-like text into a naive datetime at 00:00."""
    if value is None:
        return None
    text = str(value)
    match = re.search(r"(20\d{2}[-_/\.](?:0[1-9]|1[0-2])[-_/\.](?:0[1-9]|[12]\d|3[01]))", text)
    if not match:
        return None
    normalized = match.group(1).replace("/", "-").replace("_", "-").replace(".", "-")
    try:
        return datetime.strptime(normalized, "%Y-%m-%d")
    except ValueError:
        return None


def _import_search_kb_functions() -> Tuple[Optional[Callable[..., Dict[str, Any]]], Optional[Callable[..., List[Dict[str, Any]]]], Optional[Callable[..., Any]], List[str]]:
    """
    Import search_kb from the project. Preferred API:
        search_agent.search_kb.search_announcements_for_entity(...)

    Fallback API, for your older search_kb.py:
        search_agent.search_kb.search_segments(...)

    This keeps EA import-safe in tests even when the search_agent package is not
    mounted in the current PYTHONPATH.
    """
    warnings: List[str] = []
    module = None
    import_errors: List[str] = []

    for module_name in ("search_agent.search_kb", "search_kb"):
        try:
            module = __import__(module_name, fromlist=["dummy"])
            break
        except Exception as exc:  # pragma: no cover - environment dependent
            import_errors.append(f"{module_name}: {exc}")

    if module is None:
        warnings.append("无法导入 search_kb；请确认 search_agent/search_kb.py 在 PYTHONPATH 中。" + " | ".join(import_errors))
        return None, None, None, warnings

    search_announcements_for_entity = getattr(module, "search_announcements_for_entity", None)
    search_segments = getattr(module, "search_segments", None)
    parse_announcement_date = getattr(module, "parse_announcement_date", None)

    if search_announcements_for_entity is None and search_segments is None:
        warnings.append("已导入 search_kb，但未找到 search_announcements_for_entity 或 search_segments。")

    return search_announcements_for_entity, search_segments, parse_announcement_date, warnings


def _entity_eng_from_neo4j(neo4j_driver: Any, entity_zhs: str) -> Tuple[str, Dict[str, Any]]:
    """
    Only used by legacy search_kb.search_segments fallback.
    Preferred path delegates this conversion to search_kb.search_announcements_for_entity.
    """
    if neo4j_driver is None or not hasattr(neo4j_driver, "query_node_description"):
        return entity_zhs, {"status": "degraded", "msg": "未注入 Neo4j driver；英文关键词回退为原实体名。"}
    try:
        node_info = neo4j_driver.query_node_description(entity_zhs)
        if isinstance(node_info, dict) and str(node_info.get("status", "")).lower() in {"success", "ok", "found"}:
            props = node_info.get("properties") if isinstance(node_info.get("properties"), dict) else {}
            name_eng = node_info.get("name_eng") or props.get("name_eng") or props.get("name_en") or props.get("english_name")
            return name_eng or entity_zhs, node_info
        return entity_zhs, node_info if isinstance(node_info, dict) else {"status": "unknown", "raw": node_info}
    except Exception as exc:
        return entity_zhs, {"status": "error", "error": str(exc)}


def _normalize_search_kb_result(
    entity_zhs: str,
    neo4j_driver: Any,
    top_k: int,
    max_docs: int,
) -> Dict[str, Any]:
    """
    Convert search_kb output into a stable EA announcement format.

    Preferred search_kb_aligned output:
        {
          entity_zhs, keyword, name_eng, announcements:[
            {source, date, max_score, segments, full_text}
          ], warnings
        }

    Legacy search_kb output:
        search_segments(keyword) -> [{content, source, score}, ...]
    """
    search_announcements_for_entity, search_segments, parse_announcement_date, import_warnings = _import_search_kb_functions()
    warnings = list(import_warnings)

    if search_announcements_for_entity is not None:
        try:
            kb_result = search_announcements_for_entity(
                entity_zhs,
                neo4j_driver=neo4j_driver,
                top_k=top_k,
                max_docs=max_docs,
            )
            if not isinstance(kb_result, dict):
                return {
                    "entity_zhs": entity_zhs,
                    "keyword": entity_zhs,
                    "name_eng": None,
                    "announcements": [],
                    "warnings": warnings + ["search_announcements_for_entity 返回非 dict，已丢弃。"],
                    "raw": kb_result,
                }
            kb_result.setdefault("warnings", [])
            kb_result["warnings"] = warnings + list(kb_result.get("warnings", []))
            return kb_result
        except Exception as exc:
            warnings.append(f"search_kb.search_announcements_for_entity 调用失败，尝试 fallback search_segments：{exc}")

    if search_segments is None:
        return {
            "entity_zhs": entity_zhs,
            "keyword": entity_zhs,
            "name_eng": None,
            "announcements": [],
            "warnings": warnings + ["search_kb 不可用，无法检索公告。"],
        }

    # Legacy fallback: translate with Neo4j here, then call old search_segments.
    keyword, node_info = _entity_eng_from_neo4j(neo4j_driver, entity_zhs)
    try:
        records = search_segments(keyword, top_k=top_k)
    except Exception as exc:
        return {
            "entity_zhs": entity_zhs,
            "keyword": keyword,
            "name_eng": keyword if keyword != entity_zhs else None,
            "announcements": [],
            "warnings": warnings + [f"search_kb.search_segments 调用失败：{exc}"],
            "node_info": node_info,
        }

    # Old search_kb returns [{content, source, score}]. Collapse by source.
    buckets: Dict[str, Dict[str, Any]] = {}
    for rec in records or []:
        source = rec.get("source") or "unknown_document"
        content = str(rec.get("content") or "").strip()
        score = float(rec.get("score") or 0.0)
        if not content:
            continue
        if source not in buckets:
            if callable(parse_announcement_date):
                date_text = parse_announcement_date(source)
            else:
                parsed = _safe_dt_from_date_text(source)
                date_text = parsed.strftime("%Y-%m-%d") if parsed else None
            buckets[source] = {
                "source": source,
                "date": date_text,
                "max_score": score,
                "segments": [],
                "full_text": "",
            }
        buckets[source]["max_score"] = max(float(buckets[source].get("max_score") or 0.0), score)
        buckets[source]["segments"].append({"content": content, "score": score, "segment_id": rec.get("segment_id")})

    announcements = []
    for item in buckets.values():
        seen = set()
        chunks = []
        item["segments"] = sorted(item["segments"], key=lambda x: float(x.get("score") or 0.0), reverse=True)
        for seg in item["segments"]:
            content = str(seg.get("content") or "").strip()
            if content and content not in seen:
                seen.add(content)
                chunks.append(content)
        item["full_text"] = "\n".join(chunks)
        announcements.append(item)

    announcements.sort(key=lambda x: (x.get("date") or "0000-00-00", float(x.get("max_score") or 0.0)), reverse=True)
    return {
        "entity_zhs": entity_zhs,
        "keyword": keyword,
        "name_eng": keyword if keyword != entity_zhs else None,
        "keyword_source": "neo4j_name_eng" if keyword != entity_zhs else "fallback_original",
        "announcements": announcements[:max_docs],
        "records": records or [],
        "warnings": warnings,
        "node_info": node_info,
    }


def _announcement_to_ea_node(item: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize one search_kb announcement into the EA internal node shape."""
    source_name = item.get("source") or item.get("source_name") or item.get("title") or "unknown_announcement"
    date_text = item.get("date") or item.get("announcement_date") or item.get("published_at")
    ann_time = _safe_dt_from_date_text(date_text) or _safe_dt_from_date_text(source_name)
    full_text = item.get("full_text") or item.get("announcement_text") or item.get("content") or ""
    if not full_text and isinstance(item.get("segments"), list):
        chunks = []
        for seg in item["segments"]:
            if isinstance(seg, dict):
                chunks.append(str(seg.get("content") or "").strip())
            else:
                chunks.append(str(seg).strip())
        full_text = "\n".join([x for x in chunks if x])
    return {
        "source": "search_kb",
        "source_name": source_name,
        "announcement_time": ann_time,
        "announcement_date": ann_time.strftime("%Y-%m-%d") if ann_time else None,
        "announcement_text": str(full_text or ""),
        "score": item.get("max_score") or item.get("score"),
        "segments": item.get("segments", []),
        "raw": item,
    }


def _dedupe_and_sort_announcements(items: List[Dict[str, Any]], max_nodes: int) -> List[Dict[str, Any]]:
    seen = set()
    output = []
    for item in items:
        key = (item.get("source_name"), str(item.get("announcement_text", ""))[:100])
        if key in seen:
            continue
        seen.add(key)
        if item.get("announcement_time") is None:
            item["date_warning"] = "未能从公告文件名/字段解析 YYYY-MM-DD，跳过前后窗口计算。"
        output.append(item)
    # Prefer dated nodes. For same date, keep higher score first when available.
    output.sort(
        key=lambda x: (
            x.get("announcement_time") or datetime.min,
            float(x.get("score") or 0.0),
        ),
        reverse=True,
    )
    return output[: max(1, int(max_nodes or 1))]


def _search_reviews_for_window(search_agent_instance: Any, entity: str, start_dt: datetime, end_dt: datetime) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Fetch entity-related Steam reviews for a time window via injected search_agent_instance."""
    start_ts = int(start_dt.timestamp())
    end_ts = int(end_dt.timestamp())
    request = f"针对实体【{entity}】拉取 Steam 评论样本；用于公告前后窗口分析。"
    overrides = {
        "keyword_terms": [entity],
        "search_mode": "keyword",
        "vector_search_text": None,
        "vector_distance_threshold": None,

        "start_timestamp": start_ts,
        "end_timestamp": end_ts,
        "start_date": None,
        "end_date": None,
        "start_time_days_ago": None,

        "limit": 99999,
        "return_fields": [
            "id",
            "original_text",
            "enhanced_text",
            "is_positive",
            "votes_up",
            "created_time",
            "date_formatted",
            "weighted_score",
        ],
        "ranking_mode": "single_criterion",
        "sort_criteria": ["latest_time"],
    }
    try:
        try:
            df = search_agent_instance.run(request, schema_overrides=overrides)
            meta_warning = None
        except TypeError:
            df = search_agent_instance.run(
                f"{request} 时间戳区间 {start_ts} 到 {end_ts}，limit=99999，返回 original_text/is_positive/votes_up/created_time。"
            )
            meta_warning = "当前 search_agent 不支持 schema_overrides，时间过滤可能退化为自然语言解析。"
        if not isinstance(df, pd.DataFrame):
            return pd.DataFrame(), {"search_status": "invalid_return", "system_warning": "search_agent.run 未返回 DataFrame。"}
        if "created_time" in df.columns:
            df = df[(pd.to_numeric(df["created_time"], errors="coerce") >= start_ts) & (pd.to_numeric(df["created_time"], errors="coerce") < end_ts)]
        meta = {
            "search_status": df.attrs.get("search_status"),
            "system_warning": meta_warning or df.attrs.get("system_warning"),
            "data_count": int(len(df)),
            "time_filter": {"start_timestamp": start_ts, "end_timestamp": end_ts},
        }
        return df, meta
    except Exception as exc:
        return pd.DataFrame(), {"search_status": "error", "system_warning": str(exc), "data_count": 0}


def _window_metrics(df: pd.DataFrame, top_n: int) -> Dict[str, Any]:
    if df is None or df.empty:
        return {
            "sample_size": 0,
            "positive_count": 0,
            "negative_count": 0,
            "positive_rate": None,
            "top_helpful_reviews": [],
        }

    work = df.copy()
    total = int(len(work))
    if "is_positive" in work.columns:
        pos_count = int(work["is_positive"].fillna(False).astype(bool).sum())
    else:
        pos_count = 0
    neg_count = total - pos_count
    text_col = "original_text" if "original_text" in work.columns else work.columns[0]
    ranked = work.copy()
    if "votes_up" in ranked.columns:
        ranked["votes_up"] = pd.to_numeric(ranked["votes_up"], errors="coerce").fillna(0)
        ranked = ranked.sort_values(by="votes_up", ascending=False)

    examples = []
    for _, row in ranked.head(max(0, int(top_n or 0))).iterrows():
        examples.append(
            {
                "text": str(row.get(text_col, ""))[:280],
                "votes_up": int(row.get("votes_up", 0) or 0),
                "is_positive": bool(row.get("is_positive", False)),
                "date_formatted": str(row.get("date_formatted", "")),
            }
        )

    return {
        "sample_size": total,
        "positive_count": pos_count,
        "negative_count": int(neg_count),
        "positive_rate": round(pos_count / total, 4) if total else None,
        "legacy_top_helpful_reviews": examples
    }


def _safe_llm_summary(llm_instance: Any, entity: str, evidence: Dict[str, Any]) -> str:
    if llm_instance is None:
        return "未启用 LLM 汇总。"
    prompt = (
        "你是游戏舆情证据审查员。请用不超过 120 字总结公告前后窗口的时序关联。\n"
        "必须谨慎：只能说‘前后变化/时序相关/可能有关’，不能说‘导致/证明/引爆’。\n"
        "如果样本量不足，必须明确说样本不足。\n\n"
        f"实体: {entity}\n证据: {_safe_json(evidence)}"
    )
    try:
        response = llm_instance.invoke(prompt)
        return getattr(response, "content", str(response)).strip()
    except Exception as exc:
        return f"LLM 汇总失败：{exc}"


def run_ea_workflow(
    search_agent_instance: Any,
    dataframe_cache: Dict[str, Any],
    params: EAInputSchema,
    llm_instance: Any,
    neo4j_driver: Any = None,
) -> str:
    """Run EA by using search_kb as the sole announcement retrieval layer."""
    final_entities: List[Dict[str, Any]] = []
    global_warnings: List[str] = []

    for entity_zhs in params.target_entities:
        kb_result = _normalize_search_kb_result(
            entity_zhs=entity_zhs,
            neo4j_driver=neo4j_driver,
            top_k=params.top_k_announcements,
            max_docs=params.max_nodes,
        )
        announcements = [_announcement_to_ea_node(item) for item in kb_result.get("announcements", []) or []]
        announcements = _dedupe_and_sort_announcements(announcements, params.max_nodes)

        entity_warnings: List[str] = list(kb_result.get("warnings", []) or [])
        if not announcements:
            entity_warnings.append("search_kb 未返回可用公告候选。")
            final_entities.append(
                {
                    "entity": entity_zhs,
                    "entity_eng": kb_result.get("name_eng") or kb_result.get("keyword"),
                    "keyword": kb_result.get("keyword"),
                    "keyword_source": kb_result.get("keyword_source"),
                    "status": "no_announcements",
                    "search_kb_summary": {
                        "record_count": len(kb_result.get("records", []) or []),
                        "announcement_count": 0,
                    },
                    "warnings": entity_warnings,
                    "evidence_level": 1,
                    "safe_interpretation": "未找到公告候选，不能做公告前后舆情窗口分析。",
                }
            )
            global_warnings.extend(entity_warnings)
            continue

        event_results: List[Dict[str, Any]] = []
        for ann in announcements:
            ann_time = ann.get("announcement_time")
            if ann_time is None:
                event_results.append({**ann, "status": "skipped_no_date"})
                continue

            days = max(1, int(params.window_days or 1))
            start_before = ann_time - timedelta(days=days)
            end_before = ann_time
            start_after = ann_time
            end_after = ann_time + timedelta(days=days)

            df_before, before_meta = _search_reviews_for_window(search_agent_instance, entity_zhs, start_before, end_before)
            df_after, after_meta = _search_reviews_for_window(search_agent_instance, entity_zhs, start_after, end_after)
            before_metrics = _window_metrics(df_before, params.top_review_examples)
            after_metrics = _window_metrics(df_after, params.top_review_examples)
            before_supporting_evidence = _top_window_review_evidence(
                df_before,
                entity_zhs,
                top_n=params.top_review_examples,
            )

            after_supporting_evidence = _top_window_review_evidence(
                df_after,
                entity_zhs,
                top_n=params.top_review_examples,
            )
            before_rate = before_metrics["positive_rate"]
            after_rate = after_metrics["positive_rate"]
            delta_rate = None if before_rate is None or after_rate is None else round(after_rate - before_rate, 4)
            delta_volume = int(after_metrics["sample_size"] - before_metrics["sample_size"])
            sample_warning = None
            if before_metrics["sample_size"] < params.min_samples_per_window or after_metrics["sample_size"] < params.min_samples_per_window:
                sample_warning = "前/后窗口样本量低于阈值，结论只能弱表达。"

            event_payload = {
                "status": "success",
                "announcement_source": ann.get("source"),
                "source_name": ann.get("source_name"),
                "announcement_date": ann_time.strftime("%Y-%m-%d"),
                "announcement_score": ann.get("score"),
                "announcement_text": str(ann.get("announcement_text", ""))[:1200],
                "window_days": days,
                "before_window": {
                    "start": start_before.strftime("%Y-%m-%d"),
                    "end": end_before.strftime("%Y-%m-%d"),
                    "search_meta": before_meta,
                    **before_metrics,
                    "supporting_review_evidence": before_supporting_evidence,
                },
                "after_window": {
                    "start": start_after.strftime("%Y-%m-%d"),
                    "end": end_after.strftime("%Y-%m-%d"),
                    "search_meta": after_meta,
                    **after_metrics,
                    "supporting_review_evidence": after_supporting_evidence,
                },
                "delta_volume": delta_volume,
                "delta_positive_rate": delta_rate,
                "sample_warning": sample_warning,
                "safe_interpretation": "该节点只提供公告前后窗口的时序关联证据，不能单独证明公告造成舆情变化。",
            }
            event_results.append(event_payload)

        usable_events = [x for x in event_results if x.get("status") == "success"]
        entity_payload = {
            "entity": entity_zhs,
            "entity_eng": kb_result.get("name_eng") or kb_result.get("keyword"),
            "keyword": kb_result.get("keyword"),
            "keyword_source": kb_result.get("keyword_source"),
            "status": "success" if usable_events else "no_usable_window",
            "search_kb_summary": {
                "record_count": len(kb_result.get("records", []) or []),
                "announcement_count": len(kb_result.get("announcements", []) or []),
                "used_announcement_count": len(usable_events),
            },
            "announcement_candidates": announcements,
            "event_window_results": event_results,
            "baseline_note": "整体基线对照应由 tool_baseline_trend 生成；EA 这里只返回实体公告前后窗口。" if params.include_baseline else None,
            "warnings": entity_warnings,
            "evidence_level": 3 if usable_events else 1,
            "llm_safe_summary": _safe_llm_summary(llm_instance, entity_zhs, {"events": usable_events}) if usable_events else "无可用窗口，不生成摘要。",
        }
        final_entities.append(entity_payload)
        global_warnings.extend(entity_warnings)

    payload = {
        "tool_name": "tool_execute_ea",
        "status": "success" if any(x.get("status") == "success" for x in final_entities) else "partial_or_no_evidence",
        "target_entities": params.target_entities,
        "window_days": params.window_days,
        "entities": final_entities,
        "warnings": global_warnings,
        "evidence_level": max([x.get("evidence_level", 0) for x in final_entities], default=0),
        "safe_interpretation": "EA 只能提供版本/公告前后时序关联证据；强因果必须交给 baseline_trend + evidence_judge。",
    }
    dataframe_cache["ea_last_result"] = payload
    return _safe_json(payload)
