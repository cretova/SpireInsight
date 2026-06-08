import json
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from pydantic import BaseModel, Field
from typing import Any, Dict, List, Literal, Optional, Tuple
import pandas as pd


class BaselineTrendInputSchema(BaseModel):
    """
    整体基线趋势对照控制卡。

    用于判断某个实体/窗口的风评变化是否只是整体舆情变化的一部分。
    """
    target_entities: List[str] = Field(default_factory=list, description="可选目标实体；为空时只计算整体基线。")
    mode: Literal["single_window", "before_after", "auto_recent_vs_previous"] = Field(
        default="single_window",
        description="single_window 单窗口；before_after 两窗口对照；auto_recent_vs_previous 最近N天 vs 前N天。",
    )
    baseline_search_query: str = Field(default="Steam评论全局样本", description="全局基线检索说明。")
    entity_search_query_template: str = Field(default="提到实体【{entity}】的 Steam 评论样本", description="实体样本检索说明模板。")

    # 单窗口 / 绝对时间
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    start_timestamp: Optional[int] = None
    end_timestamp: Optional[int] = None
    start_time_days_ago: Optional[int] = None

    # before/after 显式窗口
    before_start_date: Optional[str] = None
    before_end_date: Optional[str] = None
    after_start_date: Optional[str] = None
    after_end_date: Optional[str] = None
    before_start_timestamp: Optional[int] = None
    before_end_timestamp: Optional[int] = None
    after_start_timestamp: Optional[int] = None
    after_end_timestamp: Optional[int] = None

    # reference + window 自动生成 before/after
    reference_date: Optional[str] = None
    reference_timestamp: Optional[int] = None
    window_days: int = Field(default=7, description="reference_date/reference_timestamp 前后各取多少天。")

    time_zone: str = "Asia/Shanghai"
    limit: int = Field(default=99999, description="每个窗口最多返回多少条样本。")
    min_samples_per_window: int = Field(default=30, description="低于该样本量时标记低可信。")
    include_examples: bool = Field(default=False, description="是否附带高赞样例评论。")
    top_review_examples: int = Field(default=3, description="每个窗口返回几条高赞样例。")


def _zone(time_zone: str) -> ZoneInfo:
    try:
        return ZoneInfo(time_zone or "Asia/Shanghai")
    except Exception:
        return ZoneInfo("UTC")


def _parse_ts(value: Optional[str], *, is_end: bool, time_zone: str) -> Optional[int]:
    if value is None:
        return None
    value = str(value).strip()
    if not value:
        return None
    if value.isdigit():
        return int(value)
    normalized = value.replace("/", "-").replace(".", "-")
    formats = ["%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M"]
    parsed = None
    matched = None
    for fmt in formats:
        try:
            parsed = datetime.strptime(normalized, fmt)
            matched = fmt
            break
        except ValueError:
            continue
    if parsed is None:
        raise ValueError(f"无法解析日期: {value}")
    z = _zone(time_zone)
    if matched == "%Y-%m-%d":
        parsed = datetime(parsed.year, parsed.month, parsed.day, tzinfo=z)
        if is_end:
            parsed += timedelta(days=1)
    else:
        parsed = parsed.replace(tzinfo=z)
    return int(parsed.timestamp())


def _ts_to_label(ts: Optional[int], time_zone: str) -> Optional[str]:
    if ts is None:
        return None
    return datetime.fromtimestamp(int(ts), _zone(time_zone)).strftime("%Y-%m-%d %H:%M:%S %Z")


def _make_overrides(params: BaselineTrendInputSchema, start_ts: Optional[int], end_ts: Optional[int], vector_text: Optional[str]) -> Dict[str, Any]:
    return {
        "vector_search_text": vector_text,
        "start_timestamp": start_ts,
        "end_timestamp": end_ts,
        "start_date": None,
        "end_date": None,
        "start_time_days_ago": None,
        "time_zone": params.time_zone,
        "return_fields": ["id", "original_text", "playtime_forever", "votes_up", "is_positive", "date_formatted", "created_time", "weighted_score"],
        "limit": params.limit,
        "ranking_mode": "single_criterion",
        "sort_criteria": ["latest_time"],
    }


def _window_metrics(df: pd.DataFrame, params: BaselineTrendInputSchema) -> Dict[str, Any]:
    if df is None or df.empty:
        return {
            "sample_size": 0,
            "positive_count": 0,
            "negative_count": 0,
            "positive_rate": None,
            "negative_rate": None,
            "avg_playtime_minutes": None,
            "median_playtime_minutes": None,
            "avg_votes_up": None,
            "median_votes_up": None,
            "data_status": "empty",
        }
    work = df.copy()
    if "is_positive" not in work.columns:
        work["is_positive"] = False
    pos_count = int(work["is_positive"].fillna(False).astype(bool).sum())
    total = int(len(work))
    neg_count = total - pos_count
    result = {
        "sample_size": total,
        "positive_count": pos_count,
        "negative_count": neg_count,
        "positive_rate": round(pos_count / total, 4) if total else None,
        "negative_rate": round(neg_count / total, 4) if total else None,
        "avg_playtime_minutes": round(float(pd.to_numeric(work.get("playtime_forever"), errors="coerce").mean()), 2) if "playtime_forever" in work.columns else None,
        "median_playtime_minutes": round(float(pd.to_numeric(work.get("playtime_forever"), errors="coerce").median()), 2) if "playtime_forever" in work.columns else None,
        "avg_votes_up": round(float(pd.to_numeric(work.get("votes_up"), errors="coerce").mean()), 2) if "votes_up" in work.columns else None,
        "median_votes_up": round(float(pd.to_numeric(work.get("votes_up"), errors="coerce").median()), 2) if "votes_up" in work.columns else None,
        "data_status": "ok" if total >= params.min_samples_per_window else "low_sample",
    }
    if params.include_examples and "original_text" in work.columns:
        examples_df = work.copy()
        if "votes_up" in examples_df.columns:
            examples_df = examples_df.sort_values("votes_up", ascending=False)
        examples = []
        for _, row in examples_df.head(params.top_review_examples).iterrows():
            examples.append({
                "text": str(row.get("original_text", ""))[:280],
                "votes_up": int(row.get("votes_up", 0) or 0),
                "is_positive": bool(row.get("is_positive", False)),
                "date_formatted": str(row.get("date_formatted", "")),
            })
        result["top_review_examples"] = examples
    return result


def _fetch_reviews(search_agent_instance: Any, request_text: str, overrides: Dict[str, Any]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    try:
        df = search_agent_instance.run(request_text, schema_overrides=overrides)
        return df, {
            "search_status": df.attrs.get("search_status"),
            "system_warning": df.attrs.get("system_warning"),
            "data_count": df.attrs.get("data_count"),
            "time_filter": df.attrs.get("time_filter"),
        }
    except TypeError:
        # 兼容旧版 search_agent.run 无 schema_overrides 的情况：退化为自然语言请求。
        df = search_agent_instance.run(request_text)
        return df, {
            "search_status": df.attrs.get("search_status"),
            "system_warning": "当前 search_agent 不支持 schema_overrides，时间过滤可能退化为自然语言解析。",
            "data_count": df.attrs.get("data_count"),
            "time_filter": df.attrs.get("time_filter", {}),
        }


def _resolve_windows(params: BaselineTrendInputSchema) -> List[Dict[str, Any]]:
    now_ts = int(datetime.now(_zone(params.time_zone)).timestamp())

    if params.mode == "before_after":
        before_start = params.before_start_timestamp or _parse_ts(params.before_start_date, is_end=False, time_zone=params.time_zone)
        before_end = params.before_end_timestamp or _parse_ts(params.before_end_date, is_end=True, time_zone=params.time_zone)
        after_start = params.after_start_timestamp or _parse_ts(params.after_start_date, is_end=False, time_zone=params.time_zone)
        after_end = params.after_end_timestamp or _parse_ts(params.after_end_date, is_end=True, time_zone=params.time_zone)

        if (before_start is None or before_end is None or after_start is None or after_end is None) and (params.reference_timestamp or params.reference_date):
            ref = params.reference_timestamp or _parse_ts(params.reference_date, is_end=False, time_zone=params.time_zone)
            before_start = int(ref - params.window_days * 86400)
            before_end = int(ref)
            after_start = int(ref)
            after_end = int(ref + params.window_days * 86400)

        return [
            {"window_name": "before", "start_timestamp": before_start, "end_timestamp": before_end},
            {"window_name": "after", "start_timestamp": after_start, "end_timestamp": after_end},
        ]

    if params.mode == "auto_recent_vs_previous":
        days = params.start_time_days_ago or params.window_days or 30
        after_start = now_ts - days * 86400
        after_end = now_ts
        before_start = now_ts - 2 * days * 86400
        before_end = after_start
        return [
            {"window_name": "previous", "start_timestamp": before_start, "end_timestamp": before_end},
            {"window_name": "recent", "start_timestamp": after_start, "end_timestamp": after_end},
        ]

    # single_window
    start_ts = params.start_timestamp or _parse_ts(params.start_date, is_end=False, time_zone=params.time_zone)
    end_ts = params.end_timestamp or _parse_ts(params.end_date, is_end=True, time_zone=params.time_zone)
    if start_ts is None and end_ts is None and params.start_time_days_ago is not None:
        start_ts = now_ts - params.start_time_days_ago * 86400
        end_ts = now_ts
    return [{"window_name": "single", "start_timestamp": start_ts, "end_timestamp": end_ts}]


def _rate_delta(after: Dict[str, Any], before: Dict[str, Any]) -> Optional[float]:
    if after.get("positive_rate") is None or before.get("positive_rate") is None:
        return None
    return round(after["positive_rate"] - before["positive_rate"], 4)


def run_baseline_trend(
    search_agent_instance: Any,
    dataframe_cache: Dict[str, Any],
    params: BaselineTrendInputSchema,
) -> Dict[str, Any]:
    windows = _resolve_windows(params)
    warnings: List[str] = []
    window_results: List[Dict[str, Any]] = []

    for w in windows:
        start_ts = w.get("start_timestamp")
        end_ts = w.get("end_timestamp")
        if start_ts is not None and end_ts is not None and start_ts >= end_ts:
            warnings.append(f"窗口 {w['window_name']} 的 start_timestamp >= end_timestamp，请检查时间参数。")

        global_overrides = _make_overrides(params, start_ts, end_ts, vector_text=None)
        global_df, global_meta = _fetch_reviews(
            search_agent_instance,
            f"拉取【全局】Steam评论样本，用于整体风评基线；窗口={w['window_name']}。",
            global_overrides,
        )
        global_metrics = _window_metrics(global_df, params)

        entity_metrics = {}
        for entity in params.target_entities:
            entity_overrides = _make_overrides(params, start_ts, end_ts, vector_text=entity)
            entity_request = params.entity_search_query_template.format(entity=entity)
            entity_df, entity_meta = _fetch_reviews(search_agent_instance, entity_request, entity_overrides)
            entity_metrics[entity] = {
                "metrics": _window_metrics(entity_df, params),
                "search_meta": entity_meta,
            }

        window_results.append({
            "window_name": w["window_name"],
            "start_timestamp": start_ts,
            "end_timestamp": end_ts,
            "start_label": _ts_to_label(start_ts, params.time_zone),
            "end_label": _ts_to_label(end_ts, params.time_zone),
            "global_baseline": {
                "metrics": global_metrics,
                "search_meta": global_meta,
            },
            "entity_specific": entity_metrics,
        })

    did_hints = {}
    if len(window_results) >= 2:
        before = window_results[0]
        after = window_results[1]
        global_delta = _rate_delta(after["global_baseline"]["metrics"], before["global_baseline"]["metrics"])
        did_hints["global_positive_rate_delta"] = global_delta
        for entity in params.target_entities:
            before_m = before["entity_specific"].get(entity, {}).get("metrics", {})
            after_m = after["entity_specific"].get(entity, {}).get("metrics", {})
            entity_delta = _rate_delta(after_m, before_m)
            did = None if entity_delta is None or global_delta is None else round(entity_delta - global_delta, 4)
            did_hints[entity] = {
                "entity_positive_rate_delta": entity_delta,
                "difference_in_difference_hint": did,
                "interpretation_note": "该值只是描述性 DiD 提示，不等同严格因果估计。",
            }

    low_sample_flags = []
    for w in window_results:
        gm = w["global_baseline"]["metrics"]
        if gm.get("data_status") == "low_sample":
            low_sample_flags.append(f"{w['window_name']} 全局样本量低于阈值。")
        for entity, bundle in w.get("entity_specific", {}).items():
            if bundle["metrics"].get("data_status") == "low_sample":
                low_sample_flags.append(f"{w['window_name']} 实体 {entity} 样本量低于阈值。")
    warnings.extend(low_sample_flags)

    evidence_level = 2 if len(window_results) >= 2 and not low_sample_flags else (1 if window_results else 0)
    result = {
        "tool_name": "tool_baseline_trend",
        "mode": params.mode,
        "target_entities": params.target_entities,
        "windows": window_results,
        "difference_in_difference_hints": did_hints,
        "warnings": warnings,
        "evidence_level": evidence_level,
        "causal_note": "baseline_trend 只提供基线对照和描述性差分提示，不能单独证明版本/实体导致舆情变化。",
    }
    dataframe_cache["baseline_trend_last_result"] = result
    return result
