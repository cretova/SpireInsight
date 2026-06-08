import json
from typing import Any, Dict, List, Optional, Tuple, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from scipy import stats

# 兼容你原有工程路径；如果你已经切到 player_profile_time_v2，只要在工程内替换 import 即可。
from agents.analyze_agent.player_profile import run_player_profile_engine, PlayerProfileInputSchema


class PPInputSchema(BaseModel):
    """
    维度三（PP）- 玩家属性、情感倾向、社区热度之间的相关性证据包。

    设计目标：
    1. 只输出相关性与显著性证据，不输出因果结论；
    2. 增加 sample_size、effect_size、method、warning，方便 evidence_judge 和 synthesis 使用；
    3. 保留旧版三维开关 analysis_switches，避免 AnalyzeAgent 现有调用链断裂。
    """
    target_entities: List[str] = Field(default_factory=list, description="当前分析实体列表；为空时表示全局玩家行为分析。")
    analysis_switches: List[int] = Field(
        default=[1, 1, 0],
        min_items=3,
        max_items=3,
        description=(
            "三维开关：[0] 游玩时长⇄情感倾向；[1] 游玩时长⇄点赞数；"
            "[2] 硬核老玩家子集内游玩时长⇄情感倾向。"
        ),
    )
    fallback_search_query: str = Field(default="Steam评论数据", description="缓存缺失时重建画像母表的基础检索语句。")
    fallback_filter_query: str = Field(default="筛选所有评论", description="缓存缺失时重建画像母表的过滤语句。")

    # 可选时间透传字段：旧版 PlayerProfileInputSchema 会忽略这些 extra 字段；新版会接收。
    time_mode: Optional[Literal["none", "recent_days", "absolute_range", "after_date", "before_date", "exact_date"]] = "none"
    start_time_days_ago: Optional[int] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    start_timestamp: Optional[int] = None
    end_timestamp: Optional[int] = None
    time_zone: str = "Asia/Shanghai"

    min_sample_size: int = Field(default=30, description="低于该样本量时结果标记为 low confidence。")


def _safe_bool_to_int(series: pd.Series) -> pd.Series:
    return series.astype(bool).astype(int)


def _effect_size_label(value: float) -> str:
    """相关系数强度标签。"""
    if value is None or np.isnan(value):
        return "unknown"
    abs_v = abs(value)
    if abs_v < 0.1:
        return "negligible"
    if abs_v < 0.3:
        return "weak"
    if abs_v < 0.5:
        return "medium"
    return "strong"


def _p_value_label(p_value: float) -> str:
    if p_value is None or np.isnan(p_value):
        return "unknown"
    if p_value < 0.001:
        return "p<0.001"
    if p_value < 0.01:
        return "p<0.01"
    if p_value < 0.05:
        return "p<0.05"
    return "not_significant"


def _confidence_label(n: int, p_value: float, coefficient: float, min_sample_size: int) -> str:
    if n < min_sample_size:
        return "low"
    if p_value < 0.05 and abs(coefficient) >= 0.3:
        return "high"
    if p_value < 0.05 and abs(coefficient) >= 0.1:
        return "medium"
    return "low"


def _clean_numeric_df(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    clean_df = df.copy()
    for col in cols:
        clean_df[col] = pd.to_numeric(clean_df[col], errors="coerce")
    return clean_df.dropna(subset=cols)


def _build_profile_schema(params: PPInputSchema) -> PlayerProfileInputSchema:
    """构建 player_profile 参数；对旧版/新版 schema 都尽量兼容。"""
    payload = {
        "search_query": params.fallback_search_query,
        "filter_query": params.fallback_filter_query,
        "get_sum": True,
        "hot_degree": True,
        "positive_ratio": True,
        "player_degree": True,
        "time_mode": params.time_mode,
        "start_time_days_ago": params.start_time_days_ago,
        "start_date": params.start_date,
        "end_date": params.end_date,
        "start_timestamp": params.start_timestamp,
        "end_timestamp": params.end_timestamp,
        "time_zone": params.time_zone,
    }
    try:
        return PlayerProfileInputSchema(**payload)
    except TypeError:
        # 极端兼容：如果旧版 schema 禁止 extra，则裁掉时间字段。
        legacy_payload = {k: payload[k] for k in ["search_query", "filter_query", "get_sum", "hot_degree", "positive_ratio", "player_degree"]}
        return PlayerProfileInputSchema(**legacy_payload)


def _ensure_dataframe(search_agent_instance, dataframe_cache: Dict[str, Any], params: PPInputSchema) -> Tuple[pd.DataFrame, List[str]]:
    warnings: List[str] = []
    df = dataframe_cache.get("reviews_mother_board")
    required_cols = {"playtime_forever", "is_positive", "votes_up"}

    if df is None or df.empty or not required_cols.issubset(set(df.columns)):
        warnings.append("缓存母表缺失或缺少必要列，已触发 player_profile 自愈重建。")
        profile_config = _build_profile_schema(params)
        df_new, _ = run_player_profile_engine(search_agent_instance, profile_config)
        df = df_new
        dataframe_cache["reviews_mother_board"] = df

    if df is None:
        df = pd.DataFrame()

    return df, warnings


def _correlation_result(
    analysis_name: str,
    method: str,
    x_name: str,
    y_name: str,
    coefficient: float,
    p_value: float,
    sample_size: int,
    interpretation: str,
    min_sample_size: int,
    warnings: Optional[List[str]] = None,
) -> Dict[str, Any]:
    coefficient = 0.0 if coefficient is None or np.isnan(coefficient) else float(coefficient)
    p_value = 1.0 if p_value is None or np.isnan(p_value) else float(p_value)
    return {
        "analysis_name": analysis_name,
        "method": method,
        "variables": {"x": x_name, "y": y_name},
        "sample_size": int(sample_size),
        "coefficient": round(coefficient, 4),
        "p_value": round(p_value, 6),
        "significance": _p_value_label(p_value),
        "effect_size": _effect_size_label(coefficient),
        "confidence": _confidence_label(sample_size, p_value, coefficient, min_sample_size),
        "controlled_variables": [],
        "evidence_level": 1,
        "safe_interpretation": interpretation,
        "warnings": warnings or [],
        "causal_note": "这是相关性证据，不支持单独推出因果。",
    }


def run_pp_engine(search_agent_instance, dataframe_cache: Dict[str, Any], params: PPInputSchema) -> Tuple[Dict[str, Any], str]:
    """
    返回：Tuple[Dict, str]
    Dict 为结构化 evidence package，可直接交给 evidence_judge/synthesis。
    """
    df, global_warnings = _ensure_dataframe(search_agent_instance, dataframe_cache, params)

    payload: Dict[str, Any] = {
        "agent": "player_player_agent",
        "analysis_family": "player_player_relation",
        "target_entities": params.target_entities,
        "data_scope": {
            "total_rows_in_cache": int(len(df)) if df is not None else 0,
            "time_scope": {
                "time_mode": params.time_mode,
                "start_time_days_ago": params.start_time_days_ago,
                "start_date": params.start_date,
                "end_date": params.end_date,
                "start_timestamp": params.start_timestamp,
                "end_timestamp": params.end_timestamp,
            },
        },
        "findings": {},
        "warnings": list(global_warnings),
        "limitations": [
            "Steam 评论是观察性数据，不是实验数据。",
            "相关系数只描述变量共同变化，不证明玩家时长、情绪或点赞之间存在因果。",
            "未控制评论长度、发布时间、语言、版本期等潜在混杂因素。",
        ],
    }

    if df is None or df.empty:
        payload["warnings"].append("无可用样本，PP 分析跳过。")
        return payload, "⚠️ [PP] 无可用样本，已返回空证据包。"

    switches = (params.analysis_switches + [0, 0, 0])[:3]
    execution_log: List[str] = []

    # 统一准备数值列。
    df_work = df.copy()
    if "is_positive" in df_work.columns:
        df_work["sentiment_numeric"] = _safe_bool_to_int(df_work["is_positive"])
        # negative_numeric 便于语义表达：1=差评，0=好评
        df_work["negative_numeric"] = 1 - df_work["sentiment_numeric"]

    # [0] 游玩时长 ⇄ 情感倾向（1=好评）
    if switches[0] == 1:
        sub = _clean_numeric_df(df_work, ["playtime_forever", "sentiment_numeric"])
        if len(sub) >= 3 and sub["sentiment_numeric"].nunique() >= 2:
            corr, p_val = stats.pointbiserialr(sub["sentiment_numeric"], sub["playtime_forever"])
            payload["findings"]["all_playtime_vs_sentiment"] = _correlation_result(
                analysis_name="all_playtime_vs_sentiment",
                method="point_biserial_correlation",
                x_name="is_positive(1=好评,0=差评)",
                y_name="playtime_forever_minutes",
                coefficient=corr,
                p_value=p_val,
                sample_size=len(sub),
                interpretation="系数为正表示高时长评论者更偏好评；系数为负表示高时长评论者更偏差评。",
                min_sample_size=params.min_sample_size,
            )
            execution_log.append("游玩时长⇄情感倾向")
        else:
            payload["findings"]["all_playtime_vs_sentiment"] = {
                "status": "skipped",
                "reason": "样本量不足或情感标签只有单一取值，无法计算点二列相关。",
                "sample_size": int(len(sub)),
                "evidence_level": 0,
            }

    # [1] 游玩时长 ⇄ 点赞数
    if switches[1] == 1:
        sub = _clean_numeric_df(df_work, ["playtime_forever", "votes_up"])
        if len(sub) >= 3 and sub["playtime_forever"].nunique() >= 2 and sub["votes_up"].nunique() >= 2:
            corr, p_val = stats.spearmanr(sub["playtime_forever"], sub["votes_up"])
            payload["findings"]["all_playtime_vs_votes"] = _correlation_result(
                analysis_name="all_playtime_vs_votes",
                method="spearman_rank_correlation",
                x_name="playtime_forever_minutes",
                y_name="votes_up",
                coefficient=corr,
                p_value=p_val,
                sample_size=len(sub),
                interpretation="系数为正表示高时长评论更容易获得点赞；系数为负表示高时长评论点赞更少。",
                min_sample_size=params.min_sample_size,
            )
            execution_log.append("游玩时长⇄点赞数")
        else:
            payload["findings"]["all_playtime_vs_votes"] = {
                "status": "skipped",
                "reason": "样本量不足或变量没有足够变化，无法计算 Spearman 相关。",
                "sample_size": int(len(sub)),
                "evidence_level": 0,
            }

    # [2] 硬核老玩家子集内游玩时长 ⇄ 差评倾向
    if switches[2] == 1:
        hardcore_df = df_work[(pd.to_numeric(df_work["playtime_forever"], errors="coerce") / 60.0) >= 100].copy()
        sub = _clean_numeric_df(hardcore_df, ["playtime_forever", "negative_numeric"])
        if len(sub) >= 3 and sub["negative_numeric"].nunique() >= 2:
            corr, p_val = stats.pointbiserialr(sub["negative_numeric"], sub["playtime_forever"])
            payload["findings"]["hardcore_subset_playtime_vs_negative"] = _correlation_result(
                analysis_name="hardcore_subset_playtime_vs_negative",
                method="point_biserial_correlation",
                x_name="is_negative(1=差评,0=好评)",
                y_name="playtime_forever_minutes",
                coefficient=corr,
                p_value=p_val,
                sample_size=len(sub),
                interpretation="系数为正表示硬核老玩家内部，时长越高越偏差评；系数为负表示时长越高越偏好评。",
                min_sample_size=params.min_sample_size,
                warnings=["该结果只适用于 playtime>=100h 的子集，不代表全部玩家。"],
            )
            execution_log.append("硬核老玩家时长⇄差评倾向")
        else:
            payload["findings"]["hardcore_subset_playtime_vs_negative"] = {
                "status": "skipped",
                "reason": "硬核老玩家子集样本不足，或情感标签只有单一取值。",
                "sample_size": int(len(sub)),
                "evidence_level": 0,
            }

    if not execution_log:
        payload["warnings"].append("analysis_switches 未激活任何 PP 算子。")

    status_report = "✅ [PP] 相关性证据包生成完毕：" + ("、".join(execution_log) if execution_log else "未激活算子")
    return payload, status_report
