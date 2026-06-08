import re
from typing import Any, Dict, List, Optional, Tuple, Literal


import pandas as pd
from pydantic import BaseModel, Field

import os
import sys
from pathlib import Path

def _ensure_project_root_on_path():
    """
    确保 agents/analyze_agent/player_profile.py 能导入项目根目录下的 search_agent 包。
    """
    current = Path(__file__).resolve()

    candidates = [
        current.parents[2],  # 项目根目录，通常是 .../your_project
        current.parents[1],
        Path.cwd(),
    ]

    for p in candidates:
        p_str = str(p)
        if p_str and p_str not in sys.path:
            sys.path.insert(0, p_str)

_ensure_project_root_on_path()

_ENTITY_INDEX_CORE_IMPORT_ERROR = None
_ENTITY_INDEX_DEBUG_IMPORT_ERROR = None

try:
    from search_agent.entity_index import (
        coerce_int_list,
        ids_to_entity_names,
        ids_to_entity_records,
    )
except Exception as exc:
    _ENTITY_INDEX_CORE_IMPORT_ERROR = repr(exc)

    def coerce_int_list(value):
        return []

    def ids_to_entity_names(entity_ids):
        return []

    def ids_to_entity_records(entity_ids):
        return []


try:
    from search_agent.entity_index import get_entity_index_debug
except Exception as exc:
    _ENTITY_INDEX_DEBUG_IMPORT_ERROR = repr(exc)

    def get_entity_index_debug(*args, **kwargs):
        return {
            "load_ok": False,
            "warning": "entity_index_debug_unavailable_in_analyze_agent",
            "entity_count": 0,
        }

class PlayerProfileInputSchema(BaseModel):
    """
    下游 Player Profile 物理算子核心网关参数。

    关键调整：
    - 支持 keyword_terms/search_mode，把实体舆情召回从“纯向量相似”改成“实体关键词/别名召回”。
    - 支持 min/max_playtime_minutes，让“老玩家/萌新”等玩家群体问题可以在取数阶段过滤。
    - 保留 time_mode/start_timestamp/end_timestamp 等结构化时间控制。
    """

    search_query: str = Field(
        ...,
        description=(
            "基础检索诉求。实体问题建议传标准实体名，如'门扉缔造者'；"
            "Discovery_Probe 取全量/群体样本时必须传空字符串。"
        ),
    )
    filter_query: str = Field(
        default="筛选所有评论",
        description=(
            "样本过滤范围标签，不是用户原始问题，也不是语义检索文本。"
            "合法示例：'筛选所有评论'、'老玩家群体'、'新玩家群体'、'差评评论样本'、'好评评论样本'。"
            "禁止传入'老玩家主要关注什么？'这类问题句。"
        ),
    )
    # 检索模式控制
    keyword_terms: Optional[List[str]] = Field(
        default=None,
        description="实体关键词/别名召回词。"
    )
    search_mode: Literal["auto", "semantic", "keyword", "hybrid", "entity_enhanced"] = Field(
        default="auto",
        description=(
            "auto=自动判断；semantic=向量检索；keyword=原文关键词召回；"
            "hybrid=混合召回；entity_enhanced=增强文本 canonical 实体召回。"
        )
    )
    vector_search_text: Optional[str] = Field(
        default=None,
        description="用于语义检索的文本。实体舆情分析一般设为 None。"
    )
    vector_distance_threshold: Optional[float] = Field(
        default=None,
        description="可选向量距离阈值。None 表示不做向量硬过滤。"
    )

    # 玩家群体过滤
    min_playtime_minutes: Optional[int] = Field(
        default=None,
        description="最低游玩时长，分钟。老玩家/硬核玩家通常为 6000 分钟。"
    )
    max_playtime_minutes: Optional[int] = Field(
        default=None,
        description="最高游玩时长，分钟。萌新/轻度玩家通常为 1200 分钟。"
    )

    # 返回规模与排序
    limit: int = Field(default=99999, description="评论返回上限。")
    sort_criteria: Optional[List[str]] = Field(
        default=None,
        description="排序方式。"
    )
    get_sum: bool = Field(default=True, description="是否获取总评论条数")
    hot_degree: bool = Field(default=True, description="是否获取社区热度占比分布")
    positive_ratio: bool = Field(default=True, description="是否获取好差评绝对数量及百分比分布")
    player_degree: bool = Field(default=False, description="是否获取各类段位玩家数量及占比分布")

    time_mode: Literal["none", "recent_days", "absolute_range", "after_date", "before_date", "exact_date"] = Field(default="none")
    start_time_days_ago: Optional[int] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    start_timestamp: Optional[int] = None
    end_timestamp: Optional[int] = None
    time_zone: str = Field(default="Asia/Shanghai")

    return_fields: Optional[List[str]] = Field(
        default=None,
        description="返回字段；为空时使用默认评论分析字段。"
    )

def _dedupe_keep_order(values: List[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for value in values:
        v = str(value or "").strip()
        if not v or v in seen:
            continue
        seen.add(v)
        out.append(v)
    return out


def _looks_like_entity_query(text: str) -> bool:
    text = str(text or "").strip()
    if not text:
        return False
    generic_terms = ["steam", "评论", "所有", "整体", "全局", "风评", "数据", "样本", "玩家"]
    if len(text) > 24:
        return False
    # “门扉缔造者”“机器人”“铁甲战士”这种短短的名词，更像实体。
    return not any(term in text.lower() for term in generic_terms)


def _looks_like_discovery_question_text(text: str) -> bool:
    text = str(text or "")
    return any(k in text for k in [
        "关注什么", "关注些什么", "关注热点", "热点有哪些",
        "讨论什么", "都在讨论", "都在说什么",
        "吐槽什么", "不满什么", "不满的地方", "主要不满", "主要抱怨", "高频槽点",
    ])


def _normalize_discovery_filter_query(text: str) -> str:
    """
    把误传进 filter_query 的 discovery 问题句规约为样本范围标签。
    这不是用规则替代 LLM 规划，而是物理算子边界保护：问题句不能被当成检索文本。
    """
    text = str(text or "")

    labels: List[str] = []

    if any(k in text for k in ["老玩家", "硬核玩家", "硬核老玩家", "资深玩家", "高时长玩家", "硬核"]):
        labels.append("老玩家群体")
    elif any(k in text for k in ["新玩家", "萌新", "新人", "轻度玩家", "低时长玩家"]):
        labels.append("新玩家群体")

    if any(k in text for k in ["差评", "不满", "吐槽", "负面", "骂", "抱怨"]):
        labels.append("差评评论样本")
    elif any(k in text for k in ["好评", "满意", "喜欢", "正面"]):
        labels.append("好评评论样本")

    if any(k in text for k in ["本周", "近一周", "最近一周", "7天", "近7天"]):
        labels.append("近一周评论样本")
    elif any(k in text for k in ["本月", "近一个月", "最近一个月", "30天", "近30天"]):
        labels.append("近一个月评论样本")

    return " + ".join(labels) if labels else "筛选所有评论"


def _infer_keyword_terms(params: PlayerProfileInputSchema) -> List[str]:
    terms = list(params.keyword_terms or [])
    query = str(params.search_query or "").strip()

    if _looks_like_entity_query(query):
        terms.append(query)
        # 针对“门扉缔造者”这类中文长名，补一个常见短称；不做通用强截断，避免误召回。
        if query.endswith("缔造者") and len(query) > 3:
            terms.append(query.replace("缔造者", ""))

    # filter_query 里若包含“实体=xxx/关键词=xxx”也吸收。
    filter_text = str(params.filter_query or "")
    for pattern in [r"实体[:：=]\s*([^，,；;\s]+)", r"关键词[:：=]\s*([^，,；;\s]+)"]:
        for match in re.findall(pattern, filter_text):
            terms.append(match)

    return _dedupe_keep_order(terms)


def _infer_playtime_filters(params: PlayerProfileInputSchema) -> Tuple[Optional[int], Optional[int], List[str]]:
    min_pt = params.min_playtime_minutes
    max_pt = params.max_playtime_minutes
    warnings: List[str] = []
    text = f"{params.search_query} {params.filter_query}"

    if any(k in text for k in ["老玩家", "硬核", "高时长", "资深"]):
        if min_pt is None or min_pt < 6000:
            min_pt = 100 * 60
            warnings.append("检测到老玩家/硬核/资深玩家诉求，已强制应用 playtime_forever >= 6000 分钟。")
    if max_pt is None or max_pt > 1200:
        if any(k in text for k in ["萌新", "新玩家", "轻度玩家", "低时长"]):
            max_pt = 20 * 60
            warnings.append("检测到萌新/新玩家诉求，已在取数阶段应用 playtime_forever <= 1200 分钟。")

    return min_pt, max_pt, warnings


def _dedupe_keep_order(values: List[str]) -> List[str]:
    seen = set()
    output = []
    for value in values:
        value = str(value).strip()
        if not value or value in seen:
            continue
        seen.add(value)
        output.append(value)
    return output




def _get_min_sample_threshold() -> int:
    """Minimum sample size for strong user-facing conclusions.

    Kept here instead of EvidenceJudge only, so no-data/low-sample state is
    visible immediately in player_profile output and downstream metrics.
    """
    raw = os.getenv("STS2_MIN_SAMPLE_SIZE_FOR_STRONG_ANSWER", "30")
    try:
        return max(1, int(raw))
    except Exception:
        return 30


def _build_sample_health(
    sample_size: int,
    min_sample_threshold: Optional[int] = None,
    *,
    scope: str = "player_profile_retrieval",
) -> Dict[str, Any]:
    min_sample_threshold = int(min_sample_threshold or _get_min_sample_threshold())
    sample_size = int(sample_size or 0)

    if sample_size <= 0:
        final_status = "no_data"
        recommendation = "refuse_strong_conclusion"
        disclaimer = "当前检索条件下没有可用评论样本，不能生成实体风评或趋势结论。"
    elif sample_size < min_sample_threshold:
        final_status = "insufficient_sample"
        recommendation = "refuse_or_only_describe_examples"
        disclaimer = (
            f"当前样本量只有 {sample_size} 条，低于最低阈值 {min_sample_threshold}；"
            "只能作为个例线索，不能生成总体风评结论。"
        )
    else:
        final_status = "sufficient"
        recommendation = "allow_descriptive_analysis"
        disclaimer = "样本量达到最低阈值，可进行描述性统计；仍需遵守实体归因和因果边界。"

    return {
        "scope": scope,
        "sample_size": sample_size,
        "min_sample_threshold": min_sample_threshold,
        "is_no_data": sample_size <= 0,
        "is_low_sample": 0 < sample_size < min_sample_threshold,
        "final_evidence_status": final_status,
        "recommended_action": recommendation,
        "should_refuse_strong_answer": final_status in {"no_data", "insufficient_sample"},
        "required_user_facing_disclaimer": disclaimer,
        "safe_interpretation": (
            "no_data/insufficient_sample 时，最终回答必须明确说明数据不足，"
            "不得强行编造总体风评、趋势或因果结论。"
        ),
    }

def _build_schema_overrides(params: PlayerProfileInputSchema) -> Tuple[Dict[str, Any], Dict[str, Any], List[str]]:
    """
    根据 PlayerProfileInputSchema 构造 SteamReviewSearchAgent 的 schema_overrides。

    重点：
    1. keyword_terms / sort_criteria 允许上游传 None；
    2. keyword_terms 优先使用 AnalyzeAgent / entity_resolver 注入的别名；
    3. 自动识别老玩家/萌新过滤；
    4. 过滤非法 sort_criteria，例如 MainAgent 曾经生成过的 relevance；
    5. 实体问题默认走 keyword 检索，避免向量硬过滤漏召回。
    """
    policy_warnings: List[str] = []

    # -------------------------------------------------
    # 1. 实体关键词 / 别名召回词
    # -------------------------------------------------
    # _infer_keyword_terms 会从：
    # - params.keyword_terms
    # - params.search_query
    # - filter_query 中的 实体=xxx / 关键词=xxx
    # 自动收集关键词。
    keyword_terms = _infer_keyword_terms(params)

    # 项目内极少量高置信简称兜底。
    # 不建议做通用强截断，否则容易误召回。
    alias_map = {
        "门扉缔造者": ["门扉"],
    }

    for term in list(keyword_terms):
        keyword_terms.extend(alias_map.get(term, []))

    keyword_terms = _dedupe_keep_order(keyword_terms)

    # -------------------------------------------------
    # 1.5 Discovery 取样保护
    # -------------------------------------------------
    # 如果上游误把“老玩家主要关注什么？”这类问题句放进 filter_query，
    # 这里把它规约为样本范围标签，且清空文本召回条件。
    effective_filter_query = params.filter_query
    is_discovery_sampling_query = (
        not str(params.search_query or "").strip()
        and not keyword_terms
        and _looks_like_discovery_question_text(params.filter_query)
    )

    if is_discovery_sampling_query:
        effective_filter_query = _normalize_discovery_filter_query(params.filter_query)
        keyword_terms = []
        policy_warnings.append(
            "检测到 Discovery_Probe 的 filter_query 是用户问题句，已改写为样本范围标签，"
            "并清空 keyword_terms/vector_search_text，避免按问题句检索导致 0 召回。"
        )

    # -------------------------------------------------
    # 2. 玩家群体过滤
    # -------------------------------------------------
    min_playtime_minutes, max_playtime_minutes, playtime_warnings = _infer_playtime_filters(params)
    policy_warnings.extend(playtime_warnings)

    # -------------------------------------------------
    # 3. 检索模式判断
    # -------------------------------------------------
    search_mode = params.search_mode or "auto"
    vector_search_text = params.vector_search_text
    vector_distance_threshold = params.vector_distance_threshold

    if search_mode == "auto":
        search_mode = "keyword" if keyword_terms else "semantic"

    if search_mode in {"keyword", "entity_enhanced"}:
        # 关键词/增强实体召回不要叠加向量硬过滤
        vector_search_text = None
        vector_distance_threshold = None

    elif search_mode == "semantic":
        if not vector_search_text:
            vector_search_text = params.search_query

    elif search_mode == "hybrid":
        # hybrid 可以同时保留 keyword_terms 与 vector_search_text。
        # 但如果没给 vector_search_text，就用 search_query 补。
        if not vector_search_text:
            vector_search_text = params.search_query
        # 不默认加 vector_distance_threshold，避免硬过滤漏样本。

    if is_discovery_sampling_query:
        # Discovery 只是在玩家群体/时间/正负评范围内取样本，不能把问题句当作向量查询。
        search_mode = "semantic"
        vector_search_text = ""
        vector_distance_threshold = None

    # -------------------------------------------------
    # 4. 排序字段兜底与非法值过滤
    # -------------------------------------------------
    valid_sort_criteria = {
        "cosine_similarity",
        "votes_up",
        "playtime_forever",
        "latest_time",
        "weighted_score",
    }

    sort_criteria = list(params.sort_criteria or ["latest_time"])
    raw_sort_criteria = list(sort_criteria)

    sort_criteria = [
        item for item in sort_criteria
        if item in valid_sort_criteria
    ]

    removed_sort_criteria = [
        item for item in raw_sort_criteria
        if item not in valid_sort_criteria
    ]

    if removed_sort_criteria:
        policy_warnings.append(
            f"已丢弃非法 sort_criteria: {removed_sort_criteria}；"
            "合法值为 cosine_similarity/votes_up/playtime_forever/latest_time/weighted_score。"
        )

    if search_mode in {"keyword", "entity_enhanced"}:
        # keyword/entity_enhanced 模式下没有向量分数，不要 cosine_similarity。
        sort_criteria = [item for item in sort_criteria if item != "cosine_similarity"]

    if not sort_criteria:
        sort_criteria = ["latest_time"]

    # -------------------------------------------------
    # 5. 返回字段兜底
    # -------------------------------------------------
    default_return_fields = [
        "id",
        "original_text",
        "enhanced_text",
        "aligned_entity_ids",
        "playtime_forever",
        "votes_up",
        "is_positive",
        "date_formatted",
        "created_time",
        "weighted_score",
    ]

    return_fields = list(params.return_fields or default_return_fields)
    return_fields = _dedupe_keep_order(return_fields)

    keyword_match_fields = ["enhanced_text"] if search_mode == "entity_enhanced" else ["original_text"]

    # -------------------------------------------------
    # 6. 基础 schema_overrides
    # -------------------------------------------------
    schema_overrides: Dict[str, Any] = {
        "time_zone": params.time_zone,

        "keyword_terms": keyword_terms,
        "search_mode": search_mode,
        "keyword_match_fields": keyword_match_fields,
        "vector_search_text": vector_search_text,
        "vector_distance_threshold": vector_distance_threshold,

        "min_playtime_minutes": min_playtime_minutes,
        "max_playtime_minutes": max_playtime_minutes,

        "limit": params.limit,
        "sort_criteria": sort_criteria,
        "return_fields": return_fields,
        "entity_enhanced_backend": None,
        "resolved_entity_ids": [],
        "used_aligned_entity_ids_filter": None,
        "fallback_to_enhanced_text": None,
    }

    # -------------------------------------------------
    # 7. 时间过滤覆盖
    # -------------------------------------------------
    if params.start_timestamp is not None or params.end_timestamp is not None:
        schema_overrides.update({
            "start_timestamp": params.start_timestamp,
            "end_timestamp": params.end_timestamp,
            "start_date": None,
            "end_date": None,
            "start_time_days_ago": None,
        })

    elif params.time_mode == "recent_days":
        schema_overrides.update({
            "start_time_days_ago": params.start_time_days_ago,
            "start_date": None,
            "end_date": None,
            "start_timestamp": None,
            "end_timestamp": None,
        })

    elif params.time_mode == "absolute_range":
        schema_overrides.update({
            "start_date": params.start_date,
            "end_date": params.end_date,
            "start_time_days_ago": None,
            "start_timestamp": None,
            "end_timestamp": None,
        })

    elif params.time_mode == "after_date":
        schema_overrides.update({
            "start_date": params.start_date,
            "end_date": None,
            "start_time_days_ago": None,
            "start_timestamp": None,
            "end_timestamp": None,
        })

    elif params.time_mode == "before_date":
        schema_overrides.update({
            "start_date": None,
            "end_date": params.end_date,
            "start_time_days_ago": None,
            "start_timestamp": None,
            "end_timestamp": None,
        })

    elif params.time_mode == "exact_date":
        exact_day = params.start_date or params.end_date
        schema_overrides.update({
            "start_date": exact_day,
            "end_date": exact_day,
            "start_time_days_ago": None,
            "start_timestamp": None,
            "end_timestamp": None,
        })

    retrieval_policy = {
        "effective_filter_query": effective_filter_query,
        "keyword_terms": keyword_terms,
        "search_mode": search_mode,
        "keyword_match_fields": keyword_match_fields,
        "vector_search_text": vector_search_text,
        "vector_distance_threshold": vector_distance_threshold,
        "min_playtime_minutes": min_playtime_minutes,
        "max_playtime_minutes": max_playtime_minutes,
        "limit": params.limit,
        "sort_criteria": sort_criteria,
        "return_fields": return_fields,
        "entity_enhanced_backend": None,
        "resolved_entity_ids": [],
        "used_aligned_entity_ids_filter": None,
        "fallback_to_enhanced_text": None,
    }

    if search_mode == "semantic" and vector_distance_threshold is None:
        policy_warnings.append(
            "当前为 semantic 检索但未设置 vector_distance_threshold，将只按向量排序，不做距离硬过滤。"
        )

    if search_mode in {"keyword", "entity_enhanced"} and not keyword_terms:
        policy_warnings.append(
            f"当前为 {search_mode} 检索但 keyword_terms 为空，可能退化为空召回。"
        )

    return schema_overrides, retrieval_policy, policy_warnings

def run_player_profile_engine(search_agent_instance, params: PlayerProfileInputSchema) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    物理画像重构引擎。
    返回：增强后的 DataFrame + 画像统计报告。
    """
    schema_overrides, retrieval_policy, policy_warnings = _build_schema_overrides(params)
    effective_filter_query = retrieval_policy.get("effective_filter_query") or params.filter_query
    combined_search_request = f"{params.search_query}。同时满足以下画像筛选细节：{effective_filter_query}"

    print("\n📥 [Player Profile 引擎] 正在跨模块向检索特工发起数据索要...")
    print(f"   [Retrieval Policy] {retrieval_policy}")
    df = search_agent_instance.run(combined_search_request, schema_overrides=schema_overrides)

    search_entity_debug = getattr(df, "attrs", {}).get("entity_id_search_debug", {}) if isinstance(df, pd.DataFrame) else {}
    if isinstance(search_entity_debug, dict) and search_entity_debug:
        retrieval_policy["entity_enhanced_backend"] = search_entity_debug.get("entity_enhanced_backend")
        retrieval_policy["resolved_entity_ids"] = search_entity_debug.get("resolved_entity_ids", [])
        retrieval_policy["used_aligned_entity_ids_filter"] = search_entity_debug.get("used_aligned_entity_ids_filter")
        retrieval_policy["fallback_to_enhanced_text"] = search_entity_debug.get("fallback_to_enhanced_text")

    sample_terms_for_debug = (
        retrieval_policy.get("keyword_terms")
        or schema_overrides.get("keyword_terms")
        or params.keyword_terms
        or []
    )

    min_sample_threshold = _get_min_sample_threshold()

    summary_report = {
        "requested_time_scope": {
            "time_mode": params.time_mode,
            "start_time_days_ago": params.start_time_days_ago,
            "start_date": params.start_date,
            "end_date": params.end_date,
            "start_timestamp": params.start_timestamp,
            "end_timestamp": params.end_timestamp,
            "time_zone": params.time_zone,
        },
        "retrieval_policy": retrieval_policy,
        "policy_warnings": policy_warnings,
        "applied_time_filter": (df.attrs.get("time_filter", {}) if isinstance(df, pd.DataFrame) else {}),
        "entity_id_search_debug": search_entity_debug,
        "entity_index_debug": get_entity_index_debug(sample_terms=sample_terms_for_debug),
    }

    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        print("⚠️ [Player Profile 引擎] 物理库返回零数据，激活安全空表拦截。")
        sample_health = _build_sample_health(0, min_sample_threshold)
        summary_report["notice"] = "未检索到符合条件的舆情样本，统计指标已强制归零。"
        summary_report["total_count"] = 0
        summary_report["sample_size"] = 0
        summary_report["data_status"] = sample_health["final_evidence_status"]
        summary_report["is_no_data"] = True
        summary_report["is_low_sample"] = False
        summary_report["sample_health"] = sample_health
        summary_report["no_data_refusal_required"] = True
        summary_report["safe_interpretation"] = sample_health["safe_interpretation"]
        empty_cols = ["id", "original_text", "enhanced_text", "aligned_entity_ids", "playtime_forever", "votes_up", "is_positive", "created_time", "date_formatted", "llm_context"]
        empty_df = pd.DataFrame(columns=empty_cols)
        empty_df.attrs["profile_summary"] = summary_report
        empty_df.attrs["sample_health"] = sample_health
        return empty_df, summary_report

    original_attrs = dict(getattr(df, "attrs", {}) or {})

    df = df.copy()
    df.attrs.update(original_attrs)
    df.attrs["retrieval_policy"] = retrieval_policy
    df.attrs["profile_schema_overrides"] = schema_overrides
    df.attrs["entity_id_search_debug"] = search_entity_debug
    df.attrs["entity_index_debug"] = summary_report.get("entity_index_debug", {})

    print(f"⚙️ [Player Profile 引擎] 后台算子正在对 {len(df)} 条数据执行物理打标与交叉衍生...")

    # 预计算实体列还原：数据库 aligned_entity_ids -> row_aligned_entities，供 EP/EE/Discovery 复用。
    if "aligned_entity_ids" in df.columns and "row_aligned_entities" not in df.columns:
        df = df.copy()
        df["row_aligned_entity_ids"] = df["aligned_entity_ids"].apply(coerce_int_list)
        df["row_aligned_entities"] = df["row_aligned_entity_ids"].apply(ids_to_entity_names)
        df["row_aligned_entity_records"] = df["row_aligned_entity_ids"].apply(ids_to_entity_records)
        df["row_alignment_source"] = "precomputed_aligned_entity_ids"

    # Runtime debug for the precomputed entity pipeline.
    def _nonempty_id_list(value: Any) -> bool:
        return bool(coerce_int_list(value))

    sample_entity_rows = []
    if isinstance(df, pd.DataFrame) and not df.empty:
        for _, sample_row in df.head(5).iterrows():
            raw_ids = sample_row.get("aligned_entity_ids") if "aligned_entity_ids" in df.columns else None
            coerced_ids = coerce_int_list(raw_ids)
            sample_entity_rows.append({
                "id": sample_row.get("id", None),
                "aligned_entity_ids_raw": repr(raw_ids),
                "aligned_entity_ids_type": type(raw_ids).__name__,
                "coerced_entity_ids": coerced_ids,
                "mapped_entity_names": ids_to_entity_names(coerced_ids),
                "row_aligned_entities": sample_row.get("row_aligned_entities", []) if "row_aligned_entities" in df.columns else [],
            })

    summary_report["precomputed_entity_debug"] = {
        "has_aligned_entity_ids_column": "aligned_entity_ids" in df.columns,
        "has_row_aligned_entities_column": "row_aligned_entities" in df.columns,
        "rows_with_nonempty_aligned_entity_ids": int(
            df["aligned_entity_ids"].apply(_nonempty_id_list).sum()
        ) if "aligned_entity_ids" in df.columns else 0,
        "rows_with_nonempty_row_aligned_entities": int(
            df["row_aligned_entities"].apply(lambda x: isinstance(x, list) and len(x) > 0).sum()
        ) if "row_aligned_entities" in df.columns else 0,
        "sample_rows": sample_entity_rows,
    }
    df.attrs["precomputed_entity_debug"] = summary_report["precomputed_entity_debug"]

    for col in ["created_time", "date_formatted", "playtime_forever", "votes_up", "is_positive"]:
        if col not in df.columns:
            if col in {"playtime_forever", "votes_up"}:
                df[col] = 0
            elif col == "is_positive":
                df[col] = False
            else:
                df[col] = pd.NA

    df["playtime_forever"] = pd.to_numeric(df["playtime_forever"], errors="coerce").fillna(0)
    df["votes_up"] = pd.to_numeric(df["votes_up"], errors="coerce").fillna(0)
    df["is_positive"] = df["is_positive"].fillna(False).astype(bool)

    valid_created_time = pd.to_numeric(df["created_time"], errors="coerce").dropna()
    if not valid_created_time.empty:
        summary_report["actual_time_range"] = {
            "min_created_time": int(valid_created_time.min()),
            "max_created_time": int(valid_created_time.max()),
        }
        summary_report["actual_date_examples"] = {
            "earliest_or_sample": str(df.loc[valid_created_time.idxmin(), "date_formatted"]),
            "latest_or_sample": str(df.loc[valid_created_time.idxmax(), "date_formatted"]),
        }

    df["playtime_tag"] = df["playtime_forever"].apply(
        lambda m: "轻度萌新" if (m / 60.0) < 20 else ("一般玩家" if (m / 60.0) <= 100 else "硬核老玩家")
    )
    df["vote_tag"] = df["votes_up"].apply(lambda v: "爆款舆情" if v >= 100 else ("主流声音" if v >= 10 else "散点反馈"))
    df["sentiment_tag"] = df["is_positive"].apply(lambda x: "👍 好评" if x else "👎 差评")

    review_text_col = "enhanced_text" if "enhanced_text" in df.columns else "original_text"
    df["llm_context"] = (
        "【当前舆情上下文标签 -> 画像:" + df["playtime_tag"] + " | "
        + "热度:" + df["vote_tag"] + "(赞:" + df["votes_up"].astype(int).astype(str) + ") | "
        + "倾向:" + df["sentiment_tag"] + " | "
        + "时间:" + df["date_formatted"].astype(str) + "】\n"
        + "玩家发言原文：" + df[review_text_col].fillna("").astype(str)
    )

    sample_health = _build_sample_health(int(len(df)), min_sample_threshold)
    summary_report["sample_size"] = int(len(df))
    summary_report["data_status"] = sample_health["final_evidence_status"]
    summary_report["is_no_data"] = bool(sample_health["is_no_data"])
    summary_report["is_low_sample"] = bool(sample_health["is_low_sample"])
    summary_report["sample_health"] = sample_health
    summary_report["no_data_refusal_required"] = bool(sample_health["should_refuse_strong_answer"])
    if sample_health["should_refuse_strong_answer"]:
        summary_report.setdefault("policy_warnings", []).append(sample_health["required_user_facing_disclaimer"])

    if params.get_sum:
        summary_report["total_count"] = int(len(df))
        month_series = pd.to_datetime(pd.to_numeric(df["created_time"], errors="coerce"), unit="s", errors="coerce").dt.strftime("%Y-%m")
        summary_report["review_month_distribution"] = month_series.dropna().value_counts().sort_index().to_dict()

    if params.hot_degree:
        hot_counts = df["vote_tag"].value_counts().to_dict()
        hot_pct = df["vote_tag"].value_counts(normalize=True).to_dict()
        summary_report["hot_degree_distribution"] = {
            k: f"{hot_counts.get(k, 0)}条 ({round(hot_pct.get(k, 0.0) * 100, 2)}%)"
            for k in ["爆款舆情", "主流声音", "散点反馈"]
        }

    if params.positive_ratio:
        pos_count = int(df["is_positive"].sum())
        neg_count = int(len(df) - pos_count)
        summary_report["sentiment_ratio"] = {
            "好评绝对量": f"{pos_count}条",
            "差评绝对量": f"{neg_count}条",
            "好评率": f"{round(pos_count / len(df) * 100, 2)}%",
            "差评率": f"{round(neg_count / len(df) * 100, 2)}%",
        }

    if params.player_degree:
        player_counts = df["playtime_tag"].value_counts().to_dict()
        player_pct = df["playtime_tag"].value_counts(normalize=True).to_dict()
        summary_report["player_degree_distribution"] = {
            k: f"{player_counts.get(k, 0)}条 ({round(player_pct.get(k, 0.0) * 100, 2)}%)"
            for k in ["轻度萌新", "一般玩家", "硬核老玩家"]
        }

    df.attrs["profile_summary"] = summary_report
    df.attrs["sample_health"] = summary_report.get("sample_health", {})
    print("✅ [Player Profile 引擎] 裁剪式事实指标计算完毕，完成通道对齐。")
    return df, summary_report
