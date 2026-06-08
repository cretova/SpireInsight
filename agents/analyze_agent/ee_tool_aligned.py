"""
Aligned EE tool for AnalyzeAgent.

EE = Entity-Entity evidence package:
- Computes entity co-occurrence and PMI from the current reviews_mother_board.
- Uses Neo4j as a bottom-layer graph context provider, not as a direct LLM tool.
- Returns audit-friendly JSON text.
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Tuple, Literal

import pandas as pd
from pydantic import BaseModel, Field

from agents.analyze_agent.player_profile import PlayerProfileInputSchema, run_player_profile_engine

ENTITY_ALIGNMENT_RUNTIME_MODE = "precomputed_aligned_entity_ids"
ENTITY_ALIGNMENT_RUNTIME_NOTE = "EE 不再对评论批量执行 entity_alignment；优先使用数据库 aligned_entity_ids。"

try:
    from search_agent.entity_index import coerce_int_list, ids_to_entity_names, ids_to_entity_records, get_entity_index_debug
except Exception:
    def coerce_int_list(value):
        return []
    def ids_to_entity_names(entity_ids):
        return []
    def ids_to_entity_records(entity_ids):
        return []
    def get_entity_index_debug(*args, **kwargs):
        return {"load_ok": False, "warning": "search_agent.entity_index import failed"}


class EEInputSchema(BaseModel):
    """维度 EE - 实体间关系证据控制卡。与 AnalyzeAgent.tool_execute_ee 对齐。"""

    target_entities: List[str] = Field(default_factory=list, description="目标实体。为空时分析全局强共现。")

    ee_task: Literal[
        "auto",
        "entity_neighbors",
        "pair_relation",
        "global_pairs",
    ] = Field(
        default="auto",
        description=(
            "EE 任务类型："
            "entity_neighbors=找某实体的伴随讨论实体；"
            "pair_relation=判断两个给定实体之间有无关系；"
            "global_pairs=在给定范围内发现强关系实体对；"
            "auto=根据 target_entities 数量和样本状态自动判断。"
        ),
    )

    entity_pair: List[str] = Field(
        default_factory=list,
        description="pair_relation 模式下的两个实体。为空时可从 target_entities 前两个实体推断。"
    )

    sample_scope_policy: Literal[
        "auto",
        "use_current_cache",
        "refetch_broad_sample",
    ] = Field(
        default="auto",
        description=(
            "EE 使用哪个数据池："
            "use_current_cache=直接用当前 reviews_mother_board；"
            "refetch_broad_sample=重新拉宽语料；"
            "auto=根据 ee_task 和当前样本是否 target-filtered 自动判断。"
        ),
    )

    fallback_search_query: str = Field(default="Steam评论数据")
    fallback_filter_query: str = Field(default="筛选所有评论")

    pmi_threshold: float = Field(default=2.0)
    min_cooccurrence: int = Field(default=2)
    top_k_pairs: int = Field(default=5)

    time_mode: str = Field(default="none")
    start_time_days_ago: Optional[int] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    start_timestamp: Optional[int] = None
    end_timestamp: Optional[int] = None

    use_llm_relation_summary: bool = Field(default=True)

    association_mode: Literal["auto", "pmi", "conditional", "both"] = Field(
        default="auto",
        description="底层关联算法模式。通常由 ee_task 自动决定。"
    )

    conditional_min_support_rate: float = Field(default=0.0)

def _extract_local_context_for_terms(text: str, terms: List[str], window: int = 100) -> Dict[str, Any]:
    text = str(text or "")
    hits = []

    for term in terms:
        if not term:
            continue

        start = text.find(term)
        while start != -1:
            left = max(0, start - window)
            right = min(len(text), start + len(term) + window)

            hits.append({
                "term": term,
                "local_context": text[left:right],
            })

            start = text.find(term, start + len(term))

    return {
        "hit_count": len(hits),
        "hits": hits[:5],
    }


def _pair_supporting_review_evidence(
    df: pd.DataFrame,
    entity_a: str,
    entity_b: str,
    top_n: int = 3,
) -> List[Dict[str, Any]]:
    if df.empty or "row_aligned_entities" not in df.columns:
        return []

    def has_pair(values):
        return isinstance(values, list) and entity_a in values and entity_b in values

    sub = df[df["row_aligned_entities"].apply(has_pair)].copy()
    if sub.empty:
        return []

    if "votes_up" in sub.columns:
        sub["votes_up"] = pd.to_numeric(sub["votes_up"], errors="coerce").fillna(0)
        sub = sub.sort_values(by="votes_up", ascending=False)

    evidence = []
    for _, row in sub.head(top_n).iterrows():
        original_text = str(row.get("original_text") or "")
        enhanced_text = str(row.get("enhanced_text") or "")
        display_text = original_text or enhanced_text or str(row.get("llm_context") or "")

        original_context_a = _extract_local_context_for_terms(original_text, [entity_a])
        original_context_b = _extract_local_context_for_terms(original_text, [entity_b])
        enhanced_context_a = _extract_local_context_for_terms(enhanced_text, [entity_a])
        enhanced_context_b = _extract_local_context_for_terms(enhanced_text, [entity_b])

        original_pair_hit = original_context_a.get("hit_count", 0) > 0 and original_context_b.get("hit_count", 0) > 0
        enhanced_pair_hit = enhanced_context_a.get("hit_count", 0) > 0 and enhanced_context_b.get("hit_count", 0) > 0

        if original_pair_hit:
            relation = "original_text_cooccurrence_context_not_causal"
            usage_allowed = True
            explanation = "原文同时命中两个实体，可作为评论语境共现证据，但不能证明因果。"
        elif enhanced_pair_hit:
            relation = "enhanced_text_cooccurrence_candidate_not_original_span"
            usage_allowed = False
            explanation = "增强文本同时命中两个实体，但原文未同时确认两个实体 span，只能作为候选共现线索。"
        else:
            relation = "row_aligned_cooccurrence_candidate_not_original_span"
            usage_allowed = False
            explanation = "row_aligned_entities 同时包含两个实体，但原文/增强文本未同时提供可展示 span，只能作为候选共现线索。"

        evidence.append({
            "review_id": row.get("id", None),
            "votes_up": int(row.get("votes_up", 0) or 0),
            "review_recommendation": (
                "positive_game_review"
                if bool(row.get("is_positive", False))
                else "negative_game_review"
            ),
            "matched_entities": [entity_a, entity_b],
            "entity_local_contexts": {
                entity_a: {
                    "original_text": original_context_a,
                    "enhanced_text": enhanced_context_a,
                },
                entity_b: {
                    "original_text": original_context_b,
                    "enhanced_text": enhanced_context_b,
                },
            },
            "entity_claim_relation": relation,
            "evidence_usage_allowed_for_relation_claim": usage_allowed,
            "claim_relation_detail": {
                "relation": relation,
                "explanation": explanation,
                "row_alignment_source": row.get("row_alignment_source", None),
            },
            "safe_interpretation": (
                "该评论最多只能作为共现语境证据；不能证明两个实体存在因果关系。"
                "若只有 enhanced_text/row_aligned_entities 命中而原文无 span，只能作为候选线索。"
            ),
            "raw_text_excerpt": display_text[:320],
            "enhanced_text_excerpt": enhanced_text[:320] if enhanced_text else "",
        })

    return evidence

def _safe_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, default=str)


def _ensure_row_aligned_entities_from_ids(df: pd.DataFrame) -> pd.DataFrame:
    """Restore row_aligned_entities from precomputed aligned_entity_ids.

    Runtime EP/EE should not batch-call entity_alignment on comments anymore.
    """
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return df
    if "aligned_entity_ids" not in df.columns:
        return df

    # If row_aligned_entities is absent, or present but fully empty while raw IDs exist, rebuild it.
    should_rebuild = "row_aligned_entities" not in df.columns
    if not should_rebuild and "row_aligned_entities" in df.columns:
        try:
            rows_with_entities = int(df["row_aligned_entities"].apply(lambda x: isinstance(x, list) and len(x) > 0).sum())
            rows_with_ids = int(df["aligned_entity_ids"].apply(lambda x: bool(coerce_int_list(x))).sum())
            should_rebuild = rows_with_entities == 0 and rows_with_ids > 0
        except Exception:
            should_rebuild = False

    if not should_rebuild:
        return df

    df = df.copy()
    df["row_aligned_entity_ids"] = df["aligned_entity_ids"].apply(coerce_int_list)
    df["row_aligned_entities"] = df["row_aligned_entity_ids"].apply(ids_to_entity_names)
    df["row_aligned_entity_records"] = df["row_aligned_entity_ids"].apply(ids_to_entity_records)
    df["row_alignment_source"] = "precomputed_aligned_entity_ids"
    return df


def _ensure_reviews_table(search_agent_instance: Any, dataframe_cache: Dict[str, Any], params: EEInputSchema) -> Tuple[pd.DataFrame, List[str]]:
    warnings: List[str] = []
    df = dataframe_cache.get("reviews_mother_board")

    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        warnings.append("reviews_mother_board 缺失，已触发 player_profile 自愈检索。")
        profile_config = PlayerProfileInputSchema(
            search_query=params.fallback_search_query,
            filter_query=params.fallback_filter_query,
            get_sum=True,
            hot_degree=True,
            positive_ratio=True,
            player_degree=True,
            keyword_terms=[],
            search_mode="auto",
            vector_search_text=None,
            vector_distance_threshold=None,
            return_fields=[
                "id", "original_text", "enhanced_text", "aligned_entity_ids",
                "playtime_forever", "votes_up", "is_positive", "date_formatted",
                "created_time", "weighted_score",
            ],
            time_mode=params.time_mode,
            start_time_days_ago=params.start_time_days_ago,
            start_date=params.start_date,
            end_date=params.end_date,
            start_timestamp=params.start_timestamp,
            end_timestamp=params.end_timestamp,
        )
        df, _ = run_player_profile_engine(search_agent_instance, profile_config)
        dataframe_cache["reviews_mother_board"] = df

    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return pd.DataFrame(), warnings + ["自愈后仍无评论样本。"]

    df = _ensure_row_aligned_entities_from_ids(df)

    if "row_aligned_entities" not in df.columns:
        df = df.copy()
        df["row_aligned_entities"] = [[] for _ in range(len(df))]
        df["row_alignment_source"] = "missing_precomputed_aligned_entity_ids"
        warnings.append(
            "评论表缺少 row_aligned_entities/aligned_entity_ids；"
            "EE 不再现场执行 entity_alignment，因此实体共现结果可能为空。"
        )
    elif "row_alignment_source" not in df.columns:
        df = df.copy()
        df["row_alignment_source"] = "precomputed_or_unknown"

    review_col = "enhanced_text" if "enhanced_text" in df.columns else "original_text" if "original_text" in df.columns else None
    if "llm_context" not in df.columns and review_col is not None:
        df = df.copy()
        df["llm_context"] = df[review_col].astype(str).str.slice(0, 400)

    dataframe_cache["reviews_mother_board"] = df
    return df, warnings


def _compute_pmi_pairs(df: pd.DataFrame, params: EEInputSchema) -> List[Dict[str, Any]]:
    total_docs = len(df)
    if total_docs == 0 or "row_aligned_entities" not in df.columns:
        return []

    unary_counts: Dict[str, int] = {}
    pair_counts: Dict[Tuple[str, str], int] = {}
    target_set = set(params.target_entities or [])

    for row_entities in df["row_aligned_entities"]:
        if not isinstance(row_entities, list):
            continue
        unique_entities = sorted({str(x) for x in row_entities if x})
        for ent in unique_entities:
            unary_counts[ent] = unary_counts.get(ent, 0) + 1
        if len(unique_entities) < 2:
            continue
        for i in range(len(unique_entities)):
            for j in range(i + 1, len(unique_entities)):
                a, b = unique_entities[i], unique_entities[j]
                if target_set and a not in target_set and b not in target_set:
                    continue
                pair_counts[(a, b)] = pair_counts.get((a, b), 0) + 1

    pairs: List[Dict[str, Any]] = []
    for (a, b), co_count in pair_counts.items():
        if co_count < params.min_cooccurrence:
            continue
        p_a = unary_counts.get(a, 0) / total_docs
        p_b = unary_counts.get(b, 0) / total_docs
        p_ab = co_count / total_docs
        if p_a <= 0 or p_b <= 0 or p_ab <= 0:
            continue
        pmi = math.log2(p_ab / (p_a * p_b))
        if pmi >= params.pmi_threshold:
            pairs.append(
                {
                    "entity_A": a,
                    "entity_B": b,
                    "cooccurrence_count": int(co_count),
                    "pmi": round(float(pmi), 3),
                    "entity_A_doc_count": int(unary_counts.get(a, 0)),
                    "entity_B_doc_count": int(unary_counts.get(b, 0)),
                    "total_review_count": int(total_docs),
                    "cooccurrence_scope": "row_aligned_entities",
                    "cooccurrence_scope_note": (
                        "PMI 基于 row_aligned_entities 计算；若 row_aligned_entities 来自 enhanced_text 现场对齐，"
                        "该结果只能视为增强实体共现线索，仍需 supporting_review_evidence 查看原文 span。"
                    ),
                }
            )

    return sorted(pairs, key=lambda x: (x["pmi"], x["cooccurrence_count"]), reverse=True)[: max(1, params.top_k_pairs)]

def _dedupe_keep_order(values: List[Any]) -> List[str]:
    seen = set()
    output = []
    for value in values:
        value = str(value or "").strip()
        if not value or value in seen:
            continue
        seen.add(value)
        output.append(value)
    return output


def _get_profile_retrieval_policy(
    df: pd.DataFrame,
    dataframe_cache: Dict[str, Any],
) -> Dict[str, Any]:
    """
    尽量从 df.attrs / cache 中取 player_profile 的 retrieval_policy。
    不同版本 player_profile 可能存在不同存放位置，所以这里做兼容。
    """
    candidates: List[Any] = []

    if isinstance(df, pd.DataFrame):
        candidates.append(df.attrs.get("retrieval_policy"))

        profile_summary = df.attrs.get("profile_summary") or {}
        if isinstance(profile_summary, dict):
            candidates.append(profile_summary.get("retrieval_policy"))

    for key in [
        "retrieval_policy",
        "profile_retrieval_policy",
        "player_profile_retrieval_policy",
    ]:
        candidates.append(dataframe_cache.get(key))

    profile_summary = dataframe_cache.get("profile_summary") or {}
    if isinstance(profile_summary, dict):
        candidates.append(profile_summary.get("retrieval_policy"))

    for item in candidates:
        if isinstance(item, dict) and item:
            return item

    return {}


def _is_target_filtered_sample(
    df: pd.DataFrame,
    dataframe_cache: Dict[str, Any],
    params: EEInputSchema,
) -> bool:
    """
    判断当前 reviews_mother_board 是否已经是目标实体过滤后的候选样本。

    如果是 entity_enhanced + keyword_terms 命中 enhanced_text，
    则说明样本池已经被目标实体锚定，不适合再做 target-other PMI。
    """
    policy = _get_profile_retrieval_policy(df, dataframe_cache)

    search_mode = str(policy.get("search_mode") or "").strip()
    keyword_terms = policy.get("keyword_terms") or []
    keyword_fields = policy.get("keyword_match_fields") or []

    target_set = set(str(x) for x in params.target_entities or [] if x)

    if search_mode == "entity_enhanced" and keyword_terms:
        if not target_set:
            return True

        keyword_set = set(str(x) for x in keyword_terms if x)
        if keyword_set & target_set:
            return True

        # 如果只有一个 target，也可认为该批样本是 target candidate set
        if len(target_set) == 1 and keyword_fields:
            return True

    return False

def _infer_ee_task(
    params: EEInputSchema,
    df: pd.DataFrame,
    dataframe_cache: Dict[str, Any],
) -> str:
    if params.ee_task != "auto":
        return params.ee_task

    pair = _normalize_entity_pair(params)
    if len(pair) == 2:
        return "pair_relation"

    if len(params.target_entities or []) == 1:
        return "entity_neighbors"

    return "global_pairs"


def _normalize_entity_pair(params: EEInputSchema) -> List[str]:
    pair = _dedupe_keep_order(params.entity_pair or [])

    if len(pair) >= 2:
        return pair[:2]

    targets = _dedupe_keep_order(params.target_entities or [])
    if len(targets) >= 2:
        return targets[:2]

    return []

def _should_refetch_broad_sample(
    task: str,
    params: EEInputSchema,
    df: pd.DataFrame,
    dataframe_cache: Dict[str, Any],
) -> bool:
    if params.sample_scope_policy == "refetch_broad_sample":
        return True

    if params.sample_scope_policy == "use_current_cache":
        return False

    target_filtered = _is_target_filtered_sample(df, dataframe_cache, params)

    # global_pairs 必须宽语料；如果当前是目标实体样本，需要重拉
    if task == "global_pairs" and target_filtered:
        return True

    # pair_relation 如果想要 both/pmi 且当前样本只按 A 过滤，也建议重拉宽样本
    if task == "pair_relation" and params.association_mode in {"pmi", "both"} and target_filtered:
        return True

    return False


def _refetch_broad_reviews_table(
    search_agent_instance: Any,
    dataframe_cache: Dict[str, Any],
    params: EEInputSchema,
) -> Tuple[pd.DataFrame, List[str]]:
    warnings: List[str] = []

    warnings.append(
        "EE 已按 sample_scope_policy 重新拉取宽语料；本次样本不按 target_entities 做 entity_enhanced 过滤。"
    )

    profile_config = PlayerProfileInputSchema(
        search_query=params.fallback_search_query or "",
        filter_query=params.fallback_filter_query or "筛选所有评论",
        get_sum=True,
        hot_degree=True,
        positive_ratio=True,
        player_degree=True,

        # 关键：宽语料不能带目标实体 keyword_terms
        keyword_terms=[],
        search_mode="auto",
        vector_search_text=None,
        vector_distance_threshold=None,

        time_mode=params.time_mode,
        start_time_days_ago=params.start_time_days_ago,
        start_date=params.start_date,
        end_date=params.end_date,
        start_timestamp=params.start_timestamp,
        end_timestamp=params.end_timestamp,
    )

    df, _ = run_player_profile_engine(search_agent_instance, profile_config)

    dataframe_cache["ee_broad_reviews_mother_board"] = df

    return df, warnings


def _extract_row_entities(values: Any) -> List[str]:
    if isinstance(values, list):
        return _dedupe_keep_order(values)
    if isinstance(values, tuple) or isinstance(values, set):
        return _dedupe_keep_order(list(values))
    if values:
        return _dedupe_keep_order([values])
    return []


def _compute_conditional_entity_associations(
    df: pd.DataFrame,
    params: EEInputSchema,
    dataframe_cache: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """
    在目标实体过滤样本上计算：
        P(other_entity | target_entity_candidate_sample)

    注意：
    - 这不是 PMI。
    - 这不证明机制关系或因果。
    - 当样本来自 entity_enhanced 检索时，target_entity 是 query anchor。
    """
    if df.empty or "row_aligned_entities" not in df.columns:
        return []

    target_entities = _dedupe_keep_order(params.target_entities or [])
    target_set = set(target_entities)

    if not target_set:
        return []

    target_filtered = _is_target_filtered_sample(df, dataframe_cache, params)

    counts: Dict[str, int] = {}
    target_rows = 0
    rows_with_any_entity = 0

    for _, row in df.iterrows():
        row_entities = _extract_row_entities(row.get("row_aligned_entities"))
        if row_entities:
            rows_with_any_entity += 1

        row_entity_set = set(row_entities)

        # 如果当前 df 已经是目标实体候选样本，则每一行都算 target candidate row。
        # 否则只统计 row_aligned_entities 里实际包含 target 的行。
        if target_filtered:
            is_target_row = True
        else:
            is_target_row = bool(row_entity_set & target_set)

        if not is_target_row:
            continue

        target_rows += 1

        for ent in row_entities:
            if ent in target_set:
                continue
            counts[ent] = counts.get(ent, 0) + 1

    if target_rows == 0:
        return []

    rows: List[Dict[str, Any]] = []

    for ent, co_count in counts.items():
        support_rate = co_count / target_rows

        if co_count < params.min_cooccurrence:
            continue

        if support_rate < params.conditional_min_support_rate:
            continue

        rows.append({
            "entity": ent,
            "cooccurrence_count": int(co_count),
            "target_sample_size": int(target_rows),
            "support_rate_given_target": round(float(support_rate), 4),
            "rows_with_any_aligned_entity": int(rows_with_any_entity),
            "association_type": "conditional_cooccurrence_not_causal",
            "association_scope": (
                "target_filtered_candidate_sample"
                if target_filtered
                else "rows_with_explicit_target_in_row_aligned_entities"
            ),
            "safe_interpretation": (
                "该指标表示目标实体候选样本中其他实体的条件共现率，"
                "不能解释为因果、机制联动或玩家共识。"
            ),
        })

    return sorted(
        rows,
        key=lambda x: (x["cooccurrence_count"], x["support_rate_given_target"]),
        reverse=True,
    )[: max(1, params.top_k_pairs)]


def _conditional_supporting_review_evidence(
    df: pd.DataFrame,
    target_entity: str,
    other_entity: str,
    target_filtered: bool,
    top_n: int = 3,
) -> List[Dict[str, Any]]:
    """
    conditional 模式下的评论证据。
    如果 target_filtered=True，只要求 row_aligned_entities 命中 other_entity；
    target_entity 作为 query anchor 处理。
    """
    if df.empty or "row_aligned_entities" not in df.columns:
        return []

    def has_other(values: Any) -> bool:
        ents = set(_extract_row_entities(values))
        if target_filtered:
            return other_entity in ents
        return target_entity in ents and other_entity in ents

    sub = df[df["row_aligned_entities"].apply(has_other)].copy()

    if sub.empty:
        return []

    if "votes_up" in sub.columns:
        sub["votes_up"] = pd.to_numeric(sub["votes_up"], errors="coerce").fillna(0)
        sub = sub.sort_values(by="votes_up", ascending=False)

    evidence: List[Dict[str, Any]] = []

    for _, row in sub.head(top_n).iterrows():
        original_text = str(row.get("original_text") or "")
        enhanced_text = str(row.get("enhanced_text") or "")
        display_text = original_text or enhanced_text or str(row.get("llm_context") or "")

        original_target_ctx = _extract_local_context_for_terms(original_text, [target_entity])
        original_other_ctx = _extract_local_context_for_terms(original_text, [other_entity])
        enhanced_target_ctx = _extract_local_context_for_terms(enhanced_text, [target_entity])
        enhanced_other_ctx = _extract_local_context_for_terms(enhanced_text, [other_entity])

        original_pair_hit = (
            original_target_ctx.get("hit_count", 0) > 0
            and original_other_ctx.get("hit_count", 0) > 0
        )
        enhanced_pair_hit = (
            enhanced_target_ctx.get("hit_count", 0) > 0
            and enhanced_other_ctx.get("hit_count", 0) > 0
        )

        if original_pair_hit:
            relation = "original_text_conditional_cooccurrence_context_not_causal"
            usage_allowed = True
            explanation = "原文同时命中目标实体和共现实体，可作为评论语境共现证据，但不能证明因果。"
        elif enhanced_pair_hit:
            relation = "enhanced_text_conditional_cooccurrence_candidate_not_original_span"
            usage_allowed = False
            explanation = "增强文本同时命中目标实体和共现实体，但原文未同时确认 span，只能作为候选线索。"
        else:
            relation = "row_aligned_conditional_cooccurrence_candidate_not_original_span"
            usage_allowed = False
            explanation = "row_aligned_entities 命中共现实体；目标实体来自 query anchor 或增强召回，只能作为候选条件共现线索。"

        evidence.append({
            "review_id": row.get("id", None),
            "votes_up": int(row.get("votes_up", 0) or 0),
            "review_recommendation": (
                "positive_game_review"
                if bool(row.get("is_positive", False))
                else "negative_game_review"
            ),
            "target_entity": target_entity,
            "co_mentioned_entity": other_entity,
            "entity_local_contexts": {
                target_entity: {
                    "original_text": original_target_ctx,
                    "enhanced_text": enhanced_target_ctx,
                },
                other_entity: {
                    "original_text": original_other_ctx,
                    "enhanced_text": enhanced_other_ctx,
                },
            },
            "entity_claim_relation": relation,
            "evidence_usage_allowed_for_relation_claim": usage_allowed,
            "claim_relation_detail": {
                "relation": relation,
                "explanation": explanation,
                "row_alignment_source": row.get("row_alignment_source", None),
                "target_filtered_query_anchor": target_filtered,
            },
            "safe_interpretation": (
                "该评论最多只能作为条件共现语境证据；不能证明两个实体存在因果关系。"
            ),
            "raw_text_excerpt": display_text[:320],
            "enhanced_text_excerpt": enhanced_text[:320] if enhanced_text else "",
        })

    return evidence


def _graph_pair_evidence(neo4j_driver: Any, a: str, b: str) -> Dict[str, Any]:
    if neo4j_driver is None:
        return {"status": "degraded", "msg": "未注入 Neo4j driver。", "source": "neo4j"}
    try:
        if hasattr(neo4j_driver, "query_relationship_between_entities_structured"):
            return neo4j_driver.query_relationship_between_entities_structured(a, b)
        if hasattr(neo4j_driver, "query_relationship_between_entities"):
            text = neo4j_driver.query_relationship_between_entities(a, b)
            return {"status": "text_only", "relationship_text": text, "source": "neo4j"}
        return {"status": "degraded", "msg": "Neo4j driver 缺少关系查询接口。", "source": "neo4j"}
    except Exception as exc:
        return {"status": "error", "error": str(exc), "source": "neo4j"}


def _graph_neighborhood(neo4j_driver: Any, entity: str, limit: int = 10) -> Dict[str, Any]:
    if neo4j_driver is None or not hasattr(neo4j_driver, "query_entity_neighborhood"):
        return {"status": "degraded", "msg": "未提供 query_entity_neighborhood。", "source": "neo4j"}
    try:
        return neo4j_driver.query_entity_neighborhood(entity, depth=1, limit=limit)
    except Exception as exc:
        return {"status": "error", "error": str(exc), "source": "neo4j"}


def _llm_relation_summary(llm_instance: Any, pair_payload: Dict[str, Any]) -> str:
    if llm_instance is None:
        return "未启用 LLM 关系摘要。"
    prompt = (
        "你是游戏舆情证据整理员。请基于 PMI 共现与知识图谱结果，输出不超过 80 字的机制语境摘要。\n"
        "严禁说共现证明因果；只能说玩家讨论中经常连带提及、图谱是否支持机制关联。\n\n"
        f"证据包: {_safe_json(pair_payload)}"
    )
    try:
        resp = llm_instance.invoke(prompt)
        return getattr(resp, "content", str(resp)).strip()
    except Exception as exc:
        return f"LLM 摘要失败：{exc}"



# ----------------------------------------------------------------------
# EE high-level task runners
# ----------------------------------------------------------------------

def _compute_pair_relation_stats(
    df: pd.DataFrame,
    entity_a: str,
    entity_b: str,
) -> Dict[str, Any]:
    """Compute direct A-B cooccurrence stats on the current row_aligned_entities scope."""
    total_docs = int(len(df))

    if df.empty or "row_aligned_entities" not in df.columns:
        return {
            "total_docs": total_docs,
            "entity_A_doc_count": 0,
            "entity_B_doc_count": 0,
            "cooccurrence_count": 0,
            "cooccurrence_rate": 0.0,
            "pmi": None,
            "stats_scope": "row_aligned_entities_on_current_sample",
        }

    a_count = 0
    b_count = 0
    ab_count = 0

    for values in df["row_aligned_entities"]:
        ents = set(_extract_row_entities(values))
        has_a = entity_a in ents
        has_b = entity_b in ents
        if has_a:
            a_count += 1
        if has_b:
            b_count += 1
        if has_a and has_b:
            ab_count += 1

    pmi = None
    if total_docs > 0 and a_count > 0 and b_count > 0 and ab_count > 0:
        p_a = a_count / total_docs
        p_b = b_count / total_docs
        p_ab = ab_count / total_docs
        pmi = round(float(math.log2(p_ab / (p_a * p_b))), 3)

    return {
        "total_docs": total_docs,
        "entity_A_doc_count": int(a_count),
        "entity_B_doc_count": int(b_count),
        "cooccurrence_count": int(ab_count),
        "cooccurrence_rate": round(ab_count / total_docs, 4) if total_docs else 0.0,
        "pmi": pmi,
        "stats_scope": "row_aligned_entities_on_current_sample",
        "safe_interpretation": (
            "该统计只表示两个实体在当前评论样本的 row_aligned_entities 中共同出现；"
            "不能证明因果、机制联动或玩家共识。"
        ),
    }

from collections import Counter

def _debug_row_aligned_entities(
    df: pd.DataFrame,
    target_entities: List[str],
    sample_n: int = 5,
) -> Dict[str, Any]:
    target_set = set(str(x) for x in target_entities or [] if x)

    counter = Counter()
    rows_with_any = 0
    rows_with_non_target = 0
    sample_rows = []

    if df.empty or "row_aligned_entities" not in df.columns:
        return {
            "has_row_aligned_entities_column": False,
            "row_count": int(len(df)),
        }

    for idx, row in df.iterrows():
        ents = row.get("row_aligned_entities")

        if isinstance(ents, list):
            clean_ents = [str(x) for x in ents if x]
        else:
            clean_ents = []

        if clean_ents:
            rows_with_any += 1

        non_target = [x for x in clean_ents if x not in target_set]

        if non_target:
            rows_with_non_target += 1

        counter.update(clean_ents)

        if len(sample_rows) < sample_n:
            sample_rows.append({
                "row_index": int(idx) if isinstance(idx, int) else str(idx),
                "review_id": row.get("id", None),
                "aligned_entity_ids_raw": repr(row.get("aligned_entity_ids", None)),
                "aligned_entity_ids_type": type(row.get("aligned_entity_ids", None)).__name__,
                "coerced_entity_ids": coerce_int_list(row.get("aligned_entity_ids", None)),
                "row_aligned_entities": clean_ents,
                "original_text_excerpt": str(row.get("original_text") or "")[:160],
                "enhanced_text_excerpt": str(row.get("enhanced_text") or "")[:160],
            })

    return {
        "has_row_aligned_entities_column": True,
        "row_count": int(len(df)),
        "rows_with_any_entity": int(rows_with_any),
        "rows_with_non_target_entity": int(rows_with_non_target),
        "top_entities": [
            {"entity": ent, "doc_count": int(count)}
            for ent, count in counter.most_common(20)
        ],
        "sample_rows": sample_rows,
    }


def _run_entity_neighbors_task(
    df: pd.DataFrame,
    dataframe_cache: Dict[str, Any],
    params: EEInputSchema,
    warnings: List[str],
    neo4j_driver: Any,
) -> Dict[str, Any]:
    """Answer: what other entities are discussed together with target entity?"""
    target_entities = _dedupe_keep_order(params.target_entities or [])

    if not target_entities:
        return {
            "tool_name": "tool_execute_ee",
            "ee_task": "entity_neighbors",
            "status": "no_target_entity",
            "warnings": warnings + ["entity_neighbors 需要一个目标实体。"],
            "evidence_level": 0,
            "safe_interpretation": "没有目标实体，不能统计伴随实体。",
        }

    target_filtered = _is_target_filtered_sample(df, dataframe_cache, params)
    target_entity = target_entities[0]

    row_alignment_debug = _debug_row_aligned_entities(
        df=df,
        target_entities=target_entities,
    )
    entity_index_debug = get_entity_index_debug(sample_terms=target_entities)

    # If a large sample has zero aligned entities, this is a data pipeline failure, not a statistical no-neighbor result.
    if int(row_alignment_debug.get("row_count", 0) or 0) >= 100 and int(row_alignment_debug.get("rows_with_any_entity", 0) or 0) == 0:
        return {
            "tool_name": "tool_execute_ee",
            "ee_task": "entity_neighbors",
            "status": "row_alignment_failed",
            "target_entities": target_entities,
            "sample_size": int(len(df)),
            "sample_scope": (
                "target_filtered_candidate_sample"
                if target_filtered
                else "rows_with_explicit_target_in_row_aligned_entities"
            ),
            "conditional_associations": [],
            "warnings": warnings + [
                "样本量充足但 row_aligned_entities 全为空；疑似 aligned_entity_ids 未回写、未返回或 entity_index.csv 映射失败。",
                "该结果不能解释为‘没有伴随实体’，只能解释为预计算实体链路不可用。",
            ],
            "evidence_level": 0,
            "safe_interpretation": (
                "EE 未读取到有效 row_aligned_entities，无法支持实体共现结论；"
                "不得据此写成目标实体没有共现对象。"
            ),
            "entity_alignment_runtime_debug": {
                "runtime_mode": ENTITY_ALIGNMENT_RUNTIME_MODE,
                "note": ENTITY_ALIGNMENT_RUNTIME_NOTE,
            },
            "entity_index_debug": entity_index_debug,
            "row_alignment_debug": row_alignment_debug,
        }

    associations = _compute_conditional_entity_associations(
        df=df,
        params=params,
        dataframe_cache=dataframe_cache,
    )

    for item in associations:
        other = item.get("entity")
        item["supporting_review_evidence"] = _conditional_supporting_review_evidence(
            df=df,
            target_entity=target_entity,
            other_entity=other,
            target_filtered=target_filtered,
            top_n=3,
        )
        item["graph_relation"] = _graph_pair_evidence(neo4j_driver, target_entity, other)

    return {
        "tool_name": "tool_execute_ee",
        "ee_task": "entity_neighbors",
        "status": "success" if associations else "no_entity_neighbors",
        "target_entities": target_entities,
        "sample_size": int(len(df)),
        "sample_scope": (
            "target_filtered_candidate_sample"
            if target_filtered
            else "rows_with_explicit_target_in_row_aligned_entities"
        ),
        "min_cooccurrence": params.min_cooccurrence,
        "conditional_min_support_rate": params.conditional_min_support_rate,
        "conditional_associations": associations,
        "warnings": warnings + ([] if associations else ["未发现达到阈值的伴随实体。"]),
        "evidence_level": 2 if associations else 1,
        "safe_interpretation": (
            "该结果回答“目标实体和哪些实体一起被讨论”。"
            "conditional_associations 是条件共现率，不是 PMI，也不能证明因果、机制联动或玩家共识。"
        ),
        "entity_alignment_runtime_debug": {
            "runtime_mode": ENTITY_ALIGNMENT_RUNTIME_MODE,
            "note": ENTITY_ALIGNMENT_RUNTIME_NOTE,
        },
        "entity_index_debug": entity_index_debug,
        "row_alignment_debug": row_alignment_debug,
    }


def _run_pair_relation_task(
    df: pd.DataFrame,
    dataframe_cache: Dict[str, Any],
    params: EEInputSchema,
    warnings: List[str],
    neo4j_driver: Any,
    llm_instance: Any,
) -> Dict[str, Any]:
    """Answer: whether two given entities have graph/review relation signals."""
    pair = _normalize_entity_pair(params)

    if len(pair) != 2:
        return {
            "tool_name": "tool_execute_ee",
            "ee_task": "pair_relation",
            "status": "no_entity_pair",
            "warnings": warnings + ["pair_relation 需要两个实体。"],
            "evidence_level": 0,
            "safe_interpretation": "没有两个标准实体，不能判断实体对关系。",
        }

    a, b = pair[0], pair[1]
    review_stats = _compute_pair_relation_stats(df, a, b)
    graph_relation = _graph_pair_evidence(neo4j_driver, a, b)
    supporting = _pair_supporting_review_evidence(df=df, entity_a=a, entity_b=b, top_n=3)

    graph_status = str((graph_relation or {}).get("status", "")).lower()
    graph_has_signal = graph_status in {"success", "text_only", "ok", "found"}
    review_has_signal = review_stats.get("cooccurrence_count", 0) >= params.min_cooccurrence

    if graph_has_signal and review_has_signal:
        status = "graph_and_review_relation_signal"
        evidence_level = 3
    elif graph_has_signal:
        status = "graph_relation_signal_only"
        evidence_level = 2
    elif review_has_signal:
        status = "review_cooccurrence_signal_only"
        evidence_level = 2
    else:
        status = "no_relation_signal"
        evidence_level = 1

    payload = {
        "tool_name": "tool_execute_ee",
        "ee_task": "pair_relation",
        "status": status,
        "entity_pair": [a, b],
        "sample_size": int(len(df)),
        "review_relation_stats": review_stats,
        "graph_relation": graph_relation,
        "supporting_review_evidence": supporting,
        "warnings": warnings,
        "evidence_level": evidence_level,
        "safe_interpretation": (
            "该结果用于回答两个给定实体之间是否存在关系线索。"
            "graph_relation 代表知识图谱机制关系；review_relation_stats 代表评论共现线索。"
            "二者都不能直接证明因果；若评论证据没有 original_text 双实体 span，只能作为候选线索。"
        ),
    }

    if params.use_llm_relation_summary:
        payload["llm_relation_summary"] = _llm_relation_summary(llm_instance, payload)

    return payload


def _run_global_pairs_task(
    df: pd.DataFrame,
    dataframe_cache: Dict[str, Any],
    params: EEInputSchema,
    warnings: List[str],
    neo4j_driver: Any,
    llm_instance: Any,
) -> Dict[str, Any]:
    """Answer: which entity pairs have strong relation/cooccurrence signals in the given broad scope?"""
    pairs = _compute_pmi_pairs(df, params)
    pair_evidence: List[Dict[str, Any]] = []

    for pair in pairs:
        a, b = pair["entity_A"], pair["entity_B"]
        combined = {
            **pair,
            "graph_relation": _graph_pair_evidence(neo4j_driver, a, b),
            "supporting_review_evidence": _pair_supporting_review_evidence(
                df=df,
                entity_a=a,
                entity_b=b,
                top_n=3,
            ),
            "safe_claim": (
                "PMI/共现说明玩家评论语境中的连带讨论；"
                "Neo4j 路径仅说明机制图谱关联，不证明舆情因果。"
            ),
        }
        if params.use_llm_relation_summary:
            combined["llm_relation_summary"] = _llm_relation_summary(llm_instance, combined)
        pair_evidence.append(combined)

    return {
        "tool_name": "tool_execute_ee",
        "ee_task": "global_pairs",
        "status": "success" if pair_evidence else "no_global_pairs",
        "target_entities": params.target_entities,
        "sample_size": int(len(df)),
        "sample_scope": "broad_or_current_scope_for_pmi",
        "pmi_threshold": params.pmi_threshold,
        "min_cooccurrence": params.min_cooccurrence,
        "pmi_pairs": pair_evidence,
        "warnings": warnings + ([] if pair_evidence else ["当前范围内未发现达到阈值的 PMI 强共现实体对。"]),
        "evidence_level": 2 if pair_evidence else 1,
        "safe_interpretation": (
            "该结果回答“给定范围内有哪些实体对关系较强”。"
            "PMI 适合宽语料中的强共现发现，不能解释为因果或机制证明。"
        ),
    }


def run_ee_workflow(
    search_agent_instance: Any,
    dataframe_cache: Dict[str, Any],
    params: EEInputSchema,
    llm_instance: Any,
    neo4j_driver: Any = None,
) -> str:
    """EE 工作流主入口。返回 JSON 字符串证据包。"""
    df, warnings = _ensure_reviews_table(search_agent_instance, dataframe_cache, params)
    if df.empty:
        payload = {
            "tool_name": "tool_execute_ee",
            "status": "no_data",
            "target_entities": params.target_entities,
            "warnings": warnings,
            "evidence_level": 0,
            "safe_interpretation": "没有有效评论样本，不能进行实体关系分析。",
        }
        dataframe_cache["ee_last_result"] = payload
        return _safe_json(payload)

    task = _infer_ee_task(params, df, dataframe_cache)

    # Some EE tasks require a broad sample. If current reviews_mother_board is a
    # target-filtered entity sample, refetch a broader sample before running PMI.
    if _should_refetch_broad_sample(task, params, df, dataframe_cache):
        broad_df, broad_warnings = _refetch_broad_reviews_table(
            search_agent_instance,
            dataframe_cache,
            params,
        )
        if isinstance(broad_df, pd.DataFrame) and not broad_df.empty:
            df = broad_df
            warnings.extend(broad_warnings)

            tmp_cache = {"reviews_mother_board": df}
            df, align_warnings = _ensure_reviews_table(
                search_agent_instance,
                tmp_cache,
                params,
            )
            warnings.extend(align_warnings)

    if task == "entity_neighbors":
        payload = _run_entity_neighbors_task(
            df=df,
            dataframe_cache=dataframe_cache,
            params=params,
            warnings=warnings,
            neo4j_driver=neo4j_driver,
        )
    elif task == "pair_relation":
        payload = _run_pair_relation_task(
            df=df,
            dataframe_cache=dataframe_cache,
            params=params,
            warnings=warnings,
            neo4j_driver=neo4j_driver,
            llm_instance=llm_instance,
        )
    elif task == "global_pairs":
        payload = _run_global_pairs_task(
            df=df,
            dataframe_cache=dataframe_cache,
            params=params,
            warnings=warnings,
            neo4j_driver=neo4j_driver,
            llm_instance=llm_instance,
        )
    else:
        payload = {
            "tool_name": "tool_execute_ee",
            "status": "error",
            "ee_task": task,
            "error": f"未知 ee_task={task}",
            "warnings": warnings,
            "evidence_level": 0,
        }

    payload.setdefault("profile_retrieval_policy", _get_profile_retrieval_policy(df, dataframe_cache))
    payload.setdefault("sample_size", int(len(df)))
    payload.setdefault("target_entities", params.target_entities)
    dataframe_cache["ee_last_result"] = payload
    return _safe_json(payload)
