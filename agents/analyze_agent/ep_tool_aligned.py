"""
Aligned EP tool for AnalyzeAgent.

EP = Entity-Player segment and opinion evidence package.
This module intentionally does not query Neo4j directly; graph context belongs to EE/EA.
It can optionally read ee_last_result from dataframe_cache as background, but does not create graph evidence.
"""


from __future__ import annotations
import re
import json
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from pydantic import BaseModel, Field

from agents.analyze_agent.player_profile import PlayerProfileInputSchema, run_player_profile_engine

try:
    from search_agent.entity_index import coerce_int_list, ids_to_entity_names, ids_to_entity_records
except Exception:
    def coerce_int_list(value):
        return []
    def ids_to_entity_names(entity_ids):
        return []
    def ids_to_entity_records(entity_ids):
        return []

try:
    from main_agent.entity_frequency_tool import get_top_entities_from_search_results
except Exception:
    def get_top_entities_from_search_results(search_json_data: Dict[str, Any], top_k: int = 3) -> List[str]:  # type: ignore
        return []


class EPInputSchema(BaseModel):
    """维度 EP - 实体、玩家圈层与观点主题证据控制卡。与 AnalyzeAgent.tool_execute_ep 对齐。"""

    target_entities: List[str] = Field(default_factory=list)
    keyword_terms: List[str] = Field(
        default_factory=list,
        description="实体关键词/别名兜底词，用于文本证据归属。"
    )

    claim_terms: List[str] = Field(
        default_factory=lambda: [
            "数值翻倍",
            "翻倍",
            "太简单",
            "太难",
            "不让额外抽牌",
            "不能抽牌",
            "限制抽牌",
            "大牌组",
            "小卡组",
            "机制",
            "数值",
            "无限",
            "循环",
            "平衡",
            "削弱",
            "教玩家玩游戏",
        ],
        description="需要做实体归属判定的观点短语。"
    )

    local_context_window: int = Field(
        default=120,
        description="实体局部上下文窗口，前后字符数。"
    )

    supporting_evidence_top_n: int = Field(
        default=5,
        description="每个实体最多返回多少条结构化评论证据。"
    )
    demand_type: str = Field(..., description="density_by_segment/sentiment_slice/opinion_contrast/theme_extraction/viral_review_slice，兼容旧值。")
    contrast_dimension: str = Field(default="playtime_tag")
    top_k: int = Field(default=3)
    fallback_search_query: str = Field(default="Steam评论数据")
    fallback_filter_query: str = Field(default="筛选所有评论")
    time_mode: str = Field(default="none")
    start_time_days_ago: Optional[int] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    start_timestamp: Optional[int] = None
    end_timestamp: Optional[int] = None
    min_samples_per_group: int = Field(default=5)
    max_review_chars: int = Field(default=280)


def _safe_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, default=str)


def _ensure_row_aligned_entities_from_ids(df: pd.DataFrame) -> pd.DataFrame:
    """Restore row_aligned_entities from precomputed aligned_entity_ids.

    Runtime EP/EE should not batch-call entity_alignment on comments anymore.
    """
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return df
    if "row_aligned_entities" in df.columns:
        return df
    if "aligned_entity_ids" not in df.columns:
        return df

    df = df.copy()
    df["row_aligned_entity_ids"] = df["aligned_entity_ids"].apply(coerce_int_list)
    df["row_aligned_entities"] = df["row_aligned_entity_ids"].apply(ids_to_entity_names)
    df["row_aligned_entity_records"] = df["row_aligned_entity_ids"].apply(ids_to_entity_records)
    df["row_alignment_source"] = "precomputed_aligned_entity_ids"
    return df


def _normalize_demand_type(value: str) -> str:
    mapping = {
        "density_extraction": "density_by_segment",
        "density_by_segment": "density_by_segment",
        "filter_sentiment": "sentiment_slice",
        "sentiment_slice": "sentiment_slice",
        "cross_contrast": "opinion_contrast",
        "opinion_contrast": "opinion_contrast",
        "theme_extraction": "theme_extraction",
        "viral_review_slice": "viral_review_slice",
    }
    return mapping.get(str(value or "").strip(), "sentiment_slice")


def _ensure_reviews_table(search_agent_instance: Any, dataframe_cache: Dict[str, Any], params: EPInputSchema) -> Tuple[pd.DataFrame, List[str]]:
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

    review_col = "enhanced_text" if "enhanced_text" in df.columns else "original_text" if "original_text" in df.columns else None
    df = _ensure_row_aligned_entities_from_ids(df.copy())

    if "row_aligned_entities" not in df.columns:
        df["row_aligned_entities"] = [[] for _ in range(len(df))]
        df["row_alignment_source"] = "missing_precomputed_aligned_entity_ids"
        warnings.append(
            "评论表缺少 row_aligned_entities/aligned_entity_ids；"
            "EP 不再现场执行 entity_alignment，实体归因只使用文本 span/keyword 证据。"
        )
    elif "row_alignment_source" not in df.columns:
        df["row_alignment_source"] = "precomputed_or_unknown"

    if "llm_context" not in df.columns and review_col is not None:
        df["llm_context"] = df[review_col].astype(str).str.slice(0, params.max_review_chars)
    if "vote_tag" not in df.columns:
        votes = df["votes_up"] if "votes_up" in df.columns else pd.Series([0] * len(df), index=df.index)
        df["vote_tag"] = votes.apply(lambda x: "高赞" if int(x or 0) >= 10 else "普通")
    if "sentiment_tag" not in df.columns:
        if "is_positive" in df.columns:
            df["sentiment_tag"] = df["is_positive"].fillna(False).astype(bool).apply(lambda x: "正面" if x else "负面")
        else:
            df["sentiment_tag"] = "未知"
    dataframe_cache["reviews_mother_board"] = df
    return df, warnings


def _resolve_working_entities(df: pd.DataFrame, params: EPInputSchema, dataframe_cache: Dict[str, Any]) -> Tuple[List[str], bool, List[str]]:
    warnings: List[str] = []
    entities = [str(x) for x in params.target_entities if str(x).strip()]
    if entities:
        return entities, False, warnings

    cached = dataframe_cache.get("target_entities_canonical") or []
    if cached:
        return list(cached), False, warnings

    records_list = df.to_dict(orient="records")
    mined = get_top_entities_from_search_results({"search_status": "success", "results": records_list}, top_k=params.top_k)
    if not mined:
        warnings.append("未指定实体且高频实体挖掘为空。")
    return mined, True, warnings

def _dedupe_keep_order(values: List[str]) -> List[str]:
    seen = set()
    output = []
    for value in values:
        value = str(value or "").strip()
        if not value or value in seen:
            continue
        seen.add(value)
        output.append(value)
    return output


def _collect_entity_keywords(
    entity: str,
    params: EPInputSchema,
    dataframe_cache: Dict[str, Any],
) -> List[str]:
    """
    收集实体关键词/别名。
    来源：
    1. EPInputSchema.keyword_terms
    2. player_profile 的 retrieval_policy.keyword_terms
    3. AnalyzeAgent.runtime_dataframe_cache["entity_keyword_terms"]
    4. resolved_entities aliases / candidates / neo4j_enrichment
    5. entity 本身
    """
    terms: List[str] = []

    terms.extend(params.keyword_terms or [])

    df = dataframe_cache.get("reviews_mother_board")
    if isinstance(df, pd.DataFrame):
        profile_summary = df.attrs.get("profile_summary", {}) or {}
        retrieval_policy = profile_summary.get("retrieval_policy", {}) or {}
        terms.extend(retrieval_policy.get("keyword_terms", []) or [])

    terms.extend(dataframe_cache.get("entity_keyword_terms", []) or [])

    for item in dataframe_cache.get("resolved_entities", []) or []:
        if not isinstance(item, dict):
            continue

        for key in ["raw_mention", "canonical_name", "name_zhs", "entity_name"]:
            value = item.get(key)
            if value:
                terms.append(value)

        for alias in item.get("aliases", []) or []:
            if alias:
                terms.append(alias)

        for aligned in item.get("extracted_or_aligned_entities", []) or []:
            if aligned:
                terms.append(aligned)

        for cand in item.get("candidates", []) or []:
            if isinstance(cand, dict):
                cand_name = cand.get("canonical_name") or cand.get("name_zhs")
                if cand_name:
                    terms.append(cand_name)

        neo4j_enrichment = item.get("neo4j_enrichment", {}) or {}
        if isinstance(neo4j_enrichment, dict):
            for alias in neo4j_enrichment.get("aliases", []) or []:
                if alias:
                    terms.append(alias)

    if entity:
        terms.append(entity)

    # 高置信项目别名，只保留这个，不要再生成“门扉缔造”
    alias_map = {
        "门扉缔造者": ["门扉"],
    }

    for term in list(terms):
        terms.extend(alias_map.get(term, []))

    # 删除低精度半截词
    terms = [
        t for t in terms
        if t not in {"门扉缔造"}
    ]

    return _dedupe_keep_order(terms)

def _extract_local_context(
    text: str,
    terms: List[str],
    window: int = 120,
) -> Dict[str, Any]:
    text = str(text or "")
    hits = []

    for term in terms:
        term = str(term or "").strip()
        if not term:
            continue

        start = text.find(term)
        while start != -1:
            left = max(0, start - window)
            right = min(len(text), start + len(term) + window)

            hits.append({
                "term": term,
                "start": start,
                "end": start + len(term),
                "local_context": text[left:right],
            })

            start = text.find(term, start + len(term))

    return {
        "hit_count": len(hits),
        "hits": hits[:5],
    }


def _row_list_field(row: pd.Series, field: str) -> List[str]:
    value = row.get(field, [])
    if isinstance(value, list):
        return [str(x) for x in value if x]
    return []


def _row_has_aligned_entity(row: pd.Series, entity: str) -> bool:
    values = _row_list_field(row, "row_aligned_entities")
    return bool(entity and entity in values)


def _entity_match_payload(
    row: pd.Series,
    entity: str,
    entity_terms: List[str],
    window: int,
) -> Dict[str, Any]:
    """
    同时记录原文命中与增强文本命中。
    - original_text 命中：可进入 claim_entity_relation 的实体归因判断。
    - enhanced_text / row_aligned_entities 命中但 original_text 未命中：只能说明这是增强召回候选，不能直接归因观点。
    """
    original_text = str(row.get("original_text") or "")
    enhanced_text = str(row.get("enhanced_text") or "")
    llm_context = str(row.get("llm_context") or "")

    original_context = _extract_local_context(original_text, entity_terms, window=window)
    enhanced_terms = _dedupe_keep_order([entity] + [t for t in entity_terms if t == entity])
    enhanced_context = _extract_local_context(enhanced_text, enhanced_terms, window=window)
    llm_context_hit = _extract_local_context(llm_context, entity_terms, window=window)
    row_aligned_hit = _row_has_aligned_entity(row, entity)

    if original_context.get("hit_count", 0) > 0:
        primary_source = "original_text"
    elif enhanced_context.get("hit_count", 0) > 0:
        primary_source = "enhanced_text"
    elif row_aligned_hit:
        primary_source = "row_aligned_entities"
    elif llm_context_hit.get("hit_count", 0) > 0:
        primary_source = "llm_context"
    else:
        primary_source = "none"

    return {
        "primary_match_source": primary_source,
        "original_text_hit_count": int(original_context.get("hit_count", 0) or 0),
        "enhanced_text_hit_count": int(enhanced_context.get("hit_count", 0) or 0),
        "llm_context_hit_count": int(llm_context_hit.get("hit_count", 0) or 0),
        "row_aligned_entities_hit": row_aligned_hit,
        "row_alignment_source": row.get("row_alignment_source", None),
        "original_text_context": original_context,
        "enhanced_text_context": enhanced_context,
    }


def _relation_priority(relation: str) -> int:
    return {
        "direct_entity_claim": 0,
        "nearby_entity_context": 1,
        "enhanced_entity_match_without_original_span": 2,
        "general_game_claim": 3,
        "ambiguous": 4,
        "unrelated_to_entity": 5,
    }.get(str(relation or ""), 9)


def _summarize_entity_attribution(
    df: pd.DataFrame,
    entity: str,
    params: EPInputSchema,
    dataframe_cache: Dict[str, Any],
) -> Dict[str, Any]:
    entity_terms = _collect_entity_keywords(entity, params, dataframe_cache)
    relation_counts: Dict[str, int] = {}
    original_hit_count = 0
    enhanced_hit_count = 0
    enhanced_only_count = 0
    row_aligned_hit_count = 0

    for _, row in df.iterrows():
        payload = _make_supporting_review_evidence(row, entity, params, dataframe_cache)
        relation = str(payload.get("claim_entity_relation") or "unknown")
        relation_counts[relation] = relation_counts.get(relation, 0) + 1
        match = payload.get("entity_match_debug", {}) or {}
        if match.get("original_text_hit_count", 0) > 0:
            original_hit_count += 1
        if match.get("enhanced_text_hit_count", 0) > 0:
            enhanced_hit_count += 1
        if match.get("primary_match_source") in {"enhanced_text", "row_aligned_entities"}:
            enhanced_only_count += 1
        if match.get("row_aligned_entities_hit"):
            row_aligned_hit_count += 1

    attributable = relation_counts.get("direct_entity_claim", 0) + relation_counts.get("nearby_entity_context", 0)
    return {
        "entity_terms_used_for_original_text": entity_terms,
        "candidate_sample_size": int(len(df)),
        "original_text_entity_hit_count": int(original_hit_count),
        "enhanced_text_entity_hit_count": int(enhanced_hit_count),
        "row_aligned_entity_hit_count": int(row_aligned_hit_count),
        "enhanced_or_aligned_only_count": int(enhanced_only_count),
        "claim_relation_counts": relation_counts,
        "direct_or_nearby_entity_claim_count": int(attributable),
        "scope_note": (
            "candidate_sample_size 是 enhanced_text/row_aligned_entities 召回的候选样本量；"
            "只有 direct_entity_claim 或 nearby_entity_context 可用于实体局部观点归因。"
        ),
    }

def _split_sentences(text: str) -> List[str]:
    text = str(text or "")
    parts = re.split(r"[。！？!?；;\n]+", text)
    return [p.strip() for p in parts if p.strip()]

def _classify_claim_entity_relation(
    text: str,
    entity_terms: List[str],
    claim_terms: List[str],
) -> Dict[str, Any]:
    """
    判定观点短语是否可以归属到目标实体。

    返回 relation：
    - direct_entity_claim: 同一句中同时出现实体和观点短语
    - nearby_entity_context: 实体和观点短语不在同一句，但局部上下文相邻
    - general_game_claim: 观点明显是泛化到整体游戏/所有 boss/多人联机等
    - ambiguous: 归属不清
    - unrelated_to_entity: 文本未命中实体
    """
    text = str(text or "")
    entity_terms = [t for t in entity_terms if t]
    claim_terms = [t for t in claim_terms if t]

    matched_entities = [t for t in entity_terms if t in text]
    matched_claims = [t for t in claim_terms if t in text]

    if not matched_entities:
        return {
            "relation": "unrelated_to_entity",
            "matched_entities": [],
            "matched_claim_terms": matched_claims,
            "explanation": "评论文本未命中目标实体关键词。"
        }

    if not matched_claims:
        return {
            "relation": "nearby_entity_context",
            "matched_entities": matched_entities,
            "matched_claim_terms": [],
            "explanation": "评论命中目标实体，但没有命中预设观点短语；只能作为实体提及证据。"
        }

    general_markers = [
        "所有boss",
        "所有 boss",
        "boss、强怪、弱怪",
        "boss、强怪",
        "全部",
        "整体",
        "多人",
        "联机",
        "多人联机",
        "所有怪",
        "所有敌人",
    ]

    sentences = _split_sentences(text)

    for sent in sentences:
        has_entity = any(t in sent for t in matched_entities)
        has_claim = any(t in sent for t in matched_claims)
        has_general = any(m in sent for m in general_markers)

        if has_claim and has_general and not has_entity:
            return {
                "relation": "general_game_claim",
                "matched_entities": matched_entities,
                "matched_claim_terms": matched_claims,
                "evidence_sentence": sent,
                "explanation": "观点短语所在句子更像整体游戏/所有对象/模式层面的泛化说法，不能归属到目标实体。"
            }

        if has_entity and has_claim:
            return {
                "relation": "direct_entity_claim",
                "matched_entities": matched_entities,
                "matched_claim_terms": matched_claims,
                "evidence_sentence": sent,
                "explanation": "实体和观点短语出现在同一句，可作为目标实体相关观点证据。"
            }

    # 如果不同句，但距离较近，给 nearby；否则 ambiguous。
    entity_positions = [text.find(t) for t in matched_entities if text.find(t) >= 0]
    claim_positions = [text.find(t) for t in matched_claims if text.find(t) >= 0]

    if entity_positions and claim_positions:
        min_distance = min(abs(e - c) for e in entity_positions for c in claim_positions)

        if min_distance <= 80:
            return {
                "relation": "nearby_entity_context",
                "matched_entities": matched_entities,
                "matched_claim_terms": matched_claims,
                "min_distance": min_distance,
                "explanation": "实体和观点短语距离较近，但不在同一句；可弱引用，不能强归因。"
            }

    return {
        "relation": "ambiguous",
        "matched_entities": matched_entities,
        "matched_claim_terms": matched_claims,
        "explanation": "实体和观点短语同时出现在评论中，但归属关系不清。"
    }

def _make_supporting_review_evidence(
    row: pd.Series,
    entity: str,
    params: EPInputSchema,
    dataframe_cache: Dict[str, Any],
) -> Dict[str, Any]:
    original_text = str(row.get("original_text") or "")
    enhanced_text = str(row.get("enhanced_text") or "")
    llm_context = str(row.get("llm_context") or "")
    display_text = original_text or enhanced_text or llm_context

    entity_terms = _collect_entity_keywords(entity, params, dataframe_cache)
    match_payload = _entity_match_payload(
        row=row,
        entity=entity,
        entity_terms=entity_terms,
        window=params.local_context_window,
    )

    # 只有原文中有实体 span，才对原文做观点归因。
    # 如果只是 enhanced_text/row_aligned_entities 命中，说明这条是增强召回候选，不能直接把原文观点归给实体。
    if match_payload.get("original_text_hit_count", 0) > 0:
        relation_payload = _classify_claim_entity_relation(
            text=original_text,
            entity_terms=entity_terms,
            claim_terms=params.claim_terms,
        )
    elif match_payload.get("primary_match_source") in {"enhanced_text", "row_aligned_entities", "llm_context"}:
        matched_claims = [t for t in params.claim_terms if t and t in original_text]
        relation_payload = {
            "relation": "enhanced_entity_match_without_original_span",
            "matched_entities": [entity],
            "matched_claim_terms": matched_claims,
            "explanation": (
                "该行由 enhanced_text/row_aligned_entities 召回为目标实体候选，"
                "但 original_text 中未找到目标实体原始 span；因此不能把原文观点直接归因到目标实体。"
            ),
        }
    else:
        matched_claims = [t for t in params.claim_terms if t and t in original_text]
        relation_payload = {
            "relation": "unrelated_to_entity",
            "matched_entities": [],
            "matched_claim_terms": matched_claims,
            "explanation": "原文、增强文本和 row_aligned_entities 均未确认目标实体。",
        }

    relation = relation_payload.get("relation")
    allowed = relation in {"direct_entity_claim", "nearby_entity_context"}

    return {
        "review_id": row.get("id", None),
        "votes_up": int(row.get("votes_up", 0) or 0),
        "review_recommendation": (
            "positive_game_review"
            if bool(row.get("is_positive", False))
            else "negative_game_review"
        ),
        "sentiment_scope": "steam_review_recommendation_not_entity_aspect_sentiment",
        "player_segment": row.get("playtime_tag", None),
        "matched_entity": entity,
        "matched_terms": entity_terms,
        "entity_match_debug": match_payload,
        "entity_local_context": match_payload.get("original_text_context", {"hit_count": 0, "hits": []}),
        "enhanced_entity_context": match_payload.get("enhanced_text_context", {"hit_count": 0, "hits": []}),
        "claim_entity_relation": relation,
        "claim_relation_detail": relation_payload,
        "evidence_usage_allowed_for_entity_claim": allowed,
        "safe_interpretation": (
            "只有当 claim_entity_relation 为 direct_entity_claim 或 nearby_entity_context 时，"
            "才可把该评论作为目标实体观点证据。"
            "enhanced_entity_match_without_original_span 只能说明 enhanced_text 召回候选，"
            "不能直接归因原文观点。"
        ),
        "raw_text_excerpt": display_text[: params.max_review_chars],
        "enhanced_text_excerpt": enhanced_text[: params.max_review_chars] if enhanced_text else "",
    }


def _top_review_evidence(
    df: pd.DataFrame,
    entity: str,
    params: EPInputSchema,
    dataframe_cache: Dict[str, Any],
    top_n: int = 5,
) -> List[Dict[str, Any]]:
    if df is None or df.empty:
        return []

    ranked = df.copy()
    if "votes_up" in ranked.columns:
        ranked["votes_up"] = pd.to_numeric(ranked["votes_up"], errors="coerce").fillna(0)
        ranked = ranked.sort_values(by="votes_up", ascending=False)

    evidence_rows: List[Dict[str, Any]] = []
    for _, row in ranked.iterrows():
        payload = _make_supporting_review_evidence(
            row=row,
            entity=entity,
            params=params,
            dataframe_cache=dataframe_cache,
        )
        evidence_rows.append(payload)

    evidence_rows.sort(
        key=lambda item: (
            _relation_priority(str(item.get("claim_entity_relation") or "")),
            -int(item.get("votes_up", 0) or 0),
        )
    )
    return evidence_rows[:top_n]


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

def _entity_mask(
    df: pd.DataFrame,
    entity: str,
    params: EPInputSchema,
    dataframe_cache: Dict[str, Any],
) -> pd.Series:
    if df.empty:
        return pd.Series([], dtype=bool, index=df.index)

    if "row_aligned_entities" in df.columns:
        aligned_mask = df["row_aligned_entities"].apply(
            lambda values: isinstance(values, list) and entity in values
        )
    else:
        aligned_mask = pd.Series([False] * len(df), index=df.index)

    keyword_terms = _collect_entity_keywords(entity, params, dataframe_cache)

    text_cols = [
        col for col in ["original_text", "enhanced_text", "llm_context"]
        if col in df.columns
    ]

    if not keyword_terms or not text_cols:
        return aligned_mask.fillna(False)

    text_series = pd.Series([""] * len(df), index=df.index)
    for col in text_cols:
        text_series = text_series + " " + df[col].fillna("").astype(str)

    keyword_mask = pd.Series([False] * len(df), index=df.index)

    for term in keyword_terms:
        keyword_mask = keyword_mask | text_series.str.contains(
            str(term),
            case=False,
            regex=False,
            na=False,
        )

    return (aligned_mask | keyword_mask).fillna(False)

def _top_examples(df: pd.DataFrame, max_chars: int, top_n: int = 5) -> List[Dict[str, Any]]:
    if df.empty:
        return []
    ranked = df.copy()
    if "votes_up" in ranked.columns:
        ranked = ranked.sort_values(by="votes_up", ascending=False)
    text_col = "llm_context" if "llm_context" in ranked.columns else "original_text" if "original_text" in ranked.columns else ranked.columns[0]
    output = []
    for _, row in ranked.head(top_n).iterrows():
        output.append(
            {
                "text": str(row.get(text_col, ""))[:max_chars],
                "votes_up": int(row.get("votes_up", 0) or 0) if "votes_up" in ranked.columns else None,
                "is_positive": bool(row.get("is_positive")) if "is_positive" in ranked.columns else None,
            }
        )
    return output


def _density_by_segment(
    df: pd.DataFrame,
    entities: List[str],
    dim: str,
    params: EPInputSchema,
    dataframe_cache: Dict[str, Any],
) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    if dim not in df.columns:
        dim = "playtime_tag" if "playtime_tag" in df.columns else "sentiment_tag"
    for entity in entities:
        stats = {}
        for group, group_df in df.groupby(dim, dropna=False):
            matched = group_df[_entity_mask(group_df, entity, params, dataframe_cache)]
            stats[str(group)] = {
                "group_size": int(len(group_df)),
                "matched_comment_count": int(len(matched)),
                "density": round(len(matched) / len(group_df), 4) if len(group_df) else 0.0,
                "sample_warning": "样本量低于阈值" if len(group_df) < params.min_samples_per_group else None,
            }
        result[entity] = stats
    return result


def _sentiment_slice(
    df: pd.DataFrame,
    entities: List[str],
    params: EPInputSchema,
    dataframe_cache: Dict[str, Any],
) -> Dict[str, Any]:
    result: Dict[str, Any] = {}

    for entity in entities:
        sub = df[_entity_mask(df, entity, params, dataframe_cache)]

        total = len(sub)
        if total == 0:
            result[entity] = {
                "sample_size": 0,
                "warning": "该实体下无样本数据。",
                "sentiment_scope": "steam_review_recommendation_not_entity_aspect_sentiment",
            }
            continue

        if "is_positive" in sub.columns:
            pos = int(sub["is_positive"].fillna(False).astype(bool).sum())
        else:
            pos = 0

        neg = total - pos

        positive_df = sub[sub["is_positive"] == True] if "is_positive" in sub.columns else pd.DataFrame()
        negative_df = sub[sub["is_positive"] == False] if "is_positive" in sub.columns else pd.DataFrame()

        top_positive = _top_review_evidence(
            positive_df,
            entity,
            params,
            dataframe_cache,
            top_n=3,
        )

        top_negative = _top_review_evidence(
            negative_df,
            entity,
            params,
            dataframe_cache,
            top_n=3,
        )

        supporting = _top_review_evidence(
            sub,
            entity,
            params,
            dataframe_cache,
            top_n=params.supporting_evidence_top_n,
        )

        attribution_debug = _summarize_entity_attribution(sub, entity, params, dataframe_cache)

        result[entity] = {
            "sample_size": int(total),
            "sample_scope": "enhanced_text_candidate_set_or_row_aligned_entities",
            "sample_scope_note": (
                "sample_size 是增强文本/row_aligned_entities 召回的候选样本量，"
                "不是所有样本都能作为实体局部观点证据。"
            ),
            "entity_attribution_debug": attribution_debug,

            "review_recommendation_positive_count": pos,
            "review_recommendation_negative_count": int(neg),
            "review_recommendation_positive_rate": round(pos / total, 4),
            "review_recommendation_negative_rate": round(neg / total, 4),

            "sentiment_scope": "steam_review_recommendation_not_entity_aspect_sentiment",
            "sentiment_scope_note": (
                "is_positive/is_negative 只表示 Steam 评论是否推荐游戏整体，"
                "不代表玩家对目标实体的局部态度。"
            ),

            "top_positive_review_examples": top_positive,
            "top_negative_review_examples": top_negative,
            "supporting_review_evidence": supporting,

            "evidence_attribution_rule": (
                "最终聚合只能把 claim_entity_relation 为 direct_entity_claim 或 nearby_entity_context "
                "的评论用于实体观点；general_game_claim/ambiguous/unrelated_to_entity/"
                "enhanced_entity_match_without_original_span 不得归因到目标实体。"
            ),

            "sample_warning": "样本量低于阈值" if total < params.min_samples_per_group else None,
        }

    return result




def _is_attributable_entity_evidence(payload: Dict[str, Any]) -> bool:
    return str(payload.get("claim_entity_relation") or "") in {"direct_entity_claim", "nearby_entity_context"}


def _theme_taxonomy() -> Dict[str, List[str]]:
    return {
        "核心卡牌/循环体系被削弱": ["杂技", "早有准备", "抽牌", "循环", "无限", "小卡组", "重砍", "削弱", "罕见"],
        "角色难度与数值压力": ["太难", "难度", "A5", "A10", "一层", "二层", "数值", "打不过", "死亡", "倒在"],
        "游戏环境或敌人压制": ["门扉", "门扉缔造者", "Boss", "boss", "怪", "敌人", "状态牌", "大战损"],
        "开发/平衡方向争议": ["平衡", "设计师", "制作组", "作者", "ANTHONY", "安东尼", "教玩家", "一刀切"],
        "正面或可玩性认可": ["有趣", "好玩", "喜欢", "爽", "强", "通关", "成功"],
    }


def _collect_structured_theme_support(
    df: pd.DataFrame,
    entity: str,
    params: EPInputSchema,
    dataframe_cache: Dict[str, Any],
    *,
    max_scan_rows: int = 5000,
) -> List[Dict[str, Any]]:
    """Count qualitative theme support among attributable entity-local evidence.

    These counts are not population estimates. They are deterministic support
    counts over the current candidate sample and only include comments whose
    claim_entity_relation allows entity attribution.
    """
    if df is None or df.empty:
        return []

    theme_defs = _theme_taxonomy()
    stats: Dict[str, Dict[str, Any]] = {
        name: {
            "theme": name,
            "support_count": 0,
            "direct_entity_claim_count": 0,
            "nearby_entity_context_count": 0,
            "evidence_review_ids": [],
            "matched_keywords": [],
            "example_evidence": [],
        }
        for name in theme_defs
    }

    scan_df = df.head(max_scan_rows)
    for _, row in scan_df.iterrows():
        payload = _make_supporting_review_evidence(row, entity, params, dataframe_cache)
        if not _is_attributable_entity_evidence(payload):
            continue

        text = " ".join([
            str(payload.get("raw_text_excerpt") or ""),
            str(payload.get("enhanced_text_excerpt") or ""),
            json.dumps(payload.get("claim_relation_detail") or {}, ensure_ascii=False),
        ])
        relation = str(payload.get("claim_entity_relation") or "")
        review_id = payload.get("review_id")

        for theme, keywords in theme_defs.items():
            hits = [kw for kw in keywords if kw and kw in text]
            if not hits:
                continue
            item = stats[theme]
            item["support_count"] += 1
            if relation == "direct_entity_claim":
                item["direct_entity_claim_count"] += 1
            elif relation == "nearby_entity_context":
                item["nearby_entity_context_count"] += 1
            if review_id is not None and review_id not in item["evidence_review_ids"]:
                item["evidence_review_ids"].append(review_id)
            for kw in hits:
                if kw not in item["matched_keywords"]:
                    item["matched_keywords"].append(kw)
            if len(item["example_evidence"]) < 3:
                item["example_evidence"].append(payload)

    out = [v for v in stats.values() if v["support_count"] > 0]
    out.sort(key=lambda x: (-int(x["support_count"]), x["theme"]))
    for item in out:
        item["usage_scope"] = "qualitative_theme_support_not_population_share"
        item["safe_interpretation"] = (
            "support_count 只表示当前候选样本中可归因评论的确定性主题命中数，"
            "不能解释为严格主题占比或全体玩家共识。"
        )
    return out


def _attributable_support_count(examples: List[Dict[str, Any]]) -> int:
    return sum(1 for item in examples or [] if _is_attributable_entity_evidence(item))

def _safe_llm(
    llm_instance: Any,
    prompt: str,
    dataframe_cache: Optional[Dict[str, Any]] = None,
    call_name: str = "ep_llm_summary",
) -> str:
    if llm_instance is None:
        return "未启用 LLM 摘要。"
    try:
        tracker = (dataframe_cache or {}).get("llm_usage_tracker") if isinstance(dataframe_cache, dict) else None
        if tracker is not None and hasattr(tracker, "tracked_invoke"):
            resp = tracker.tracked_invoke(call_name, llm_instance, prompt)
        else:
            resp = llm_instance.invoke(prompt)
        return getattr(resp, "content", str(resp)).strip()
    except Exception as exc:
        return f"LLM 摘要失败：{exc}"


def _opinion_contrast(    
        df: pd.DataFrame,    
        entities: List[str],    
        dim: str,    
        params: EPInputSchema,    
        dataframe_cache: Dict[str, Any],    
        llm_instance: Any,) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    if dim not in df.columns:
        dim = "playtime_tag" if "playtime_tag" in df.columns else "sentiment_tag"
    for entity in entities:
        sub = df[_entity_mask(df, entity, params, dataframe_cache)].copy()
        if sub.empty or dim not in sub.columns or sub[dim].nunique(dropna=True) < 2:
            result[entity] = {"warning": f"当前实体下的样本在维度 {dim} 上不足以构成两组对照。", "sample_size": int(len(sub))}
            continue
        groups = list(sub[dim].dropna().unique())[:2]
        a_df = sub[sub[dim] == groups[0]]
        b_df = sub[sub[dim] == groups[1]]
        a_examples = _top_review_evidence(
            a_df,
            entity,
            params,
            dataframe_cache,
            top_n=max(5, params.top_k),
        )
        b_examples = _top_review_evidence(
            b_df,
            entity,
            params,
            dataframe_cache,
            top_n=max(5, params.top_k),
        )
        prompt = (
            "请基于真实评论样例，输出不超过 100 字的玩家圈层观点对比。\n"
            "必须区分相似点/分歧点；如果样本不足或观点一致，请明说。\n\n"
            f"实体: {entity}\n维度: {dim}\nA组 {groups[0]}: {_safe_json(a_examples)}\nB组 {groups[1]}: {_safe_json(b_examples)}"
        )
        result[entity] = {
            "dimension": dim,
            "group_A": str(groups[0]),
            "group_B": str(groups[1]),
            "group_A_sample_size": int(len(a_df)),
            "group_B_sample_size": int(len(b_df)),
            "group_A_attributable_example_count": _attributable_support_count(a_examples),
            "group_B_attributable_example_count": _attributable_support_count(b_examples),
            "group_A_examples": a_examples,
            "group_B_examples": b_examples,
            "llm_opinion_contrast": _safe_llm(
                llm_instance,
                prompt,
                dataframe_cache,
                "ep_opinion_contrast_llm",
            ),
            "structured_support_available": True,
            "usage_scope": "qualitative_group_contrast_not_population_share",
            "safe_interpretation": (
                "opinion_contrast 的文字摘要来自两组可展示样例；group_*_sample_size 是候选样本量，"
                "group_*_attributable_example_count 才是本次传给摘要的可归因样例数量。"
            ),
        }
    return result


def _theme_extraction(
    df: pd.DataFrame,
    entities: List[str],
    params: EPInputSchema,
    dataframe_cache: Dict[str, Any],
    llm_instance: Any,
) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for entity in entities:
        sub = df[_entity_mask(df, entity, params, dataframe_cache)]
        examples = _top_review_evidence(
            sub,
            entity,
            params,
            dataframe_cache,
            top_n=max(5, params.top_k),
        )
        prompt = (
            "请从结构化评论证据中提炼玩家对该实体的正面主题和负面槽点。\n"
            "硬规则：\n"
            "1. is_positive 只代表 Steam 评论是否推荐游戏整体，不代表实体局部好评。\n"
            "2. 只有 entity_claim_relation 为 direct_entity_claim 或 nearby_entity_context 的证据，"
            "才能用于归纳目标实体观点。\n"
            "3. general_game_claim / ambiguous 只能列为混杂或待验证，不能归因到实体。\n"
            "4. 不要发明样例外事实。\n\n"
            f"实体: {entity}\n"
            f"结构化证据: {_safe_json(examples)}"
        )
        theme_support_stats = _collect_structured_theme_support(
            sub,
            entity,
            params,
            dataframe_cache,
        )
        result[entity] = {
            "sample_size": int(len(sub)),
            "sample_scope": "enhanced_text_candidate_set_or_row_aligned_entities",
            "entity_attribution_debug": _summarize_entity_attribution(sub, entity, params, dataframe_cache),
            "examples_used": examples,
            "attributable_examples_used_count": _attributable_support_count(examples),
            "theme_support_stats": theme_support_stats,
            "structured_theme_support_available": True,
            "theme_stats_scope": "qualitative_theme_support_not_population_share",
            "llm_theme_summary": _safe_llm(
                llm_instance,
                prompt,
                dataframe_cache,
                "ep_theme_extraction_llm",
            ),
            "sample_warning": "样本量低于阈值" if len(sub) < params.min_samples_per_group else None,
            "safe_interpretation": (
                "theme_support_stats 提供每个主题的确定性 support_count/direct/nearby 计数；"
                "这些计数用于支撑定性主题总结，但不应解释为严格主题占比。"
            ),
        }
    return result


def _viral_review_slice(
    df: pd.DataFrame,
    entities: List[str],
    params: EPInputSchema,
    dataframe_cache: Dict[str, Any],
) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for entity in entities:
        sub = df[_entity_mask(df, entity, params, dataframe_cache)]
        result[entity] = {
            "sample_size": int(len(sub)),
            "sample_scope": "enhanced_text_candidate_set_or_row_aligned_entities",
            "entity_attribution_debug": _summarize_entity_attribution(sub, entity, params, dataframe_cache),
            "top_helpful_review_evidence": _top_review_evidence(
                sub,
                entity,
                params,
                dataframe_cache,
                top_n=max(3, params.top_k),
            ),
        }
    return result


def run_ep_engine(search_agent_instance: Any, dataframe_cache: Dict[str, Any], params: EPInputSchema, llm_instance: Any) -> Tuple[Dict[str, Any], str]:
    """EP 实体-玩家交叉分析核心引擎。"""
    df, warnings = _ensure_reviews_table(search_agent_instance, dataframe_cache, params)
    if df.empty:
        payload = {
            "tool_name": "tool_execute_ep",
            "status": "no_data",
            "data_status": "no_data",
            "final_evidence_status": "no_data",
            "should_refuse_strong_answer": True,
            "required_user_facing_disclaimer": "EP 没有可用评论样本，不能生成实体风评结论。",
            "warnings": warnings,
            "evidence_level": 0,
        }
        dataframe_cache["ep_last_result"] = payload
        return payload, "❌ [EP 算子中断] 无有效评论样本。"

    working_entities, implicit_mined, entity_warnings = _resolve_working_entities(df, params, dataframe_cache)
    warnings.extend(entity_warnings)
    if not working_entities:
        payload = {
            "tool_name": "tool_execute_ep",
            "status": "no_entities",
            "data_status": "no_entities",
            "final_evidence_status": "no_entities",
            "should_refuse_strong_answer": True,
            "required_user_facing_disclaimer": "EP 没有可分析目标实体，不能生成实体风评结论。",
            "warnings": warnings,
            "evidence_level": 0,
        }
        dataframe_cache["ep_last_result"] = payload
        return payload, "❌ [EP 算子中断] 无目标实体且无法挖掘实体。"

    mode = _normalize_demand_type(params.demand_type)
    if mode == "density_by_segment":
        metrics = _density_by_segment(df, working_entities, params.contrast_dimension, params, dataframe_cache)
    elif mode == "sentiment_slice":
        metrics = _sentiment_slice(df, working_entities, params, dataframe_cache)
    elif mode == "opinion_contrast":
        metrics = _opinion_contrast(df, working_entities, params.contrast_dimension, params, dataframe_cache, llm_instance)
    elif mode == "theme_extraction":
        metrics = _theme_extraction(df, working_entities, params, dataframe_cache, llm_instance)
    elif mode == "viral_review_slice":
        metrics = _viral_review_slice(df, working_entities, params, dataframe_cache)
    else:
        metrics = _sentiment_slice(df, working_entities, params, dataframe_cache)
        warnings.append(f"未知 demand_type={params.demand_type}，已降级为 sentiment_slice。")
    payload = {
        "tool_name": "tool_execute_ep",
        "status": "success",
        "demand_type": mode,
        "raw_demand_type": params.demand_type,
        "is_implicit_mined": implicit_mined,
        "analyzed_entities": working_entities,
        "entity_keyword_fallback": {
            entity: _collect_entity_keywords(entity, params, dataframe_cache)
            for entity in working_entities
        },
        "contrast_dimension": params.contrast_dimension,
        "sample_size": int(len(df)),
        "sample_scope": "reviews_mother_board_candidate_sample",
        "data_status": "sufficient" if int(len(df)) >= params.min_samples_per_group else "insufficient_sample",
        "final_evidence_status": "sufficient" if int(len(df)) >= params.min_samples_per_group else "insufficient_sample",
        "should_refuse_strong_answer": bool(int(len(df)) < params.min_samples_per_group),
        "required_user_facing_disclaimer": (
            f"EP 当前样本量低于阈值 {params.min_samples_per_group}，只能作为个例线索。"
            if int(len(df)) < params.min_samples_per_group else ""
        ),
        "profile_retrieval_policy": (df.attrs.get("retrieval_policy", {}) if isinstance(df, pd.DataFrame) else {}),
        "metrics_results": metrics,
        "ee_context_available": "ee_last_result" in dataframe_cache,
        "warnings": warnings,
        "evidence_level": 3,
        "safe_interpretation": (
            "EP 只描述玩家圈层、情感与评论主题；机制关系应引用 EE，版本时序应引用 EA/Baseline。"
            "当样本来自 enhanced_text 召回时，sample_size 表示候选样本量；"
            "实体局部观点只能使用 direct_entity_claim 或 nearby_entity_context 证据。"
        ),
    }
    dataframe_cache["ep_last_result"] = payload
    return payload, f"✅ [EP 算子成功] 完成 {mode} 分析，实体: {working_entities}。"
