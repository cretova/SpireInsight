"""
Resolver tool for AnalyzeAgent

主链路：
1. 复用 main_agent.entity_alignment_tool.entity_alignment(text)
   - BERT NER: model/bert_new
   - KNN/BGE 归一化: model/bge_local + model/knn_seed_data.json
2. 对短文本/单实体提法，若 BERT 没抽到 span，则直接调用 entity_aligner.predict(...)
3. Neo4j 只做元数据补全：name_eng / entity_type / labels / description_zhs

注意：
- 本模块不导入、不调用任何 LLM。
- run_entity_resolver 保留 llm_instance 参数仅为兼容 AnalyzeAgent 现有调用签名。
"""

from __future__ import annotations

import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field


class EntityResolverInputSchema(BaseModel):
    """实体解析控制卡。"""

    raw_mentions: List[str] = Field(
        ...,
        description="用户原始提到的实体文本，例如 ['机器人', '毒', '无限流']。",
    )
    expected_entity_types: List[str] = Field(
        default_factory=list,
        description="可选实体类型约束，例如 card/relic/character/mechanic。仅在 Neo4j 元数据可用时用于提示类型不一致。",
    )
    allow_llm_disambiguation: bool = Field(
        default=False,
        description="兼容旧参数；当前版本不使用 LLM 消歧，实体解析完全由 BERT+KNN 完成。",
    )
    min_confidence_for_resolved: float = Field(
        default=0.55,
        description="兼容旧参数；本地 BERT+KNN 命中后通常可直接 resolved。",
    )


_ENTITY_TOOL_MODULE = None
_ENTITY_TOOL_IMPORT_ERROR: Optional[str] = None


def _ensure_agents_path() -> None:
    """确保在 agents/analyze_agent/entity_resolver_tool.py 场景下可导入 main_agent。"""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # copied location: <project>/agents/analyze_agent/entity_resolver_tool.py
    agents_dir = os.path.abspath(os.path.join(current_dir, ".."))
    project_root = os.path.abspath(os.path.join(current_dir, "..", ".."))

    for path in (agents_dir, project_root):
        if path and path not in sys.path:
            sys.path.insert(0, path)


def _get_entity_tool_module():
    """懒加载 main_agent.entity_alignment_tool，避免 AnalyzeAgent 初始化时重复加载模型。"""
    global _ENTITY_TOOL_MODULE, _ENTITY_TOOL_IMPORT_ERROR
    if _ENTITY_TOOL_MODULE is not None:
        return _ENTITY_TOOL_MODULE

    _ensure_agents_path()
    try:
        from main_agent import entity_alignment_tool as module  # type: ignore

        _ENTITY_TOOL_MODULE = module
        _ENTITY_TOOL_IMPORT_ERROR = None
        return module
    except Exception as exc:  # pragma: no cover - depends on local project layout/models
        _ENTITY_TOOL_IMPORT_ERROR = str(exc)
        return None


def _clean_text(text: Any) -> str:
    return re.sub(r"\s+", "", str(text or "")).strip()


def _dedupe_keep_order(items: List[str]) -> List[str]:
    seen = set()
    output: List[str] = []
    for item in items:
        item = _clean_text(item)
        if not item or item in seen:
            continue
        seen.add(item)
        output.append(item)
    return output


def _safe_jsonable(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return {str(k): _safe_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_safe_jsonable(x) for x in obj]
    return str(obj)


def _local_bert_knn_align(mention: str) -> Tuple[List[str], List[str], str]:
    """
    返回: (canonical_entities, warnings, source)

    优先使用 entity_alignment(text)：BERT 抽取 + KNN 对齐。
    如果短 mention 没抽到实体，则直接走 entity_aligner.predict(clean_mention)。
    """
    mention = _clean_text(mention)
    warnings: List[str] = []
    if not mention:
        return [], warnings, "empty"

    module = _get_entity_tool_module()
    if module is None:
        warnings.append(
            "无法导入 main_agent.entity_alignment_tool；请确认 agents/main_agent/entity_alignment_tool.py "
            "以及 model/bert_new、model/bge_local、model/knn_seed_data.json 路径存在。"
        )
        if _ENTITY_TOOL_IMPORT_ERROR:
            warnings.append(f"导入异常: {_ENTITY_TOOL_IMPORT_ERROR}")
        # 不强行用原词冒充标准实体，避免污染后续统计。
        return [], warnings, "local_entity_tool_import_failed"

    aligned: List[str] = []

    # 1) 标准主链路：BERT NER + KNN 对齐
    entity_alignment = getattr(module, "entity_alignment", None)
    if callable(entity_alignment):
        try:
            result = entity_alignment(mention)
            if result:
                aligned.extend(str(x) for x in result if x)
        except Exception as exc:
            warnings.append(f"entity_alignment 调用失败: {exc}")

    aligned = _dedupe_keep_order(aligned)
    if aligned:
        return aligned, warnings, "bert_ner+knn_alignment"

    # 2) 单实体短文本兜底：直接调用 KNN/编辑距离归一化器
    #    这对应 entity_classify.txt 中 DynamicEntityAligner.predict(...) 的用法。
    entity_aligner = getattr(module, "entity_aligner", None)
    if entity_aligner is not None and hasattr(entity_aligner, "predict"):
        try:
            canonical = entity_aligner.predict(mention, sem_threshold=0.85, lex_threshold=0.55)
            canonical = _clean_text(canonical)
            if canonical:
                return [canonical], warnings, "knn_direct_fallback"
        except Exception as exc:
            warnings.append(f"entity_aligner.predict 调用失败: {exc}")

    warnings.append("BERT NER 未抽取到实体，KNN 兜底也未产生标准实体。")
    return [], warnings, "not_found_by_local_alignment"


def _first_non_empty(*values: Any) -> Any:
    for value in values:
        if value not in (None, "", [], {}):
            return value
    return None


def _normalize_neo4j_node_info(raw: Any) -> Dict[str, Any]:
    """兼容旧 neo4j_search.py 与新版 neo4j_search_aligned.py 的节点描述格式。"""
    if not isinstance(raw, dict):
        return {}

    payload = raw.get("node") if isinstance(raw.get("node"), dict) else dict(raw)
    props = payload.get("properties") if isinstance(payload.get("properties"), dict) else {}
    merged: Dict[str, Any] = dict(props)
    merged.update(payload)

    labels = _first_non_empty(merged.get("labels"), raw.get("labels"), merged.get("label"), raw.get("label"), [])
    if isinstance(labels, str):
        labels = [labels]

    aliases = _first_non_empty(
        merged.get("aliases"),
        merged.get("alias"),
        merged.get("aliases_zhs"),
        merged.get("aliases_eng"),
        [],
    )
    if isinstance(aliases, str):
        aliases = [aliases]

    return {
        "name_zhs": _first_non_empty(
            merged.get("name_zhs"),
            merged.get("canonical_name_zhs"),
            raw.get("canonical_name_zhs"),
            merged.get("name"),
        ),
        "name_eng": _first_non_empty(merged.get("name_eng"), raw.get("name_eng"), merged.get("name_en")),
        "entity_type": _first_non_empty(merged.get("entity_type"), merged.get("type"), labels[0] if labels else None),
        "labels": labels,
        "aliases": aliases,
        "description_zhs": _first_non_empty(
            merged.get("description_zhs"),
            raw.get("description_zhs"),
            merged.get("description"),
            merged.get("desc_zhs"),
        ),
        "raw": _safe_jsonable(raw),
    }


def _enrich_with_neo4j(neo4j_driver: Any, canonical_name: str) -> Tuple[Dict[str, Any], List[str]]:
    """Neo4j 只做精确节点元数据补全，不参与实体选择。"""
    warnings: List[str] = []
    if neo4j_driver is None or not hasattr(neo4j_driver, "query_node_description"):
        return {}, warnings

    try:
        result = neo4j_driver.query_node_description(canonical_name)
    except Exception as exc:
        return {}, [f"Neo4j 元数据补全失败: {exc}"]

    if not result:
        return {}, [f"Neo4j 未返回 {canonical_name} 的节点信息。"]

    if isinstance(result, dict):
        status = str(result.get("status", "")).lower()
        if status not in {"", "success", "ok", "found"}:
            msg = result.get("msg") or result.get("error") or f"Neo4j 未找到 {canonical_name}"
            return {}, [str(msg)]

    return _normalize_neo4j_node_info(result), warnings


def _type_matches(entity_type: Optional[str], labels: List[str], expected_types: List[str]) -> bool:
    if not expected_types:
        return True
    expected = {str(x).lower().replace("_", "") for x in expected_types}
    tokens = []
    if entity_type:
        tokens.append(str(entity_type).lower().replace("_", ""))
    tokens.extend(str(x).lower().replace("_", "") for x in labels)
    if not tokens:
        return True  # 没有元数据时不拦截 BERT+KNN 结果
    return any(token in expected for token in tokens)


def run_entity_resolver(
    search_agent_instance: Any,
    dataframe_cache: Dict[str, Any],
    params: EntityResolverInputSchema,
    llm_instance: Any = None,  # 保留签名兼容；绝不使用
    neo4j_driver: Any = None,
) -> Dict[str, Any]:
    """
    实体解析主入口。

    search_agent_instance 与 llm_instance 仅为兼容 AnalyzeAgent 统一工具签名而保留。
    本函数不查询评论库，不调用 LLM。
    """
    del search_agent_instance
    del llm_instance

    resolved_entities: List[Dict[str, Any]] = []
    global_warnings: List[str] = []
    canonical_entities: List[str] = []

    for raw_mention in params.raw_mentions:
        mention = _clean_text(raw_mention)
        if not mention:
            continue

        local_warnings: List[str] = []
        aligned_entities, align_warnings, align_source = _local_bert_knn_align(mention)
        local_warnings.extend(align_warnings)

        # raw mention 通常只对应一个目标；如果 BERT 从一句话里抽出多个实体，则全部保留，首个为 primary。
        primary_canonical = aligned_entities[0] if aligned_entities else None
        neo4j_meta: Dict[str, Any] = {}
        if primary_canonical:
            neo4j_meta, neo_warnings = _enrich_with_neo4j(neo4j_driver, primary_canonical)
            local_warnings.extend(neo_warnings)

        entity_type = neo4j_meta.get("entity_type")
        labels = neo4j_meta.get("labels", []) or []
        if primary_canonical and not _type_matches(entity_type, labels, params.expected_entity_types):
            local_warnings.append(
                f"本地 BERT+KNN 解析为 {primary_canonical}，但 Neo4j 类型 {entity_type or labels} "
                f"与期望类型 {params.expected_entity_types} 不完全一致；下游应谨慎使用。"
            )

        if primary_canonical:
            status = "resolved"
            confidence = 0.9 if align_source == "bert_ner+knn_alignment" else 0.8
            canonical_entities.extend(aligned_entities)
        else:
            status = "unresolved"
            confidence = 0.0

        resolved_entities.append(
            {
                "raw_mention": mention,
                "canonical_name": primary_canonical,
                "name_zhs": neo4j_meta.get("name_zhs") or primary_canonical,
                "name_eng": neo4j_meta.get("name_eng"),
                "entity_type": entity_type,
                "aliases": neo4j_meta.get("aliases", []),
                "labels": labels,
                "description_zhs": neo4j_meta.get("description_zhs"),
                "resolution_status": status,
                "confidence": confidence,
                "selected_source": align_source,
                "extracted_or_aligned_entities": aligned_entities,
                "candidates": [
                    {
                        "canonical_name": entity,
                        "source": align_source,
                        "confidence": confidence if idx == 0 else 0.75,
                    }
                    for idx, entity in enumerate(aligned_entities[:8])
                ],
                "neo4j_enrichment": neo4j_meta,
                "warnings": local_warnings,
            }
        )
        global_warnings.extend(local_warnings)

    canonical_entities = _dedupe_keep_order(canonical_entities)

    result = {
        "tool_name": "tool_entity_resolver",
        "resolver_mode": "local_bert_ner_plus_knn_no_llm",
        "input_mentions": params.raw_mentions,
        "expected_entity_types": params.expected_entity_types,
        "resolved_entities": resolved_entities,
        "canonical_entities": canonical_entities,
        "warnings": global_warnings,
        "evidence_level": 3 if canonical_entities else 0,
        "note": "实体解析完全由本地 BERT NER + BGE/KNN 对齐完成；Neo4j 只做元数据补全；未调用 LLM。",
    }

    dataframe_cache["resolved_entities"] = resolved_entities
    dataframe_cache["target_entities_canonical"] = canonical_entities
    dataframe_cache["entity_resolver_last_result"] = result
    return result
