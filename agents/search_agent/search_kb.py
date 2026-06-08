"""
Dify announcement knowledge-base client for STS2 analysis.

Purpose
-------
Centralize patch/announcement retrieval for EA (version-announcement analysis).
Announcements are stored in a Dify dataset in English, while upstream entities are
usually Chinese. Use Neo4j to translate name_zhs -> name_eng before searching.

This module intentionally does NOT perform sentiment analysis or causal inference.
It only returns structured announcement candidates with parsed dates.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional

import requests

from config.settings import (
    DIFY_API_BASE_URL,
    DIFY_API_KEY,
    DIFY_DATASET_ID,
    require_env,
)

@dataclass
class DifyKBConfig:
    API_KEY = require_env("DIFY_API_KEY", DIFY_API_KEY)
    DATASET_ID = require_env("DIFY_DATASET_ID", DIFY_DATASET_ID)
    API_BASE_URL = require_env("DIFY_API_BASE_URL", DIFY_API_BASE_URL)
    score_threshold: float = 0.2
    timeout_seconds: int = 20

    @classmethod
    def from_env(cls) -> "DifyKBConfig":
        api_key = os.getenv("STS2_DIFY_API_KEY") or os.getenv("DIFY_API_KEY", "")
        dataset_id = os.getenv("STS2_DIFY_DATASET_ID") or os.getenv("DIFY_DATASET_ID", "")
        api_base_url = os.getenv("STS2_DIFY_API_BASE_URL") or os.getenv("DIFY_API_BASE_URL", "https://api.dify.ai/v1")
        score_threshold = float(os.getenv("STS2_DIFY_SCORE_THRESHOLD", "0.2"))
        timeout_seconds = int(os.getenv("STS2_DIFY_TIMEOUT_SECONDS", "20"))
        return cls(
            api_key=api_key,
            dataset_id=dataset_id,
            api_base_url=api_base_url.rstrip("/"),
            score_threshold=score_threshold,
            timeout_seconds=timeout_seconds,
        )

    def validate(self) -> List[str]:
        warnings: List[str] = []
        if not self.api_key:
            warnings.append("Dify API key is missing. Set STS2_DIFY_API_KEY or DIFY_API_KEY.")
        if not self.dataset_id:
            warnings.append("Dify dataset id is missing. Set STS2_DIFY_DATASET_ID or DIFY_DATASET_ID.")
        return warnings


def parse_announcement_date(source_name: str) -> Optional[str]:
    """Extract YYYY-MM-DD from an announcement filename such as 2026-04-10_Beta_Patch_Notes."""
    if not source_name:
        return None
    match = re.search(r"(20\d{2}[-_/\.]\d{2}[-_/\.]\d{2})", source_name)
    if not match:
        return None
    raw = match.group(1).replace("/", "-").replace("_", "-").replace(".", "-")
    try:
        return datetime.strptime(raw, "%Y-%m-%d").strftime("%Y-%m-%d")
    except ValueError:
        return None


def resolve_entity_keyword(entity_zhs: str, neo4j_driver: Any = None) -> Dict[str, Any]:
    """
    Resolve Chinese entity name to the English keyword used in Dify announcements.
    Neo4j is used only as metadata lookup; if unavailable, fallback to the original text.
    """
    entity_zhs = str(entity_zhs or "").strip()
    result = {
        "entity_zhs": entity_zhs,
        "keyword": entity_zhs,
        "name_eng": None,
        "source": "fallback_original",
        "warnings": [],
    }
    if not entity_zhs:
        result["warnings"].append("Empty entity name.")
        return result
    if neo4j_driver is None or not hasattr(neo4j_driver, "query_node_description"):
        result["warnings"].append("Neo4j driver unavailable; Dify query uses original entity text.")
        return result

    try:
        node_info = neo4j_driver.query_node_description(entity_zhs)
    except Exception as exc:
        result["warnings"].append(f"Neo4j query_node_description failed: {exc}")
        return result

    if isinstance(node_info, dict) and str(node_info.get("status", "")).lower() in {"success", "ok", "found"}:
        name_eng = node_info.get("name_eng")
        if not name_eng:
            props = node_info.get("properties") if isinstance(node_info.get("properties"), dict) else {}
            name_eng = props.get("name_eng") or props.get("name_en") or props.get("english_name")
        if name_eng:
            result.update({"keyword": str(name_eng), "name_eng": str(name_eng), "source": "neo4j_name_eng"})
        else:
            result["warnings"].append("Neo4j found entity but no English name_eng field was available.")
    else:
        result["warnings"].append(f"Neo4j did not find English mapping for {entity_zhs}.")
    return result


def search_segments(
    keyword: str,
    top_k: int = 10,
    *,
    config: Optional[DifyKBConfig] = None,
    score_threshold: Optional[float] = None,
    print_results: bool = False,
) -> List[Dict[str, Any]]:
    """
    Retrieve raw Dify KB segments for an English keyword.

    Returns normalized records:
    [{content, source, score, date, document_id, segment_id, raw_record}, ...]
    """
    cfg = config or DifyKBConfig.from_env()
    warnings = cfg.validate()
    if warnings:
        if print_results:
            for warning in warnings:
                print(f"⚠️ {warning}")
        return []

    keyword = str(keyword or "").strip()
    if not keyword:
        return []

    url = f"{cfg.api_base_url}/datasets/{cfg.dataset_id}/retrieve"
    threshold = cfg.score_threshold if score_threshold is None else score_threshold
    headers = {"Authorization": f"Bearer {cfg.api_key}", "Content-Type": "application/json"}
    payload = {
        "query": keyword,
        "retrieval_model": {
            "search_method": "hybrid_search",
            "reranking_enable": True,
            "score_threshold_enabled": True,
            "score_threshold": threshold,
            "top_k": top_k,
        },
    }

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=cfg.timeout_seconds)
    except Exception as exc:
        if print_results:
            print(f"Dify request failed: {exc}")
        return []

    if response.status_code != 200:
        if print_results:
            print(f"Dify retrieve failed: status={response.status_code}, body={response.text[:500]}")
        return []

    try:
        data = response.json()
    except Exception:
        return []

    normalized: List[Dict[str, Any]] = []
    for record in data.get("records", []) or []:
        segment = record.get("segment") or {}
        document = segment.get("document") or {}
        source = document.get("name") or "unknown_document"
        content = str(segment.get("content") or "").strip()
        score = float(record.get("score") or 0.0)
        normalized.append(
            {
                "content": content,
                "source": source,
                "score": score,
                "date": parse_announcement_date(source),
                "document_id": document.get("id") or document.get("document_id"),
                "segment_id": segment.get("id") or segment.get("segment_id"),
                "raw_record": record,
            }
        )

    if print_results:
        print(f"🔍 Dify KB retrieved {len(normalized)} segments for keyword={keyword!r}")
        for idx, item in enumerate(normalized, 1):
            print(f"[{idx}] score={item['score']:.4f} date={item['date']} source={item['source']}\n{item['content']}\n" + "-" * 60)
    return normalized


def collapse_segments_by_source(records: List[Dict[str, Any]], max_docs: int = 5) -> List[Dict[str, Any]]:
    """Merge Dify segments from the same announcement document."""
    buckets: Dict[str, Dict[str, Any]] = {}
    for rec in records:
        source = rec.get("source") or "unknown_document"
        if source not in buckets:
            buckets[source] = {
                "source": source,
                "date": rec.get("date") or parse_announcement_date(source),
                "max_score": float(rec.get("score") or 0.0),
                "segments": [],
                "full_text": "",
            }
        buckets[source]["max_score"] = max(buckets[source]["max_score"], float(rec.get("score") or 0.0))
        if rec.get("content"):
            buckets[source]["segments"].append(
                {
                    "content": rec.get("content"),
                    "score": float(rec.get("score") or 0.0),
                    "segment_id": rec.get("segment_id"),
                }
            )

    announcements: List[Dict[str, Any]] = []
    for bucket in buckets.values():
        bucket["segments"] = sorted(bucket["segments"], key=lambda x: x.get("score", 0), reverse=True)
        # Keep repeated content out while preserving retrieval priority.
        seen = set()
        chunks = []
        for seg in bucket["segments"]:
            content = str(seg.get("content") or "").strip()
            if content and content not in seen:
                seen.add(content)
                chunks.append(content)
        bucket["full_text"] = "\n".join(chunks)
        announcements.append(bucket)

    announcements.sort(key=lambda x: (x.get("date") or "0000-00-00", x.get("max_score", 0)), reverse=True)
    return announcements[:max_docs]


def search_announcements_for_entity(
    entity_zhs: str,
    *,
    neo4j_driver: Any = None,
    top_k: int = 15,
    max_docs: int = 5,
    config: Optional[DifyKBConfig] = None,
    score_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Resolve Chinese entity -> English keyword -> Dify KB segments -> merged announcement docs.
    Designed for EA. Does not make causal claims.
    """
    keyword_info = resolve_entity_keyword(entity_zhs, neo4j_driver=neo4j_driver)
    records = search_segments(keyword_info["keyword"], top_k=top_k, config=config, score_threshold=score_threshold)
    announcements = collapse_segments_by_source(records, max_docs=max_docs)
    warnings = list(keyword_info.get("warnings", []))
    if not records:
        warnings.append(f"No Dify announcement segments found for keyword={keyword_info['keyword']!r}.")
    return {
        "entity_zhs": entity_zhs,
        "keyword": keyword_info["keyword"],
        "name_eng": keyword_info.get("name_eng"),
        "keyword_source": keyword_info.get("source"),
        "records": records,
        "announcements": announcements,
        "warnings": warnings,
        "causal_note": "Dify announcement retrieval only provides version-context candidates; sentiment change must be checked with EA/baseline/evidence_judge.",
    }


if __name__ == "__main__":
    # Example: uses env vars. For Chinese entities, pass neo4j_driver from your app layer.
    print(search_announcements_for_entity("Acrobatics", top_k=5, max_docs=3))
