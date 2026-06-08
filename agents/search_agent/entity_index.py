# search_agent/entity_index.py
from __future__ import annotations

import csv
import os
from functools import lru_cache
from typing import Any, Dict, List, Optional

DEFAULT_ENTITY_INDEX_PATH = os.getenv(
    "STS2_ENTITY_INDEX_CSV",
    os.path.join(os.path.dirname(__file__), "sts2_entity_index.csv"),
)


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except Exception:
        return default


def _candidate_csv_paths(csv_path: str) -> List[str]:
    """Return possible index csv paths, keeping the user-specified path first."""
    paths: List[str] = []
    if csv_path:
        paths.append(csv_path)

    here = os.path.dirname(os.path.abspath(__file__))
    cwd = os.getcwd()
    paths.extend([
        os.path.join(here, "sts2_entity_index.csv"),
        os.path.join(cwd, "search_agent", "sts2_entity_index.csv"),
        os.path.join(cwd, "sts2_entity_index.csv"),
        os.path.join(os.path.dirname(here), "search_agent", "sts2_entity_index.csv"),
    ])

    # Also useful in notebook/sandbox debugging. Harmless in production if absent.
    paths.append("/mnt/data/sts2_entity_index.csv")

    seen = set()
    out: List[str] = []
    for p in paths:
        p = os.path.abspath(os.path.expanduser(str(p)))
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


@lru_cache(maxsize=8)
def load_entity_index(csv_path: str = DEFAULT_ENTITY_INDEX_PATH) -> Dict[str, Any]:
    """Load local entity id index generated from enhanced_text tags.

    Returns maps:
    - id_to_record: entity_id -> metadata
    - canonical_to_ids: canonical_entity -> [entity_id]
    - entity_key_to_id: TYPE-name -> entity_id
    """
    id_to_record: Dict[int, Dict[str, Any]] = {}
    canonical_to_ids: Dict[str, List[int]] = {}
    entity_key_to_id: Dict[str, int] = {}

    attempted_paths = _candidate_csv_paths(csv_path)
    actual_path = next((p for p in attempted_paths if os.path.exists(p)), None)

    if not actual_path:
        return {
            "csv_path": os.path.abspath(os.path.expanduser(str(csv_path))),
            "attempted_paths": attempted_paths,
            "load_ok": False,
            "warning": f"entity index csv not found. attempted_paths={attempted_paths}",
            "id_to_record": id_to_record,
            "canonical_to_ids": canonical_to_ids,
            "entity_key_to_id": entity_key_to_id,
        }

    with open(actual_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            entity_id = _safe_int(row.get("entity_id"), default=-1)
            if entity_id < 0:
                continue

            entity_type = str(row.get("entity_type") or "").strip()
            canonical = str(row.get("canonical_entity") or "").strip()
            entity_key = str(row.get("entity_key") or "").strip()
            if not canonical:
                continue

            if not entity_key:
                entity_key = f"{entity_type}-{canonical}" if entity_type else canonical

            rec = {
                "entity_id": entity_id,
                "entity_type": entity_type,
                "canonical_entity": canonical,
                "entity_key": entity_key,
                "comment_count": _safe_int(row.get("comment_count"), default=0),
            }
            id_to_record[entity_id] = rec
            canonical_to_ids.setdefault(canonical, []).append(entity_id)
            entity_key_to_id[entity_key] = entity_id

    for canonical, ids in list(canonical_to_ids.items()):
        canonical_to_ids[canonical] = sorted(set(ids))

    return {
        "csv_path": actual_path,
        "attempted_paths": attempted_paths,
        "load_ok": True,
        "warning": None,
        "id_to_record": id_to_record,
        "canonical_to_ids": canonical_to_ids,
        "entity_key_to_id": entity_key_to_id,
    }


def resolve_entity_ids(
    terms: List[str],
    entity_types: Optional[List[str]] = None,
    csv_path: str = DEFAULT_ENTITY_INDEX_PATH,
) -> List[int]:
    """Resolve canonical names or TYPE-name keys to entity ids."""
    index = load_entity_index(csv_path)
    canonical_to_ids = index.get("canonical_to_ids", {}) or {}
    entity_key_to_id = index.get("entity_key_to_id", {}) or {}
    id_to_record = index.get("id_to_record", {}) or {}

    type_filter = {str(x).strip() for x in (entity_types or []) if str(x).strip()}
    out: List[int] = []

    for raw in terms or []:
        term = str(raw or "").strip()
        if not term:
            continue

        if term in entity_key_to_id:
            entity_id = int(entity_key_to_id[term])
            rec = id_to_record.get(entity_id, {}) or {}
            if not type_filter or rec.get("entity_type") in type_filter:
                out.append(entity_id)
            continue

        # If user passed "TYPE-name", also try the suffix as canonical.
        candidates = [term]
        if "-" in term:
            candidates.append(term.split("-", 1)[1].strip())

        for candidate in candidates:
            for entity_id in canonical_to_ids.get(candidate, []) or []:
                rec = id_to_record.get(int(entity_id), {}) or {}
                if type_filter and rec.get("entity_type") not in type_filter:
                    continue
                out.append(int(entity_id))

    seen = set()
    return [x for x in out if not (x in seen or seen.add(x))]


def coerce_int_list(value: Any) -> List[int]:
    """Coerce PostgreSQL integer[] values to List[int]."""
    if value is None:
        return []
    if isinstance(value, list):
        raw_values = value
    elif isinstance(value, tuple) or isinstance(value, set):
        raw_values = list(value)
    else:
        # psycopg2 usually returns list for int[], but DataFrame/JSON layers may stringify it.
        text = str(value).strip()
        if not text or text in {"{}", "[]", "None", "nan", "NaN"}:
            return []
        text = text.strip("{}[]")
        raw_values = [x.strip() for x in text.split(",")]

    out: List[int] = []
    for item in raw_values:
        if item is None or str(item).strip() == "":
            continue
        try:
            out.append(int(item))
        except Exception:
            continue
    return out


def ids_to_entity_records(
    entity_ids: List[int],
    csv_path: str = DEFAULT_ENTITY_INDEX_PATH,
) -> List[Dict[str, Any]]:
    index = load_entity_index(csv_path)
    id_to_record = index.get("id_to_record", {}) or {}
    records: List[Dict[str, Any]] = []
    for entity_id in coerce_int_list(entity_ids):
        rec = id_to_record.get(entity_id)
        if rec:
            records.append(dict(rec))
    return records


def ids_to_entity_names(
    entity_ids: List[int],
    csv_path: str = DEFAULT_ENTITY_INDEX_PATH,
) -> List[str]:
    names: List[str] = []
    for rec in ids_to_entity_records(entity_ids, csv_path=csv_path):
        name = rec.get("canonical_entity")
        if name:
            names.append(str(name))
    seen = set()
    return [x for x in names if not (x in seen or seen.add(x))]

# Backward-compatible name used by older patches.
def index_status(csv_path: str = DEFAULT_ENTITY_INDEX_PATH) -> Dict[str, Any]:
    debug = get_entity_index_debug(csv_path)
    return {
        "csv_path": debug.get("csv_path"),
        "attempted_paths": debug.get("attempted_paths"),
        "load_ok": debug.get("load_ok"),
        "warning": debug.get("warning"),
        "entity_count": debug.get("entity_count"),
    }

def get_entity_index_debug(
    sample_terms=None,
    csv_path: str = DEFAULT_ENTITY_INDEX_PATH,
) -> Dict[str, Any]:
    """
    运行时 debug：检查实体索引 CSV 是否加载成功，以及样例词能否解析出 ID。
    """
    sample_terms = sample_terms or []

    try:
        index = load_entity_index(csv_path)
    except Exception as exc:
        return {
            "csv_path": csv_path,
            "load_ok": False,
            "warning": f"load_entity_index failed: {exc}",
            "entity_count": 0,
            "sample_term_resolved_ids": {},
        }

    id_to_record = index.get("id_to_record", {}) or {}

    sample_term_resolved_ids = {}
    for term in sample_terms:
        term = str(term or "").strip()
        if not term:
            continue
        try:
            sample_term_resolved_ids[term] = resolve_entity_ids([term], csv_path=csv_path)
        except Exception as exc:
            sample_term_resolved_ids[term] = f"resolve failed: {exc}"

    return {
        "csv_path": index.get("csv_path", csv_path),
        "load_ok": bool(index.get("load_ok")),
        "warning": index.get("warning"),
        "entity_count": len(id_to_record),
        "sample_records": list(id_to_record.values())[:5],
        "sample_term_resolved_ids": sample_term_resolved_ids,
    }


# 兼容旧名字，如果有地方还在调 index_status
def index_status(csv_path: str = DEFAULT_ENTITY_INDEX_PATH) -> Dict[str, Any]:
    return get_entity_index_debug(csv_path=csv_path)