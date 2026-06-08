from __future__ import annotations

import json
import os
from pathlib import Path
from statistics import median
from typing import Any, Dict, Iterable, List, Optional

from .run_metrics_schema import RunMetricsSchema


def _project_root_from_this_file() -> Path:
    # agents/metrics/metrics_writer.py -> project root
    return Path(__file__).resolve().parents[2]


class MetricsWriter:
    """Append-only writer for run-level metrics.

    Default output:
    - agents/logs/run_metrics.jsonl
    - agents/logs/run_metrics/<run_id>.json
    """

    def __init__(self, logs_dir: Optional[str | os.PathLike[str]] = None) -> None:
        if logs_dir is None:
            logs_dir = _project_root_from_this_file() / "agents" / "logs"
        self.logs_dir = Path(logs_dir).expanduser().resolve()
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.logs_dir / "run_metrics.jsonl"
        self.single_dir = self.logs_dir / "run_metrics"
        self.single_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _to_dict(metrics: RunMetricsSchema | Dict[str, Any]) -> Dict[str, Any]:
        if isinstance(metrics, RunMetricsSchema):
            return metrics.to_dict()
        return dict(metrics)

    def write(self, metrics: RunMetricsSchema | Dict[str, Any]) -> Dict[str, str]:
        payload = self._to_dict(metrics)
        run_id = str(payload.get("run_id") or "unknown_run")

        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")

        single_path = self.single_dir / f"{run_id}.json"
        with single_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2, default=str)

        return {
            "jsonl_path": str(self.jsonl_path),
            "single_run_path": str(single_path),
        }

    def load_recent(self, limit: int = 200) -> List[Dict[str, Any]]:
        if not self.jsonl_path.exists():
            return []
        lines = self.jsonl_path.read_text(encoding="utf-8").splitlines()
        records: List[Dict[str, Any]] = []
        for line in lines[-max(1, int(limit)):]:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except Exception:
                continue
        return records

    def summarize_recent(self, limit: int = 200) -> Dict[str, Any]:
        records = self.load_recent(limit=limit)
        if not records:
            return {"count": 0}

        latencies = [
            r.get("latency", {}).get("total_seconds")
            for r in records
            if isinstance(r.get("latency", {}).get("total_seconds"), (int, float))
        ]
        successes = [bool(r.get("end_to_end_success")) for r in records]
        tool_acc_values = [
            r.get("tool_accuracy", {}).get("tool_call_accuracy")
            for r in records
            if isinstance(r.get("tool_accuracy", {}).get("tool_call_accuracy"), (int, float))
        ]

        def percentile(values: List[float], pct: float) -> Optional[float]:
            if not values:
                return None
            ordered = sorted(float(v) for v in values)
            if len(ordered) == 1:
                return round(ordered[0], 3)
            pos = (len(ordered) - 1) * pct
            lo = int(pos)
            hi = min(lo + 1, len(ordered) - 1)
            frac = pos - lo
            return round(ordered[lo] * (1 - frac) + ordered[hi] * frac, 3)

        return {
            "count": len(records),
            "end_to_end_success_rate": round(sum(successes) / len(successes), 4) if successes else None,
            "avg_latency_seconds": round(sum(latencies) / len(latencies), 3) if latencies else None,
            "p50_latency_seconds": percentile(latencies, 0.50),
            "p90_latency_seconds": percentile(latencies, 0.90),
            "avg_tool_call_accuracy": round(sum(tool_acc_values) / len(tool_acc_values), 4) if tool_acc_values else None,
        }


def write_run_metrics(
    metrics: RunMetricsSchema | Dict[str, Any],
    logs_dir: Optional[str | os.PathLike[str]] = None,
) -> Dict[str, str]:
    return MetricsWriter(logs_dir=logs_dir).write(metrics)
