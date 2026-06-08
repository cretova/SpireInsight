"""Lightweight LLM usage tracker for STS2 agent runtime metrics.

Supports USD or CNY prices. Default currency is read from:
    LLM_COST_CURRENCY=USD|CNY

Price env vars, per 1M tokens:
    DEEPSEEK_INPUT_USD_PER_1M / DEEPSEEK_OUTPUT_USD_PER_1M
    DEEPSEEK_INPUT_CNY_PER_1M / DEEPSEEK_OUTPUT_CNY_PER_1M

The token estimator is approximate unless provider usage metadata is available.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class LLMCallRecord:
    call_id: str
    run_id: str
    call_name: str
    model: str
    status: str
    start_time: str
    seconds: float
    currency: str
    estimated_input_tokens: int
    estimated_output_tokens: int
    estimated_total_tokens: int
    estimated_cost: Optional[float]
    estimated_cost_usd: Optional[float]
    input_chars: int
    output_chars: int
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class LLMUsageTracker:
    """Collect per-run LLM usage records with approximate token/cost estimates."""

    def __init__(
        self,
        run_id: Optional[str] = None,
        model: str = "deepseek-chat",
        logs_dir: str | os.PathLike[str] = "agents/logs/llm_usage",
        currency: Optional[str] = None,
        input_price_per_1m: Optional[float] = None,
        output_price_per_1m: Optional[float] = None,
    ) -> None:
        self.run_id = run_id or uuid.uuid4().hex[:10]
        self.default_model = model
        self.logs_dir = Path(logs_dir)
        self.currency = self._normalize_currency(currency or os.getenv("LLM_COST_CURRENCY") or "USD")
        self.input_price_per_1m = self._read_price(input_price_per_1m, "INPUT")
        self.output_price_per_1m = self._read_price(output_price_per_1m, "OUTPUT")
        self.records: List[LLMCallRecord] = []

    @staticmethod
    def _normalize_currency(value: str) -> str:
        value = str(value or "USD").strip().upper()
        return value if value in {"USD", "CNY"} else "USD"

    def _read_price(self, value: Optional[float], side: str) -> Optional[float]:
        if value is not None:
            try:
                return float(value)
            except Exception:
                return None

        candidates = [
            f"DEEPSEEK_{side}_{self.currency}_PER_1M",
            f"LLM_{side}_{self.currency}_PER_1M",
        ]
        # Backward compatibility.
        if self.currency == "USD":
            candidates.extend([f"DEEPSEEK_{side}_USD_PER_1M"])
        elif self.currency == "CNY":
            candidates.extend([f"DEEPSEEK_{side}_CNY_PER_1M"])

        for env_name in candidates:
            raw = os.getenv(env_name)
            if raw in {None, ""}:
                continue
            try:
                return float(raw)
            except Exception:
                continue
        return None

    @staticmethod
    def now_iso() -> str:
        return datetime.now().astimezone().isoformat(timespec="seconds")

    @staticmethod
    def stringify_prompt(prompt: Any) -> str:
        if isinstance(prompt, str):
            return prompt
        try:
            return json.dumps(prompt, ensure_ascii=False, default=str)
        except Exception:
            return str(prompt)

    @staticmethod
    def stringify_response(response: Any) -> str:
        if response is None:
            return ""
        if isinstance(response, str):
            return response
        content = getattr(response, "content", None)
        if content is not None:
            return str(content)
        try:
            if hasattr(response, "model_dump"):
                return json.dumps(response.model_dump(), ensure_ascii=False, default=str)
            if hasattr(response, "dict"):
                return json.dumps(response.dict(), ensure_ascii=False, default=str)
        except Exception:
            pass
        return str(response)

    @staticmethod
    def _extract_provider_usage(response: Any) -> Dict[str, Optional[int]]:
        """Best-effort extraction of provider-reported usage metadata."""
        candidates = []
        for attr in ["usage_metadata", "response_metadata", "llm_output"]:
            value = getattr(response, attr, None)
            if isinstance(value, dict):
                candidates.append(value)
        if isinstance(response, dict):
            candidates.append(response)
        for payload in candidates:
            usage = payload.get("token_usage") if isinstance(payload.get("token_usage"), dict) else payload
            input_tokens = usage.get("input_tokens") or usage.get("prompt_tokens")
            output_tokens = usage.get("output_tokens") or usage.get("completion_tokens")
            total_tokens = usage.get("total_tokens")
            try:
                input_i = int(input_tokens) if input_tokens is not None else None
            except Exception:
                input_i = None
            try:
                output_i = int(output_tokens) if output_tokens is not None else None
            except Exception:
                output_i = None
            try:
                total_i = int(total_tokens) if total_tokens is not None else None
            except Exception:
                total_i = None
            if input_i is not None or output_i is not None or total_i is not None:
                if total_i is not None and input_i is not None and output_i is None:
                    output_i = max(0, total_i - input_i)
                if total_i is not None and output_i is not None and input_i is None:
                    input_i = max(0, total_i - output_i)
                return {"input_tokens": input_i, "output_tokens": output_i, "total_tokens": total_i}
        return {"input_tokens": None, "output_tokens": None, "total_tokens": None}

    @staticmethod
    def estimate_tokens(text: Any) -> int:
        s = LLMUsageTracker.stringify_prompt(text)
        if not s:
            return 0
        cjk = sum(1 for ch in s if "\u4e00" <= ch <= "\u9fff")
        other = max(0, len(s) - cjk)
        return int(cjk / 1.3 + other / 4.0) + 1

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> Optional[float]:
        if self.input_price_per_1m is None or self.output_price_per_1m is None:
            return None
        return round(
            input_tokens * self.input_price_per_1m / 1_000_000
            + output_tokens * self.output_price_per_1m / 1_000_000,
            8,
        )

    def add_record(
        self,
        call_name: str,
        prompt: Any,
        response: Any = None,
        *,
        seconds: float = 0.0,
        status: str = "success",
        model: Optional[str] = None,
        error: Optional[BaseException] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> LLMCallRecord:
        prompt_text = self.stringify_prompt(prompt)
        response_text = self.stringify_response(response)

        usage = self._extract_provider_usage(response)
        input_tokens = usage.get("input_tokens") or self.estimate_tokens(prompt_text)
        output_tokens = usage.get("output_tokens") or self.estimate_tokens(response_text)
        total_tokens = usage.get("total_tokens") or (input_tokens + output_tokens)

        estimated_cost = self.estimate_cost(input_tokens, output_tokens)
        record = LLMCallRecord(
            call_id=uuid.uuid4().hex[:12],
            run_id=self.run_id,
            call_name=str(call_name or "llm_call"),
            model=model or self.default_model,
            status=status,
            start_time=self.now_iso(),
            seconds=round(float(seconds or 0.0), 3),
            currency=self.currency,
            estimated_input_tokens=int(input_tokens),
            estimated_output_tokens=int(output_tokens),
            estimated_total_tokens=int(total_tokens),
            estimated_cost=estimated_cost,
            estimated_cost_usd=estimated_cost if self.currency == "USD" else None,
            input_chars=len(prompt_text),
            output_chars=len(response_text),
            error_type=type(error).__name__ if error else None,
            error_message=str(error)[:500] if error else None,
            metadata=metadata or {},
        )
        self.records.append(record)
        return record

    def tracked_invoke(
        self,
        call_name: str,
        llm: Any,
        prompt: Any,
        *,
        model: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Any:
        t0 = time.perf_counter()
        try:
            response = llm.invoke(prompt)
            self.add_record(
                call_name=call_name,
                prompt=prompt,
                response=response,
                seconds=time.perf_counter() - t0,
                status="success",
                model=model or getattr(llm, "model", None) or self.default_model,
                metadata=metadata,
            )
            return response
        except Exception as exc:
            self.add_record(
                call_name=call_name,
                prompt=prompt,
                response="",
                seconds=time.perf_counter() - t0,
                status="error",
                model=model or getattr(llm, "model", None) or self.default_model,
                error=exc,
                metadata=metadata,
            )
            raise

    def summary(self) -> Dict[str, Any]:
        total_input = sum(r.estimated_input_tokens for r in self.records)
        total_output = sum(r.estimated_output_tokens for r in self.records)
        total_tokens = sum(r.estimated_total_tokens for r in self.records)
        costs = [r.estimated_cost for r in self.records if r.estimated_cost is not None]
        usd_costs = [r.estimated_cost_usd for r in self.records if r.estimated_cost_usd is not None]
        return {
            "run_id": self.run_id,
            "currency": self.currency,
            "llm_call_count": len(self.records),
            "estimated_input_tokens": total_input,
            "estimated_output_tokens": total_output,
            "estimated_total_tokens": total_tokens,
            "estimated_cost": round(sum(costs), 8) if costs else None,
            "estimated_cost_usd": round(sum(usd_costs), 8) if usd_costs else None,
            "error_count": sum(1 for r in self.records if r.status != "success"),
            "pricing": {
                "input_price_per_1m": self.input_price_per_1m,
                "output_price_per_1m": self.output_price_per_1m,
                "currency": self.currency,
            },
            "records": [asdict(r) for r in self.records],
        }

    def write_jsonl(self) -> Optional[str]:
        if not self.records:
            return None
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        path = self.logs_dir / "llm_usage.jsonl"
        with path.open("a", encoding="utf-8") as f:
            for record in self.records:
                f.write(json.dumps(asdict(record), ensure_ascii=False, default=str) + "\n")
        return str(path)
