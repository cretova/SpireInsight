from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class LatencyMetrics(BaseModel):
    total_seconds: Optional[float] = None
    main_agent_run_seconds: Optional[float] = None
    initialization_seconds: Optional[float] = None
    close_seconds: Optional[float] = None
    p50_seconds: Optional[float] = None
    p90_seconds: Optional[float] = None
    step_seconds: List[float] = Field(default_factory=list)


class StepMetrics(BaseModel):
    planned_step_count: int = 0
    executed_step_count: int = 0
    tool_call_count: int = 0
    llm_aggregation_count: int = 0
    retry_count: int = 0
    rejected_count: int = 0
    rewrite_count: int = 0
    recovered_after_rejection: bool = False
    fatal_error_detected: bool = False

    # `reflection_checked` means MainAgent wrote a reflection decision record.
    # `reflection_supplement_triggered` means a second supplement workflow actually ran.
    reflection_checked: bool = False
    reflection_triggered: bool = False  # backward-compatible alias; means checked in older logs.
    reflection_supplement_triggered: bool = False
    reflection_decision: Optional[str] = None
    reflection_supplement_steps: int = 0


class ToolAccuracyMetrics(BaseModel):
    expected_tool_total: int = 0
    expected_tool_match_count: int = 0
    tool_call_accuracy: Optional[float] = None
    mismatches: List[Dict[str, Any]] = Field(default_factory=list)
    unknown_actual_tool_count: int = 0


class EvidenceJudgeMetrics(BaseModel):
    has_evidence_judge: bool = False
    has_llm_aggregation: bool = False
    evidence_judge_before_aggregation: Optional[bool] = None
    evidence_judge_count: int = 0
    llm_aggregation_count: int = 0
    final_causal_strength: Optional[str] = None
    final_evidence_status: Optional[str] = None
    should_refuse_strong_answer: Optional[bool] = None
    no_data_detected: Optional[bool] = None
    low_sample_detected: Optional[bool] = None
    required_user_facing_disclaimer: Optional[str] = None
    max_evidence_level: Optional[int] = None
    rejected_claim_count: int = 0
    weak_claim_count: int = 0


class NoDataMetrics(BaseModel):
    low_sample_detected: bool = False
    no_data_detected: bool = False
    no_data_refusal_detected: bool = False
    no_data_refusal_correct: Optional[bool] = None
    min_sample_observed: Optional[int] = None
    sample_sizes_observed: List[int] = Field(default_factory=list)
    detected_markers: List[str] = Field(default_factory=list)
    source: str = "structured_evidence_judge_or_player_profile"


class CostMetrics(BaseModel):
    # Generic cost fields. Use these in dashboards.
    currency: str = "USD"
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    estimated_cost: Optional[float] = None
    cost_per_minute: Optional[float] = None

    # Backward-compatible USD fields. Populated only when currency == USD or legacy env is used.
    llm_cost_usd: Optional[float] = None
    cost_per_minute_usd: Optional[float] = None

    llm_call_count: int = 0
    error_count: int = 0
    pricing_source: str = "tracked_llm_calls_if_available_else_output_text_estimate"
    estimation_quality: str = "rough"


class RunMetricsSchema(BaseModel):
    schema_version: str = "sts2_run_metrics_v2"
    run_id: str
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    user_query: str = ""
    normalized_query: str = ""
    intent_type: str = ""
    route_status: str = ""
    final_status: str = "unknown"
    end_to_end_success: bool = False
    final_answer_chars: int = 0
    error_type: Optional[str] = None
    error_message: Optional[str] = None

    latency: LatencyMetrics = Field(default_factory=LatencyMetrics)
    steps: StepMetrics = Field(default_factory=StepMetrics)
    tool_accuracy: ToolAccuracyMetrics = Field(default_factory=ToolAccuracyMetrics)
    evidence_judge: EvidenceJudgeMetrics = Field(default_factory=EvidenceJudgeMetrics)
    no_data: NoDataMetrics = Field(default_factory=NoDataMetrics)
    cost: CostMetrics = Field(default_factory=CostMetrics)

    task_results_summary: List[Dict[str, Any]] = Field(default_factory=list)
    audit_log_summary: Dict[str, Any] = Field(default_factory=dict)
    extra: Dict[str, Any] = Field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        if hasattr(self, "model_dump"):
            return self.model_dump()
        return self.dict()
