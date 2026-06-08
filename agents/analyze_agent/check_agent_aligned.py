"""
Aligned CheckAgent for the Slay the Spire 2 Steam-review sentiment QA system.

Design goals
------------
1. Keep backward compatibility with the current AnalyzeAgent contract:
   audit_single_step(...) returns an object with is_passed, audit_opinion,
   feedback_reason; log_record(...) keeps the same positional arguments;
   generate_final_package() can still be ignored safely.
2. Add production-friendly observability: structured audit result fields,
   run_id, ISO timestamps, completion summary, TXT + JSON log files, and an
   in-memory last_audit_package.
3. Avoid hard dependency on DeepSeek during local/offline tests. If no API key
   or the LLM audit fails, a deterministic rule-based auditor is used.
4. Respect project-specific guardrails: zero/100% sentiment is valid evidence,
   DataFrame boards are allowed to remain in memory, and entity near-synonyms
   are tolerated.

Typical usage inside AnalyzeAgent remains unchanged:
---------------------------------------------------
check_inspector = CheckAgent()
judgment = check_inspector.audit_single_step(idx, step, output, ledger)
check_inspector.log_record(idx, step, output, judgment.audit_opinion, retry, judgment.feedback_reason)
completion_summary, audit_text = check_inspector.generate_final_package()

Recommended product-facing usage:
--------------------------------
package = check_inspector.generate_audit_package()
print(package.log_file_path)
print(package.completion_summary)
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import traceback
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

try:  # Optional at import time; local tests should not fail without langchain_deepseek.
    from langchain_deepseek import ChatDeepSeek
except Exception:  # pragma: no cover
    ChatDeepSeek = None  # type: ignore


AuditOpinion = Literal[
    "PASSED",
    "REJECTED_OFF_TOPIC",
    "REJECTED_EMPTY",
    "REJECTED_ERROR",
    "REJECTED_UNSAFE_CAUSAL",
]

RequiredAction = Literal[
    "continue",
    "retry_same_step",
    "rewrite_step",
    "skip_step",
    "abort_workflow",
]

EvidenceQuality = Literal["strong", "medium", "weak", "none", "error"]


class AuditResultSchema(BaseModel):
    """Single-step audit verdict consumed by AnalyzeAgent."""

    # Backward-compatible fields used by the current AnalyzeAgent.
    is_passed: bool = Field(..., description="Whether the step output is acceptable.")
    audit_opinion: AuditOpinion = Field(..., description="Coarse audit classification.")
    feedback_reason: str = Field("无", description="Concrete fix instruction if rejected; '无' if passed.")

    # New fields for observability and orchestration.
    required_action: RequiredAction = Field("continue", description="Suggested next orchestration action.")
    evidence_quality: EvidenceQuality = Field("medium", description="How useful the output is as evidence.")
    step_index: Optional[int] = None
    expected_tool: Optional[str] = None
    output_digest: str = ""
    detected_issues: List[str] = Field(default_factory=list)
    guardrail_notes: List[str] = Field(default_factory=list)
    suggested_fix: str = ""
    raw_llm_used: bool = False

    # Metrics / EvalOps fields. These make tool-call accuracy deterministic.
    actual_tool_name: Optional[str] = None
    tool_name_match: Optional[bool] = None
    tool_name_mismatch_reason: str = ""


class AuditLogRecord(BaseModel):
    """One persisted runtime audit record."""

    timestamp: str
    run_id: str
    step_index: int
    retry_attempt: int
    plan_slice: str
    execution_output: str
    audit_status: str
    feedback_reason: str = "无"
    expected_tool: Optional[str] = None
    evidence_quality: Optional[EvidenceQuality] = None
    required_action: Optional[RequiredAction] = None
    output_digest: str = ""
    metadata: Dict[str, Any] = Field(default_factory=dict)

    # Copied from AuditResultSchema / derived from execution output.
    actual_tool_name: Optional[str] = None
    tool_name_match: Optional[bool] = None
    tool_name_mismatch_reason: str = ""


class AuditPackageSchema(BaseModel):
    """Final package generated at the end of an AnalyzeAgent run."""

    run_id: str
    status: Literal["success", "partial_success", "failed", "empty"]
    completion_summary: Dict[str, Any]
    log_file_path: Optional[str] = None
    json_file_path: Optional[str] = None
    log_text: str
    logs: List[AuditLogRecord] = Field(default_factory=list)
    generated_at: str


# Pydantic v2 compatibility when using postponed annotations.
try:  # pragma: no cover
    _ns = {
        "Any": Any,
        "Dict": Dict,
        "List": List,
        "Optional": Optional,
        "Tuple": Tuple,
        "Literal": Literal,
        "AuditOpinion": AuditOpinion,
        "RequiredAction": RequiredAction,
        "EvidenceQuality": EvidenceQuality,
        "AuditResultSchema": AuditResultSchema,
        "AuditLogRecord": AuditLogRecord,
        "AuditPackageSchema": AuditPackageSchema,
    }
    for _model in (AuditResultSchema, AuditLogRecord, AuditPackageSchema):
        if hasattr(_model, "model_rebuild"):
            _model.model_rebuild(_types_namespace=_ns)
except Exception:
    pass


class CheckAgent:
    """Quality gate for each AnalyzeAgent step.

    The class intentionally combines a deterministic auditor with an optional
    LLM auditor. Deterministic checks catch hard failures fast; the LLM layer is
    only used when available and useful.
    """

    TOOL_MARKERS: Dict[str, Tuple[str, ...]] = {
        "tool_entity_resolver": ("Entity Resolver", "实体解析", "标准实体解析", "canonical_name"),
        "tool_player_profile": ("物理算子执行成功", "玩家画像", "过滤统计事实资产", "positive_ratio"),
        "tool_discovery_probe": ("Discovery probe", "候选发现", "candidate_entities", "candidate_topics", "followup_suggestions"),
        "tool_baseline_trend": ("Baseline Trend", "整体基线趋势", "global_baseline", "difference_in_difference"),
        "tool_execute_ea": ("EA", "版本公告时序", "matched_announcements", "safe_interpretation"),
        "tool_execute_pp": ("PP", "玩家行为相关性", "coefficient", "p_value", "effect_size"),
        "tool_execute_ep": ("EP", "实体-玩家", "sentiment_slice", "theme_extraction", "opinion_contrast"),
        "tool_execute_ee": ("EE", "实体关系", "pmi", "co_mentioned", "knowledge_graph"),
        "tool_evidence_judge": ("Evidence Judge", "证据审查", "approved_claims", "causal_warnings"),
        "llm_aggregation": ("结论", "总结", "不确定", "玩家", "样本"),
    }

    FATAL_ERROR_PATTERNS: Tuple[str, ...] = (
        "物理算子崩溃报警",
        "Traceback (most recent call last)",
        "Traceback",
        "RuntimeError",
        "TypeError",
        "ValueError",
        "KeyError",
        "database_error",
        "数据库底层抛错",
        "Exception:",
        "ModuleNotFoundError",
        "ImportError",
        "DeepSeek 服务器持续拥挤",
    )

    WEAK_BUT_VALID_PATTERNS: Tuple[str, ...] = (
        "no_results_found",
        "样本量不足",
        "insufficient",
        "没有找到",
        "未检索到",
        "低置信度",
        "unresolved",
    )

    PROJECT_GUARDRAILS: Tuple[str, ...] = (
        "数据极端不是 BUG：0 条爆款、0.0% 好评或 100% 差评可能是客观样本结果。",
        "内存账本不可见：reviews_mother_board 等 DataFrame 不需要在文本输出中完整打印。",
        "实体近义词宽容：短名、全称、别名之间的语义补全不应被视为偏题。",
        "实体名称先对齐再判断：如果原词与输出实体可由 entity_alignment/entity_resolver 映射到同一 canonical，不得因字面名称不同打回。",
        "未经过 entity_resolver 前，不得仅因实体名陌生或俗称不在知识库中而判定偏题。",
        "EA / baseline / PP 只能支持关联或趋势提示，不能单独证明强因果。",
        "EP/EE/player_profile 等上游证据包中的玩家原文或证据句不是系统最终结论；强因果拦截主要作用于 llm_aggregation。",
    )

    def __init__(
        self,
        model: str = "deepseek-chat",
        api_key_env: str = "DEEPSEEK_API_KEY",
        temperature: float = 0.0,
        enable_llm_audit: bool = True,
        strict_mode: bool = False,
        logs_dir: Optional[str | os.PathLike[str]] = None,
        max_output_log_chars: int = 4000,
        llm_usage_tracker: Any = None,
    ) -> None:
        self.run_id = self._new_run_id()
        self.strict_mode = strict_mode
        self.enable_llm_audit = enable_llm_audit
        self.max_output_log_chars = max(200, int(max_output_log_chars))
        self.audit_logs: List[Dict[str, Any]] = []
        self.last_audit_package: Optional[AuditPackageSchema] = None
        self.llm_usage_tracker = llm_usage_tracker
        # Lazy-loaded entity alignment detail function. Avoid loading BERT/BGE at import time.
        self._entity_alignment_detail_func = None

        self.logs_dir = Path(logs_dir).expanduser().resolve() if logs_dir else self._default_logs_dir()

        self.llm = None
        self.structured_audit_llm = None
        if enable_llm_audit and ChatDeepSeek is not None:
            api_key = os.getenv(api_key_env)
            if api_key:
                try:
                    self.llm = ChatDeepSeek(model=model, api_key=api_key, temperature=temperature)
                    self.structured_audit_llm = self.llm.with_structured_output(AuditResultSchema)
                except Exception:
                    self.llm = None
                    self.structured_audit_llm = None

    # ------------------------------------------------------------------
    # Public API used by AnalyzeAgent
    # ------------------------------------------------------------------
    def audit_single_step(
        self,
        step_index: int,
        plan_slice: str,
        tool_output: str,
        global_ledger: Dict[str, Any],
    ) -> AuditResultSchema:
        """Audit one executed step and return a structured verdict."""

        plan_slice = str(plan_slice or "")
        tool_output = str(tool_output or "")
        expected_tool = self._extract_expected_tool(plan_slice)
        digest = self._digest(tool_output)

        deterministic = self._deterministic_audit(
            step_index=step_index,
            plan_slice=plan_slice,
            tool_output=tool_output,
            global_ledger=global_ledger,
            expected_tool=expected_tool,
            output_digest=digest,
        )
        deterministic = self._attach_tool_identity_metrics(
            deterministic,
            expected_tool,
            self._extract_actual_tool_name(tool_output, expected_tool=expected_tool),
            deterministic.tool_name_mismatch_reason,
        )

        # Entity alignment context is advisory. It helps the LLM judge whether
        # “猎豹 / 静默猎手 / The Silent” or short names / canonical names refer to
        # the same entity. It must never make a physical tool error look valid.
        entity_alignment_context = self._build_entity_alignment_context(
            plan_slice=plan_slice,
            tool_output=tool_output,
            global_ledger=global_ledger,
        )
        if entity_alignment_context.get("has_alignment_overlap"):
            deterministic.guardrail_notes.append(
                "实体对齐上下文显示计划、原问题或输出中存在 canonical 实体重叠；不得因别名/短名差异判定偏题。"
            )

        # Hard failures should not be delegated to the LLM; they are actionable.
        # 注意：REJECTED_UNSAFE_CAUSAL 不再在这里硬返回。
        # 因果/强措辞判断容易出现“不能证明/不构成因果/不是核心原因”这类否定语境误杀，
        # 因此交给 LLM 结合上下文做语义审查；LLM 不可用时再回退到确定性结果。
        if (
            not deterministic.is_passed
            and (
                deterministic.audit_opinion in {"REJECTED_ERROR", "REJECTED_EMPTY"}
                or "tool_name_mismatch" in (deterministic.detected_issues or [])
            )
        ):
            return deterministic

        if self.structured_audit_llm is None:
            return deterministic

        try:
            llm_judgment = self._llm_audit(
                step_index=step_index,
                plan_slice=plan_slice,
                tool_output=tool_output,
                global_ledger=global_ledger,
                deterministic_hint=deterministic,
                entity_alignment_context=entity_alignment_context,
            )
            llm_judgment.step_index = step_index
            llm_judgment.expected_tool = expected_tool
            llm_judgment.output_digest = digest
            llm_judgment.raw_llm_used = True
            llm_judgment = self._attach_tool_identity_metrics(
                llm_judgment,
                expected_tool,
                self._extract_actual_tool_name(tool_output, expected_tool=expected_tool),
                llm_judgment.tool_name_mismatch_reason,
            )
            llm_judgment.guardrail_notes = list({*llm_judgment.guardrail_notes, *deterministic.guardrail_notes})
            postprocessed = self._postprocess_llm_judgment(llm_judgment, deterministic, entity_alignment_context)
            return self._attach_tool_identity_metrics(
                postprocessed,
                expected_tool,
                self._extract_actual_tool_name(tool_output, expected_tool=expected_tool),
                postprocessed.tool_name_mismatch_reason,
            )
        except Exception as exc:
            deterministic.guardrail_notes.append(
                f"LLM 审计不可用，已回退到确定性审计：{exc}"
            )
            if deterministic.is_passed:
                deterministic.required_action = "continue"
                deterministic.feedback_reason = "无"
            return deterministic

    def log_record(
        self,
        step_index: int,
        plan_slice: str,
        output: str,
        status: str,
        retry_idx: int,
        feedback: str = "无",
        judgment: Optional[AuditResultSchema] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Record a fine-grained runtime audit log.

        The first six parameters match your current AnalyzeAgent code. Extra
        keyword-only information is optional and backward-compatible.
        """

        output_text = str(output or "")

        # Some AnalyzeAgent fast paths (notably discovery_probe skip-retry paths)
        # pass a lightweight SimpleNamespace instead of AuditResultSchema.
        # Keep log_record backward-compatible: never assume judgment has every field.
        expected_tool = getattr(judgment, "expected_tool", None) if judgment is not None else None
        if not expected_tool:
            expected_tool = self._extract_expected_tool(plan_slice)

        actual_tool_name = getattr(judgment, "actual_tool_name", None) if judgment is not None else None
        if not actual_tool_name:
            actual_tool_name = self._extract_actual_tool_name(output_text, expected_tool=expected_tool)

        expected_json_tool = self._expected_json_tool_name(expected_tool)

        tool_name_match = getattr(judgment, "tool_name_match", None) if judgment is not None else None
        if tool_name_match is None:
            tool_name_match = ((actual_tool_name == expected_json_tool) if actual_tool_name and expected_json_tool else None)

        tool_name_mismatch_reason = getattr(judgment, "tool_name_mismatch_reason", "") if judgment is not None else ""
        if not tool_name_mismatch_reason and tool_name_match is False:
            tool_name_mismatch_reason = "tool_name_mismatch"

        merged_metadata = dict(metadata or {})
        merged_metadata.update({
            "expected_tool": expected_tool,
            "actual_tool_name": actual_tool_name,
            "tool_name_match": tool_name_match,
            "tool_name_mismatch_reason": tool_name_mismatch_reason,
        })
        record = AuditLogRecord(
            timestamp=self._now_iso(),
            run_id=self.run_id,
            step_index=int(step_index),
            retry_attempt=int(retry_idx),
            plan_slice=str(plan_slice or ""),
            execution_output=self._truncate(output_text, self.max_output_log_chars),
            audit_status=str(status or "UNKNOWN"),
            feedback_reason=str(feedback or "无"),
            expected_tool=expected_tool,
            evidence_quality=getattr(judgment, "evidence_quality", None) if judgment else None,
            required_action=getattr(judgment, "required_action", None) if judgment else None,
            output_digest=(getattr(judgment, "output_digest", None) if judgment else None) or self._digest(output_text),
            metadata=merged_metadata,
            actual_tool_name=actual_tool_name,
            tool_name_match=tool_name_match,
            tool_name_mismatch_reason=tool_name_mismatch_reason,
        )
        self.audit_logs.append(self._model_to_dict(record))

    def generate_final_package(self) -> Tuple[Dict[str, Any], str]:
        """Backward-compatible finalizer.

        Returns the old two-channel shape: (completion_summary, final_log_str).
        The summary now includes log_file_path/json_file_path. The full package
        is also available as self.last_audit_package.
        """

        package = self.generate_audit_package()
        return package.completion_summary, package.log_text

    # ------------------------------------------------------------------
    # Product-facing API
    # ------------------------------------------------------------------
    def generate_audit_package(self) -> AuditPackageSchema:
        """Create structured summary and persist TXT + JSON audit logs."""

        records = [AuditLogRecord(**r) for r in self.audit_logs]
        completion_summary = self._build_completion_summary(records)
        status = self._infer_run_status(records)
        log_text = self._render_text_log(records, completion_summary, status)

        log_file_path = None
        json_file_path = None
        try:
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            timestamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
            stem = f"audit_log_{timestamp}_{self.run_id}"
            txt_path = self.logs_dir / f"{stem}.txt"
            json_path = self.logs_dir / f"{stem}.json"
            txt_path.write_text(log_text, encoding="utf-8")

            json_payload = {
                "run_id": self.run_id,
                "status": status,
                "completion_summary": completion_summary,
                "generated_at": self._now_iso(),
                "logs": [self._model_to_dict(r) for r in records],
            }
            json_path.write_text(json.dumps(json_payload, ensure_ascii=False, indent=2), encoding="utf-8")
            log_file_path = str(txt_path)
            json_file_path = str(json_path)
            completion_summary["log_file_path"] = log_file_path
            completion_summary["json_file_path"] = json_file_path
            print(f"\n📝 [质检监控室] 审计日志已归档：\nTXT: {log_file_path}\nJSON: {json_file_path}\n")
        except Exception as exc:
            completion_summary["log_write_error"] = str(exc)
            print(f"\n⚠️ [质检监控室] 写入审计日志失败: {exc}\n")

        package = AuditPackageSchema(
            run_id=self.run_id,
            status=status,
            completion_summary=completion_summary,
            log_file_path=log_file_path,
            json_file_path=json_file_path,
            log_text=log_text,
            logs=records,
            generated_at=self._now_iso(),
        )
        self.last_audit_package = package
        return package

    def as_frontend_payload(self) -> Dict[str, Any]:
        """Return the latest audit package as a plain dict for API/frontend use."""

        package = self.last_audit_package or self.generate_audit_package()
        return self._model_to_dict(package)

    # ------------------------------------------------------------------
    # Audit internals
    # ------------------------------------------------------------------
    def _extract_json_blocks_from_output(self, output: str) -> List[Dict[str, Any]]:
        """Parse JSON_BEGIN/JSON_END blocks from a tool output for metrics and tool validation."""
        text = str(output or "")
        blocks: List[Dict[str, Any]] = []

        for match in re.finditer(r"JSON_BEGIN\s*(.*?)\s*JSON_END", text, flags=re.DOTALL | re.IGNORECASE):
            fragment = match.group(1).strip()
            fragment = re.sub(r"^```(?:json)?\s*", "", fragment, flags=re.IGNORECASE)
            fragment = re.sub(r"\s*```$", "", fragment).strip()
            try:
                parsed = json.loads(fragment)
                if isinstance(parsed, dict):
                    blocks.append(parsed)
            except Exception:
                continue

        if not blocks:
            first = text.find("{")
            last = text.rfind("}")
            if first >= 0 and last > first:
                try:
                    parsed = json.loads(text[first:last + 1])
                    if isinstance(parsed, dict):
                        blocks.append(parsed)
                except Exception:
                    pass

        return blocks

    def _extract_actual_tool_name(self, output: str, expected_tool: Optional[str] = None) -> Optional[str]:
        """Return actual JSON tool_name, with safe fallbacks for text-only accepted steps."""
        if expected_tool == "llm_aggregation":
            return "llm_aggregation"
        for block in self._extract_json_blocks_from_output(output):
            tool_name = block.get("tool_name")
            if tool_name:
                return str(tool_name)

        # discovery_probe may be a lightweight text/namespace result in the
        # AnalyzeAgent fast path. Treat recognizable discovery output as the
        # expected physical tool instead of marking actual_tool_name unknown.
        if expected_tool == "tool_discovery_probe":
            text = str(output or "")
            markers = (
                "Discovery probe",
                "discovery_probe",
                "候选发现",
                "候选热点",
                "candidate_entities",
                "candidate_topics",
                "followup_suggestions",
            )
            if any(m in text for m in markers):
                return "tool_discovery_probe"
        return None

    def _expected_json_tool_name(self, expected_tool: Optional[str]) -> Optional[str]:
        if not expected_tool:
            return None
        # In this project the expected tool names are already the JSON tool_name values.
        return str(expected_tool)

    def _attach_tool_identity_metrics(
        self,
        verdict: AuditResultSchema,
        expected_tool: Optional[str],
        actual_tool_name: Optional[str],
        mismatch_reason: str = "",
    ) -> AuditResultSchema:
        expected_json = self._expected_json_tool_name(expected_tool)
        verdict.actual_tool_name = actual_tool_name
        if expected_json and actual_tool_name:
            verdict.tool_name_match = actual_tool_name == expected_json
            if not verdict.tool_name_match:
                verdict.tool_name_mismatch_reason = mismatch_reason or "tool_name_mismatch"
        elif expected_json and not actual_tool_name:
            # Unknown actual tool is tolerated for free-form llm_aggregation only.
            verdict.tool_name_match = expected_json == "llm_aggregation"
            if not verdict.tool_name_match:
                verdict.tool_name_mismatch_reason = mismatch_reason or "actual_tool_name_not_found"
        else:
            verdict.tool_name_match = None
        return verdict

    def _should_skip_causal_guard_for_evidence_package(
        self,
        expected_tool: Optional[str],
        tool_output: str,
    ) -> bool:
        """Skip strong-causal rejection for upstream evidence packages.

        EP/EE/player_profile/baseline/EA tools produce evidence packages. Their
        outputs may legitimately contain player quotes, evidence sentences,
        matched claim terms, theme labels, and claim-relation details such as
        “削弱/导致/造成”. Those are evidence materials, not the system's final
        causal conclusion. Causal wording should be strictly enforced on
        llm_aggregation, while EvidenceJudge constrains how upstream evidence can
        be used.
        """
        evidence_tools = {
            "tool_player_profile",
            "tool_execute_ep",
            "tool_execute_ep_bundle",
            "tool_execute_ee",
            "tool_execute_ea",
            "tool_baseline_trend",
            "tool_baseline_trend_bundle",
        }
        if expected_tool not in evidence_tools:
            return False

        text = str(tool_output or "")

        # Structured evidence packages should not be rejected merely because
        # quoted player text contains causal words.
        if "JSON_BEGIN" in text and "JSON_END" in text:
            return True

        evidence_markers = (
            "raw_text_excerpt",
            "enhanced_text_excerpt",
            "evidence_sentence",
            "matched_claim_terms",
            "claim_relation_detail",
            "review_evidence_pool",
            "supporting_review_evidence",
            "safe_interpretation",
            "claim_entity_relation",
            "entity_claim_relation",
            "sentiment_scope",
            "sample_scope_note",
            "conditional_cooccurrence_not_causal",
            "not_causal",
            "不能证明",
            "不能解释为因果",
        )
        return any(marker in text for marker in evidence_markers)

    def _deterministic_audit(
        self,
        *,
        step_index: int,
        plan_slice: str,
        tool_output: str,
        global_ledger: Dict[str, Any],
        expected_tool: Optional[str],
        output_digest: str,
    ) -> AuditResultSchema:
        output = tool_output.strip()
        issues: List[str] = []
        notes = list(self.PROJECT_GUARDRAILS)
        actual_tool_name = self._extract_actual_tool_name(output, expected_tool=expected_tool)
        expected_json_tool = self._expected_json_tool_name(expected_tool)

        if not output:
            return AuditResultSchema(
                is_passed=False,
                audit_opinion="REJECTED_EMPTY",
                feedback_reason="本步没有产生任何输出。请重试同一步，确认工具调用或聚合模型实际返回内容。",
                required_action="retry_same_step",
                evidence_quality="none",
                step_index=step_index,
                expected_tool=expected_tool,
                output_digest=output_digest,
                detected_issues=["empty_output"],
                suggested_fix="重试该步骤；如果仍为空，让 MainAgent 重写单步计划。",
                guardrail_notes=notes,
            )

        fatal = self._find_first_pattern(output, self.FATAL_ERROR_PATTERNS)

        if fatal:
            expected_tool_safe = expected_tool or ""

            # player_profile 已经成功返回 JSON_BEGIN/JSON_END 和样本统计时，
            # debug 字段中的 entity_index import warning 不应触发物理步骤重试。
            is_profile_debug_import_warning = (
                expected_tool_safe == "tool_player_profile"
                and "JSON_BEGIN" in output
                and "JSON_END" in output
                and "tool_player_profile" in output
                and (
                    "entity_index_debug_unavailable" in output
                    or "get_entity_index_debug import failed" in output
                    or "search_agent.entity_index import failed" in output
                )
            )

            if not is_profile_debug_import_warning:
                return AuditResultSchema(
                    is_passed=False,
                    audit_opinion="REJECTED_ERROR",
                    feedback_reason=f"检测到执行级错误标记 `{fatal}`。请优先修复工具输入、依赖或数据库/API 异常后重试。",
                    required_action="rewrite_step",
                    evidence_quality="error",
                    step_index=step_index,
                    expected_tool=expected_tool,
                    output_digest=output_digest,
                    detected_issues=["fatal_error", fatal],
                    suggested_fix="把错误堆栈和当前计划切片交给 MainAgent 重写，避免重复触发同一物理异常。",
                    guardrail_notes=notes,
                )

            notes.append(
                "检测到 entity_index debug import warning，但 player_profile 已成功返回样本统计；"
                "该 warning 不作为执行级错误处理。"
            )

        # Deterministic tool-name hard check for structured tool outputs.
        # This prevents a step planned as EE from passing with a player_profile JSON, etc.
        if expected_json_tool and actual_tool_name and actual_tool_name != expected_json_tool:
            return self._attach_tool_identity_metrics(
                AuditResultSchema(
                    is_passed=False,
                    audit_opinion="REJECTED_OFF_TOPIC",
                    feedback_reason=(
                        f"工具输出 tool_name={actual_tool_name} 与计划 expected_tool={expected_tool} 不一致。"
                        "请检查 MainAgent 路由、AnalyzeAgent 硬路由或工具输出包装。"
                    ),
                    required_action="retry_same_step",
                    evidence_quality="error",
                    step_index=step_index,
                    expected_tool=expected_tool,
                    output_digest=output_digest,
                    detected_issues=["tool_name_mismatch", f"expected={expected_json_tool}", f"actual={actual_tool_name}"],
                    suggested_fix="重新执行当前步骤；若持续出现，检查 target_module 到工具名映射。",
                    guardrail_notes=notes,
                ),
                expected_tool,
                actual_tool_name,
                "tool_name_mismatch",
            )

        if expected_tool == "llm_aggregation":
            return self._attach_tool_identity_metrics(
                self._audit_aggregation(step_index, plan_slice, output, global_ledger, output_digest, notes),
                expected_tool,
                actual_tool_name,
            )

        if (
            not self._should_skip_causal_guard_for_evidence_package(expected_tool, output)
            and self._contains_strong_causal_claim_without_guardrail(plan_slice, output)
        ):
            return AuditResultSchema(
                is_passed=False,
                audit_opinion="REJECTED_UNSAFE_CAUSAL",
                feedback_reason=(
                    "输出使用了强因果措辞，但当前步骤/证据不足以证明因果。"
                    "请改写为‘相关、伴随、时序上接近、可能有关’等弱关联措辞。"
                    "注意：EP/EE/player_profile 等证据包中的玩家原文不应被当作系统最终因果断言。"
                ),
                required_action="rewrite_step",
                evidence_quality="weak",
                step_index=step_index,
                expected_tool=expected_tool,
                output_digest=output_digest,
                detected_issues=["unsafe_causal_language"],
                suggested_fix="仅最终聚合回答需要严格改写强因果措辞；证据包中的玩家原文不应触发重跑。",
                guardrail_notes=notes,
            )

        weak_flag = self._find_first_pattern(output, self.WEAK_BUT_VALID_PATTERNS)
        if expected_tool and expected_tool in self.TOOL_MARKERS:
            markers = self.TOOL_MARKERS[expected_tool]
            if any(m.lower() in output.lower() for m in markers):
                return AuditResultSchema(
                    is_passed=True,
                    audit_opinion="PASSED",
                    feedback_reason="无",
                    required_action="continue",
                    evidence_quality="weak" if weak_flag else "strong",
                    step_index=step_index,
                    expected_tool=expected_tool,
                    output_digest=output_digest,
                    detected_issues=(["weak_but_valid", weak_flag] if weak_flag else []),
                    guardrail_notes=notes,
                )

            # If the output clearly belongs to another tool, reject as off-topic.
            other_tool = self._detect_other_tool_marker(output, expected_tool)
            if other_tool:
                return AuditResultSchema(
                    is_passed=False,
                    audit_opinion="REJECTED_OFF_TOPIC",
                    feedback_reason=f"规划要求执行 `{expected_tool}`，但输出更像 `{other_tool}` 的证据包。请按当前步骤重新调用正确工具。",
                    required_action="retry_same_step",
                    evidence_quality="weak",
                    step_index=step_index,
                    expected_tool=expected_tool,
                    output_digest=output_digest,
                    detected_issues=["tool_mismatch", f"expected={expected_tool}", f"observed={other_tool}"],
                    suggested_fix="检查 Step 渲染中的模块名与工具绑定名是否一致。",
                    guardrail_notes=notes,
                )

        # Generic non-empty JSON/text evidence: pass unless strict mode requires markers.
        if self._looks_like_structured_evidence(output):
            return AuditResultSchema(
                is_passed=True,
                audit_opinion="PASSED",
                feedback_reason="无",
                required_action="continue",
                evidence_quality="weak" if weak_flag else "medium",
                step_index=step_index,
                expected_tool=expected_tool,
                output_digest=output_digest,
                detected_issues=(["weak_but_valid", weak_flag] if weak_flag else []),
                guardrail_notes=notes,
            )

        if self.strict_mode:
            return AuditResultSchema(
                is_passed=False,
                audit_opinion="REJECTED_EMPTY",
                feedback_reason="输出不是空，但缺少可识别的证据包、JSON 指标或聚合结论。请让该步骤输出明确的指标、样本量、证据片段或不确定性说明。",
                required_action="retry_same_step",
                evidence_quality="weak",
                step_index=step_index,
                expected_tool=expected_tool,
                output_digest=output_digest,
                detected_issues=["unstructured_weak_output"],
                suggested_fix="要求工具返回 evidence package 或要求聚合步骤引用前序证据。",
                guardrail_notes=notes,
            )

        return AuditResultSchema(
            is_passed=True,
            audit_opinion="PASSED",
            feedback_reason="无",
            required_action="continue",
            evidence_quality="weak" if weak_flag else "medium",
            step_index=step_index,
            expected_tool=expected_tool,
            output_digest=output_digest,
            detected_issues=(["weak_but_valid", weak_flag] if weak_flag else []),
            guardrail_notes=notes,
        )

    def _audit_aggregation(
        self,
        step_index: int,
        plan_slice: str,
        output: str,
        global_ledger: Dict[str, Any],
        output_digest: str,
        notes: List[str],
    ) -> AuditResultSchema:
        history = global_ledger.get("tool_execution_history", []) if isinstance(global_ledger, dict) else []
        issues: List[str] = []

        if len(output) < 120:
            return AuditResultSchema(
                is_passed=False,
                audit_opinion="REJECTED_EMPTY",
                feedback_reason="聚合步骤输出过短，无法作为用户可读报告。请基于 tool_execution_history 生成包含结论、指标、玩家观点与不确定性的完整回答。",
                required_action="retry_same_step",
                evidence_quality="none",
                step_index=step_index,
                expected_tool="llm_aggregation",
                output_digest=output_digest,
                detected_issues=["aggregation_too_short"],
                suggested_fix="重写聚合步骤，明确要求引用样本量、情感、主题、实体关系和证据限制。",
                guardrail_notes=notes,
            )

        if not history:
            issues.append("no_prior_tool_history")

        if self._contains_strong_causal_claim_without_guardrail(plan_slice, output):
            return AuditResultSchema(
                is_passed=False,
                audit_opinion="REJECTED_UNSAFE_CAUSAL",
                feedback_reason="最终回答中存在强因果表述，但未充分体现 evidence_judge/EA/baseline 的证据约束。请降低措辞并补充混杂因素。",
                required_action="rewrite_step",
                evidence_quality="weak",
                step_index=step_index,
                expected_tool="llm_aggregation",
                output_digest=output_digest,
                detected_issues=["unsafe_causal_language", *issues],
                suggested_fix="将‘导致/证明/引爆’改为‘可能相关/时序上伴随/证据不足以证明因果’，并列出替代解释。",
                guardrail_notes=notes,
            )

        quality: EvidenceQuality = "medium"
        if any(k in output for k in ("不确定", "样本", "证据", "限制", "谨慎")):
            quality = "strong"
        if issues:
            quality = "weak"

        return AuditResultSchema(
            is_passed=True,
            audit_opinion="PASSED",
            feedback_reason="无",
            required_action="continue",
            evidence_quality=quality,
            step_index=step_index,
            expected_tool="llm_aggregation",
            output_digest=output_digest,
            detected_issues=issues,
            guardrail_notes=notes,
        )

    def _llm_audit(
        self,
        *,
        step_index: int,
        plan_slice: str,
        tool_output: str,
        global_ledger: Dict[str, Any],
        deterministic_hint: AuditResultSchema,
        entity_alignment_context: Optional[Dict[str, Any]] = None,
    ) -> AuditResultSchema:
        entity_alignment_context = entity_alignment_context or {}
        prompt = (
            "你是杀戮尖塔2 Steam 舆情分析系统的质量审计 Agent。\n"
            "你只审查当前步骤输出是否满足计划，不回答用户问题。\n\n"
            f"【Step Index】{step_index}\n"
            f"【计划切片】\n{plan_slice}\n\n"
            f"【工具/聚合输出】\n{self._truncate(tool_output, 6000)}\n\n"
            f"【全局账本摘要】\n{self._truncate(json.dumps(global_ledger, ensure_ascii=False, default=str), 3000)}\n\n"
            f"【确定性审计初判】\n{json.dumps(self._model_to_dict(deterministic_hint), ensure_ascii=False)}\n\n"
            "【项目红线】\n"
            "1. 0 条爆款、0.0% 好评、100% 差评不是错误，本身可以是舆情事实。\n"
            "2. reviews_mother_board 等 DataFrame 可以只存在于内存，不要求完整打印。\n"
            "3. 实体短名/全称/别名可宽容，只要语义一致且拿到数据。\n"
            "4. 没有 EA + baseline + evidence_judge 时，不允许强因果表述。\n"
            "5. 因果审查必须看语义上下文，不能只看关键词。\n"
            "   - ‘X 导致差评 / X 是核心原因 / 已证明 X’属于强因果断言，应拒绝。\n"
            "   - ‘不能证明 X 导致差评 / 不构成因果 / 不是核心原因 / 仅为候选发现’属于证据边界说明，应通过。\n"
            "6. Discovery-only 流程的 llm_aggregation 只需输出候选发现简报；只要保留候选/扫描样本/后续追问口径，\n"
            "   不应按完整实体风评报告标准拒绝。\n\n"
            "【证据包与最终结论的区别】\n"
            "如果 expected_tool 是 tool_execute_ep、tool_execute_ep_bundle、tool_execute_ee、tool_player_profile、tool_baseline_trend、tool_baseline_trend_bundle 或 tool_execute_ea：\n"
            "- 当前输出是上游证据包，不是最终用户回答。\n"
            "- 证据包中允许出现玩家原文、evidence_sentence、raw_text_excerpt、matched_claim_terms、claim_relation_detail、review_evidence_pool。\n"
            "- 这些字段中的‘导致/削弱/造成/引发’等词只代表评论材料或待审查观点，不代表系统因果断言。\n"
            "- 不得要求 EP Bundle 自己附带 evidence_judge 证据链；正确顺序是 EP/EE 等证据包 -> EvidenceJudge -> llm_aggregation。\n"
            "- 除非工具自己的 conclusion/analysis_summary/safe_interpretation 明确无保留地断言强因果，否则不得因证据包中的评论原文打回。\n"
            "- 强因果拦截主要作用于 llm_aggregation 的最终回答。\n\n"
            "请输出 AuditResultSchema。"
        )
        tracker = getattr(self, "llm_usage_tracker", None)
        if tracker is not None and hasattr(tracker, "tracked_invoke"):
            return tracker.tracked_invoke(
                "check_agent_audit_llm",
                self.structured_audit_llm,
                prompt,
                metadata={
                    "step_index": step_index,
                    "expected_tool": getattr(deterministic_hint, "expected_tool", None),
                },
            )  # type: ignore[arg-type]
        return self.structured_audit_llm.invoke(prompt)  # type: ignore[union-attr]

    def _postprocess_llm_judgment(
        self,
        llm_judgment: AuditResultSchema,
        deterministic: AuditResultSchema,
        entity_alignment_context: Optional[Dict[str, Any]] = None,
    ) -> AuditResultSchema:
        entity_alignment_context = entity_alignment_context or {}

        # -------------------------------------------------
        # 物理证据包不因“评论原文/证据句”中的因果词被打回。
        # 因果措辞限制主要审查 llm_aggregation 的最终叙述。
        # -------------------------------------------------
        expected_tool = getattr(deterministic, "expected_tool", None)

        if (
            deterministic.is_passed
            and expected_tool in {
                "tool_execute_ep_bundle",
                "tool_execute_ep",
                "tool_execute_ee",
                "tool_player_profile",
                "tool_entity_resolver",
                "tool_execute_ea",
                "tool_baseline_trend",
                "tool_baseline_trend_bundle",
            }
            and not llm_judgment.is_passed
            and llm_judgment.audit_opinion == "REJECTED_UNSAFE_CAUSAL"
        ):
            deterministic.guardrail_notes.append(
                "LLM 审计将物理证据包中的评论原文/证据句误判为最终因果断言；"
                "该步骤是工具证据包，不是最终回答，因此采用确定性通过结果。"
            )
            deterministic.detected_issues.append("llm_audit_false_positive_on_evidence_package_causal_words")
            deterministic.required_action = "continue"
            deterministic.feedback_reason = "无"
            return deterministic

        # 如果确定性审计已经通过，但 LLM 审计因为外部 API/网络问题拒绝，
        # 不应重跑已经成功的物理工具。
        if deterministic.is_passed and not llm_judgment.is_passed:
            reason = (
                f"{llm_judgment.feedback_reason} "
                f"{llm_judgment.suggested_fix} "
                f"{' '.join(llm_judgment.detected_issues or [])}"
            )
            if self._looks_like_external_audit_failure(reason):
                deterministic.guardrail_notes.append(
                    "LLM 审计疑似因外部 API/网络异常给出拒绝；物理工具确定性审计已通过，"
                    "因此采用确定性通过结果，避免重复执行已成功的数据库/检索步骤。"
                )
                deterministic.detected_issues.append("llm_audit_external_failure_overridden")
                deterministic.required_action = "continue"
                return deterministic

        # Do not let the LLM reject valid extreme data if deterministic checks passed.
        if deterministic.is_passed and llm_judgment.audit_opinion in {"REJECTED_EMPTY", "REJECTED_ERROR"}:
            reason = llm_judgment.feedback_reason or ""
            if any(key in reason for key in ("0条", "0 条", "0.0%", "100%", "DataFrame", "时间戳")):
                deterministic.guardrail_notes.append("LLM 审计触发项目红线误判，已采用确定性通过结果。")
                return deterministic

        # Entity names are noisy: users may say “猎豹”, evidence may use “静默猎手”.
        # If deterministic evidence/tool checks passed, do not let the LLM reject solely
        # because of raw/canonical/alias mismatch. Entity validity belongs to
        # entity_alignment + entity_resolver, not CheckAgent literal string matching.
        if deterministic.is_passed and llm_judgment.audit_opinion == "REJECTED_OFF_TOPIC":
            if entity_alignment_context.get("has_alignment_overlap") or self._llm_rejection_looks_like_entity_name_issue(llm_judgment):
                deterministic.guardrail_notes.append(
                    "LLM 审计疑似因实体名称/别名/标准名差异判定偏题；"
                    "已采用确定性通过结果，并保留实体对齐上下文供日志追踪。"
                )
                deterministic.detected_issues.append("llm_off_topic_overridden_by_entity_alignment_guardrail")
                return deterministic

        return llm_judgment
    
    def _looks_like_external_audit_failure(self, text: str) -> bool:
        text = str(text or "")
        patterns = [
            "外部 API",
            "网络调用异常",
            "网络异常",
            "API调用异常",
            "API 调用异常",
            "timeout",
            "timed out",
            "rate limit",
            "429",
            "503",
            "502",
            "服务器持续拥挤",
            "DeepSeek",
            "ConnectionError",
            "ReadTimeout",
            "ConnectTimeout",
        ]
        return any(p.lower() in text.lower() for p in patterns)

    # ------------------------------------------------------------------
    # Summary/log rendering
    # ------------------------------------------------------------------
    def _build_completion_summary(self, records: List[AuditLogRecord]) -> Dict[str, Any]:
        steps: Dict[str, Any] = {}
        tool_accuracy_total = 0
        tool_accuracy_match = 0
        tool_accuracy_unknown = 0
        tool_mismatches: List[Dict[str, Any]] = []
        evidence_judge_positions: List[int] = []
        aggregation_positions: List[int] = []

        for record in records:
            key = f"Step_{record.step_index}"
            current = steps.get(key, {})
            attempts = max(int(current.get("attempts", 0)), record.retry_attempt)
            status = "SUCCESS" if record.audit_status == "PASSED" else current.get("status", "FAILED")
            if record.audit_status == "FORCE_SKIPPED":
                status = "FORCE_SKIPPED"
            elif record.audit_status != "PASSED" and status != "SUCCESS":
                status = "FAILED_MAX_RETRIES"

            steps[key] = {
                "status": status,
                "attempts": attempts,
                "last_audit_status": record.audit_status,
                "last_feedback": record.feedback_reason,
                "expected_tool": record.expected_tool,
                "actual_tool_name": record.actual_tool_name,
                "tool_name_match": record.tool_name_match,
                "tool_name_mismatch_reason": record.tool_name_mismatch_reason,
                "evidence_quality": record.evidence_quality,
                "required_action": record.required_action,
            }

            if record.expected_tool and (record.metadata or {}).get("record_type") != "main_agent_reflection":
                if record.expected_tool == "tool_evidence_judge":
                    evidence_judge_positions.append(record.step_index)
                if record.expected_tool == "llm_aggregation":
                    aggregation_positions.append(record.step_index)
                tool_accuracy_total += 1
                if record.tool_name_match is True:
                    tool_accuracy_match += 1
                elif record.tool_name_match is None:
                    tool_accuracy_unknown += 1
                else:
                    tool_mismatches.append({
                        "step_index": record.step_index,
                        "expected_tool": record.expected_tool,
                        "actual_tool_name": record.actual_tool_name,
                        "reason": record.tool_name_mismatch_reason or "tool_name_mismatch",
                    })

        total = len(records)
        passed_records = sum(1 for r in records if r.audit_status == "PASSED")
        rejected_records = sum(1 for r in records if str(r.audit_status).startswith("REJECTED"))
        force_skipped = sum(1 for r in records if r.audit_status == "FORCE_SKIPPED")
        evidence_judge_before_aggregation = None
        if evidence_judge_positions and aggregation_positions:
            evidence_judge_before_aggregation = min(evidence_judge_positions) < max(aggregation_positions)
        elif evidence_judge_positions or aggregation_positions:
            evidence_judge_before_aggregation = False

        return {
            "run_id": self.run_id,
            "total_records": total,
            "passed_records": passed_records,
            "rejected_records": rejected_records,
            "force_skipped_records": force_skipped,
            "tool_accuracy": {
                "expected_tool_total": tool_accuracy_total,
                "expected_tool_match_count": tool_accuracy_match,
                "tool_call_accuracy": round(tool_accuracy_match / tool_accuracy_total, 4) if tool_accuracy_total else None,
                "unknown_actual_tool_count": tool_accuracy_unknown,
                "mismatches": tool_mismatches,
            },
            "evidence_judge": {
                "has_evidence_judge": bool(evidence_judge_positions),
                "has_llm_aggregation": bool(aggregation_positions),
                "evidence_judge_before_aggregation": evidence_judge_before_aggregation,
                "evidence_judge_steps": evidence_judge_positions,
                "llm_aggregation_steps": aggregation_positions,
            },
            "steps": steps,
            "generated_at": self._now_iso(),
        }

    def _infer_run_status(self, records: List[AuditLogRecord]) -> Literal["success", "partial_success", "failed", "empty"]:
        if not records:
            return "empty"
        step_statuses = self._build_completion_summary(records).get("steps", {})
        if not step_statuses:
            return "empty"
        statuses = [v.get("status") for v in step_statuses.values()]
        if statuses and all(s == "SUCCESS" for s in statuses):
            return "success"
        if any(s == "SUCCESS" for s in statuses):
            return "partial_success"
        return "failed"

    def _render_text_log(
        self,
        records: List[AuditLogRecord],
        completion_summary: Dict[str, Any],
        status: str,
    ) -> str:
        lines = [
            "==================================================",
            "MULTI-AGENT RUNTIME AUDIT LOG",
            "==================================================",
            f"Run ID: {self.run_id}",
            f"Generated At: {self._now_iso()}",
            f"Run Status: {status}",
            "",
            "[Completion Summary]",
            json.dumps(completion_summary, ensure_ascii=False, indent=2, default=str),
            "",
            "[Audit Records]",
        ]

        if not records:
            lines.append("No audit records captured.")
            return "\n".join(lines)

        for record in records:
            lines.extend(
                [
                    "-" * 70,
                    f"[Step {record.step_index}] [Attempt {record.retry_attempt}] -> {record.audit_status}",
                    f"Timestamp: {record.timestamp}",
                    f"Expected Tool: {record.expected_tool or 'unknown'}",
                    f"Actual Tool: {record.actual_tool_name or 'unknown'}",
                    f"Tool Name Match: {record.tool_name_match}",
                    f"Tool Mismatch Reason: {record.tool_name_mismatch_reason or '无'}",
                    f"Evidence Quality: {record.evidence_quality or 'unknown'}",
                    f"Required Action: {record.required_action or 'unknown'}",
                    f"Output Digest: {record.output_digest}",
                    "Plan Slice:",
                    self._truncate(record.plan_slice, 1500),
                    "Execution Output:",
                    self._truncate(record.execution_output, self.max_output_log_chars),
                ]
            )
            if record.feedback_reason != "无":
                lines.append(f"Feedback: {record.feedback_reason}")
        lines.append("-" * 70)
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Entity alignment helpers
    # ------------------------------------------------------------------
    def _get_entity_alignment_detail_func(self):
        """Lazy import to avoid loading BERT/BGE when CheckAgent is imported."""
        if self._entity_alignment_detail_func is not None:
            return self._entity_alignment_detail_func

        candidates = [
            "agents.main_agent.entity_alignment_tool",
            "main_agent.entity_alignment_tool",
            "entity_alignment_tool",
        ]
        for module_name in candidates:
            try:
                module = __import__(module_name, fromlist=["entity_alignment_detail"])
                func = getattr(module, "entity_alignment_detail", None)
                if callable(func):
                    self._entity_alignment_detail_func = func
                    return func
            except Exception:
                continue

        self._entity_alignment_detail_func = False
        return None

    def _safe_entity_alignment_detail(self, text: str, max_chars: int = 320) -> Dict[str, Any]:
        func = self._get_entity_alignment_detail_func()
        if not callable(func):
            return {
                "status": "alignment_unavailable",
                "canonical_entities": [],
                "raw_mentions": [],
                "mention_mappings": [],
                "normalized_request": str(text or ""),
            }
        try:
            return func(str(text or ""), quiet=True, max_chars=max_chars) or {}
        except Exception as exc:
            return {
                "status": "alignment_error",
                "error": str(exc),
                "canonical_entities": [],
                "raw_mentions": [],
                "mention_mappings": [],
                "normalized_request": str(text or ""),
            }

    def _build_entity_alignment_context(
        self,
        *,
        plan_slice: str,
        tool_output: str,
        global_ledger: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Build a small, advisory alignment context for auditing.
        This is not used to validate tool execution itself; it only prevents
        false off-topic rejection caused by raw/canonical entity name mismatch.
        """
        if not isinstance(global_ledger, dict):
            global_ledger = {}

        original_request = str(global_ledger.get("original_request", "") or "")
        target_entities = global_ledger.get("target_entities", []) or []

        # Output can be huge; align only a compact prefix plus entity-related JSON tails.
        output_compact = self._truncate(str(tool_output or ""), 1800)

        request_detail = self._safe_entity_alignment_detail(original_request) if original_request else {}
        plan_detail = self._safe_entity_alignment_detail(str(plan_slice or ""))
        output_detail = self._safe_entity_alignment_detail(output_compact)

        request_canon = set(request_detail.get("canonical_entities", []) or [])
        plan_canon = set(plan_detail.get("canonical_entities", []) or [])
        output_canon = set(output_detail.get("canonical_entities", []) or [])
        target_canon = {str(x) for x in target_entities if str(x or "").strip()}

        expected_canon = request_canon | plan_canon | target_canon
        observed_canon = output_canon | target_canon
        overlap = sorted(expected_canon & observed_canon)

        return {
            "original_request_alignment": request_detail,
            "plan_alignment": plan_detail,
            "output_alignment": output_detail,
            "target_entities_from_ledger": list(target_canon),
            "expected_canonical_entities": sorted(expected_canon),
            "observed_canonical_entities": sorted(observed_canon),
            "canonical_overlap": overlap,
            "has_alignment_overlap": bool(overlap),
            "usage_note": (
                "该上下文只用于避免实体别名/短名造成的偏题误判；"
                "不能覆盖物理算子崩溃、空输出或证据不足。"
            ),
        }

    def _llm_rejection_looks_like_entity_name_issue(self, judgment: AuditResultSchema) -> bool:
        text = f"{judgment.audit_opinion} {judgment.feedback_reason} {' '.join(judgment.detected_issues or [])}"
        markers = [
            "实体", "名称", "别名", "短名", "俗称", "标准名", "canonical",
            "对齐", "不一致", "不匹配", "偏题", "off_topic", "entity",
        ]
        return any(m.lower() in text.lower() for m in markers)

    # ------------------------------------------------------------------
    # Detection helpers
    # ------------------------------------------------------------------
    def _extract_expected_tool(self, plan_slice: str) -> Optional[str]:
        text = str(plan_slice or "")
        patterns = [
            r"(?:模块|tool|工具)\s*[:：]\s*([a-zA-Z_][a-zA-Z0-9_]*)",
            r"规定机器动作\s*[:：]\s*([a-zA-Z_][a-zA-Z0-9_]*)",
            r"\b(tool_[a-zA-Z0-9_]+)\b",
            r"\b(llm_aggregation)\b",
        ]
        for pattern in patterns:
            match = re.search(pattern, text, flags=re.IGNORECASE)
            if match:
                candidate = match.group(1)
                for known in self.TOOL_MARKERS:
                    if candidate.lower() == known.lower():
                        return known
                if candidate.startswith("tool_"):
                    return candidate
        if "聚合" in text or "最终汇总" in text or "最终回答" in text:
            return "llm_aggregation"
        return None

    def _detect_other_tool_marker(self, output: str, expected_tool: str) -> Optional[str]:
        lower = output.lower()
        for tool, markers in self.TOOL_MARKERS.items():
            if tool == expected_tool:
                continue
            if any(m.lower() in lower for m in markers):
                return tool
        return None

    def _contains_strong_causal_claim_without_guardrail(self, plan_slice: str, output: str) -> bool:
        text = output
        strong_words = ("导致", "证明", "引发", "直接造成", "必然", "决定性", "实锤")
        if not any(word in text for word in strong_words):
            return False

        # Safe if the output explicitly carries evidence-judge/baseline/EA caveats.
        safe_caveats = (
            "证据不足",
            "不能证明",
            "无法证明",
            "未能证明",
            "不能直接证明",
            "不能证明因果",
            "不构成因果",
            "不是因果",
            "相关而非因果",
            "不是核心原因",
            "不能称为核心原因",
            "不代表核心原因",
            "候选发现",
            "候选关注对象",
            "后续追问入口",
            "不代表完整风评",
            "混杂因素",
            "时序关联",
            "evidence_judge",
            "Evidence Judge",
            "baseline",
            "Baseline",
            "EA",
        )
        if any(caveat in text for caveat in safe_caveats):
            return False

        # In non-final low-risk tool steps, a plan may quote user wording. Do not reject
        # unless the output itself asserts the claim in a conclusion-like way.
        conclusion_markers = ("结论", "说明", "因此", "可见", "玩家差评")
        return any(marker in text for marker in conclusion_markers)

    def _looks_like_structured_evidence(self, output: str) -> bool:
        text = output.strip()
        if len(text) >= 80 and any(k in text for k in ("样本", "评论", "玩家", "证据", "统计", "输出", "结果")):
            return True
        if text.startswith("{") or text.startswith("["):
            try:
                json.loads(text)
                return True
            except Exception:
                return False
        jsonish_keys = ("evidence_package", "status_report", "sample_size", "data_count", "positive", "negative")
        return any(key in text for key in jsonish_keys)

    def _find_first_pattern(self, text: str, patterns: Tuple[str, ...]) -> Optional[str]:
        lower = text.lower()
        for pattern in patterns:
            if pattern.lower() in lower:
                return pattern
        return None

    # ------------------------------------------------------------------
    # Small utilities
    # ------------------------------------------------------------------
    def _default_logs_dir(self) -> Path:
        # If this file is placed at agents/analyze_agent/check_agent.py, this resolves
        # to agents/logs, matching the existing project convention.
        return Path(__file__).resolve().parent.parent / "logs"

    def _new_run_id(self) -> str:
        seed = f"{os.getpid()}-{_dt.datetime.now().isoformat()}".encode("utf-8")
        return hashlib.sha1(seed).hexdigest()[:10]

    def _now_iso(self) -> str:
        return _dt.datetime.now().astimezone().isoformat(timespec="seconds")

    def _digest(self, text: str) -> str:
        return hashlib.sha1(str(text or "").encode("utf-8", errors="ignore")).hexdigest()[:12]

    def _truncate(self, text: str, max_chars: int) -> str:
        text = str(text or "")
        if len(text) <= max_chars:
            return text
        return text[:max_chars] + f"\n...[truncated {len(text) - max_chars} chars]"

    def _model_to_dict(self, model_obj: Any) -> Dict[str, Any]:
        if hasattr(model_obj, "model_dump"):
            return model_obj.model_dump()
        if hasattr(model_obj, "dict"):
            return model_obj.dict()
        if isinstance(model_obj, dict):
            return model_obj
        return dict(model_obj)


if __name__ == "__main__":
    # Offline smoke test; does not require DeepSeek API key.
    inspector = CheckAgent(enable_llm_audit=False, logs_dir=Path(__file__).with_name("logs"))
    ledger = {"tool_execution_history": []}
    verdict = inspector.audit_single_step(
        1,
        "模块: tool_player_profile\n规定机器动作: 调用 tool_player_profile",
        "[物理算子执行成功] 玩家画像重构完毕。以下为当前限定条件下的过滤统计事实资产：{\"data_count\": 100, \"positive_ratio\": 0.42}",
        ledger,
    )
    inspector.log_record(1, "模块: tool_player_profile", "[物理算子执行成功] ...", verdict.audit_opinion, 1, verdict.feedback_reason, judgment=verdict)
    package = inspector.generate_audit_package()
    print(json.dumps(package.completion_summary, ensure_ascii=False, indent=2))
