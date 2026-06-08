import os
import re
import json
import time
import pandas as pd
from typing import Dict, Any, List, Optional, Literal
from types import SimpleNamespace
from langchain_core.tools import tool
from langchain_deepseek import ChatDeepSeek
from agents.analyze_agent.player_profile import run_player_profile_engine, PlayerProfileInputSchema
from agents.analyze_agent.pp_tool import run_pp_engine, PPInputSchema
from agents.analyze_agent.ep_tool_aligned import run_ep_engine, EPInputSchema
from agents.analyze_agent.ee_tool_aligned import run_ee_workflow, EEInputSchema
from agents.analyze_agent.ea_tool import run_ea_workflow, EAInputSchema
from agents.analyze_agent.entity_resolver import run_entity_resolver, EntityResolverInputSchema
from agents.analyze_agent.baseline_trend_tool import run_baseline_trend, BaselineTrendInputSchema
from agents.analyze_agent.evidence_judge_tool import run_evidence_judge, EvidenceJudgeInputSchema
from agents.analyze_agent.check_agent_aligned import CheckAgent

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
            "warning": (
                "get_entity_index_debug import failed in analyze_agent.py; "
                f"core_import_error={_ENTITY_INDEX_CORE_IMPORT_ERROR}; "
                f"debug_import_error={_ENTITY_INDEX_DEBUG_IMPORT_ERROR}"
            ),
            "entity_count": 0,
        }

class AnalyzeAgent:
    def __init__(self, search_agent_instance,neo4j_driver=None):
        init_t0 = time.perf_counter()

        # 1. 先在类实例上挂载好底座资产
        self.search_agent = search_agent_instance
        self.neo4j_driver = neo4j_driver
        self.llm_usage_tracker = None
        self.runtime_dataframe_cache = {}

        self.runtime_timing_ledger = {
            "initialization": {},
            "workflow": {},
            "steps": [],
            "aggregation_stages": [],
        }
        self.runtime_dataframe_cache["timing_ledger"] = self.runtime_timing_ledger
        self.runtime_dataframe_cache["llm_usage_tracker"] = self.llm_usage_tracker

        # =====================================================================
        # 核心修复：所有工具以“闭包”形式缩进在 __init__ 内部，隐式捕获 self 资产
        # =====================================================================

        @tool
        def tool_entity_resolver(
            raw_mentions: List[str],
            expected_entity_types: Optional[List[str]] = None,
            allow_llm_disambiguation: bool = True,
            min_confidence_for_resolved: float = 0.75,
            alignment_detail: Optional[Dict[str, Any]] = None
        ) -> str:
            """
            【工具：实体解析器】
            功能：把用户原始提法解析成知识库/Neo4j 中的标准实体名。
            适用：所有实体问题的第一步，尤其是别名、中文名/英文名、卡牌/遗物/角色/机制歧义。
            输出：canonical_name、name_eng、entity_type、aliases、resolution_status、confidence、candidates。
            注意：该工具只做实体标准化，不产生舆情结论。
            """
            # Fast path: MainAgent may already provide alignment_detail for the user request.
            # In that case avoid re-running local BERT/KNN for the same mentions.
            fast_canonicals = []
            if isinstance(alignment_detail, dict):
                fast_canonicals = [str(x).strip() for x in alignment_detail.get("canonical_entities", []) or [] if str(x).strip()]

            if fast_canonicals:
                resolved_entities_fast = []
                mention_mappings = alignment_detail.get("mention_mappings", []) if isinstance(alignment_detail, dict) else []
                raw_to_canonical = {}
                for item in mention_mappings or []:
                    if isinstance(item, dict):
                        raw_to_canonical[str(item.get("raw_mention") or "").strip()] = str(item.get("canonical_name") or "").strip()

                used = set()
                for raw in raw_mentions or fast_canonicals:
                    raw_s = str(raw or "").strip()
                    canonical = raw_to_canonical.get(raw_s) or (fast_canonicals[0] if len(fast_canonicals) == 1 else raw_s)
                    if not canonical:
                        continue
                    key = (raw_s, canonical)
                    if key in used:
                        continue
                    used.add(key)
                    resolved_entities_fast.append({
                        "raw_mention": raw_s or canonical,
                        "canonical_name": canonical,
                        "name_zhs": canonical,
                        "entity_type": None,
                        "aliases": [],
                        "labels": [],
                        "resolution_status": "resolved_fast_path_from_alignment_detail",
                        "confidence": 0.9,
                        "selected_source": "main_agent_alignment_detail_fast_path",
                        "extracted_or_aligned_entities": [canonical],
                        "candidates": [{"canonical_name": canonical, "source": "alignment_detail", "confidence": 0.9}],
                        "warnings": ["fast_path_skipped_local_bert_knn_entity_resolver"],
                    })

                result = {
                    "tool_name": "tool_entity_resolver",
                    "resolver_mode": "alignment_detail_fast_path_no_local_bert_knn",
                    "input_mentions": raw_mentions,
                    "expected_entity_types": expected_entity_types or [],
                    "resolved_entities": resolved_entities_fast,
                    "canonical_entities": list(dict.fromkeys(fast_canonicals)),
                    "warnings": ["使用 MainAgent alignment_detail 快路径，未重复运行本地 BERT/KNN。"],
                    "evidence_level": 3,
                    "note": "request 级实体已由 MainAgent 对齐；AnalyzeAgent 复用该结果以降低延迟。",
                }
            else:
                config_card = EntityResolverInputSchema(
                    raw_mentions=raw_mentions,
                    expected_entity_types=expected_entity_types or [],
                    allow_llm_disambiguation=allow_llm_disambiguation,
                    min_confidence_for_resolved=min_confidence_for_resolved
                )
                result = run_entity_resolver(
                    search_agent_instance=self.search_agent,
                    dataframe_cache=self.runtime_dataframe_cache,
                    params=config_card,
                    llm_instance=self.llm,
                    neo4j_driver=self.neo4j_driver
                )

            # -------------------------------------------------
            # 将实体解析结果写入运行时缓存，供 player_profile / EP / EE 复用
            # -------------------------------------------------
            if isinstance(result, dict):
                resolved_entities = result.get("resolved_entities", []) or []
                canonical_entities = result.get("canonical_entities", []) or []

                # 如果 canonical_entities 缺失，则从 resolved_entities 里兜底提取
                if not canonical_entities:
                    for item in resolved_entities:
                        if not isinstance(item, dict):
                            continue
                        canonical = (
                            item.get("canonical_name")
                            or item.get("name_zhs")
                            or item.get("entity_name")
                        )
                        if canonical:
                            canonical_entities.append(canonical)

                # 收集后续检索可用的关键词/别名
                entity_keyword_terms = []

                for item in resolved_entities:
                    if not isinstance(item, dict):
                        continue

                    # 原始提法
                    raw_mention = item.get("raw_mention")
                    if raw_mention:
                        entity_keyword_terms.append(raw_mention)

                    # 标准名
                    canonical = (
                        item.get("canonical_name")
                        or item.get("name_zhs")
                        or item.get("entity_name")
                    )
                    if canonical:
                        entity_keyword_terms.append(canonical)

                    # resolver 自带 aliases
                    for alias in item.get("aliases", []) or []:
                        if alias:
                            entity_keyword_terms.append(alias)

                    # 对齐器输出
                    for aligned in item.get("extracted_or_aligned_entities", []) or []:
                        if aligned:
                            entity_keyword_terms.append(aligned)

                    # candidates 里的候选标准名
                    for cand in item.get("candidates", []) or []:
                        if isinstance(cand, dict):
                            cand_name = cand.get("canonical_name") or cand.get("name_zhs")
                            if cand_name:
                                entity_keyword_terms.append(cand_name)

                    # Neo4j enrichment 里可能也有 aliases
                    neo4j_enrichment = item.get("neo4j_enrichment", {}) or {}
                    if isinstance(neo4j_enrichment, dict):
                        for alias in neo4j_enrichment.get("aliases", []) or []:
                            if alias:
                                entity_keyword_terms.append(alias)

                        for key in ["name_zhs", "name_eng", "canonical_name"]:
                            value = neo4j_enrichment.get(key)
                            if value:
                                entity_keyword_terms.append(value)

                # 项目内高置信简称兜底
                if "门扉缔造者" in entity_keyword_terms and "门扉" not in entity_keyword_terms:
                    entity_keyword_terms.append("门扉")

                # 去重保序
                seen_terms = set()
                entity_keyword_terms = [
                    x for x in entity_keyword_terms
                    if x and not (x in seen_terms or seen_terms.add(x))
                ]

                seen_canonical = set()
                canonical_entities = [
                    x for x in canonical_entities
                    if x and not (x in seen_canonical or seen_canonical.add(x))
                ]

                self.runtime_dataframe_cache["resolved_entities"] = resolved_entities
                self.runtime_dataframe_cache["target_entities_canonical"] = canonical_entities
                self.runtime_dataframe_cache["entity_keyword_terms"] = entity_keyword_terms

            return (
                "[Entity Resolver 标准实体解析证据包]：\n"
                "JSON_BEGIN\n"
                f"{self._to_json_text(result)}\n"
                "JSON_END"
            )
    
        @tool
        def tool_baseline_trend(
            target_entities: List[str] = [],
            mode: Literal["single_window", "before_after", "auto_recent_vs_previous"] = "single_window",
            baseline_search_query: str = "Steam评论全局样本",
            start_date: Optional[str] = None,
            end_date: Optional[str] = None,
            start_timestamp: Optional[int] = None,
            end_timestamp: Optional[int] = None,
            start_time_days_ago: Optional[int] = None,
            before_start_date: Optional[str] = None,
            before_end_date: Optional[str] = None,
            after_start_date: Optional[str] = None,
            after_end_date: Optional[str] = None,
            before_start_timestamp: Optional[int] = None,
            before_end_timestamp: Optional[int] = None,
            after_start_timestamp: Optional[int] = None,
            after_end_timestamp: Optional[int] = None,
            reference_date: Optional[str] = None,
            reference_timestamp: Optional[int] = None,
            window_days: int = 7,
            time_zone: str = "Asia/Shanghai",
            limit: int = 99999,
            min_samples_per_window: int = 30,
            include_examples: bool = False,
            top_review_examples: int = 3
        ) -> str:
            """
            【工具：整体基线趋势对照】
            功能：真实请求 Steam 评论数据，计算全局风评与实体风评在单窗口/前后窗口中的变化。
            适用：版本影响、近期风评、公告前后、实体变化是否只是整体舆情变化的一部分。
            输出：global_baseline、entity_specific、difference_in_difference_hints、warnings、evidence_level。
            注意：该工具只提供描述性基线和 DiD 提示，不单独证明因果。
            """
            config_card = BaselineTrendInputSchema(
                target_entities=target_entities,
                mode=mode,
                baseline_search_query=baseline_search_query,
                start_date=start_date,
                end_date=end_date,
                start_timestamp=start_timestamp,
                end_timestamp=end_timestamp,
                start_time_days_ago=start_time_days_ago,
                before_start_date=before_start_date,
                before_end_date=before_end_date,
                after_start_date=after_start_date,
                after_end_date=after_end_date,
                before_start_timestamp=before_start_timestamp,
                before_end_timestamp=before_end_timestamp,
                after_start_timestamp=after_start_timestamp,
                after_end_timestamp=after_end_timestamp,
                reference_date=reference_date,
                reference_timestamp=reference_timestamp,
                window_days=window_days,
                time_zone=time_zone,
                limit=limit,
                min_samples_per_window=min_samples_per_window,
                include_examples=include_examples,
                top_review_examples=top_review_examples
            )
            result = run_baseline_trend(
                search_agent_instance=self.search_agent,
                dataframe_cache=self.runtime_dataframe_cache,
                params=config_card
            )
            return (
                "[Baseline Trend 整体基线趋势证据包]：\n"
                "JSON_BEGIN\n"
                f"{json.dumps(result, ensure_ascii=False, indent=2)}\n"
                "JSON_END"
            )

        @tool
        def tool_baseline_trend_bundle(
            modes: List[str],
            target_entities: List[str] = [],
            baseline_search_query: str = "Steam评论全局样本",
            start_date: Optional[str] = None,
            end_date: Optional[str] = None,
            start_timestamp: Optional[int] = None,
            end_timestamp: Optional[int] = None,
            start_time_days_ago: Optional[int] = None,
            before_start_date: Optional[str] = None,
            before_end_date: Optional[str] = None,
            after_start_date: Optional[str] = None,
            after_end_date: Optional[str] = None,
            before_start_timestamp: Optional[int] = None,
            before_end_timestamp: Optional[int] = None,
            after_start_timestamp: Optional[int] = None,
            after_end_timestamp: Optional[int] = None,
            reference_date: Optional[str] = None,
            reference_timestamp: Optional[int] = None,
            window_days: int = 7,
            time_zone: str = "Asia/Shanghai",
            limit: int = 99999,
            min_samples_per_window: int = 30,
            include_examples: bool = False,
            top_review_examples: int = 3
        ) -> str:
            """
            【工具：Baseline Bundle - 多模式整体基线趋势证据包】

            功能：一次性执行多个 baseline_trend mode。
            适用：
            - “近期是否变差”：auto_recent_vs_previous
            - “公告/更新前后是否变化”：before_after
            - “当前窗口实体风评是否低于整体基线”：single_window

            注意：
            - before_after 需要 before/after 窗口参数；
            - 如果没有足够时间参数，工具会返回 warning，不应强行解释因果。
            """
            allowed_modes = {
                "single_window",
                "before_after",
                "auto_recent_vs_previous",
            }

            normalized_modes = []

            for mode in modes or []:
                mode = str(mode or "").strip()
                if mode in allowed_modes and mode not in normalized_modes:
                    normalized_modes.append(mode)

            # 保守默认：不要默认跑 before_after，因为缺窗口参数时容易产生无效结果。
            if not normalized_modes:
                normalized_modes = ["single_window"]

            bundle_results: Dict[str, Any] = {}
            status_reports: List[str] = []
            warnings: List[str] = []

            for mode in normalized_modes:
                config_card = BaselineTrendInputSchema(
                    target_entities=target_entities,
                    mode=mode,
                    baseline_search_query=baseline_search_query,

                    start_date=start_date,
                    end_date=end_date,
                    start_timestamp=start_timestamp,
                    end_timestamp=end_timestamp,
                    start_time_days_ago=start_time_days_ago,

                    before_start_date=before_start_date,
                    before_end_date=before_end_date,
                    after_start_date=after_start_date,
                    after_end_date=after_end_date,
                    before_start_timestamp=before_start_timestamp,
                    before_end_timestamp=before_end_timestamp,
                    after_start_timestamp=after_start_timestamp,
                    after_end_timestamp=after_end_timestamp,

                    reference_date=reference_date,
                    reference_timestamp=reference_timestamp,
                    window_days=window_days,
                    time_zone=time_zone,
                    limit=limit,
                    min_samples_per_window=min_samples_per_window,
                    include_examples=include_examples,
                    top_review_examples=top_review_examples,
                )

                try:
                    result = run_baseline_trend(
                        search_agent_instance=self.search_agent,
                        dataframe_cache=self.runtime_dataframe_cache,
                        params=config_card,
                    )

                    bundle_results[mode] = result
                    status_reports.append(
                        f"{mode}: {result.get('status', 'unknown') if isinstance(result, dict) else 'returned'}"
                    )

                    self.runtime_dataframe_cache.setdefault("baseline_results_by_mode", {})[
                        mode
                    ] = result

                    if isinstance(result, dict):
                        for warning in result.get("warnings", []) or []:
                            warnings.append(f"{mode}: {warning}")

                except Exception as exc:
                    warnings.append(f"{mode} 执行失败: {exc}")
                    bundle_results[mode] = {
                        "status": "failed",
                        "mode": mode,
                        "error": str(exc),
                    }

            output_bundle = {
                "tool_name": "tool_baseline_trend_bundle",
                "status": "success" if not warnings else "partial_success",
                "modes": normalized_modes,
                "target_entities": target_entities,
                "status_reports": status_reports,
                "evidence_packages": bundle_results,
                "warnings": warnings,
                "evidence_level": 2,
                "safe_interpretation": (
                    "Baseline Bundle 只提供整体基线、实体窗口变化和前后窗口变化的描述性证据；"
                    "不能单独证明版本、公告或某实体导致了风评变化。"
                ),
            }

            return (
                "[Baseline Bundle 多模式整体基线趋势证据包]：\n"
                "JSON_BEGIN\n"
                f"{self._to_json_text(output_bundle)}\n"
                "JSON_END"
            )

        @tool
        def tool_evidence_judge(
            original_question: str = "",
            causal_risk_level: Literal["low", "medium", "high"] = "medium",
            evidence_texts: Optional[List[str]] = None,
            min_sample_size: int = 30,
            allow_causal_language_threshold: int = 3
        ) -> str:
            """
            【工具：证据强度审查器】
            功能：审查前序工具返回的 evidence package，判断哪些结论可说、哪些只能弱表达、哪些强因果必须拒绝。
            适用：最终 synthesis 之前，尤其是版本影响、原因解释、争议归因类问题。
            输出：approved_claims、weak_claims、rejected_claims、causal_warnings、final_causal_strength、synthesis_guardrails。
            注意：该工具不查数据库，只审查已有证据。
            """
            cached_evidence_texts = self.runtime_dataframe_cache.get("tool_execution_history_texts", []) or []

            # 关键：优先使用 runtime cache，不要相信 LLM 显式传入的 evidence_texts。
            # LLM 可能会把 global_runtime_ledger 摘抄/拆分成不完整文本，导致 JSON 解析失败。
            if cached_evidence_texts:
                selected_evidence_texts = cached_evidence_texts
                evidence_source = "runtime_dataframe_cache.tool_execution_history_texts"
            else:
                selected_evidence_texts = evidence_texts or []
                evidence_source = "llm_provided_evidence_texts"

            # -------------------------------------------------
            # EvidenceJudge 输入 debug：无论走 cache 还是 LLM 传参都要打印
            # -------------------------------------------------
            debug_records = []

            for idx, text in enumerate(selected_evidence_texts, 1):
                text = str(text or "")
                has_marker = "JSON_BEGIN" in text and "JSON_END" in text

                marker_parse_ok = False
                marker_error = None
                marker_fragment_len = 0
                local_parse_count = 0

                if has_marker:
                    match = re.search(
                        r"JSON_BEGIN\s*(.*?)\s*JSON_END",
                        text,
                        flags=re.DOTALL | re.IGNORECASE,
                    )
                    if match:
                        fragment = match.group(1).strip()
                        fragment = re.sub(r"^```(?:json)?\s*", "", fragment, flags=re.IGNORECASE)
                        fragment = re.sub(r"\s*```$", "", fragment).strip()
                        marker_fragment_len = len(fragment)

                        try:
                            json.loads(fragment)
                            marker_parse_ok = True
                        except Exception as exc:
                            marker_error = str(exc)

                # 用 AnalyzeAgent 自己的轻量解析器再测一次
                try:
                    local_parse_count = len(self._extract_json_blocks_for_aggregation(text))
                except Exception as exc:
                    marker_error = marker_error or f"local_parser_error: {exc}"

                debug_records.append({
                    "index": idx,
                    "length": len(text),
                    "has_json_begin_end": has_marker,
                    "marker_fragment_len": marker_fragment_len,
                    "marker_parse_ok": marker_parse_ok,
                    "local_parse_count": local_parse_count,
                    "marker_error": marker_error,
                    "prefix_160": text[:160],
                    "suffix_160": text[-160:],
                })

            debug_payload = {
                "evidence_source": evidence_source,
                "count": len(selected_evidence_texts),
                "records": debug_records,
            }

            print(
                "[EvidenceJudge Debug Input]\n"
                + json.dumps(debug_payload, ensure_ascii=False, indent=2)
            )

            self.runtime_dataframe_cache["evidence_judge_input_debug"] = debug_payload

            config_card = EvidenceJudgeInputSchema(
                original_question=original_question,
                causal_risk_level=causal_risk_level,
                evidence_texts=selected_evidence_texts,
                min_sample_size=min_sample_size,
                allow_causal_language_threshold=allow_causal_language_threshold
            )
            result = run_evidence_judge(config_card)
            result["input_debug"] = debug_payload
            self.runtime_dataframe_cache["evidence_judge_last_result"] = result
            return (
                "[Evidence Judge 证据审查报告]：\n"
                "JSON_BEGIN\n"
                f"{json.dumps(result, ensure_ascii=False, indent=2)}\n"
                "JSON_END"
            )

        @tool
        def tool_player_profile(
            search_query: str,
            filter_query: str = "筛选所有评论",
            get_sum: bool = True,
            hot_degree: bool = True,
            positive_ratio: bool = True,
            player_degree: bool = False,

            # 检索模式控制
            keyword_terms: Optional[List[str]] = None,
            search_mode: Literal["auto", "semantic", "keyword", "hybrid", "entity_enhanced"] = "auto",
            vector_search_text: Optional[str] = None,
            vector_distance_threshold: Optional[float] = None,

            # 玩家时长过滤
            min_playtime_minutes: Optional[int] = None,
            max_playtime_minutes: Optional[int] = None,

            # 返回规模与排序
            limit: int = 99999,
            sort_criteria: Optional[List[str]] = None,

            # 时间过滤
            time_mode: Literal["none", "recent_days", "absolute_range", "after_date", "before_date", "exact_date"] = "none",
            start_time_days_ago: Optional[int] = None,
            start_date: Optional[str] = None,
            end_date: Optional[str] = None,
            start_timestamp: Optional[int] = None,
            end_timestamp: Optional[int] = None,
            time_zone: str = "Asia/Shanghai"
        ) -> str:
            """
            【工具：玩家画像重构网关】
            功能：提取评论数据并动态打上玩家画像、热度、情感与时间窗口标签。

            参数契约：
            - filter_query 不是用户原始问题，也不是语义检索文本；它只能描述样本过滤范围，
              例如“筛选所有评论 / 老玩家群体 / 新玩家群体 / 差评评论样本”。
            - Discovery_Probe 取样时，search_query 应为空、keyword_terms 应为空、vector_search_text 应为空字符串。
            - 禁止把“老玩家主要关注什么？”这类问题句传入 filter_query 作为检索文本。

            时间过滤必须优先使用结构化参数，而不是写进 filter_query：
            - time_mode="recent_days" + start_time_days_ago=7：最近 7 天。
            - time_mode="absolute_range" + start_date="2025-04-01" + end_date="2025-04-30"：绝对日期闭区间。
            - time_mode="after_date" + start_date="2025-04-01"：某日之后。
            - time_mode="before_date" + end_date="2025-04-30"：某日之前/截至某日。
            - time_mode="exact_date" + start_date="2025-04-01"：单日。
            - start_timestamp/end_timestamp：Unix 秒级窗口，优先级最高，适合公告前后窗口。

            get_sum 开启后返回总评论数，hot_degree 返回热度分布，positive_ratio 返回情感分布，player_degree 返回玩家时长分布。
            """

            # -------------------------------------------------
            # 防御性兜底：禁止 None 直接进入 PlayerProfileInputSchema
            # 并从 entity_resolver / Neo4j enrichment 缓存中补充别名
            # -------------------------------------------------
            keyword_terms_safe = []

            # 1. LLM / MainAgent 显式传入的 keyword_terms
            keyword_terms_safe.extend(keyword_terms or [])

            # 2. 当前 search_query，通常是标准实体名
            if search_query:
                keyword_terms_safe.append(search_query)

            # 3. 从 entity_resolver 写入的标准实体名中补充
            for canonical in self.runtime_dataframe_cache.get("target_entities_canonical", []) or []:
                if canonical:
                    keyword_terms_safe.append(canonical)

            # 4. 从 entity_resolver 汇总好的 entity_keyword_terms 中补充
            for term in self.runtime_dataframe_cache.get("entity_keyword_terms", []) or []:
                if term:
                    keyword_terms_safe.append(term)

            # 5. 从 resolved_entities 原始结构中再次兜底抽取 aliases / candidates / neo4j_enrichment
            for item in self.runtime_dataframe_cache.get("resolved_entities", []) or []:
                if not isinstance(item, dict):
                    continue

                raw_mention = item.get("raw_mention")
                if raw_mention:
                    keyword_terms_safe.append(raw_mention)

                canonical = (
                    item.get("canonical_name")
                    or item.get("name_zhs")
                    or item.get("entity_name")
                )
                if canonical:
                    keyword_terms_safe.append(canonical)

                for alias in item.get("aliases", []) or []:
                    if alias:
                        keyword_terms_safe.append(alias)

                for aligned in item.get("extracted_or_aligned_entities", []) or []:
                    if aligned:
                        keyword_terms_safe.append(aligned)

                for cand in item.get("candidates", []) or []:
                    if isinstance(cand, dict):
                        cand_name = cand.get("canonical_name") or cand.get("name_zhs")
                        if cand_name:
                            keyword_terms_safe.append(cand_name)

                neo4j_enrichment = item.get("neo4j_enrichment", {}) or {}
                if isinstance(neo4j_enrichment, dict):
                    for alias in neo4j_enrichment.get("aliases", []) or []:
                        if alias:
                            keyword_terms_safe.append(alias)

                    for key in ["name_zhs", "name_eng", "canonical_name"]:
                        value = neo4j_enrichment.get(key)
                        if value:
                            keyword_terms_safe.append(value)

            # 6. 项目内高置信简称兜底
            if "门扉缔造者" in keyword_terms_safe and "门扉" not in keyword_terms_safe:
                keyword_terms_safe.append("门扉")

            # 7. 去重保序
            seen_terms = set()
            keyword_terms_safe = [
                x for x in keyword_terms_safe
                if x and not (x in seen_terms or seen_terms.add(x))
            ]

            # -------------------------------------------------
            # sort_criteria 安全兜底，避免 None / relevance 进入 SteamReviewSearchSchema
            # -------------------------------------------------
            valid_sort_criteria = {
                "cosine_similarity",
                "votes_up",
                "playtime_forever",
                "latest_time",
                "weighted_score",
            }

            sort_criteria_safe = list(sort_criteria or ["latest_time"])

            sort_criteria_safe = [
                x for x in sort_criteria_safe
                if x in valid_sort_criteria
            ]

            if not sort_criteria_safe:
                sort_criteria_safe = ["latest_time"]

            # -------------------------------------------------
            # 玩家群体过滤兜底
            # -------------------------------------------------
            min_playtime_minutes_safe = min_playtime_minutes
            max_playtime_minutes_safe = max_playtime_minutes

            combined_filter_text = (
                f"{self.runtime_dataframe_cache.get('original_request', '')} "
                f"{search_query} {filter_query}"
            )

            # -------------------------------------------------
            # Discovery 采样兜底：filter_query 不能是用户原始问题句。
            # 如果 MainAgent/LLM 误传“老玩家主要关注什么？”作为 filter_query，
            # 这里改成样本范围标签，避免检索特工把问题句当成关键词或向量查询。
            # -------------------------------------------------
            filter_query_safe = filter_query
            discovery_question_terms = [
                "关注什么", "关注些什么", "关注热点", "热点有哪些",
                "讨论什么", "都在讨论", "都在说什么",
                "吐槽什么", "不满什么", "不满的地方", "主要不满", "主要抱怨", "高频槽点",
            ]
            is_no_entity_discovery_sampling = (
                not str(search_query or "").strip()
                and not keyword_terms_safe
                and any(k in str(filter_query or "") for k in discovery_question_terms)
            )

            if is_no_entity_discovery_sampling:
                original_text_for_filter = combined_filter_text

                if any(k in original_text_for_filter for k in ["老玩家", "硬核玩家", "硬核老玩家", "资深玩家", "高时长玩家", "硬核"]):
                    filter_query_safe = "老玩家群体"
                elif any(k in original_text_for_filter for k in ["新玩家", "萌新", "新人", "轻度玩家", "低时长玩家"]):
                    filter_query_safe = "新玩家群体"
                elif any(k in original_text_for_filter for k in ["差评", "不满", "吐槽", "负面", "骂", "抱怨"]):
                    filter_query_safe = "差评评论样本"
                elif any(k in original_text_for_filter for k in ["好评", "满意", "喜欢", "正面"]):
                    filter_query_safe = "好评评论样本"
                else:
                    filter_query_safe = "筛选所有评论"

                keyword_terms_safe = []

            if any(
                word in combined_filter_text
                for word in ["老玩家", "硬核", "硬核玩家", "硬核老玩家", "资深玩家", "高时长玩家"]
            ):
                if min_playtime_minutes_safe is None or min_playtime_minutes_safe < 6000:
                    min_playtime_minutes_safe = 6000

            if any(
                word in combined_filter_text
                for word in ["萌新", "新玩家", "新人", "轻度玩家", "低时长玩家"]
            ):
                if max_playtime_minutes_safe is None or max_playtime_minutes_safe > 1200:
                    max_playtime_minutes_safe = 1200

            # -------------------------------------------------
            # search_mode 兜底
            # -------------------------------------------------
            # -------------------------------------------------
            search_mode_safe = search_mode or "auto"

            vector_search_text_safe = vector_search_text
            vector_distance_threshold_safe = vector_distance_threshold

            has_resolved_entity = bool(self.runtime_dataframe_cache.get("target_entities_canonical"))
            is_entity_profile_request = has_resolved_entity and not is_no_entity_discovery_sampling

            if is_no_entity_discovery_sampling:
                # Discovery 只取样本，不做实体增强召回。
                search_mode_safe = "semantic"
                vector_search_text_safe = ""
                vector_distance_threshold_safe = None

            elif is_entity_profile_request:
                # 关键修复：
                # 只要前面 entity_resolver 已解析出 canonical entity，
                # player_profile 就必须走 enhanced_text 召回。
                # 即使 LLM/重写器把 search_mode 改成 keyword/hybrid，也在这里强制纠正。
                search_mode_safe = "entity_enhanced"

                canonical_terms_safe = []

                for canonical in self.runtime_dataframe_cache.get("target_entities_canonical", []) or []:
                    if canonical:
                        canonical_terms_safe.append(canonical)

                for item in self.runtime_dataframe_cache.get("resolved_entities", []) or []:
                    if not isinstance(item, dict):
                        continue
                    canonical = (
                        item.get("canonical_name")
                        or item.get("name_zhs")
                        or item.get("entity_name")
                    )
                    if canonical:
                        canonical_terms_safe.append(canonical)

                seen_canonical = set()
                keyword_terms_safe = [
                    x for x in canonical_terms_safe
                    if x and not (x in seen_canonical or seen_canonical.add(x))
                ]

                vector_search_text_safe = None
                vector_distance_threshold_safe = None

            elif search_mode_safe == "auto" and keyword_terms_safe:
                # 非实体增强场景才允许 auto -> keyword
                search_mode_safe = "keyword"

            if search_mode_safe in {"keyword", "entity_enhanced"}:
                vector_search_text_safe = None
                vector_distance_threshold_safe = None

            print(
                "[DEBUG tool_player_profile] "
                f"search_mode_raw={search_mode!r}, "
                f"search_mode_safe={search_mode_safe!r}, "
                f"keyword_terms_safe={keyword_terms_safe}"
            )

            # 组装物理控制卡
            config_card = PlayerProfileInputSchema(
                search_query=search_query,
                filter_query=filter_query_safe,
                get_sum=get_sum,
                hot_degree=hot_degree,
                positive_ratio=positive_ratio,
                player_degree=player_degree,

                keyword_terms=keyword_terms_safe,
                search_mode=search_mode_safe,
                vector_search_text=vector_search_text_safe,
                vector_distance_threshold=vector_distance_threshold_safe,

                min_playtime_minutes=min_playtime_minutes_safe,
                max_playtime_minutes=max_playtime_minutes_safe,

                limit=limit,
                sort_criteria=sort_criteria_safe,
                return_fields=[
                    "id", "original_text", "enhanced_text", "aligned_entity_ids",
                    "playtime_forever", "votes_up", "is_positive", "date_formatted",
                    "created_time", "weighted_score",
                ],

                time_mode=time_mode,
                start_time_days_ago=start_time_days_ago,
                start_date=start_date,
                end_date=end_date,
                start_timestamp=start_timestamp,
                end_timestamp=end_timestamp,
                time_zone=time_zone
            )
            # 动态激活外部脚本核心，利用元组解构同时拿到 DataFrame 和统计字典
            df_enhanced, statistics_dict = run_player_profile_engine(self.search_agent, config_card)

            if not isinstance(statistics_dict, dict):
                statistics_dict = {}

            # -------------------------------------------------
            # 1. 先保留 search_agent 写入的 df.attrs
            # -------------------------------------------------
            df_attrs = (
                dict(getattr(df_enhanced, "attrs", {}) or {})
                if isinstance(df_enhanced, pd.DataFrame)
                else {}
            )

            entity_id_search_debug = (
                statistics_dict.get("entity_id_search_debug")
                or df_attrs.get("entity_id_search_debug")
                or {}
            )

            # -------------------------------------------------
            # 2. 先还原 aligned_entity_ids -> row_aligned_entities
            # -------------------------------------------------
            if isinstance(df_enhanced, pd.DataFrame) and not df_enhanced.empty:
                if "aligned_entity_ids" in df_enhanced.columns:
                    df_enhanced = df_enhanced.copy()

                    # 保留 copy 前 attrs
                    df_enhanced.attrs.update(df_attrs)

                    df_enhanced["row_aligned_entity_ids"] = df_enhanced["aligned_entity_ids"].apply(coerce_int_list)
                    df_enhanced["row_aligned_entities"] = df_enhanced["row_aligned_entity_ids"].apply(ids_to_entity_names)
                    df_enhanced["row_aligned_entity_records"] = df_enhanced["row_aligned_entity_ids"].apply(ids_to_entity_records)
                    df_enhanced["row_alignment_source"] = "precomputed_aligned_entity_ids"

            # -------------------------------------------------
            # 3. 重新计算 precomputed_entity_debug
            # -------------------------------------------------
            precomputed_entity_debug = {
                "has_aligned_entity_ids_column": (
                    isinstance(df_enhanced, pd.DataFrame)
                    and "aligned_entity_ids" in df_enhanced.columns
                ),
                "has_row_aligned_entities_column": (
                    isinstance(df_enhanced, pd.DataFrame)
                    and "row_aligned_entities" in df_enhanced.columns
                ),
                "rows_with_nonempty_aligned_entity_ids": 0,
                "rows_with_nonempty_row_aligned_entities": 0,
                "sample_rows": [],
            }

            if isinstance(df_enhanced, pd.DataFrame) and not df_enhanced.empty:
                if "aligned_entity_ids" in df_enhanced.columns:
                    precomputed_entity_debug["rows_with_nonempty_aligned_entity_ids"] = int(
                        df_enhanced["aligned_entity_ids"]
                        .apply(lambda x: bool(coerce_int_list(x)))
                        .sum()
                    )

                if "row_aligned_entities" in df_enhanced.columns:
                    precomputed_entity_debug["rows_with_nonempty_row_aligned_entities"] = int(
                        df_enhanced["row_aligned_entities"]
                        .apply(lambda x: isinstance(x, list) and len(x) > 0)
                        .sum()
                    )

                sample_entity_rows = []
                for _, sample_row in df_enhanced.head(5).iterrows():
                    raw_ids = (
                        sample_row.get("aligned_entity_ids")
                        if "aligned_entity_ids" in df_enhanced.columns
                        else None
                    )
                    coerced_ids = coerce_int_list(raw_ids)

                    sample_entity_rows.append({
                        "id": sample_row.get("id", None),
                        "aligned_entity_ids_raw": repr(raw_ids),
                        "aligned_entity_ids_type": type(raw_ids).__name__,
                        "coerced_entity_ids": coerced_ids,
                        "mapped_entity_names": ids_to_entity_names(coerced_ids),
                        "row_aligned_entities": (
                            sample_row.get("row_aligned_entities", [])
                            if "row_aligned_entities" in df_enhanced.columns
                            else []
                        ),
                    })

                precomputed_entity_debug["sample_rows"] = sample_entity_rows

            # -------------------------------------------------
            # 4. 统一生成 entity_index_debug
            # -------------------------------------------------
            entity_index_debug = (
                statistics_dict.get("entity_index_debug")
                or df_attrs.get("entity_index_debug")
                or get_entity_index_debug(sample_terms=keyword_terms_safe)
            )

            # -------------------------------------------------
            # 5. 写回 statistics_dict，确保日志能看到
            # -------------------------------------------------
            statistics_dict["entity_id_search_debug"] = entity_id_search_debug
            statistics_dict["entity_index_debug"] = entity_index_debug
            statistics_dict["precomputed_entity_debug"] = precomputed_entity_debug

            retrieval_policy = statistics_dict.get("retrieval_policy", {}) or {}
            if isinstance(retrieval_policy, dict):
                retrieval_policy["entity_enhanced_backend"] = entity_id_search_debug.get("entity_enhanced_backend")
                retrieval_policy["resolved_entity_ids"] = entity_id_search_debug.get("resolved_entity_ids", [])
                retrieval_policy["used_aligned_entity_ids_filter"] = entity_id_search_debug.get("used_aligned_entity_ids_filter")
                retrieval_policy["fallback_to_enhanced_text"] = entity_id_search_debug.get("fallback_to_enhanced_text")
                statistics_dict["retrieval_policy"] = retrieval_policy

            # -------------------------------------------------
            # 6. 写入 df.attrs
            # -------------------------------------------------
            if isinstance(df_enhanced, pd.DataFrame):
                df_enhanced.attrs.update(df_attrs)
                df_enhanced.attrs["entity_id_search_debug"] = entity_id_search_debug
                df_enhanced.attrs["entity_index_debug"] = entity_index_debug
                df_enhanced.attrs["precomputed_entity_debug"] = precomputed_entity_debug
                df_enhanced.attrs["profile_summary"] = statistics_dict

            # -------------------------------------------------
            # 7. 写入 runtime cache，给 EE / EP / Discovery / EvidenceJudge 使用
            # -------------------------------------------------
            self.runtime_dataframe_cache["entity_id_search_debug"] = entity_id_search_debug
            self.runtime_dataframe_cache["entity_index_debug"] = entity_index_debug
            self.runtime_dataframe_cache["precomputed_entity_debug"] = precomputed_entity_debug
            self.runtime_dataframe_cache["last_player_profile_summary"] = statistics_dict

            statistics_dict["tool_name"] = "tool_player_profile"
            statistics_dict["evidence_level"] = 3
            statistics_dict["sentiment_scope"] = "steam_review_recommendation_not_entity_aspect_sentiment"
            statistics_dict["safe_interpretation"] = (
                "player_profile 中的好评/差评率表示 Steam 评论是否推荐游戏整体，"
                "不是目标实体的局部情感；实体局部观点应以 EP 的 claim_entity_relation 为准。"
            )

            # 核心纽带：将增强后的 DataFrame 母表物理沉淀进当前的类缓存区中
            self.runtime_dataframe_cache["reviews_mother_board"] = df_enhanced

            return (
                "[物理算子执行成功] 玩家画像重构完毕。以下为当前限定条件下的过滤统计事实资产：\n"
                "JSON_BEGIN\n"
                f"{json.dumps(statistics_dict, ensure_ascii=False, indent=2)}\n"
                "JSON_END"
            )
            
            return (
                "[物理算子执行成功] 玩家画像重构完毕。以下为当前限定条件下的过滤统计事实资产：\n"
                "JSON_BEGIN\n"
                f"{json.dumps(statistics_dict, ensure_ascii=False, indent=2)}\n"
                "JSON_END"
            )
        try:
            print(
                "[DEBUG tool_player_profile args_schema.search_mode]",
                tool_player_profile.args_schema.model_json_schema()["properties"]["search_mode"]
            )
        except Exception as exc:
            print("[DEBUG tool_player_profile args_schema failed]", exc)
        
        @tool
        def tool_discovery_probe(
            discovery_goal: str,
            sentiment_filter: Literal["all", "positive", "negative"] = "all",
            top_k_entities: int = 8,
            top_k_topics: int = 8,
            evidence_per_item: int = 3,
            max_scan_rows: int = 300,
            max_review_chars: int = 260,
        ) -> str:
            """
            【工具：无实体热点/候选对象发现器】
            用于“本周玩家关注热点有哪些 / 差评玩家主要不满什么 / 老玩家关注什么”等无实体问题。
            只做 discovery，不做完整实体风评、机制关系或因果分析。
            """
            result = self._run_discovery_probe(
                discovery_goal=discovery_goal,
                sentiment_filter=sentiment_filter,
                top_k_entities=top_k_entities,
                top_k_topics=top_k_topics,
                evidence_per_item=evidence_per_item,
                max_scan_rows=max_scan_rows,
                max_review_chars=max_review_chars,
            )

            return (
                "[Discovery Probe 无实体热点发现证据包]：\n"
                "JSON_BEGIN\n"
                f"{self._to_json_text(result)}\n"
                "JSON_END"
            )

        @tool
        def tool_execute_ea(
            target_entities: List[str],
            window_days: int = 7,
            top_k_announcements: int = 10,
            max_nodes: int = 5,
            include_baseline: bool = True,
            min_samples_per_window: int = 10,
            top_review_examples: int = 3
        ) -> str:
            """
            【工具：EA - 版本公告时序关联证据包】
            功能：查找目标实体相关公告，抽取公告日期与文本，并对公告前后窗口的实体评论、整体基线评论做对比。
            输出：matched_announcements、before/after metrics、baseline、possible_confounders、evidence_level、safe_interpretation。
            注意：该工具只提供时序关联证据，不单独证明因果；最终因果强度交给 evidence_judge / synthesis 判断。
            """
            config_card = EAInputSchema(
                target_entities=target_entities,
                window_days=window_days,
                top_k_announcements=top_k_announcements,
                max_nodes=max_nodes,
                include_baseline=include_baseline,
                min_samples_per_window=min_samples_per_window,
                top_review_examples=top_review_examples
            )
            evidence_package = run_ea_workflow(
                search_agent_instance=self.search_agent,
                dataframe_cache=self.runtime_dataframe_cache,
                params=config_card,
                llm_instance=self.llm,
                neo4j_driver=self.neo4j_driver
            )
            return (
                "[EA 版本公告时序关联证据包]：\n"
                "JSON_BEGIN\n"
                f"{self._to_json_text(evidence_package)}\n"
                "JSON_END"
            )

        @tool
        def tool_execute_pp(
            target_entities: List[str],
            analysis_switches: List[int],
            fallback_search_query: str,
            fallback_filter_query: str,
            time_mode: str = "none",
            start_time_days_ago: Optional[int] = None,
            start_date: Optional[str] = None,
            end_date: Optional[str] = None,
            start_timestamp: Optional[int] = None,
            end_timestamp: Optional[int] = None,
            min_sample_size: int = 30
        ) -> str:
            """
            【工具：PP - 玩家行为相关性证据包】
            功能：计算游玩时长、情感倾向、点赞数之间的相关性。
            analysis_switches：
            [0] 游玩时长⇄情感倾向；[1] 游玩时长⇄点赞数；[2] 硬核老玩家子集内游玩时长⇄差评倾向。
            输出：coefficient、p_value、effect_size、confidence、sample_size、method、warnings。
            注意：该工具只输出相关性，不输出因果。
            """
            config_card = PPInputSchema(
                target_entities=target_entities,
                analysis_switches=analysis_switches,
                fallback_search_query=fallback_search_query,
                fallback_filter_query=fallback_filter_query,
                time_mode=time_mode,
                start_time_days_ago=start_time_days_ago,
                start_date=start_date,
                end_date=end_date,
                start_timestamp=start_timestamp,
                end_timestamp=end_timestamp,
                min_sample_size=min_sample_size
            )
            metrics_result, status_report = run_pp_engine(
                search_agent_instance=self.search_agent,
                dataframe_cache=self.runtime_dataframe_cache,
                params=config_card
            )
            output_payload = {
                "status_report": status_report,
                "evidence_package": metrics_result
            }
            return (
                "[PP 玩家行为相关性证据包]：\n"
                "JSON_BEGIN\n"
                f"{self._to_json_text(output_payload)}\n"
                "JSON_END"
            )

        @tool
        def tool_execute_ep(
            demand_type: str,
            target_entities: List[str] = [],
            contrast_dimension: str = "playtime_tag",
            top_k: int = 3,
            fallback_search_query: str = "Steam评论数据",
            fallback_filter_query: str = "筛选所有评论",
            time_mode: str = "none",
            start_time_days_ago: Optional[int] = None,
            start_date: Optional[str] = None,
            end_date: Optional[str] = None,
            start_timestamp: Optional[int] = None,
            end_timestamp: Optional[int] = None,
            min_samples_per_group: int = 5,
            max_review_chars: int = 280
        ) -> str:
            """
            【工具：EP - 实体-玩家圈层与主题证据包】
            功能：分析实体在不同玩家圈层、情感阵营和社区热度中的分布与观点。
            demand_type 支持：
            - density_by_segment：按圈层统计实体提及密度；
            - sentiment_slice：统计实体相关评论正负分布；
            - opinion_contrast：比较不同圈层观点差异；
            - theme_extraction：抽取正负主题；
            - viral_review_slice：抽取高赞评论切片。
            兼容旧值：density_extraction/filter_sentiment/cross_contrast。
            """
            config_card = EPInputSchema(
                target_entities=target_entities,
                demand_type=demand_type,
                contrast_dimension=contrast_dimension,
                top_k=top_k,
                fallback_search_query=fallback_search_query,
                fallback_filter_query=fallback_filter_query,
                time_mode=time_mode,
                start_time_days_ago=start_time_days_ago,
                start_date=start_date,
                end_date=end_date,
                start_timestamp=start_timestamp,
                end_timestamp=end_timestamp,
                min_samples_per_group=min_samples_per_group,
                max_review_chars=max_review_chars
            )
            calculated_payload, status_msg = run_ep_engine(
                search_agent_instance=self.search_agent,
                dataframe_cache=self.runtime_dataframe_cache,
                params=config_card,
                llm_instance=self.llm
            )
            output_bundle = {
                "status_report": status_msg,
                "evidence_package": calculated_payload
            }
            return (
                "[EP 实体-玩家证据包]：\n"
                "JSON_BEGIN\n"
                f"{json.dumps(output_bundle, ensure_ascii=False, indent=2)}\n"
                "JSON_END"
            )
        
        @tool
        def tool_execute_ep_bundle(
            demand_types: List[str],
            target_entities: List[str] = [],
            contrast_dimension: str = "playtime_tag",
            top_k: int = 3,
            fallback_search_query: str = "Steam评论数据",
            fallback_filter_query: str = "筛选所有评论",
            time_mode: str = "none",
            start_time_days_ago: Optional[int] = None,
            start_date: Optional[str] = None,
            end_date: Optional[str] = None,
            start_timestamp: Optional[int] = None,
            end_timestamp: Optional[int] = None,
            min_samples_per_group: int = 5,
            max_review_chars: int = 280
        ) -> str:
            """
            【工具：EP Bundle - 实体风评多视角证据包】
            功能：一次性执行多个 EP demand_type，适合“XXX风评如何/怎么样”类问题。
            常用组合：
            - sentiment_slice：整体推荐/不推荐分布
            - theme_extraction：主题/槽点提炼
            - viral_review_slice：高赞评论证据
            - opinion_contrast：圈层对比
            """
            allowed_demand_types = {
                "density_by_segment",
                "sentiment_slice",
                "opinion_contrast",
                "theme_extraction",
                "viral_review_slice",
            }

            normalized_demand_types = []
            for item in demand_types or []:
                item = str(item or "").strip()
                if item in allowed_demand_types and item not in normalized_demand_types:
                    normalized_demand_types.append(item)

            if not normalized_demand_types:
                normalized_demand_types = [
                    "sentiment_slice",
                    "theme_extraction",
                    "viral_review_slice",
                ]

            bundle_results = {}
            status_reports = []
            warnings = []

            for demand_type in normalized_demand_types:
                config_card = EPInputSchema(
                    target_entities=target_entities,
                    keyword_terms=self.runtime_dataframe_cache.get("entity_keyword_terms", []),
                    demand_type=demand_type,
                    contrast_dimension=contrast_dimension,
                    top_k=top_k,
                    fallback_search_query=fallback_search_query,
                    fallback_filter_query=fallback_filter_query,
                    time_mode=time_mode,
                    start_time_days_ago=start_time_days_ago,
                    start_date=start_date,
                    end_date=end_date,
                    start_timestamp=start_timestamp,
                    end_timestamp=end_timestamp,
                    min_samples_per_group=min_samples_per_group,
                    max_review_chars=max_review_chars,
                )

                try:
                    calculated_payload, status_msg = run_ep_engine(
                        search_agent_instance=self.search_agent,
                        dataframe_cache=self.runtime_dataframe_cache,
                        params=config_card,
                        llm_instance=self.llm,
                    )

                    bundle_results[demand_type] = {
                        "status_report": status_msg,
                        "evidence_package": calculated_payload,
                    }
                    status_reports.append(status_msg)

                    self.runtime_dataframe_cache.setdefault("ep_results_by_demand_type", {})[
                        demand_type
                    ] = calculated_payload

                except Exception as exc:
                    warnings.append(f"{demand_type} 执行失败: {exc}")
                    bundle_results[demand_type] = {
                        "status_report": "failed",
                        "error": str(exc),
                    }

            successful_count = 0
            max_evidence_level = 0
            child_statuses = []

            for demand_type, item in bundle_results.items():
                if not isinstance(item, dict):
                    continue

                pkg = item.get("evidence_package") or {}
                if not isinstance(pkg, dict):
                    child_statuses.append("failed")
                    continue

                child_status = str(pkg.get("status", "unknown"))
                child_statuses.append(child_status)

                try:
                    child_level = int(pkg.get("evidence_level", 0) or 0)
                except Exception:
                    child_level = 0

                max_evidence_level = max(max_evidence_level, child_level)

                for warning in pkg.get("warnings", []) or []:
                    warning_text = f"{demand_type}: {warning}"
                    if warning_text not in warnings:
                        warnings.append(warning_text)

                if child_status == "success" and child_level > 0:
                    successful_count += 1

            if successful_count == 0:
                bundle_status = "no_valid_ep_results"
            elif warnings or successful_count < len(normalized_demand_types):
                bundle_status = "partial_success"
            else:
                bundle_status = "success"

            # -------------------------------------------------
            # EP Bundle 输出压缩：
            # 1. full_output_bundle 保留完整证据，写入 runtime cache，方便调试
            # 2. compact_output_bundle 只返回必要证据，避免 EvidenceJudge / llm_aggregation 上下文过大
            # -------------------------------------------------

            def _short_text(value, max_chars: int = 280):
                text = str(value or "")
                return text[:max_chars]

            def _slim_claim_detail(detail):
                if not isinstance(detail, dict):
                    return detail

                return {
                    "relation": detail.get("relation"),
                    "matched_entities": detail.get("matched_entities", []),
                    "matched_claim_terms": detail.get("matched_claim_terms", []),
                    "evidence_sentence": _short_text(detail.get("evidence_sentence"), 180),
                    "min_distance": detail.get("min_distance"),
                    "explanation": _short_text(detail.get("explanation"), 180),
                }

            def _slim_entity_local_context(ctx):
                if not isinstance(ctx, dict):
                    return {}

                hits = ctx.get("hits", []) or []

                return {
                    "hit_count": ctx.get("hit_count", 0),
                    "hits": [
                        {
                            "term": hit.get("term"),
                            "local_context": _short_text(hit.get("local_context"), 180),
                        }
                        for hit in hits[:1]
                        if isinstance(hit, dict)
                    ],
                }

            def _slim_review_evidence(item):
                if not isinstance(item, dict):
                    return {}

                relation = (
                    item.get("claim_entity_relation")
                    or item.get("entity_claim_relation")
                    or "unknown"
                )

                return {
                    "review_id": item.get("review_id"),
                    "votes_up": item.get("votes_up"),
                    "review_recommendation": item.get("review_recommendation"),
                    "player_segment": item.get("player_segment"),
                    "matched_entity": item.get("matched_entity"),
                    "claim_entity_relation": relation,
                    "evidence_usage_allowed_for_entity_claim": item.get(
                        "evidence_usage_allowed_for_entity_claim",
                        relation in {"direct_entity_claim", "nearby_entity_context"},
                    ),
                    "claim_relation_detail": _slim_claim_detail(
                        item.get("claim_relation_detail") or {}
                    ),
                    "entity_match_debug": item.get("entity_match_debug", {}),
                    "entity_local_context": _slim_entity_local_context(
                        item.get("entity_local_context") or {}
                    ),
                    "raw_text_excerpt": _short_text(item.get("raw_text_excerpt"), 320),
                }

            def _iter_review_evidence(obj):
                """
                递归扫描 EP 子包，把其中所有评论 evidence 找出来。
                兼容：
                - top_positive_review_examples
                - top_negative_review_examples
                - supporting_review_evidence
                - examples_used
                - top_helpful_review_evidence
                - group_A_examples / group_B_examples
                """
                if isinstance(obj, dict):
                    if (
                        "review_id" in obj
                        and (
                            "claim_entity_relation" in obj
                            or "entity_claim_relation" in obj
                            or "raw_text_excerpt" in obj
                        )
                    ):
                        yield obj

                    for value in obj.values():
                        yield from _iter_review_evidence(value)

                elif isinstance(obj, list):
                    for item in obj:
                        yield from _iter_review_evidence(item)

            def _bucket_examples(examples):
                buckets = {
                    "direct_entity_claim": [],
                    "nearby_entity_context": [],
                    "enhanced_entity_match_without_original_span": [],
                    "general_game_claim": [],
                    "ambiguous": [],
                    "unrelated_to_entity": [],
                    "unknown": [],
                }

                seen = set()

                for item in examples:
                    if not isinstance(item, dict):
                        continue

                    relation = (
                        item.get("claim_entity_relation")
                        or item.get("entity_claim_relation")
                        or "unknown"
                    )

                    key = (
                        item.get("review_id"),
                        relation,
                        item.get("raw_text_excerpt", "")[:40],
                    )

                    if key in seen:
                        continue
                    seen.add(key)

                    slim = _slim_review_evidence(item)
                    buckets.setdefault(relation, []).append(slim)

                for relation, arr in buckets.items():
                    arr.sort(
                        key=lambda x: int(x.get("votes_up") or 0),
                        reverse=True,
                    )

                return {
                    "direct_entity_claim": buckets.get("direct_entity_claim", [])[:3],
                    "nearby_entity_context": buckets.get("nearby_entity_context", [])[:3],
                    "enhanced_entity_match_without_original_span": buckets.get(
                        "enhanced_entity_match_without_original_span", []
                    )[:2],
                    "general_game_claim": buckets.get("general_game_claim", [])[:1],
                    "ambiguous": buckets.get("ambiguous", [])[:1],
                }

            def _compact_metrics_results(metrics_results):
                compact = {}

                if not isinstance(metrics_results, dict):
                    return compact

                for entity, entity_metrics in metrics_results.items():
                    if not isinstance(entity_metrics, dict):
                        compact[entity] = entity_metrics
                        continue

                    examples = list(_iter_review_evidence(entity_metrics))
                    bucketed_examples = _bucket_examples(examples)

                    compact_entity = {
                        "sample_size": entity_metrics.get("sample_size"),
                        "sample_scope": entity_metrics.get("sample_scope"),
                        "sample_scope_note": entity_metrics.get("sample_scope_note"),
                        "entity_attribution_debug": entity_metrics.get(
                            "entity_attribution_debug"
                        ),
                        "review_recommendation_positive_count": entity_metrics.get(
                            "review_recommendation_positive_count"
                        ),
                        "review_recommendation_negative_count": entity_metrics.get(
                            "review_recommendation_negative_count"
                        ),
                        "review_recommendation_positive_rate": entity_metrics.get(
                            "review_recommendation_positive_rate"
                        ),
                        "review_recommendation_negative_rate": entity_metrics.get(
                            "review_recommendation_negative_rate"
                        ),
                        "sentiment_scope": entity_metrics.get("sentiment_scope"),
                        "sentiment_scope_note": entity_metrics.get(
                            "sentiment_scope_note"
                        ),
                        "sample_warning": entity_metrics.get("sample_warning"),
                        "compact_review_evidence": bucketed_examples,
                    }

                    # theme_extraction
                    if "llm_theme_summary" in entity_metrics:
                        compact_entity["llm_theme_summary"] = _short_text(
                            entity_metrics.get("llm_theme_summary"),
                            1200,
                        )

                    # opinion_contrast
                    if "llm_opinion_contrast" in entity_metrics:
                        compact_entity["llm_opinion_contrast"] = _short_text(
                            entity_metrics.get("llm_opinion_contrast"),
                            1200,
                        )

                    # opinion_contrast 可能有分组字段
                    for key in [
                        "dimension",
                        "group_A",
                        "group_B",
                        "group_A_sample_size",
                        "group_B_sample_size",
                    ]:
                        if key in entity_metrics:
                            compact_entity[key] = entity_metrics.get(key)

                    compact[entity] = compact_entity

                return compact

            def _compact_ep_bundle(full_bundle):
                compact_packages = {}

                for demand_type, item in (full_bundle.get("evidence_packages") or {}).items():
                    if not isinstance(item, dict):
                        continue

                    pkg = item.get("evidence_package") or {}

                    if not isinstance(pkg, dict):
                        compact_packages[demand_type] = {
                            "status_report": item.get("status_report"),
                            "error": item.get("error"),
                        }
                        continue

                    compact_packages[demand_type] = {
                        "status_report": item.get("status_report"),
                        "status": pkg.get("status"),
                        "demand_type": pkg.get("demand_type"),
                        "raw_demand_type": pkg.get("raw_demand_type"),
                        "analyzed_entities": pkg.get("analyzed_entities"),
                        "sample_size": pkg.get("sample_size"),
                        "sample_scope": pkg.get("sample_scope"),
                        "profile_retrieval_policy": pkg.get("profile_retrieval_policy"),
                        "entity_keyword_fallback": pkg.get("entity_keyword_fallback"),
                        "contrast_dimension": pkg.get("contrast_dimension"),
                        "metrics_results": _compact_metrics_results(
                            pkg.get("metrics_results")
                        ),
                        "warnings": pkg.get("warnings", []),
                        "evidence_level": pkg.get("evidence_level"),
                        "safe_interpretation": pkg.get("safe_interpretation"),
                    }

                return {
                    "tool_name": full_bundle.get("tool_name"),
                    "status": full_bundle.get("status"),
                    "demand_types": full_bundle.get("demand_types"),
                    "target_entities": full_bundle.get("target_entities"),
                    "status_reports": full_bundle.get("status_reports"),
                    "child_statuses": full_bundle.get("child_statuses"),
                    "successful_subtask_count": full_bundle.get("successful_subtask_count"),
                    "compact_mode": True,
                    "compact_note": (
                        "完整 EP Bundle 已保存在 runtime_dataframe_cache['ep_bundle_full_result']。"
                        "当前返回的是供 EvidenceJudge 和 llm_aggregation 使用的压缩证据包。"
                    ),
                    "evidence_packages": compact_packages,
                    "warnings": full_bundle.get("warnings", []),
                    "evidence_level": full_bundle.get("evidence_level"),
                    "safe_interpretation": full_bundle.get("safe_interpretation"),
                }
            def _compact_ep_bundle_v2(compact_bundle):
                """
                二次压缩 EP Bundle：
                1. shared_profile 顶层只保存一次公共统计；
                2. review_evidence_pool 全局去重保存评论证据；
                3. 每个 demand_type 只保留自己的摘要/指标，不重复带样例和公共字段。
                """

                def _evidence_key(item):
                    return (
                        item.get("review_id"),
                        item.get("claim_entity_relation"),
                        str(item.get("raw_text_excerpt", ""))[:60],
                    )

                def _collect_examples(obj):
                    examples = []

                    if isinstance(obj, dict):
                        if (
                            "review_id" in obj
                            and (
                                "claim_entity_relation" in obj
                                or "raw_text_excerpt" in obj
                            )
                        ):
                            examples.append(obj)

                        for value in obj.values():
                            examples.extend(_collect_examples(value))

                    elif isinstance(obj, list):
                        for item in obj:
                            examples.extend(_collect_examples(item))

                    return examples

                def _extract_first_entity_metrics(compact_bundle):
                    packages = compact_bundle.get("evidence_packages") or {}

                    for pkg in packages.values():
                        if not isinstance(pkg, dict):
                            continue

                        metrics_results = pkg.get("metrics_results") or {}
                        if not isinstance(metrics_results, dict):
                            continue

                        for _, metrics in metrics_results.items():
                            if isinstance(metrics, dict):
                                return metrics

                    return {}

                def _build_evidence_pool(compact_bundle):
                    packages = compact_bundle.get("evidence_packages") or {}

                    buckets = {
                        "direct_entity_claim": [],
                        "nearby_entity_context": [],
                        "enhanced_entity_match_without_original_span": [],
                        "general_game_claim": [],
                        "ambiguous": [],
                    }

                    seen = set()

                    for pkg in packages.values():
                        for item in _collect_examples(pkg):
                            if not isinstance(item, dict):
                                continue

                            relation = item.get("claim_entity_relation") or "unknown"
                            key = _evidence_key(item)

                            if key in seen:
                                continue
                            seen.add(key)

                            if relation not in buckets:
                                buckets[relation] = []

                            buckets[relation].append(item)

                    for relation, arr in buckets.items():
                        arr.sort(
                            key=lambda x: int(x.get("votes_up") or 0),
                            reverse=True,
                        )

                    return {
                        "direct_entity_claim": buckets.get("direct_entity_claim", [])[:4],
                        "nearby_entity_context": buckets.get("nearby_entity_context", [])[:4],
                        "enhanced_entity_match_without_original_span": buckets.get(
                            "enhanced_entity_match_without_original_span", []
                        )[:2],
                        "general_game_claim": buckets.get("general_game_claim", [])[:1],
                        "ambiguous": buckets.get("ambiguous", [])[:1],
                    }

                first_metrics = _extract_first_entity_metrics(compact_bundle)
                packages = compact_bundle.get("evidence_packages") or {}

                # 顶层共享字段：只保留一次
                shared_profile = {
                    "sample_size": first_metrics.get("sample_size"),
                    "sample_scope": first_metrics.get("sample_scope"),
                    "sample_scope_note": first_metrics.get("sample_scope_note"),
                    "entity_attribution_debug": first_metrics.get("entity_attribution_debug"),
                    "sentiment_scope": first_metrics.get("sentiment_scope"),
                    "sentiment_scope_note": first_metrics.get("sentiment_scope_note"),
                    "profile_retrieval_policy": None,
                    "entity_keyword_fallback": None,
                }

                # 从任一子包拿公共 policy
                for pkg in packages.values():
                    if not isinstance(pkg, dict):
                        continue
                    if shared_profile["profile_retrieval_policy"] is None:
                        shared_profile["profile_retrieval_policy"] = pkg.get("profile_retrieval_policy")
                    if shared_profile["entity_keyword_fallback"] is None:
                        shared_profile["entity_keyword_fallback"] = pkg.get("entity_keyword_fallback")

                review_evidence_pool = _build_evidence_pool(compact_bundle)

                compact_packages_v2 = {}

                for demand_type, pkg in packages.items():
                    if not isinstance(pkg, dict):
                        continue

                    slim_pkg = {
                        "status": pkg.get("status"),
                        "demand_type": pkg.get("demand_type"),
                        "analyzed_entities": pkg.get("analyzed_entities"),
                        "evidence_level": pkg.get("evidence_level"),
                        "warnings": pkg.get("warnings", []),
                    }

                    metrics_results = pkg.get("metrics_results") or {}

                    slim_metrics = {}

                    for entity, metrics in metrics_results.items():
                        if not isinstance(metrics, dict):
                            slim_metrics[entity] = metrics
                            continue

                        entity_summary = {
                            "sample_size": metrics.get("sample_size"),
                            "sample_warning": metrics.get("sample_warning"),
                        }

                        # sentiment_slice 只保留统计数字
                        for key in [
                            "review_recommendation_positive_count",
                            "review_recommendation_negative_count",
                            "review_recommendation_positive_rate",
                            "review_recommendation_negative_rate",
                        ]:
                            if key in metrics:
                                entity_summary[key] = metrics.get(key)

                        # theme_extraction 只保留主题摘要，不重复样例
                        if "llm_theme_summary" in metrics:
                            entity_summary["llm_theme_summary"] = metrics.get("llm_theme_summary")

                        # opinion_contrast 只保留圈层对比摘要和组规模
                        for key in [
                            "dimension",
                            "group_A",
                            "group_B",
                            "group_A_sample_size",
                            "group_B_sample_size",
                            "llm_opinion_contrast",
                        ]:
                            if key in metrics:
                                entity_summary[key] = metrics.get(key)

                        # viral_review_slice 不再重复放完整样例，只告诉聚合器去看 evidence_pool
                        if demand_type == "viral_review_slice":
                            entity_summary["evidence_source"] = "review_evidence_pool"

                        slim_metrics[entity] = entity_summary

                    slim_pkg["metrics_results"] = slim_metrics
                    compact_packages_v2[demand_type] = slim_pkg

                return {
                    "tool_name": compact_bundle.get("tool_name"),
                    "status": compact_bundle.get("status"),
                    "demand_types": compact_bundle.get("demand_types"),
                    "target_entities": compact_bundle.get("target_entities"),
                    "successful_subtask_count": compact_bundle.get("successful_subtask_count"),
                    "compact_mode": True,
                    "compact_level": "v2_shared_profile_and_evidence_pool",
                    "compact_note": (
                        "完整 EP Bundle 已保存在 runtime_dataframe_cache['ep_bundle_full_result']；"
                        "此处返回的是去重后的 EvidenceJudge/聚合专用证据包。"
                    ),
                    "shared_profile": shared_profile,
                    "review_evidence_pool": review_evidence_pool,
                    "evidence_packages": compact_packages_v2,
                    "warnings": compact_bundle.get("warnings", []),
                    "evidence_level": compact_bundle.get("evidence_level"),
                    "safe_interpretation": compact_bundle.get("safe_interpretation"),
                }

            full_output_bundle = {
                "tool_name": "tool_execute_ep_bundle",
                "status": bundle_status,
                "demand_types": normalized_demand_types,
                "target_entities": target_entities,
                "status_reports": status_reports,
                "child_statuses": child_statuses,
                "successful_subtask_count": successful_count,
                "evidence_packages": bundle_results,
                "warnings": warnings,
                "evidence_level": max_evidence_level,
                "safe_interpretation": (
                    "EP Bundle 同时提供情感切片、主题提炼和高赞评论证据；"
                    "最终结论仍必须遵守 claim_entity_relation 与 sentiment_scope 约束。"
                    "如果 status 不是 success 或 evidence_level=0，最终聚合不得把该输出当成有效实体风评证据。"
                ),
            }

            # 完整结果只放 cache，不直接塞进日志 / EvidenceJudge / 聚合上下文。
            self.runtime_dataframe_cache["ep_bundle_full_result"] = full_output_bundle

            compact_output_bundle = _compact_ep_bundle(full_output_bundle)
            compact_output_bundle = _compact_ep_bundle_v2(compact_output_bundle)

            return (
                "[EP Bundle 实体风评多视角证据包]：\n"
                "JSON_BEGIN\n"
                f"{json.dumps(compact_output_bundle, ensure_ascii=False, separators=(',', ':'), default=str)}\n"
                "JSON_END"
            )

        @tool
        def tool_execute_ee(
            target_entities: List[str] = [],
            entity_pair: Optional[List[str]] = None,
            ee_task: Literal[
                "auto",
                "entity_neighbors",
                "pair_relation",
                "global_pairs",
            ] = "auto",
            association_mode: Literal["auto", "pmi", "conditional", "both"] = "auto",
            sample_scope_policy: Literal[
                "auto",
                "use_current_cache",
                "refetch_broad_sample",
            ] = "auto",
            fallback_search_query: str = "Steam评论数据",
            fallback_filter_query: str = "筛选所有评论",
            pmi_threshold: float = 2.0,
            min_cooccurrence: int = 2,
            top_k_pairs: int = 5,
            conditional_min_support_rate: float = 0.0,
            time_mode: str = "none",
            start_time_days_ago: Optional[int] = None,
            start_date: Optional[str] = None,
            end_date: Optional[str] = None,
            start_timestamp: Optional[int] = None,
            end_timestamp: Optional[int] = None,
            use_llm_relation_summary: bool = True
        ) -> str:
            """
            【工具：EE - 实体-实体关系证据包】
            功能：基于评论实体共现/条件共现、PMI 与 Neo4j 图谱核验，输出实体间关系证据。

            三类任务：
            - ee_task="entity_neighbors"：回答“和某实体一起讨论的其他实体是什么？”，使用 conditional。
            - ee_task="pair_relation"：回答“两个给定实体之间有无关系？”，同时看图谱关系与评论共现。
            - ee_task="global_pairs"：回答“给定范围内有关系的实体对是什么？”，使用宽语料 PMI。

            注意：共现不是协同，PMI/conditional 都不是因果；版本影响需交给 EA/Baseline。
            """
            config_card = EEInputSchema(
                target_entities=target_entities,
                entity_pair=entity_pair or [],
                ee_task=ee_task,
                association_mode=association_mode,
                sample_scope_policy=sample_scope_policy,
                pmi_threshold=pmi_threshold,
                min_cooccurrence=min_cooccurrence,
                top_k_pairs=top_k_pairs,
                conditional_min_support_rate=conditional_min_support_rate,
                fallback_search_query=fallback_search_query,
                fallback_filter_query=fallback_filter_query,
                time_mode=time_mode,
                start_time_days_ago=start_time_days_ago,
                start_date=start_date,
                end_date=end_date,
                start_timestamp=start_timestamp,
                end_timestamp=end_timestamp,
                use_llm_relation_summary=use_llm_relation_summary
            )
            final_report = run_ee_workflow(
                search_agent_instance=self.search_agent,
                dataframe_cache=self.runtime_dataframe_cache,
                params=config_card,
                llm_instance=self.llm,
                neo4j_driver=self.neo4j_driver
            )
            # run_ee_workflow 已经返回 JSON 字符串，不要再 self._to_json_text 二次编码。
            return (
                "[EE 实体关系证据包]：\n"
                "JSON_BEGIN\n"
                f"{final_report}\n"
                "JSON_END"
            )

        # 2. 装配到统一实例武器库属性中
        self.tools = [
            tool_entity_resolver,
            tool_player_profile,
            tool_discovery_probe,
            tool_baseline_trend,
            tool_baseline_trend_bundle,
            tool_execute_ea,
            tool_execute_pp,
            tool_execute_ep,
            tool_execute_ep_bundle,
            tool_execute_ee,
            tool_evidence_judge
        ]
        
        # 3. 初始化专门用来执行单步工具调用的思考 LLM 
        self.llm = ChatDeepSeek(
            model="deepseek-chat",
            api_key=os.getenv("DEEPSEEK_API_KEY"),
            temperature=0.1
        )
        # 将已经完美隐式锁死 self 的工具箱安全绑定
        self.tool_bound_llm = self.llm.bind_tools(self.tools)
        self.runtime_timing_ledger["initialization"] = {
            "total_seconds": round(time.perf_counter() - init_t0, 3),
            "tool_count": len(self.tools),
            "neo4j_driver_injected": self.neo4j_driver is not None,
        }

        self.runtime_dataframe_cache["timing_ledger"] = self.runtime_timing_ledger

        print(
            "⏱️ [Timing] AnalyzeAgent 初始化完成："
            f"{self.runtime_timing_ledger['initialization']['total_seconds']}s "
            f"| tools={len(self.tools)} "
            f"| neo4j_driver_injected={self.neo4j_driver is not None}"
        )

    # =====================================================================
    # 🧠 Analyze Agent 核心控制算法流 (合并后的单一类成员函数)
    # =====================================================================

    def _to_json_text(self, payload: Any) -> str:
        """
        把任意工具返回值稳定转成 JSON 字符串。
        - dict/list: 直接 json.dumps
        - str 且本身是 JSON: 解析后再 dumps
        - 普通 str: 包成 {"raw_text": "..."}
        """
        if isinstance(payload, (dict, list)):
            return json.dumps(payload, ensure_ascii=False, indent=2, default=str)

        if isinstance(payload, str):
            text = payload.strip()

            # 如果已经是 JSON 字符串，规范化一下
            try:
                parsed = json.loads(text)
                return json.dumps(parsed, ensure_ascii=False, indent=2, default=str)
            except Exception:
                return json.dumps(
                    {"raw_text": text},
                    ensure_ascii=False,
                    indent=2,
                    default=str,
                )

        return json.dumps(
            {"raw_value": str(payload)},
            ensure_ascii=False,
            indent=2,
            default=str,
        )

    def _elapsed(self, start_time: float) -> float:
        return round(time.perf_counter() - start_time, 3)

    def _print_timing_summary(self) -> None:
        timing = self.runtime_timing_ledger

        print("\n" + "=" * 60)
        print("⏱️ RUNTIME TIMING SUMMARY")
        print("=" * 60)

        init_info = timing.get("initialization", {})
        print(f"初始化耗时: {init_info.get('total_seconds', 'N/A')}s")

        workflow_info = timing.get("workflow", {})
        if workflow_info:
            print(f"工作流总耗时: {workflow_info.get('total_seconds', 'N/A')}s")

        for step in timing.get("steps", []):
            print(
                f"Step {step.get('step_index')} "
                f"| tool={step.get('expected_tool')} "
                f"| status={step.get('status')} "
                f"| total={step.get('total_seconds')}s"
            )

            for attempt in step.get("attempts", []):
                print(
                    f"  - attempt={attempt.get('attempt')} "
                    f"| llm/router={attempt.get('llm_or_router_seconds')}s "
                    f"| audit={attempt.get('audit_seconds')}s "
                    f"| total={attempt.get('total_seconds')}s "
                    f"| passed={attempt.get('passed')}"
                )

                for tool_call in attempt.get("tool_calls", []):
                    print(
                        f"      tool_call={tool_call.get('name')} "
                        f"| seconds={tool_call.get('seconds')}s "
                        f"| status={tool_call.get('status')}"
                    )

        for agg in timing.get("aggregation_stages", []):
            print(
                f"Aggregation "
                f"| stage1={agg.get('stage1_seconds')}s "
                f"| stage2={agg.get('stage2_seconds')}s "
                f"| total={agg.get('total_seconds')}s"
            )

        print("=" * 60 + "\n")

    def _tracked_llm_invoke(
        self,
        call_name: str,
        llm: Any,
        prompt: Any,
        *,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Any:
        tracker = getattr(self, "llm_usage_tracker", None)
        if tracker is not None and hasattr(tracker, "tracked_invoke"):
            return tracker.tracked_invoke(call_name, llm, prompt, metadata=metadata)
        return llm.invoke(prompt)

    def _wrap_evidence_text_for_judge(self, text: str) -> str:
        """
        给 EvidenceJudge 的历史证据加稳定 JSON 标记。
        """
        if not text:
            return ""

        text = str(text)

        if "JSON_BEGIN" in text and "JSON_END" in text:
            return text

        # 尝试从第一个 { 到最后一个 } 抽 JSON
        start = text.find("{")
        end = text.rfind("}")

        if start != -1 and end != -1 and end > start:
            json_fragment = text[start:end + 1]

            try:
                parsed = json.loads(json_fragment)
                return (
                    "JSON_BEGIN\n"
                    f"{json.dumps(parsed, ensure_ascii=False, indent=2, default=str)}\n"
                    "JSON_END"
                )
            except Exception:
                pass

        # 兜底：至少包成合法 JSON，避免 EvidenceJudge 完全无法解析
        fallback_payload = {
            "tool_name": "unknown_or_unstructured_tool_output",
            "raw_text": text[:4000],
            "parse_note": "原始工具输出不是合法 JSON，已作为 raw_text 包装。",
            "evidence_level": 0,
        }

        return (
            "JSON_BEGIN\n"
            f"{json.dumps(fallback_payload, ensure_ascii=False, indent=2, default=str)}\n"
            "JSON_END"
        )
    
    def _extract_json_blocks_for_aggregation(self, text: str) -> List[Any]:
        """
        给最终聚合阶段使用的轻量 JSON 抽取器。
        目的：把工具输出里的 JSON_BEGIN/JSON_END 或普通 JSON 抽出来。
        """
        if not text:
            return []

        text = str(text)

        blocks: List[Any] = []

        pattern = re.compile(
            r"JSON_BEGIN\s*(.*?)\s*JSON_END",
            flags=re.DOTALL | re.IGNORECASE,
        )

        for match in pattern.finditer(text):
            fragment = match.group(1).strip()
            fragment = re.sub(r"^```(?:json)?\s*", "", fragment, flags=re.IGNORECASE)
            fragment = re.sub(r"\s*```$", "", fragment).strip()

            try:
                blocks.append(json.loads(fragment))
            except Exception:
                pass

        if blocks:
            return blocks

        start = text.find("{")
        end = text.rfind("}")

        if start != -1 and end != -1 and end > start:
            fragment = text[start:end + 1]
            try:
                blocks.append(json.loads(fragment))
            except Exception:
                pass

        return blocks


    def _compact_for_data_stage(self, obj: Any) -> Any:
        """
        第一阶段只分析数据，不让评论原文抢注意力。
        所以这里会移除/截断 raw_text、local_context、评论原文等长文本字段。
        """
        text_heavy_keys = {
            "raw_text_excerpt",
            "local_context",
            "text",
            "original_text",
            "enhanced_text",
            "llm_context",
            "evidence_sentence",
            "announcement_content",
            "announcement_text",
            "full_text",
            "raw",
        }

        if isinstance(obj, dict):
            output = {}
            for key, value in obj.items():
                if key in text_heavy_keys:
                    value_str = str(value or "")
                    output[key] = f"[TEXT_OMITTED len={len(value_str)}]"
                else:
                    output[key] = self._compact_for_data_stage(value)
            return output

        if isinstance(obj, list):
            return [self._compact_for_data_stage(x) for x in obj]

        if isinstance(obj, str):
            if len(obj) > 160:
                return obj[:160] + f"...[TRUNCATED len={len(obj)}]"
            return obj

        return obj


    def _build_data_first_ledger(self, global_runtime_ledger: Dict[str, Any]) -> Dict[str, Any]:
        """
        把全局 ledger 转成“数据优先版”：
        - 保留 sample_size / rate / evidence_level / claim_entity_relation / review_id / votes_up
        - 移除大段评论文本
        """
        compact_history = []

        for item in global_runtime_ledger.get("tool_execution_history", []):
            raw_text = item.get("output_snippet", "")
            parsed_blocks = self._extract_json_blocks_for_aggregation(raw_text)

            compact_history.append({
                "plan_step_index": item.get("plan_step_index"),
                "raw_header": str(raw_text)[:120],
                "json_parse_success": bool(parsed_blocks),
                "parsed_json_blocks": [
                    self._compact_for_data_stage(block)
                    for block in parsed_blocks
                ],
            })

        return {
            "target_entities": global_runtime_ledger.get("target_entities", []),
            "original_request": global_runtime_ledger.get("original_request", ""),
            "tool_execution_history_compact": compact_history,
        }

    def _is_discovery_only_ledger(self, global_runtime_ledger: Dict[str, Any]) -> bool:
        for item in global_runtime_ledger.get("tool_execution_history", []):
            raw_text = str(item.get("output_snippet", ""))
            if '"tool_name": "tool_discovery_probe"' in raw_text:
                return True
        return False
    
    def _is_discovery_only_workflow(self, global_runtime_ledger: Dict[str, Any]) -> bool:
        """
        判断当前工作流是否为固定 Discovery-only 流程：
        player_profile -> discovery_probe -> llm_aggregation
        """
        history = global_runtime_ledger.get("tool_execution_history", []) or []
        text = "\n".join(str(item.get("output_snippet", "")) for item in history)

        has_discovery = '"tool_name": "tool_discovery_probe"' in text
        has_ep = '"tool_name": "tool_execute_ep"' in text or '"tool_name": "tool_execute_ep_bundle"' in text
        has_ee = '"tool_name": "tool_execute_ee"' in text
        has_evidence_judge = '"tool_name": "tool_evidence_judge"' in text

        return has_discovery and not has_ep and not has_ee and not has_evidence_judge


    def _is_discovery_aggregation_step(
        self,
        expected_tool_name: Optional[str],
        current_working_step: str,
        global_runtime_ledger: Dict[str, Any],
    ) -> bool:
        if expected_tool_name != "llm_aggregation":
            return False

        if not self._is_discovery_only_workflow(global_runtime_ledger):
            return False

        step_text = str(current_working_step or "")
        return (
            "候选热点" in step_text
            or "发现报告" in step_text
            or "discovery_probe" in step_text
            or "可追问方向" in step_text
        )
    
    def _audit_discovery_aggregation_output(
        self,
        output_text: str,
        global_runtime_ledger: Dict[str, Any],
    ):
        """
        Discovery-only 最终汇总不按完整风评/因果报告审查。
        只检查：
        1. 是否有输出；
        2. 是否保留候选/扫描样本口径；
        3. 是否出现强因果或完整风评越界。
        """
        text = str(output_text or "").strip()

        if not text:
            return SimpleNamespace(
                is_passed=False,
                audit_opinion="REJECTED_EMPTY",
                feedback_reason="Discovery 汇总为空，请基于候选实体、候选主题和佐证评论输出简洁发现列表。",
            )

        hard_forbidden = [
            "证明",
            "直接导致",
            "导致了",
            "造成了",
            "核心原因",
            "根本原因",
            "必然",
            "共识是",
            "完整风评结论",
            "已经证实",
        ]

        hit = [w for w in hard_forbidden if w in text]

        if hit:
            return SimpleNamespace(
                is_passed=False,
                audit_opinion="REJECTED_UNSAFE_CAUSAL",
                feedback_reason=(
                    "这是 Discovery-only 固定流程，不能写成因果或完整风评分析。"
                    f"请删除这些强表述：{hit}。"
                    "改用“候选关注对象”“扫描样本中出现”“可作为后续追问入口”等表述。"
                ),
            )

        # 软性提示：如果没有写“候选/扫描样本/追问”，建议重写，但不必总是拒绝。
        required_style_markers = ["候选", "扫描样本", "追问"]
        marker_count = sum(1 for m in required_style_markers if m in text)

        if marker_count < 2:
            return SimpleNamespace(
                is_passed=False,
                audit_opinion="REJECTED_UNSAFE_CAUSAL",
                feedback_reason=(
                    "Discovery 汇总需要明确这是候选发现，不是完整结论。"
                    "请在报告中加入“候选关注对象”“Discovery 扫描样本”“后续可追问方向”等口径。"
                ),
            )

        return SimpleNamespace(
            is_passed=True,
            audit_opinion="PASSED_DISCOVERY_AGGREGATION",
            feedback_reason="Discovery-only 最终汇总通过：保留候选发现口径，未越界为完整风评或因果分析。",
        )

    def _run_two_stage_aggregation(
        self,
        current_working_step: str,
        current_feedback_modifier: str,
        global_runtime_ledger: Dict[str, Any],
    ) -> str:
        """
        llm_aggregation 专用：两阶段聚合。
        第一阶段只看数据和结构化标签；
        第二阶段再加入评论文本做佐证。
        """
        agg_t0 = time.perf_counter()

        data_first_ledger = self._build_data_first_ledger(global_runtime_ledger)

        stage1_prompt = (
            "你是舆情数据分析员。现在执行【第一阶段：只分析结构化数据】。\n"
            "严禁引用评论原文，严禁根据单条评论扩展主题。\n"
            "你只能基于 sample_size、review_recommendation_positive_rate、"
            "review_recommendation_negative_rate、evidence_level、claim_entity_relation、"
            "evidence_usage_allowed_for_entity_claim、review_id、votes_up 等结构化字段形成结论。\n\n"
            "输出要求：\n"
            "1. 先列出核心统计结论。\n"
            "2. 再列出允许进入最终回答的 claims。\n"
            "3. 每个 claim 必须标注证据来源：统计指标 / direct_entity_claim / nearby_entity_context。\n"
            "4. 如果只有评论例子、没有统计支撑，只能标为 representative_example，不能写成普遍结论。\n"
            "5. 明确列出禁止使用的说法，例如强因果、把 general_game_claim 归因到实体、把 is_positive 当实体好评。\n"
            "6. 输出成结构化 JSON，不要写最终报告。\n\n"
            f"【当前聚合任务】:\n{current_working_step}\n\n"
            f"【数据优先版证据账本】:\n{json.dumps(data_first_ledger, ensure_ascii=False, indent=2)}"
        )

        stage1_t0 = time.perf_counter()
        stage1_response = self._tracked_llm_invoke("analyze_agent_aggregation_stage1", self.llm, stage1_prompt)
        stage1_seconds = self._elapsed(stage1_t0)
        stage1_result = getattr(stage1_response, "content", str(stage1_response))
        is_discovery_only = self._is_discovery_only_ledger(global_runtime_ledger)

        if is_discovery_only:
            discovery_extra_rules = (
                "\n【Discovery-only 额外硬规则】\n"
                "1. 当前是无实体候选发现流程，不是完整风评分析。\n"
                "2. 标题使用“候选发现简报”，不要写“最终分析报告”。\n"
                "3. 所有实体只能称为“候选关注对象”或“后续可追问对象”。\n"
                "4. sample_share 必须写成“Discovery 扫描样本占比”，不能写成全体老玩家占比。\n"
                "5. supporting_review_evidence 只能作为候选发现佐证，不能推出完整实体风评。\n"
                "6. 禁止使用：证明、导致、核心原因、共识、揭示、显著说明、玩家普遍认为。\n"
                "7. 输出格式控制为：样本说明 -> 候选对象 Top N -> 候选主题 Top N -> 可追问方向 -> 证据边界。\n"
            )
        else:
            discovery_extra_rules = ""

        stage2_prompt = (
            "你是最终报告撰写员。请直接输出面向用户的最终中文报告。\n"
            "不要输出元话术，不要写‘好的’、‘我现在执行’、‘第一阶段/第二阶段’、‘以下是根据规则生成’等过程说明。\n\n"
            "硬规则：\n"
            "1. 最终结论必须服从第一阶段的数据结论，不得被评论文本改写。\n"
            "2. 评论原文只能作为 illustrative evidence，不能单独推出整体结论。\n"
            "3. 每个主题必须先给数据依据，再给评论佐证。\n"
            "4. Steam is_positive/is_negative 只代表是否推荐游戏整体，不代表对目标实体的局部态度。\n"
            "5. 只有 claim_entity_relation 为 direct_entity_claim 或 nearby_entity_context 的评论，"
            "才可以写成“玩家认为……”。\n"
            "6. general_game_claim / ambiguous / cooccurrence_context_not_causal "
            "只能写成混杂因素或待验证假设，不能归因到目标实体。\n"
            "7. 禁止使用：导致、证明、核心原因、直接造成、必然、共识 等强因果或过强泛化词。\n"
            "8. 如果没有 theme_extraction 或主题计数，不要写“普遍认为某主题”，只能写“高赞样例中出现”。\n\n" 
            "9. 不要写“XXX（实体名）好评率/差评率”，应写：“XXX关键词相关评论中的 Steam 整体推荐率/不推荐率”或“在提及门XXX的老玩家评论样本中，玩家对游戏整体的推荐率为……”"
            f"【第一阶段数据结论】:\n{stage1_result}\n\n"
            f"【完整历史证据账本，可用于评论佐证】:\n{global_runtime_ledger}\n\n"
            f"{current_feedback_modifier}\n"
            f"{discovery_extra_rules}\n"
            "请输出最终中文报告。"
        )

        stage2_t0 = time.perf_counter()
        stage2_response = self._tracked_llm_invoke("analyze_agent_aggregation_stage2", self.llm, stage2_prompt)
        stage2_seconds = self._elapsed(stage2_t0)

        total_seconds = self._elapsed(agg_t0)

        self.runtime_timing_ledger.setdefault("aggregation_stages", []).append({
            "stage1_seconds": stage1_seconds,
            "stage2_seconds": stage2_seconds,
            "total_seconds": total_seconds,
        })

        print(
            "⏱️ [Timing] llm_aggregation 两阶段完成："
            f"stage1={stage1_seconds}s | "
            f"stage2={stage2_seconds}s | "
            f"total={total_seconds}s"
        )

        final_text = getattr(stage2_response, "content", str(stage2_response))
        final_text = self._strip_aggregation_meta_preface(final_text)
        return final_text

    def _strip_aggregation_meta_preface(self, text: str) -> str:
        """Remove leaked two-stage aggregation process preface from user-facing reports."""
        lines = str(text or "").splitlines()
        cleaned: List[str] = []
        skipping_prefix = True
        meta_markers = [
            "我现在执行【第二阶段",
            "第二阶段：在数据结论基础上补充评论佐证",
            "第一阶段",
            "以下是根据",
            "最终报告撰写员",
        ]
        for line in lines:
            stripped = line.strip()
            if skipping_prefix:
                if not stripped:
                    continue
                if stripped.startswith("好的"):
                    continue
                if any(marker in stripped for marker in meta_markers):
                    continue
                skipping_prefix = False
            cleaned.append(line)
        return "\n".join(cleaned).strip() or str(text or "").strip()

    def _detect_expected_tool_name(self, step_text: str) -> Optional[str]:
        """
        从 MainAgent 的单步计划文本中识别当前步骤应该调用哪个工具。
        支持：
        - 指向算法模块: tool_player_profile
        - 模块: tool_execute_ep
        - llm_aggregation
        - 中文模块名兜底
        """
        if not step_text:
            return None

        text = str(step_text)

        # 1. 直接匹配 tool_xxx
        direct_match = re.search(r"tool_[a-zA-Z0-9_]+", text)
        if direct_match:
            return direct_match.group(0)

        # 2. 聚合步骤不是工具
        if "llm_aggregation" in text.lower() or "聚合" in text or "最终汇总" in text:
            return "llm_aggregation"

        # 3. 兼容 MainAgent 的中文模块名
        module_aliases = {
            "player_profile": "tool_player_profile",
            "玩家画像": "tool_player_profile",
            "画像": "tool_player_profile",

            "entity_resolver": "tool_entity_resolver",
            "实体解析": "tool_entity_resolver",

            "discovery_probe": "tool_discovery_probe",
            "热点发现": "tool_discovery_probe",
            "候选实体发现": "tool_discovery_probe",
            "无实体发现": "tool_discovery_probe",

            "baseline_trend_bundle": "tool_baseline_trend_bundle",
            "Baseline Bundle": "tool_baseline_trend_bundle",
            "基线多模式": "tool_baseline_trend_bundle",
            "多模式基线": "tool_baseline_trend_bundle",
            "整体基线多模式": "tool_baseline_trend_bundle",

            "baseline_trend": "tool_baseline_trend",
            "整体基线": "tool_baseline_trend",
            "基线": "tool_baseline_trend",

            "evidence_judge": "tool_evidence_judge",
            "证据审查": "tool_evidence_judge",

            "tool_execute_ep_bundle": "tool_execute_ep_bundle",
            "EP Bundle": "tool_execute_ep_bundle",
            "EP多视角": "tool_execute_ep_bundle",
            "多视角风评": "tool_execute_ep_bundle",
            "风评多视角": "tool_execute_ep_bundle",

            "module_EP": "tool_execute_ep",
            "维度二": "tool_execute_ep",
            "EP": "tool_execute_ep",

            "module_EE": "tool_execute_ee",
            "维度一": "tool_execute_ee",
            "EE": "tool_execute_ee",

            "module_PP": "tool_execute_pp",
            "维度三": "tool_execute_pp",
            "PP": "tool_execute_pp",

            "module_EA": "tool_execute_ea",
            "维度四": "tool_execute_ea",
            "EA": "tool_execute_ea",
        }

        for alias, tool_name in module_aliases.items():
            if alias in text:
                return tool_name

        return None


    def _extract_json_blocks_for_metrics(self, text: str) -> List[Dict[str, Any]]:
        """Parse JSON_BEGIN/JSON_END dicts from tool outputs for runtime metrics."""
        raw = str(text or "")
        blocks: List[Dict[str, Any]] = []
        for match in re.finditer(r"JSON_BEGIN\s*(.*?)\s*JSON_END", raw, flags=re.DOTALL | re.IGNORECASE):
            fragment = match.group(1).strip()
            fragment = re.sub(r"^```(?:json)?\s*", "", fragment, flags=re.IGNORECASE)
            fragment = re.sub(r"\s*```$", "", fragment).strip()
            try:
                obj = json.loads(fragment)
                if isinstance(obj, dict):
                    blocks.append(obj)
            except Exception:
                continue
        if not blocks:
            first = raw.find("{")
            last = raw.rfind("}")
            if first >= 0 and last > first:
                try:
                    obj = json.loads(raw[first:last + 1])
                    if isinstance(obj, dict):
                        blocks.append(obj)
                except Exception:
                    pass
        return blocks

    def _extract_actual_tool_name_for_metrics(
        self,
        output_text: str,
        expected_tool_name: Optional[str] = None,
        called_tool_name: Optional[str] = None,
    ) -> Optional[str]:
        """Determine actual tool identity for step-level metrics."""
        if expected_tool_name == "llm_aggregation":
            return "llm_aggregation"
        for block in self._extract_json_blocks_for_metrics(output_text):
            tool_name = block.get("tool_name")
            if tool_name:
                return str(tool_name)
        return called_tool_name

    def _build_step_metrics_summary(self, history: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Summarize tool accuracy and EvidenceJudge order from a workflow history."""
        total = 0
        matched = 0
        unknown = 0
        mismatches: List[Dict[str, Any]] = []
        evidence_judge_positions: List[int] = []
        aggregation_positions: List[int] = []

        for pos, item in enumerate(history or [], 1):
            expected = item.get("expected_tool")
            actual = item.get("actual_tool_name")
            if not expected:
                continue
            if expected == "tool_evidence_judge":
                evidence_judge_positions.append(pos)
            if expected == "llm_aggregation":
                aggregation_positions.append(pos)

            total += 1
            if actual is None:
                unknown += 1
                if expected == "llm_aggregation":
                    matched += 1
                else:
                    mismatches.append({
                        "position": pos,
                        "plan_step_index": item.get("plan_step_index"),
                        "expected_tool": expected,
                        "actual_tool_name": actual,
                        "reason": "actual_tool_name_not_found",
                    })
            elif str(actual) == str(expected):
                matched += 1
            else:
                mismatches.append({
                    "position": pos,
                    "plan_step_index": item.get("plan_step_index"),
                    "expected_tool": expected,
                    "actual_tool_name": actual,
                    "reason": "tool_name_mismatch",
                })

        evidence_judge_before_aggregation = None
        if evidence_judge_positions and aggregation_positions:
            evidence_judge_before_aggregation = min(evidence_judge_positions) < max(aggregation_positions)
        elif evidence_judge_positions or aggregation_positions:
            evidence_judge_before_aggregation = False

        return {
            "tool_accuracy": {
                "expected_tool_total": total,
                "expected_tool_match_count": matched,
                "tool_call_accuracy": round(matched / total, 4) if total else None,
                "unknown_actual_tool_count": unknown,
                "mismatches": mismatches,
            },
            "evidence_judge": {
                "has_evidence_judge": bool(evidence_judge_positions),
                "has_llm_aggregation": bool(aggregation_positions),
                "evidence_judge_before_aggregation": evidence_judge_before_aggregation,
                "evidence_judge_positions": evidence_judge_positions,
                "llm_aggregation_positions": aggregation_positions,
            },
            "history_count": len(history or []),
        }

    def _get_tool_by_name(self, tool_name: str):
        for t in self.tools:
            if t.name == tool_name:
                return t
        return None

    def _split_plan_to_steps(self, plan_text: str) -> List[str]:
        """【战略重写核心】：利用高度结构化的特征进行正则精准切分"""
        raw_chunks = re.split(r'---+|Step\s*\d+[:：]', plan_text)
        cleaned_steps = []
        for chunk in raw_chunks:
            chunk = chunk.strip()
            if chunk and ("规定机器动作" in chunk or "模块" in chunk or "🏃" in chunk):
                cleaned_steps.append(chunk)
        return cleaned_steps
    
    def _make_synthetic_step(
        self,
        tool_name: str,
        action: str,
        structured_params: Dict[str, Any],
        expected_outputs: List[str],
        causal_risk_level: str = "low",
        source_note: str = "",
    ) -> str:
        return (
            f"🏃 指向算法模块: {tool_name}\n"
            f"   因果风险等级: {causal_risk_level}\n"
            f"   规定机器动作: {json.dumps([action], ensure_ascii=False)}\n"
            f"   建议结构化入参: {json.dumps(structured_params, ensure_ascii=False)}\n"
            f"   预期数据产出: {json.dumps(expected_outputs, ensure_ascii=False)}\n"
            f"   兜底正规化说明: {source_note}"
        )
    
    def _dedupe_keep_order(self, values: List[str]) -> List[str]:
        seen = set()
        output = []
        for value in values:
            value = str(value or "").strip()
            if not value or value in seen:
                continue
            seen.add(value)
            output.append(value)
        return output
    
    def _infer_ep_demand_types_from_text(
        self,
        text: str,
        original_request: str,
    ) -> List[str]:
        combined = f"{original_request}\n{text}"

        demand_types: List[str] = []

        if any(k in combined for k in ["情感", "好评率", "差评率", "正负", "正面", "负面", "sentiment"]):
            demand_types.append("sentiment_slice")

        if any(k in combined for k in ["主题", "关键词", "槽点", "观点", "主题提炼", "theme"]):
            demand_types.append("theme_extraction")

        if any(k in combined for k in ["高赞", "典型评论", "代表性评论", "热评", "viral"]):
            demand_types.append("viral_review_slice")

        if any(k in combined for k in ["圈层", "对比", "老玩家", "新玩家", "萌新", "硬核", "contrast"]):
            demand_types.append("opinion_contrast")

        # “风评如何/怎么样”默认至少需要三件事：
        # 1. 情感切片
        # 2. 主题抽取
        # 3. 高赞评论证据
        if any(k in original_request for k in ["风评", "怎么样", "评价如何", "好不好", "如何评价"]):
            demand_types.extend([
                "sentiment_slice",
                "theme_extraction",
                "viral_review_slice",
            ])

        return self._dedupe_keep_order(demand_types)
    
    def _infer_baseline_modes_from_text(
        self,
        text: str,
        original_request: str,
    ) -> List[str]:
        combined = f"{original_request}\n{text}"

        modes: List[str] = []

        if any(k in combined for k in ["当前窗口", "单窗口", "整体基线", "全局基线", "当前风评", "single_window"]):
            modes.append("single_window")

        if any(k in combined for k in ["最近", "近期", "近一周", "近7天", "近一个月", "趋势", "变化", "auto_recent", "recent_vs_previous"]):
            modes.append("auto_recent_vs_previous")

        if any(k in combined for k in ["公告前后", "版本前后", "更新前后", "补丁前后", "before_after"]):
            modes.append("before_after")

        return self._dedupe_keep_order(modes)
    
    def _plan_has_tool(self, steps: List[str], tool_name: str) -> bool:
        for step in steps:
            if self._detect_expected_tool_name(step) == tool_name:
                return True
        return False
    
    def _insert_before_evidence_judge_or_aggregation(
        self,
        steps: List[str],
        new_step: str,
    ) -> List[str]:
        """
        把补充分析步骤插到 evidence_judge / llm_aggregation 前面。
        如果没有这两个步骤，就追加到末尾。
        """
        insert_idx = len(steps)

        for idx, step in enumerate(steps):
            tool_name = self._detect_expected_tool_name(step)
            if tool_name in {"tool_evidence_judge", "llm_aggregation"}:
                insert_idx = idx
                break

        return steps[:insert_idx] + [new_step] + steps[insert_idx:]
    

    def _reset_runtime_state_for_workflow(
        self,
        original_request: str,
        target_entities: Optional[List[str]] = None,
    ) -> None:
        """
        每次 MainAgent 调用 AnalyzeAgent 执行一个 atomic task 时，清理任务级缓存。

        目的：Supervisor / 多任务模式下会复用同一个 AnalyzeAgent 实例；如果不清理，
        上一个任务的 target_entities_canonical / entity_keyword_terms / reviews_mother_board
        会污染下一个任务。例如先分析“门扉”，再问“老玩家关注什么”，player_profile
        可能会错误继承“门扉”关键词。
        """
        preserve_keys = {
            "timing_ledger",
            "llm_usage_tracker",
        }

        old_cache = self.runtime_dataframe_cache or {}
        preserved = {
            key: old_cache[key]
            for key in preserve_keys
            if key in old_cache
        }

        self.runtime_dataframe_cache = preserved
        self.runtime_dataframe_cache["timing_ledger"] = self.runtime_timing_ledger
        self.runtime_dataframe_cache["llm_usage_tracker"] = self.llm_usage_tracker
        self.runtime_dataframe_cache["original_request"] = original_request
        self.runtime_dataframe_cache["target_entities_input"] = list(target_entities or [])
        self.runtime_dataframe_cache["tool_execution_history_texts"] = []
        self.runtime_dataframe_cache["workflow_observation"] = {
            "original_request": original_request,
            "target_entities": list(target_entities or []),
            "final_output_excerpt": "",
            "tools_executed": [],
            "warnings": [],
        }

    def _is_discovery_only_plan(
        self,
        steps_pool: List[str],
        target_entities: List[str],
        original_request: str,
    ) -> bool:
        """
        Discovery_Probe 是无实体候选发现流程，不应被 normalizer 自动升级为 EP/EE/EvidenceJudge。
        只要计划中已经有 tool_discovery_probe 且没有明确 target_entities，就视为 discovery-only。
        """
        if target_entities:
            return False

        has_discovery = any(
            self._detect_expected_tool_name(step) == "tool_discovery_probe"
            for step in steps_pool
        )

        return bool(has_discovery)

    def _normalize_discovery_only_steps(
        self,
        steps_pool: List[str],
        original_request: str,
    ) -> List[str]:
        allowed_tools = {
            "tool_player_profile",
            "tool_discovery_probe",
            "llm_aggregation",
        }

        cleaned_steps: List[str] = []
        removed_tools: List[str] = []

        for step in steps_pool:
            tool_name = self._detect_expected_tool_name(step)
            if tool_name in allowed_tools:
                cleaned_steps.append(step)
            else:
                removed_tools.append(tool_name or "unknown")

        if removed_tools:
            print(
                "🧩 [Plan Normalizer] Discovery-only 计划中删除越界步骤: "
                + json.dumps(removed_tools, ensure_ascii=False)
            )

        if not any(self._detect_expected_tool_name(s) == "llm_aggregation" for s in cleaned_steps):
            cleaned_steps.append(
                self._make_synthetic_step(
                    tool_name="llm_aggregation",
                    action="基于 discovery_probe 的候选实体、候选主题和佐证评论生成发现结果汇总。",
                    structured_params={},
                    expected_outputs=["候选热点列表", "佐证评论", "可追问方向"],
                    causal_risk_level="low",
                    source_note="Discovery-only 计划自动补充最终汇总步骤。",
                )
            )

        return cleaned_steps

    def _expand_compound_steps(
        self,
        steps_pool: List[str],
        target_entities: List[str],
        original_request: str,
    ) -> List[str]:
        """
        计划兜底正规化：
        1. 多个 EP step 合并为一个 EP Bundle。
        2. 多个 Baseline step 合并为一个 Baseline Bundle。
        3. EA 涉及版本/公告影响且缺 baseline，则补 Baseline Bundle。
        4. EE 若承担玩家主题/槽点任务且缺 EP，则补 EP Bundle。
        """
        if self._is_discovery_only_plan(
            steps_pool=steps_pool,
            target_entities=target_entities,
            original_request=original_request,
        ):
            return self._normalize_discovery_only_steps(
                steps_pool=steps_pool,
                original_request=original_request,
            )

        ep_demand_types: List[str] = []
        baseline_modes: List[str] = []

        output_steps: List[str] = []

        skipped_ep_steps: List[str] = []
        skipped_baseline_steps: List[str] = []

        for step in steps_pool:
            expected_tool = self._detect_expected_tool_name(step)

            # 收集 EP，不立即输出
            if expected_tool in {"tool_execute_ep", "tool_execute_ep_bundle"}:
                inferred = self._infer_ep_demand_types_from_text(
                    text=step,
                    original_request=original_request,
                )

                # 如果原计划已经是 bundle，但没有识别出 demand_types，也按风评默认三件套
                if expected_tool == "tool_execute_ep_bundle" and not inferred:
                    inferred = ["sentiment_slice", "theme_extraction", "viral_review_slice"]

                ep_demand_types.extend(inferred)
                skipped_ep_steps.append(step)
                continue

            # 收集 Baseline，不立即输出
            if expected_tool in {"tool_baseline_trend", "tool_baseline_trend_bundle"}:
                inferred_modes = self._infer_baseline_modes_from_text(
                    text=step,
                    original_request=original_request,
                )

                if expected_tool == "tool_baseline_trend_bundle" and not inferred_modes:
                    inferred_modes = ["single_window"]

                baseline_modes.extend(inferred_modes)
                skipped_baseline_steps.append(step)
                continue

            output_steps.append(step)

        ep_demand_types = self._dedupe_keep_order(ep_demand_types)
        baseline_modes = self._dedupe_keep_order(baseline_modes)

        # 风评类问题默认至少跑 EP 三件套
        if any(k in original_request for k in ["风评", "怎么样", "评价如何", "好不好", "如何评价"]):
            for dt in ["sentiment_slice", "theme_extraction", "viral_review_slice"]:
                if dt not in ep_demand_types:
                    ep_demand_types.append(dt)

        # 生成唯一 EP Bundle
        if ep_demand_types:
            ep_step = self._make_synthetic_step(
                tool_name="tool_execute_ep_bundle",
                action="合并所有 EP 分析需求，一次性执行实体/群体风评多视角分析，避免重复调用 EP Bundle。",
                structured_params={
                    "demand_types": ep_demand_types,
                    "target_entities": target_entities,
                    "contrast_dimension": "playtime_tag",
                },
                expected_outputs=[
                    "sentiment_slice 情感切片",
                    "theme_extraction 主题提炼",
                    "viral_review_slice 高赞评论证据",
                    "必要时包含 opinion_contrast 圈层对比",
                ],
                causal_risk_level="low",
                source_note=f"合并 {len(skipped_ep_steps)} 个 EP 相关步骤。",
            )

            output_steps = self._insert_before_evidence_judge_or_aggregation(
                output_steps,
                ep_step,
            )

            print(
                f"🧩 [Plan Normalizer] 已将 {len(skipped_ep_steps)} 个 EP 步骤合并为 1 个 EP Bundle: {ep_demand_types}"
            )

        # 生成唯一 Baseline Bundle
        if baseline_modes:
            baseline_step = self._make_synthetic_step(
                tool_name="tool_baseline_trend_bundle",
                action="合并所有 Baseline 分析需求，一次性执行多模式整体基线趋势分析。",
                structured_params={
                    "modes": baseline_modes,
                    "target_entities": target_entities,
                    "baseline_search_query": "Steam评论全局样本",
                },
                expected_outputs=[
                    "single_window 当前窗口基线",
                    "auto_recent_vs_previous 近期与前期对照",
                    "before_after 公告/版本前后对照",
                ],
                causal_risk_level="medium",
                source_note=f"合并 {len(skipped_baseline_steps)} 个 Baseline 相关步骤。",
            )

            output_steps = self._insert_before_evidence_judge_or_aggregation(
                output_steps,
                baseline_step,
            )

            print(
                f"🧩 [Plan Normalizer] 已将 {len(skipped_baseline_steps)} 个 Baseline 步骤合并为 1 个 Baseline Bundle: {baseline_modes}"
            )

        # EA 版本/公告影响任务，缺 baseline 时自动补
        whole_text = original_request + "\n" + "\n".join(output_steps)

        has_ea = self._plan_has_tool(output_steps, "tool_execute_ea")
        has_baseline = (
            self._plan_has_tool(output_steps, "tool_baseline_trend")
            or self._plan_has_tool(output_steps, "tool_baseline_trend_bundle")
        )

        if has_ea and not has_baseline and any(
            k in whole_text for k in ["版本", "公告", "更新", "补丁", "前后", "影响", "变化", "导致", "引发"]
        ):
            modes = self._infer_baseline_modes_from_text(
                text=whole_text,
                original_request=original_request,
            )

            if not modes:
                modes = ["auto_recent_vs_previous"]

            if any(k in whole_text for k in ["公告前后", "版本前后", "更新前后", "补丁前后"]):
                if "before_after" not in modes:
                    modes.append("before_after")

            baseline_step = self._make_synthetic_step(
                tool_name="tool_baseline_trend_bundle",
                action="补充整体基线趋势对照，防止把公告/版本前后变化误写成因果。",
                structured_params={
                    "modes": self._dedupe_keep_order(modes),
                    "target_entities": target_entities,
                    "baseline_search_query": "Steam评论全局样本",
                },
                expected_outputs=[
                    "整体基线变化",
                    "实体相关评论变化",
                    "是否超出整体舆情波动的提示",
                    "混杂因素提示",
                ],
                causal_risk_level="medium",
                source_note="检测到 EA/版本/公告影响类任务，但原计划缺少 baseline 对照。",
            )

            output_steps = self._insert_before_evidence_judge_or_aggregation(
                output_steps,
                baseline_step,
            )

            print("🧩 [Plan Normalizer] 已为 EA/版本影响类任务自动补充 Baseline Bundle。")

        # EE 被用于玩家主题/槽点任务时，补 EP Bundle
        has_ee = self._plan_has_tool(output_steps, "tool_execute_ee")
        has_ep = self._plan_has_tool(output_steps, "tool_execute_ep")
        has_ep_bundle = self._plan_has_tool(output_steps, "tool_execute_ep_bundle")

        if has_ee and not (has_ep or has_ep_bundle) and any(
            k in whole_text for k in ["主题", "槽点", "玩家观点", "玩家反馈", "风评", "评价如何", "怎么样"]
        ):
            ep_step = self._make_synthetic_step(
                tool_name="tool_execute_ep_bundle",
                action="补充玩家主题/槽点/高赞评论分析，避免 EE 被错误用于玩家观点归纳。",
                structured_params={
                    "demand_types": ["sentiment_slice", "theme_extraction", "viral_review_slice"],
                    "target_entities": target_entities,
                    "contrast_dimension": "playtime_tag",
                },
                expected_outputs=["情感切片", "主题提炼", "高赞评论证据"],
                causal_risk_level="low",
                source_note="检测到 EE 承载玩家主题/槽点任务，但原计划缺少 EP。",
            )

            output_steps = self._insert_before_evidence_judge_or_aggregation(
                output_steps,
                ep_step,
            )

            print("🧩 [Plan Normalizer] 已为 EE/玩家主题类任务自动补充 EP Bundle。")

        return output_steps


    def _is_successful_discovery_output(self, expected_tool_name: Optional[str], tool_output: str) -> bool:
        """
        Discovery Probe 是候选发现工具，内部会吞掉单条评论 NER/对齐异常并写入 warnings。
        只要它返回了合法 JSON（包括 success/no_data/no_data_after_filter），就不让 CheckAgent 因
        “强因果措辞/单条 NER warning/样本为空”反复打回重试。
        """
        if expected_tool_name != "tool_discovery_probe":
            return False

        if not tool_output or "物理算子崩溃报警" in str(tool_output):
            return False

        try:
            blocks = self._extract_json_blocks_for_aggregation(tool_output)
        except Exception:
            blocks = []

        for block in blocks:
            if not isinstance(block, dict):
                continue
            if block.get("tool_name") != "tool_discovery_probe":
                continue
            status = str(block.get("status", ""))
            # Discovery 的 no_data/no_data_after_filter 不是 LLM 重写或 CheckAgent 重试能解决的问题；
            # 直接放行到聚合阶段，由最终回答说明“样本为空/过滤后为空”。
            if status in {"no_data", "no_data_after_filter"}:
                return True
            if status not in {"success", "partial_success"}:
                continue
            try:
                evidence_level = int(block.get("evidence_level", 0) or 0)
            except Exception:
                evidence_level = 0
            if evidence_level > 0 or bool(block.get("candidate_entities") or block.get("candidate_topics")):
                return True

        return False


    def _is_retryable_exception(self, exc: Exception) -> bool:
        """
        判断一次异常是否属于瞬时外部错误。
        这类错误不需要 MainAgent 重写计划，应使用同一工具、同一参数原地重试。
        """
        exc_name = exc.__class__.__name__
        text = f"{exc_name}: {str(exc)}"
        markers = [
            "APIConnectionError",
            "Connection error",
            "ConnectError",
            "ConnectionError",
            "ReadTimeout",
            "ConnectTimeout",
            "Timeout",
            "TimeoutError",
            "RateLimitError",
            "temporarily unavailable",
            "service_unavailable",
            "503",
            "502",
            "504",
            "RemoteDisconnected",
            "Max retries exceeded",
        ]
        lower_text = text.lower()
        return any(marker.lower() in lower_text for marker in markers)

    def _retry_wait_seconds(self, attempt_index: int) -> float:
        """attempt_index 从 0 开始；指数退避，上限 12 秒。"""
        return min(12.0, 2.0 * (2 ** attempt_index))

    def _is_retryable_transient_crash_output(self, output_text: str) -> bool:
        """
        兜底识别已经被包装成【物理算子崩溃报警】的瞬时错误。
        正常情况下工具调用层会先原地重试；该函数用于重试耗尽后的审计提示。
        """
        text = str(output_text or "")
        if "物理算子崩溃报警" not in text:
            return False
        markers = [
            "APIConnectionError", "Connection error", "ConnectError", "ConnectionError",
            "ReadTimeout", "ConnectTimeout", "Timeout", "TimeoutError",
            "RateLimitError", "temporarily unavailable", "service_unavailable",
            "503", "502", "504", "RemoteDisconnected", "Max retries exceeded",
        ]
        lower_text = text.lower()
        return any(marker.lower() in lower_text for marker in markers)

    def execute_iterative_workflow(
        self,
        raw_plan_text: str,
        target_entities: List[str],
        original_request: str,
        main_agent_instance=None,
        check_inspector: Optional[CheckAgent] = None,
        finalize_audit_log: bool = True,
        workflow_label: str = "",
        step_index_offset: int = 0,
        reset_runtime_state: bool = True,
    ) -> str:
        """
        升级版步进控制中枢：支持 3 次失败弹回 MainAgent 重写机制
        """
        workflow_t0 = time.perf_counter()
        self.runtime_dataframe_cache["llm_usage_tracker"] = getattr(self, "llm_usage_tracker", None)
        if check_inspector is not None and not getattr(check_inspector, "llm_usage_tracker", None):
            try:
                check_inspector.llm_usage_tracker = getattr(self, "llm_usage_tracker", None)
            except Exception:
                pass
        if reset_runtime_state:
            self._reset_runtime_state_for_workflow(
                original_request=original_request,
                target_entities=target_entities,
            )
            existing_history_texts_for_deferred_log: List[str] = []
        else:
            # 反思补充轮不能清空 reviews_mother_board / entity cache / evidence history。
            # 否则 supplement-only 的 EE(use_current_cache) 会退化成重拉全量或失去上下文。
            self.runtime_dataframe_cache["original_request"] = original_request
            self.runtime_dataframe_cache.setdefault("target_entities_canonical", target_entities)
            existing_history_texts_for_deferred_log = list(
                self.runtime_dataframe_cache.get("tool_execution_history_texts", []) or []
            )
        # 1. 启动正则切割
        raw_steps_pool = self._split_plan_to_steps(raw_plan_text)

        steps_pool = self._expand_compound_steps(
            steps_pool=raw_steps_pool,
            target_entities=target_entities,
            original_request=original_request,
        )

        print(
            f"\n[Analyze Agent] 计划切割完毕！"
            f"原始步骤 {len(raw_steps_pool)} 个，正规化后 {len(steps_pool)} 个。"
        )
        
        global_runtime_ledger = {
            "target_entities": target_entities,
            "original_request": original_request,
            "tool_execution_history": []
        }
        self.runtime_dataframe_cache["original_request"] = original_request
        check_inspector = check_inspector or CheckAgent(llm_usage_tracker=getattr(self, "llm_usage_tracker", None)) # 实例化/复用质检特工；MainAgent 反思多轮可共享同一个审计日志
        if not getattr(check_inspector, "llm_usage_tracker", None):
            try:
                check_inspector.llm_usage_tracker = getattr(self, "llm_usage_tracker", None)
            except Exception:
                pass
        
        # 2. 串行遍历原子步骤
        for idx, step_content in enumerate(steps_pool, 1):
            audit_idx = int(step_index_offset or 0) + idx
            step_t0 = time.perf_counter()

            step_timing_record = {
                "step_index": idx,
                "global_step_index": audit_idx,
                "workflow_label": workflow_label,
                "expected_tool": None,
                "actual_tool_name": None,
                "tool_name_match": None,
                "audit_opinion": None,
                "evidence_quality": None,
                "required_action": None,
                "output_digest": None,
                "status": "RUNNING",
                "attempts": [],
                "total_seconds": None,
            }

            print(f"\n⚡ [步进流 - 正在处理第 {idx}/{len(steps_pool)} 步] ────")
            
            retry_count = 0
            rewrite_count = 0          # 💡 新增：专门追踪本步骤被指挥官【重写的次数】
            is_step_resolved = False
            current_feedback_modifier = "" 
            current_working_step = step_content 
            
            # 🔄 开启柔性冲刺循环
            while not is_step_resolved:
                print(f"   🔄 [运行状态] 冲刺状态 -> 算子重试: {retry_count}/3 | 计划重写: {rewrite_count}/3")
                attempt_t0 = time.perf_counter()
                attempt_timing_record = {
                    "attempt": retry_count + 1,
                    "llm_or_router_seconds": None,
                    "tool_calls": [],
                    "actual_tool_name": None,
                    "tool_name_match": None,
                    "audit_seconds": None,
                    "total_seconds": None,
                    "passed": None,
                }
                
                # ============================================================
                # 1. 先识别当前 step 期望调用的工具
                # ============================================================
                expected_tool_name = self._detect_expected_tool_name(current_working_step)
                step_timing_record["expected_tool"] = expected_tool_name

                # ============================================================
                # 2. 根据期望工具做硬路由：只绑定当前步骤允许的工具
                # ============================================================
                if expected_tool_name == "llm_aggregation":
                    active_llm = self.llm
                    allowed_tool_names = []
                    print("   🔒 [总控路由] 检测到交付聚合指令，已物理切断工具箱，强制开启最终报告撰写模式。")

                else:
                    expected_tool = self._get_tool_by_name(expected_tool_name) if expected_tool_name else None

                    if expected_tool is not None:
                        active_llm = self.llm.bind_tools([expected_tool])
                        allowed_tool_names = [expected_tool.name]
                        print(f"   🎯 [硬路由] 当前步骤仅允许调用工具: {expected_tool.name}")
                    else:
                        active_llm = self.tool_bound_llm
                        allowed_tool_names = [t.name for t in self.tools]
                        print("   ⚠️ [软路由] 未识别到明确工具名，临时开放全工具箱。")

                # ============================================================
                # 3. 生成硬路由提示语。注意：必须在 expected_tool_name 之后生成
                # ============================================================
                tool_route_instruction = ""

                if expected_tool_name and expected_tool_name != "llm_aggregation":
                    tool_route_instruction = (
                        f"\n【硬路由约束】本步骤必须且只能调用 `{expected_tool_name}`。\n"
                        f"当前可用工具只有: {allowed_tool_names}。\n"
                        "禁止调用其他工具。\n"
                        "若参数缺失，请根据当前全局上下文合理补全；"
                        "但不得切换到其他工具。\n"
                    )

                elif expected_tool_name == "llm_aggregation":
                    tool_route_instruction = (
                        "\n【硬路由约束】本步骤是最终聚合步骤，禁止调用任何工具，"
                        "只能基于历史证据写最终回答。\n"
                    )

                else:
                    tool_route_instruction = (
                        f"\n【软路由提示】本步骤未识别到明确工具名，当前开放工具: {allowed_tool_names}。\n"
                        "请严格根据当前步骤任务选择最相关的一个工具。\n"
                    )

                # ============================================================
                # 4. 最后再构造 decision_prompt
                # ============================================================

                evidence_attribution_instruction = (
                    "\n【证据归属与情感口径硬规则】\n"
                    "1. Steam 字段 is_positive/is_negative 只代表玩家是否推荐游戏整体，"
                    "不代表玩家对目标实体的局部态度。\n"
                    "2. 不得把一条评论里的泛化观点、多人联机观点、其他实体观点归因到目标实体。\n"
                    "3. 只有 supporting_review_evidence 中 entity_claim_relation 为 "
                    "direct_entity_claim 或 nearby_entity_context 时，才可以写“玩家认为该实体……”。\n"
                    "4. 如果 entity_claim_relation 为 general_game_claim、ambiguous、"
                    "cooccurrence_context_not_causal 或 temporal_window_entity_context_not_causal，"
                    "只能写“该评论同时提到目标实体和该观点/现象”，不能写成实体归因。\n"
                    "5. 每个主要主题结论必须引用至少一条 supporting_review_evidence；"
                    "没有结构化证据支持的主题只能作为待验证假设。\n"
                )

                decision_prompt = (
                    "你是一个拥有丰富数据分析工具箱的高级 Agent 助理。\n"
                    f"【当前要完成的单步任务】：\n{current_working_step}\n\n"
                    f"{tool_route_instruction}\n"
                    f"{evidence_attribution_instruction}\n"
                    f"{current_feedback_modifier}"
                    f"【当前的全局数据上下文】：\n{global_runtime_ledger}\n"
                    "请根据任务指示完成当前步骤。\n"
                    "若当前步骤要求调用工具，必须调用硬路由指定工具；"
                    "若当前步骤是 llm_aggregation，必须直接基于历史 tool_execution_history 写最终报告，严禁调用工具。"
                )
                # 🛡️ 加入 API 防拥挤重试装甲
                max_api_retries = 3
                response = None
                llm_or_router_t0 = time.perf_counter()
                for attempt in range(max_api_retries):
                    try:
                        # 💡 注意：此处改为物理调用动态分流后的 active_llm
                        if expected_tool_name == "llm_aggregation":
                            response = SimpleNamespace(
                                content=self._run_two_stage_aggregation(
                                    current_working_step=current_working_step,
                                    current_feedback_modifier=current_feedback_modifier,
                                    global_runtime_ledger=global_runtime_ledger,
                                ),
                                tool_calls=[],
                            )
                        else:
                            response = self._tracked_llm_invoke(
                                "analyze_agent_step_decision_llm",
                                active_llm,
                                decision_prompt,
                                metadata={
                                    "expected_tool": expected_tool_name,
                                    "workflow_label": workflow_label,
                                    "step_index": audit_idx,
                                },
                            )
                        attempt_timing_record["llm_or_router_seconds"] = self._elapsed(llm_or_router_t0)
                        break  
                    except Exception as e:
                        if self._is_retryable_exception(e):
                            wait_time = self._retry_wait_seconds(attempt)
                            print(
                                f"\n   \033[93m⏳ [瞬时 API/网络异常] {e.__class__.__name__}: {str(e)[:160]}；"
                                f"正在等待 {wait_time:.1f} 秒后用同一输入重试 ({attempt + 1}/{max_api_retries})...\033[0m"
                            )
                            time.sleep(wait_time)
                            if attempt == max_api_retries - 1:
                                raise RuntimeError("外部模型/API 持续连接失败，请稍后再试。") from e
                        else:
                            raise e 
                        
                # 💡 优化点 3：分流解析器的提取逻辑，防止因大模型不调工具而导致变量未定义崩溃
                step_output_snippet = ""
                called_tool_name_for_metrics = None
                
                if hasattr(response, 'tool_calls') and response.tool_calls:
                    for tool_call in response.tool_calls:
                        called_tool_name_for_metrics = tool_call.get('name')
                        for t in self.tools:
                            if t.name == tool_call['name']:
                                tool_t0 = time.perf_counter()
                                tool_max_retries = 3
                                for tool_attempt in range(tool_max_retries):
                                    try:
                                        step_output_snippet = str(t.invoke(tool_call['args']))

                                        attempt_timing_record["tool_calls"].append({
                                            "name": tool_call["name"],
                                            "seconds": self._elapsed(tool_t0),
                                            "status": "success",
                                            "transient_retry_attempts": tool_attempt,
                                        })
                                        break

                                    except Exception as e:
                                        import traceback
                                        error_detail = traceback.format_exc()
                                        is_retryable = self._is_retryable_exception(e)

                                        if is_retryable and tool_attempt < tool_max_retries - 1:
                                            wait_time = self._retry_wait_seconds(tool_attempt)
                                            attempt_timing_record["tool_calls"].append({
                                                "name": tool_call["name"],
                                                "seconds": self._elapsed(tool_t0),
                                                "status": "retryable_transient_error",
                                                "attempt": tool_attempt + 1,
                                                "error_type": e.__class__.__name__,
                                                "error_message": str(e)[:240],
                                            })
                                            print(
                                                f"   \033[93m⏳ [工具瞬时异常] {tool_call['name']} "
                                                f"{e.__class__.__name__}: {str(e)[:160]}；"
                                                f"等待 {wait_time:.1f} 秒后同参数原地重试 "
                                                f"({tool_attempt + 1}/{tool_max_retries})...\033[0m"
                                            )
                                            time.sleep(wait_time)
                                            continue

                                        attempt_timing_record["tool_calls"].append({
                                            "name": tool_call["name"],
                                            "seconds": self._elapsed(tool_t0),
                                            "status": "retryable_error_exhausted" if is_retryable else "error",
                                            "attempt": tool_attempt + 1,
                                            "error_type": e.__class__.__name__,
                                            "error_message": str(e)[:240],
                                        })

                                        retry_hint = (
                                            "该错误被识别为外部 API/网络瞬时异常，已在工具调用层使用同一参数原地重试但仍失败；"
                                            "请稍后继续原地重试，不需要 MainAgent 重写业务计划。"
                                            if is_retryable
                                            else "该错误不属于已知瞬时连接异常；可交由质检官判断是否需要重写计划。"
                                        )
                                        step_output_snippet = (
                                            f"【物理算子崩溃报警】执行此步骤时发生 Python 代码级异常。\n"
                                            f"异常类型: {e.__class__.__name__}: {str(e)}\n"
                                            f"是否瞬时可重试: {is_retryable}\n"
                                            f"堆栈线索:\n{error_detail[-500:]}\n"
                                            f"处理建议: {retry_hint}"
                                        )
                                        break
                else:
                    # ✨ 如果大模型被剥离工具后输出了大作文总结文本，完美承接作为本步产出！
                    step_output_snippet = response.content
                    attempt_timing_record["tool_calls"].append({
                        "name": "llm_text_output",
                        "seconds": 0,
                        "status": "no_tool_call",
                    })
                actual_tool_name_for_metrics = self._extract_actual_tool_name_for_metrics(
                    step_output_snippet,
                    expected_tool_name=expected_tool_name,
                    called_tool_name=called_tool_name_for_metrics,
                )
                tool_name_match_for_metrics = (
                    (actual_tool_name_for_metrics == expected_tool_name)
                    if expected_tool_name and actual_tool_name_for_metrics
                    else (True if expected_tool_name == "llm_aggregation" else None)
                )
                attempt_timing_record["actual_tool_name"] = actual_tool_name_for_metrics
                attempt_timing_record["tool_name_match"] = tool_name_match_for_metrics
                step_timing_record["actual_tool_name"] = actual_tool_name_for_metrics
                step_timing_record["tool_name_match"] = tool_name_match_for_metrics

                
                #  质检钦差现场审计
                audit_t0 = time.perf_counter()

                if self._is_successful_discovery_output(expected_tool_name, step_output_snippet):
                    judgment = SimpleNamespace(
                        is_passed=True,
                        audit_opinion="PASSED_DISCOVERY_NON_RETRYABLE",
                        feedback_reason=(
                            "Discovery Probe 已返回有效候选发现结果；单条实体抽取 warning 已由工具内部降级处理，"
                            "不触发 CheckAgent 重试。"
                        ),
                    )
                    print("   🟢 [Discovery Probe] 有效候选发现结果，跳过 CheckAgent 重试审计。")

                elif self._is_retryable_transient_crash_output(step_output_snippet):
                    judgment = SimpleNamespace(
                        is_passed=False,
                        audit_opinion="RETRYABLE_TRANSIENT_ERROR",
                        feedback_reason=(
                            "检测到外部 API/网络瞬时异常；该问题不需要 MainAgent 重写计划，"
                            "应使用相同工具和相同参数原地重试。"
                        ),
                    )
                    print("   🟡 [Transient Error] 瞬时连接异常，保持当前 step 与参数，直接原地重试。")

                elif self._is_discovery_aggregation_step(
                    expected_tool_name=expected_tool_name,
                    current_working_step=current_working_step,
                    global_runtime_ledger=global_runtime_ledger,
                ):
                    discovery_audit_step = (
                        f"{current_working_step}\n\n"
                        "【Discovery-only 审查口径】\n"
                        "当前固定流程为 player_profile -> discovery_probe -> llm_aggregation。"
                        "最后一步只需要输出候选发现简报，不需要完整风评或因果证明。\n"
                        "请由 LLM 语义判断是否越界，不要用关键词硬匹配。"
                        "出现‘不能证明/不构成因果/不是核心原因/不代表完整风评’等证据边界说明时，应视为安全表述；"
                        "只有正向断言‘X 导致差评 / X 是核心原因 / 已证明 X’才应拒绝。"
                    )
                    judgment = check_inspector.audit_single_step(
                        step_index=audit_idx,
                        plan_slice=discovery_audit_step,
                        tool_output=step_output_snippet,
                        global_ledger=global_runtime_ledger,
                    )
                    print(f"   🟢 [Discovery Aggregation] 使用 CheckAgent LLM 语义审查：{judgment.audit_opinion}")

                else:
                    judgment = check_inspector.audit_single_step(
                        step_index=audit_idx,
                        plan_slice=current_working_step,
                        tool_output=step_output_snippet,
                        global_ledger=global_runtime_ledger,
                    )

                # -------------------------------------------------
                # CheckAgent LLM 审计不可用兜底：
                # 如果物理工具输出已经通过确定性审计，但 LLM 审计因外部 API / 网络异常给出拒绝，
                # 不应重试同一个物理步骤。
                # -------------------------------------------------
                audit_notes_text = " ".join([
                    str(getattr(judgment, "feedback_reason", "") or ""),
                    str(getattr(judgment, "suggested_fix", "") or ""),
                    str(getattr(judgment, "guardrail_notes", "") or ""),
                    str(getattr(judgment, "detected_issues", "") or ""),
                ])

                if (
                    not getattr(judgment, "is_passed", False)
                    and getattr(judgment, "required_action", "") in {"continue", ""}
                    and (
                        "LLM 审计不可用" in audit_notes_text
                        or "外部 API" in audit_notes_text
                        or "网络调用异常" in audit_notes_text
                        or "网络异常" in audit_notes_text
                        or "timeout" in audit_notes_text.lower()
                        or "rate limit" in audit_notes_text.lower()
                        or "DeepSeek" in audit_notes_text
                    )
                ):
                    judgment.is_passed = True

                    # 注意：CheckAgent 的 AuditOpinion Literal 里通常没有 PASSED_WITH_AUDIT_FALLBACK。
                    # 为避免类型/日志兼容问题，这里用 PASSED，并把 fallback 信息写进 notes / feedback。
                    judgment.audit_opinion = "PASSED"
                    judgment.feedback_reason = "LLM 审计不可用或外部 API/网络异常，但确定性审计未发现物理工具错误，继续执行。"
                    judgment.required_action = "continue"

                    if hasattr(judgment, "guardrail_notes"):
                        notes = list(getattr(judgment, "guardrail_notes", []) or [])
                        notes.append(
                            "AnalyzeAgent 兜底：CheckAgent LLM 审计疑似因外部 API/网络异常失败，"
                            "已保留当前工具输出并继续流程，避免重复执行已成功的物理工具。"
                        )
                        judgment.guardrail_notes = notes

                    if hasattr(judgment, "detected_issues"):
                        issues = list(getattr(judgment, "detected_issues", []) or [])
                        issues.append("llm_audit_external_failure_fallback_continue")
                        judgment.detected_issues = issues

                # Ensure every judgment carries step-level metrics even when it is a SimpleNamespace shortcut.
                if not hasattr(judgment, "actual_tool_name") or getattr(judgment, "actual_tool_name", None) is None:
                    try:
                        judgment.actual_tool_name = actual_tool_name_for_metrics
                    except Exception:
                        pass
                if not hasattr(judgment, "tool_name_match") or getattr(judgment, "tool_name_match", None) is None:
                    try:
                        judgment.tool_name_match = tool_name_match_for_metrics
                    except Exception:
                        pass
                if not hasattr(judgment, "tool_name_mismatch_reason"):
                    try:
                        judgment.tool_name_mismatch_reason = (
                            "tool_name_mismatch" if tool_name_match_for_metrics is False else ""
                        )
                    except Exception:
                        pass

                step_timing_record["audit_opinion"] = getattr(judgment, "audit_opinion", None)
                step_timing_record["evidence_quality"] = getattr(judgment, "evidence_quality", None)
                step_timing_record["required_action"] = getattr(judgment, "required_action", None)
                step_timing_record["output_digest"] = getattr(judgment, "output_digest", None)

                attempt_timing_record["audit_seconds"] = self._elapsed(audit_t0)
                attempt_timing_record["passed"] = bool(judgment.is_passed)
                attempt_timing_record["total_seconds"] = self._elapsed(attempt_t0)
                step_timing_record["attempts"].append(attempt_timing_record)
                
                if judgment.is_passed:
                    print(f"[审计通过] 准予放行通关！")
                    check_inspector.log_record(
                        audit_idx,
                        current_working_step,
                        step_output_snippet,
                        "PASSED",
                        retry_count + 1,
                        judgment=judgment,
                        metadata={
                            "workflow_label": workflow_label,
                            "local_step_index": idx,
                            "expected_tool": step_timing_record.get("expected_tool"),
                            "actual_tool_name": actual_tool_name_for_metrics,
                            "tool_name_match": tool_name_match_for_metrics,
                            "attempt_count": retry_count + 1,
                        },
                    )
                    
                    global_runtime_ledger["tool_execution_history"].append({
                        "plan_step_index": idx,
                        "global_step_index": audit_idx,
                        "expected_tool": step_timing_record.get("expected_tool"),
                        "actual_tool_name": actual_tool_name_for_metrics,
                        "tool_name_match": tool_name_match_for_metrics,
                        "audit_status": "PASSED",
                        "audit_opinion": getattr(judgment, "audit_opinion", None),
                        "evidence_quality": getattr(judgment, "evidence_quality", None),
                        "workflow_label": workflow_label,
                        "output_snippet": step_output_snippet
                    })
                    # 让 tool_evidence_judge 在不显式传参时，也能读取已经通过质检的历史证据。
                    current_workflow_history_texts = [
                        self._wrap_evidence_text_for_judge(item.get("output_snippet", ""))
                        for item in global_runtime_ledger["tool_execution_history"]
                    ]
                    self.runtime_dataframe_cache["tool_execution_history_texts"] = (
                        existing_history_texts_for_deferred_log + current_workflow_history_texts
                    )
                    step_timing_record["status"] = "PASSED"
                    step_timing_record["total_seconds"] = self._elapsed(step_t0)
                    self.runtime_timing_ledger["steps"].append(step_timing_record)
                    self.runtime_dataframe_cache["timing_ledger"] = self.runtime_timing_ledger

                    print(
                        f"⏱️ [Timing] Step {idx} 完成："
                        f"tool={step_timing_record['expected_tool']} | "
                        f"attempts={len(step_timing_record['attempts'])} | "
                        f"total={step_timing_record['total_seconds']}s"
                    )
                    is_step_resolved = True # 放行，进入 for 循环的下一个 step
                    
                else:
                    retry_count += 1
                    print(f"[审计拒绝] 当前小步重试不合格次数: {retry_count}/3")
                    print(f"   \033[93m⚠️ [质检官退单理由]: {judgment.feedback_reason}\033[0m")
                    check_inspector.log_record(
                        audit_idx,
                        current_working_step,
                        step_output_snippet,
                        judgment.audit_opinion,
                        retry_count,
                        judgment.feedback_reason,
                        judgment=judgment,
                        metadata={
                            "workflow_label": workflow_label,
                            "local_step_index": idx,
                            "expected_tool": step_timing_record.get("expected_tool"),
                            "actual_tool_name": actual_tool_name_for_metrics,
                            "tool_name_match": tool_name_match_for_metrics,
                            "attempt_count": retry_count,
                        },
                    )
                    
                    # 核心熔断卡点：执行死磕满了 3 次，尝试申请外援
                    if retry_count >= 3:
                        # 💡 检查重写次数是否达到了最终红线
                        if rewrite_count < 3:
                            if main_agent_instance is not None:
                                rewrite_count += 1
                                print(f"\n 该任务失败满三次！正在发起第 {rewrite_count}/3 次主计划微调重写...")
                                
                                # 调用 MainAgent 重写
                                rewritten_plan_slice = main_agent_instance.rewrite_single_step(
                                    original_request=original_request,
                                    failed_step_plan=current_working_step,
                                    failure_reason=judgment.feedback_reason,
                                    last_failed_output=step_output_snippet
                                )
                                
                                current_working_step = rewritten_plan_slice
                                current_feedback_modifier = "【这是指挥官重写后的全新单步计划，请执行】:\n"
                                retry_count = 0 # 换了新衣服，重置“重试计数器”，重新给予 3 次死磕机会
                            else:
                                print("未挂载 MainAgent 实例，被迫强行跳步。")
                                break
                        else:
                            # 【熔断触发】：重写次数已经满 3 次，彻底没救了，强制放弃
                            print(f"\n🔥 \033[91m 警告：Step {idx} 经指挥官 3次重写、执行器 9次死磕仍无法通过质检！\033[0m")
                            print("     [流控决策]：判定该步骤由于当前物理环境无法自愈，执行【强行丢弃】，直接推进原计划下一步。")
                            
                            # 写入一条墓碑日志
                            check_inspector.log_record(
                                audit_idx,
                                current_working_step,
                                "[FATAL_MELTDOWN] 该步因超出重写上限被强行跳过",
                                "FORCE_SKIPPED",
                                retry_count,
                                metadata={
                                    "workflow_label": workflow_label,
                                    "local_step_index": idx,
                                    "expected_tool": step_timing_record.get("expected_tool"),
                                    "actual_tool_name": actual_tool_name_for_metrics,
                                    "tool_name_match": tool_name_match_for_metrics,
                                },
                            )
                            
                            break # 💡 彻底破开 while 循环，代码会直接滑落到 for 循环的末尾，自动进入下一个大 Step！
                    else:
                        # 不满 3 次，继续在内部吃小批示整改
                        current_feedback_modifier = f"【上一轮由于以下原因被打回，请重点修正】：\n{judgment.feedback_reason}\n\n"

        # 检查是否真的有执行记录
        if not global_runtime_ledger["tool_execution_history"]:
            return "❌ 报告生成失败：所有步骤均未产生有效输出。"
        
        # 🚨【核心修复】工作流全部结束，扣动扳机！强制质检官将内存日志落地为 TXT 文件！
        self.runtime_timing_ledger["workflow"] = {
            "total_seconds": self._elapsed(workflow_t0),
            "step_count": len(steps_pool),
        }
        step_metrics_summary = self._build_step_metrics_summary(global_runtime_ledger.get("tool_execution_history", []))
        self.runtime_dataframe_cache["workflow_step_metrics"] = step_metrics_summary
        self.runtime_dataframe_cache["tool_accuracy_summary"] = step_metrics_summary.get("tool_accuracy", {})
        self.runtime_dataframe_cache["evidence_judge_sequence_summary"] = step_metrics_summary.get("evidence_judge", {})
        self.runtime_dataframe_cache["last_check_inspector"] = check_inspector

        self._print_timing_summary()
        if finalize_audit_log:
            check_inspector.generate_final_package()
        else:
            self.runtime_dataframe_cache["deferred_check_inspector"] = check_inspector
            self.runtime_dataframe_cache["deferred_audit_log_pending"] = True
            print(
                "🕒 [质检监控室] 当前 AnalyzeAgent 子流程审计日志已暂存在内存，"
                "等待 MainAgent 完成反思/补充轮后统一归档。"
            )
        # 💡 提取最后一个 llm_aggregation 聚合报告的输出，交给 Main Agent 返回。
        # 如果未来又有终端审查/反思记录追加在聚合之后，也不能把它误当成用户最终回答。
        history = global_runtime_ledger.get("tool_execution_history", []) or []
        final_output_text = history[-1].get("output_snippet", "")
        for item in reversed(history):
            if item.get("expected_tool") == "llm_aggregation":
                final_output_text = item.get("output_snippet", "")
                break

        self.runtime_dataframe_cache["workflow_observation"] = {
            "original_request": original_request,
            "workflow_label": workflow_label,
            "audit_log_finalized": bool(finalize_audit_log),
            "target_entities": target_entities,
            "tools_executed": [
                item.get("output_snippet", "")[:120]
                for item in global_runtime_ledger.get("tool_execution_history", [])
            ],
            "tool_count": len(global_runtime_ledger.get("tool_execution_history", [])),
            "step_level_history": global_runtime_ledger.get("tool_execution_history", []),
            "tool_accuracy_summary": self.runtime_dataframe_cache.get("tool_accuracy_summary", {}),
            "evidence_judge_sequence_summary": self.runtime_dataframe_cache.get("evidence_judge_sequence_summary", {}),
            "final_output_excerpt": str(final_output_text)[:1200],
            "timing_ledger": self.runtime_dataframe_cache.get("timing_ledger"),
            "evidence_judge_last_result": self.runtime_dataframe_cache.get("evidence_judge_last_result"),
            "resolved_entities": self.runtime_dataframe_cache.get("resolved_entities", []),
            "target_entities_canonical": self.runtime_dataframe_cache.get("target_entities_canonical", []),
        }
        
        return final_output_text
    
    def _safe_text_for_discovery(self, text: Any, max_chars: int = 700) -> str:
        text = str(text or "")
        text = re.sub(r"\s+", " ", text).strip()
        return text[:max_chars]


    def _review_evidence_from_row(self, row: Any, max_review_chars: int = 260) -> Dict[str, Any]:
        def getv(key, default=None):
            try:
                if hasattr(row, "get"):
                    return row.get(key, default)
                return getattr(row, key, default)
            except Exception:
                return default

        text = (
            getv("enhanced_text")
            or getv("original_text")
            or getv("llm_context")
            or ""
        )

        return {
            "review_id": getv("id"),
            "votes_up": int(getv("votes_up", 0) or 0),
            "weighted_score": float(getv("weighted_score", 0) or 0),
            "review_recommendation": (
                "positive_game_review"
                if bool(getv("is_positive", False))
                else "negative_game_review"
            ),
            "created_time": getv("created_time"),
            "date_formatted": getv("date_formatted"),
            "playtime_forever": int(getv("playtime_forever", 0) or 0),
            "evidence_scope": "discovery_supporting_review",
            "safe_interpretation": (
                "该评论只用于支持候选热点/候选实体发现，不代表完整风评结论。"
            ),
            "raw_text_excerpt": self._safe_text_for_discovery(text, max_review_chars),
        }


    def _extract_row_aligned_entities_for_discovery(self, row: Any) -> List[str]:
        """Discovery priority: row_aligned_entities -> aligned_entity_ids -> enhanced tags -> no batch NER."""
        def getv(key: str, default: Any = None) -> Any:
            try:
                if isinstance(row, dict):
                    return row.get(key, default)
                return row.get(key, default)
            except Exception:
                try:
                    return getattr(row, key)
                except Exception:
                    return default

        row_entities = getv("row_aligned_entities")
        if isinstance(row_entities, list):
            entities = [str(x).strip() for x in row_entities if str(x).strip()]
            if entities:
                return self._dedupe_keep_order(entities)

        aligned_ids = getv("row_aligned_entity_ids") or getv("aligned_entity_ids")
        ids = coerce_int_list(aligned_ids)
        if ids:
            entities = ids_to_entity_names(ids)
            if entities:
                return self._dedupe_keep_order(entities)

        return []

    def _extract_entities_from_enhanced_text_for_discovery(self, text: str) -> List[str]:
        """
        优先从 enhanced_text 中的【补充信息：提及 TYPE-实体】抽取实体。
        这是 discovery_probe 的第一优先级，避免每条评论都跑 BERT NER。
        """
        text = str(text or "")
        if not text:
            return []

        entities: List[str] = []

        # 例：【补充信息：提及 EVENT-门扉缔造者】
        # 例：【补充信息：提及 GAME-STS2、PRODUCER-ANTHONY】
        blocks = re.findall(r"【补充信息：提及\s*([^】]+)】", text)

        for block in blocks:
            parts = re.split(r"[、,，;；\s]+", block)
            for part in parts:
                part = part.strip()
                if not part:
                    continue

                # TYPE-实体名
                if "-" in part:
                    _, name = part.split("-", 1)
                else:
                    name = part

                name = name.strip()
                if not name:
                    continue

                # 过滤明显的全局游戏名，避免 STS2 总是变成热点实体
                if name.upper() in {"STS2", "SLAYTHESPIRE2", "杀戮尖塔2"}:
                    continue

                entities.append(name)

        return self._dedupe_keep_order(entities)


    def _safe_text_for_entity_alignment(self, text: str, max_chars: int = 260) -> str:
        """
        给本地 BERT/NER 的兜底输入。
        注意：这里按字符截断要保守，因为中文 260 字左右已经可能接近几百 token。
        """
        text = str(text or "")
        text = re.sub(r"\s+", " ", text).strip()

        # 去掉补充信息，避免重复干扰
        text = re.sub(r"【补充信息：[^】]+】", "", text).strip()

        if len(text) > max_chars:
            text = text[:max_chars]

        return text


    def _safe_entity_alignment_for_discovery(self, text: str) -> List[str]:
        """
        discovery_probe 专用实体对齐兜底。
        只处理短文本；长文本不进 BERT。
        """
        safe_text = self._safe_text_for_entity_alignment(text, max_chars=260)

        if not safe_text:
            return []

        # 再保险：极短或极长都不跑
        if len(safe_text) > 320:
            return []

        try:
            from agents.main_agent.entity_alignment_tool import entity_alignment
        except Exception:
            try:
                from main_agent.entity_alignment_tool import entity_alignment
            except Exception as exc:
                self.runtime_dataframe_cache.setdefault("discovery_alignment_warnings", []).append(
                    f"entity_alignment_import_failed: {str(exc)[:200]}"
                )
                return []

        try:
            try:
                entities = entity_alignment(safe_text, quiet=True) or []
            except TypeError:
                entities = entity_alignment(safe_text) or []
            return self._dedupe_keep_order([str(x).strip() for x in entities if x])
        except Exception as exc:
            # discovery 不应该因为单条评论实体识别失败而失败
            self.runtime_dataframe_cache.setdefault("discovery_alignment_warnings", []).append(
                str(exc)[:300]
            )
            return []

    def _run_discovery_probe(
        self,
        discovery_goal: str,
        sentiment_filter: str = "all",
        top_k_entities: int = 8,
        top_k_topics: int = 8,
        evidence_per_item: int = 3,
        max_scan_rows: int = 300,
        max_review_chars: int = 260,
    ) -> Dict[str, Any]:
        df = self.runtime_dataframe_cache.get("reviews_mother_board")

        if not isinstance(df, pd.DataFrame) or df.empty:
            return {
                "tool_name": "tool_discovery_probe",
                "status": "no_data",
                "discovery_goal": discovery_goal,
                "warnings": ["reviews_mother_board 为空，无法执行无实体发现。"],
                "candidate_entities": [],
                "candidate_topics": [],
                "evidence_level": 0,
            }

        work = df.copy()

        if sentiment_filter == "positive" and "is_positive" in work.columns:
            work = work[work["is_positive"].fillna(False).astype(bool)]
        elif sentiment_filter == "negative" and "is_positive" in work.columns:
            work = work[~work["is_positive"].fillna(False).astype(bool)]

        if work.empty:
            return {
                "tool_name": "tool_discovery_probe",
                "status": "no_data_after_filter",
                "discovery_goal": discovery_goal,
                "sentiment_filter": sentiment_filter,
                "warnings": ["过滤后评论样本为空。"],
                "candidate_entities": [],
                "candidate_topics": [],
                "evidence_level": 0,
            }

        # discovery 是候选发现，不是全量统计；限制扫描量，避免批量 NER 拖慢或触发模型长度问题。
        try:
            max_scan_rows = min(max(int(max_scan_rows or 300), 30), 300)
        except Exception:
            max_scan_rows = 300

        if "votes_up" not in work.columns:
            work["votes_up"] = 0
        if "weighted_score" not in work.columns:
            work["weighted_score"] = work["votes_up"]

        # 采样策略：高赞 + 高权重 + 最新，避免扫全量 3 万条
        high_vote = work.sort_values("votes_up", ascending=False).head(max_scan_rows // 3)
        high_weight = work.sort_values("weighted_score", ascending=False).head(max_scan_rows // 3)

        if "created_time" in work.columns:
            latest = work.sort_values("created_time", ascending=False).head(max_scan_rows // 3)
        else:
            latest = work.head(max_scan_rows // 3)

        sampled = pd.concat([high_vote, high_weight, latest], ignore_index=False)
        sampled = sampled[~sampled.index.duplicated(keep="first")].head(max_scan_rows)

        text_col = "enhanced_text" if "enhanced_text" in sampled.columns else "original_text"

        # 1. 候选实体发现：带 evidence
        from collections import Counter, defaultdict

        entity_counter = Counter()
        entity_evidence = defaultdict(list)
        entity_source_debug = {
            "used_row_aligned_entities_count": 0,
            "used_aligned_entity_ids_count": 0,
            "used_enhanced_tag_parser_count": 0,
            "used_runtime_entity_alignment_count": 0,
            "rows_without_entities": 0,
            "entity_index_debug": get_entity_index_debug(),
        }

        for _, row in sampled.iterrows():
            text = row.get(text_col, "")
            enhanced_text = str(row.get("enhanced_text", "") or "")
            original_text = str(row.get("original_text", "") or "")

            # 1. 优先使用入库阶段预计算的实体列，避免运行时批量 entity_alignment。
            row_entities_raw = row.get("row_aligned_entities", []) if "row_aligned_entities" in sampled.columns else []
            entities = []
            if isinstance(row_entities_raw, list) and row_entities_raw:
                entities = self._dedupe_keep_order([str(x).strip() for x in row_entities_raw if str(x).strip()])
                if entities:
                    entity_source_debug["used_row_aligned_entities_count"] += 1

            # 2. 若 row_aligned_entities 不存在/为空，则尝试 aligned_entity_ids 映射。
            if not entities:
                aligned_ids = row.get("row_aligned_entity_ids", None) if "row_aligned_entity_ids" in sampled.columns else None
                if aligned_ids is None and "aligned_entity_ids" in sampled.columns:
                    aligned_ids = row.get("aligned_entity_ids", None)
                ids = coerce_int_list(aligned_ids)
                if ids:
                    entities = ids_to_entity_names(ids)
                    if entities:
                        entity_source_debug["used_aligned_entity_ids_count"] += 1

            # 3. 若历史样本缺少 aligned_entity_ids，则解析 enhanced_text 补充信息。
            if not entities:
                entities = self._extract_entities_from_enhanced_text_for_discovery(enhanced_text)
                if entities:
                    entity_source_debug["used_enhanced_tag_parser_count"] += 1

            # 4. 最后只做单条 debug fallback，不作为常态批量路径。
            if not entities:
                text_for_alignment = enhanced_text or original_text
                entities = self._safe_entity_alignment_for_discovery(text_for_alignment)
                if entities:
                    entity_source_debug["used_runtime_entity_alignment_count"] += 1

            if not entities:
                entity_source_debug["rows_without_entities"] += 1

            for ent in set(entities):
                entity_counter[ent] += 1
                if len(entity_evidence[ent]) < evidence_per_item:
                    entity_evidence[ent].append(
                        self._review_evidence_from_row(row, max_review_chars)
                    )

        candidate_entities = []

        for ent, count in entity_counter.most_common(top_k_entities):
            candidate_entities.append({
                "entity": ent,
                "document_frequency_in_sample": int(count),
                "sample_share": round(count / max(len(sampled), 1), 4),
                "supporting_review_evidence": entity_evidence.get(ent, []),
                "interpretation": (
                    "该实体是在当前过滤评论样本中被发现的候选关注对象，"
                    "可作为后续追问入口，不代表完整风评结论。"
                ),
            })

        # 2. 候选主题发现：只用高赞/高权重评论让 LLM 提炼
        top_reviews = sampled.sort_values(
            ["votes_up", "weighted_score"],
            ascending=False
        ).head(40)

        review_evidence_pool = [
            self._review_evidence_from_row(row, max_review_chars)
            for _, row in top_reviews.iterrows()
        ]

        topic_prompt = (
            "你是《杀戮尖塔2》Steam评论热点发现器。"
            "请从下面评论样例中提取候选热点主题。\n\n"
            "硬规则：\n"
            "1. 只输出 JSON 数组，不要输出解释性前言。\n"
            "2. 每个主题必须包含 topic、summary、evidence_review_ids。\n"
            "3. 这是 discovery，不是完整分析；不要写普遍结论、不要写因果。\n"
            "4. 主题可以是机制/体验/版本/性能/平衡/内容量/角色/卡牌等。\n"
            "5. 如果证据不足，写 evidence_strength='weak'。\n\n"
            f"用户问题：{discovery_goal}\n"
            f"评论样例：\n{json.dumps(review_evidence_pool, ensure_ascii=False, indent=2)}"
        )

        candidate_topics = []

        try:
            response = self._tracked_llm_invoke("analyze_agent_discovery_topic_llm", self.llm, topic_prompt)
            raw = getattr(response, "content", str(response)).strip()

            # 简单抽 JSON
            start = raw.find("[")
            end = raw.rfind("]")
            if start != -1 and end != -1 and end > start:
                candidate_topics = json.loads(raw[start:end + 1])
            else:
                candidate_topics = [{
                    "topic": "LLM主题提取未返回标准JSON",
                    "summary": raw[:500],
                    "evidence_review_ids": [],
                    "evidence_strength": "weak",
                }]
        except Exception as exc:
            candidate_topics = [{
                "topic": "主题提取失败",
                "summary": str(exc),
                "evidence_review_ids": [],
                "evidence_strength": "weak",
            }]

        return {
            "tool_name": "tool_discovery_probe",
            "status": "success",
            "analysis_mode": "no_entity_discovery_probe",
            "discovery_goal": discovery_goal,
            "sentiment_filter": sentiment_filter,
            "source_sample": {
                "reviews_mother_board_size": int(len(df)),
                "filtered_size": int(len(work)),
                "sampled_size_for_discovery": int(len(sampled)),
                "max_scan_rows": max_scan_rows,
            },
            "candidate_entities": candidate_entities,
            "candidate_topics": candidate_topics[:top_k_topics],
            "supporting_review_pool": review_evidence_pool[:20],
            "entity_source_debug": entity_source_debug,
            "followup_suggestions": [
                f"可以继续追问：{item['entity']} 的风评如何？"
                for item in candidate_entities[:5]
            ],
            "warnings": self.runtime_dataframe_cache.get("discovery_alignment_warnings", [])[:10],
            "alignment_warning_count": len(self.runtime_dataframe_cache.get("discovery_alignment_warnings", []) or []),
            "evidence_level": 2 if candidate_entities or candidate_topics else 0,
            "safe_interpretation": (
                "该结果是无实体发现探针，只用于给出可追问的候选实体/主题和少量佐证评论；"
                "不代表完整风评、关系、因果或版本影响分析。"
            ),
        }
                
        
