from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

# eval/eval_runner.py -> project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.eval_scorer import EvalScorer, load_jsonl, summarize_results  # noqa: E402


def _now_stem() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _safe_dict(obj: Any) -> Dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return dict(obj)
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "dict"):
        return obj.dict()
    return {}


def _get_audit_logs(runtime: Any) -> List[Dict[str, Any]]:
    candidates = []
    main_agent = getattr(runtime, "main_agent", None)
    analyze_agent = getattr(runtime, "analyze_agent", None)
    if main_agent is not None:
        ctx = getattr(main_agent, "last_run_context", {}) or {}
        if str(ctx.get("route_status") or "").lower() in {"clarify", "reject"}:
            return []
    if main_agent is not None:
        for attr in ["last_check_inspector", "last_shared_check_inspector"]:
            obj = getattr(main_agent, attr, None)
            if obj is not None:
                candidates.append(obj)
    if analyze_agent is not None:
        try:
            cache = getattr(analyze_agent, "runtime_dataframe_cache", {}) or {}
            obj = cache.get("last_check_inspector")
            if obj is not None:
                candidates.append(obj)
        except Exception:
            pass
    for obj in candidates:
        logs = getattr(obj, "audit_logs", None)
        if isinstance(logs, list) and logs:
            return [dict(x) for x in logs if isinstance(x, dict)]
    return []


def _collect_metrics_if_missing(runtime: Any, query: str, final_answer: str, run_seconds: float, error: Optional[BaseException] = None) -> Dict[str, Any]:
    main_agent = getattr(runtime, "main_agent", None)
    metrics = _safe_dict(getattr(main_agent, "last_run_metrics", None)) if main_agent is not None else {}
    if metrics:
        return metrics
    try:
        from agents.metrics.metrics_collector import collect_run_metrics

        m = collect_run_metrics(
            user_query=query,
            final_answer=final_answer,
            final_status="failed" if error else "success",
            main_agent=main_agent,
            analyze_agent=getattr(runtime, "analyze_agent", None),
            check_inspector=getattr(main_agent, "last_check_inspector", None) if main_agent is not None else None,
            task_results=getattr(main_agent, "last_task_results", []) if main_agent is not None else [],
            pipeline_timing_ledger=getattr(runtime, "timing_ledger", None),
            run_seconds=run_seconds,
            error=error,
            extra={"metrics_source": "eval_runner_fallback"},
        )
        return m.to_dict()
    except Exception:
        return {
            "user_query": query,
            "final_status": "failed" if error else "unknown",
            "end_to_end_success": False if error else bool(final_answer),
            "latency": {"total_seconds": run_seconds},
            "error_type": type(error).__name__ if error else None,
            "error_message": str(error) if error else None,
        }


def _write_outputs(output_dir: Path, stem: str, payload: Dict[str, Any], markdown: str) -> Dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"eval_results_{stem}.json"
    md_path = output_dir / f"eval_results_{stem}.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    md_path.write_text(markdown, encoding="utf-8")
    latest_json = output_dir / "eval_results_latest.json"
    latest_md = output_dir / "eval_results_latest.md"
    latest_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    latest_md.write_text(markdown, encoding="utf-8")
    return {"json": str(json_path), "markdown": str(md_path), "latest_json": str(latest_json), "latest_markdown": str(latest_md)}


def _render_markdown(summary: Dict[str, Any], case_payloads: List[Dict[str, Any]]) -> str:
    lines = [
        "# STS2 Agent Eval Results",
        "",
        f"- total_cases: {summary.get('total_cases')}",
        f"- passed_cases: {summary.get('passed_cases')}",
        f"- pass_rate: {summary.get('pass_rate')}",
        f"- avg_score: {summary.get('avg_score')}",
        f"- p50_latency_seconds: {summary.get('p50_latency_seconds')}",
        f"- p90_latency_seconds: {summary.get('p90_latency_seconds')}",
        f"- avg_tool_call_accuracy: {summary.get('avg_tool_call_accuracy')}",
        f"- avg_cost_usd: {summary.get('avg_cost_usd')}",
        f"- cost_currency: {summary.get('cost_currency')}",
        f"- total_estimated_cost: {summary.get('total_estimated_cost')}",
        f"- avg_estimated_cost: {summary.get('avg_estimated_cost')}",
        f"- total_estimated_cost_cny: {summary.get('total_estimated_cost_cny')}",
        f"- avg_estimated_cost_cny: {summary.get('avg_estimated_cost_cny')}",
        "",
        "## By Category",
        "",
        "| category | total | passed | pass_rate | avg_score |",
        "|---|---:|---:|---:|---:|",
    ]
    for category, item in (summary.get("by_category") or {}).items():
        lines.append(f"| {category} | {item.get('total')} | {item.get('passed')} | {item.get('pass_rate')} | {item.get('avg_score')} |")
    lines.extend(["", "## Cases", ""])
    for item in case_payloads:
        result = item.get("result", {})
        lines.append(f"### {result.get('case_id')} - {'PASS' if result.get('passed') else 'FAIL'}")
        lines.append(f"- category: {result.get('category')}")
        lines.append(f"- query: {result.get('query')}")
        lines.append(f"- score: {result.get('score')}")
        lines.append(f"- executed_tools: `{result.get('executed_tools')}`")
        if result.get("failed_checks"):
            lines.append(f"- failed_checks: `{result.get('failed_checks')}`")
        if result.get("warnings"):
            lines.append(f"- warnings: `{result.get('warnings')}`")
        metrics_summary = result.get("metrics_summary") or {}
        lines.append(f"- latency_seconds: {metrics_summary.get('latency_seconds')}")
        lines.append(f"- tool_call_accuracy: {metrics_summary.get('tool_call_accuracy')}")
        lines.append(f"- estimated_cost: {metrics_summary.get('estimated_cost')} {metrics_summary.get('cost_currency') or ''}".rstrip())
        lines.append("")
    return "\n".join(lines)


def run_eval(args: argparse.Namespace) -> Dict[str, Any]:
    cases = load_jsonl(args.cases)
    if args.case_id:
        wanted = set(args.case_id)
        cases = [c for c in cases if c.get("case_id") in wanted]
    if args.category:
        wanted_cat = set(args.category)
        cases = [c for c in cases if c.get("category") in wanted_cat]
    if args.limit:
        cases = cases[: int(args.limit)]
    if not cases:
        raise SystemExit("No benchmark cases selected.")

    # Avoid double-writing run_metrics if you prefer eval-only results.
    if args.disable_agent_metrics:
        os.environ["MAIN_AGENT_AUTO_WRITE_METRICS"] = "0"

    from run_pipeline import build_runtime

    scorer = EvalScorer()
    results = []
    runtime = None

    try:
        if args.reuse_runtime:
            runtime = build_runtime(enable_neo4j=not args.no_neo4j)

        for idx, case in enumerate(cases, 1):
            query = str(case.get("query") or "")
            print("\n" + "=" * 80)
            print(f"[Eval] Case {idx}/{len(cases)}: {case.get('case_id')} | {query}")
            print("=" * 80)

            if not args.reuse_runtime:
                runtime = build_runtime(enable_neo4j=not args.no_neo4j)

            answer = ""
            error = None
            case_t0 = time.perf_counter()
            try:
                answer = runtime.main_agent.run(query)
            except Exception as exc:
                error = exc
                print(f"[Eval] Runtime error: {exc}")
                traceback.print_exc()
            run_seconds = round(time.perf_counter() - case_t0, 3)

            audit_logs = _get_audit_logs(runtime)
            metrics = _collect_metrics_if_missing(runtime, query, answer, run_seconds, error=error)
            result = scorer.score_case(
                case,
                final_answer=answer,
                run_metrics=metrics,
                audit_logs=audit_logs,
                error=str(error) if error else None,
            )
            print(f"[Eval] {'PASS' if result.passed else 'FAIL'} | score={result.score} | failed={result.failed_checks}")

            results.append({
                "case": case,
                "result": result.to_dict(),
                "final_answer": answer if args.save_full_answers else answer[: args.answer_excerpt_chars],
                "run_metrics": metrics,
                "audit_log_count": len(audit_logs),
            })

            if not args.reuse_runtime and runtime is not None:
                runtime.close()
                runtime = None

    finally:
        if args.reuse_runtime and runtime is not None:
            try:
                runtime.close()
            except Exception:
                pass

    result_objs = []
    # Re-score objects from stored dicts is unnecessary; reconstruct small objects by using scorer result dicts.
    from eval.eval_scorer import EvalCaseResult
    for item in results:
        result_objs.append(EvalCaseResult(**item["result"]))
    summary = summarize_results(result_objs)

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "cases_path": str(args.cases),
        "summary": summary,
        "results": results,
    }
    markdown = _render_markdown(summary, results)
    paths = _write_outputs(Path(args.output_dir), _now_stem(), payload, markdown)
    print("\n" + "=" * 80)
    print("[Eval Summary]")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[Eval Output] {paths}")
    print("=" * 80)
    payload["output_paths"] = paths
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run STS2 benchmark cases and score workflow metrics.")
    parser.add_argument("--cases", default="eval/benchmark_cases.jsonl", help="Benchmark JSONL path.")
    parser.add_argument("--output-dir", default="eval/results", help="Directory for eval result JSON/MD files.")
    parser.add_argument("--limit", type=int, default=0, help="Run at most N cases.")
    parser.add_argument("--case-id", action="append", help="Run only selected case_id; can be repeated.")
    parser.add_argument("--category", action="append", help="Run only selected category; can be repeated.")
    parser.add_argument("--no-neo4j", action="store_true", help="Disable Neo4j for local eval.")
    parser.add_argument("--fresh-runtime", dest="reuse_runtime", action="store_false", help="Build a fresh runtime for every case.")
    parser.add_argument("--reuse-runtime", dest="reuse_runtime", action="store_true", help="Reuse one runtime for all cases.")
    parser.set_defaults(reuse_runtime=True)
    parser.add_argument("--disable-agent-metrics", action="store_true", help="Set MAIN_AGENT_AUTO_WRITE_METRICS=0 during eval.")
    parser.add_argument("--save-full-answers", action="store_true", help="Save full final answers in eval JSON; otherwise save excerpts.")
    parser.add_argument("--answer-excerpt-chars", type=int, default=1600)
    args = parser.parse_args()
    run_eval(args)


if __name__ == "__main__":
    main()
