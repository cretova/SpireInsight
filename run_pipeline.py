"""Run pipeline entrypoint for the STS2 public-opinion QA system.

Place this file in your project root, next to .env and config/settings.py.
It is both:
1) a local CLI smoke-test entrypoint; and
2) a reusable runtime builder for a future FastAPI/Flask backend.

External callers should call main_agent.run(question), not AnalyzeAgent directly.
"""

from __future__ import annotations

import time
import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Dict, Any, List


# Make sure project root is importable when running `python run_pipeline.py`.
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Import settings first. config/settings.py should call load_dotenv(...), so the
# following agent modules can read os.getenv(...) safely during initialization.
from config import settings  # noqa: E402

from agents.search_agent.steam_search_agent import SteamReviewSearchAgent  # noqa: E402
from agents.analyze_agent.neo4j_search import Neo4jSearchTool  # noqa: E402
from agents.analyze_agent.analyze_agent import AnalyzeAgent  # noqa: E402
from agents.main_agent.memory_store import ShortConversationMemoryStore  # noqa: E402

try:  # noqa: E402
    # Recommended after replacing main_agent.py with the checked version.
    from agents.main_agent.main_agent import MainAgent  # type: ignore
except ImportError:  # noqa: E402
    # Compatibility with your older file where the class is named MainOrchestratorAgent.
    from agents.main_agent.main_agent import MainOrchestratorAgent as MainAgent  # type: ignore


@dataclass
class AgentRuntime:
    """Container for all long-lived runtime objects."""

    search_agent: SteamReviewSearchAgent
    neo4j_driver: Optional[Neo4jSearchTool]
    analyze_agent: AnalyzeAgent
    main_agent: MainAgent
    timing_ledger: Dict[str, Any]

    def close(self) -> None:
        """Close external resources owned by the runtime."""
        if self.neo4j_driver is not None and hasattr(self.neo4j_driver, "close"):
            self.neo4j_driver.close()


def _require_basic_env() -> None:
    """Fail early for keys that are always required by this pipeline."""
    # DeepSeek is used by MainAgent, AnalyzeAgent, CheckAgent, and SearchAgent.
    if hasattr(settings, "require_env"):
        settings.require_env("DEEPSEEK_API_KEY", getattr(settings, "DEEPSEEK_API_KEY", None))
    elif not getattr(settings, "DEEPSEEK_API_KEY", None):
        raise RuntimeError("缺少 DEEPSEEK_API_KEY，请在 .env 或系统环境变量中配置。")
    
def _elapsed(start_time: float) -> float:
    return round(time.perf_counter() - start_time, 3)


def _print_pipeline_timing(timing_ledger: Dict[str, Any]) -> None:
    print("\n" + "=" * 60)
    print("⏱️ PIPELINE TIMING SUMMARY")
    print("=" * 60)

    init = timing_ledger.get("initialization", {})
    pipeline = timing_ledger.get("pipeline", {})

    print("\n[Initialization]")
    for name, payload in init.items():
        if name == "total_seconds":
            continue
        if isinstance(payload, dict):
            print(
                f"- {name}: {payload.get('seconds')}s "
                f"| status={payload.get('status')}"
                + (f" | note={payload.get('note')}" if payload.get("note") else "")
            )

    if "total_seconds" in init:
        print(f"- initialization_total: {init['total_seconds']}s")

    print("\n[Pipeline]")
    for key, value in pipeline.items():
        print(f"- {key}: {value}s" if isinstance(value, (int, float)) else f"- {key}: {value}")

    print("=" * 60 + "\n")



def _print_last_run_metrics(runtime: AgentRuntime) -> None:
    """Print the last MainAgent metrics summary if available."""
    try:
        metrics = getattr(runtime.main_agent, "last_run_metrics", None) or {}
        paths = getattr(runtime.main_agent, "last_metrics_paths", None) or {}
        if not metrics:
            return
        latency = metrics.get("latency", {}) or {}
        tool_acc = metrics.get("tool_accuracy", {}) or {}
        evidence = metrics.get("evidence_judge", {}) or {}
        cost = metrics.get("cost", {}) or {}
        print("\n" + "=" * 60)
        print("📊 RUN METRICS SUMMARY")
        print("=" * 60)
        print(f"- run_id: {metrics.get('run_id')}")
        print(f"- end_to_end_success: {metrics.get('end_to_end_success')}")
        print(f"- final_status: {metrics.get('final_status')}")
        print(f"- intent_type: {metrics.get('intent_type')}")
        print(f"- latency_seconds: {latency.get('total_seconds') or latency.get('main_agent_run_seconds')}")
        print(f"- tool_call_accuracy: {tool_acc.get('tool_call_accuracy')}")
        print(f"- evidence_judge_before_aggregation: {evidence.get('evidence_judge_before_aggregation')}")
        print(f"- estimated_cost_usd: {cost.get('llm_cost_usd')}")
        if paths.get("jsonl_path"):
            print(f"- metrics_jsonl: {paths.get('jsonl_path')}")
        print("=" * 60 + "\n")
    except Exception as exc:
        print(f"⚠️ [RunMetrics] 打印指标摘要失败: {exc}")


def _write_pipeline_failure_metrics(
    *,
    question: str,
    runtime: Optional[AgentRuntime],
    timing_ledger: Dict[str, Any],
    error: BaseException,
    elapsed_seconds: float,
) -> None:
    """Best-effort metrics for failures outside MainAgent.run."""
    try:
        from agents.metrics.metrics_collector import collect_run_metrics
        from agents.metrics.metrics_writer import write_run_metrics

        main_agent = runtime.main_agent if runtime is not None else None
        analyze_agent = runtime.analyze_agent if runtime is not None else None
        # If MainAgent already wrote metrics for the same exception, avoid duplicate pipeline rows.
        if main_agent is not None and getattr(main_agent, "last_run_metrics", None):
            return
        metrics = collect_run_metrics(
            user_query=question,
            final_answer="",
            final_status="failed",
            main_agent=main_agent,
            analyze_agent=analyze_agent,
            pipeline_timing_ledger=timing_ledger,
            run_seconds=elapsed_seconds,
            error=error,
            extra={"metrics_source": "run_pipeline.failure"},
        )
        paths = write_run_metrics(metrics)
        print(f"📊 [RunMetrics] 失败运行指标已写入: {paths.get('jsonl_path')}")
    except Exception as exc:
        print(f"⚠️ [RunMetrics] 失败指标写入失败: {exc}")

def _select_short_memory_session(store: ShortConversationMemoryStore) -> Dict[str, Any]:
    sessions = store.list_sessions()
    print("\n" + "=" * 60)
    print("短记忆会话")
    print("=" * 60)
    print("0. 新建对话")
    for idx, session in enumerate(sessions[:3], 1):
        turns = session.get("turns", []) or []
        questions = [str(t.get("request") or "").strip() for t in turns if isinstance(t, dict)]
        history = " | ".join(q for q in questions if q)
        if len(history) > 180:
            history = history[:180] + "..."
        print(f"{idx}. {session.get('last_turn_at', '')}  {history or '（空会话）'}")
    choice = input("请选择会话（输入 0/1/2/3，q 退出）：").strip().lower()
    if choice in {"q", "quit", "exit"}:
        raise SystemExit(0)
    if choice in {"1", "2", "3"}:
        pos = int(choice) - 1
        if 0 <= pos < len(sessions):
            return sessions[pos]
    return store.create_session()


def _print_session_resume(session: Dict[str, Any]) -> None:
    turns = session.get("turns", []) or []
    if not turns:
        print("\n已进入新会话。")
        return
    last = turns[-1]
    print("\n" + "-" * 60)
    print("上次输入：")
    print(str(last.get("request") or "")[:1000])
    print("\n上次回答：")
    print(str(last.get("answer") or "")[:1600])
    print("-" * 60)


def _get_last_followups(session: Dict[str, Any]) -> List[str]:
    turns = session.get("turns", []) or []
    if not turns:
        return []
    last = turns[-1] if isinstance(turns[-1], dict) else {}
    return [str(x).strip() for x in (last.get("followup_questions") or []) if str(x).strip()][:3]


def _read_question_with_followups(followups: List[str]) -> str:
    if followups:
        print("\n可直接追问：")
        for idx, question in enumerate(followups, 1):
            print(f"{idx}. {question}")
        choice = input("请选择追问（1/2/3），0 自己提问，空行/q 退出：").strip().lower()
        if choice in {"", "q", "quit", "exit"}:
            return ""
        if choice in {"1", "2", "3"}:
            pos = int(choice) - 1
            if 0 <= pos < len(followups):
                return followups[pos]
        if choice != "0":
            return choice
    return input("请输入本轮问题（空行/q 退出）：").strip()


def _run_interactive_short_memory(args: argparse.Namespace) -> None:
    store = ShortConversationMemoryStore()
    pipeline_t0 = time.perf_counter()
    runtime: Optional[AgentRuntime] = None
    question = ""
    try:
        runtime = build_runtime(enable_neo4j=not args.no_neo4j)
        while True:
            session = _select_short_memory_session(store)
            _print_session_resume(session)
            question = input("请输入本轮问题（空行/q 退出）：").strip()
            if not question or question.lower() in {"q", "quit", "exit"}:
                break
            runtime.main_agent.bind_short_memory_session(store, str(session.get("session_id") or ""))
            run_t0 = time.perf_counter()
            final_answer = runtime.main_agent.run(question)
            runtime.timing_ledger["pipeline"]["main_agent_run_seconds"] = _elapsed(run_t0)
            runtime.timing_ledger["pipeline"]["total_seconds_before_close"] = _elapsed(pipeline_t0)

            print("\n" + "=" * 24 + " 最终回答 " + "=" * 24)
            print(final_answer)
            _print_last_run_metrics(runtime)
    except Exception as exc:
        ledger = runtime.timing_ledger if runtime is not None else {"pipeline": {}}
        ledger.setdefault("pipeline", {})["total_seconds_before_close"] = _elapsed(pipeline_t0)
        _write_pipeline_failure_metrics(
            question=question,
            runtime=runtime,
            timing_ledger=ledger,
            error=exc,
            elapsed_seconds=_elapsed(pipeline_t0),
        )
        raise
    finally:
        if runtime is not None:
            close_t0 = time.perf_counter()
            runtime.close()
            runtime.timing_ledger["pipeline"]["close_seconds"] = _elapsed(close_t0)
            runtime.timing_ledger["pipeline"]["total_seconds_including_close"] = _elapsed(pipeline_t0)
            _print_pipeline_timing(runtime.timing_ledger)


def _run_interactive_short_memory(args: argparse.Namespace) -> None:
    store = ShortConversationMemoryStore()
    pipeline_t0 = time.perf_counter()
    runtime: Optional[AgentRuntime] = None
    question = ""
    try:
        runtime = build_runtime(enable_neo4j=not args.no_neo4j)
        while True:
            session = _select_short_memory_session(store)
            _print_session_resume(session)
            question = _read_question_with_followups(_get_last_followups(session))
            if not question or question.lower() in {"q", "quit", "exit"}:
                break
            runtime.main_agent.bind_short_memory_session(store, str(session.get("session_id") or ""))
            run_t0 = time.perf_counter()
            final_answer = runtime.main_agent.run(question)
            runtime.timing_ledger["pipeline"]["main_agent_run_seconds"] = _elapsed(run_t0)
            runtime.timing_ledger["pipeline"]["total_seconds_before_close"] = _elapsed(pipeline_t0)

            print("\n" + "=" * 24 + " 最终回答 " + "=" * 24)
            print(final_answer)
            _print_last_run_metrics(runtime)
    except Exception as exc:
        ledger = runtime.timing_ledger if runtime is not None else {"pipeline": {}}
        ledger.setdefault("pipeline", {})["total_seconds_before_close"] = _elapsed(pipeline_t0)
        _write_pipeline_failure_metrics(
            question=question,
            runtime=runtime,
            timing_ledger=ledger,
            error=exc,
            elapsed_seconds=_elapsed(pipeline_t0),
        )
        raise
    finally:
        if runtime is not None:
            close_t0 = time.perf_counter()
            runtime.close()
            runtime.timing_ledger["pipeline"]["close_seconds"] = _elapsed(close_t0)
            runtime.timing_ledger["pipeline"]["total_seconds_including_close"] = _elapsed(pipeline_t0)
            _print_pipeline_timing(runtime.timing_ledger)


def build_runtime(enable_neo4j: bool = True) -> AgentRuntime:
    """Create and wire all agents.

    Args:
        enable_neo4j: Set False for local debugging when Neo4j is unavailable.

    Returns:
        AgentRuntime containing search_agent, neo4j_driver, analyze_agent, main_agent.
    """
    build_t0 = time.perf_counter()

    timing_ledger: Dict[str, Any] = {
        "initialization": {},
        "pipeline": {},
    }

    _require_basic_env()

    # -------------------------------------------------
    # 1. SteamReviewSearchAgent 初始化计时
    # -------------------------------------------------
    t0 = time.perf_counter()
    search_agent = SteamReviewSearchAgent()
    timing_ledger["initialization"]["SteamReviewSearchAgent"] = {
        "seconds": _elapsed(t0),
        "status": "success",
    }
    print(f"⏱️ [Timing] SteamReviewSearchAgent 初始化: {timing_ledger['initialization']['SteamReviewSearchAgent']['seconds']}s")

    # -------------------------------------------------
    # 2. Neo4jSearchTool 初始化计时
    # -------------------------------------------------
    neo4j_driver: Optional[Neo4jSearchTool] = None

    if enable_neo4j:
        t0 = time.perf_counter()
        try:
            neo4j_driver = Neo4jSearchTool()

            # 如果你的 Neo4jSearchTool 内部失败后会 self.driver=None，这里可以识别为 degraded。
            neo4j_connected = getattr(neo4j_driver, "driver", None) is not None

            timing_ledger["initialization"]["Neo4jSearchTool"] = {
                "seconds": _elapsed(t0),
                "status": "success" if neo4j_connected else "degraded_or_disconnected",
                "note": "driver exists" if neo4j_connected else "driver is None or unavailable",
            }

        except Exception as exc:
            neo4j_driver = None
            timing_ledger["initialization"]["Neo4jSearchTool"] = {
                "seconds": _elapsed(t0),
                "status": "error",
                "note": str(exc),
            }
            print(f"⚠️ [Neo4j 初始化失败] 已降级为 neo4j_driver=None: {exc}")

            # 如果你希望 Neo4j 失败就直接中断，把上一行保留并打开下面这句：
            # raise

    else:
        timing_ledger["initialization"]["Neo4jSearchTool"] = {
            "seconds": 0.0,
            "status": "disabled",
            "note": "--no-neo4j enabled",
        }

    print(
        f"⏱️ [Timing] Neo4jSearchTool 初始化: "
        f"{timing_ledger['initialization']['Neo4jSearchTool']['seconds']}s "
        f"| status={timing_ledger['initialization']['Neo4jSearchTool']['status']}"
    )

    # -------------------------------------------------
    # 3. AnalyzeAgent 初始化计时
    # -------------------------------------------------
    t0 = time.perf_counter()
    analyze_agent = AnalyzeAgent(
        search_agent_instance=search_agent,
        neo4j_driver=neo4j_driver,
    )
    timing_ledger["initialization"]["AnalyzeAgent"] = {
        "seconds": _elapsed(t0),
        "status": "success",
    }
    print(f"⏱️ [Timing] AnalyzeAgent 初始化: {timing_ledger['initialization']['AnalyzeAgent']['seconds']}s")

    # 把 run_pipeline 的初始化计时同步给 AnalyzeAgent，方便后续日志/缓存里统一查看。
    try:
        analyze_agent.runtime_dataframe_cache["pipeline_timing_ledger"] = timing_ledger
    except Exception:
        pass

    # -------------------------------------------------
    # 4. MainAgent 初始化计时
    # -------------------------------------------------
    t0 = time.perf_counter()
    try:
        main_agent = MainAgent(
            search_agent_instance=search_agent,
            neo4j_driver=neo4j_driver,
            analyze_agent_instance=analyze_agent,
        )
        main_agent_init_mode = "with_analyze_agent_instance"
    except TypeError:
        main_agent = MainAgent(
            search_agent_instance=search_agent,
            neo4j_driver=neo4j_driver,
        )
        main_agent_init_mode = "legacy_without_analyze_agent_instance"

    timing_ledger["initialization"]["MainAgent"] = {
        "seconds": _elapsed(t0),
        "status": "success",
        "note": main_agent_init_mode,
    }
    print(
        f"⏱️ [Timing] MainAgent 初始化: "
        f"{timing_ledger['initialization']['MainAgent']['seconds']}s "
        f"| mode={main_agent_init_mode}"
    )

    try:
        main_agent.pipeline_timing_ledger = timing_ledger
    except Exception:
        pass

    timing_ledger["initialization"]["total_seconds"] = _elapsed(build_t0)

    print(f"⏱️ [Timing] Runtime 总初始化: {timing_ledger['initialization']['total_seconds']}s")

    return AgentRuntime(
        search_agent=search_agent,
        neo4j_driver=neo4j_driver,
        analyze_agent=analyze_agent,
        main_agent=main_agent,
        timing_ledger=timing_ledger,
    )


def ask(question: str, enable_neo4j: bool = True) -> str:
    """One-shot helper for CLI tests or simple scripts."""
    pipeline_t0 = time.perf_counter()
    runtime: Optional[AgentRuntime] = None

    try:
        runtime = build_runtime(enable_neo4j=enable_neo4j)

        run_t0 = time.perf_counter()
        answer = runtime.main_agent.run(question)
        runtime.timing_ledger["pipeline"]["main_agent_run_seconds"] = _elapsed(run_t0)

        runtime.timing_ledger["pipeline"]["total_seconds_before_close"] = _elapsed(pipeline_t0)

        _print_pipeline_timing(runtime.timing_ledger)
        _print_last_run_metrics(runtime)

        return answer

    except Exception as exc:
        ledger = runtime.timing_ledger if runtime is not None else {"pipeline": {}}
        ledger.setdefault("pipeline", {})["total_seconds_before_close"] = _elapsed(pipeline_t0)
        _write_pipeline_failure_metrics(
            question=question,
            runtime=runtime,
            timing_ledger=ledger,
            error=exc,
            elapsed_seconds=_elapsed(pipeline_t0),
        )
        raise

    finally:
        if runtime is not None:
            close_t0 = time.perf_counter()
            runtime.close()
            runtime.timing_ledger["pipeline"]["close_seconds"] = _elapsed(close_t0)
            runtime.timing_ledger["pipeline"]["total_seconds_including_close"] = _elapsed(pipeline_t0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the STS2 public-opinion QA agent pipeline.")
    parser.add_argument("question", nargs="*", help="用户问题；不传则进入交互输入。")
    parser.add_argument("--no-neo4j", action="store_true", help="本地调试时禁用 Neo4j 注入。")
    args = parser.parse_args()

    question = " ".join(args.question).strip()
    if not question:
        _run_interactive_short_memory(args)
        return
    if not question:
        question = input("请输入问题：").strip()

    if not question:
        raise SystemExit("问题为空，已退出。")

    pipeline_t0 = time.perf_counter()
    runtime: Optional[AgentRuntime] = None

    try:
        runtime = build_runtime(enable_neo4j=not args.no_neo4j)

        run_t0 = time.perf_counter()
        final_answer = runtime.main_agent.run(question)
        runtime.timing_ledger["pipeline"]["main_agent_run_seconds"] = _elapsed(run_t0)

        runtime.timing_ledger["pipeline"]["total_seconds_before_close"] = _elapsed(pipeline_t0)

        print("\n" + "=" * 24 + " 最终回答 " + "=" * 24)
        print(final_answer)
        _print_last_run_metrics(runtime)

    except Exception as exc:
        ledger = runtime.timing_ledger if runtime is not None else {"pipeline": {}}
        ledger.setdefault("pipeline", {})["total_seconds_before_close"] = _elapsed(pipeline_t0)
        _write_pipeline_failure_metrics(
            question=question,
            runtime=runtime,
            timing_ledger=ledger,
            error=exc,
            elapsed_seconds=_elapsed(pipeline_t0),
        )
        raise

    finally:
        if runtime is not None:
            close_t0 = time.perf_counter()
            runtime.close()
            runtime.timing_ledger["pipeline"]["close_seconds"] = _elapsed(close_t0)
            runtime.timing_ledger["pipeline"]["total_seconds_including_close"] = _elapsed(pipeline_t0)

            _print_pipeline_timing(runtime.timing_ledger)


if __name__ == "__main__":
    main()
