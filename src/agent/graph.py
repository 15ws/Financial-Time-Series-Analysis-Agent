"""LangGraph StateGraph: deterministic tools, bounded retries, grounded prose."""

from __future__ import annotations

import json
import operator
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph

from src.anomaly_detector import detect_anomaly, summarize_anomalies
from src.charts import generate_charts
from src.finance_metrics import compute_indicators, stationarity_report, summarize_metrics
from src.findings import build_findings
from src.interpretation import build_local_interpretation, validate_interpretation
from src.market_data import load_market_data
from src.outputs import write_json, write_text
from src.planning import parse_analysis_request
from src.report import build_structured_report, write_report
from src.validation import failed_checks, validate_analysis_results

from .interpreter import build_interpretation_prompt, build_live_code_review_prompt, offline_responses
from .taskweaver_adapter import TaskWeaverAdapter, TaskWeaverTrace

MAX_ANOMALY_RETRIES = 2
MAX_INTERPRETATION_ATTEMPTS = 2
MAX_CODE_REVIEW_ATTEMPTS = 2


class AnalysisState(TypedDict, total=False):
    query: str
    csv_path: str
    output_dir: str
    offline: bool
    model_label: str
    spec: dict[str, Any]
    clean_df: pd.DataFrame
    enriched_df: pd.DataFrame
    detected_df: pd.DataFrame
    analysed_df: pd.DataFrame
    quality: dict[str, Any]
    metrics: dict[str, Any]
    stationarity: dict[str, Any]
    anomalies: dict[str, Any]
    findings: list[dict[str, Any]]
    validation_checks: list[dict[str, Any]]
    retry_count: int
    interpret_attempts: int
    grounding_retries: int
    interpretation_feedback: list[str]
    interpretation_issues: list[str]
    interpretation_history: Annotated[list[dict[str, Any]], operator.add]
    interpretation_mode: str
    grounding_passed: bool
    interpretation: dict[str, Any]
    tw_trace: dict[str, Any]
    verify_code: bool
    code_review_passed: bool
    code_review: dict[str, Any]
    interpretation_trace: dict[str, Any]
    failure_path: str
    chart_artifacts: list[dict[str, str]]
    report_path: str
    report_json_path: str
    generated_code_path: str
    status: str
    error: str
    failed_checks: list[dict[str, Any]]
    stage_logs: Annotated[list[dict[str, Any]], operator.add]


def _stage(node: str, message: str, **extra: Any) -> dict[str, Any]:
    return {"node": node, "message": message, **extra}


def build_analysis_graph(adapter: TaskWeaverAdapter, *, offline: bool = False) -> Any:
    """Compile the graph; ``adapter.chat`` is injectable for unit tests."""

    def plan_request(state: AnalysisState) -> dict[str, Any]:
        spec = parse_analysis_request(state["query"])
        return {
            "spec": spec,
            "retry_count": 0,
            "interpret_attempts": 0,
            "grounding_retries": 0,
            "interpretation_feedback": [],
            "interpretation_issues": [],
            "grounding_passed": False,
            "stage_logs": [
                _stage(
                    "plan_request",
                    "自然语言 → 分析规格",
                    lookback=spec["lookback"],
                    focus=spec["focus"],
                    contamination=spec["anomaly_contamination"],
                )
            ],
        }

    def load_and_validate(state: AnalysisState) -> dict[str, Any]:
        clean, quality = load_market_data(state["csv_path"])
        return {
            "clean_df": clean,
            "quality": quality,
            "stage_logs": [
                _stage(
                    "load_and_validate",
                    f"CSV 清洗完成：{quality['clean_rows']} 行",
                    warnings=len(quality["warnings"]),
                )
            ],
        }

    def calculate_metrics(state: AnalysisState) -> dict[str, Any]:
        spec = state["spec"]
        enriched = compute_indicators(state["clean_df"])
        metrics = summarize_metrics(enriched, spec["lookback"])
        window = enriched.tail(spec["lookback"])
        stationarity = stationarity_report(window["close"], window["daily_return"])
        return {
            "enriched_df": enriched,
            "metrics": metrics,
            "stationarity": stationarity,
            "stage_logs": [
                _stage(
                    "calculate_metrics",
                    "Pandas 指标、风险摘要与 ADF 完成",
                    rows=metrics["window"]["rows"],
                )
            ],
        }

    def detect_anomalies(state: AnalysisState) -> dict[str, Any]:
        spec = state["spec"]
        seed = int(spec["random_state"]) + int(state.get("retry_count", 0)) * 1009
        detected = detect_anomaly(
            state["enriched_df"],
            window=spec["lookback"],
            contamination=float(spec["anomaly_contamination"]),
            random_state=seed,
        )
        anomalies = summarize_anomalies(
            detected,
            spec["lookback"],
            float(spec["anomaly_contamination"]),
            random_state=seed,
        )
        return {
            "detected_df": detected,
            "analysed_df": detected.tail(spec["lookback"]).reset_index(drop=True),
            "anomalies": anomalies,
            "stage_logs": [
                _stage(
                    "detect_anomalies",
                    f"IsolationForest 完成：{anomalies['count']} 个异常标记",
                    random_state=seed,
                    retry=int(state.get("retry_count", 0)),
                )
            ],
        }

    def validate_results(state: AnalysisState) -> dict[str, Any]:
        checks = validate_analysis_results(
            state["metrics"],
            state["stationarity"],
            state["anomalies"],
            state["analysed_df"],
            state["spec"],
        )
        findings = build_findings(state["metrics"], state["stationarity"], state["anomalies"])
        return {
            "validation_checks": checks,
            "findings": findings,
            "stage_logs": [
                _stage(
                    "validate_results",
                    f"后端结果校验：{sum(c['passed'] for c in checks)}/{len(checks)} 通过",
                    failed=[c["name"] for c in failed_checks(checks)],
                )
            ],
        }

    def retry_anomalies(state: AnalysisState) -> dict[str, Any]:
        return {
            "retry_count": int(state.get("retry_count", 0)) + 1,
            "stage_logs": [
                _stage(
                    "retry_anomalies",
                    "异常数量不在后端允许区间，切换随机种子重跑",
                    next_retry=int(state.get("retry_count", 0)) + 1,
                )
            ],
        }

    def code_review(state: AnalysisState) -> dict[str, Any]:
        """Ask the live Planner to delegate a verification script to TaskWeaver.

        A SUCCESS verdict only counts when the same round also captured a real
        code block and printed execution result. The normal interpretation
        round runs afterwards, so its JSON reply never replaces this evidence.
        """

        prompt = build_live_code_review_prompt(
            state["csv_path"], state["metrics"], columns=list(state["clean_df"].columns)
        )
        attempts: list[dict[str, Any]] = []
        last_trace = TaskWeaverTrace()
        error = ""
        for attempt_no in range(1, MAX_CODE_REVIEW_ATTEMPTS + 1):
            try:
                summary = adapter.chat(prompt)
                trace = getattr(adapter, "last_trace", None) or TaskWeaverTrace()
                last_trace = trace
                outcome = trace.execution_outcome
                result_text = "\n".join(trace.execution_results)
                passed = outcome == "SUCCESS" and bool(trace.code_blocks) and bool(result_text.strip())
                attempts.append(
                    {
                        "attempt": attempt_no,
                        "passed": passed,
                        "execution_outcome": outcome,
                        "raw_execution_statuses": list(trace.execution_statuses),
                        "code_blocks": len(trace.code_blocks),
                        "round_id": trace.round_id,
                    }
                )
                if passed:
                    review = {
                        "passed": True,
                        "execution_outcome": outcome,
                        "attempt_count": attempt_no,
                        "round_id": trace.round_id,
                        "review_summary": summary[:4000],
                        "attempts": attempts,
                    }
                    return {
                        "tw_trace": last_trace.to_dict(),
                        "interpretation_trace": {},
                        "code_review": review,
                        "code_review_passed": True,
                        "stage_logs": [
                            _stage(
                                "code_review",
                                "在线 TaskWeaver CodeInterpreter 代码复核成功（SUCCESS）",
                                attempt=attempt_no,
                                execution_outcome=outcome,
                                code_blocks=len(trace.code_blocks),
                                round_id=trace.round_id,
                            )
                        ],
                    }
                error = (
                    "未捕获到可验证的成功执行"
                    f"（execution_outcome={outcome}，code_blocks={len(trace.code_blocks)}，"
                    f"execution_results={len(trace.execution_results)}）"
                )
            except Exception as exc:
                trace = getattr(adapter, "last_trace", None) or TaskWeaverTrace()
                last_trace = trace
                error = f"调用失败：{type(exc).__name__}: {exc}"
                attempts.append(
                    {
                        "attempt": attempt_no,
                        "passed": False,
                        "execution_outcome": trace.execution_outcome,
                        "raw_execution_statuses": list(trace.execution_statuses),
                        "code_blocks": len(trace.code_blocks),
                        "round_id": trace.round_id,
                        "error": error,
                    }
                )
            if attempt_no < MAX_CODE_REVIEW_ATTEMPTS:
                prompt = build_live_code_review_prompt(
                    state["csv_path"],
                    state["metrics"],
                    columns=list(state["clean_df"].columns),
                    repair_note=error,
                )

        review = {
            "passed": False,
            "execution_outcome": last_trace.execution_outcome,
            "attempt_count": len(attempts),
            "round_id": last_trace.round_id,
            "attempts": attempts,
        }
        out = Path(state["output_dir"])
        failure_path = out / "code_review_failure.json"
        payload = {
            "status": "code_review_failed",
            "query": state.get("query", ""),
            "error": error,
            "code_review": review,
            "taskweaver_trace": last_trace.to_dict(),
            "validation_checks": state.get("validation_checks", []),
            "stage_logs": state.get("stage_logs", []),
        }
        write_json(failure_path, payload)
        return {
            "status": "code_review_failed",
            "error": f"TaskWeaver 在线代码复核未成功：{error}",
            "code_review": review,
            "code_review_passed": False,
            "tw_trace": last_trace.to_dict(),
            "failure_path": str(failure_path),
            "stage_logs": [
                _stage(
                    "code_review",
                    "TaskWeaver 在线代码复核未成功，停止生成报告",
                    attempts=len(attempts),
                    execution_outcome=last_trace.execution_outcome,
                    error=error,
                )
            ],
        }

    def interpret(state: AnalysisState) -> dict[str, Any]:
        attempt = int(state.get("interpret_attempts", 0)) + 1
        feedback = list(state.get("interpretation_feedback", []))
        findings = state["findings"]
        prompt = build_interpretation_prompt(findings, state["spec"]["focus"])
        if feedback:
            # Keep the evidence on its original final line so the offline
            # responder can parse it, while the real Planner sees the repair
            # instruction as part of its user message.
            preamble, evidence_line = prompt.split("\n", 1)
            prompt = (
                preamble
                + " 上一次输出未通过后端校验。请逐条修正以下问题并完整重新输出 JSON："
                + "；".join(feedback)
                + "\n"
                + evidence_line
            )
        mode = "taskweaver_offline_mock" if offline else "taskweaver_live_model"
        issues: list[str] = []
        raw = ""
        trace: TaskWeaverTrace | None = None
        error_note = ""
        try:
            if offline:
                replies = offline_responses(
                    prompt,
                    feedback,
                    csv_path=state["csv_path"],
                    metrics=state["metrics"],
                    anomalies=state["anomalies"],
                )
                raw = adapter.chat(prompt, offline_responses=replies)
            else:
                raw = adapter.chat(prompt)
            trace = getattr(adapter, "last_trace", None)
        except Exception as exc:
            # In an offline demo TaskWeaver may not be installed. Preserve the
            # numeric outputs and clearly label that sandbox execution did not
            # happen. Live failures are retried like invalid model output.
            if offline:
                payload = build_local_interpretation(findings, state["spec"]["focus"])
                raw = json.dumps(payload, ensure_ascii=False)
                mode = "local_template_fallback_no_taskweaver"
                error_note = f"{type(exc).__name__}: {exc}"
            else:
                issues = [f"TaskWeaver 调用失败（{type(exc).__name__}）：{exc}"]

        parsed = None
        if not issues:
            parsed, issues = validate_interpretation(raw, findings)
        separate_code_review = bool(state.get("verify_code")) and not offline
        trace_dict = trace.to_dict() if trace is not None else TaskWeaverTrace().to_dict()
        history = {
            "attempt": attempt,
            "passed": parsed is not None and not issues,
            "issues": issues,
            "mode": mode,
            **({"adapter_error": error_note} if error_note else {}),
        }
        update: dict[str, Any] = {
            "interpret_attempts": attempt,
            "interpretation_issues": issues,
            "interpretation_feedback": issues,
            "interpretation_history": [history],
            "tw_trace": state.get("tw_trace", trace_dict) if separate_code_review else trace_dict,
            "model_label": state.get("model_label", "unknown"),
            "stage_logs": [
                _stage(
                    "interpret",
                    "TaskWeaver 解读通过结构与 grounding 校验"
                    if parsed is not None and not issues
                    else "TaskWeaver 解读未通过校验",
                    attempt=attempt,
                    issues=len(issues),
                )
            ],
        }
        if separate_code_review:
            update["interpretation_trace"] = trace_dict
        if error_note:
            update["model_label"] = f"offline-fallback ({state.get('model_label', 'unknown')})"
        if parsed is not None and not issues:
            update.update(
                {
                    "interpretation": parsed.model_dump(),
                    "interpretation_mode": mode,
                    "grounding_passed": True,
                    "interpretation_feedback": [],
                    "stage_logs": update["stage_logs"]
                    + ([_stage("offline_fallback", "TaskWeaver 不可用，使用本地模板", detail=error_note)] if error_note else []),
                }
            )
        else:
            update["interpretation_mode"] = mode
            update["grounding_passed"] = False
        return update

    def retry_interpretation(state: AnalysisState) -> dict[str, Any]:
        return {
            "grounding_retries": int(state.get("grounding_retries", 0)) + 1,
            "stage_logs": [
                _stage(
                    "retry_interpretation",
                    "将 grounding 失败原因反馈给 TaskWeaver，重新生成解读",
                    issues=state.get("interpretation_issues", []),
                )
            ],
        }

    def fallback_interpretation(state: AnalysisState) -> dict[str, Any]:
        payload = build_local_interpretation(state["findings"], state["spec"]["focus"])
        parsed, issues = validate_interpretation(payload, state["findings"])
        if parsed is None:
            raise RuntimeError("本地模板未通过 grounding 校验：" + "；".join(issues))
        return {
            "interpretation": parsed.model_dump(),
            "interpretation_mode": "validated_template_fallback",
            "grounding_passed": True,
            "interpretation_feedback": [],
            "stage_logs": [
                _stage(
                    "fallback_interpretation",
                    "模型解读连续未通过校验，回退到确定性模板并再次校验",
                    prior_issues=len(state.get("interpretation_issues", [])),
                )
            ],
        }

    def generate_charts_node(state: AnalysisState) -> dict[str, Any]:
        artifacts = generate_charts(
            state["detected_df"],
            state["anomalies"],
            int(state["spec"]["lookback"]),
            Path(state["output_dir"]),
        )
        return {
            "chart_artifacts": artifacts,
            "stage_logs": [_stage("generate_charts", f"生成 {len(artifacts)} 张 PNG 图表")],
        }

    def write_report_node(state: AnalysisState) -> dict[str, Any]:
        out = Path(state["output_dir"])
        trace = state.get("tw_trace", {})
        code_path = ""
        code_blocks = trace.get("code_blocks", [])
        if code_blocks:
            saved = out / "generated_analysis.py"
            write_text(saved, code_blocks[-1])
            code_path = str(saved)
        report = build_structured_report(state)
        json_path, md_path = write_report(report, out)
        return {
            "report_path": str(md_path),
            "report_json_path": str(json_path),
            "generated_code_path": code_path,
            "status": "passed",
            "stage_logs": [_stage("write_report", "结构化报告与 Markdown 已输出")],
        }

    def validation_failed(state: AnalysisState) -> dict[str, Any]:
        out = Path(state["output_dir"])
        bad = failed_checks(state.get("validation_checks", []))
        payload = {
            "status": "validation_failed",
            "query": state.get("query", ""),
            "failed_checks": bad,
            "retry_count": state.get("retry_count", 0),
            "metrics": state.get("metrics"),
            "anomalies": state.get("anomalies"),
            "stage_logs": state.get("stage_logs", []),
        }
        write_json(out / "validation_failure.json", payload)
        return {
            "status": "validation_failed",
            "error": "；".join(c["message"] for c in bad),
            "failed_checks": bad,
            "stage_logs": [_stage("validation_failed", "校验失败且无法/已达重试上限，停止生成报告")],
        }

    def route_validation(state: AnalysisState) -> Literal["retry", "code_review", "interpret", "failed"]:
        bad = failed_checks(state.get("validation_checks", []))
        if not bad:
            if state.get("verify_code") and not offline:
                return "code_review"
            return "interpret"
        if all(c.get("retryable") for c in bad) and int(state.get("retry_count", 0)) < MAX_ANOMALY_RETRIES:
            return "retry"
        return "failed"

    def route_code_review(state: AnalysisState) -> Literal["interpret", "failed"]:
        return "interpret" if state.get("code_review_passed") else "failed"

    def route_interpretation(state: AnalysisState) -> Literal["charts", "retry", "fallback"]:
        if state.get("grounding_passed"):
            return "charts"
        if int(state.get("interpret_attempts", 0)) < MAX_INTERPRETATION_ATTEMPTS:
            return "retry"
        return "fallback"

    graph = StateGraph(AnalysisState)
    graph.add_node("plan_request", plan_request)
    graph.add_node("load_and_validate", load_and_validate)
    graph.add_node("calculate_metrics", calculate_metrics)
    graph.add_node("detect_anomalies", detect_anomalies)
    graph.add_node("validate_results", validate_results)
    graph.add_node("retry_anomalies", retry_anomalies)
    graph.add_node("code_review", code_review)
    graph.add_node("interpret", interpret)
    graph.add_node("retry_interpretation", retry_interpretation)
    graph.add_node("fallback_interpretation", fallback_interpretation)
    graph.add_node("generate_charts", generate_charts_node)
    graph.add_node("write_report", write_report_node)
    graph.add_node("validation_failed", validation_failed)
    graph.add_edge(START, "plan_request")
    graph.add_edge("plan_request", "load_and_validate")
    graph.add_edge("load_and_validate", "calculate_metrics")
    graph.add_edge("calculate_metrics", "detect_anomalies")
    graph.add_edge("detect_anomalies", "validate_results")
    graph.add_conditional_edges(
        "validate_results",
        route_validation,
        {
            "retry": "retry_anomalies",
            "code_review": "code_review",
            "interpret": "interpret",
            "failed": "validation_failed",
        },
    )
    graph.add_edge("retry_anomalies", "detect_anomalies")
    graph.add_conditional_edges(
        "code_review", route_code_review, {"interpret": "interpret", "failed": END}
    )
    graph.add_conditional_edges(
        "interpret",
        route_interpretation,
        {"charts": "generate_charts", "retry": "retry_interpretation", "fallback": "fallback_interpretation"},
    )
    graph.add_edge("retry_interpretation", "interpret")
    graph.add_edge("fallback_interpretation", "generate_charts")
    graph.add_edge("generate_charts", "write_report")
    graph.add_edge("write_report", END)
    graph.add_edge("validation_failed", END)
    return graph.compile()
