from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from src.agent import graph as graph_module
from src.agent.runner import run_analysis
from src.agent.taskweaver_adapter import TaskWeaverTrace
from src.config import PROJECT_ROOT
from src.interpretation import build_local_interpretation

CSV = PROJECT_ROOT / "data" / "raw" / "stock_daily.csv"
QUERY = "复盘最近120个交易日，重点看均线趋势、动量、风险、ADF、异常和成交量。"


def _valid_reply_from_prompt(prompt: str) -> str:
    envelope = json.loads(prompt.split("\n", 1)[1])
    mapping = {label: key for key, label in {
        "trend": "价格趋势", "momentum": "动量", "risk": "风险收益",
        "stationarity": "平稳性", "anomaly": "异常点", "volume": "成交量",
    }.items()}
    focus = [mapping[label] for label in envelope["focus_labels"]]
    return json.dumps(build_local_interpretation(envelope["evidence"], focus), ensure_ascii=False)


class FakeTaskWeaver:
    def __init__(self, replies=None, *, raise_error=False):
        self.replies = replies
        self.calls = 0
        self.prompts: list[str] = []
        self.raise_error = raise_error
        self.last_trace = TaskWeaverTrace()

    def chat(self, prompt: str, offline_responses=None) -> str:
        self.prompts.append(prompt)
        self.last_trace = TaskWeaverTrace(
            round_id="test-round",
            code_blocks=["print('independent pandas cross-check')"],
            execution_statuses=["success"],
            execution_results=["independent pandas cross-check"],
        )
        self.calls += 1
        if self.raise_error:
            raise RuntimeError("intentional adapter outage")
        if self.replies is not None:
            item = self.replies[min(self.calls - 1, len(self.replies) - 1)]
            return item(prompt) if callable(item) else item
        return _valid_reply_from_prompt(prompt)

    def close(self):
        pass


def _run(tmp_path: Path, adapter: FakeTaskWeaver, query: str = QUERY, run_dir: Path | None = None):
    return run_analysis(query, CSV, tmp_path, offline=True, adapter=adapter, run_dir=run_dir)


def test_full_graph_outputs_validated_report_charts_and_code(tmp_path):
    adapter = FakeTaskWeaver()
    result = _run(tmp_path, adapter)
    assert result["status"] == "passed"
    assert result["grounding_passed"] is True
    assert result["interpretation_mode"] == "taskweaver_offline_mock"
    assert adapter.calls == 1
    assert len(result["chart_artifacts"]) == 3
    for artifact in result["chart_artifacts"]:
        path = Path(result["output_dir"]) / artifact["path"]
        assert path.exists() and path.read_bytes().startswith(b"\x89PNG")
    assert Path(result["report_path"]).exists()
    assert Path(result["generated_code_path"]).exists()
    report = json.loads(Path(result["report_json_path"]).read_text(encoding="utf-8"))
    assert report["status"] == "passed"
    assert report["interpretation"]["headline"]
    assert report["provenance"]["taskweaver_trace"]["execution_statuses"] == ["success"]
    assert report["provenance"]["retry_counts"] == {"anomaly_retries": 0, "grounding_retries": 0, "interpretation_attempts": 1}
    assert [entry["node"] for entry in result["stage_logs"]] == [
        "plan_request", "load_and_validate", "calculate_metrics",
        "detect_anomalies", "validate_results", "interpret",
        "generate_charts", "write_report",
    ]
    assert (Path(result["output_dir"]) / "trace.json").exists()


def test_grounding_retry_then_success(tmp_path):
    invalid = None
    def first(p):
        nonlocal invalid
        invalid = json.loads(_valid_reply_from_prompt(p))
        invalid["summary"] += " 预测明天收益 876543.21%。"
        return json.dumps(invalid, ensure_ascii=False)
    adapter = FakeTaskWeaver([first, _valid_reply_from_prompt])
    result = _run(tmp_path, adapter)
    assert result["status"] == "passed"
    assert result["interpretation_mode"] == "taskweaver_offline_mock"
    assert result["grounding_passed"] is True
    assert result["interpret_attempts"] == 2 and adapter.calls == 2
    assert result["grounding_retries"] == 1
    assert result["interpretation_history"][0]["passed"] is False
    assert result["interpretation_issues"] == []
    assert "876543.21" in adapter.prompts[1]


def test_repeated_bad_grounding_uses_labeled_validated_fallback(tmp_path):
    def bad(p):
        payload = json.loads(_valid_reply_from_prompt(p))
        payload["headline"] = "虚构增长 123456.78%"
        return json.dumps(payload, ensure_ascii=False)
    adapter = FakeTaskWeaver([bad, bad])
    result = _run(tmp_path, adapter)
    assert result["status"] == "passed"
    assert result["interpretation_mode"] == "validated_template_fallback"
    assert adapter.calls == 2
    assert result["interpret_attempts"] == 2 and result["grounding_retries"] == 1
    assert result["interpretation_history"][-1]["passed"] is False
    assert result["interpretation"]["methodology_note"].startswith("离线规则模板")


def test_adapter_unavailable_is_transparent_offline_fallback(tmp_path):
    result = _run(tmp_path, FakeTaskWeaver(raise_error=True))
    assert result["status"] == "passed"
    assert result["interpretation_mode"] == "local_template_fallback_no_taskweaver"
    assert result["tw_trace"]["code_blocks"] == []
    assert result["interpretation_history"][0]["adapter_error"]
    report = (Path(result["output_dir"]) / "report.md").read_text(encoding="utf-8")
    assert "local_template_fallback_no_taskweaver" in report


def test_anomaly_count_retry_and_exhaustion(tmp_path, monkeypatch):
    original = graph_module.summarize_anomalies
    seen_anomaly = []
    calls = {"detector": 0}
    actual_detect = graph_module.detect_anomaly

    def count_detector(*args, **kwargs):
        calls["detector"] += 1
        return actual_detect(*args, **kwargs)

    def wrong_once(*args, **kwargs):
        seen_anomaly.append(True)
        value = original(*args, **kwargs)
        if len(seen_anomaly) == 1:
            value = {**value, "count": 999}
        return value

    monkeypatch.setattr(graph_module, "detect_anomaly", count_detector)
    monkeypatch.setattr(graph_module, "summarize_anomalies", wrong_once)
    result = _run(tmp_path, FakeTaskWeaver(), run_dir=tmp_path / "one-retry")
    assert result["status"] == "passed"
    assert calls["detector"] == 2 and result["retry_count"] == 1
    nodes = [item["node"] for item in result["stage_logs"]]
    assert nodes.count("detect_anomalies") == 2 and nodes.count("retry_anomalies") == 1

    def always_wrong(*args, **kwargs):
        return {**original(*args, **kwargs), "count": 999}

    monkeypatch.setattr(graph_module, "summarize_anomalies", always_wrong)
    calls["detector"] = 0
    failed = _run(tmp_path, FakeTaskWeaver(), run_dir=tmp_path / "exhausted")
    assert failed["status"] == "validation_failed"
    assert calls["detector"] == 3 and failed["retry_count"] == 2
    assert failed["failed_checks"][0]["name"] == "anomaly_count_range"
    assert "异常数量 999" in failed["error"]
    assert not (tmp_path / "exhausted" / "report.md").exists()
    assert (tmp_path / "exhausted" / "validation_failure.json").exists()


def test_nonretryable_metric_failure_does_not_retry(tmp_path, monkeypatch):
    original = graph_module.summarize_metrics
    monkeypatch.setattr(graph_module, "summarize_metrics", lambda *a, **k: (lambda m: {**m, "risk": {**m["risk"], "max_drawdown_pct": 25.0}})(original(*a, **k)))
    result = _run(tmp_path, FakeTaskWeaver())
    assert result["status"] == "validation_failed"
    assert result["retry_count"] == 0
    assert result["failed_checks"][0]["name"] == "drawdown_range"
    assert "最大回撤必须" in result["error"]
    assert not (Path(result["output_dir"]) / "report.json").exists()


def test_online_adapter_errors_consume_bounded_retries(tmp_path):
    adapter = FakeTaskWeaver(raise_error=True)
    result = run_analysis(QUERY, CSV, tmp_path, offline=False, adapter=adapter)
    assert result["status"] == "passed"
    assert adapter.calls == 2
    assert result["interpret_attempts"] == 2 and result["grounding_retries"] == 1
    assert result["interpretation_mode"] == "validated_template_fallback"
    assert any("TaskWeaver 调用失败" in item for item in result["interpretation_issues"])


class LiveCodeReviewFake:
    """Route the verification prompt to real-style traces, then answer as the Planner."""

    def __init__(self, review_outcomes):
        self.review_outcomes = review_outcomes
        self.calls = 0
        self.review_calls = 0
        self.prompts: list[str] = []
        self.last_trace = TaskWeaverTrace()

    def chat(self, prompt: str, offline_responses=None) -> str:
        self.prompts.append(prompt)
        self.calls += 1
        if prompt.startswith("你是金融时序分析 Agent 的代码复核规划器"):
            item = self.review_outcomes[min(self.review_calls, len(self.review_outcomes) - 1)]
            self.review_calls += 1
            if isinstance(item, BaseException):
                self.last_trace = TaskWeaverTrace()
                raise item
            self.last_trace = copy.deepcopy(item)
            return "已委派 CodeInterpreter；收到真实 SUCCESS 和实际打印结果，计算值与后端参考一致。"
        # The interpretation round gets its own trace. It must never overwrite
        # the evidence captured by the preceding CodeInterpreter round.
        self.last_trace = TaskWeaverTrace(round_id="interpretation-round", execution_statuses=["NONE"])
        return _valid_reply_from_prompt(prompt)

    def close(self):
        pass


def _executed_review(round_id: str = "code-review-round") -> TaskWeaverTrace:
    return TaskWeaverTrace(
        round_id=round_id,
        code_blocks=["first draft missing columns", "print({'ma5': computed_ma5})"],
        execution_statuses=["NONE", "SUCCESS", "SUCCESS"],
        execution_results=[
            "No code is executed due to code generation failure.",
            "KeyError: missing columns",
            "Pandas review printed: MA5 etc.",
        ],
    )


def _run_live(tmp_path: Path, adapter: LiveCodeReviewFake):
    return run_analysis(QUERY, CSV, tmp_path, offline=False, adapter=adapter, verify_code=True)


def test_live_verify_code_triggers_code_interpreter_and_keeps_primary_trace(tmp_path):
    adapter = LiveCodeReviewFake([_executed_review()])
    result = _run_live(tmp_path, adapter)

    assert result["status"] == "passed"
    assert adapter.review_calls == 1 and adapter.calls == 2
    # First round is the explicit coding delegation; second round is the
    # ordinary evidence interpretation, not another chance to skip the check.
    assert adapter.prompts[0].startswith("你是金融时序分析 Agent 的代码复核规划器")
    assert "第一步必须 send_to=CodeInterpreter" in adapter.prompts[0]
    assert '["date", "close", "volume"]' in adapter.prompts[0]
    assert "不要假设有 open、high、low" in adapter.prompts[0]
    assert "close.pct_change(fill_method=None) * 100" in adapter.prompts[0]
    assert adapter.prompts[1].startswith("你是金融时序分析报告解读器")

    assert result["code_review"]["passed"] is True
    assert result["code_review"]["attempt_count"] == 1
    assert result["code_review"]["execution_outcome"] == "SUCCESS"
    assert result["code_review"]["round_id"] == "code-review-round"
    assert result["tw_trace"]["round_id"] == "code-review-round"
    assert result["tw_trace"]["execution_outcome"] == "SUCCESS"
    assert result["tw_trace"]["execution_statuses"] == ["NONE", "SUCCESS", "SUCCESS"]
    assert result["interpretation_trace"]["round_id"] == "interpretation-round"
    assert result["interpretation_trace"]["execution_outcome"] == "NOT_EXECUTED"
    nodes = [item["node"] for item in result["stage_logs"]]
    assert nodes.index("code_review") < nodes.index("interpret")
    assert nodes.count("code_review") == 1

    out = Path(result["output_dir"])
    code = Path(result["generated_code_path"]).read_text(encoding="utf-8")
    assert code == "print({'ma5': computed_ma5})"
    report = json.loads(Path(result["report_json_path"]).read_text(encoding="utf-8"))
    provenance = report["provenance"]
    assert provenance["code_review"]["passed"] is True
    assert provenance["taskweaver_trace"]["round_id"] == "code-review-round"
    assert provenance["taskweaver_interpretation_trace"]["round_id"] == "interpretation-round"
    assert any("SUCCESS 仅证明" in item for item in report["limitations"])
    trace = json.loads((out / "trace.json").read_text(encoding="utf-8"))
    assert trace["status"] == "passed"
    assert trace["code_review"]["execution_outcome"] == "SUCCESS"
    assert trace["taskweaver_trace"]["execution_outcome"] == "SUCCESS"
    assert trace["taskweaver_interpretation_trace"]["round_id"] == "interpretation-round"
    markdown = Path(result["report_path"]).read_text(encoding="utf-8")
    assert "**执行结论：SUCCESS**" in markdown
    assert "TaskWeaver 原始附件状态：NONE, SUCCESS, SUCCESS" in markdown
    assert "在线代码复核：通过；尝试 1 次" in markdown


def test_live_verify_code_retries_when_planner_did_not_execute(tmp_path):
    text_only = TaskWeaverTrace(
        round_id="text-only-round",
        execution_statuses=["NONE"],
        execution_results=["No code is executed due to code generation failure."],
    )
    adapter = LiveCodeReviewFake([text_only, _executed_review("second-review-round")])
    result = _run_live(tmp_path, adapter)

    assert result["status"] == "passed"
    assert adapter.review_calls == 2 and adapter.calls == 3
    assert len(result["code_review"]["attempts"]) == 2
    assert result["code_review"]["attempts"][0]["passed"] is False
    assert result["code_review"]["attempts"][0]["execution_outcome"] == "NOT_EXECUTED"
    assert result["code_review"]["attempts"][1]["passed"] is True
    assert result["code_review"]["attempt_count"] == 2
    assert result["tw_trace"]["round_id"] == "second-review-round"
    assert "【上一轮未通过】" in adapter.prompts[1]
    assert "不得用文字替代代码执行" in adapter.prompts[1]
    assert adapter.prompts[2].startswith("你是金融时序分析报告解读器")
    markdown = Path(result["report_path"]).read_text(encoding="utf-8")
    assert "在线代码复核：通过；尝试 2 次" in markdown


def test_live_verify_code_fails_closed_without_report_after_two_attempts(tmp_path):
    text_only = TaskWeaverTrace(round_id="text-only-round", execution_statuses=["NONE"])
    adapter = LiveCodeReviewFake([text_only, text_only])
    result = _run_live(tmp_path, adapter)

    out = Path(result["output_dir"])
    assert result["status"] == "code_review_failed"
    assert result["code_review_passed"] is False
    assert result["code_review"]["passed"] is False
    assert result["code_review"]["attempt_count"] == 2
    assert len(result["code_review"]["attempts"]) == 2
    assert adapter.review_calls == 2 and adapter.calls == 2
    assert "未捕获到可验证的成功执行" in result["error"]
    assert not (out / "report.md").exists() and not (out / "report.json").exists()
    assert not (out / "generated_analysis.py").exists()
    failure_path = Path(result["failure_path"])
    assert failure_path.name == "code_review_failure.json" and failure_path.exists()
    failure = json.loads(failure_path.read_text(encoding="utf-8"))
    assert failure["status"] == "code_review_failed"
    assert failure["code_review"]["attempt_count"] == 2
    trace = json.loads((out / "trace.json").read_text(encoding="utf-8"))
    assert trace["status"] == "code_review_failed"
    assert trace["taskweaver_trace"]["execution_outcome"] == "NOT_EXECUTED"


def test_live_verify_code_adapter_exception_is_bounded_and_audited(tmp_path):
    adapter = LiveCodeReviewFake([RuntimeError("upstream timeout"), RuntimeError("upstream timeout")])
    result = _run_live(tmp_path, adapter)

    assert result["status"] == "code_review_failed"
    assert adapter.review_calls == 2 and adapter.calls == 2
    assert result["code_review"]["passed"] is False
    assert "调用失败：RuntimeError: upstream timeout" in result["error"]
    assert all(not item["passed"] for item in result["code_review"]["attempts"])
    assert all("upstream timeout" in item["error"] for item in result["code_review"]["attempts"])
    assert not (Path(result["output_dir"]) / "report.md").exists()


def test_offline_mode_does_not_add_a_second_online_review_round(tmp_path):
    adapter = FakeTaskWeaver()
    result = run_analysis(QUERY, CSV, tmp_path, offline=True, adapter=adapter, verify_code=True)

    assert result["status"] == "passed"
    assert adapter.calls == 1
    assert "code_review" not in result
    assert all(item["node"] != "code_review" for item in result["stage_logs"])
