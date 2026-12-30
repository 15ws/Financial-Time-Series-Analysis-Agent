from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.anomaly_detector import detect_anomaly, summarize_anomalies
from src.config import PROJECT_ROOT
from src.finance_metrics import compute_indicators, stationarity_report, summarize_metrics
from src.findings import build_findings
from src.interpretation import (
    InterpretationFormatError,
    build_local_interpretation,
    extract_interpretation,
    numeric_tokens,
    validate_interpretation,
)
from src.market_data import load_market_data
from src.planning import RequestError, parse_analysis_request
from src.validation import failed_checks, validate_analysis_results

CSV = PROJECT_ROOT / "data" / "raw" / "stock_daily.csv"


@pytest.fixture(scope="module")
def prepared():
    clean, quality = load_market_data(CSV)
    enriched = compute_indicators(clean)
    detected = detect_anomaly(enriched, window=120, contamination=0.05, random_state=42)
    metrics = summarize_metrics(enriched, 120)
    stationarity = stationarity_report(enriched.tail(120)["close"], enriched.tail(120)["daily_return"])
    anomalies = summarize_anomalies(detected, 120, 0.05, 42)
    findings = build_findings(metrics, stationarity, anomalies)
    return {
        "clean": clean,
        "quality": quality,
        "detected": detected,
        "metrics": metrics,
        "stationarity": stationarity,
        "anomalies": anomalies,
        "findings": findings,
        "spec": parse_analysis_request("复盘最近120个交易日，重点看均线趋势、风险、ADF和异常。"),
    }


def test_csv_loaded_and_quality_recorded(prepared):
    assert len(prepared["clean"]) >= 250
    assert prepared["clean"]["date"].is_monotonic_increasing
    assert prepared["quality"]["clean_rows"] == len(prepared["clean"])
    # 报告可以随仓库分享，数据来源字段不应包含本机绝对路径。
    assert prepared["quality"]["source_file"] == "stock_daily.csv"


@pytest.mark.parametrize("query,lookback,expected_focus", [
    ("复盘最近60个交易日，重点看RSI与MACD", 60, ["momentum"]),
    ("分析过去一年的回撤、波动率和成交量", 250, ["risk", "volume"]),
    ("最近90天全部指标", 90, [
        "trend", "momentum", "risk", "stationarity", "anomaly", "volume"
    ]),
])
def test_natural_language_plan(query, lookback, expected_focus):
    spec = parse_analysis_request(query)
    assert spec["lookback"] == lookback
    assert set(expected_focus) <= set(spec["focus"])


def test_invalid_request_is_rejected():
    with pytest.raises(RequestError):
        parse_analysis_request("")
    with pytest.raises(RequestError):
        parse_analysis_request("分析最近20个交易日")
    with pytest.raises(RequestError):
        parse_analysis_request("最近120日异常比例50%")


def test_financial_indicators_adf_and_result_validation(prepared):
    assert 0 <= prepared["metrics"]["momentum"]["rsi14"] <= 100
    assert prepared["metrics"]["risk"]["max_drawdown_pct"] <= 0
    assert prepared["stationarity"]["test"] == "Augmented Dickey-Fuller"
    assert 0 <= prepared["stationarity"]["close"]["p_value"] <= 1
    assert 0 <= prepared["stationarity"]["returns"]["p_value"] <= 1
    checks = validate_analysis_results(
        prepared["metrics"],
        prepared["stationarity"],
        prepared["anomalies"],
        prepared["detected"].tail(120).reset_index(drop=True),
        prepared["spec"],
    )
    assert not failed_checks(checks), failed_checks(checks)
    names = {check["name"] for check in checks}
    assert {"rsi_range", "drawdown_range", "adf_pvalue_range", "anomaly_count_range"} <= names


def test_bad_anomaly_count_is_retryable_while_bad_rsi_is_not(prepared):
    frame = prepared["detected"].tail(120).reset_index(drop=True)
    bad_count = {**prepared["anomalies"], "count": 999}
    failed = failed_checks(validate_analysis_results(
        prepared["metrics"], prepared["stationarity"], bad_count, frame, prepared["spec"]
    ))
    assert [item["name"] for item in failed] == ["anomaly_count_range"]
    assert failed[0]["retryable"] is True

    bad_metrics = {**prepared["metrics"], "momentum": {**prepared["metrics"]["momentum"], "rsi14": 145.0}}
    failed = failed_checks(validate_analysis_results(
        bad_metrics, prepared["stationarity"], prepared["anomalies"], frame, prepared["spec"]
    ))
    assert [item["name"] for item in failed] == ["rsi_range"]
    assert failed[0]["retryable"] is False


def test_structured_interpretation_grounding(prepared):
    findings = prepared["findings"]
    payload = build_local_interpretation(findings, prepared["spec"]["focus"])
    parsed, issues = validate_interpretation(json.dumps(payload, ensure_ascii=False), findings)
    assert issues == []
    assert parsed is not None
    assert {item.finding_id for item in parsed.observations} <= {item["id"] for item in findings}

    invented = {**payload, "summary": payload["summary"] + " 预测未来收益 987654.321%。"}
    parsed, issues = validate_interpretation(invented, findings)
    assert parsed is None
    assert any("987654.321" in issue for issue in issues)

    unknown = {**payload, "observations": [{"finding_id": "nonexistent", "comment": "伪造的证据编号"}]}
    parsed, issues = validate_interpretation(unknown, findings)
    assert parsed is None
    assert any("finding_id" in issue for issue in issues)


def test_model_output_extraction_and_numeric_normalization():
    assert extract_interpretation('说明文字\n```json\n{"headline": "测试"}\n```') == {"headline": "测试"}
    assert numeric_tokens("RSI=12.340，+0.80%，成交 1,000 手") == {"12.34", "0.8", "1000"}


def test_grounding_ignores_list_enumerators_but_not_substantive_numbers(prepared):
    findings = prepared["findings"]
    payload = build_local_interpretation(findings, prepared["spec"]["focus"])
    # 复现真实模型输出：序号夹在正文中，不应被当成金融数值。
    payload["summary"] = "1) " + payload["summary"] + " 2）补充解释。 3) 再次复核。"
    parsed, issues = validate_interpretation(payload, findings)
    assert issues == []
    assert parsed is not None

    # 真正的正文数字仍必须来自 evidence；不能因为过滤编号而放行幻觉。
    payload["summary"] += " 预测明日涨幅 987654.321%。"
    parsed, issues = validate_interpretation(payload, findings)
    assert parsed is None
    assert any("987654.321" in issue for issue in issues)
    assert numeric_tokens("1）一年涨 12.50%、2) 两年涨 23.25%") == {"1", "12.5", "2", "23.25"}


def test_truncated_outer_json_is_not_mistaken_for_nested_observation(prepared):
    findings = prepared["findings"]
    payload = build_local_interpretation(findings, prepared["spec"]["focus"])
    complete = json.dumps(payload, ensure_ascii=False)
    # 在任何 observation 已完整闭合后截断；旧实现会误提取其中的 {finding_id, comment}。
    truncated = complete[: complete.index('"risks"')]
    with pytest.raises(InterpretationFormatError, match="不完整"):
        extract_interpretation(truncated)


def test_taskweaver_execution_kernel_is_configurable(monkeypatch):
    from src.config import Settings

    monkeypatch.delenv("TASKWEAVER_KERNEL_MODE", raising=False)
    assert Settings.from_env().kernel_mode == "local"
    monkeypatch.setenv("TASKWEAVER_KERNEL_MODE", "container")
    assert Settings.from_env().kernel_mode == "container"
    monkeypatch.setenv("TASKWEAVER_KERNEL_MODE", "unsafe-typo")
    with pytest.raises(ValueError, match="TASKWEAVER_KERNEL_MODE"):
        Settings.from_env()


def test_taskweaver_openai_parameters_use_plugin_namespace(monkeypatch):
    from src.agent.taskweaver_adapter import TaskWeaverAdapter
    from src.config import Settings

    monkeypatch.setenv("LLM_TOP_P", "0.75")
    monkeypatch.setenv("LLM_MAX_TOKENS", "4096")
    settings = Settings.from_env()
    config = TaskWeaverAdapter(settings)._taskweaver_config()
    assert config["llm.openai.top_p"] == 0.75
    assert config["llm.openai.temperature"] == 0.0
    assert config["llm.openai.max_tokens"] == 4096
    assert TaskWeaverAdapter(Settings())._taskweaver_config()["llm.openai.max_tokens"] == 8192
    assert not any(key.startswith("openai.") for key in config)
    with pytest.raises(ValueError, match="LLM_TOP_P"):
        Settings(top_p=0.0)
    with pytest.raises(ValueError, match="LLM_TOP_P"):
        Settings(top_p=1.5)
    with pytest.raises(ValueError, match="LLM_MAX_TOKENS"):
        Settings(max_tokens=128)
