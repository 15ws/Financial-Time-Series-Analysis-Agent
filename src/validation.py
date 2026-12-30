"""Post-calculation validation of metric ranges and anomaly counts."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from .anomaly_detector import expected_anomaly_bounds
from .config import MIN_OBSERVATIONS


def _check(name: str, passed: bool, message: str, retryable: bool = False, **extra: Any) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "message": message, "retryable": retryable, **extra}


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def validate_analysis_results(
    metrics: dict[str, Any],
    stationarity: dict[str, Any],
    anomalies: dict[str, Any],
    analysed_df: pd.DataFrame,
    spec: dict[str, Any],
) -> list[dict[str, Any]]:
    """Return one check per invariant. Failed anomaly count is the retry trigger."""
    checks: list[dict[str, Any]] = []
    n = len(analysed_df)
    checks.append(
        _check(
            "window_minimum",
            n >= MIN_OBSERVATIONS and metrics["window"]["rows"] == n,
            f"分析窗口 {n} 行，要求 ≥{MIN_OBSERVATIONS} 且与指标窗口一致。",
        )
    )
    checks.append(
        _check(
            "close_positive",
            bool((analysed_df["close"] > 0).all() and np.isfinite(analysed_df["close"]).all()),
            "收盘价必须全部为正的有限数值。",
        )
    )
    returns = pd.to_numeric(analysed_df["daily_return"], errors="coerce").dropna()
    checks.append(
        _check(
            "returns_range",
            bool(len(returns) > 0 and returns.between(-1.0, 1.0).all() and np.isfinite(returns).all()),
            "日收益率必须在 [-100%, 100%] 内。",
        )
    )
    for period in (5, 10, 20, 60):
        series = pd.to_numeric(analysed_df[f"ma{period}"], errors="coerce").dropna()
        valid = bool(len(series) > 0 and (series > 0).all() and np.isfinite(series).all())
        checks.append(_check(f"ma{period}_positive", valid, f"MA{period} 必须为正的有限数值。"))
    rsi = pd.to_numeric(analysed_df["rsi14"], errors="coerce").dropna()
    rsi_summary = metrics["momentum"]["rsi14"]
    checks.append(
        _check(
            "rsi_range",
            bool(
                len(rsi) > 0
                and rsi.between(0.0, 100.0).all()
                and _finite(rsi_summary)
                and 0.0 <= float(rsi_summary) <= 100.0
            ),
            f"RSI14 必须为 [0,100] 内的有限数值，窗口实际范围 [{rsi.min():.2f}, {rsi.max():.2f}]，"
            f"摘要值 {rsi_summary}。"
            if len(rsi)
            else "RSI14 没有可校验的数值。",
        )
    )
    risk = metrics["risk"]
    vol = risk["annualized_volatility_pct"]
    checks.append(
        _check(
            "volatility_nonnegative",
            _finite(vol) and 0.0 <= float(vol) <= 1000.0,
            f"年化波动率必须为有限且非负的百分比，收到 {vol}。",
        )
    )
    drawdown = risk["max_drawdown_pct"]
    checks.append(
        _check(
            "drawdown_range",
            _finite(drawdown) and -100.0 <= float(drawdown) <= 0.0,
            f"最大回撤必须在 [-100%, 0%] 内，收到 {drawdown}。",
        )
    )
    sharpe = risk.get("sharpe_ratio")
    checks.append(
        _check(
            "sharpe_finite",
            sharpe is None or _finite(sharpe),
            "夏普比率必须为有限数值（零波动时允许为 None）。",
        )
    )
    price = metrics["price"]
    checks.append(
        _check(
            "snapshot_finite",
            all(_finite(price[key]) for key in ("start_close", "last_close", "period_return_pct", "period_high", "period_low"))
            and price["period_low"] <= price["period_high"]
            and _finite(metrics["momentum"]["rsi14"]),
            "价格快照、区间收益与动量摘要必须为有限且内部一致的数值。",
        )
    )

    adf_ok = True
    adf_messages: list[str] = []
    for label in ("close", "returns"):
        block = stationarity.get(label, {})
        p = block.get("p_value")
        valid = _finite(p) and 0.0 <= float(p) <= 1.0 and _finite(block.get("statistic")) and block.get("nobs", 0) > 0
        adf_ok = adf_ok and valid
        if not valid:
            adf_messages.append(f"{label}: p={p}")
    checks.append(
        _check(
            "adf_pvalue_range",
            adf_ok,
            "ADF 的 close 与 returns p 值必须在 [0,1] 内且统计量有限。"
            if adf_ok
            else "ADF 结果异常：" + "；".join(adf_messages),
        )
    )

    labels = pd.to_numeric(analysed_df["anomaly"], errors="coerce")
    labels_ok = bool(labels.notna().all() and set(labels.astype(int).unique()).issubset({0, 1}))
    checks.append(_check("anomaly_labels_binary", labels_ok, "异常标签必须全部为 0/1。"))
    actual_count = int(labels.fillna(0).astype(int).sum())
    low, high = expected_anomaly_bounds(n, float(spec["anomaly_contamination"]))
    count = anomalies.get("count")
    count_ok = isinstance(count, int) and count == actual_count and low <= count <= high
    checks.append(
        _check(
            "anomaly_count_range",
            count_ok,
            f"异常数量 {count}（标签求和 {actual_count}），预期范围 [{low}, {high}]。",
            retryable=True,
            actual=actual_count,
            min_expected=low,
            max_expected=high,
        )
    )
    return checks


def failed_checks(checks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [item for item in checks if not item["passed"]]


def failure_messages(issues: list[dict[str, Any]]) -> str:
    return "；".join(item["message"] for item in issues)
