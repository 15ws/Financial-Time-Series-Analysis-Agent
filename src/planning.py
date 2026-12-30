"""A small, deterministic natural-language request parser.

It does not pretend to be an LLM: it extracts a window, an emphasis, and an
optional anomaly rate. Unclear wording falls back to documented defaults.
"""

from __future__ import annotations

import re
from typing import Any

from .config import (
    DEFAULT_LOOKBACK,
    MAX_CONTAMINATION,
    MIN_CONTAMINATION,
    MIN_OBSERVATIONS,
)

FOCUS_ORDER = ("trend", "momentum", "risk", "stationarity", "anomaly", "volume")
FOCUS_LABELS = {
    "trend": "价格趋势",
    "momentum": "动量",
    "risk": "风险收益",
    "stationarity": "平稳性",
    "anomaly": "异常点",
    "volume": "成交量",
}
_FOCUS_KEYWORDS: dict[str, tuple[str, ...]] = {
    "trend": ("趋势", "均线", "价格", "收盘", "走势", "ma5", "ma10", "ma20", "ma60"),
    "momentum": ("动量", "rsi", "macd", "超买", "超卖", "强弱"),
    "risk": ("风险", "波动", "回撤", "夏普", "sharpe", "收益风险"),
    "stationarity": ("平稳", "adf", "单位根", "均值回归"),
    "anomaly": ("异常", "离群", "孤立森林", "isolation", "异动"),
    "volume": ("成交量", "量能", "放量", "缩量", "volume"),
}


class RequestError(ValueError):
    """The natural-language query cannot be turned into a valid analysis plan."""


def _parse_lookback(query: str) -> int:
    text = query.lower()
    matches: list[int] = []
    patterns = (
        r"(?:近|最近|过去|最后|前)\s*(\d+)\s*(?:个)?(?:交易)?(?:日|天)",
        r"(\d+)\s*个交易日",
        r"(\d+)\s*交易日",
    )
    for pattern in patterns:
        for found in re.findall(pattern, text):
            # "5日均线" is an indicator name, not a lookback request.
            value = int(found)
            if value > 0:
                matches.append(value)
    if matches:
        return matches[-1]
    relative = (
        ("一年", 250),
        ("半年", 120),
        ("一季度", 60),
        ("一个季度", 60),
    )
    for token, days in relative:
        if token in text:
            return days
    return DEFAULT_LOOKBACK


def _parse_contamination(query: str) -> float:
    patterns = (
        r"异常(?:比例|率|占比)?\s*(?:设为|设置为|为|按)?\s*(\d+(?:\.\d+)?)\s*%",
        r"contamination\s*(?:=|为|设为)?\s*(\d+(?:\.\d+)?)\s*%?",
    )
    for pattern in patterns:
        match = re.search(pattern, query, flags=re.IGNORECASE)
        if not match:
            continue
        raw = float(match.group(1))
        value = raw / 100.0 if "%" in match.group(0) or pattern.startswith("异常") else raw
        if not (MIN_CONTAMINATION <= value <= MAX_CONTAMINATION):
            raise RequestError(
                f"异常比例必须在 {MIN_CONTAMINATION:.1%}–{MAX_CONTAMINATION:.0%} 之间，收到 {value:.2%}。"
            )
        return round(value, 4)
    return 0.05


def _parse_focus(query: str) -> list[str]:
    text = query.lower()
    explicit_all = any(token in text for token in ("全面", "整体", "综合", "全部指标", "完整分析"))
    selected: list[str] = []
    for focus in FOCUS_ORDER:
        if any(keyword in text for keyword in _FOCUS_KEYWORDS[focus]):
            selected.append(focus)
    if explicit_all or not selected:
        return list(FOCUS_ORDER)
    return selected


def parse_analysis_request(query: str) -> dict[str, Any]:
    """Return a JSON-serializable plan or raise :class:`RequestError`."""
    if not isinstance(query, str) or not query.strip():
        raise RequestError("分析问题不能为空。")
    cleaned = " ".join(query.strip().split())
    if len(cleaned) > 500:
        raise RequestError("分析问题过长，请控制在 500 个字符以内。")
    lookback = _parse_lookback(cleaned)
    if lookback < MIN_OBSERVATIONS:
        raise RequestError(
            f"至少需要 {MIN_OBSERVATIONS} 个观测才能稳定计算 RSI、MACD 与异常检测特征；"
            f"请求的窗口为 {lookback}。"
        )
    focus = _parse_focus(cleaned)
    contamination = _parse_contamination(cleaned)
    return {
        "query": cleaned,
        "lookback_requested": lookback,
        "lookback": lookback,
        "focus": focus,
        "focus_labels": [FOCUS_LABELS[item] for item in focus],
        "anomaly_contamination": contamination,
        "random_state": 42,
    }

