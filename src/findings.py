"""Canonical, structured evidence supplied to the interpretation role."""

from __future__ import annotations

from typing import Any

from .planning import FOCUS_LABELS


def _signed(value: float, digits: int = 2) -> str:
    rounded = round(float(value), digits)
    if rounded == 0:
        rounded = 0.0
    return f"{rounded:+.{digits}f}"


def _fixed(value: float, digits: int = 2) -> str:
    rounded = round(float(value), digits)
    if rounded == 0:
        rounded = 0.0
    return f"{rounded:.{digits}f}"


def build_findings(
    metrics: dict[str, Any], stationarity: dict[str, Any], anomalies: dict[str, Any]
) -> list[dict[str, str]]:
    """Create six evidence items. Every number in a narrative must occur here."""
    price = metrics["price"]
    ma = metrics["moving_averages"]
    mom = metrics["momentum"]
    risk = metrics["risk"]
    adf_close = stationarity["close"]
    adf_returns = stationarity["returns"]
    findings: list[dict[str, str]] = []

    findings.append(
        {
            "id": "trend",
            "label": "价格趋势",
            "value": f"最新收盘 {_fixed(price['last_close'])}，区间涨跌 {_signed(price['period_return_pct'])}%",
            "detail": (
                f"{metrics['window']['start']} 至 {metrics['window']['end']}，收盘价由 "
                f"{_fixed(price['start_close'])} 变为 {_fixed(price['last_close'])}，区间涨跌幅 "
                f"{_signed(price['period_return_pct'])}%，区间最高 {_fixed(price['period_high'])}、"
                f"最低 {_fixed(price['period_low'])}。最新 MA5={_fixed(ma['ma5'])}、MA10={_fixed(ma['ma10'])}、"
                f"MA20={_fixed(ma['ma20'])}、MA60={_fixed(ma['ma60'])}，均线形态：{ma['trend_label']}。"
            ),
        }
    )
    findings.append(
        {
            "id": "momentum",
            "label": "动量",
            "value": f"RSI14={_fixed(mom['rsi14'])}（{mom['rsi_label']}）",
            "detail": (
                f"RSI14 为 {_fixed(mom['rsi14'])}，处于{mom['rsi_label']}；MACD={_fixed(mom['macd'], 4)}，"
                f"信号线={_fixed(mom['macd_signal'], 4)}，柱值={_fixed(mom['macd_histogram'], 4)}。"
                f"RSI 是区间动量而非买卖指令。"
            ),
        }
    )
    sharpe_text = "不适用（零波动）" if risk["sharpe_ratio"] is None else _fixed(risk["sharpe_ratio"])
    findings.append(
        {
            "id": "risk",
            "label": "风险收益",
            "value": f"年化波动 {_fixed(risk['annualized_volatility_pct'])}%，最大回撤 {_fixed(risk['max_drawdown_pct'])}%",
            "detail": (
                f"年化波动率为 {_fixed(risk['annualized_volatility_pct'])}%，窗口最大回撤为 "
                f"{_fixed(risk['max_drawdown_pct'])}%，夏普比率为 {sharpe_text}。"
                f"波动与回撤反映历史样本风险，夏普比率按无风险利率 0 近似。"
            ),
        }
    )
    findings.append(
        {
            "id": "stationarity",
            "label": "平稳性",
            "value": f"ADF 收盘价 p={_fixed(adf_close['p_value'], 4)}；日收益 p={_fixed(adf_returns['p_value'], 4)}",
            "detail": (
                f"ADF 原假设为存在单位根。收盘价检验统计量 {_fixed(adf_close['statistic'], 4)}，"
                f"p={_fixed(adf_close['p_value'], 4)}，结论：{adf_close['conclusion']} "
                f"日收益率检验统计量 {_fixed(adf_returns['statistic'], 4)}，"
                f"p={_fixed(adf_returns['p_value'], 4)}，结论：{adf_returns['conclusion']}"
            ),
        }
    )
    dates = [point["date"] for point in anomalies["points"][-3:]]
    dates_text = "、".join(dates) if dates else "无"
    low, high = anomalies["expected_range"]
    findings.append(
        {
            "id": "anomaly",
            "label": "异常点",
            "value": f"Isolation Forest 标记 {anomalies['count']} 个异常点，占窗口 {_fixed(anomalies['rate_pct'])}%",
            "detail": (
                f"Isolation Forest 在 {anomalies['window_rows']} 个观测中标记 {anomalies['count']} 个异常点，"
                f"占窗口 {_fixed(anomalies['rate_pct'])}%，设定比例 {_fixed(anomalies['contamination'] * 100)}%，"
                f"数量校验范围 [{low}, {high}]；最近异常日：{dates_text}。"
                f"异常点是相对样本分布的数据驱动信号，不等同于基本面事件。"
            ),
        }
    )
    volume = metrics["volume"]
    if volume["available"] and volume["latest"] is not None and volume["average"] is not None:
        ratio_text = "无法计算" if volume["latest_vs_average_ratio"] is None else _fixed(volume["latest_vs_average_ratio"])
        findings.append(
            {
                "id": "volume",
                "label": "成交量",
                "value": f"最新成交量 {volume['latest']:,.0f}，为窗口均量 {ratio_text} 倍",
                "detail": (
                    f"最新成交量为 {volume['latest']:,.0f}，窗口平均成交量为 {volume['average']:,.0f}，"
                    f"量比（最新/均值）为 {ratio_text}。该量比只描述相对窗口均量，不构成资金流向判断。"
                ),
            }
        )
    else:
        findings.append(
            {
                "id": "volume",
                "label": "成交量",
                "value": "成交量数据不可用",
                "detail": "输入数据没有可用的成交量，因此跳过成交量图与量能判断；异常检测改用收益与波动特征。",
            }
        )
    return findings


def focus_label(focus: list[str]) -> str:
    return "、".join(FOCUS_LABELS[item] for item in focus)

