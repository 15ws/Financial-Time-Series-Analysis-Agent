"""Financial indicators and ADF stationarity tools.

All values are calculated locally. The LLM never computes or supplies these
numbers; it only receives a compact evidence view for narrative interpretation.
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

TRADING_DAYS = 252


class FinanceCalculationError(ValueError):
    """A numerical result is undefined for the given sample."""


def _round(value: float, digits: int = 6) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise FinanceCalculationError(f"指标计算结果不是有限数值：{number}")
    return round(number, digits)


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Return an enriched copy with returns, MAs, RSI, MACD and volatility."""
    if "close" not in df.columns:
        raise FinanceCalculationError("计算指标需要 close 列。")
    out = df.copy()
    close = pd.to_numeric(out["close"], errors="coerce").astype(float)
    if close.isna().any() or (close <= 0).any():
        raise FinanceCalculationError("close 必须全部为正的有限数值。")

    out["daily_return"] = close.pct_change(fill_method=None)
    for period in (5, 10, 20, 60):
        out[f"ma{period}"] = close.rolling(window=period, min_periods=period).mean()

    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss
    rsi = 100.0 - 100.0 / (1.0 + rs)
    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100.0)
    rsi = rsi.mask((avg_loss == 0) & (avg_gain == 0) & avg_gain.notna(), 50.0)
    out["rsi14"] = rsi.clip(0.0, 100.0)

    ema12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    out["macd"] = ema12 - ema26
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False, min_periods=9).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]

    out["volatility_10"] = out["daily_return"].rolling(10, min_periods=5).std(ddof=1)
    volume = pd.to_numeric(out.get("volume", pd.Series(np.nan, index=out.index)), errors="coerce")
    safe_volume = volume.where(volume > 0)
    out["volume_change"] = safe_volume.pct_change(fill_method=None)
    return out


def adf_stationarity_test(series: pd.Series, significance: float = 0.05) -> dict[str, Any]:
    """Run an augmented Dickey-Fuller test.

    H0: the series has a unit root (is non-stationary). Reject H0 when p < alpha.
    """
    clean = pd.to_numeric(pd.Series(series), errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if len(clean) < 20:
        raise FinanceCalculationError("ADF 检验至少需要 20 个有效观测。")
    if float(clean.var()) == 0.0:
        raise FinanceCalculationError("ADF 检验要求序列具有变化，当前序列为常数。")
    # statsmodels 0.15 appends a confidence interval; older versions return five values.
    with warnings.catch_warnings():
        # statsmodels 0.15 会预告未来返回类型变化；这里固定按五元组切片，
        # 对当前版本的结果没有影响，也不依赖新版专属参数。
        warnings.filterwarnings(
            "ignore", message="adfuller currently returns a plain tuple.*", category=FutureWarning
        )
        adf_result = adfuller(
            clean.to_numpy(dtype=float), regression="c", autolag="AIC"
        )
    statistic, p_value, lags, nobs, critical = adf_result[:5]
    stat = _round(statistic)
    p = _round(p_value)
    if not 0.0 <= p <= 1.0:
        raise FinanceCalculationError(f"ADF p 值越界：{p}")
    stationary = bool(p < significance)
    return {
        "statistic": stat,
        "p_value": p,
        "lags": int(lags),
        "nobs": int(nobs),
        "critical_values": {str(key): _round(value) for key, value in critical.items()},
        "is_stationary": stationary,
        "conclusion": (
            f"p={p:.4f} < α={significance:.2f}，拒绝存在单位根的原假设，序列在该显著性下平稳。"
            if stationary
            else f"p={p:.4f} ≥ α={significance:.2f}，不能拒绝存在单位根的原假设，未发现显著平稳证据。"
        ),
    }


def stationarity_report(
    close: pd.Series, daily_return: pd.Series, significance: float = 0.05
) -> dict[str, Any]:
    """Test both the close level and its daily returns on the analysis window."""
    return {
        "test": "Augmented Dickey-Fuller",
        "null_hypothesis": "存在单位根（非平稳）",
        "significance": significance,
        "close": adf_stationarity_test(close, significance),
        "returns": adf_stationarity_test(daily_return, significance),
    }


def _latest(series: pd.Series, name: str) -> float:
    value = series.iloc[-1]
    if pd.isna(value):
        raise FinanceCalculationError(f"分析窗口内无法计算 {name}。")
    return _round(value)


def summarize_metrics(
    enriched: pd.DataFrame, lookback: int, trading_days: int = TRADING_DAYS
) -> dict[str, Any]:
    """Calculate the report snapshot from the last ``lookback`` observations."""
    if lookback < 1 or len(enriched) < lookback:
        raise FinanceCalculationError("分析窗口长度不合法或超过可用观测数。")
    window = enriched.tail(lookback)
    close = window["close"].astype(float)
    returns = window["daily_return"].astype(float)
    start_price = float(close.iloc[0])
    last_price = float(close.iloc[-1])
    period_return = last_price / start_price - 1.0

    std = float(returns.std(ddof=1))
    if not np.isfinite(std):
        raise FinanceCalculationError("收益波动无法计算。")
    annual_vol = std * math.sqrt(trading_days) * 100.0
    if std == 0.0:
        sharpe = None
    else:
        sharpe = float(returns.mean()) / std * math.sqrt(trading_days)
    drawdown = close / close.cummax() - 1.0
    max_drawdown = float(drawdown.min())

    latest_ma = {f"ma{period}": _latest(window[f"ma{period}"], f"MA{period}") for period in (5, 10, 20, 60)}
    if latest_ma["ma5"] > latest_ma["ma10"] > latest_ma["ma20"] > latest_ma["ma60"]:
        trend_label = "均线多头排列"
    elif latest_ma["ma5"] < latest_ma["ma10"] < latest_ma["ma20"] < latest_ma["ma60"]:
        trend_label = "均线空头排列"
    else:
        trend_label = "均线交错"

    rsi = _latest(window["rsi14"], "RSI14")
    rsi_label = "超买区" if rsi >= 70 else "超卖区" if rsi <= 30 else "偏强区" if rsi >= 50 else "偏弱区"
    macd = _latest(window["macd"], "MACD")
    macd_signal = _latest(window["macd_signal"], "MACD signal")
    macd_hist = _latest(window["macd_hist"], "MACD histogram")

    volume_series = pd.to_numeric(window.get("volume"), errors="coerce")
    if volume_series is None or volume_series.notna().sum() == 0:
        volume_block = {
            "available": False,
            "latest": None,
            "average": None,
            "latest_vs_average_ratio": None,
        }
    else:
        avg_volume = float(volume_series.mean())
        latest_volume = float(volume_series.iloc[-1]) if pd.notna(volume_series.iloc[-1]) else None
        volume_block = {
            "available": True,
            "latest": _round(latest_volume) if latest_volume is not None else None,
            "average": _round(avg_volume),
            "latest_vs_average_ratio": (
                _round(latest_volume / avg_volume) if latest_volume is not None and avg_volume > 0 else None
            ),
        }

    return {
        "window": {
            "rows": int(len(window)),
            "start": window["date"].iloc[0].strftime("%Y-%m-%d"),
            "end": window["date"].iloc[-1].strftime("%Y-%m-%d"),
        },
        "price": {
            "start_close": _round(start_price),
            "last_close": _round(last_price),
            "period_return_pct": _round(period_return * 100.0),
            "period_high": _round(float(close.max())),
            "period_low": _round(float(close.min())),
        },
        "moving_averages": {**latest_ma, "trend_label": trend_label},
        "momentum": {
            "rsi14": rsi,
            "rsi_label": rsi_label,
            "macd": macd,
            "macd_signal": macd_signal,
            "macd_histogram": macd_hist,
        },
        "risk": {
            "annualized_volatility_pct": _round(annual_vol),
            "max_drawdown_pct": _round(max_drawdown * 100.0),
            "sharpe_ratio": _round(sharpe) if sharpe is not None else None,
            "risk_free_rate": 0.0,
            "trading_days_per_year": trading_days,
            "notes": "年化波动率按日收益率样本标准差×√252；最大回撤按窗口内收盘价计算；夏普比率以无风险利率 0 近似。",
        },
        "volume": volume_block,
    }
