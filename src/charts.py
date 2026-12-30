"""Publication-friendly charts generated from the validated indicator frame."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


_NAVY = "#15233b"
_BLUE = "#2563eb"
_TEAL = "#0f9d8a"
_AMBER = "#e7a53b"
_RED = "#d9534f"
_GRID = "#dbe3ee"


def _style(ax: Any) -> None:
    ax.set_facecolor("#ffffff")
    ax.grid(axis="y", color=_GRID, linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#aab6c7")
    ax.tick_params(colors="#506078", labelsize=9)


def _date_axis(ax: Any) -> None:
    locator = mdates.AutoDateLocator(minticks=4, maxticks=7)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def generate_charts(
    detected: pd.DataFrame, anomalies: dict[str, Any], lookback: int, output_dir: Path
) -> list[dict[str, str]]:
    """Create overview and momentum/risk figures; return their manifest."""

    output_dir.mkdir(parents=True, exist_ok=True)
    window = detected.tail(lookback).copy()
    dates = pd.to_datetime(window["date"])
    artifacts: list[dict[str, str]] = []
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.labelsize": 9,
            "axes.edgecolor": "#aab6c7",
            "text.color": _NAVY,
            "axes.labelcolor": "#506078",
            "savefig.facecolor": "white",
        }
    ):
        # ---------- Chart 1: price structure and volume confirmation ----------
        fig, (ax_price, ax_vol) = plt.subplots(
            2,
            1,
            figsize=(11.5, 6.8),
            sharex=True,
            gridspec_kw={"height_ratios": [3.4, 1.0], "hspace": 0.12},
        )
        ax_price.plot(dates, window["close"], color=_NAVY, linewidth=1.9, label="Close")
        ax_price.plot(dates, window["ma5"], color=_BLUE, linewidth=1.15, alpha=0.9, label="MA5")
        ax_price.plot(dates, window["ma20"], color=_AMBER, linewidth=1.45, label="MA20")
        ax_price.plot(dates, window["ma60"], color=_TEAL, linewidth=1.3, alpha=0.9, label="MA60")
        mask = window["anomaly"].fillna(0).astype(int).eq(1)
        if mask.any():
            ax_price.scatter(
                dates[mask],
                window.loc[mask, "close"],
                s=38,
                color=_RED,
                edgecolor="white",
                linewidth=0.9,
                zorder=5,
                label="IsolationForest anomaly",
            )
            for idx in window.index[mask][:5]:
                ax_price.axvline(
                    window.loc[idx, "date"], color=_RED, alpha=0.14, linewidth=0.8, zorder=0
                )
        _style(ax_price)
        ax_price.set_ylabel("Close price")
        ax_price.set_title(
            f"Price structure  |  trailing {len(window)} observations  |  {anomalies['count']} flagged anomalies",
            loc="left",
            pad=14,
        )
        ax_price.legend(
            loc="upper left",
            frameon=False,
            ncol=3,
            fontsize=8.5,
            labelcolor="#35465e",
        )
        if window["volume"].notna().any():
            volumes = window["volume"].astype(float).fillna(0)
            up = window["daily_return"].fillna(0).ge(0)
            colors = np.where(up, "#6aa9c9", "#e0a4a0")
            ax_vol.bar(dates, volumes, color=colors, width=0.82, alpha=0.9)
            ax_vol.set_ylabel("Volume")
        else:
            ax_vol.text(
                0.5,
                0.5,
                "Volume was not provided; volume-derived features are disabled.",
                transform=ax_vol.transAxes,
                ha="center",
                va="center",
                color="#506078",
            )
        _style(ax_vol)
        _date_axis(ax_vol)
        overview_path = output_dir / "market_overview.png"
        fig.savefig(overview_path, dpi=165, bbox_inches="tight")
        plt.close(fig)
        artifacts.append(
            {
                "path": overview_path.name,
                "title": "价格结构、均线与异常点 / Price structure and anomalies",
                "description": "收盘价、MA5/20/60、孤立森林异常标记与成交量",
            }
        )

        # ---------- Chart 2: momentum oscillators and risk ----------
        fig, (ax_rsi, ax_macd) = plt.subplots(
            2, 1, figsize=(11.5, 6.2), sharex=True, gridspec_kw={"height_ratios": [1.25, 1.0], "hspace": 0.18}
        )
        ax_rsi.plot(dates, window["rsi14"], color=_BLUE, linewidth=1.6, label="RSI(14)")
        ax_rsi.axhline(70, color=_RED, linewidth=0.9, linestyle="--", alpha=0.8)
        ax_rsi.axhline(30, color=_TEAL, linewidth=0.9, linestyle="--", alpha=0.8)
        ax_rsi.axhline(50, color="#aab6c7", linewidth=0.7, linestyle=":")
        ax_rsi.fill_between(dates, 70, 100, color=_RED, alpha=0.045)
        ax_rsi.fill_between(dates, 0, 30, color=_TEAL, alpha=0.055)
        ax_rsi.set_ylim(0, 100)
        ax_rsi.set_ylabel("RSI(14)")
        ax_rsi.set_title("Momentum and risk gauges", loc="left", pad=14)
        for level, label in ((70, "overbought 70"), (30, "oversold 30")):
            ax_rsi.text(
                dates.iloc[-1],
                level + 2.4,
                label,
                ha="right",
                fontsize=8,
                color="#687991",
            )
        ax_rsi.text(
            dates.iloc[-1],
            93,
            f"Latest RSI {window['rsi14'].iloc[-1]:.2f}",
            ha="right",
            fontsize=8.5,
            color=_BLUE,
        )
        _style(ax_rsi)

        hist_colors = np.where(window["macd_hist"].fillna(0).ge(0), "#65b6a8", "#e1a39f")
        ax_macd.bar(dates, window["macd_hist"], color=hist_colors, width=0.82, alpha=0.85, label="Histogram")
        ax_macd.plot(dates, window["macd"], color=_BLUE, linewidth=1.4, label="MACD")
        ax_macd.plot(dates, window["macd_signal"], color=_AMBER, linewidth=1.4, label="Signal")
        ax_macd.axhline(0, color="#8594a9", linewidth=0.8)
        ax_macd.set_ylabel("MACD")
        ax_macd.legend(loc="upper left", frameon=False, ncol=3, fontsize=8.5, labelcolor="#35465e")
        _style(ax_macd)
        _date_axis(ax_macd)
        momentum_path = output_dir / "momentum_risk.png"
        fig.savefig(momentum_path, dpi=165, bbox_inches="tight")
        plt.close(fig)
        artifacts.append(
            {
                "path": momentum_path.name,
                "title": "RSI14 与 MACD 动能 / Momentum oscillators",
                "description": "RSI14 超买超卖区间、MACD、信号线与柱状图",
            }
        )

        # ---------- Chart 3: drawdown and volatility ----------
        fig, (ax_dd, ax_vola) = plt.subplots(
            2, 1, figsize=(11.5, 5.3), sharex=True, gridspec_kw={"hspace": 0.15}
        )
        running_peak = window["close"].cummax()
        drawdown = (window["close"] / running_peak - 1.0) * 100.0
        ax_dd.fill_between(dates, drawdown, 0, color=_RED, alpha=0.22)
        ax_dd.plot(dates, drawdown, color=_RED, linewidth=1.4, label="Drawdown (%)")
        ax_dd.set_ylabel("Drawdown (%)")
        ax_dd.set_title("Risk path: drawdown and annualised volatility", loc="left", pad=14)
        _style(ax_dd)
        ax_vola.plot(
            dates,
            window["volatility_10"] * np.sqrt(252) * 100.0,
            color=_TEAL,
            linewidth=1.6,
            label="10-day realised volatility, annualised (%)",
        )
        ax_vola.set_ylabel("Volatility (%)")
        _style(ax_vola)
        _date_axis(ax_vola)
        risk_path = output_dir / "risk_path.png"
        fig.savefig(risk_path, dpi=165, bbox_inches="tight")
        plt.close(fig)
        artifacts.append(
            {
                "path": risk_path.name,
                "title": "回撤路径与年化波动 / Drawdown and volatility",
                "description": "窗口内回撤路径与 10 日滚动波动率年化值",
            }
        )
    return artifacts
