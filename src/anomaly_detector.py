"""Isolation Forest anomaly detection over the stock's analysis window."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .finance_metrics import compute_indicators

MODEL_VERSION = "isolation_forest_v1"


def expected_anomaly_bounds(n_rows: int, contamination: float) -> tuple[int, int]:
    """Operational sanity bounds used for post-calculation validation."""
    return 1, max(2, math.ceil(n_rows * contamination * 1.5))


def _feature_columns(df: pd.DataFrame) -> list[str]:
    columns = ["daily_return", "volatility_10"]
    volume = pd.to_numeric(df.get("volume", pd.Series(np.nan, index=df.index)), errors="coerce")
    if volume.notna().any() and (volume.fillna(0) > 0).any():
        columns.append("volume_change")
    return columns


def detect_anomaly(
    df: pd.DataFrame,
    window: int = 120,
    contamination: float = 0.05,
    random_state: int = 42,
) -> pd.DataFrame:
    """Label isolated outliers in the trailing window.

    Features are daily return, 10-day rolling return volatility, and volume
    change (when volume exists). Scores are negated ``score_samples`` so that a
    larger score means more anomalous. Rows outside the window stay label 0.
    """
    if not 0.0 < contamination < 0.5:
        raise ValueError("contamination 必须在 (0, 0.5) 内。")
    if not 1 <= window <= len(df):
        raise ValueError("异常检测窗口长度不合法。")
    enriched = df if {"daily_return", "volatility_10", "volume_change"} <= set(df.columns) else compute_indicators(df)
    out = enriched.copy()
    out["anomaly"] = 0
    out["anomaly_score"] = np.nan
    start = len(out) - window
    window_df = out.iloc[start:]
    features = _feature_columns(window_df)
    matrix = window_df[features].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    model = IsolationForest(
        n_estimators=200,
        contamination=float(contamination),
        random_state=int(random_state),
        n_jobs=1,
    )
    predictions = model.fit_predict(matrix.to_numpy(dtype=float))
    labels = np.where(predictions == -1, 1, 0).astype(int)
    scores = -model.score_samples(matrix.to_numpy(dtype=float))
    out.iloc[start:, out.columns.get_loc("anomaly")] = labels
    out.iloc[start:, out.columns.get_loc("anomaly_score")] = scores
    return out


def summarize_anomalies(
    enriched: pd.DataFrame,
    lookback: int,
    contamination: float,
    random_state: int = 42,
) -> dict[str, Any]:
    """Build JSON-safe anomaly evidence from a labelled frame."""
    if "anomaly" not in enriched.columns:
        raise ValueError("需要先运行异常检测。")
    window_df = enriched.tail(lookback)
    features = _feature_columns(window_df)
    flagged = window_df.loc[window_df["anomaly"] == 1]
    low, high = expected_anomaly_bounds(len(window_df), contamination)
    points: list[dict[str, Any]] = []
    for _, row in flagged.iterrows():
        daily_return = float(row["daily_return"]) if pd.notna(row["daily_return"]) else None
        volume = float(row["volume"]) if pd.notna(row.get("volume")) else None
        points.append(
            {
                "date": pd.Timestamp(row["date"]).strftime("%Y-%m-%d"),
                "close": round(float(row["close"]), 6),
                "daily_return_pct": round(daily_return * 100.0, 4) if daily_return is not None else None,
                "volume": round(volume, 6) if volume is not None else None,
                "anomaly_score": round(float(row["anomaly_score"]), 6),
            }
        )
    return {
        "model": MODEL_VERSION,
        "estimator": "sklearn.ensemble.IsolationForest",
        "n_estimators": 200,
        "random_state": random_state,
        "features": features,
        "contamination": contamination,
        "window_rows": int(len(window_df)),
        "count": int(len(points)),
        "rate_pct": round(len(points) / len(window_df) * 100.0, 4),
        "expected_range": [low, high],
        "points": points,
    }

