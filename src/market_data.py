"""Validated loading and cleaning of daily OHLCV-style CSV data."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import MIN_OBSERVATIONS


class DataValidationError(ValueError):
    """Input data does not satisfy the contract required by the analysis tools."""


_ALIASES = {
    "date": "date",
    "trade_date": "date",
    "datetime": "date",
    "日期": "date",
    "交易日期": "date",
    "close": "close",
    "收盘": "close",
    "收盘价": "close",
    "volume": "volume",
    "vol": "volume",
    "成交量": "volume",
}


def load_market_data(csv_path: str | Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load a CSV, validate required fields, and return ``(clean_df, quality)``.

    Rows with duplicate dates are collapsed (last row wins), and rows are sorted
    by date. Both actions are reported. Missing or non-positive prices are not
    silently repaired.
    """
    path = Path(csv_path)
    if not path.is_file():
        raise DataValidationError(f"找不到数据文件：{path}")
    try:
        raw = pd.read_csv(path)
    except Exception as exc:  # pandas exposes several parser exceptions
        raise DataValidationError(f"CSV 读取失败：{type(exc).__name__}: {exc}") from exc
    if raw.empty:
        raise DataValidationError("CSV 为空，没有可分析的记录。")

    renamed = {}
    for column in raw.columns:
        normalized = str(column).strip().lower().replace(" ", "_")
        if normalized in _ALIASES:
            renamed[column] = _ALIASES[normalized]
    frame = raw.rename(columns=renamed)
    missing = [column for column in ("date", "close") if column not in frame.columns]
    if missing:
        raise DataValidationError(f"缺少必需列：{', '.join(missing)}；需要 date 和 close。")
    if "volume" not in frame.columns:
        frame["volume"] = np.nan

    dates = pd.to_datetime(frame["date"], errors="coerce")
    if dates.isna().any():
        examples = frame.loc[dates.isna(), "date"].astype(str).head(3).tolist()
        raise DataValidationError(f"date 列有 {int(dates.isna().sum())} 个无法解析的值，例如：{examples}")
    close = pd.to_numeric(frame["close"], errors="coerce")
    if close.isna().any() or not np.isfinite(close.to_numpy(dtype=float)).all():
        raise DataValidationError("close 列必须全部为有限数值，不能包含空值、文本或无穷大。")
    if (close <= 0).any():
        raise DataValidationError(
            f"close 列必须为正数，发现 {int((close <= 0).sum())} 行非正价格。"
        )
    volume = pd.to_numeric(frame["volume"], errors="coerce")
    if (~np.isfinite(volume.dropna().to_numpy(dtype=float))).any() or (volume.dropna() < 0).any():
        raise DataValidationError("volume 列只能包含非负有限数值或空值。")

    clean = pd.DataFrame({"date": dates, "close": close, "volume": volume})
    raw_rows = len(clean)
    unsorted = not clean["date"].is_monotonic_increasing
    duplicate_mask = clean["date"].duplicated(keep="last")
    duplicate_count = int(duplicate_mask.sum())
    clean = clean.loc[~duplicate_mask].sort_values("date").reset_index(drop=True)
    if len(clean) < MIN_OBSERVATIONS:
        raise DataValidationError(
            f"清洗后仅有 {len(clean)} 行，至少需要 {MIN_OBSERVATIONS} 行才能完成全部指标与异常检测。"
        )

    weekend_rows = int((clean["date"].dt.day_of_week >= 5).sum())
    gaps = clean["date"].diff().dt.days.dropna()
    warnings: list[str] = []
    if duplicate_count:
        warnings.append(f"发现 {duplicate_count} 条重复日期记录，已保留每个日期的最后一条。")
    if unsorted:
        warnings.append("原始日期未升序排列，已在加载时按日期排序。")
    if weekend_rows:
        warnings.append(
            f"数据含 {weekend_rows} 条周末记录，请确认数据口径；本项目不自动过滤周末，以免改变样本。"
        )
    if clean["volume"].isna().all():
        warnings.append("未提供有效成交量：成交量图与量能指标将跳过，异常模型改用收益与波动特征。")
    elif clean["volume"].isna().any():
        warnings.append("成交量存在空值，异常模型会对缺失的交易量变化特征按 0 处理。")

    quality: dict[str, Any] = {
        # 报告只需记录数据文件名；不要把本机绝对路径写入可分享的交付产物。
        "source_file": path.name,
        "raw_rows": raw_rows,
        "clean_rows": int(len(clean)),
        "duplicate_dates_removed": duplicate_count,
        "was_sorted": not unsorted,
        "weekend_rows": weekend_rows,
        "missing_close": 0,
        "missing_volume": int(clean["volume"].isna().sum()),
        "has_volume": bool(clean["volume"].notna().any()),
        "start": clean["date"].iloc[0].strftime("%Y-%m-%d"),
        "end": clean["date"].iloc[-1].strftime("%Y-%m-%d"),
        "max_calendar_gap_days": int(gaps.max()) if len(gaps) else 0,
        "warnings": warnings,
    }
    return clean, quality
