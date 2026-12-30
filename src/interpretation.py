"""Structured interpretation, local grounding, and anti-hallucination checks."""

from __future__ import annotations

import json
import re
from decimal import Decimal, InvalidOperation
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from .planning import FOCUS_LABELS


class InterpretationFormatError(ValueError):
    """The LLM output does not contain a usable JSON object."""


class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    finding_id: str = Field(min_length=1, max_length=32)
    comment: str = Field(min_length=4, max_length=500)

    @field_validator("comment")
    @classmethod
    def clean_comment(cls, value: str) -> str:
        return value.strip()


class Interpretation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    headline: str = Field(min_length=4, max_length=120)
    summary: str = Field(min_length=12, max_length=1200)
    observations: list[Observation] = Field(min_length=1, max_length=8)
    risks: list[Annotated[str, Field(min_length=4, max_length=300)]] = Field(min_length=1, max_length=5)
    methodology_note: str = Field(min_length=4, max_length=500)

    @model_validator(mode="after")
    def unique_findings(self) -> "Interpretation":
        ids = [item.finding_id for item in self.observations]
        if len(ids) != len(set(ids)):
            raise ValueError("observations 中的 finding_id 不能重复。")
        return self


_NUMBER = re.compile(r"(?<![A-Za-z0-9_])[-+]?\d[\d,]*(?:\.\d+)?")
# “1) …… 2) …… 3）”中的序号是排版，不是金融数值。只移除句首或
# 强标点之后的短序号及紧随其后的列表标记，不跳过正文里的数字。
_LIST_ENUMERATOR = re.compile(r"(^|[。；;！？!?\n：:])\s*[（(]?\d{1,2}\s*(?:[)）、]|[.．](?=\D))")


def _normalize_number(token: str) -> str:
    cleaned = token.replace(",", "")
    if cleaned.startswith("+"):
        cleaned = cleaned[1:]
    try:
        number = Decimal(cleaned)
    except InvalidOperation:
        return cleaned
    if number == 0:
        return "0"
    normalized = format(number.normalize(), "f")
    return normalized


def numeric_tokens(text: str) -> set[str]:
    return {_normalize_number(match.group(0)) for match in _NUMBER.finditer(text)}


def _grounding_text(text: str) -> str:
    """Ignore list labels while keeping every substantive numeric claim."""
    return _LIST_ENUMERATOR.sub(r"\1", text)


def extract_interpretation(raw: str | dict[str, Any]) -> dict[str, Any]:
    """Extract the first JSON object, tolerating code fences or a short preamble."""
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        raise InterpretationFormatError("解读输出为空。")
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    if start < 0:
        raise InterpretationFormatError("解读输出中没有可解析的 JSON 对象。")
    try:
        candidate, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError as exc:
        # 不要退而提取嵌套的 observation：半截外层 JSON 里的内层对象
        # 语法可能完整，却会伪装成“顶层 schema 错误”，误导重试。
        raise InterpretationFormatError(
            "解读输出中的 JSON 对象不完整或语法无效（可能被截断），请补全闭合括号后重试。"
        ) from exc
    if not isinstance(candidate, dict):
        raise InterpretationFormatError("解读输出中的 JSON 顶层必须是对象。")
    return candidate


def validate_interpretation(
    raw: str | dict[str, Any], findings: list[dict[str, Any]]
) -> tuple[Interpretation | None, list[str]]:
    """Validate schema, allowed evidence IDs, and literal numeric grounding."""
    try:
        payload = extract_interpretation(raw)
    except InterpretationFormatError as exc:
        return None, [str(exc)]
    try:
        parsed = Interpretation.model_validate(payload)
    except ValidationError as exc:
        messages = []
        for error in exc.errors():
            location = ".".join(str(part) for part in error["loc"])
            messages.append(f"{location}: {error['msg']}")
        return None, ["结构化解读不符合 schema：" + "；".join(messages[:8])]

    allowed_ids = {item["id"] for item in findings}
    issues: list[str] = []
    for observation in parsed.observations:
        if observation.finding_id not in allowed_ids:
            issues.append(
                f"observations 引用了不存在的 finding_id={observation.finding_id!r}；仅允许 {sorted(allowed_ids)}。"
            )
    evidence_text = "\n".join(
        [item["label"] for item in findings]
        + [item["value"] for item in findings]
        + [item["detail"] for item in findings]
    )
    allowed_numbers = numeric_tokens(evidence_text)
    narrative_parts = [parsed.headline, parsed.summary, parsed.methodology_note]
    narrative_parts.extend(item.comment for item in parsed.observations)
    narrative_parts.extend(parsed.risks)
    unsupported = sorted(numeric_tokens(_grounding_text("\n".join(narrative_parts))) - allowed_numbers)
    if unsupported:
        issues.append(
            "以下数字未在证据中原样出现，禁止自行计算、换算或四舍五入：" + "、".join(unsupported[:12])
        )
    if issues:
        return None, issues
    return parsed, []


def build_local_interpretation(findings: list[dict[str, Any]], focus: list[str]) -> dict[str, Any]:
    """A transparent rule-based baseline used offline or after LLM failures."""
    by_id = {item["id"]: item for item in findings}
    focus_ids = {
        "trend": "trend",
        "momentum": "momentum",
        "risk": "risk",
        "stationarity": "stationarity",
        "anomaly": "anomaly",
        "volume": "volume",
    }
    ordered_ids: list[str] = []
    for item in focus:
        finding_id = focus_ids[item]
        if finding_id not in ordered_ids and finding_id in by_id:
            ordered_ids.append(finding_id)
    # Risk and anomaly context is always useful, even for a focused question.
    for finding_id in ("risk", "anomaly"):
        if finding_id not in ordered_ids and finding_id in by_id:
            ordered_ids.append(finding_id)
    observations = [
        {"finding_id": finding_id, "comment": by_id[finding_id]["detail"]} for finding_id in ordered_ids
    ]
    labels = "、".join(FOCUS_LABELS[item] for item in focus)
    summary = " ".join(by_id[finding_id]["value"] + "。" for finding_id in ordered_ids)
    return {
        "headline": f"金融时序复盘：重点关注{labels}",
        "summary": summary,
        "observations": observations,
        "risks": [
            "异常点只是历史样本中的统计离群信号，不等同于基本面利空或交易指令。",
            "历史波动、回撤与夏普比率基于样本估计，不保证未来表现；合成数据结果不可当作实盘依据。",
        ],
        "methodology_note": "离线规则模板：所有数字原样取自后端证据，未调用大模型生成结论。",
    }
