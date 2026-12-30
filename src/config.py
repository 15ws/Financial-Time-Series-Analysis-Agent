"""Runtime settings. Secrets are read from the environment, never committed."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env", override=False)

MIN_OBSERVATIONS = 60
DEFAULT_LOOKBACK = 120
MIN_CONTAMINATION = 0.005
MAX_CONTAMINATION = 0.30


@dataclass(frozen=True)
class Settings:
    """Model credentials and paths needed only by the TaskWeaver interpreter."""

    api_key: str = field(default="", repr=False)
    api_base: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    response_format: str = "text"
    top_p: float = 0.9
    max_tokens: int = 8192
    kernel_mode: str = "local"
    tw_project_dir: Path = PROJECT_ROOT / "tw_project"

    def __post_init__(self) -> None:
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("LLM_TOP_P 必须在 (0, 1] 范围内")
        if not 256 <= self.max_tokens <= 32768:
            raise ValueError("LLM_MAX_TOKENS 必须在 [256, 32768] 范围内")

    @classmethod
    def from_env(cls) -> "Settings":
        kernel_mode = os.getenv("TASKWEAVER_KERNEL_MODE", "local").strip().lower()
        if kernel_mode not in {"local", "container"}:
            raise ValueError("TASKWEAVER_KERNEL_MODE 只能是 local 或 container")
        return cls(
            api_key=os.getenv("LLM_API_KEY", "").strip(),
            api_base=os.getenv("LLM_API_BASE", "https://api.openai.com/v1").strip(),
            model=os.getenv("LLM_MODEL", "gpt-4o-mini").strip(),
            response_format=os.getenv("LLM_RESPONSE_FORMAT", "text").strip(),
            top_p=float(os.getenv("LLM_TOP_P", "0.9")),
            max_tokens=int(os.getenv("LLM_MAX_TOKENS", "8192")),
            kernel_mode=kernel_mode,
            tw_project_dir=Path(os.getenv("TASKWEAVER_PROJECT_DIR", str(PROJECT_ROOT / "tw_project"))),
        )

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and self.api_base and self.model)

    def describe(self) -> dict[str, object]:
        """Public metadata; it is safe to include this in a report."""
        return {
            "configured": self.is_configured,
            "api_base": self.api_base,
            "model": self.model,
            "response_format": self.response_format,
        }
