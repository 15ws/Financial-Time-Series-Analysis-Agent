"""Public entry point used by the CLI and tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.config import PROJECT_ROOT, Settings
from src.outputs import new_run_dir, write_json

from .graph import build_analysis_graph
from .taskweaver_adapter import TaskWeaverAdapter


def run_analysis(
    query: str,
    csv_path: str | Path,
    output_root: str | Path,
    *,
    offline: bool = False,
    verify_code: bool = False,
    adapter: TaskWeaverAdapter | None = None,
    run_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run the graph for one query and persist a trace even on failure."""

    settings = Settings.from_env()
    owns_adapter = adapter is None
    if adapter is None:
        adapter = TaskWeaverAdapter(settings, offline=offline)
    out = Path(run_dir) if run_dir is not None else new_run_dir(Path(output_root))
    out.mkdir(parents=True, exist_ok=True)
    initial: dict[str, Any] = {
        "query": query,
        "csv_path": str(Path(csv_path).resolve()),
        "output_dir": str(out.resolve()),
        "offline": offline,
        "verify_code": verify_code,
        "model_label": (
            "mock-fin-analyst (loopback SSE)"
            if offline
            else settings.model
        ),
        "stage_logs": [],
        "interpretation_history": [],
    }
    graph = build_analysis_graph(adapter, offline=offline)
    try:
        result = graph.invoke(initial)
    except Exception as exc:
        failure = {
            "status": "error",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "query": query,
        }
        write_json(out / "failure.json", failure)
        raise
    finally:
        if owns_adapter:
            adapter.close()

    trace_path = out / "trace.json"
    write_json(
        trace_path,
        {
            "status": result.get("status"),
            "query": query,
            "nodes": result.get("stage_logs", []),
            "retry_counts": {
                "anomaly": result.get("retry_count", 0),
                "grounding": result.get("grounding_retries", 0),
                "interpretation_attempts": result.get("interpret_attempts", 0),
            },
            "interpretation_history": result.get("interpretation_history", []),
            "code_review": result.get("code_review", {}),
            "taskweaver_trace": result.get("tw_trace", {}),
            "taskweaver_interpretation_trace": result.get("interpretation_trace", {}),
            "failure_path": result.get("failure_path", ""),
            "error": result.get("error", ""),
        },
    )
    return result
