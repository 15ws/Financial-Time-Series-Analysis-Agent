"""A small boundary around TaskWeaver.

Only this module knows about TaskWeaver's application API.  The rest of the
project talks to an LLM service using the standard ``CompletionService``
interface, so switching the LLM vendor never touches the LangGraph nodes.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

from src.config import PROJECT_ROOT, Settings


class TaskWeaverUnavailable(RuntimeError):
    """TaskWeaver is not installed or did not finish a round."""


@dataclass
class TaskWeaverTrace:
    """Auditable evidence that a TaskWeaver round ran its code interpreter."""

    round_id: str = ""
    code_blocks: list[str] = field(default_factory=list)
    execution_statuses: list[str] = field(default_factory=list)
    execution_results: list[str] = field(default_factory=list)
    artifact_paths: list[str] = field(default_factory=list)

    @property
    def execution_outcome(self) -> str:
        """The last real execution verdict, normalised for reports and the CLI."""

        verdicts = [
            status.strip().upper()
            for status in self.execution_statuses
            if status.strip().upper() in {"SUCCESS", "FAILURE"}
        ]
        return verdicts[-1] if verdicts else "NOT_EXECUTED"

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_id": self.round_id,
            "code_blocks": self.code_blocks,
            "execution_statuses": self.execution_statuses,
            "execution_outcome": self.execution_outcome,
            "execution_results": self.execution_results,
            "artifact_paths": self.artifact_paths,
        }


class TaskWeaverAdapter:
    """Own one TaskWeaver application and run isolated chat rounds."""

    def __init__(self, settings: Settings, offline: bool = False) -> None:
        self.settings = settings
        self.offline = offline
        self._app: Any = None
        self._lock = threading.Lock()
        self._mock: Any = None
        self.last_trace = TaskWeaverTrace()

    def _taskweaver_config(self) -> dict[str, Any]:
        """Build a secret-free-at-rest config from environment settings.

        All endpoints go through the official OpenAI-compatible service.
        The role-specific ``use_example`` switches avoid loading TaskWeaver's
        bundled GPT example prompts, which are unrelated to this task.
        """

        api_base = self.settings.api_base
        api_key = self.settings.api_key
        model = self.settings.model
        response_format = self.settings.response_format
        if self.offline:
            if self._mock is None:
                from src.mock_llm import MockLLMServer

                self._mock = MockLLMServer()
                self._mock.start_background()
            api_base, api_key = self._mock.base_url, "local-mock-key"
            model, response_format = "mock-fin-analyst", "text"
        return {
            "llm.api_type": "openai",
            "llm.api_base": api_base,
            "llm.api_key": api_key,
            "llm.model": model,
            "llm.response_format": response_format,
            "llm.use_mock": False,
            # TaskWeaver 的 OpenAI 插件命名空间是 ``llm.openai``（不是 ``openai``）。
            # 参数名写错会被静默忽略，而插件默认 top_p=0，部分兼容端点会直接返回 400。
            "llm.openai.temperature": 0.0,
            "llm.openai.top_p": self.settings.top_p,
            # Planner 要在一个 JSON 里同时输出 plan 与完整解读，2048 会截断。
            "llm.openai.max_tokens": self.settings.max_tokens,
            "planner.use_example": False,
            "code_generator.use_example": False,
            # TaskWeaver 默认请求 Docker daemon；本机演示默认使用其本地内核。
            # local 模式会在当前用户权限下执行 Planner 生成的代码，保持
            # code_verification_on=True，不要把这个边界当作强安全沙箱。
            "execution_service.kernel_mode": self.settings.kernel_mode,
            "code_interpreter.code_verification_on": True,
            "code_interpreter.max_retry_count": 1,
            "session.max_internal_chat_round_num": 8,
        }

    def _ensure_app(self) -> Any:
        if self._app is not None:
            return self._app
        try:
            from taskweaver.app import TaskWeaverApp
        except ImportError as exc:  # pragma: no cover - depends on optional runtime
            raise TaskWeaverUnavailable(
                "TaskWeaver 未安装。请运行：pip install -r requirements-taskweaver.txt"
            ) from exc

        project_dir = PROJECT_ROOT / self.settings.tw_project_dir
        project_dir.mkdir(parents=True, exist_ok=True)
        (project_dir / "plugins").mkdir(exist_ok=True)
        config_path = project_dir / "taskweaver_config.json"
        if not config_path.exists():
            # No secrets here: runtime config is supplied in memory above.
            config_path.write_text("{}\n", encoding="utf-8")
        try:
            self._app = TaskWeaverApp(
                app_dir=str(project_dir), config=self._taskweaver_config()
            )
        except Exception as exc:
            raise TaskWeaverUnavailable(f"TaskWeaver 初始化失败：{type(exc).__name__}") from exc
        return self._app

    def chat(self, prompt: str, offline_responses: list[str] | None = None) -> str:
        """Run one TaskWeaver round and return only the final User-facing post."""

        with self._lock:
            app = self._ensure_app()
            self.last_trace = TaskWeaverTrace()
            if self.offline:
                if not offline_responses:
                    raise TaskWeaverUnavailable("离线模式缺少本地模型代答")
                assert self._mock is not None
                self._mock.enqueue(offline_responses)
            session = app.get_session()
            try:
                round_obj = session.send_message(prompt)
                if round_obj.state != "finished":
                    raise TaskWeaverUnavailable(
                        f"TaskWeaver 会话未完成（state={round_obj.state}）"
                    )
                user_posts = [p for p in round_obj.post_list if p.send_to == "User"]
                if not user_posts or not user_posts[-1].message.strip():
                    raise TaskWeaverUnavailable("TaskWeaver 未返回最终消息")
                trace = TaskWeaverTrace(round_id=round_obj.id)
                for post in round_obj.post_list:
                    for attachment in post.attachment_list:
                        kind = getattr(attachment.type, "value", str(attachment.type))
                        content = attachment.content
                        if kind == "reply_content" and isinstance(content, str):
                            trace.code_blocks.append(content)
                        elif kind == "execution_status" and isinstance(content, str):
                            trace.execution_statuses.append(content)
                        elif kind == "execution_result" and isinstance(content, str):
                            trace.execution_results.append(content)
                        elif kind == "artifact_paths":
                            if isinstance(content, list):
                                trace.artifact_paths.extend(str(p) for p in content)
                            elif content:
                                trace.artifact_paths.append(str(content))
                self.last_trace = trace
                return user_posts[-1].message
            except TaskWeaverUnavailable:
                raise
            except Exception as exc:
                raise TaskWeaverUnavailable(
                    f"TaskWeaver 执行失败（{type(exc).__name__}）"
                ) from exc
            finally:
                try:
                    session.stop()
                except Exception:
                    pass

    def close(self) -> None:
        with self._lock:
            if self._app is not None:
                try:
                    self._app.stop()
                finally:
                    self._app = None
            if self._mock is not None:
                self._mock.close()
                self._mock = None
