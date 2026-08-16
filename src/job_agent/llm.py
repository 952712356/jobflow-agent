"""OpenAI 兼容模型调用、重试与可观测性封装。"""

from __future__ import annotations

import json
import re
import time
from typing import Any

from .config import Settings, normalize_openai_base_url
from .models import LLMCallRecord
from .utils import extract_json_object


class LLMCallError(RuntimeError):
    """模型失败且配置禁止规则降级时抛出。"""


class LLMClient:
    """兼容 OpenAI Chat Completions 的本地 Agent 模型客户端。"""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model = settings.openai_model
        self.available = bool(settings.openai_api_key)
        self._client: Any | None = None
        self.last_error = ""
        self.call_records: list[LLMCallRecord] = []

        if self.available:
            try:
                from openai import OpenAI

                kwargs: dict[str, Any] = {
                    "api_key": settings.openai_api_key,
                    "timeout": settings.llm_timeout,
                }
                if settings.openai_base_url:
                    base_url, _ = normalize_openai_base_url(
                        settings.openai_base_url
                    )
                    kwargs["base_url"] = base_url
                self._client = OpenAI(**kwargs)
            except Exception as exc:  # pragma: no cover - dependency/runtime failure
                self.available = False
                self.last_error = self._redact_error(f"OpenAI 客户端初始化失败：{exc}")

    def reset_trace(self) -> None:
        self.call_records.clear()

    def trace_count(self) -> int:
        return len(self.call_records)

    def records_since(self, index: int) -> list[LLMCallRecord]:
        return [dict(item) for item in self.call_records[index:]]

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        fallback: str = "",
        *,
        operation: str = "text_generation",
    ) -> str:
        """生成文本，并按配置执行有限重试或显式规则降级。"""

        started = time.perf_counter()
        input_chars = len(system_prompt) + len(user_prompt)
        if not self.available or self._client is None:
            error = self.last_error or "未配置可用的模型 API。"
            return self._fallback_or_raise(
                fallback=fallback,
                operation=operation,
                attempts=0,
                started=started,
                input_chars=input_chars,
                error=error,
            )

        last_exc: Exception | None = None
        attempts = 0
        max_attempts = self.settings.llm_max_retries + 1
        for attempts in range(1, max_attempts + 1):
            try:
                text, usage = self._chat(system_prompt, user_prompt)
                self.last_error = ""
                self._record_call(
                    operation=operation,
                    status="model",
                    attempts=attempts,
                    started=started,
                    input_chars=input_chars,
                    output_chars=len(text),
                    usage=usage,
                )
                return text
            except Exception as exc:  # pragma: no cover - external service behavior
                last_exc = exc
                if attempts >= max_attempts or not self._is_retryable(exc):
                    break
                time.sleep(min(2.0, 0.4 * (2 ** (attempts - 1))))

        error = self._format_error(last_exc)
        self.last_error = error
        return self._fallback_or_raise(
            fallback=fallback,
            operation=operation,
            attempts=attempts,
            started=started,
            input_chars=input_chars,
            error=error,
        )

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        fallback: dict[str, Any],
        *,
        operation: str = "json_generation",
    ) -> dict[str, Any]:
        """要求模型返回 JSON；解析失败也会留下明确的降级记录。"""

        json_system = (
            f"{system_prompt}\n\n"
            "你必须只输出一个合法 JSON 对象，不要输出 Markdown，不要解释。"
        )
        text = self.generate_text(
            json_system,
            user_prompt,
            fallback="",
            operation=operation,
        )
        parsed = extract_json_object(text)
        if parsed:
            return parsed

        if text:
            error = "模型返回内容无法解析为 JSON 对象。"
            self.last_error = error
            if self.call_records:
                self.call_records[-1]["status"] = "fallback"
                self.call_records[-1]["error"] = error
            if not self.settings.allow_rule_fallback:
                if self.call_records:
                    self.call_records[-1]["status"] = "failed"
                raise LLMCallError(error)
        return fallback

    def _chat(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[str, dict[str, int]]:
        assert self._client is not None
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.settings.llm_temperature,
        }
        try:
            response = self._client.chat.completions.create(**kwargs)
        except Exception as exc:
            if not self._is_temperature_error(exc):
                raise
            kwargs.pop("temperature", None)
            response = self._client.chat.completions.create(**kwargs)

        content = response.choices[0].message.content
        if not content:
            raise ValueError("模型返回了空内容")
        text = content.strip() if isinstance(content, str) else json.dumps(
            content,
            ensure_ascii=False,
        )
        usage_obj = getattr(response, "usage", None)
        usage = {
            "prompt_tokens": int(getattr(usage_obj, "prompt_tokens", 0) or 0),
            "completion_tokens": int(
                getattr(usage_obj, "completion_tokens", 0) or 0
            ),
            "total_tokens": int(getattr(usage_obj, "total_tokens", 0) or 0),
        }
        return text, usage

    def _fallback_or_raise(
        self,
        *,
        fallback: str,
        operation: str,
        attempts: int,
        started: float,
        input_chars: int,
        error: str,
    ) -> str:
        status = "fallback" if self.settings.allow_rule_fallback else "failed"
        self._record_call(
            operation=operation,
            status=status,
            attempts=attempts,
            started=started,
            input_chars=input_chars,
            output_chars=len(fallback) if status == "fallback" else 0,
            error=error,
        )
        if status == "failed":
            raise LLMCallError(error)
        return fallback

    def _record_call(
        self,
        *,
        operation: str,
        status: str,
        attempts: int,
        started: float,
        input_chars: int,
        output_chars: int,
        usage: dict[str, int] | None = None,
        error: str = "",
    ) -> None:
        usage = usage or {}
        self.call_records.append(
            LLMCallRecord(
                operation=operation,
                status=status,
                model=self.model,
                attempts=attempts,
                duration_ms=max(0, int((time.perf_counter() - started) * 1000)),
                input_chars=input_chars,
                output_chars=output_chars,
                prompt_tokens=usage.get("prompt_tokens", 0),
                completion_tokens=usage.get("completion_tokens", 0),
                total_tokens=usage.get("total_tokens", 0),
                error=error,
            )
        )

    def _format_error(self, exc: Exception | None) -> str:
        if exc is None:
            return "模型调用失败。"
        return self._redact_error(f"{type(exc).__name__}: {exc}")

    def _redact_error(self, message: str) -> str:
        redacted = str(message)
        if self.settings.openai_api_key:
            redacted = redacted.replace(self.settings.openai_api_key, "[REDACTED]")
        redacted = re.sub(r"\bsk-[A-Za-z0-9_-]{8,}\b", "[REDACTED]", redacted)
        redacted = re.sub(
            r"(?i)(api[-_ ]?key\s*[=:]\s*)\S+",
            r"\1[REDACTED]",
            redacted,
        )
        return redacted[:500]

    @staticmethod
    def _is_temperature_error(exc: Exception) -> bool:
        message = str(exc).lower()
        return "temperature" in message and any(
            token in message for token in ("unsupported", "not support", "invalid")
        )

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        status_code = getattr(exc, "status_code", None)
        if status_code in {408, 409, 429}:
            return True
        if isinstance(status_code, int) and status_code >= 500:
            return True
        name = type(exc).__name__.lower()
        message = str(exc).lower()
        retry_tokens = (
            "timeout",
            "connection",
            "temporarily unavailable",
            "rate limit",
            "429",
            "502",
            "503",
            "504",
        )
        return any(token in name or token in message for token in retry_tokens)
