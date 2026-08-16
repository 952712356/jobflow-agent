from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from job_agent.llm import LLMCallError, LLMClient


def test_rule_fallback_is_explicit_and_observable(isolated_settings) -> None:
    client = LLMClient(isolated_settings)

    result = client.generate_text("system", "user", fallback="local answer")

    assert result == "local answer"
    assert client.call_records[-1]["status"] == "fallback"
    assert client.call_records[-1]["attempts"] == 0
    assert "API" in client.call_records[-1]["error"]


def test_disabling_rule_fallback_fails_closed(isolated_settings) -> None:
    settings = replace(isolated_settings, allow_rule_fallback=False)
    client = LLMClient(settings)

    with pytest.raises(LLMCallError):
        client.generate_json("system", "user", fallback={"ok": False})

    assert client.call_records[-1]["status"] == "failed"


def test_provider_errors_are_redacted_before_tracing(isolated_settings) -> None:
    secret = "sk-super-secret-value"
    settings = replace(isolated_settings, openai_api_key=secret)
    client = LLMClient(settings)

    class FailingCompletions:
        def create(self, **_kwargs):
            raise RuntimeError(f"request rejected: api_key={secret}")

    client._client = SimpleNamespace(
        chat=SimpleNamespace(completions=FailingCompletions())
    )
    result = client.generate_text("system", "user", fallback="local")

    assert result == "local"
    assert secret not in client.call_records[-1]["error"]
    assert "[REDACTED]" in client.call_records[-1]["error"]


def test_client_never_uses_action_endpoint_as_base_url(
    monkeypatch,
    isolated_settings,
) -> None:
    captured: dict = {}

    def fake_openai(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace()

    monkeypatch.setattr("openai.OpenAI", fake_openai)
    settings = replace(
        isolated_settings,
        openai_api_key="sk-test-value",
        openai_base_url=(
            "https://ark.cn-beijing.volces.com/api/v3/responses"
        ),
    )

    client = LLMClient(settings)

    assert client.available is True
    assert captured["base_url"] == "https://ark.cn-beijing.volces.com/api/v3"
