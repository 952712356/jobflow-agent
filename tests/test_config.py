from __future__ import annotations

from pathlib import Path

import pytest

from job_agent.config import (
    detect_model_provider,
    get_settings,
    normalize_openai_base_url,
)


def test_explicit_runtime_directory_overrides_dotenv(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("JOBFLOW_RUNTIME_DIR", str(tmp_path))

    settings = get_settings()

    assert settings.data_dir == tmp_path / "data"
    assert settings.output_dir == tmp_path / "outputs"


@pytest.mark.parametrize(
    ("raw_url", "expected"),
    [
        (
            "https://ark.cn-beijing.volces.com/api/v3/responses",
            "https://ark.cn-beijing.volces.com/api/v3",
        ),
        (
            "https://ark.cn-beijing.volces.com/api/v3/chat/completions/",
            "https://ark.cn-beijing.volces.com/api/v3",
        ),
        (
            "https://api.openai.com/v1/responses",
            "https://api.openai.com/v1",
        ),
    ],
)
def test_action_endpoint_is_normalized_to_api_root(
    raw_url: str,
    expected: str,
) -> None:
    normalized, endpoint_removed = normalize_openai_base_url(raw_url)

    assert normalized == expected
    assert endpoint_removed is True


@pytest.mark.parametrize(
    "raw_url",
    [
        "ark.cn-beijing.volces.com/api/v3",
        "ftp://api.example.com/v1",
        "https://user:password@api.example.com/v1",
        "https://api.example.com/v1?token=secret",
    ],
)
def test_invalid_base_url_is_rejected(raw_url: str) -> None:
    with pytest.raises(ValueError):
        normalize_openai_base_url(raw_url)


def test_provider_is_detected_after_endpoint_normalization() -> None:
    assert (
        detect_model_provider(
            "https://ark.cn-beijing.volces.com/api/v3/responses"
        )
        == "火山方舟（北京）"
    )
    assert detect_model_provider("https://api.deepseek.com") == "DeepSeek 官方"
