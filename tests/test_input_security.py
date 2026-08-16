from __future__ import annotations

import pytest

from job_agent.document_loader import _validate_fetch_url, load_jd_text


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8000/admin",
        "http://localhost/private",
        "http://169.254.169.254/latest/meta-data",
        "ftp://example.com/job.txt",
        "http://user:password@example.com/job",
    ],
)
def test_private_or_unsafe_jd_urls_are_blocked(url: str) -> None:
    with pytest.raises(ValueError):
        _validate_fetch_url(url, allow_private_urls=False)


def test_plain_jd_text_does_not_trigger_network(isolated_settings) -> None:
    jd = "岗位：AI 应用开发工程师\n要求：熟悉 Python、LangGraph 和 RAG。"

    assert load_jd_text(jd, isolated_settings) == jd
