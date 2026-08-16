from __future__ import annotations

from pathlib import Path

import pytest

from job_agent.config import Settings


@pytest.fixture
def isolated_settings(tmp_path: Path) -> Settings:
    data_dir = tmp_path / "data"
    settings = Settings(
        project_root=tmp_path,
        data_dir=data_dir,
        chroma_dir=data_dir / "chroma",
        output_dir=tmp_path / "outputs",
        logs_dir=tmp_path / "logs",
        checkpoint_path=data_dir / "checkpoints.sqlite3",
        openai_api_key="",
        allow_rule_fallback=True,
        chroma_collection="test_jobflow_memory",
    )
    for path in (
        settings.data_dir,
        settings.chroma_dir,
        settings.output_dir,
        settings.logs_dir,
    ):
        path.mkdir(parents=True, exist_ok=True)
    return settings
