from __future__ import annotations

import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest

from job_agent.agent_graph import JobWorkflowAgent, WorkflowRunError

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_end_to_end_workflow_is_durable_and_observable(isolated_settings) -> None:
    resume = (PROJECT_ROOT / "examples" / "demo_resume.txt").read_text(encoding="utf-8")
    jd = (PROJECT_ROOT / "examples" / "demo_jd.txt").read_text(encoding="utf-8")
    agent = JobWorkflowAgent(isolated_settings)
    try:
        first = agent.run(resume_text=resume, jd_input=jd)
        memory_count = agent.memory.collection.count()
        second = agent.run(resume_text=resume, jd_input=jd)

        assert first["application_id"] == second["application_id"]
        assert first["session_id"] != second["session_id"]
        assert first["execution_mode"] == "local_rules"
        assert first["llm_trace"]
        assert {item["status"] for item in first["llm_trace"]} == {"fallback"}
        assert "模型调用指标" in first["report_markdown"]
        assert "规则降级" in first["report_markdown"]
        assert Path(first["report_path"]).exists()
        assert agent.memory.collection.count() == memory_count

        with sqlite3.connect(isolated_settings.checkpoint_path) as connection:
            checkpoint_count = connection.execute(
                "SELECT COUNT(*) FROM checkpoints"
            ).fetchone()[0]
        assert checkpoint_count > 0
    finally:
        agent.close()


def test_interrupted_workflow_can_resume_from_sqlite(isolated_settings) -> None:
    resume = (PROJECT_ROOT / "examples" / "demo_resume.txt").read_text(encoding="utf-8")
    jd = (PROJECT_ROOT / "examples" / "demo_jd.txt").read_text(encoding="utf-8")
    failing_settings = replace(isolated_settings, allow_rule_fallback=False)
    failing_agent = JobWorkflowAgent(failing_settings)
    try:
        with pytest.raises(WorkflowRunError) as error:
            failing_agent.run(resume_text=resume, jd_input=jd)
        session_id = error.value.session_id
    finally:
        failing_agent.close()

    recovered_agent = JobWorkflowAgent(isolated_settings)
    try:
        state = recovered_agent.resume(session_id)
        assert state["session_id"] == session_id
        assert state["execution_mode"] == "local_rules"
        assert set(state["completed_tools"]) == {
            "resume_profiler",
            "jd_parser",
            "resume_matcher",
            "resume_quality_checker",
            "resume_optimizer",
            "cover_letter_generator",
            "interview_predictor",
        }
        assert Path(state["report_path"]).exists()
    finally:
        recovered_agent.close()
