from __future__ import annotations

from job_agent.memory import LongTermMemory


def _state(user_id: str, application_id: str, session_id: str) -> dict:
    return {
        "user_id": user_id,
        "application_id": application_id,
        "session_id": session_id,
        "created_at": "2026-08-16 12:00:00",
        "resume_text": "Python LangGraph Chroma 项目经验",
        "jd_text": "招聘 AI Agent 应用开发工程师",
        "jd_analysis": {
            "position_title": "AI Agent 应用开发工程师",
            "company_name": "示例科技",
            "keywords": ["Python", "LangGraph"],
        },
        "match_result": {
            "score": 80,
            "matched_skills": ["Python"],
            "missing_skills": ["评测体系"],
            "shortcomings": ["缺少线上指标"],
        },
        "optimized_resume": {},
        "resume_strategy": {},
        "resume_profile": {},
        "quality_report": {},
        "interview_pack": [],
        "report_markdown": "# 报告\n\nPython LangGraph",
    }


def test_application_memory_is_idempotent_and_user_scoped(isolated_settings) -> None:
    memory = LongTermMemory(isolated_settings)
    alice_state = _state("alice", "alice-app", "run_a")

    first = memory.store_application(alice_state)
    count_after_first = memory.collection.count()
    second = memory.store_application({**alice_state, "session_id": "run_b"})

    assert first["stored"] is True
    assert second["stored"] is True
    assert second["replaced"] == first["count"]
    assert memory.collection.count() == count_after_first

    memory.store_application(_state("bob", "bob-app", "run_c"))
    alice_hits = memory.search("Python LangGraph", n_results=20, user_id="alice")
    bob_hits = memory.search("Python LangGraph", n_results=20, user_id="bob")

    assert alice_hits and bob_hits
    assert {hit["metadata"]["user_id"] for hit in alice_hits} == {"alice"}
    assert {hit["metadata"]["user_id"] for hit in bob_hits} == {"bob"}
