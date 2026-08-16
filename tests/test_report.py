from __future__ import annotations

from pathlib import Path

from job_agent.report import export_markdown_report


def test_report_names_include_session_identity(isolated_settings) -> None:
    base_state = {
        "created_at": "2026-08-16 12:00:00",
        "application_id": "application-a",
        "execution_mode": "local_rules",
        "jd_analysis": {
            "company_name": "示例科技",
            "position_title": "AI 工程师",
        },
        "report_markdown": "# 测试报告\n",
    }

    _, first_path = export_markdown_report(
        {**base_state, "session_id": "run_1111111111"},
        isolated_settings,
    )
    _, second_path = export_markdown_report(
        {**base_state, "session_id": "run_2222222222"},
        isolated_settings,
    )

    assert first_path != second_path
    assert Path(first_path).exists()
    assert Path(second_path).exists()
