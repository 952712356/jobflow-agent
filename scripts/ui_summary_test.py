"""Gradio 结果概览组件回归测试。"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from job_agent.ui import render_workflow_summary  # noqa: E402


def main() -> None:
    html = render_workflow_summary(
        {
            "jd_analysis": {
                "company_name": "某 C 端生产力应用团队",
                "position_title": "AI Agent 产品研发工程师",
            },
            "match_result": {
                "score": 24,
                "level": "偏低",
                "matched_skills": ["Python", "FastAPI"],
                "missing_skills": ["LangGraph", "RAG"],
                "match_confidence": "低",
            },
            "quality_report": {
                "final_verdict": "暂缓投递",
                "match_confidence": "低",
            },
            "completed_tools": ["resume_profiler", "jd_parser"],
            "report_path": "E:\\kaifa\\outputs\\demo.md",
        }
    )
    assert "24/100" in html, html
    assert "暂缓投递" in html, html
    assert "LangGraph, RAG" in html, html
    assert "result-panel" in html, html
    print("ui summary test ok")


if __name__ == "__main__":
    main()
