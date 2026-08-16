"""本地核心链路烟测。

不依赖 API Key；用于确认 LangGraph、工具调用、Chroma 记忆和报告导出可用。
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from test_runtime import isolate_test_runtime  # noqa: E402

isolate_test_runtime()

from job_agent.agent_graph import JobWorkflowAgent  # noqa: E402


def main() -> None:
    resume = (PROJECT_ROOT / "examples" / "demo_resume.txt").read_text(encoding="utf-8")
    jd = (PROJECT_ROOT / "examples" / "demo_jd.txt").read_text(encoding="utf-8")

    agent = JobWorkflowAgent()
    state = agent.run(resume_text=resume, jd_input=jd)

    assert state["completed_tools"] == [
        "resume_profiler",
        "jd_parser",
        "resume_matcher",
        "resume_quality_checker",
        "resume_optimizer",
        "cover_letter_generator",
        "interview_predictor",
    ]
    assert 0 <= int(state["match_result"]["score"]) <= 100
    assert state["resume_profile"]["skills"]
    assert state["match_result"]["score_breakdown"]
    assert state["quality_report"]["final_verdict"]
    assert Path(state["report_path"]).exists()
    assert "全流程求职智能工作流报告" in state["report_markdown"]

    memory_answer = agent.answer_memory_question("我之前投递过什么岗位？")
    assert "投递" in memory_answer or "记录" in memory_answer

    print("smoke test ok")
    print(f"score={state['match_result']['score']}")
    print(f"report={state['report_path']}")


if __name__ == "__main__":
    main()
