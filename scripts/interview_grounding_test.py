"""面试回答事实接地回归测试。

覆盖用户截图中出现的软性幻觉：未验证的团队协作经历、跨团队机制、线上指标、
转化留存等内容不能被写成候选人的可用回答。
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from test_runtime import isolate_test_runtime  # noqa: E402

isolate_test_runtime()

from job_agent.agent_graph import JobWorkflowAgent  # noqa: E402
from job_agent.tools import (  # noqa: E402
    _fallback_jd_analysis,
    _fallback_match_result,
    _fallback_resume_profile,
    _interview_tool,
    audit_generated_text_for_hallucination,
)


class SoftHallucinationLLM:
    """返回未接地的协作/指标类泛化回答。"""

    def generate_json(self, *_args, **_kwargs) -> dict:
        return {
            "questions": [
                {
                    "type": "综合",
                    "question": f"Q{index}",
                    "answer": "建议结合真实团队协作经历，突出业务指标、线上指标、转化/留存和跨团队协作机制。",
                }
                for index in range(1, 11)
            ]
        }


def main() -> None:
    resume = """
姓名：王五
项目经历：
个人知识库问答 Demo
使用 Python 和 FastAPI 搭建问答接口，整理业务文档并设计 Prompt 模板。

技能：
Python、FastAPI、Prompt
"""
    jd = """
岗位职责：
1. 参与 AI 应用功能开发，关注用户任务流程。
2. 需要理解 RAG、LangGraph、工具调用和效果评估。
"""

    findings = audit_generated_text_for_hallucination(
        "建议结合真实团队协作经历，突出业务指标、线上指标、转化/留存和跨团队协作机制。",
        resume,
        jd,
        "面试回答",
    )
    assert any("团队/跨团队协作经历" in item for item in findings), findings
    assert any("数据指标/实验经历" in item for item in findings), findings

    jd_analysis = _fallback_jd_analysis(jd)
    profile = _fallback_resume_profile(resume)
    match = _fallback_match_result(resume, jd_analysis)
    state = {
        "resume_text": resume,
        "jd_text": jd,
        "jd_analysis": jd_analysis,
        "resume_profile": profile,
        "match_result": match,
    }
    result = _interview_tool(state, SoftHallucinationLLM(), SimpleNamespace(max_llm_context_chars=4000))
    interview_text = "\n".join(
        f"{item.get('question', '')}\n{item.get('answer', '')}"
        for item in result["interview_pack"]
    )
    assert result.get("hallucination_events"), result
    forbidden = [
        "真实团队协作经历",
        "跨团队协作机制",
        "线上指标",
        "业务指标",
        "转化/留存",
        "你的简历里哪一段经历",
        "协作交付能力",
        "需求理解、方案实现和结果复盘",
    ]
    for phrase in forbidden:
        assert phrase not in interview_text, interview_text

    workflow_state = JobWorkflowAgent().run(resume_text=resume, jd_input=jd)
    report = workflow_state["report_markdown"]
    assert "### 原简历明示技能（证据过滤后）" in report, report
    assert "### 简历已体现技能" not in report, report
    for phrase in forbidden:
        assert phrase not in report, report
    profile_skills = workflow_state["resume_profile"]["skills"]
    assert "LangGraph" not in profile_skills, profile_skills
    assert "RAG" not in profile_skills, profile_skills

    print("interview grounding test ok")
    print(f"report={workflow_state['report_path']}")


if __name__ == "__main__":
    main()
