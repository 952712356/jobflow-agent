"""幻觉守卫回归测试。

用假 LLM 故意返回虚构公司、指标、年限和高强度表述，验证工具层会回退到本地可信输出。
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from job_agent.agent_graph import JobWorkflowAgent  # noqa: E402
from job_agent.tools import (  # noqa: E402
    _cover_letter_tool,
    _fallback_jd_analysis,
    _fallback_match_result,
    _fallback_resume_profile,
    _interview_tool,
    audit_generated_text_for_hallucination,
)


class FakeLLM:
    """返回固定幻觉内容的假模型。"""

    def generate_text(self, *_args, **_kwargs) -> str:
        return "我曾在字节跳动公司主导推荐系统项目，拥有5年经验，提升转化率30%。"

    def generate_json(self, *_args, **_kwargs) -> dict:
        return {
            "questions": [
                {
                    "type": "项目",
                    "question": f"Q{index}",
                    "answer": "我在字节跳动公司主导千万级平台上线，提升留存30%。",
                }
                for index in range(1, 11)
            ]
        }


def main() -> None:
    resume = (PROJECT_ROOT / "examples" / "demo_resume.txt").read_text(encoding="utf-8")
    jd_text = (PROJECT_ROOT / "examples" / "demo_jd.txt").read_text(encoding="utf-8")
    jd_analysis = _fallback_jd_analysis(jd_text)
    profile = _fallback_resume_profile(resume)
    match = _fallback_match_result(resume, jd_analysis)
    state = {
        "resume_text": resume,
        "jd_text": jd_text,
        "jd_analysis": jd_analysis,
        "resume_profile": profile,
        "match_result": match,
    }
    settings = SimpleNamespace(max_llm_context_chars=4000)

    findings = audit_generated_text_for_hallucination(
        "我在字节跳动公司主导项目，拥有5年经验，提升转化率30%。",
        resume,
        jd_text,
        "测试文本",
    )
    assert any("字节跳动公司" in item for item in findings), findings
    assert any("主导" in item for item in findings), findings
    assert any("5年经验" in item or "5 年经验" in item for item in findings), findings
    assert any("30%" in item for item in findings), findings

    cover_result = _cover_letter_tool(state, FakeLLM(), settings)
    assert "字节跳动公司" not in cover_result["cover_letter"], cover_result
    assert "提升转化率30%" not in cover_result["cover_letter"], cover_result
    assert cover_result.get("hallucination_events"), cover_result

    interview_result = _interview_tool(state, FakeLLM(), settings)
    interview_text = "\n".join(item["answer"] for item in interview_result["interview_pack"])
    assert "字节跳动公司" not in interview_text, interview_text
    assert "千万级平台" not in interview_text, interview_text
    assert "提升留存30%" not in interview_text, interview_text
    assert interview_result.get("hallucination_events"), interview_result

    agent = JobWorkflowAgent.__new__(JobWorkflowAgent)
    normalized_reflection = agent._normalize_reflection(
        {"needs_revision": False, "issues": [], "fixes": [], "summary": "模型认为没有问题"},
        {"needs_revision": True, "issues": ["本地发现幻觉风险"], "fixes": ["回退到可信输出"], "summary": "本地要求修正"},
    )
    assert normalized_reflection["needs_revision"] is True, normalized_reflection
    assert "本地发现幻觉风险" in normalized_reflection["issues"], normalized_reflection

    print("hallucination guard test ok")


if __name__ == "__main__":
    main()
