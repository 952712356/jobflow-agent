"""关键词质量回归测试。

用于验证 JD 关键词不会包含通用套话、残缺短语和带“的”的碎片词。
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from job_agent.tools import (  # noqa: E402
    _fallback_jd_analysis,
    _normalize_jd_analysis,
    _normalize_match_result,
    _normalize_resume_optimization,
)

DIRTY_TERMS = {
    "的提出与实施",
    "沟通协调",
    "方案实施",
    "团队协作",
    "相关经验",
    "算法团队协作",
    "长期记忆和结果评估",
    "2. 与产品",
    "2",
    "建设 RAG",
    "结果评估。 2",
    "Calling",
    "有 AI Agent",
    "公司：某 C 端生产力应用团队",
    "FastAPI 或类似后端框架",
    "自动化工具或 C 端产品项目经验优先",
    "项目经验",
}


def main() -> None:
    jd_text = """
    AI Agent 应用工程师
    职责：负责 LangGraph 智能体工作流编排，建设 RAG 知识库，设计 Chroma 向量数据库检索方案。
    要求：熟悉 Python、OpenAI API、Prompt Engineering、模型评估、数据分析。
    具备良好的沟通协调能力，参与方案实施和项目推进。
    """
    fallback = _fallback_jd_analysis(jd_text)
    parsed = {
        **fallback,
        "hard_skills": ["Python", "LangGraph", "沟通协调", "的提出与实施"],
        "keywords": [
            "的提出与实施",
            "方案实施",
            "算法团队协作",
            "长期记忆和结果评估",
            "2. 与产品",
            "2",
            "建设 RAG",
            "结果评估。 2",
            "Calling",
            "有 AI Agent",
            "公司：某 C 端生产力应用团队",
            "FastAPI 或类似后端框架",
            "自动化工具或 C 端产品项目经验优先",
            "项目经验",
            "RAG",
            "Chroma",
            "智能体",
            "数据分析",
        ],
        "soft_skills": ["沟通协调", "团队协作", "项目管理"],
    }

    jd = _normalize_jd_analysis(parsed, fallback)
    all_keywords = set(jd["hard_skills"] + jd["keywords"] + jd.get("soft_skills", []))
    assert not (DIRTY_TERMS & all_keywords), all_keywords
    assert "LangGraph" in jd["hard_skills"], jd["hard_skills"]
    assert "RAG" in jd["keywords"], jd["keywords"]
    assert "Chroma" in jd["keywords"], jd["keywords"]

    match = _normalize_match_result(
        {
            "score": 88,
            "matched_skills": ["Python", "沟通协调", "RAG"],
            "missing_skills": ["的提出与实施", "Chroma", "方案实施"],
            "evidence": ["使用 Python 开发 RAG 应用"],
            "shortcomings": ["缺少 Chroma 项目证据"],
            "optimization_priorities": ["补充 Chroma 向量数据库实践"],
            "score_reason": "关键词覆盖正常。",
        },
        {
            "score": 0,
            "level": "未知",
            "matched_skills": [],
            "missing_skills": [],
            "evidence": [],
            "shortcomings": [],
            "optimization_priorities": [],
            "score_reason": "",
        },
    )
    assert match["missing_skills"] == ["Chroma"], match["missing_skills"]

    _, optimized = _normalize_resume_optimization(
        {
            "resume_strategy": {"positioning": "面向 AI Agent 岗位。"},
            "optimized_resume": {
                "skill_section": ["Python", "沟通协调", "LangGraph"],
                "ats_keywords": ["的提出与实施", "RAG", "Chroma"],
                "experience_bullets": ["围绕 RAG 和 LangGraph 补充真实项目证据。"],
                "truthfulness_note": "所有内容必须基于真实经历。",
            },
        },
        {
            "resume_strategy": {
                "positioning": "",
                "rewrite_principles": [],
                "shortcomings": [],
                "optimization_suggestions": [],
            },
            "optimized_resume": {
                "targeted_summary": "",
                "skill_section": [],
                "experience_bullets": [],
                "job_matching_paragraph": "",
                "ats_keywords": [],
                "truthfulness_note": "所有内容必须基于真实经历。",
            },
        },
    )
    assert "沟通协调" not in optimized["skill_section"], optimized["skill_section"]
    assert "的提出与实施" not in optimized["ats_keywords"], optimized["ats_keywords"]

    print("keyword quality test ok")


if __name__ == "__main__":
    main()
