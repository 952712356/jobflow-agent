"""报告输出质量回归测试。

用于验证标题清洗、简历证据抽取、评分置信度和求职信格式。
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from job_agent.tools import (  # noqa: E402
    _extract_evidence_lines,
    _fallback_cover_letter,
    _fallback_jd_analysis,
    _fallback_match_result,
    _fallback_quality_report,
    _fallback_resume_profile,
    _normalize_jd_analysis,
)


def main() -> None:
    resume = (PROJECT_ROOT / "examples" / "demo_resume.txt").read_text(encoding="utf-8")
    jd = (PROJECT_ROOT / "examples" / "demo_jd.txt").read_text(encoding="utf-8")

    jd_analysis = _fallback_jd_analysis(jd)
    assert jd_analysis["position_title"] == "AI Agent 产品研发工程师", jd_analysis["position_title"]
    assert jd_analysis["company_name"] == "某 C 端生产力应用团队", jd_analysis["company_name"]
    assert all(not item.startswith(("1.", "2.", "3.", "4.")) for item in jd_analysis["core_responsibilities"])

    profile = _fallback_resume_profile(resume)
    project_names = [item["name"] for item in profile["projects"]]
    assert "智能知识库问答 Demo" in project_names, project_names
    assert all("求职方向" not in name for name in project_names), project_names
    assert all("项目经历" not in name for name in project_names), project_names
    assert all("实习经历" not in name for name in project_names), project_names

    evidence = _extract_evidence_lines(resume, ["Python", "FastAPI", "Prompt", "知识库"], limit=8)
    joined_evidence = "\n".join(evidence)
    assert "求职方向" not in joined_evidence, joined_evidence
    assert "Python、FastAPI、SQL" not in joined_evidence, joined_evidence
    assert "搭建问答接口" in joined_evidence, joined_evidence

    match = _fallback_match_result(resume, jd_analysis)
    if match["score"] < 55:
        assert match["match_confidence"] == "低", match

    cover_letter = _fallback_cover_letter(jd_analysis, match, profile)
    assert "\n\n" in cover_letter, cover_letter
    assert "重点关注1." not in cover_letter, cover_letter
    assert "公司：" not in cover_letter, cover_letter
    assert "名称 AI Agent" not in cover_letter, cover_letter

    short_jd = _fallback_jd_analysis("岗位名称：AI Agent 产品研发工程师")
    short_match = _fallback_match_result(resume, short_jd)
    short_quality = _fallback_quality_report(resume, short_jd, short_match, profile)
    short_cover_letter = _fallback_cover_letter(short_jd, short_match, profile)
    assert short_jd["company_name"] == "未知公司", short_jd["company_name"]
    assert short_quality["match_confidence"] == "低", short_quality
    assert "重点关注岗位名称" not in short_cover_letter, short_cover_letter

    no_company_jd = """
岗位名称：跟进游戏开发进程
岗位职责：
1. 跟进游戏开发进程，确保设计理念和实际执行符合预期。
2. 参与玩法需求评审，记录问题并推动后续修正。
任职要求：
1. 良好的团队合作意识，能够与团队成员有效沟通。
2. 熟悉游戏开发流程，理解策划、程序、美术协作方式。
"""
    no_company = _fallback_jd_analysis(no_company_jd)
    assert no_company["company_name"] == "未知公司", no_company
    assert no_company["position_title"] == "未知岗位", no_company
    assert "团队成员有效沟通" not in no_company["company_name"], no_company["company_name"]

    no_title_company_jd = """
岗位职责：
1. 跟进游戏开发进程，确保设计理念和实际执行符合预期。
2. 维护版本计划，协调策划、程序、美术处理问题。
任职要求：
1. 良好的团队合作意识，能够与团队成员有效沟通。
"""
    no_title_company = _fallback_jd_analysis(no_title_company_jd)
    assert no_title_company["position_title"] == "未知岗位", no_title_company
    assert no_title_company["company_name"] == "未知公司", no_title_company

    hallucinated = _normalize_jd_analysis(
        {
            "position_title": "跟进游戏开发进程，确保设计理念和实际执行符合预期",
            "company_name": "良好的团队合作意识，能够与团队成员有效沟通",
            "core_responsibilities": ["跟进游戏开发进程，确保设计理念和实际执行符合预期"],
            "hard_skills": [],
            "keywords": ["团队成员有效沟通", "开发进程"],
        },
        no_title_company,
        jd_text=no_title_company_jd,
    )
    assert hallucinated["position_title"] == "未知岗位", hallucinated
    assert hallucinated["company_name"] == "未知公司", hallucinated
    assert hallucinated["metadata_quality"]["company_confidence"] == "低", hallucinated

    print("output quality test ok")


if __name__ == "__main__":
    main()
