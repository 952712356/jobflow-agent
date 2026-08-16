"""可复制简历成品回归测试。"""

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

    state = JobWorkflowAgent().run(resume_text=resume, jd_input=jd)
    optimized = state["optimized_resume"]
    full_patch = optimized.get("full_resume_patch", "")

    assert "【简历摘要】" in full_patch, full_patch
    assert "【技能区】" in full_patch, full_patch
    assert "【项目经历】" in full_patch, full_patch
    assert "智能知识库问答 Demo" in full_patch, full_patch
    assert "使用 Python、FastAPI 搭建知识库问答接口" in full_patch, full_patch
    assert "个人作品集网站" in full_patch, full_patch
    assert "【能力亮点】\n- 负责使用 Python" not in full_patch, full_patch
    assert "【缺口补强说明】" not in full_patch, full_patch
    assert "在未完成实践前，不把这些能力描述为已独立负责或熟练掌握" not in full_patch, full_patch
    assert "LangGraph" not in full_patch, full_patch
    assert "Function Calling" not in full_patch, full_patch
    assert "已有4 段" not in full_patch, full_patch
    assert "使用SQL" not in full_patch, full_patch
    assert "使用数据分析、Pandas，使用 Pandas" not in full_patch, full_patch
    assert "### 可直接复制的投递版简历片段" in state["report_markdown"], state["report_markdown"]
    assert "### 按原简历逐项替换清单" in state["report_markdown"], state["report_markdown"]
    assert "### 暂不写入简历正文的补强路线" in state["report_markdown"], state["report_markdown"]
    assert "```text" in state["report_markdown"], state["report_markdown"]
    assert "修改后直接替换为：" in state["report_markdown"], state["report_markdown"]
    assert "copy_ready_gap_statement" not in state["report_markdown"], state["report_markdown"]
    assert "#### 7. 暂不写入简历正文的补强项" not in state["report_markdown"], state["report_markdown"]
    assert "针对AI Agent 产品研发工程师岗位仍需补强" in state["report_markdown"], state["report_markdown"]
    assert "掌握/使用" not in full_patch, full_patch
    assert "数据分析自动化脚本" in full_patch, full_patch
    assert "使用 Pandas 清洗、汇总运营数据并输出日报指标" in full_patch, full_patch

    project_text = "\n".join(
        "\n".join(project.get("rewrite", []))
        for project in optimized.get("copy_ready_projects", [])
    )
    assert "围绕岗位关键词" not in project_text, project_text
    assert "岗位关键词" not in project_text, project_text
    assert "建议补充" not in project_text, project_text
    assert "如有真实数据" not in project_text, project_text
    assert "后续简历优化应" not in full_patch, full_patch

    project_map = {
        project.get("project_name", ""): "\n".join(project.get("rewrite", []))
        for project in optimized.get("copy_ready_projects", [])
    }
    assert "数据分析自动化脚本" in project_map, project_map
    assert "FastAPI" not in project_map.get("数据分析自动化脚本", ""), project_map
    assert "OpenAI" not in project_map.get("数据分析自动化脚本", ""), project_map
    assert "OpenAI" not in project_map.get("个人作品集网站", ""), project_map
    assert "LangGraph" not in project_text, project_text
    assert "Function Calling" not in project_text, project_text

    print("copy ready resume test ok")
    print(f"report={state['report_path']}")


if __name__ == "__main__":
    main()
