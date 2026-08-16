"""数字媒体/游戏策划类简历质量回归测试。"""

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
    resume = """
姓名：李四

教育背景：
某大学 数字媒体技术 本科
主修课程：数字媒体后期制作（90 分）、场景设计与表现（90 分）、交互设计理论与方法（93 分）、Python 基础与数据分析（90 分）、Web 前端开发实验（90 分）、影视创意设计（90 分）、3D 场景建模（94 分）、数据可视化设计及实现（94 分）、设计心理学
第十七届计算机设计大赛 荣获省级三等奖

实习/工作经历：
展板平面设计、文书等工作，熟悉办公软件与办事流程。
深圳中孚恒生科技 担任场景设计师（3D 场景建模、Unity 游戏开发） 2025.06-2025.10，2026.06.01-至今
参与 AI 驱动游戏项目开发，结合 AI 工具辅助完成游戏世界观构建、角色设定、场景概念设计及游戏内容生产流程优化。

专业能力：
AI与游戏策划：了解大语言模型（LLM）基础应用，掌握 Prompt 设计方法，能够利用 AI 辅助完成 NPC 角色设定、剧情设计、任务设计及游戏内容生产。
常用 AI：Codex、ComfyUI 工作流，混元 3D，ChatGPT（重度使用），DeepSeek、WorkBuddy、火山方舟。
Unity 开发：熟悉 Unity 引擎工作流程，掌握 C# 基础开发，能够完成场景搭建、UI 交互、动画控制、游戏逻辑实现。
"""
    jd = """
岗位职责：
1. 协助游戏策划师进行游戏设计，包括但不限于文案的提出与实施。
2. 跟进游戏开发进程，确保设计理念和实际执行符合预期。
任职要求：
1. 具备良好的创意思维和对游戏设计的热情，有一定的文案策划功底。（应届生）
2. 熟悉游戏引擎操作，有相关游戏开发经验者优先。
"""

    state = JobWorkflowAgent().run(resume_text=resume, jd_input=jd)
    profile = state["resume_profile"]
    optimized = state["optimized_resume"]
    full_patch = optimized.get("full_resume_patch", "")
    report = state["report_markdown"]

    project_names = "\n".join(project.get("name", "") for project in profile.get("projects", []))
    project_text = "\n".join(
        "\n".join(project.get("rewrite", []))
        for project in optimized.get("copy_ready_projects", [])
    )

    assert "主修课程" not in project_names, project_names
    assert "AI与游戏策划：了解" not in project_names, project_names
    assert "主修课程" not in full_patch, full_patch
    assert "90 分" not in full_patch, full_patch
    assert "负责“主修课程" not in report, report
    assert "负责“AI与游戏策划" not in report, report
    assert "求职目标：未知岗位" not in full_patch, full_patch
    assert "适合未知岗位" not in report, report
    assert "AI与游戏策划" in full_patch or "Unity 开发" in full_patch, full_patch
    assert "参与 AI 驱动游戏项目开发" in project_text or "参与 AI驱动游戏项目开发" in project_text, project_text
    assert "- 深圳中孚恒生科技 担任场景设计师" not in full_patch, full_patch
    assert "Python、C#" not in optimized.get("copy_ready_summary", ""), optimized.get("copy_ready_summary", "")
    assert "Unity" in full_patch, full_patch
    assert "游戏策划/内容设计" in full_patch, full_patch
    assert "游戏引擎/交互实现" in full_patch, full_patch
    assert "文案策划：简历中未看到直接项目证据" not in report, report

    print("game resume quality test ok")
    print(f"report={state['report_path']}")


if __name__ == "__main__":
    main()
