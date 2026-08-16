"""无公司名 JD 的端到端回归测试。

覆盖真实工作流：JD 中有“团队成员有效沟通”等任职要求，但没有公司字段时，
报告基本信息必须显示“未知公司”，不能把任职要求误当公司名。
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
    jd = """
岗位名称：跟进游戏开发进程

岗位职责：
1. 跟进游戏开发进程，确保设计理念和实际执行符合预期。
2. 参与玩法需求评审，记录问题并推动后续修正。

任职要求：
1. 良好的团队合作意识，能够与团队成员有效沟通。
2. 熟悉游戏开发流程，理解策划、程序、美术协作方式。
"""

    state = JobWorkflowAgent().run(resume_text=resume, jd_input=jd)
    report_head = state["report_markdown"][:900]

    assert state["jd_analysis"]["company_name"] == "未知公司", state["jd_analysis"]
    assert state["jd_analysis"]["position_title"] == "未知岗位", state["jd_analysis"]
    assert state["jd_analysis"]["metadata_quality"]["company_source"] == "缺失", state["jd_analysis"]
    assert state["jd_analysis"]["metadata_quality"]["title_source"] == "缺失", state["jd_analysis"]
    assert all("岗位名称" not in item for item in state["jd_analysis"]["core_responsibilities"]), state["jd_analysis"]
    assert "目标公司：未知公司" in report_head, report_head
    assert "公司字段来源：缺失" in report_head, report_head
    assert "目标公司：良好的团队合作意识" not in report_head, report_head
    assert "目标公司：团队成员有效沟通" not in report_head, report_head
    assert "目标岗位：未知岗位" in report_head, report_head
    assert "目标岗位：跟进游戏开发进程" not in report_head, report_head
    assert "申请未知公司" not in state["cover_letter"], state["cover_letter"]

    print("no company jd e2e test ok")
    print(f"report={state['report_path']}")


if __name__ == "__main__":
    main()
