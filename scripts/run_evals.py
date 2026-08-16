"""运行可复现的本地端到端黄金集评测。"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from job_agent.agent_graph import JobWorkflowAgent  # noqa: E402
from job_agent.config import Settings  # noqa: E402

REQUIRED_TOOLS = {
    "resume_profiler",
    "jd_parser",
    "resume_matcher",
    "resume_quality_checker",
    "resume_optimizer",
    "cover_letter_generator",
    "interview_predictor",
}
REQUIRED_SECTIONS = (
    "## 4. JD 核心需求拆解",
    "## 6. 简历匹配度评分",
    "## 7. 投递质量门与红旗检查",
    "## 9. 定制化简历修改成品",
    "## 11. 岗位专属面试题库与个人定制回答",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    cases = json.loads((PROJECT_ROOT / "evals" / "cases.json").read_text(encoding="utf-8"))
    runtime_root = Path(tempfile.mkdtemp(prefix="jobflow-eval-"))
    data_dir = runtime_root / "data"
    settings = Settings(
        project_root=PROJECT_ROOT,
        data_dir=data_dir,
        chroma_dir=data_dir / "chroma",
        output_dir=runtime_root / "outputs",
        logs_dir=runtime_root / "logs",
        checkpoint_path=data_dir / "checkpoints.sqlite3",
        openai_api_key="",
        allow_rule_fallback=True,
        chroma_collection="jobflow_eval_memory",
    )
    agent = JobWorkflowAgent(settings)
    results = []
    try:
        for case in cases:
            started = time.perf_counter()
            resume = (PROJECT_ROOT / case["resume_path"]).read_text(encoding="utf-8")
            if case.get("jd_path"):
                jd = (PROJECT_ROOT / case["jd_path"]).read_text(encoding="utf-8")
            else:
                jd = case["jd_text"]
            state = agent.run(resume_text=resume, jd_input=jd, user_id="eval_user")
            completed = set(state.get("completed_tools", []))
            report = state.get("report_markdown", "")
            metadata_pass = (
                state.get("jd_analysis", {}).get("company_name") == case["expected_company"]
                and state.get("jd_analysis", {}).get("position_title") == case["expected_title"]
            )
            result = {
                "id": case["id"],
                "passed": bool(
                    REQUIRED_TOOLS <= completed
                    and metadata_pass
                    and all(section in report for section in REQUIRED_SECTIONS)
                    and state.get("execution_mode") == "local_rules"
                ),
                "latency_ms": int((time.perf_counter() - started) * 1000),
                "tool_completion_rate": round(len(REQUIRED_TOOLS & completed) / len(REQUIRED_TOOLS), 3),
                "metadata_pass": metadata_pass,
                "report_sections_pass": all(section in report for section in REQUIRED_SECTIONS),
                "hallucination_findings": len(
                    state.get("hallucination_report", {}).get("findings", [])
                ),
                "execution_mode": state.get("execution_mode"),
            }
            results.append(result)
    finally:
        agent.close()

    payload = {
        "cases": results,
        "summary": {
            "passed": sum(1 for result in results if result["passed"]),
            "total": len(results),
            "pass_rate": round(
                sum(1 for result in results if result["passed"]) / max(1, len(results)),
                3,
            ),
        },
    }
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    if payload["summary"]["passed"] != payload["summary"]["total"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
