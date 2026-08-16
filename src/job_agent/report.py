"""Markdown 报告生成与导出。"""

from __future__ import annotations

from typing import Any

from .config import Settings
from .models import JobAgentState
from .utils import ensure_parent, markdown_list, now_file_stamp, sanitize_filename


def render_markdown_report(state: JobAgentState) -> str:
    """把 Agent 状态渲染成完整求职复盘 Markdown。"""

    jd = state.get("jd_analysis", {})
    match = state.get("match_result", {})
    profile = state.get("resume_profile", {})
    quality = state.get("quality_report", {})
    strategy = state.get("resume_strategy", {})
    optimized = state.get("optimized_resume", {})
    reflection = state.get("reflection", {})
    hallucination = state.get("hallucination_report", {})
    title = jd.get("position_title", "未知岗位")
    company = jd.get("company_name", "未知公司")

    lines = [
        "# 全流程求职智能工作流报告",
        "",
        "## 1. 基本信息",
        "",
        f"- 生成时间：{state.get('created_at', '')}",
        f"- 会话 ID：{state.get('session_id', '')}",
        f"- 投递 ID：{state.get('application_id', '')}",
        f"- 执行模式：{state.get('execution_mode', '未知')}",
        f"- 目标公司：{company}",
        f"- 目标岗位：{title}",
        f"- 匹配度评分：**{match.get('score', 0)} / 100**（{match.get('level', '未知')}）",
        f"- 公司字段来源：{jd.get('metadata_quality', {}).get('company_source', '未知')}，置信度：{jd.get('metadata_quality', {}).get('company_confidence', '未知')}",
        f"- 岗位字段来源：{jd.get('metadata_quality', {}).get('title_source', '未知')}，置信度：{jd.get('metadata_quality', {}).get('title_confidence', '未知')}",
        "",
        "## 2. Agent 自主规划",
        "",
        _render_plan(state.get("plan", [])),
        "",
        "## 3. 工具调用轨迹",
        "",
        _render_tool_trace(state.get("tool_trace", [])),
        "",
        "### 模型调用指标",
        "",
        _render_llm_trace(state.get("llm_trace", [])),
        "",
        "## 4. JD 核心需求拆解",
        "",
        f"- 岗位级别：{jd.get('seniority', '未知')}",
        f"- 领域判断：{jd.get('domain', '未知')}",
        "",
        "### 核心职责",
        "",
        markdown_list(jd.get("core_responsibilities", [])),
        "",
        "### 硬技能要求",
        "",
        markdown_list(jd.get("hard_skills", [])),
        "",
        "### 软技能 / 协作要求",
        "",
        markdown_list(jd.get("soft_skills", [])),
        "",
        "### 高频关键词",
        "",
        markdown_list(jd.get("keywords", [])),
        "",
        "### JD 元信息质量",
        "",
        _render_jd_metadata_quality(jd.get("metadata_quality", {})),
        "",
        "## 5. 简历画像摘要",
        "",
        "### 求职方向",
        "",
        markdown_list(profile.get("target_roles", [])),
        "",
        "### 原简历明示技能（证据过滤后）",
        "",
        "- 仅展示简历原文技能区、能力描述或经历证据中可以定位到的技能词；JD 关键词不会自动算作候选人技能。",
        "",
        markdown_list(profile.get("skills", [])),
        "",
        "### 项目证据摘要",
        "",
        _render_resume_projects(profile.get("projects", [])),
        "",
        "### 简历原始风险",
        "",
        markdown_list(profile.get("red_flags", [])),
        "",
        "## 6. 简历匹配度评分",
        "",
        f"**综合评分：{match.get('score', 0)} / 100**",
        "",
        f"评分解释：{match.get('score_reason', '暂无')}",
        "",
        "### 分数拆解",
        "",
        _render_score_breakdown(match.get("score_breakdown", {}), match.get("match_confidence", "")),
        "",
        "### 已匹配能力",
        "",
        markdown_list(match.get("matched_skills", [])),
        "",
        "### 简历证据",
        "",
        markdown_list(match.get("evidence", [])),
        "",
        "## 7. 投递质量门与红旗检查",
        "",
        f"- 匹配置信度：{quality.get('match_confidence', match.get('match_confidence', '未知'))}",
        f"- 质量门结论：{quality.get('final_verdict', '暂无')}",
        "",
        "### 红旗风险",
        "",
        markdown_list(quality.get("red_flags", [])),
        "",
        "### 证据缺口",
        "",
        markdown_list(quality.get("evidence_gaps", [])),
        "",
        "### 关键词质量说明",
        "",
        markdown_list(quality.get("keyword_quality_notes", [])),
        "",
        "### 下一步动作",
        "",
        markdown_list(quality.get("next_actions", [])),
        "",
        "## 8. 简历短板清单与优化建议",
        "",
        "### 短板清单",
        "",
        markdown_list(match.get("shortcomings", [])),
        "",
        "### 缺口技能",
        "",
        markdown_list(match.get("missing_skills", [])),
        "",
        "### 优化优先级",
        "",
        markdown_list(match.get("optimization_priorities", [])),
        "",
        "## 9. 定制化简历修改成品",
        "",
        "### 可直接复制的投递版简历片段",
        "",
        _render_copy_ready_resume(optimized),
        "",
        "### 按原简历逐项替换清单",
        "",
        _render_resume_edit_plan(optimized.get("resume_edit_plan", [])),
        "",
        "### 暂不写入简历正文的补强路线",
        "",
        optimized.get("copy_ready_gap_statement", "暂无"),
        "",
        f"候选人定位：{strategy.get('positioning', '暂无')}",
        "",
        "### 改写原则",
        "",
        markdown_list(strategy.get("rewrite_principles", [])),
        "",
        "### 定制化岗位匹配段落",
        "",
        optimized.get("job_matching_paragraph", "暂无"),
        "",
        "### ATS 关键词",
        "",
        markdown_list(optimized.get("ats_keywords", [])),
        "",
        f"> 真实性说明：{optimized.get('truthfulness_note', '所有内容需以真实经历为准。')}",
        "",
        "## 10. 个性化求职信",
        "",
        state.get("cover_letter", "暂无"),
        "",
        "## 11. 岗位专属面试题库与个人定制回答",
        "",
        _render_interview_pack(state.get("interview_pack", [])),
        "",
        "## 12. 自我反思与二次校验",
        "",
        f"- 是否需要修正：{ '是' if reflection.get('needs_revision') else '否' }",
        f"- 反思结论：{reflection.get('summary', '暂无')}",
        "",
        "### 发现的问题",
        "",
        markdown_list(reflection.get("issues", [])),
        "",
        "### 修正动作",
        "",
        markdown_list(reflection.get("fixes", [])),
        "",
        "### 幻觉风险审计",
        "",
        _render_hallucination_report(hallucination),
        "",
        "## 13. 本次求职复盘",
        "",
        _render_review(state),
    ]
    return "\n".join(lines).strip() + "\n"


def export_markdown_report(
    state: JobAgentState,
    settings: Settings,
) -> tuple[str, str]:
    """保存 Markdown 报告并返回内容与路径。"""

    markdown = state.get("report_markdown") or render_markdown_report(state)
    jd = state.get("jd_analysis", {})
    company = sanitize_filename(str(jd.get("company_name", "未知公司")), "company")
    title = sanitize_filename(str(jd.get("position_title", "未知岗位")), "position")
    session_suffix = sanitize_filename(state.get("session_id", "")[-10:], "session")
    filename = f"{now_file_stamp()}_{company}_{title}_{session_suffix}.md"
    path = settings.output_dir / filename
    ensure_parent(path)
    path.write_text(markdown, encoding="utf-8")
    return markdown, str(path)


def _render_plan(plan: list[dict[str, Any]]) -> str:
    """渲染规划步骤。"""

    if not plan:
        return "- 暂无规划记录"
    lines = []
    for index, item in enumerate(plan, start=1):
        tool = item.get("tool_name", "unknown_tool")
        reason = item.get("reason", "无说明")
        lines.append(f"{index}. `{tool}`：{reason}")
    return "\n".join(lines)


def _render_tool_trace(trace: list[dict[str, Any]]) -> str:
    """渲染工具调用轨迹。"""

    if not trace:
        return "- 暂无工具调用记录"
    return "\n".join(
        f"- `{item.get('tool_name', '')}`：{item.get('status', '')}，{item.get('summary', '')}"
        for item in trace
    )


def _render_llm_trace(trace: list[dict[str, Any]]) -> str:
    """渲染不含提示词正文的模型调用指标。"""

    if not trace:
        return "- 本次没有模型调用"
    model_calls = sum(1 for item in trace if item.get("status") == "model")
    fallback_calls = sum(1 for item in trace if item.get("status") == "fallback")
    failed_calls = sum(1 for item in trace if item.get("status") == "failed")
    total_tokens = sum(int(item.get("total_tokens", 0) or 0) for item in trace)
    duration_ms = sum(int(item.get("duration_ms", 0) or 0) for item in trace)
    lines = [
        f"- 汇总：模型成功 {model_calls} 次，规则降级 {fallback_calls} 次，失败 {failed_calls} 次",
        f"- 总耗时：{duration_ms} ms；已报告 Token：{total_tokens}",
    ]
    for index, item in enumerate(trace, start=1):
        error = str(item.get("error", "")).strip()
        detail = (
            f"；原因：{error[:160]}" if error else ""
        )
        lines.append(
            f"- {index}. `{item.get('operation', 'generation')}`："
            f"{item.get('status', 'unknown')}，尝试 {item.get('attempts', 0)} 次，"
            f"{item.get('duration_ms', 0)} ms{detail}"
        )
    return "\n".join(lines)


def _render_resume_projects(projects: list[dict[str, Any]]) -> str:
    """渲染简历画像中的项目证据。"""

    if not projects:
        return "- 暂无项目证据"

    lines = []
    for index, project in enumerate(projects[:6], start=1):
        technologies = ", ".join(project.get("technologies", [])[:8]) or "未识别"
        evidence = "；".join(project.get("evidence", [])[:2]) or "未体现"
        metrics = "；".join(project.get("metrics", [])[:2]) or "未体现"
        lines.append(f"{index}. {project.get('name', '未命名项目')}：技术 {technologies}；证据 {evidence}；指标 {metrics}")
    return "\n".join(lines)


def _render_score_breakdown(breakdown: dict[str, Any], confidence: str) -> str:
    """渲染匹配分拆解。"""

    if not breakdown:
        return "- 暂无分数拆解"

    label_map = {
        "skill_coverage": "硬技能覆盖",
        "keyword_coverage": "关键词覆盖",
        "semantic_similarity": "语义相似",
        "evidence_density": "证据密度",
        "quantification_penalty": "量化缺失惩罚",
    }
    lines = [
        f"- {label_map.get(key, key)}：{value}"
        for key, value in breakdown.items()
    ]
    if confidence:
        lines.append(f"- 匹配置信度：{confidence}")
    return "\n".join(lines)


def _render_jd_metadata_quality(metadata: dict[str, Any]) -> str:
    """渲染 JD 岗位/公司字段的来源与置信度。"""

    if not metadata:
        return "- 暂无元信息审计记录"
    lines = [
        f"- 公司字段来源：{metadata.get('company_source', '未知')}，置信度：{metadata.get('company_confidence', '未知')}",
        f"- 岗位字段来源：{metadata.get('title_source', '未知')}，置信度：{metadata.get('title_confidence', '未知')}",
    ]
    risk_notes = metadata.get("risk_notes", [])
    if risk_notes:
        lines.append("- 元信息风险：" + "；".join(risk_notes[:4]))
    return "\n".join(lines)


def _render_copy_ready_resume(optimized: dict[str, Any]) -> str:
    """渲染可直接复制的简历成品区。"""

    full_patch = optimized.get("full_resume_patch", "")
    if full_patch:
        return f"```text\n{full_patch}\n```"

    lines = ["```text"]
    summary = optimized.get("copy_ready_summary", "")
    if summary:
        lines.extend(["【简历摘要】", summary, ""])
    skills = optimized.get("copy_ready_skills", [])
    if skills:
        lines.append("【技能区】")
        lines.extend(f"- {item}" for item in skills)
        lines.append("")
    projects = optimized.get("copy_ready_projects", [])
    if projects:
        lines.append("【项目经历】")
        for project in projects:
            bullets = [item for item in project.get("rewrite", []) if item]
            if not bullets:
                continue
            lines.append(str(project.get("project_name", "项目经历")))
            lines.extend(f"- {item}" for item in bullets)
            lines.append("")
    lines.append("```")
    return "\n".join(lines)


def _render_resume_edit_plan(plan: list[dict[str, Any]]) -> str:
    """渲染逐项替换清单，方便用户照着修改简历。"""

    if not plan:
        return "- 暂无逐项替换清单"

    lines: list[str] = []
    for index, item in enumerate(plan, start=1):
        module = item.get("module", f"模块 {index}")
        source_text = item.get("source_text", "原简历未识别到对应内容")
        replace_with = item.get("replace_with", "暂无")
        why_changed = item.get("why_changed", "提升与岗位匹配度。")
        lines.extend(
            [
                f"#### {index}. {module}",
                "",
                "原简历内容：",
                "",
                f"```text\n{source_text}\n```",
                "",
                "修改后直接替换为：",
                "",
                f"```text\n{replace_with}\n```",
                "",
                f"修改原因：{why_changed}",
                "",
            ]
        )
    return "\n".join(lines).strip()


def _render_interview_pack(pack: list[dict[str, str]]) -> str:
    """渲染面试题库。"""

    if not pack:
        return "- 暂无面试题"
    lines = []
    for index, item in enumerate(pack, start=1):
        lines.extend(
            [
                f"### Q{index}. [{item.get('type', '综合')}] {item.get('question', '')}",
                "",
                item.get("answer", ""),
                "",
            ]
        )
    return "\n".join(lines).strip()


def _render_hallucination_report(report: dict[str, Any]) -> str:
    """渲染事实接地与幻觉风险审计。"""

    if not report:
        return "- 暂无幻觉风险审计记录"
    lines = [
        f"- 风险等级：{report.get('risk_level', '未知')}",
        f"- 已检查区域：{', '.join(report.get('checked_sections', [])) or '暂无'}",
        "",
        "#### 守卫规则",
        "",
        markdown_list(report.get("guardrails", [])),
        "",
        "#### 命中风险",
        "",
        markdown_list(report.get("findings", [])),
    ]
    return "\n".join(lines).strip()


def _render_review(state: JobAgentState) -> str:
    """生成本次求职复盘。"""

    jd = state.get("jd_analysis", {})
    match = state.get("match_result", {})
    optimized = state.get("optimized_resume", {})
    quality = state.get("quality_report", {})
    score = int(match.get("score", 0) or 0)
    title = str(jd.get("position_title", ""))

    verdict = quality.get("final_verdict", "")
    if verdict == "优先投递" or score >= 80:
        conclusion = "该岗位值得优先投递，建议同步准备项目深挖与业务理解问题。"
    elif verdict == "优化后投递" or score >= 65:
        conclusion = "该岗位具备投递价值，但简历需要先补强关键词和项目证据。"
    else:
        conclusion = "该岗位当前匹配度一般，建议先补齐核心技能或选择更贴近背景的岗位。"

    target_action = (
        f"围绕 {title} 完成一版真实简历优化。"
        if title and title != "未知岗位"
        else "先确认 JD 的明确岗位名称，再基于真实经历完成简历定制。"
    )
    lines = [
        f"- 投递建议：{conclusion}",
        f"- 质量门结论：{verdict or '暂无'}",
        f"- 下一步动作：{target_action}",
        "- 面试准备：优先准备最相关项目的 STAR 复盘、岗位缺口的诚实补强回答。",
        f"- 简历投递关键词：{', '.join(optimized.get('ats_keywords', [])[:10]) or '暂无'}",
    ]
    return "\n".join(lines)
