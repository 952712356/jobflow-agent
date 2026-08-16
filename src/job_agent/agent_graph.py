"""LangGraph 主 Agent 状态机。"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import uuid
from copy import deepcopy
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from .config import Settings, get_settings
from .document_loader import load_jd_text
from .llm import LLMCallError, LLMClient
from .memory import LongTermMemory
from .models import JobAgentState
from .observability import configure_logging, log_event
from .report import export_markdown_report, render_markdown_report
from .tools import (
    audit_generated_text_for_hallucination,
    build_tool_registry,
    sanitize_keyword_list_for_output,
)
from .utils import clean_text, now_timestamp, polish_generated_text, stable_id, truncate_text


class WorkflowRunError(RuntimeError):
    """携带可恢复会话 ID 的工作流异常。"""

    def __init__(self, session_id: str, message: str) -> None:
        super().__init__(message)
        self.session_id = session_id


class JobWorkflowAgent:
    """全流程求职智能工作流 Agent。"""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.settings.data_dir.mkdir(parents=True, exist_ok=True)
        self.settings.output_dir.mkdir(parents=True, exist_ok=True)
        self.settings.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        configure_logging(self.settings)

        self.llm = LLMClient(self.settings)
        self.memory = LongTermMemory(self.settings)
        self.tools = build_tool_registry(self.llm, self.settings)
        self._run_lock = threading.RLock()
        self._checkpoint_connection = sqlite3.connect(
            self.settings.checkpoint_path,
            check_same_thread=False,
        )
        self._checkpoint_connection.execute("PRAGMA journal_mode=WAL")
        self._checkpointer = SqliteSaver(self._checkpoint_connection)
        self.graph = self._build_graph()

    def run(
        self,
        resume_text: str,
        jd_input: str,
        extra_profile: str = "",
        user_id: str = "local_user",
    ) -> JobAgentState:
        """执行一次完整求职工作流。"""

        normalized_resume = clean_text(resume_text)
        normalized_jd_input = clean_text(jd_input)
        normalized_user_id = clean_text(user_id) or "local_user"
        created_at = now_timestamp()
        application_id = stable_id(
            normalized_user_id,
            normalized_resume,
            normalized_jd_input,
        )
        session_id = f"run_{uuid.uuid4().hex}"
        initial_state: JobAgentState = {
            "session_id": session_id,
            "application_id": application_id,
            "user_id": normalized_user_id,
            "created_at": created_at,
            "resume_text": normalized_resume,
            "jd_input": normalized_jd_input,
            "extra_profile": clean_text(extra_profile),
            "messages": [],
            "short_memory": {},
            "memory_context": "",
            "plan": [],
            "pending_tools": [],
            "completed_tools": [],
            "tool_trace": [],
            "llm_trace": [],
            "execution_mode": "deterministic",
            "errors": [],
            "hallucination_events": [],
            "revision_round": 0,
        }
        config = {"configurable": {"thread_id": session_id}}
        with self._run_lock:
            self.llm.reset_trace()
            log_event(
                "workflow_start",
                session_id=session_id,
                application_id=application_id,
                user_id=normalized_user_id,
            )
            try:
                result = self.graph.invoke(initial_state, config=config)
            except Exception as exc:
                log_event(
                    "workflow_failed",
                    session_id=session_id,
                    application_id=application_id,
                    error=f"{type(exc).__name__}: {exc}",
                )
                raise WorkflowRunError(session_id, str(exc)) from exc
            log_event(
                "workflow_finish",
                session_id=session_id,
                application_id=application_id,
                execution_mode=result.get("execution_mode"),
                model_calls=sum(
                    1
                    for item in result.get("llm_trace", [])
                    if item.get("status") == "model"
                ),
                fallback_calls=sum(
                    1
                    for item in result.get("llm_trace", [])
                    if item.get("status") == "fallback"
                ),
                total_tokens=sum(
                    int(item.get("total_tokens", 0) or 0)
                    for item in result.get("llm_trace", [])
                ),
                score=result.get("match_result", {}).get("score"),
                report_path=result.get("report_path"),
            )
            return result

    def resume(self, session_id: str) -> JobAgentState:
        """从 SQLite 检查点继续一次未完成的工作流。"""

        session_id = clean_text(session_id)
        if not session_id:
            raise ValueError("会话 ID 不能为空。")
        config = {"configurable": {"thread_id": session_id}}
        snapshot = self.graph.get_state(config)
        if not snapshot.values:
            raise ValueError(f"没有找到会话 {session_id} 的检查点。")
        with self._run_lock:
            self.llm.reset_trace()
            return self.graph.invoke(None, config=config)

    def close(self) -> None:
        """释放本地检查点数据库连接。"""

        with self._run_lock:
            self._checkpoint_connection.close()

    def answer_memory_question(self, question: str) -> str:
        """查询长期记忆。"""

        with self._run_lock:
            self.llm.reset_trace()
            answer = self.memory.answer_question(question, self.llm)
        if not answer.references:
            return answer.answer

        lines = [answer.answer, "", "### 参考记忆"]
        for index, ref in enumerate(answer.references[:5], start=1):
            meta = ref.get("metadata", {})
            lines.append(
                f"{index}. {meta.get('company', '未知公司')} - "
                f"{meta.get('title', '未知岗位')} / "
                f"{meta.get('kind', 'memory')} / "
                f"匹配度 {meta.get('score', '未知')}"
            )
        return "\n".join(lines)

    def _build_graph(self):
        """构建标准 LangGraph 状态机。"""

        builder = StateGraph(JobAgentState)
        builder.add_node("ingest_inputs", self._ingest_inputs)
        builder.add_node("plan_tasks", self._plan_tasks)
        builder.add_node("execute_tool", self._execute_next_tool)
        builder.add_node("reflect_outputs", self._reflect_outputs)
        builder.add_node("revise_outputs", self._revise_outputs)
        builder.add_node("persist_memory", self._persist_memory)
        builder.add_node("export_report", self._export_report)

        builder.add_edge(START, "ingest_inputs")
        builder.add_edge("ingest_inputs", "plan_tasks")
        builder.add_conditional_edges(
            "plan_tasks",
            self._route_tools_or_reflect,
            {"tool": "execute_tool", "reflect": "reflect_outputs"},
        )
        builder.add_conditional_edges(
            "execute_tool",
            self._route_tools_or_reflect,
            {"tool": "execute_tool", "reflect": "reflect_outputs"},
        )
        builder.add_conditional_edges(
            "reflect_outputs",
            self._route_reflection,
            {"revise": "revise_outputs", "memory": "persist_memory"},
        )
        builder.add_edge("revise_outputs", "reflect_outputs")
        builder.add_edge("persist_memory", "export_report")
        builder.add_edge("export_report", END)
        return builder.compile(checkpointer=self._checkpointer)

    def _ingest_inputs(self, state: JobAgentState) -> dict[str, Any]:
        """输入入图，并建立本轮短期记忆。"""

        resume_text = clean_text(state.get("resume_text", ""))
        jd_text = load_jd_text(clean_text(state.get("jd_input", "")), self.settings)
        extra_profile = clean_text(state.get("extra_profile", ""))

        if extra_profile:
            resume_text = f"{resume_text}\n\n【用户补充背景】\n{extra_profile}"

        if not resume_text:
            raise ValueError("简历文本为空。")
        if not jd_text:
            raise ValueError("JD 文本为空。")

        memory_context = self.memory.retrieve_context(
            f"{truncate_text(jd_text, 1200)}\n{truncate_text(resume_text, 1200)}",
            n_results=4,
            user_id=state.get("user_id", "local_user"),
        )
        messages = [
            {"role": "user", "content": "上传简历并提交目标 JD，要求启动全流程求职工作流。"},
            {
                "role": "assistant",
                "content": "已接收输入，将进行自主规划、工具调用、反思、记忆和报告输出。",
            },
        ]
        short_memory = {
            "resume_preview": truncate_text(resume_text, 500),
            "jd_preview": truncate_text(jd_text, 500),
            "memory_context": memory_context,
        }
        return {
            "resume_text": resume_text,
            "jd_text": jd_text,
            "messages": messages,
            "short_memory": short_memory,
            "memory_context": memory_context,
        }

    def _plan_tasks(self, state: JobAgentState) -> dict[str, Any]:
        """自主规划工具调用队列。"""

        fallback_steps = self._default_plan()
        available_tools = [
            {
                "tool_name": spec.name,
                "description": spec.description,
                "required_state": list(spec.required_state),
            }
            for spec in self.tools.values()
        ]

        prompt = f"""
你需要为一次求职工作流选择工具并排序。

可用工具：
{json.dumps(available_tools, ensure_ascii=False, indent=2)}

当前输入：
- 已有简历：是
- 已有 JD：是
- 历史长期记忆摘要：
{state.get('memory_context') or '暂无相关历史记录'}

必须覆盖的任务：
简历画像解析、JD解析、简历匹配打分、投递质量门、简历优化策略与段落改写、求职信、面试题预测。

输出 JSON：
{{
  "steps": [
    {{"tool_name": "工具名", "reason": "为什么此时调用"}}
  ]
}}
""".strip()

        llm_start = self.llm.trace_count()
        parsed = self.llm.generate_json(
            "你是企业级 AI Agent 规划器，必须根据状态和工具依赖生成可执行计划。",
            prompt,
            fallback={"steps": fallback_steps},
            operation="agent_planner",
        )
        llm_updates, planner_calls = self._collect_llm_updates(
            state,
            llm_start,
            "agent_planner",
        )
        plan = self._validate_plan(parsed.get("steps", fallback_steps), fallback_steps)
        pending_tools = [item["tool_name"] for item in plan]

        trace = list(state.get("tool_trace", []))
        trace.append(
            {
                "tool_name": "agent_planner",
                "status": self._call_status(planner_calls),
                "summary": self._with_fallback_note(
                    f"生成 {len(plan)} 步工具调用计划。",
                    planner_calls,
                ),
            }
        )
        return {
            "plan": plan,
            "pending_tools": pending_tools,
            "tool_trace": trace,
            **llm_updates,
        }

    def _execute_next_tool(self, state: JobAgentState) -> dict[str, Any]:
        """执行工具队列中的下一个工具。"""

        pending = list(state.get("pending_tools", []))
        completed = list(state.get("completed_tools", []))
        trace = list(state.get("tool_trace", []))
        errors = list(state.get("errors", []))
        hallucination_events = list(state.get("hallucination_events", []))

        if not pending:
            return {}

        tool_name = pending.pop(0)
        spec = self.tools.get(tool_name)
        if spec is None:
            errors.append(f"未知工具：{tool_name}")
            trace.append(
                {
                    "tool_name": tool_name,
                    "status": "failed",
                    "summary": "工具未注册，已跳过。",
                }
            )
            return {"pending_tools": pending, "tool_trace": trace, "errors": errors}

        missing = [key for key in spec.required_state if not state.get(key)]
        if missing:
            errors.append(f"{tool_name} 缺少状态字段：{', '.join(missing)}")
            trace.append(
                {
                    "tool_name": tool_name,
                    "status": "failed",
                    "summary": f"缺少依赖：{', '.join(missing)}。",
                }
            )
            return {"pending_tools": pending, "tool_trace": trace, "errors": errors}

        llm_start = self.llm.trace_count()
        try:
            updates = spec.func(state)
            llm_updates, tool_calls = self._collect_llm_updates(
                state,
                llm_start,
                tool_name,
            )
            new_hallucination_events = updates.pop("hallucination_events", [])
            if new_hallucination_events:
                hallucination_events.extend(str(item) for item in new_hallucination_events if str(item).strip())
            log_event(
                "tool_success",
                session_id=state.get("session_id"),
                tool_name=tool_name,
                summary=self._summarize_tool_result(tool_name, updates),
            )
            completed.append(tool_name)
            trace.append(
                {
                    "tool_name": tool_name,
                    "status": self._call_status(tool_calls),
                    "summary": self._with_fallback_note(
                        self._summarize_tool_result(tool_name, updates),
                        tool_calls,
                    ),
                }
            )
            updates.update(
                {
                    "pending_tools": pending,
                    "completed_tools": completed,
                    "tool_trace": trace,
                    "errors": errors,
                    "hallucination_events": hallucination_events,
                    **llm_updates,
                }
            )
            return updates
        except Exception as exc:  # pragma: no cover - 工具内部兜底后很少触发
            log_event(
                "tool_failed",
                session_id=state.get("session_id"),
                tool_name=tool_name,
                error=str(exc),
            )
            if isinstance(exc, LLMCallError):
                raise
            llm_updates, _ = self._collect_llm_updates(
                state,
                llm_start,
                tool_name,
            )
            errors.append(f"{tool_name} 执行失败：{exc}")
            trace.append(
                {
                    "tool_name": tool_name,
                    "status": "failed",
                    "summary": str(exc),
                }
            )
            return {
                "pending_tools": pending,
                "tool_trace": trace,
                "errors": errors,
                **llm_updates,
            }

    def _reflect_outputs(self, state: JobAgentState) -> dict[str, Any]:
        """自我反思校验输出质量。"""

        fallback = self._local_reflection(state)
        compact_state = {
            "jd_analysis": state.get("jd_analysis", {}),
            "match_result": state.get("match_result", {}),
            "quality_report": state.get("quality_report", {}),
            "resume_strategy": state.get("resume_strategy", {}),
            "optimized_resume": state.get("optimized_resume", {}),
            "cover_letter": state.get("cover_letter", ""),
            "interview_count": len(state.get("interview_pack", [])),
        }

        prompt = f"""
请对以下求职 Agent 输出做严格自我反思。

检查维度：
1. 是否遗漏 JD 关键要求。
2. 简历优化是否贴合岗位方向。
3. 内容是否空洞。
4. 是否存在编造候选人经历、项目、数据的风险。
5. 面试题是否覆盖岗位高频方向。

当前输出摘要：
{json.dumps(compact_state, ensure_ascii=False, indent=2)}

输出 JSON：
{{
  "needs_revision": true,
  "summary": "总体判断",
  "issues": ["问题"],
  "fixes": ["修正动作"]
}}
""".strip()

        llm_start = self.llm.trace_count()
        parsed = self.llm.generate_json(
            "你是负责降低幻觉、提升岗位贴合度的 Agent 反思器。",
            prompt,
            fallback=fallback,
            operation="self_reflection",
        )
        llm_updates, reflection_calls = self._collect_llm_updates(
            state,
            llm_start,
            "self_reflection",
        )
        reflection = self._normalize_reflection(parsed, fallback)
        hallucination_report = self._build_hallucination_report(state)
        hallucination_findings = hallucination_report.get("findings", [])
        if hallucination_findings:
            reflection["needs_revision"] = True
            reflection["issues"] = self._dedupe_texts(
                list(reflection.get("issues", []))
                + ["事实接地审计发现幻觉风险："]
                + [str(item) for item in hallucination_findings[:5]]
            )[:10]
            reflection["fixes"] = self._dedupe_texts(
                list(reflection.get("fixes", []))
                + ["回退或清理未被简历/JD 原文支撑的公司、项目、指标、时间和高强度表述。"]
            )[:10]
            reflection["summary"] = "发现幻觉风险，已进入二次校验/修正。"
        trace = list(state.get("tool_trace", []))
        trace.append(
            {
                "tool_name": "self_reflection",
                "status": self._call_status(reflection_calls),
                "summary": self._with_fallback_note(
                    reflection.get("summary", "完成反思校验。"),
                    reflection_calls,
                ),
            }
        )
        return {
            "reflection": reflection,
            "hallucination_report": hallucination_report,
            "tool_trace": trace,
            **llm_updates,
        }

    def _revise_outputs(self, state: JobAgentState) -> dict[str, Any]:
        """根据反思结果做一次二次修正。"""

        fallback = self._local_revision(state)
        compact_state = {
            "jd_analysis": state.get("jd_analysis", {}),
            "match_result": state.get("match_result", {}),
            "optimized_resume": state.get("optimized_resume", {}),
            "cover_letter": state.get("cover_letter", ""),
            "interview_pack": state.get("interview_pack", []),
            "quality_report": state.get("quality_report", {}),
            "reflection": state.get("reflection", {}),
        }

        prompt = f"""
请根据反思问题，对求职工作流输出做一次二次修正。

硬性规则：
- 不编造候选人经历、公司、时间、项目、数据。
- 对缺口技能要诚实承接，不能写成已经具备。
- 优先修正简历定制段落、求职信和面试回答。

当前状态：
{json.dumps(compact_state, ensure_ascii=False, indent=2)}

输出 JSON：
{{
  "optimized_resume": {{
    "targeted_summary": "修正后的摘要",
    "skill_section": ["技能"],
    "experience_bullets": ["经历建议"],
    "job_matching_paragraph": "岗位匹配段落",
    "ats_keywords": ["关键词"],
    "truthfulness_note": "真实性说明"
  }},
  "cover_letter": "修正后的求职信",
  "interview_pack": [
    {{"type": "类型", "question": "问题", "answer": "回答"}}
  ],
  "fix_summary": "本次修正做了什么"
}}
""".strip()

        llm_start = self.llm.trace_count()
        parsed = self.llm.generate_json(
            "你是求职内容质量修正器，负责让输出更贴合 JD 且更真实。",
            prompt,
            fallback=fallback,
            operation="self_reflection_reviser",
        )
        llm_updates, revision_calls = self._collect_llm_updates(
            state,
            llm_start,
            "self_reflection_reviser",
        )
        updates = self._normalize_revision(parsed, fallback)
        trace = list(state.get("tool_trace", []))
        trace.append(
            {
                "tool_name": "self_reflection_reviser",
                "status": self._call_status(revision_calls),
                "summary": self._with_fallback_note(
                    updates.pop("fix_summary", "已完成二次修正。"),
                    revision_calls,
                ),
            }
        )
        return {
            **updates,
            "revision_round": int(state.get("revision_round", 0) or 0) + 1,
            "tool_trace": trace,
            **llm_updates,
        }

    def _persist_memory(self, state: JobAgentState) -> dict[str, Any]:
        """把本轮结果写入 Chroma 长期记忆。"""

        markdown = render_markdown_report(state)
        state_for_memory = deepcopy(state)
        state_for_memory["report_markdown"] = markdown
        result = self.memory.store_application(state_for_memory)
        trace = list(state.get("tool_trace", []))
        trace.append(
            {
                "tool_name": "long_term_memory_chroma",
                "status": "success" if result.get("stored") else "warning",
                "summary": (
                    f"已写入 {result.get('count', 0)} 条长期记忆。"
                    if result.get("stored")
                    else f"长期记忆未写入：{result.get('reason', '未知原因')}"
                ),
            }
        )
        return {
            "report_markdown": markdown,
            "tool_trace": trace,
        }

    def _export_report(self, state: JobAgentState) -> dict[str, Any]:
        """导出最终 Markdown 报告。"""

        markdown = render_markdown_report(state)
        export_state = deepcopy(state)
        export_state["report_markdown"] = markdown
        final_markdown, path = export_markdown_report(export_state, self.settings)
        trace = list(state.get("tool_trace", []))
        trace.append(
            {
                "tool_name": "markdown_report_exporter",
                "status": "success",
                "summary": f"报告已保存：{path}",
            }
        )
        # 再渲染一次，让最终页面包含导出工具轨迹。
        final_state = deepcopy(state)
        final_state["tool_trace"] = trace
        final_state["report_markdown"] = final_markdown
        final_markdown = render_markdown_report(final_state)
        export_path = path
        self.settings.output_dir.mkdir(parents=True, exist_ok=True)
        with open(export_path, "w", encoding="utf-8") as file:
            file.write(final_markdown)
        return {
            "report_markdown": final_markdown,
            "report_path": export_path,
            "tool_trace": trace,
        }

    def _collect_llm_updates(
        self,
        state: JobAgentState,
        start_index: int,
        operation: str,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """把本节点新增模型指标并入图状态。"""

        new_calls = self.llm.records_since(start_index)
        for call in new_calls:
            if call.get("operation") in {"text_generation", "json_generation"}:
                call["operation"] = operation
        llm_trace = list(state.get("llm_trace", [])) + new_calls
        return {
            "llm_trace": llm_trace,
            "execution_mode": self._execution_mode(llm_trace),
        }, new_calls

    @staticmethod
    def _execution_mode(calls: list[dict[str, Any]]) -> str:
        statuses = {str(call.get("status", "")) for call in calls}
        if "failed" in statuses:
            return "failed"
        if "model" in statuses and "fallback" in statuses:
            return "hybrid"
        if "model" in statuses:
            return "model"
        if "fallback" in statuses:
            return "local_rules"
        return "deterministic"

    @staticmethod
    def _call_status(calls: list[dict[str, Any]]) -> str:
        statuses = {str(call.get("status", "")) for call in calls}
        if "failed" in statuses:
            return "failed"
        if "fallback" in statuses:
            return "fallback"
        return "success"

    @staticmethod
    def _with_fallback_note(summary: str, calls: list[dict[str, Any]]) -> str:
        if any(call.get("status") == "fallback" for call in calls):
            return f"{summary}（规则降级）"
        return summary

    def _route_tools_or_reflect(self, state: JobAgentState) -> str:
        """路由到工具执行或反思节点。"""

        return "tool" if state.get("pending_tools") else "reflect"

    def _route_reflection(self, state: JobAgentState) -> str:
        """根据反思结果决定是否修正。"""

        reflection = state.get("reflection", {})
        revision_round = int(state.get("revision_round", 0) or 0)
        if reflection.get("needs_revision") and revision_round < 1:
            return "revise"
        return "memory"

    def _default_plan(self) -> list[dict[str, str]]:
        """无模型时的默认可执行计划。"""

        return [
            {"tool_name": "resume_profiler", "reason": "先把简历拆成真实技能、项目和证据画像。"},
            {"tool_name": "jd_parser", "reason": "先把 JD 拆成结构化岗位画像。"},
            {"tool_name": "resume_matcher", "reason": "基于岗位画像评估简历匹配度和缺口。"},
            {"tool_name": "resume_quality_checker", "reason": "检查投递风险、证据缺口和关键词质量。"},
            {"tool_name": "resume_optimizer", "reason": "根据匹配结果生成简历优化策略和定制段落。"},
            {"tool_name": "cover_letter_generator", "reason": "用真实简历背景生成岗位专属求职信。"},
            {"tool_name": "interview_predictor", "reason": "预测面试高频题并生成个人回答思路。"},
        ]

    def _validate_plan(
        self,
        raw_steps: Any,
        fallback_steps: list[dict[str, str]],
    ) -> list[dict[str, str]]:
        """校验模型规划，补齐必需工具并按依赖排序。"""

        allowed = set(self.tools.keys())
        required_order = [step["tool_name"] for step in fallback_steps]
        chosen: list[str] = []
        reasons: dict[str, str] = {}

        if isinstance(raw_steps, list):
            for step in raw_steps:
                if not isinstance(step, dict):
                    continue
                name = str(step.get("tool_name", "")).strip()
                if name in allowed and name not in chosen:
                    chosen.append(name)
                    reasons[name] = clean_text(str(step.get("reason", ""))) or self.tools[name].description

        for required in required_order:
            if required not in chosen:
                chosen.append(required)
                reasons[required] = next(
                    item["reason"] for item in fallback_steps if item["tool_name"] == required
                )

        # 工具存在依赖关系，因此最终执行顺序以 required_order 为骨架。
        ordered = [name for name in required_order if name in chosen]
        extras = [name for name in chosen if name not in ordered]
        ordered.extend(extras)
        return [{"tool_name": name, "reason": reasons.get(name, self.tools[name].description)} for name in ordered]

    def _summarize_tool_result(self, tool_name: str, updates: dict[str, Any]) -> str:
        """为工具调用生成简短摘要。"""

        if tool_name == "resume_profiler":
            profile = updates.get("resume_profile", {})
            return f"提取 {len(profile.get('skills', []))} 个简历技能和 {len(profile.get('projects', []))} 个项目证据。"
        if tool_name == "jd_parser":
            jd = updates.get("jd_analysis", {})
            return (
                f"识别岗位 {jd.get('position_title', '未知')}，"
                f"提取 {len(jd.get('hard_skills', []))} 个硬技能。"
            )
        if tool_name == "resume_matcher":
            match = updates.get("match_result", {})
            return f"匹配度 {match.get('score', 0)} 分，发现 {len(match.get('missing_skills', []))} 个缺口。"
        if tool_name == "resume_quality_checker":
            quality = updates.get("quality_report", {})
            return f"质量门结论：{quality.get('final_verdict', '未知')}，发现 {len(quality.get('red_flags', []))} 个风险。"
        if tool_name == "resume_optimizer":
            optimized = updates.get("optimized_resume", {})
            return f"生成 {len(optimized.get('experience_bullets', []))} 条经历优化建议。"
        if tool_name == "cover_letter_generator":
            return f"生成求职信 {len(updates.get('cover_letter', ''))} 字。"
        if tool_name == "interview_predictor":
            return f"生成 {len(updates.get('interview_pack', []))} 道面试题。"
        return "工具执行完成。"

    def _build_hallucination_report(self, state: JobAgentState) -> dict[str, Any]:
        """汇总最终输出的事实接地审计结果。"""

        resume_text = state.get("resume_text", "")
        jd_text = state.get("jd_text", "")
        optimized = state.get("optimized_resume", {})
        interview_text = "\n".join(
            f"{item.get('question', '')}\n{item.get('answer', '')}"
            for item in state.get("interview_pack", [])
            if isinstance(item, dict)
        )
        sections = {
            "可复制简历片段": str(optimized.get("full_resume_patch", "")),
            "岗位匹配段落": str(optimized.get("job_matching_paragraph", "")),
            "求职信": state.get("cover_letter", ""),
            "面试题库": interview_text,
        }
        findings: list[str] = []
        for label, text in sections.items():
            findings.extend(audit_generated_text_for_hallucination(text, resume_text, jd_text, label))
        findings.extend(str(item) for item in state.get("hallucination_events", []) if str(item).strip())
        findings = self._dedupe_texts(findings)
        risk_level = "高" if findings else "低"
        return {
            "risk_level": risk_level,
            "findings": findings[:12],
            "checked_sections": list(sections.keys()),
            "guardrails": [
                "禁止输出来源未支持的量化指标、日期、公司/组织名称。",
                "禁止把课程、成绩、未知岗位、未知公司写进可投递正文。",
                "高强度表述如精通、主导、独立负责、上线生产必须有原文证据。",
                "求职信和面试题若触发风险，会回退到本地可信版本。",
            ],
        }

    def _dedupe_texts(self, values: list[str]) -> list[str]:
        """短文本去重，保持原始顺序。"""

        result: list[str] = []
        seen: set[str] = set()
        for value in values:
            item = clean_text(str(value))
            if item and item not in seen:
                seen.add(item)
                result.append(item)
        return result

    def _local_reflection(self, state: JobAgentState) -> dict[str, Any]:
        """本地规则版反思。"""

        issues: list[str] = []
        fixes: list[str] = []
        jd = state.get("jd_analysis", {})
        match = state.get("match_result", {})
        optimized = state.get("optimized_resume", {})
        cover_letter = state.get("cover_letter", "")
        interview_pack = state.get("interview_pack", [])

        optimized_text = json.dumps(optimized, ensure_ascii=False)
        full_patch = clean_text(str(optimized.get("full_resume_patch", "")))
        missing = match.get("missing_skills", [])
        hard_skills = jd.get("hard_skills", [])
        if hard_skills and not any(skill.lower() in optimized_text.lower() for skill in hard_skills[:5]):
            issues.append("简历优化内容对 JD 核心硬技能承接不足。")
            fixes.append("把已匹配技能加入摘要、技能区和经历改写建议。")
        if missing and not any(skill.lower() in optimized_text.lower() for skill in missing[:5]):
            issues.append("缺口技能没有被诚实承接。")
            fixes.append("在优化建议中增加缺口技能的真实补强路径。")
        if len(clean_text(cover_letter)) < 220:
            issues.append("求职信偏短，岗位理解和个人证据不够充分。")
            fixes.append("补充岗位职责理解、真实匹配证据和行动意愿。")
        if len(interview_pack) < 10:
            issues.append("面试题覆盖不足。")
            fixes.append("补充技术、项目、业务、行为和反问类问题。")
        if "真实" not in optimized.get("truthfulness_note", ""):
            issues.append("真实性边界提示不足。")
            fixes.append("明确所有优化内容必须基于真实经历。")
        if re.search(r"主修课程|相关课程|课程成绩|\d{2,3}\s*分|求职目标：未知岗位|掌握/使用|负责“", full_patch):
            issues.append("可复制简历片段包含课程/成绩/未知岗位或模板化包装内容。")
            fixes.append("清理可复制简历片段，只保留真实项目、技能和能力亮点。")
        if any(pattern in full_patch for pattern in ("建议补充", "建议突出", "如有", "待补充", "后续简历优化应")):
            issues.append("可复制简历片段混入建议式表达。")
            fixes.append("将建议和缺口路线移出简历正文，只保留可直接投递文本。")

        return {
            "needs_revision": bool(issues),
            "summary": "发现需要二次修正的问题。" if issues else "输出完整，未发现明显遗漏或编造风险。",
            "issues": issues,
            "fixes": fixes,
        }

    def _normalize_reflection(
        self,
        parsed: dict[str, Any],
        fallback: dict[str, Any],
    ) -> dict[str, Any]:
        """规范化反思结果。"""

        parsed_issues = parsed.get("issues", [])
        parsed_fixes = parsed.get("fixes", [])
        if not isinstance(parsed_issues, list):
            parsed_issues = []
        if not isinstance(parsed_fixes, list):
            parsed_fixes = []
        issues = self._dedupe_texts(list(fallback.get("issues", [])) + [str(item) for item in parsed_issues])
        fixes = self._dedupe_texts(list(fallback.get("fixes", [])) + [str(item) for item in parsed_fixes])

        needs_revision = parsed.get("needs_revision", fallback.get("needs_revision", False))
        if isinstance(needs_revision, str):
            needs_revision = needs_revision.lower() in {"true", "yes", "1", "是"}

        return {
            "needs_revision": bool(needs_revision or fallback.get("needs_revision") or issues),
            "summary": (
                fallback.get("summary", "")
                if fallback.get("needs_revision") or issues
                else clean_text(str(parsed.get("summary", fallback.get("summary", ""))))
            ),
            "issues": issues[:10],
            "fixes": fixes[:10],
        }

    def _local_revision(self, state: JobAgentState) -> dict[str, Any]:
        """本地规则版二次修正。"""

        optimized = deepcopy(state.get("optimized_resume", {}))
        match = state.get("match_result", {})
        jd = state.get("jd_analysis", {})
        missing = [str(item) for item in match.get("missing_skills", [])[:6]]
        keywords = sanitize_keyword_list_for_output(jd.get("keywords", []), limit=10)

        suggestions = list(optimized.get("experience_bullets", []))
        if missing:
            suggestions.append(
                "针对暂未充分体现的 "
                + "、".join(missing)
                + "，建议补充真实学习记录、Demo、开源提交或项目验证，不写成已经具备的工作经验。"
            )
        optimized["experience_bullets"] = suggestions[:12]
        optimized["ats_keywords"] = sanitize_keyword_list_for_output(
            list(optimized.get("ats_keywords", [])) + keywords,
            limit=20,
        )
        optimized["truthfulness_note"] = "修正后仍坚持真实性原则：不编造项目、数据、工作年限或职责边界。"

        cover_letter = state.get("cover_letter", "")
        if missing and "补强" not in cover_letter:
            cover_letter += (
                "\n\n同时，我也会诚实面对当前简历中尚未充分体现的能力缺口，"
                f"例如{'、'.join(missing[:4])}，通过真实项目练习和作品集补充可验证证据。"
            )

        interview_pack = list(state.get("interview_pack", []))
        if missing:
            interview_pack.append(
                {
                    "type": "缺口补强",
                    "question": f"你如何补齐 {missing[0]} 这项能力？",
                    "answer": "建议诚实说明当前掌握程度、相近经验、学习路径、近期 Demo 计划和可验证产出，避免把学习经历包装成工作经验。",
                }
            )

        return {
            "optimized_resume": optimized,
            "cover_letter": cover_letter,
            "interview_pack": interview_pack[:12],
            "fix_summary": "根据反思结果补强缺口技能承接、真实性提示和面试准备。",
        }

    def _normalize_revision(
        self,
        parsed: dict[str, Any],
        fallback: dict[str, Any],
    ) -> dict[str, Any]:
        """规范化二次修正结果。"""

        result = deepcopy(fallback)
        optimized = parsed.get("optimized_resume")
        if isinstance(optimized, dict):
            base = dict(result.get("optimized_resume", {}))
            for key, value in optimized.items():
                if key in {
                    "targeted_summary",
                    "skill_section",
                    "experience_bullets",
                    "job_matching_paragraph",
                    "ats_keywords",
                    "truthfulness_note",
                    "copy_ready_summary",
                    "copy_ready_skills",
                    "copy_ready_projects",
                    "copy_ready_gap_statement",
                    "full_resume_patch",
                    "resume_edit_plan",
                }:
                    continue
                if isinstance(value, list):
                    if key in {"skill_section", "ats_keywords"}:
                        base[key] = sanitize_keyword_list_for_output(value, limit=20)
                    else:
                        base[key] = [
                            polish_generated_text(str(item))
                            for item in value
                            if polish_generated_text(str(item))
                        ]
                else:
                    cleaned = polish_generated_text(str(value))
                    if cleaned:
                        base[key] = cleaned
            result["optimized_resume"] = base

        fix_summary = polish_generated_text(str(parsed.get("fix_summary", "")))
        if fix_summary:
            result["fix_summary"] = fix_summary
        return result
