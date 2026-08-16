"""LangGraph 状态与工具结果类型。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from typing_extensions import TypedDict


class ChatMessage(TypedDict):
    """短期记忆中的对话消息。"""

    role: str
    content: str


class ToolCallRecord(TypedDict):
    """记录一次工具调用，便于输出透明的执行轨迹。"""

    tool_name: str
    status: str
    summary: str


class LLMCallRecord(TypedDict, total=False):
    """一次模型调用的脱敏指标，不保存提示词正文。"""

    operation: str
    status: str
    model: str
    attempts: int
    duration_ms: int
    input_chars: int
    output_chars: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    error: str


class JobAgentState(TypedDict, total=False):
    """LangGraph 在节点之间传递的完整状态。

    字段保持字典形态，方便 Gradio 展示、Chroma 存储和 Markdown 导出。
    """

    session_id: str
    application_id: str
    user_id: str
    created_at: str
    resume_text: str
    jd_input: str
    jd_text: str
    extra_profile: str

    messages: list[ChatMessage]
    short_memory: dict[str, Any]
    memory_context: str

    plan: list[dict[str, Any]]
    pending_tools: list[str]
    completed_tools: list[str]
    tool_trace: list[ToolCallRecord]
    llm_trace: list[LLMCallRecord]
    execution_mode: str
    errors: list[str]

    resume_profile: dict[str, Any]
    jd_analysis: dict[str, Any]
    match_result: dict[str, Any]
    quality_report: dict[str, Any]
    resume_strategy: dict[str, Any]
    optimized_resume: dict[str, Any]
    cover_letter: str
    interview_pack: list[dict[str, str]]
    hallucination_events: list[str]
    hallucination_report: dict[str, Any]

    reflection: dict[str, Any]
    revision_round: int
    report_markdown: str
    report_path: str


@dataclass(frozen=True)
class ToolSpec:
    """可被 Agent 规划器调用的工具定义。"""

    name: str
    description: str
    required_state: tuple[str, ...]
    func: Callable[[JobAgentState], dict[str, Any]]


@dataclass
class MemoryAnswer:
    """长期记忆问答返回值。"""

    answer: str
    references: list[dict[str, Any]]
