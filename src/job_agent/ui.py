"""Gradio 网页界面。"""

from __future__ import annotations

import html
import sys
import uuid

import gradio as gr

from .agent_graph import JobWorkflowAgent, WorkflowRunError
from .config import (
    OPENAI_COMPATIBLE_PROTOCOL,
    detect_model_provider,
    get_settings,
    mask_secret,
    normalize_openai_base_url,
    save_env_config,
)
from .document_loader import load_resume_file
from .llm import LLMClient
from .observability import get_logger

_AGENT: JobWorkflowAgent | None = None
PROVIDER_CHOICES = [
    "OpenAI 官方",
    "DeepSeek 官方",
    "火山方舟（北京）",
    "自定义 OpenAI 兼容",
]


def get_agent() -> JobWorkflowAgent:
    """延迟初始化 Agent，避免 Gradio import 时提前占用资源。"""

    global _AGENT
    if _AGENT is None:
        _AGENT = JobWorkflowAgent(get_settings())
    return _AGENT


def reset_agent() -> JobWorkflowAgent:
    """重建 Agent，让页面保存的新模型配置立即生效。"""

    global _AGENT
    if _AGENT is not None:
        _AGENT.close()
    _AGENT = JobWorkflowAgent(get_settings())
    return _AGENT


def run_workflow(
    resume_file: str | None,
    jd_input: str,
    extra_profile: str,
    progress: gr.Progress = gr.Progress(track_tqdm=False),
) -> tuple[str, str, str | None]:
    """Gradio 回调：运行完整求职工作流。"""

    try:
        progress(0.05, desc="读取简历")
        settings = get_settings()
        resume_text = load_resume_file(resume_file, settings)

        progress(0.15, desc="初始化 Agent")
        agent = get_agent()

        progress(0.3, desc="规划并调用工具")
        state = agent.run(
            resume_text=resume_text,
            jd_input=jd_input,
            extra_profile=extra_profile,
            user_id="local_user",
        )

        progress(1.0, desc="报告已生成")
        return render_workflow_summary(state), state.get("report_markdown", ""), state.get("report_path")
    except Exception as exc:
        message, incident_id = _record_ui_error("workflow", exc)
        markdown = f"""
## 运行失败

{message}

错误编号：`{incident_id}`
""".strip()
        return _error_summary(message), markdown, None


def resume_workflow(session_id: str) -> tuple[str, str, str | None]:
    """Gradio 回调：从持久化检查点恢复中断的工作流。"""

    try:
        state = get_agent().resume(session_id)
        return (
            render_workflow_summary(state),
            state.get("report_markdown", ""),
            state.get("report_path"),
        )
    except Exception as exc:
        message, incident_id = _record_ui_error("resume", exc)
        markdown = f"## 恢复失败\n\n{message}\n\n错误编号：`{incident_id}`"
        return _error_summary(message), markdown, None


def ask_memory(question: str) -> str:
    """Gradio 回调：查询长期记忆。"""

    try:
        return get_agent().answer_memory_question(question)
    except Exception as exc:
        message, incident_id = _record_ui_error("memory", exc)
        return f"长期记忆查询失败：{message}\n\n错误编号：`{incident_id}`"


def get_config_status() -> str:
    """展示当前配置，但不暴露完整 API Key。"""

    settings = get_settings()
    provider = detect_model_provider(settings.openai_base_url)
    host = "局域网可访问" if _env_value("GRADIO_SERVER_NAME", "127.0.0.1") == "0.0.0.0" else "仅本机访问"
    auth_status = (
        f"已开启，用户名 `{settings.gradio_auth_username}`"
        if settings.gradio_auth_username and settings.gradio_auth_password
        else "未开启"
    )
    return "\n".join(
        [
            "### 当前配置",
            "",
            f"- API Key：`{mask_secret(settings.openai_api_key)}`",
            f"- 服务商：`{provider}`",
            f"- 接口协议：`{OPENAI_COMPATIBLE_PROTOCOL}`",
            f"- Base URL：`{settings.openai_base_url or '官方默认接口'}`",
            f"- 模型：`{settings.openai_model}`",
            f"- 温度：`{settings.llm_temperature}`",
            f"- 超时：`{settings.llm_timeout}` 秒",
            f"- 失败重试：`{settings.llm_max_retries}` 次",
            f"- 本地兜底：`{'开启' if settings.allow_rule_fallback else '关闭'}`",
            f"- 访问模式：`{host}`",
            f"- 当前端口：`{_env_value('JOBFLOW_ACTIVE_PORT', _env_value('GRADIO_SERVER_PORT', '7860'))}`",
            f"- 配置目录：`{settings.project_root}`",
            f"- 端口占用自动后移：`{'开启' if settings.auto_port else '关闭'}`",
            f"- 页面登录：`{auth_status}`",
            "",
            "保存 API 配置后会立即生效；访问模式、端口和页面登录需要重启 `python app.py` 后生效。",
        ]
    )


def get_config_form_values() -> tuple[
    str,
    str,
    str,
    str,
    float,
    float,
    bool,
    str,
    int,
    bool,
    str,
    str,
    bool,
    bool,
    str,
]:
    """把当前配置加载到配置页表单。"""

    settings = get_settings()
    server_name = _env_value("GRADIO_SERVER_NAME", "127.0.0.1")
    server_port = int(_env_value("GRADIO_SERVER_PORT", "7860") or "7860")
    access_mode = "局域网访问" if server_name == "0.0.0.0" else "仅本机访问"
    return (
        "",
        detect_model_provider(settings.openai_base_url),
        settings.openai_base_url,
        settings.openai_model,
        float(settings.llm_temperature),
        float(settings.llm_timeout),
        bool(settings.allow_rule_fallback),
        access_mode,
        server_port,
        bool(settings.auto_port),
        settings.gradio_auth_username,
        "",
        False,
        False,
        get_config_status(),
    )


def save_model_config(
    api_key: str,
    base_url: str,
    model: str,
    temperature: float,
    timeout: float,
    allow_fallback: bool,
    access_mode: str,
    port: int,
    auto_port: bool,
    auth_username: str,
    auth_password: str,
    clear_auth: bool,
    clear_api_key: bool,
) -> str:
    """Gradio 回调：保存模型与启动配置。"""

    current = get_settings()
    previous_host = _env_value("GRADIO_SERVER_NAME", "127.0.0.1")
    previous_port = _env_value("GRADIO_SERVER_PORT", "7860")
    final_api_key = ""
    if not clear_api_key:
        final_api_key = (api_key or "").strip() or current.openai_api_key

    try:
        final_base_url, endpoint_removed = normalize_openai_base_url(base_url)
    except ValueError as exc:
        return get_config_status() + f"\n\n配置未保存：{exc}"

    final_model = (model or "").strip() or "gpt-4o-mini"
    final_host = "0.0.0.0" if access_mode == "局域网访问" else "127.0.0.1"
    final_port = _safe_port(port)
    final_auth_username = ""
    final_auth_password = ""
    if not clear_auth:
        final_auth_username = (auth_username or "").strip() or current.gradio_auth_username
        final_auth_password = (auth_password or "").strip() or current.gradio_auth_password

    if final_host == "0.0.0.0" and not (
        final_auth_username and final_auth_password
    ):
        return (
            get_config_status()
            + "\n\n局域网访问必须同时配置页面登录用户名和密码，本次未保存。"
        )

    save_env_config(
        {
            "OPENAI_API_KEY": final_api_key,
            "OPENAI_BASE_URL": final_base_url,
            "OPENAI_MODEL": final_model,
            "LLM_TEMPERATURE": round(float(temperature), 2),
            "LLM_TIMEOUT": int(float(timeout)),
            "ALLOW_RULE_FALLBACK": bool(allow_fallback),
            "GRADIO_SERVER_NAME": final_host,
            "GRADIO_SERVER_PORT": final_port,
            "AUTO_PORT": bool(auto_port),
            "GRADIO_AUTH_USERNAME": final_auth_username,
            "GRADIO_AUTH_PASSWORD": final_auth_password,
        }
    )
    reset_agent()

    restart_note = ""
    if final_host != previous_host or str(final_port) != previous_port:
        restart_note = "\n\n访问模式或端口已保存，请重启 `python app.py` 后生效。"
    else:
        restart_note = "\n\n模型配置已保存并立即生效。访问模式和端口如有变化，请重启后生效。"

    normalization_note = ""
    if endpoint_removed:
        normalization_note = (
            "\n\n检测到完整接口地址，已自动保存为 API 根地址；"
            f"项目将使用 `{OPENAI_COMPATIBLE_PROTOCOL}` 协议。"
        )

    return get_config_status() + normalization_note + restart_note


def apply_provider_preset(
    provider: str,
    current_base_url: str,
    current_model: str,
) -> tuple[str, str]:
    """把服务商预设应用到 Base URL 和模型字段。"""

    if provider == "OpenAI 官方":
        return "", "gpt-4o-mini"
    if provider == "DeepSeek 官方":
        return "https://api.deepseek.com", "deepseek-v4-flash"
    if provider == "火山方舟（北京）":
        return "https://ark.cn-beijing.volces.com/api/v3", current_model
    return current_base_url, current_model


def test_model_connection() -> str:
    """Gradio 回调：测试当前模型接口。"""

    settings = get_settings()
    if not settings.openai_api_key:
        return "未配置 API Key。当前仍可使用本地规则兜底运行，但不会调用真实大模型。"

    client = LLMClient(settings)
    try:
        text = client.generate_text(
            "你是接口连通性测试助手。",
            "请只回复：OK",
            fallback="",
            operation="connection_test",
        )
    except Exception as exc:
        _, incident_id = _record_ui_error("model_connection", exc)
        return f"模型连接失败，详情已写入本地日志。错误编号：`{incident_id}`"
    if text:
        provider = detect_model_provider(settings.openai_base_url)
        return (
            f"模型连接成功：`{provider}` / `{OPENAI_COMPATIBLE_PROTOCOL}` / "
            f"`{settings.openai_model}`。返回内容：`{html.escape(text[:120])}`"
        )

    incident_id = uuid.uuid4().hex[:12]
    error = client.last_error or "接口没有返回有效内容"
    get_logger().error(
        "model_connection_failed | incident_id=%s | provider=%s | "
        "base_url=%s | model=%s | error=%s",
        incident_id,
        detect_model_provider(settings.openai_base_url),
        settings.openai_base_url or "official-default",
        settings.openai_model,
        error,
    )
    return _connection_failure_message(error, settings, incident_id)


def _connection_failure_message(error: str, settings, incident_id: str) -> str:
    """把 SDK 错误转换为不泄露服务端细节的可操作提示。"""

    lowered = error.lower()
    if "401" in lowered or "unauthorized" in lowered:
        reason = "API Key 无效，或 Key 不属于当前服务商。"
    elif "403" in lowered or "permission" in lowered:
        reason = "当前 API Key 没有调用该模型的权限。"
    elif "404" in lowered or "notfound" in lowered or "invalidaction" in lowered:
        reason = "服务商未找到该接口或模型，请检查模型名称或 Endpoint ID。"
    elif "429" in lowered or "rate limit" in lowered:
        reason = "请求频率或账户额度已达到服务商限制。"
    elif "timeout" in lowered:
        reason = "服务商响应超时，请稍后重试或提高超时秒数。"
    elif "connection" in lowered:
        reason = "无法连接服务商，请检查网络、代理和 Base URL。"
    else:
        reason = "接口没有返回可用结果，详细信息已写入本地日志。"

    base_url = settings.openai_base_url or "OpenAI 官方默认接口"
    return (
        f"模型连接失败：{reason}\n\n"
        f"当前请求：`{OPENAI_COMPATIBLE_PROTOCOL}` · `{base_url}` · "
        f"`{settings.openai_model}`\n\n错误编号：`{incident_id}`"
    )


def clear_memory_and_reports(confirm: bool, clear_reports: bool) -> str:
    """Gradio 回调：清空长期记忆和可选报告。"""

    if not confirm:
        return "请先勾选确认框，再执行清理。"

    agent = get_agent()
    memory_result = agent.memory.clear_all()
    report_count = 0
    if clear_reports:
        output_dir = agent.settings.output_dir.resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        for path in output_dir.glob("*.md"):
            if str(path.resolve()).lower().startswith(str(output_dir).lower()):
                path.unlink()
                report_count += 1

    reset_agent()
    if memory_result.get("cleared"):
        return f"已清空长期记忆。{'同时删除 ' + str(report_count) + ' 份报告。' if clear_reports else ''}"
    return f"长期记忆清理失败：{memory_result.get('reason', '未知原因')}"


def show_runtime_status() -> str:
    """展示当前模型与存储状态。"""

    agent = get_agent()
    settings = agent.settings
    llm_status = (
        f"已配置模型接口：`{settings.openai_model}`"
        if settings.openai_api_key
        else "未配置 `OPENAI_API_KEY`，当前使用本地规则兜底。"
    )
    memory_status = (
        f"Chroma 长期记忆路径：`{settings.chroma_dir}`"
        if agent.memory.enabled
        else f"Chroma 不可用：{agent.memory.error}"
    )
    access_tip = (
        "当前仅本机访问：`http://127.0.0.1:7860`"
        if _env_value("GRADIO_SERVER_NAME", "127.0.0.1") != "0.0.0.0"
        else "当前已配置局域网访问：请用运行电脑的局域网 IP 加端口打开。"
    )
    runtime_mode = "便携 exe 模式" if getattr(sys, "frozen", False) else "源码模式"
    return "\n\n".join(
        [
            f"运行模式：`{runtime_mode}`",
            llm_status,
            memory_status,
            f"报告输出路径：`{settings.output_dir}`",
            f"检查点路径：`{settings.checkpoint_path}`",
            f"日志路径：`{settings.logs_dir / 'agent.log'}`",
            access_tip,
        ]
    )


def render_workflow_summary(state: dict) -> str:
    """渲染工作流关键指标概览，用于页面第一眼判断投递质量。"""

    jd = state.get("jd_analysis", {})
    match = state.get("match_result", {})
    quality = state.get("quality_report", {})
    completed_tools = state.get("completed_tools", [])
    execution_mode = str(state.get("execution_mode", "deterministic"))
    mode_labels = {
        "model": "模型执行",
        "hybrid": "模型 + 规则",
        "local_rules": "规则降级",
        "deterministic": "确定性流程",
        "failed": "模型失败",
    }
    score = int(match.get("score", 0) or 0)
    level = str(match.get("level", "未知"))
    verdict = str(quality.get("final_verdict", "暂无"))
    confidence = str(quality.get("match_confidence", match.get("match_confidence", "未知")))
    matched = ", ".join(match.get("matched_skills", [])[:6]) or "暂无"
    missing = ", ".join(match.get("missing_skills", [])[:6]) or "暂无"
    score_class = "good" if score >= 75 else "mid" if score >= 50 else "low"
    report_path = str(state.get("report_path", ""))

    return f"""
<div class="result-panel">
  <div class="result-head">
    <div>
      <div class="result-kicker">{_escape(jd.get("company_name", "未知公司"))}</div>
      <div class="result-title">{_escape(jd.get("position_title", "未知岗位"))}</div>
    </div>
    <div class="score-pill {score_class}">{score}/100 · {_escape(level)}</div>
  </div>
  <div class="score-bar"><span class="{score_class}" style="width:{max(0, min(100, score))}%"></span></div>
  <div class="metric-grid">
    <div class="metric-cell"><b>{_escape(verdict)}</b><span>质量门</span></div>
    <div class="metric-cell"><b>{_escape(confidence)}</b><span>置信度</span></div>
    <div class="metric-cell"><b>{len(completed_tools)}</b><span>完成工具</span></div>
    <div class="metric-cell"><b>{_escape(mode_labels.get(execution_mode, execution_mode))}</b><span>执行模式</span></div>
  </div>
  <div class="summary-row"><span>已匹配</span><p>{_escape(matched)}</p></div>
  <div class="summary-row"><span>待补强</span><p>{_escape(missing)}</p></div>
  <div class="summary-path">{_escape(report_path)}</div>
</div>
""".strip()


def _error_summary(message: str) -> str:
    """渲染页面错误概览。"""

    return f"""
<div class="result-panel error">
  <div class="result-title">运行失败</div>
  <div class="summary-row"><span>错误</span><p>{_escape(message)}</p></div>
</div>
""".strip()


def _escape(value: object) -> str:
    """HTML 输出转义，避免用户输入影响页面结构。"""

    return html.escape(str(value or ""), quote=True)


def _record_ui_error(scope: str, exc: Exception) -> tuple[str, str]:
    """完整堆栈只写本地日志，页面仅返回可操作的安全信息。"""

    incident_id = uuid.uuid4().hex[:12]
    get_logger().exception(
        "ui_error | scope=%s | incident_id=%s | error_type=%s",
        scope,
        incident_id,
        type(exc).__name__,
    )
    if isinstance(exc, WorkflowRunError):
        return (
            f"工作流执行中断。会话 ID：{exc.session_id}。"
            "修正临时故障后可在页面使用该 ID 恢复。",
            incident_id,
        )
    if isinstance(exc, (ValueError, FileNotFoundError)):
        return str(exc), incident_id
    return "内部执行异常，详情已写入本地日志。", incident_id


def build_demo() -> gr.Blocks:
    """构建完整 Gradio 应用。"""

    initial_settings = get_settings()
    initial_server_name = _env_value("GRADIO_SERVER_NAME", "127.0.0.1")
    initial_access_mode = (
        "局域网访问" if initial_server_name == "0.0.0.0" else "仅本机访问"
    )
    css = """
    .gradio-container {
        width: 100% !important;
        max-width: 1280px !important;
        margin: 0 auto !important;
        font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    #app-title h1 {
        font-size: 28px;
        line-height: 1.2;
        margin-bottom: 4px;
    }
    #app-title p {
        color: #4b5563;
        margin-top: 0;
    }
    .primary-button button {
        font-weight: 700 !important;
    }
    .result-panel {
        border: 1px solid #d1d5db;
        border-radius: 8px;
        padding: 16px;
        background: #ffffff;
        margin-bottom: 12px;
    }
    .result-head {
        display: flex;
        align-items: flex-start;
        justify-content: space-between;
        gap: 12px;
    }
    .result-kicker {
        color: #64748b;
        font-size: 13px;
        margin-bottom: 4px;
    }
    .result-title {
        color: #111827;
        font-size: 20px;
        font-weight: 750;
        line-height: 1.25;
    }
    .score-pill {
        min-width: 112px;
        text-align: center;
        border-radius: 999px;
        padding: 7px 10px;
        font-weight: 750;
        font-size: 14px;
        white-space: nowrap;
    }
    .score-pill.good { background: #dcfce7; color: #166534; }
    .score-pill.mid { background: #fef3c7; color: #92400e; }
    .score-pill.low { background: #fee2e2; color: #991b1b; }
    .score-bar {
        height: 8px;
        border-radius: 999px;
        background: #e5e7eb;
        overflow: hidden;
        margin: 14px 0;
    }
    .score-bar span {
        display: block;
        height: 100%;
        border-radius: inherit;
    }
    .score-bar span.good { background: #16a34a; }
    .score-bar span.mid { background: #d97706; }
    .score-bar span.low { background: #dc2626; }
    .metric-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 8px;
        margin-bottom: 12px;
    }
    .metric-cell {
        border: 1px solid #e5e7eb;
        border-radius: 8px;
        padding: 10px;
        min-height: 64px;
        background: #f8fafc;
    }
    .metric-cell b {
        display: block;
        color: #111827;
        font-size: 16px;
        line-height: 1.2;
    }
    .metric-cell span {
        display: block;
        color: #64748b;
        font-size: 12px;
        margin-top: 5px;
    }
    .summary-row {
        display: grid;
        grid-template-columns: 72px 1fr;
        gap: 10px;
        align-items: start;
        margin: 8px 0;
    }
    .summary-row span {
        color: #64748b;
        font-size: 13px;
    }
    .summary-row p {
        margin: 0;
        color: #1f2937;
        line-height: 1.45;
        overflow-wrap: anywhere;
    }
    .summary-path {
        color: #64748b;
        font-size: 12px;
        margin-top: 10px;
        overflow-wrap: anywhere;
    }
    .result-panel.error {
        border-color: #fecaca;
        background: #fef2f2;
    }
    textarea {
        font-size: 14px !important;
        line-height: 1.55 !important;
    }
    @media (max-width: 700px) {
        .gradio-container main {
            padding: 12px !important;
        }
        .metric-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
        .result-head {
            align-items: stretch;
            flex-direction: column;
        }
        .score-pill {
            width: 100%;
        }
        #report-output {
            height: 320px !important;
            min-height: 320px !important;
        }
    }
    """

    with gr.Blocks(
        title="JobFlow Agent",
        theme=gr.themes.Soft(
            primary_hue="teal",
            neutral_hue="slate",
            radius_size="sm",
            text_size="md",
        ),
        css=css,
    ) as demo:
        gr.Markdown(
            """
# JobFlow Agent
自主规划、多工具调用、反思校验、长期记忆的全流程求职智能体
""".strip(),
            elem_id="app-title",
        )

        with gr.Tabs():
            with gr.Tab("求职工作流"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4, min_width=280):
                        resume_file = gr.File(
                            label="简历文件",
                            file_types=[".pdf", ".txt"],
                            type="filepath",
                        )
                        jd_input = gr.Textbox(
                            label="岗位 JD 文本或链接",
                            lines=14,
                            placeholder="粘贴完整 JD，或粘贴公开可访问的 JD 链接",
                        )
                        extra_profile = gr.Textbox(
                            label="补充背景",
                            lines=4,
                            placeholder="可选：补充你想强调但简历中不明显的真实背景",
                        )
                        run_button = gr.Button(
                            "运行全流程 Agent",
                            variant="primary",
                            elem_classes=["primary-button"],
                        )
                        with gr.Accordion("恢复中断的会话", open=False):
                            resume_session_id = gr.Textbox(
                                label="会话 ID",
                                placeholder="run_...",
                            )
                            resume_button = gr.Button("恢复会话")
                    with gr.Column(scale=6, min_width=280):
                        summary_output = gr.HTML(
                            value="",
                        )
                        report_output = gr.Markdown(
                            label="工作流报告",
                            value="上传简历并提交 JD 后，报告会显示在这里。",
                            height=720,
                            elem_id="report-output",
                        )
                        report_file = gr.File(label="下载 Markdown 报告", height=100)

                run_button.click(
                    fn=run_workflow,
                    inputs=[resume_file, jd_input, extra_profile],
                    outputs=[summary_output, report_output, report_file],
                )
                resume_button.click(
                    fn=resume_workflow,
                    inputs=resume_session_id,
                    outputs=[summary_output, report_output, report_file],
                )

            with gr.Tab("长期记忆"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4):
                        memory_question = gr.Textbox(
                            label="记忆问题",
                            lines=4,
                            placeholder="例如：我之前投递过什么岗位？哪些岗位匹配度最高？我长期技能短板是什么？",
                        )
                        ask_button = gr.Button("查询长期记忆", variant="primary")
                    with gr.Column(scale=6):
                        memory_answer = gr.Markdown(
                            label="记忆回答",
                            value="历史投递、匹配度和长期短板会在这里汇总。",
                        )
                ask_button.click(
                    fn=ask_memory,
                    inputs=memory_question,
                    outputs=memory_answer,
                )
                gr.Examples(
                    examples=[
                        "我之前投递过什么岗位？",
                        "哪些岗位匹配度最高？",
                        "我长期技能短板是什么？",
                    ],
                    inputs=memory_question,
                )
                with gr.Accordion("隐私与演示数据管理", open=False):
                    clear_confirm = gr.Checkbox(label="我确认要清空长期记忆", value=False)
                    clear_reports = gr.Checkbox(label="同时删除 outputs 中的 Markdown 报告", value=False)
                    clear_button = gr.Button("清空长期记忆", variant="secondary")
                    clear_result = gr.Markdown()
                    clear_button.click(
                        fn=clear_memory_and_reports,
                        inputs=[clear_confirm, clear_reports],
                        outputs=clear_result,
                    )

            with gr.Tab("模型配置"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4, min_width=280):
                        api_key = gr.Textbox(
                            label="OpenAI 兼容 API Key",
                            type="password",
                            placeholder="留空表示保留已保存的 Key",
                        )
                        clear_api_key = gr.Checkbox(
                            label="清空已保存的 API Key",
                            value=False,
                        )
                        provider = gr.Dropdown(
                            label="服务商预设",
                            choices=PROVIDER_CHOICES,
                            value=detect_model_provider(
                                initial_settings.openai_base_url
                            ),
                        )
                        base_url = gr.Textbox(
                            label="Base URL",
                            value=initial_settings.openai_base_url,
                            placeholder="填写 API 根地址；粘贴 /responses 或 /chat/completions 完整地址会自动修正",
                        )
                        model = gr.Textbox(
                            label="模型名称",
                            value=initial_settings.openai_model,
                            placeholder="例如：gpt-4o-mini / qwen-plus / deepseek-chat",
                        )
                        with gr.Row():
                            temperature = gr.Slider(
                                label="温度",
                                minimum=0,
                                maximum=1,
                                step=0.05,
                                value=initial_settings.llm_temperature,
                            )
                            timeout = gr.Number(
                                label="超时秒数",
                                value=initial_settings.llm_timeout,
                                precision=0,
                            )
                        allow_fallback = gr.Checkbox(
                            label="模型失败时启用本地规则兜底",
                            value=initial_settings.allow_rule_fallback,
                        )
                        access_mode = gr.Radio(
                            label="访问模式",
                            choices=["仅本机访问", "局域网访问"],
                            value=initial_access_mode,
                        )
                        port = gr.Number(
                            label="端口",
                            value=int(_env_value("GRADIO_SERVER_PORT", "7860")),
                            precision=0,
                        )
                        auto_port = gr.Checkbox(
                            label="端口被占用时自动使用下一个可用端口",
                            value=initial_settings.auto_port,
                        )
                        auth_username = gr.Textbox(
                            label="页面登录用户名",
                            value=initial_settings.gradio_auth_username,
                            placeholder="可选；局域网演示建议填写",
                        )
                        auth_password = gr.Textbox(
                            label="页面登录密码",
                            type="password",
                            placeholder="留空表示保留已保存的密码",
                        )
                        clear_auth = gr.Checkbox(
                            label="清空页面登录用户名和密码",
                            value=False,
                        )
                        with gr.Row():
                            load_config_button = gr.Button("读取当前配置")
                            save_config_button = gr.Button("保存配置", variant="primary")
                            test_config_button = gr.Button("测试模型连接")
                    with gr.Column(scale=6, min_width=280):
                        config_status = gr.Markdown(value=get_config_status())

                load_config_button.click(
                    fn=get_config_form_values,
                    outputs=[
                        api_key,
                        provider,
                        base_url,
                        model,
                        temperature,
                        timeout,
                        allow_fallback,
                        access_mode,
                        port,
                        auto_port,
                        auth_username,
                        auth_password,
                        clear_auth,
                        clear_api_key,
                        config_status,
                    ],
                )
                provider.change(
                    fn=apply_provider_preset,
                    inputs=[provider, base_url, model],
                    outputs=[base_url, model],
                )
                save_config_button.click(
                    fn=save_model_config,
                    inputs=[
                        api_key,
                        base_url,
                        model,
                        temperature,
                        timeout,
                        allow_fallback,
                        access_mode,
                        port,
                        auto_port,
                        auth_username,
                        auth_password,
                        clear_auth,
                        clear_api_key,
                    ],
                    outputs=config_status,
                )
                test_config_button.click(
                    fn=test_model_connection,
                    outputs=config_status,
                )

            with gr.Tab("运行状态"):
                status_button = gr.Button("刷新状态")
                status_output = gr.Markdown(value="点击刷新状态后显示当前模型接口、Chroma 路径和报告目录。")
                status_button.click(fn=show_runtime_status, outputs=status_output)

    return demo


def _env_value(key: str, default: str = "") -> str:
    """读取环境变量时先确保 .env 已加载。"""

    settings = get_settings()
    _ = settings
    import os

    return os.getenv(key, default).strip()


def _safe_port(value: int | float | str) -> int:
    """把页面输入规范成安全端口。"""

    try:
        port = int(float(value))
    except (TypeError, ValueError):
        port = 7860
    return max(1024, min(65535, port))
