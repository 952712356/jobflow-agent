"""项目配置读取。

本项目默认全程本地运行；如果配置了 OpenAI 兼容接口，就会调用真实模型。
未配置 API Key 时会自动启用本地规则兜底，便于面试现场离线演示。
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from dotenv import load_dotenv


def get_project_root() -> Path:
    """返回项目运行根目录。

    源码运行时是仓库根目录；PyInstaller 打包后是 exe 所在目录。
    这样 `.env`、Chroma 数据和报告都会写在用户能看到的位置。
    """

    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


PROJECT_ROOT = get_project_root()
ENV_PATH = PROJECT_ROOT / ".env"

OPENAI_COMPATIBLE_PROTOCOL = "Chat Completions"
_ACTION_PATH_SUFFIXES = ("/chat/completions", "/responses")


@dataclass(frozen=True)
class Settings:
    """集中管理运行时配置，避免散落在业务代码中。"""

    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    chroma_dir: Path = PROJECT_ROOT / "data" / "chroma"
    output_dir: Path = PROJECT_ROOT / "outputs"
    logs_dir: Path = PROJECT_ROOT / "logs"
    checkpoint_path: Path = PROJECT_ROOT / "data" / "checkpoints.sqlite3"

    openai_api_key: str = ""
    openai_base_url: str = ""
    openai_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.2
    llm_timeout: float = 60.0
    llm_max_retries: int = 2
    allow_rule_fallback: bool = True

    max_resume_chars: int = 24000
    max_jd_chars: int = 18000
    max_llm_context_chars: int = 12000
    max_resume_file_bytes: int = 10 * 1024 * 1024
    max_url_response_bytes: int = 2 * 1024 * 1024
    allow_private_urls: bool = False
    chroma_collection: str = "jobflow_long_term_memory"
    gradio_auth_username: str = ""
    gradio_auth_password: str = ""
    auto_port: bool = True


def get_settings() -> Settings:
    """读取 .env 和环境变量，返回不可变配置对象。"""

    if not ENV_PATH.exists() and (PROJECT_ROOT / ".env.example").exists():
        ENV_PATH.write_text(
            (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8"),
            encoding="utf-8",
        )

    # 显式环境变量优先于 .env，便于 CI/测试把运行数据隔离到临时目录。
    # 配置页保存时会同步更新 os.environ，因此无需用 .env 覆盖当前进程。
    load_dotenv(ENV_PATH, override=False)

    runtime_root_raw = os.getenv("JOBFLOW_RUNTIME_DIR", "").strip()
    runtime_root = (
        Path(runtime_root_raw).expanduser().resolve()
        if runtime_root_raw
        else PROJECT_ROOT
    )
    data_dir = runtime_root / "data"

    raw_base_url = os.getenv("OPENAI_BASE_URL", "").strip()
    try:
        base_url, _ = normalize_openai_base_url(raw_base_url)
    except ValueError:
        # 保留无效原值供配置页展示和修正，避免一个手误让整个应用无法启动。
        base_url = raw_base_url

    return Settings(
        project_root=PROJECT_ROOT,
        data_dir=data_dir,
        chroma_dir=data_dir / "chroma",
        output_dir=runtime_root / "outputs",
        logs_dir=runtime_root / "logs",
        checkpoint_path=data_dir / "checkpoints.sqlite3",
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        openai_base_url=base_url,
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip(),
        llm_temperature=_safe_float(os.getenv("LLM_TEMPERATURE"), 0.2, 0.0, 1.0),
        llm_timeout=_safe_float(os.getenv("LLM_TIMEOUT"), 60.0, 5.0, 300.0),
        llm_max_retries=_safe_int(os.getenv("LLM_MAX_RETRIES"), 2, 0, 5),
        allow_rule_fallback=os.getenv("ALLOW_RULE_FALLBACK", "true").lower()
        in {"1", "true", "yes", "y"},
        max_resume_chars=_safe_int(os.getenv("MAX_RESUME_CHARS"), 24000, 2000, 100000),
        max_jd_chars=_safe_int(os.getenv("MAX_JD_CHARS"), 18000, 1000, 80000),
        max_llm_context_chars=_safe_int(
            os.getenv("MAX_LLM_CONTEXT_CHARS"), 12000, 1000, 60000
        ),
        max_resume_file_bytes=_safe_int(
            os.getenv("MAX_RESUME_FILE_BYTES"),
            10 * 1024 * 1024,
            1024,
            50 * 1024 * 1024,
        ),
        max_url_response_bytes=_safe_int(
            os.getenv("MAX_URL_RESPONSE_BYTES"),
            2 * 1024 * 1024,
            1024,
            10 * 1024 * 1024,
        ),
        allow_private_urls=os.getenv("ALLOW_PRIVATE_URLS", "false").lower()
        in {"1", "true", "yes", "y"},
        chroma_collection=os.getenv(
            "CHROMA_COLLECTION", "jobflow_long_term_memory"
        ).strip(),
        gradio_auth_username=os.getenv("GRADIO_AUTH_USERNAME", "").strip(),
        gradio_auth_password=os.getenv("GRADIO_AUTH_PASSWORD", "").strip(),
        auto_port=os.getenv("AUTO_PORT", "true").lower() in {"1", "true", "yes", "y"},
    )


def normalize_openai_base_url(value: str) -> tuple[str, bool]:
    """校验 OpenAI 兼容 Base URL，并移除误填的具体动作端点。"""

    raw = (value or "").strip()
    if not raw:
        return "", False

    parsed = urlsplit(raw)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Base URL 必须是包含 http:// 或 https:// 的完整地址。")
    if parsed.username or parsed.password:
        raise ValueError("Base URL 不能包含用户名或密码。")
    if parsed.query or parsed.fragment:
        raise ValueError("Base URL 不能包含查询参数或锚点。")

    path = parsed.path.rstrip("/")
    action_endpoint_removed = False
    lower_path = path.lower()
    for suffix in _ACTION_PATH_SUFFIXES:
        if lower_path.endswith(suffix):
            path = path[: -len(suffix)].rstrip("/")
            action_endpoint_removed = True
            break

    normalized = urlunsplit(
        (parsed.scheme.lower(), parsed.netloc, path, "", "")
    ).rstrip("/")
    return normalized, action_endpoint_removed


def detect_model_provider(base_url: str) -> str:
    """根据 Base URL 返回配置页使用的服务商名称。"""

    if not (base_url or "").strip():
        return "OpenAI 官方"
    try:
        normalized, _ = normalize_openai_base_url(base_url)
        hostname = (urlsplit(normalized).hostname or "").lower()
    except ValueError:
        return "自定义 OpenAI 兼容"
    if hostname == "api.deepseek.com" or hostname.endswith(".api.deepseek.com"):
        return "DeepSeek 官方"
    if hostname == "ark.cn-beijing.volces.com":
        return "火山方舟（北京）"
    if hostname == "api.openai.com":
        return "OpenAI 官方"
    return "自定义 OpenAI 兼容"


def mask_secret(secret: str) -> str:
    """隐藏 API Key，只露出少量首尾字符。"""

    secret = (secret or "").strip()
    if not secret:
        return "未配置"
    if len(secret) <= 10:
        return secret[:2] + "***"
    return f"{secret[:6]}***{secret[-4:]}"


def save_env_config(updates: dict[str, Any]) -> Settings:
    """把页面配置写入 .env，并同步到当前进程环境变量。

    只更新传入字段，保留 .env 中其他配置和注释，适合演示现场直接改 Key。
    """

    if not ENV_PATH.exists() and (PROJECT_ROOT / ".env.example").exists():
        ENV_PATH.write_text(
            (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8"),
            encoding="utf-8",
        )

    lines = ENV_PATH.read_text(encoding="utf-8").splitlines() if ENV_PATH.exists() else []
    normalized = {key: _env_value(value) for key, value in updates.items()}
    existing_keys: set[str] = set()
    new_lines: list[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in line:
            new_lines.append(line)
            continue

        key = line.split("=", 1)[0].strip()
        if key in normalized:
            new_lines.append(f"{key}={normalized[key]}")
            existing_keys.add(key)
        else:
            new_lines.append(line)

    for key, value in normalized.items():
        if key not in existing_keys:
            new_lines.append(f"{key}={value}")

    ENV_PATH.write_text("\n".join(new_lines).rstrip() + "\n", encoding="utf-8")

    for key, value in normalized.items():
        os.environ[key] = value

    return get_settings()


def _env_value(value: Any) -> str:
    """把页面值转换成 .env 友好的字符串。"""

    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return ""
    return str(value).strip()


def _safe_int(value: str | None, default: int, minimum: int, maximum: int) -> int:
    """安全解析整数型配置，避免手写 .env 时把应用启动搞崩。"""

    try:
        parsed = int(float(str(value).strip()))
    except (TypeError, ValueError):
        parsed = default
    return max(minimum, min(maximum, parsed))


def _safe_float(value: str | None, default: float, minimum: float, maximum: float) -> float:
    """安全解析浮点型配置。"""

    try:
        parsed = float(str(value).strip())
    except (TypeError, ValueError):
        parsed = default
    return max(minimum, min(maximum, parsed))
