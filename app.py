"""项目启动入口。"""

from __future__ import annotations

import ipaddress
import os
import socket
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from job_agent.config import get_settings  # noqa: E402
from job_agent.observability import configure_logging  # noqa: E402
from job_agent.ui import build_demo  # noqa: E402


def main() -> None:
    """启动 Gradio Web UI。"""

    settings = get_settings()
    configure_logging(settings)
    server_name = os.getenv("GRADIO_SERVER_NAME", "127.0.0.1")
    requested_port = int(os.getenv("GRADIO_SERVER_PORT", "7860"))
    server_port = _find_available_port(requested_port) if settings.auto_port else requested_port
    os.environ["JOBFLOW_ACTIVE_PORT"] = str(server_port)
    demo = build_demo()
    auth = None
    if settings.gradio_auth_username and settings.gradio_auth_password:
        auth = (settings.gradio_auth_username, settings.gradio_auth_password)
    if not _is_local_bind_address(server_name) and auth is None:
        raise RuntimeError("非本机访问必须配置 GRADIO_AUTH_USERNAME 和 GRADIO_AUTH_PASSWORD。")
    demo.queue(default_concurrency_limit=2).launch(
        server_name=server_name,
        server_port=server_port,
        inbrowser=True,
        show_error=False,
        auth=auth,
    )


def _find_available_port(start_port: int, max_attempts: int = 20) -> int:
    """端口占用时自动后移，提升便携版双击成功率。"""

    for port in range(start_port, start_port + max_attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.2)
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return start_port


def _is_local_bind_address(server_name: str) -> bool:
    """判断监听地址是否仅限本机。"""

    normalized = (server_name or "").strip().lower()
    if normalized == "localhost":
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


if __name__ == "__main__":
    main()
