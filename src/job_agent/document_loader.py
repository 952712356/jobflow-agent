"""简历与 JD 输入加载。"""

from __future__ import annotations

import ipaddress
import socket
from pathlib import Path
from urllib.parse import urljoin, urlsplit

from .config import Settings
from .utils import clean_text, is_probable_url, truncate_text


def load_resume_file(file_path: str | Path | None, settings: Settings) -> str:
    """读取 PDF/TXT 简历文本。"""

    if not file_path:
        raise ValueError("请先上传 PDF 或 TXT 简历。")

    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"简历文件不存在：{path}")
    if path.stat().st_size > settings.max_resume_file_bytes:
        limit_mb = settings.max_resume_file_bytes / (1024 * 1024)
        raise ValueError(f"简历文件过大，请上传不超过 {limit_mb:.0f} MB 的文件。")

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        text = _read_pdf(path)
    elif suffix == ".txt":
        text = _read_txt(path)
    else:
        raise ValueError("仅支持 PDF / TXT 简历文件。")

    text = clean_text(text)
    if not text:
        raise ValueError("没有从简历中解析到有效文本，请尝试 TXT 版本。")
    return truncate_text(text, settings.max_resume_chars)


def load_jd_text(jd_input: str, settings: Settings) -> str:
    """读取 JD 正文；如果用户输入 URL，则尝试抓取页面文本。"""

    jd_input = clean_text(jd_input)
    if not jd_input:
        raise ValueError("请粘贴岗位 JD 文本或 JD 链接。")

    if is_probable_url(jd_input):
        fetched = _fetch_url_text(jd_input, settings)
        if not fetched:
            raise ValueError("JD 页面没有可提取的正文，请直接粘贴岗位描述文本。")
        return truncate_text(fetched, settings.max_jd_chars)

    return truncate_text(jd_input, settings.max_jd_chars)


def _read_pdf(path: Path) -> str:
    """用 pypdf 提取 PDF 文本。"""

    try:
        from pypdf import PdfReader
    except Exception as exc:  # pragma: no cover - 依赖缺失时给清晰提示
        raise RuntimeError("缺少 pypdf，请先执行 pip install -r requirements.txt") from exc

    reader = PdfReader(str(path))
    pages: list[str] = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n".join(pages)


def _read_txt(path: Path) -> str:
    """兼容 UTF-8、GBK、UTF-16 等常见编码。"""

    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "utf-16"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


def _fetch_url_text(url: str, settings: Settings) -> str:
    """受限抓取公开 HTTP(S) 页面，阻止内网 SSRF 与超大响应。"""

    try:
        import requests
        from bs4 import BeautifulSoup
    except Exception as exc:  # pragma: no cover - dependency issue
        raise RuntimeError("缺少网页解析依赖，请重新安装 requirements.txt。") from exc

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"
        )
    }
    current_url = url
    try:
        for redirect_count in range(4):
            _validate_fetch_url(current_url, settings.allow_private_urls)
            response = requests.get(
                current_url,
                timeout=(5, 12),
                headers=headers,
                allow_redirects=False,
                stream=True,
            )
            try:
                if response.is_redirect or response.is_permanent_redirect:
                    location = response.headers.get("Location", "").strip()
                    if not location or redirect_count >= 3:
                        raise ValueError("JD 链接重定向次数过多或目标无效。")
                    current_url = urljoin(current_url, location)
                    continue

                response.raise_for_status()
                content_type = response.headers.get("Content-Type", "").lower()
                allowed_types = ("text/html", "text/plain", "application/xhtml+xml")
                if content_type and not any(item in content_type for item in allowed_types):
                    raise ValueError("JD 链接返回的不是可解析的网页或文本。")

                payload = bytearray()
                for chunk in response.iter_content(chunk_size=64 * 1024):
                    if not chunk:
                        continue
                    payload.extend(chunk)
                    if len(payload) > settings.max_url_response_bytes:
                        raise ValueError("JD 页面内容过大，请直接粘贴岗位描述文本。")

                encoding = response.encoding or "utf-8"
                page_text = bytes(payload).decode(encoding, errors="replace")
                if "text/plain" in content_type:
                    return clean_text(page_text)

                soup = BeautifulSoup(page_text, "html.parser")
                for tag in soup(["script", "style", "noscript", "svg"]):
                    tag.decompose()
                return clean_text(soup.get_text("\n"))
            finally:
                response.close()
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(
            "无法安全抓取该 JD 链接，请检查链接或直接粘贴岗位描述文本。"
        ) from exc
    return ""


def _validate_fetch_url(url: str, allow_private_urls: bool) -> None:
    parsed = urlsplit(url)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        raise ValueError("只支持有效的 HTTP(S) JD 链接。")
    if parsed.username or parsed.password:
        raise ValueError("JD 链接不能包含用户名或密码。")
    if allow_private_urls:
        return

    port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
    try:
        addresses = {
            item[4][0]
            for item in socket.getaddrinfo(parsed.hostname, port, type=socket.SOCK_STREAM)
        }
    except socket.gaierror as exc:
        raise ValueError("无法解析 JD 链接的域名。") from exc
    if not addresses:
        raise ValueError("JD 链接没有可用的网络地址。")
    if any(_is_non_public_address(address) for address in addresses):
        raise ValueError("出于安全原因，不允许抓取本机、内网或保留地址。")


def _is_non_public_address(address: str) -> bool:
    ip = ipaddress.ip_address(address)
    return not ip.is_global
