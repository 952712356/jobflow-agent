"""通用文本、JSON 和文件名处理函数。"""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any


def now_timestamp() -> str:
    """返回适合人读和文件命名的当前时间。"""

    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def now_file_stamp() -> str:
    """返回紧凑时间戳，用于报告文件名。"""

    return datetime.now().strftime("%Y%m%d_%H%M%S")


def clean_text(text: str | None) -> str:
    """清理 PDF/TXT/JD 中常见的空白噪声。"""

    if not text:
        return ""
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def polish_generated_text(text: str | None) -> str:
    """轻量润色模型生成文本，去掉常见碎片和标点噪声。"""

    text = clean_text(text)
    if not text:
        return ""

    text = re.sub(r"\s+([，。！？；：、])", r"\1", text)
    text = re.sub(r"([（【“‘])\s+", r"\1", text)
    text = re.sub(r"\s+([）】”’])", r"\1", text)
    text = re.sub(r"[，,]{2,}", "，", text)
    text = re.sub(r"[。\.]{2,}", "。", text)
    text = re.sub(r"[；;]{2,}", "；", text)
    text = re.sub(r"[、]{2,}", "、", text)
    text = re.sub(r"[“\"']\s*[”\"']", "", text)
    text = re.sub(
        r"(岗位关键词|关键词|核心能力)[“\"](?:的|地|得|和|与|及|以及|提出|实施|推进|落地){1,12}[”\"]",
        r"\1",
        text,
    )
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def truncate_text(text: str, max_chars: int) -> str:
    """限制传给模型或报告的文本长度，避免上下文爆掉。"""

    if len(text) <= max_chars:
        return text
    head = text[: max_chars // 2]
    tail = text[-max_chars // 2 :]
    return f"{head}\n\n[...中间内容已截断...]\n\n{tail}"


def is_probable_url(text: str) -> bool:
    """简单识别用户粘贴的是 JD 链接还是正文。"""

    return bool(re.match(r"^https?://", (text or "").strip(), re.I))


def normalize_list(value: Any) -> list[str]:
    """把模型返回的字符串/列表统一成去重列表。"""

    if value is None:
        return []
    if isinstance(value, str):
        items = re.split(r"[,，;；\n、]+", value)
    elif isinstance(value, list):
        items = value
    else:
        items = [str(value)]

    result: list[str] = []
    seen: set[str] = set()
    for item in items:
        text = str(item).strip(" -•\t\n\r")
        if text and text.lower() not in seen:
            seen.add(text.lower())
            result.append(text)
    return result


def extract_json_object(text: str) -> dict[str, Any]:
    """从模型输出中提取 JSON 对象。

    兼容模型偶尔包一层 Markdown 代码块的情况。
    """

    if not text:
        return {}

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S | re.I)
    raw = fenced.group(1) if fenced else text
    raw = raw.strip()

    try:
        value = json.loads(raw)
        return value if isinstance(value, dict) else {}
    except json.JSONDecodeError:
        pass

    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        try:
            value = json.loads(raw[start : end + 1])
            return value if isinstance(value, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def sanitize_filename(text: str, default: str = "job_report") -> str:
    """生成跨平台安全文件名，同时尽量保留中文可读性。"""

    text = (text or default).strip()
    text = re.sub(r"[\\/:*?\"<>|]+", "_", text)
    text = re.sub(r"\s+", "_", text)
    text = text.strip("._ ")
    return text[:80] or default


def markdown_list(items: list[str], empty: str = "暂无") -> str:
    """把列表渲染为 Markdown bullet。"""

    normalized = normalize_list(items)
    if not normalized:
        return f"- {empty}"
    return "\n".join(f"- {item}" for item in normalized)


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 120) -> list[str]:
    """按字符切分长期记忆文本块。"""

    text = clean_text(text)
    if not text:
        return []

    chunks: list[str] = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(text):
        chunks.append(text[start : start + chunk_size])
        start += step
    return chunks


def cosine_similarity(left: list[float], right: list[float]) -> float:
    """轻量余弦相似度，用于本地打分兜底。"""

    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


def stable_id(*parts: str) -> str:
    """根据多段文本生成稳定短 ID。"""

    raw = "::".join(parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def ensure_parent(path: Path) -> None:
    """确保目标文件父目录存在。"""

    path.parent.mkdir(parents=True, exist_ok=True)
