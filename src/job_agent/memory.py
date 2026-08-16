"""双层记忆系统：短期上下文 + Chroma 长期向量记忆。"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any

from .config import Settings
from .llm import LLMClient
from .models import JobAgentState, MemoryAnswer
from .utils import chunk_text, clean_text, now_timestamp, stable_id, truncate_text


class HashingEmbedder:
    """无需外部模型的轻量文本向量器。

    这不是为了替代生产级 embedding 模型，而是保证项目在本地演示时无需下载
    额外权重也能使用 Chroma 完成长期记忆检索。
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        """把文本编码为定长归一化向量。"""

        vector = [0.0] * self.dim
        tokens = self._tokenize(text)
        if not tokens:
            return vector

        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign

        norm = sum(value * value for value in vector) ** 0.5
        if norm == 0:
            return vector
        return [value / norm for value in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """批量向量化文档。"""

        return [self.embed(text) for text in texts]

    def _tokenize(self, text: str) -> list[str]:
        """混合处理中英文 token。"""

        text = clean_text(text).lower()
        english = re.findall(r"[a-z][a-z0-9+#./-]{1,}", text)
        chinese_chars = re.findall(r"[\u4e00-\u9fff]", text)
        chinese_bigrams = [
            "".join(chinese_chars[index : index + 2])
            for index in range(max(0, len(chinese_chars) - 1))
        ]
        return english + chinese_chars + chinese_bigrams


@dataclass
class MemoryRecord:
    """准备写入 Chroma 的长期记忆记录。"""

    document: str
    metadata: dict[str, Any]


class LongTermMemory:
    """Chroma 本地长期记忆。"""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.embedder = HashingEmbedder()
        self.enabled = True
        self.error = ""
        self.client: Any | None = None
        self.collection: Any | None = None

        settings.chroma_dir.mkdir(parents=True, exist_ok=True)
        try:
            import chromadb

            self.client = chromadb.PersistentClient(path=str(settings.chroma_dir))
            self.collection = self.client.get_or_create_collection(
                name=settings.chroma_collection,
                metadata={"description": "JobFlow Agent long-term memory"},
            )
        except Exception as exc:  # pragma: no cover - 依赖安装前兜底
            self.enabled = False
            self.error = f"Chroma 初始化失败：{exc}"

    def clear_all(self) -> dict[str, Any]:
        """清空长期记忆集合并重建。"""

        if not self.enabled or self.client is None:
            return {"cleared": False, "reason": self.error or "Chroma 不可用"}
        try:
            try:
                self.client.delete_collection(self.settings.chroma_collection)
            except Exception:
                # 集合不存在时无需报错，直接重建即可。
                pass
            self.collection = self.client.get_or_create_collection(
                name=self.settings.chroma_collection,
                metadata={"description": "JobFlow Agent long-term memory"},
            )
            return {"cleared": True}
        except Exception as exc:
            return {"cleared": False, "reason": str(exc)}

    def store_application(self, state: JobAgentState) -> dict[str, Any]:
        """把一次完整求职工作流写入长期记忆。"""

        if not self.enabled or self.collection is None:
            return {"stored": False, "reason": self.error}

        records = self._build_application_records(state)
        if not records:
            return {"stored": False, "reason": "没有可存储内容"}

        user_id = state.get("user_id", "local_user")
        application_id = state.get("application_id") or stable_id(
            user_id,
            state.get("resume_text", ""),
            state.get("jd_text", ""),
        )
        ids = [
            stable_id(user_id, application_id, record.metadata.get("kind", str(index)))
            for index, record in enumerate(records)
        ]
        documents = [record.document for record in records]
        embeddings = self.embedder.embed_documents(documents)
        metadatas = [self._sanitize_metadata(record.metadata) for record in records]

        existing_ids: set[str] = set()
        try:
            existing = self.collection.get(
                where={
                    "$and": [
                        {"application_id": application_id},
                        {"user_id": user_id},
                    ]
                },
                include=["metadatas"],
            )
            existing_ids = set(existing.get("ids", []))
        except Exception:
            existing_ids = set()

        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        stale_ids = sorted(existing_ids - set(ids))
        if stale_ids:
            self.collection.delete(ids=stale_ids)
        return {
            "stored": True,
            "count": len(records),
            "application_id": application_id,
            "replaced": len(existing_ids),
        }

    def retrieve_context(
        self,
        query: str,
        n_results: int = 5,
        user_id: str = "local_user",
    ) -> str:
        """为当前求职任务检索相似历史经验，作为短上下文。"""

        hits = self.search(query, n_results=n_results, user_id=user_id)
        if not hits:
            return ""

        lines = []
        for index, hit in enumerate(hits, start=1):
            meta = hit.get("metadata", {})
            lines.append(
                f"{index}. {meta.get('title', '未知岗位')} / "
                f"{meta.get('company', '未知公司')} / "
                f"匹配度 {meta.get('score', '未知')}："
                f"{truncate_text(hit.get('document', ''), 260)}"
            )
        return "\n".join(lines)

    def search(
        self,
        query: str,
        n_results: int = 5,
        user_id: str = "local_user",
    ) -> list[dict[str, Any]]:
        """向量检索长期记忆。"""

        if not self.enabled or self.collection is None or not clean_text(query):
            return []
        try:
            result = self.collection.query(
                query_embeddings=[self.embedder.embed(query)],
                n_results=max(n_results, n_results * 4),
                include=["documents", "metadatas", "distances"],
            )
        except Exception:
            return []

        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        hits: list[dict[str, Any]] = []
        for document, metadata, distance in zip(documents, metadatas, distances):
            metadata = metadata or {}
            record_user = str(metadata.get("user_id", ""))
            is_legacy_local_record = not record_user and user_id == "local_user"
            if record_user != user_id and not is_legacy_local_record:
                continue
            hits.append(
                {
                    "document": document,
                    "metadata": metadata,
                    "distance": distance,
                }
            )
        return hits[:n_results]

    def answer_question(
        self,
        question: str,
        llm: LLMClient,
        user_id: str = "local_user",
    ) -> MemoryAnswer:
        """回答用户关于历史投递和长期短板的问题。"""

        question = clean_text(question)
        if not question:
            return MemoryAnswer(answer="请输入想查询的长期记忆问题。", references=[])
        if not self.enabled or self.collection is None:
            return MemoryAnswer(answer=f"长期记忆暂不可用：{self.error}", references=[])

        all_records = self._get_all_records(user_id=user_id)
        if not all_records:
            return MemoryAnswer(answer="目前还没有历史投递记录。先运行一次求职工作流吧。", references=[])

        if re.search(r"最高|最匹配|匹配度|分数", question):
            return self._answer_top_matches(all_records)
        if re.search(r"短板|缺口|薄弱|长期|不足", question):
            return self._answer_skill_gaps(all_records)
        if re.search(r"之前|历史|投递过|申请过", question):
            return self._answer_previous_jobs(all_records)

        hits = self.search(question, n_results=6, user_id=user_id)
        context = "\n\n".join(
            f"资料{index}：{hit['document']}"
            for index, hit in enumerate(hits, start=1)
        )
        fallback = self._fallback_memory_summary(question, hits)
        answer = llm.generate_text(
            "你是求职长期记忆助手，只能基于给定历史记录回答，不要编造。",
            f"用户问题：{question}\n\n历史记录：\n{context}\n\n请用中文简洁回答。",
            fallback=fallback,
            operation="memory_question",
        )
        return MemoryAnswer(answer=answer or fallback, references=hits)

    def _build_application_records(self, state: JobAgentState) -> list[MemoryRecord]:
        """把状态拆成多条可检索长期记忆。"""

        jd = state.get("jd_analysis", {})
        match = state.get("match_result", {})
        optimized = state.get("optimized_resume", {})
        strategy = state.get("resume_strategy", {})
        profile = state.get("resume_profile", {})
        quality = state.get("quality_report", {})
        title = jd.get("position_title", "未知岗位")
        company = jd.get("company_name", "未知公司")
        score = int(match.get("score", 0) or 0)
        created_at = state.get("created_at", now_timestamp())
        application_id = state.get("application_id") or stable_id(
            state.get("user_id", "local_user"),
            state.get("resume_text", ""),
            state.get("jd_text", ""),
        )
        missing_skills = ", ".join(match.get("missing_skills", [])[:12])

        base_meta = {
            "application_id": application_id,
            "session_id": state.get("session_id", ""),
            "user_id": state.get("user_id", "local_user"),
            "created_at": created_at,
            "title": title,
            "company": company,
            "score": score,
            "missing_skills": missing_skills,
            "source": "job_application",
        }

        summary_doc = "\n".join(
            [
                f"投递岗位：{company} - {title}",
                f"匹配度：{score}",
                f"匹配技能：{', '.join(match.get('matched_skills', []))}",
                f"短板：{', '.join(match.get('shortcomings', []))}",
                f"岗位关键词：{', '.join(jd.get('keywords', []))}",
            ]
        )

        records = [
            MemoryRecord(
                document=summary_doc,
                metadata={**base_meta, "kind": "application_summary"},
            ),
            MemoryRecord(
                document="JD 解析：\n" + json.dumps(jd, ensure_ascii=False, indent=2),
                metadata={**base_meta, "kind": "jd_analysis"},
            ),
            MemoryRecord(
                document=(
                    "简历优化版本：\n"
                    + json.dumps(optimized, ensure_ascii=False, indent=2)
                    + "\n\n优化策略：\n"
                    + json.dumps(strategy, ensure_ascii=False, indent=2)
                    + "\n\n简历画像：\n"
                    + json.dumps(profile, ensure_ascii=False, indent=2)
                ),
                metadata={**base_meta, "kind": "resume_version"},
            ),
            MemoryRecord(
                document="投递质量门：\n" + json.dumps(quality, ensure_ascii=False, indent=2),
                metadata={**base_meta, "kind": "quality_report"},
            ),
            MemoryRecord(
                document="面试记录：\n"
                + json.dumps(state.get("interview_pack", []), ensure_ascii=False, indent=2),
                metadata={**base_meta, "kind": "interview_record"},
            ),
        ]

        report = state.get("report_markdown", "")
        for index, chunk in enumerate(chunk_text(report, chunk_size=1200, overlap=160)):
            records.append(
                MemoryRecord(
                    document=chunk,
                    metadata={**base_meta, "kind": f"report_chunk_{index + 1}"},
                )
            )
        return records

    def _get_all_records(self, user_id: str = "local_user") -> list[dict[str, Any]]:
        """读取所有长期记忆记录。"""

        if not self.enabled or self.collection is None:
            return []
        try:
            result = self.collection.get(include=["documents", "metadatas"], limit=10000)
        except Exception:
            return []

        ids = result.get("ids", [])
        documents = result.get("documents", [])
        metadatas = result.get("metadatas", [])
        records = []
        for record_id, document, metadata in zip(ids, documents, metadatas):
            metadata = metadata or {}
            record_user = str(metadata.get("user_id", ""))
            is_legacy_local_record = not record_user and user_id == "local_user"
            if record_user != user_id and not is_legacy_local_record:
                continue
            records.append(
                {
                    "id": record_id,
                    "document": document,
                    "metadata": metadata,
                }
            )
        return records

    def _answer_previous_jobs(self, records: list[dict[str, Any]]) -> MemoryAnswer:
        """回答历史投递岗位。"""

        summaries = self._unique_application_summaries(records)
        lines = ["你之前记录过这些投递："]
        for item in summaries:
            meta = item["metadata"]
            lines.append(
                f"- {meta.get('created_at', '未知时间')}："
                f"{meta.get('company', '未知公司')} - {meta.get('title', '未知岗位')}，"
                f"匹配度 {meta.get('score', '未知')}"
            )
        return MemoryAnswer(answer="\n".join(lines), references=summaries)

    def _answer_top_matches(self, records: list[dict[str, Any]]) -> MemoryAnswer:
        """回答匹配度最高岗位。"""

        summaries = sorted(
            self._unique_application_summaries(records),
            key=lambda item: float(item["metadata"].get("score", 0) or 0),
            reverse=True,
        )
        lines = ["历史匹配度最高的岗位："]
        for item in summaries[:5]:
            meta = item["metadata"]
            lines.append(
                f"- {meta.get('company', '未知公司')} - {meta.get('title', '未知岗位')}："
                f"{meta.get('score', '未知')} 分"
            )
        return MemoryAnswer(answer="\n".join(lines), references=summaries[:5])

    def _answer_skill_gaps(self, records: list[dict[str, Any]]) -> MemoryAnswer:
        """聚合长期技能短板。"""

        counter: dict[str, int] = {}
        refs = self._unique_application_summaries(records)
        for item in refs:
            raw = str(item["metadata"].get("missing_skills", ""))
            for skill in re.split(r"[,，、;；]\s*", raw):
                skill = skill.strip()
                if skill:
                    counter[skill] = counter.get(skill, 0) + 1

        if not counter:
            return MemoryAnswer(
                answer="历史记录里还没有稳定出现的技能短板。继续积累几次投递后会更准确。",
                references=refs,
            )

        ranked = sorted(counter.items(), key=lambda item: (-item[1], item[0]))[:8]
        lines = ["你的长期技能短板主要集中在："]
        for skill, count in ranked:
            lines.append(f"- {skill}：在 {count} 次投递中被识别为缺口")
        lines.append("建议优先用真实项目、Demo、开源提交或学习笔记补充这些能力证据。")
        return MemoryAnswer(answer="\n".join(lines), references=refs)

    def _unique_application_summaries(
        self,
        records: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """按 application_id 去重，只保留投递摘要。"""

        result: list[dict[str, Any]] = []
        seen: set[str] = set()
        for record in records:
            meta = record["metadata"]
            if meta.get("kind") != "application_summary":
                continue
            app_id = str(meta.get("application_id", ""))
            if app_id and app_id not in seen:
                seen.add(app_id)
                result.append(record)
        return sorted(result, key=lambda item: item["metadata"].get("created_at", ""), reverse=True)

    def _fallback_memory_summary(
        self,
        question: str,
        hits: list[dict[str, Any]],
    ) -> str:
        """没有模型时的长期记忆问答兜底。"""

        if not hits:
            return "没有检索到足够相关的历史记录。"
        lines = [f"基于长期记忆中与“{question}”最相关的记录："]
        for hit in hits[:5]:
            meta = hit.get("metadata", {})
            lines.append(
                f"- {meta.get('company', '未知公司')} - {meta.get('title', '未知岗位')}："
                f"{truncate_text(hit.get('document', ''), 180)}"
            )
        return "\n".join(lines)

    def _sanitize_metadata(self, metadata: dict[str, Any]) -> dict[str, str | int | float | bool]:
        """Chroma metadata 只接受基础类型，这里统一清洗。"""

        clean: dict[str, str | int | float | bool] = {}
        for key, value in metadata.items():
            if isinstance(value, (str, int, float, bool)):
                clean[key] = value
            elif value is None:
                clean[key] = ""
            else:
                clean[key] = json.dumps(value, ensure_ascii=False)
        return clean
