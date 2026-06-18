"""
BM25 关键词检索器 — 内存索引，服务于 Fusion 混合检索
"""
import re
from typing import List, Optional, Tuple

import jieba
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from utils.logger_handler import logger


class BM25Retriever:
    """轻量 BM25 检索器：全量 chunk 内存索引，支持语言/文件过滤

    使用方式：
        retriever = BM25Retriever(vector_store)
        results = retriever.search(query, k=50, language="Chinese", file_filter=["发电机手册"])
    """

    def __init__(self, vector_store):
        """
        Args:
            vector_store: VectorStoreService 实例，用于从 Chroma 拉取全量文档
        """
        self._docs: list[Document] = []
        self._metas: list[dict] = []
        self._bm25: Optional[BM25Okapi] = None

        self._build_index(vector_store)

    # ─── 分词 ───────────────────────────────────────────────

    @staticmethod
    def tokenize(text: str) -> list[str]:
        """中文用 jieba 分词 + 英文/数字用正则补充分词"""
        tokens: list[str] = []

        # 1. jieba 分词（中文）
        for word in jieba.cut(text):
            word = word.strip()
            if word and len(word) > 1:          # 过滤单字和空格
                tokens.append(word)

        # 2. 正则提取英文连续字母串和数字（jieba 可能漏掉）
        en_tokens = re.findall(r"[a-zA-Z0-9]{2,}", text.lower())
        tokens.extend(en_tokens)

        return tokens

    # ─── 索引构建 ───────────────────────────────────────────

    def _build_index(self, vector_store) -> None:
        """从 Chroma 全量加载文档到内存并构建 BM25 索引"""
        logger.info("[BM25] 开始从 Chroma 加载全量文档...")

        all_data = vector_store.vector_store.get()
        documents = all_data.get("documents", [])
        metadatas = all_data.get("metadatas", [])

        corpus: list[list[str]] = []
        for doc_text, meta in zip(documents, metadatas):
            if not doc_text or not doc_text.strip():
                continue

            self._docs.append(Document(page_content=doc_text, metadata=meta))
            self._metas.append(meta)
            corpus.append(self.tokenize(doc_text))

        if not corpus:
            logger.warning("[BM25] 知识库为空，BM25 索引未构建")
            return

        self._bm25 = BM25Okapi(corpus)
        logger.info(f"[BM25] 索引构建完成，共 {len(corpus)} 个文档")

    # ─── 检索 ───────────────────────────────────────────────

    def search(
        self,
        query: str,
        k: int = 50,
        language: Optional[str] = None,
        file_filter: Optional[list[str]] = None,
    ) -> list[tuple[Document, float]]:
        """
        BM25 检索，返回 (文档, 分数) 列表

        Args:
            query: 查询文本
            k: 返回条数
            language: 语言过滤（可选）
            file_filter: 文件名过滤列表（可选）

        Returns:
            [(Document, bm25_score), ...]  按分数降序
        """
        if self._bm25 is None:
            logger.warning("[BM25] 索引为空，返回空结果")
            return []

        query_tokens = self.tokenize(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)

        # 遍历过滤 + 收集
        filtered: list[tuple[Document, float]] = []
        for i, score in enumerate(scores):
            if score <= 0:          # BM25 零分 = 无匹配，跳过
                continue
            meta = self._metas[i]
            if language and meta.get("language") != language:
                continue
            if file_filter and meta.get("file_name") not in file_filter:
                continue
            filtered.append((self._docs[i], float(score)))

        # 降序取 top-k
        filtered.sort(key=lambda x: x[1], reverse=True)
        return filtered[:k]

    @property
    def doc_count(self) -> int:
        return len(self._docs)
