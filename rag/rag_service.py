"""
总结服务类：用户提问，搜索参考资料，将提问和参考资料提交给模型，让模型总结回复

检索策略：向量 + BM25 双路检索 → RRF 融合 → Reranker 重排序 → 取 top-3 作为最终知识库
"""
import json
import os
import re
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

from model.factory import chat_model
from rag.vector_store import VectorStoreService
from rag.bm25_retriever import BM25Retriever
from utils.prompt_loader import load_rag_prompts, load_rag_en_prompts, load_rag_fallback_prompts
from utils.config_handler import chroma_config
from utils.question_router import detect_language
from utils.logger_handler import logger

# 检索策略常量
VECTOR_RETRIEVAL_TOP_K = 50   # 单路检索候选数量
BM25_RETRIEVAL_TOP_K = 50     # BM25 检索候选数量
RERANKER_TOP_K = 3             # 重排序后保留数量
RRF_K = 60                     # RRF 平滑常数

# Hugging Face 镜像（国内网络加速），可通过环境变量 HF_ENDPOINT 覆盖
_HF_MIRROR = "https://hf-mirror.com"

# Reranker 模型名称或本地路径（可通过环境变量 RERANKER_MODEL_PATH 覆盖）
_RERANKER_MODEL_NAME = os.path.join(os.path.dirname(os.path.dirname(__file__)), "bge-reanker-v2-m3")


def print_prompt(prompt):
    return prompt


class RagSummarizeService(object):
    _INLINE_PIC_PATTERN = re.compile(r"<PIC:([^>]+)>")
    _INLINE_LIST_PATTERN = re.compile(r"(?:^|\s)-?\s*\[(.*?)\]\s*$")
    _MARKDOWN_HEADER_PATTERN = re.compile(r"^\s*#{1,6}\s+")
    _MARKDOWN_H13_PATTERN = re.compile(r"^\s*#{1,3}\s+")
    _MARKDOWN_H46_PATTERN = re.compile(r"^\s*(#{4,6}\s+)(.*)")
    _MARKDOWN_QUOTE_PATTERN = re.compile(r"^\s*>+\s*")
    def __init__(self):
        self.vector_store = VectorStoreService()
        self.retriever = self.vector_store.get_retriever()
        # 加载中文和英文 prompt
        self.prompt_text_zh = load_rag_prompts()
        self.prompt_text_en = load_rag_en_prompts()
        self.prompt_template_zh = PromptTemplate.from_template(self.prompt_text_zh)
        self.prompt_template_en = PromptTemplate.from_template(self.prompt_text_en)
        self.model = chat_model
        self.relevance_threshold = float(chroma_config.get("relevance_threshold", 0.3))
        self.fallback_prompt = PromptTemplate.from_template(load_rag_fallback_prompts())
        self.fallback_chain = self.fallback_prompt | self.model | StrOutputParser()
        self.last_prompt: str | None = None  # 用于记录最后一次输入给大模型的提示词

        # 初始化 FlagEmbedding Reranker
        # 支持三种方式加载模型：
        #   1. 环境变量 RERANKER_MODEL_PATH → 本地路径
        #   2. 环境变量 HF_ENDPOINT       → 自定义 HF 端点（含镜像）
        #   3. 默认 HF 镜像               → hf-mirror.com 加速下载
        self.reranker = self._init_reranker()

        # 初始化 BM25 关键词检索器（从 Chroma 全量加载，一次性建索引）
        self.bm25_retriever = BM25Retriever(self.vector_store)

    def _init_reranker(self):
        """初始化 Reranker，使用 transformers 直接加载模型"""
        model_name_or_path = os.environ.get("RERANKER_MODEL_PATH", _RERANKER_MODEL_NAME)

        if os.path.isdir(model_name_or_path):
            logger.info(f"[Reranker] 从本地路径加载模型: {model_name_or_path}")
        else:
            if "HF_ENDPOINT" not in os.environ:
                os.environ["HF_ENDPOINT"] = _HF_MIRROR
                logger.info(f"[Reranker] 已设置 HF_ENDPOINT={_HF_MIRROR}")
            logger.info(f"[Reranker] 正在加载模型: {model_name_or_path}")

        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
            model = AutoModelForSequenceClassification.from_pretrained(model_name_or_path)
            model.eval()
            if torch.cuda.is_available():
                model = model.to("cuda")
                logger.info("[Reranker] 模型已加载到 GPU")
            else:
                logger.info("[Reranker] 模型已加载到 CPU")
            logger.info("[Reranker] 模型加载成功")
            return {"model": model, "tokenizer": tokenizer}
        except Exception as e:
            logger.warning(f"[Reranker] 模型加载失败: {e}，Reranker 将不可用")
            return None

    def _get_chain(self, language: str):
        """根据语言获取对应的处理链"""
        if language == "English":
            prompt_template = self.prompt_template_en
        else:
            prompt_template = self.prompt_template_zh
        return prompt_template | print_prompt | self.model | StrOutputParser()

    def _detect_language(self, text: str) -> str:
        """检测语言 - 调用管道组件"""
        return detect_language(text)

    def _default_insufficient(self, language: str) -> str:
        if language == "English":
            return (
                "The manual does not cover this part in detail. "
                "You may: \n"
                "- Check the model number on the product label or packaging\n"
                "- Share the model number so I can look up the exact manual\n"
                "- Contact the brand support for guidance"
            )
        return (
            "资料中没有提到这部分的具体细节。建议您：\n"
            "- 查看机身或包装上的型号\n"
            "- 提供型号后我可以帮您查更准确的说明书\n"
            "- 或联系品牌售后获取指引"
        )

    def _strip_embedding_prefix(self, text: str) -> str:
        lines = [line for line in text.splitlines() if line.strip()]
        while lines and (lines[0].startswith("标题路径：") or lines[0].startswith("文件名：")):
            lines.pop(0)
        return "\n".join(lines).strip()

    def retrieve_docs(self, query: str, language: str | None = None) -> list[Document]:
        if language:
            return self.vector_store.vector_store.similarity_search(
                query,
                k=chroma_config["k"],
                filter={"language": language},
            )
        return self.retriever.invoke(query)

    def _rerank_docs(self, query: str, docs: list[Document],
                     original_scores: list[float] | None = None) -> list[tuple[Document, float]]:
        """
        使用 Reranker 对文档重排序

        Args:
            query: 查询文本
            docs: 待重排序的文档列表
            original_scores: 向量检索的原始分数（reranker 不可用时的降级方案）

        Returns:
            按 reranker 分数降序排列的 (文档, 分数) 列表
        """
        if len(docs) <= 1:
            return [(doc, 1.0) for doc in docs]

        if self.reranker is None:
            logger.warning("[Reranker] Reranker 不可用，降级使用向量检索分数")
            if original_scores and len(original_scores) == len(docs):
                ranked = sorted(zip(docs, original_scores), key=lambda x: x[1], reverse=True)
            else:
                ranked = [(doc, 0.0) for doc in docs]
            return ranked

        model = self.reranker["model"]
        tokenizer = self.reranker["tokenizer"]

        pairs = [[query, doc.page_content] for doc in docs]
        with torch.no_grad():
            inputs = tokenizer(pairs, padding=True, truncation=True, return_tensors="pt", max_length=512)
            if torch.cuda.is_available() and next(model.parameters()).is_cuda:
                inputs = {k: v.to("cuda") for k, v in inputs.items()}
            scores = model(**inputs, return_dict=True).logits.view(-1).float()
            scores = torch.sigmoid(scores).cpu().numpy().tolist()

        if not isinstance(scores, list):
            scores = [scores]

        ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
        return ranked

    def _build_chroma_filter(self, language: str, file_filter: list[str] | None = None) -> dict:
        """构建 Chroma 检索过滤条件

        Args:
            language: 语言过滤（"Chinese" 或 "English"）
            file_filter: 产品路由匹配到的文件名列表，为空或None则不限制

        Returns:
            Chroma filter dict
        """
        if file_filter:
            conditions: list[dict] = [{"file_name": {"$in": file_filter}}]
            # 仅当 file_filter 中有与查询语言一致的手册时，才加语言过滤
            # 避免跨语言路由时（如中文"耳机"→英文 Wireless Earphones）被误杀
            has_matching_lang = any(
                ("Chinese" if any('一' <= c <= '鿿' for c in fn) else "English") == language
                for fn in file_filter
            )
            if has_matching_lang:
                conditions.append({"language": language})
            return {"$and": conditions} if len(conditions) > 1 else conditions[0]
        else:
            return {"language": language}

    @staticmethod
    def _rrf_fuse(
        vec_results: list[tuple[Document, float]],
        bm25_results: list[tuple[Document, float]],
        k: int = RRF_K,
    ) -> list[tuple[Document, float]]:
        """
        RRF (Reciprocal Rank Fusion) — 合并向量检索和 BM25 检索结果

        公式: RRF_score(d) = Σ 1 / (k + rank_in_list)

        两份榜单都认可的词排名上升，单榜独有的词排名被自然压低。

        Args:
            vec_results: 向量检索结果 [(doc, score), ...]
            bm25_results: BM25 检索结果 [(doc, score), ...]
            k: RRF 平滑常数（默认 60）

        Returns:
            合并去重后的 (doc, rrf_score) 列表，按分数降序
        """
        # 用 doc.page_content 的 hash 做去重键（同一 chunk 可能出现在两个榜单中）
        rrf_scores: dict[int, tuple[Document, float]] = {}

        for rank, (doc, _score) in enumerate(vec_results):
            key = hash(doc.page_content)
            rrf_scores[key] = (doc, rrf_scores.get(key, (doc, 0.0))[1] + 1.0 / (k + rank + 1))

        for rank, (doc, _score) in enumerate(bm25_results):
            key = hash(doc.page_content)
            rrf_scores[key] = (doc, rrf_scores.get(key, (doc, 0.0))[1] + 1.0 / (k + rank + 1))

        # 按 RRF 分数降序排列
        merged = sorted(rrf_scores.values(), key=lambda x: x[1], reverse=True)
        return merged

    def retrieve_docs_with_scores(self, query: str, k: int | None = None, language: str | None = None,
                                   file_filter: list[str] | None = None) -> list[tuple[Document, float]]:
        """
        双路检索：向量 + BM25 → RRF 融合 → Reranker 重排序 → 返回 top-k

        Args:
            query: 查询文本
            k: 最终返回的文档条数（默认 RERANKER_TOP_K=3）
            language: 语言（可选），如果为 None 则自动检测
            file_filter: 产品路由匹配到的文件名列表，缩小检索范围（可选）

        Returns:
            文档列表及相关度分数（按 reranker 分数降序）
        """
        if language is None:
            language = self._detect_language(query)

        final_k = k if k is not None else RERANKER_TOP_K
        chroma_filter = self._build_chroma_filter(language, file_filter)

        # ═══ 第一步：双路并行检索 ═══
        # 向量检索 top-50
        try:
            vec_candidates = self.vector_store.vector_store.similarity_search_with_relevance_scores(
                query,
                k=VECTOR_RETRIEVAL_TOP_K,
                filter=chroma_filter,
            )
            vec_candidates = [(doc, score) for doc, score in vec_candidates if score >= self.relevance_threshold]
        except Exception:
            docs = self.retrieve_docs(query, language=language)
            vec_candidates = [(doc, 0.0) for doc in docs]
        # BM25 检索 top-50
        bm25_candidates = self.bm25_retriever.search(
            query, k=BM25_RETRIEVAL_TOP_K, language=language, file_filter=file_filter,
        )
        if not vec_candidates and not bm25_candidates:
            return []
        # ═══ 第二步：RRF 融合 ═══
        merged = self._rrf_fuse(vec_candidates, bm25_candidates)

        if not merged:
            return []
        # ═══ 第三步：Reranker 精排 ═══
        docs = [doc for doc, _score in merged]
        original_scores = [score for _doc, score in merged]
        ranked = self._rerank_docs(query, docs, original_scores=original_scores)
        # ═══ 第四步：取 top-k ═══
        result = ranked[:final_k]

        # 打印 top-k reranker 评分
        logger.info(f"[Reranker] top-{len(result)} 评分 (query: {query[:60]}...):")
        for i, (doc, score) in enumerate(result, 1):
            cid = doc.metadata.get("chunk_id", "?")
            preview = doc.page_content[:80].replace("\n", " ")
            logger.info(f"  #{i} score={score:.4f} chunk={cid} | {preview}...")

        return result

    def _parse_tail_image_list(self, text: str) -> tuple[str, list[str]]:
        lines = [line for line in text.strip().splitlines() if line.strip()]
        if not lines:
            return "", []

        has_pic_placeholder = "<PIC>" in text
        last_line = lines[-1].strip()

        # 如果没有 <PIC> 占位符，清理所有图片列表格式
        if not has_pic_placeholder:
            # 移除末尾的图片列表格式
            if last_line.endswith("]"):
                bracket_start = last_line.find("[")
                if bracket_start != -1:
                    # 清理末尾的图片列表部分
                    body_part = last_line[:bracket_start].rstrip(',').rstrip('.').strip()
                    if body_part:
                        lines[-1] = body_part
                    else:
                        lines = lines[:-1]
            return "\n".join(lines).strip(), []

        # 处理图片列表格式
        # 查找最后一个列表的开始位置（处理可能的重复列表）
        if last_line.endswith("]"):
            # 找到最后一个 [ 的位置
            bracket_start = last_line.rfind("[")
            if bracket_start != -1:
                list_str = last_line[bracket_start:]
                try:
                    parsed = json.loads(list_str)
                    if isinstance(parsed, list) and all(isinstance(x, str) for x in parsed):
                        # 获取body部分（清理所有图片列表）
                        if bracket_start == 0:
                            # 列表单独一行
                            body = "\n".join(lines[:-1]).strip()
                        else:
                            # 列表在同一行，清理所有图片列表部分
                            body_part = last_line[:bracket_start].rstrip(',').rstrip('.').strip()
                            # 清理文本形式的图片列表（逗号分隔）
                            body_part = re.sub(r'(?:^|,)\s*(Manual\d+_\d+|oven_\d+)(?:,\s*(Manual\d+_\d+|oven_\d+))*\s*,?\s*$', '', body_part).strip()
                            # 继续清理可能存在的其他图片列表
                            while body_part.rstrip().endswith("]"):
                                inner_bracket = body_part.rfind("[")
                                if inner_bracket != -1:
                                    body_part = body_part[:inner_bracket].rstrip(',').rstrip('.').strip()
                                else:
                                    break
                            lines[-1] = body_part
                            body = "\n".join(lines).strip()
                        # 过滤掉空字符串的图片标签
                        parsed = [tag for tag in parsed if tag and tag.strip()]
                        # 清理body中可能存在的"图片ID列表:"等文本
                        body = body.replace("图片ID列表:", "").replace("Image ID List:", "").strip()
                        
                        # 清理文本形式的图片列表（逗号或空格分隔的图片ID）
                        # 移除行末尾的图片ID列表（可能末尾有逗号）
                        body = re.sub(r',?\s*(Manual\d+_\d+|oven_\d+)(?:,\s*(Manual\d+_\d+|oven_\d+))*\s*,?\s*$', '', body).strip()
                        # 清理多余的逗号和空格
                        body = re.sub(r',\s*,', ',', body).strip(',').strip()
                        # 清理行末尾的多余逗号（在 [ 之前的逗号）
                        body = re.sub(r',\s*\[', ' [', body)
                        
                        return body, parsed
                except Exception:
                    pass

        return "\n".join(lines).strip(), []

    def _normalize_inline_pics(self, text: str) -> tuple[str, list[str]]:
        tags = [match.strip() for match in self._INLINE_PIC_PATTERN.findall(text)]
        body = self._INLINE_PIC_PATTERN.sub("<PIC>", text).strip()
        return body, tags

    def _extract_inline_list(self, text: str) -> tuple[str, list[str]]:
        lines = text.splitlines()
        extracted: list[str] = []
        kept_lines: list[str] = []

        for line in lines:
            match = self._INLINE_LIST_PATTERN.match(line.strip())
            if not match:
                kept_lines.append(line)
                continue
            content = match.group(1)
            if not content:
                continue
            parts = [p.strip() for p in content.split(",") if p.strip()]
            for part in parts:
                cleaned = part.strip().strip("\"")
                if cleaned:
                    extracted.append(cleaned)

        return "\n".join(kept_lines).strip(), extracted

    def _clean_markdown_format(self, text: str) -> str:
        """清理 Markdown 格式，去除标题、引用块和分隔线"""
        lines = text.splitlines()
        cleaned_lines: list[str] = []

        for line in lines:
            stripped = line.strip()

            # H1-H3 标题行：整行移除（标题内容已在知识块开头呈现）
            if self._MARKDOWN_H13_PATTERN.match(stripped):
                continue

            # H4-H6 标题行：只移除 # 符号，保留标题正文为普通文本
            h46_match = self._MARKDOWN_H46_PATTERN.match(stripped)
            if h46_match:
                title_text = h46_match.group(2)
                if title_text:
                    # 保留原始缩进
                    indent = line[:len(line) - len(line.lstrip())]
                    cleaned_lines.append(indent + title_text)
                continue

            # 跳过引用块行（> 开头）
            if self._MARKDOWN_QUOTE_PATTERN.match(stripped):
                continue

            # 跳过水平分隔线（--- 或 ***）
            if stripped in ("---", "***", "___"):
                continue

            cleaned_lines.append(line)

        return "\n".join(cleaned_lines).strip()

    def _clean_markdown_format_for_context(self, text: str) -> str:
        """清理参考资料中的 Markdown 格式（去除标题行和 **加粗** 标记）"""
        # 去除配对 **加粗** 标记（如 **Note:** → Note:），不动单 *
        text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)

        lines = text.splitlines()
        cleaned_lines: list[str] = []

        for line in lines:
            stripped = line.strip()

            # 只移除 Markdown 标题行（### 开头），保留其他内容
            if self._MARKDOWN_HEADER_PATTERN.match(stripped):
                continue

            cleaned_lines.append(line)

        return "\n".join(cleaned_lines).strip()


    def _fallback_from_context(self, docs: list[Document], query: str, language: str) -> str:
        if not docs:
            return self._default_insufficient(language)

        context = "\n".join(
            [self._strip_embedding_prefix(doc.page_content) for doc in docs if doc.page_content]
        ).strip()
        if not context:
            return self._default_insufficient(language)

        # 提取真实的图片ID
        real_image_tags: list[str] = []
        for doc in docs:
            image_tags = doc.metadata.get("image_tags", [])
            if isinstance(image_tags, list):
                real_image_tags.extend(image_tags)
            elif isinstance(image_tags, str):
                real_image_tags.extend([t.strip() for t in image_tags.split(",") if t.strip()])

        raw_answer = self.fallback_chain.invoke({"context": context, "query": query, "language": language})
        normalized = self._normalize_pic_output(str(raw_answer), real_image_tags)
        return normalized or self._default_insufficient(language)

    def _normalize_pic_output(self, answer: str, real_image_tags: list[str] = None) -> str:
        # 确保 real_image_tags 不为 None
        real_image_tags = real_image_tags or []
        # 过滤真实图片标签中的空字符串
        real_image_tags = [tag for tag in real_image_tags if tag and tag.strip()]

        # 1. 先清理 Markdown 格式（去除标题、引用块、分隔线）
        cleaned_answer = self._clean_markdown_format(answer)

        # 2. 处理内联 <PIC:xxx> 标签（转换为 <PIC>）
        body, inline_tags = self._normalize_inline_pics(cleaned_answer)

        # 3. 解析模型输出的尾部图片列表（如果有）- 这一步总是执行，确保清理重复列表
        body, model_tags = self._parse_tail_image_list(body)

        # 4. 检查是否有 <PIC> 占位符
        pic_count = body.count("<PIC>")

        # 如果没有 <PIC> 占位符，直接返回清理后的回答
        if pic_count == 0:
            # 清理末尾可能残留的逗号和空格
            result = body.rstrip(',').rstrip('.').strip()
            
            # 清理可能存在的图片ID列表标签（当没有图片时）
            result = result.replace("图片ID列表：", "").replace("图片ID列表:", "").strip()
            result = result.replace("Image ID List：", "").replace("Image ID List:", "").strip()
            
            return result

        # 5. 关键验证：如果知识库中没有真实图片，移除所有<PIC>占位符并返回
        if not real_image_tags:
            result = body.replace("<PIC>", "").rstrip(',').rstrip('.').strip()
            
            # 清理可能存在的图片ID列表标签（当没有图片时）
            result = result.replace("图片ID列表：", "").replace("图片ID列表:", "").strip()
            result = result.replace("Image ID List：", "").replace("Image ID List:", "").strip()
            
            return result

        # 6. 收集图片ID：优先使用内联 <PIC:xxx> 提取的标签（直接来自参考资料，最可靠）
        # 其次使用模型尾部数组中的标签，最后使用元数据
        tags = []
        if inline_tags:
            tags = [tag for tag in inline_tags if tag in real_image_tags]

        if not tags and model_tags:
            tags = [tag for tag in model_tags if tag in real_image_tags]

        # 如果还没有，直接使用元数据中的真实图片
        if not tags:
            tags = real_image_tags[:pic_count]

        # 7. 过滤空字符串
        tags = [tag for tag in (tags or []) if tag and tag.strip()]

        # 8. 如果没有有效标签，移除 <PIC> 占位符
        if not tags:
            return body.replace("<PIC>", "").rstrip(',').rstrip('.').strip()

        # 9. 确保标签数量与 <PIC> 数量一致
        # 如果标签数量少于 <PIC> 数量，移除多余的 <PIC> 占位符
        # 如果标签数量多于 <PIC> 数量，截取标签
        tag_count = len(tags)
        if tag_count < pic_count:
            # 需要移除多余的 <PIC> 占位符
            # 从后往前移除多余的 <PIC>
            parts = body.split("<PIC>")
            if len(parts) > tag_count:
                body = "<PIC>".join(parts[:tag_count + 1])
        elif tag_count > pic_count:
            tags = tags[:pic_count]

        # 10. 生成最终输出
        # 确保body末尾没有多余的逗号和句号
        body = body.rstrip(',').rstrip('.').strip()
        # 清理body中可能残留的文本形式图片列表
        body = re.sub(r',?\s*(Manual\d+_\d+|oven_\d+)(?:,\s*(Manual\d+_\d+|oven_\d+))*\s*,?\s*$', '', body).strip()
        body = body.rstrip(',').rstrip('.').strip()
        
        # 按照满分样例格式输出：回答内容, ["id1", "id2"]
        if tags:
            return f"{body}, {json.dumps(tags, ensure_ascii=False)}"
        return body

    # 上下文补全：top-N 每个文档前后各取多少块
    CONTEXT_EXPAND_BEFORE = 1
    CONTEXT_EXPAND_AFTER = 1

    def _enrich_context(self, docs: list[Document]) -> list[Document]:
        """
        上下文补全：为 top-3 每个文档补全其前后相邻 chunk，形成连续段落

        通过 metadata 中的 chunk_id（格式: file_name_00042）定位相邻块，
        从 Chroma 中批量查询并去重合并，最终按 (file_name, index) 排序。
        邻居块会在 metadata 中标记 _rank / _origin / _direction，供上层生成身份标签。

        Args:
            docs: Reranker 精排后的 top-N 文档（需已含 _rank / _origin 标记）

        Returns:
            扩展去重后的文档列表（含原始文档和相邻文档），按 chunk_id 顺序排列
        """
        if not docs:
            return []

        import re as _re
        _chunk_id_pattern = _re.compile(r"^(.+)_(\d{5})$")

        # 1. 解析每个 doc 的 chunk_id，计算邻居 ID 并记录其归属
        seen_ids: set[str] = set()
        neighbor_ids: set[str] = set()
        # neighbor_id → (rank, direction)
        neighbor_map: dict[str, tuple[int, str]] = {}

        for doc in docs:
            cid = doc.metadata.get("chunk_id", "")
            seen_ids.add(cid)
            match = _chunk_id_pattern.match(cid)
            if not match:
                continue
            file_name = match.group(1)
            idx = int(match.group(2))
            rank = doc.metadata.get("_rank", 0)
            for offset in range(-self.CONTEXT_EXPAND_BEFORE, self.CONTEXT_EXPAND_AFTER + 1):
                if offset == 0:
                    continue
                nid = f"{file_name}_{idx + offset:05d}"
                direction = "prev" if offset < 0 else "next"
                neighbor_map[nid] = (rank, direction)
                neighbor_ids.add(nid)

        # 排除已存在的 chunk_id
        neighbor_ids -= seen_ids
        if not neighbor_ids:
            return sorted(docs, key=lambda d: d.metadata.get("chunk_id", ""))

        # 2. 从 Chroma 批量查询相邻 chunk
        try:
            neighbor_results = self.vector_store.vector_store.get(
                where={"chunk_id": {"$in": list(neighbor_ids)}}
            )
        except Exception:
            logger.warning("[ContextEnrich] Chroma 批量查询失败，跳过上下文补全")
            return sorted(docs, key=lambda d: d.metadata.get("chunk_id", ""))

        neighbor_docs_data = neighbor_results.get("documents", [])
        neighbor_metas = neighbor_results.get("metadatas", [])

        # 3. 提取 top-3 文档的一级标题（只有 h1 不同才算跨章节）
        _allowed_h1: set[str] = {doc.metadata.get("h1", "") for doc in docs}
        _allowed_h1.discard("")

        # 4. 构建相邻 Document 对象（仅保留同章节的块，并标记身份）
        enriched: list[Document] = list(docs)
        skipped_cross_section = 0
        for doc_text, meta in zip(neighbor_docs_data, neighbor_metas):
            if not doc_text or not doc_text.strip():
                continue
            cid = meta.get("chunk_id", "")
            if cid in seen_ids:
                continue

            # 章节边界检查：一级标题不同才跳过，二级/三级不同则保留
            nh1 = meta.get("h1", "")
            if _allowed_h1 and nh1 and nh1 not in _allowed_h1:
                skipped_cross_section += 1
                continue

            seen_ids.add(cid)
            # 标记邻居身份：归属于哪个 top-N、方向
            rank, direction = neighbor_map.get(cid, (0, "next"))
            tagged_meta = dict(meta)
            tagged_meta["_rank"] = rank
            tagged_meta["_origin"] = "neighbor"
            tagged_meta["_direction"] = direction
            enriched.append(Document(page_content=doc_text, metadata=tagged_meta))

        if skipped_cross_section:
            logger.info(
                f"[ContextEnrich] 跨章节过滤: 跳过了 {skipped_cross_section} 个不属于同一章节的相邻块"
            )

        # 5. 按 chunk_id 排序（保证连续段落按原始顺序呈现）
        enriched.sort(key=lambda d: d.metadata.get("chunk_id", ""))

        logger.info(
            f"[ContextEnrich] top-{len(docs)} → 补全后 {len(enriched)} 块 "
            f"(新增 {len(enriched) - len(docs)} 块)"
        )
        return enriched

    def rag_summarize(self, query: str, context_docs: list[Document] = None, language: str = None) -> str:
         # 如果未传入语言，自动检测（保留兼容性）
         if language is None:
             language = self._detect_language(query)

         # 如果未传入文档，进行检索
         if context_docs is None:
             context_docs = [doc for doc, _score in self.retrieve_docs_with_scores(query, language=language)]

         if not context_docs:
             return self._default_insufficient(language)

         # ═══ 标记 top-N 排名（供 _enrich_context 和标签生成使用）═══
         for rank, doc in enumerate(context_docs, 1):
             doc.metadata["_rank"] = rank
             doc.metadata["_origin"] = "top"

         # ═══ 上下文补全：top-3 → 前后各 N 块 ═══
         context_docs = self._enrich_context(context_docs)

         # ═══ 组装带块框架的上下文 ═══
         context = ""
         # 从参考资料中提取真实的图片ID（来自元数据的image_tags）
         real_image_tags: list[str] = []

         for doc in context_docs:
             rank = doc.metadata.get("_rank", "?")
             origin = doc.metadata.get("_origin", "top")
             direction = doc.metadata.get("_direction", "")

             # 提取真实图片ID
             image_tags = doc.metadata.get("image_tags", [])
             if isinstance(image_tags, list):
                 real_image_tags.extend(image_tags)
             elif isinstance(image_tags, str):
                 real_image_tags.extend([t.strip() for t in image_tags.split(",") if t.strip()])

             # 清理内容
             cleaned_content = self._strip_embedding_prefix(doc.page_content)
             cleaned_content = self._clean_markdown_format_for_context(cleaned_content)

             # 跳过仅含标题没有实质内容的块
             if len(cleaned_content.strip()) < 20:
                 continue

             # 清理水平分隔线
             cleaned_content = cleaned_content.replace("---", "").replace("***", "").strip()

             # ── 块框架头部 ──
             if origin == "top":
                 label = f"【Top-{rank}】检索排名 {rank}"
             else:
                 arrow = "↑" if direction == "prev" else "↓"
                 label = f"【Top-{rank} {arrow}】上下文补全"
             context += f"─── {label} ───\n"

             # ── 块内容 ──
             context += f"{cleaned_content}\n"

             # ── 块框架尾部 ──
             context += "─── 块结束 ───\n\n"

         chain = self._get_chain(language)
         # 记录完整的提示词
         prompt_input = {"input": query, "context": context, "language": language}
         self.last_prompt = str(prompt_input)
         raw_answer = chain.invoke(prompt_input)
         normalized = self._normalize_pic_output(raw_answer, real_image_tags)

         if language == "English":
             insufficient_hit = "Insufficient information" in normalized or "does not cover" in normalized
         else:
             insufficient_hit = "资料不足" in normalized

         if insufficient_hit and context_docs:
             return self._fallback_from_context(context_docs, query, language)

         if normalized == self._default_insufficient(language) and context_docs:
             return self._fallback_from_context(context_docs, query, language)

         return normalized

if __name__ == '__main__':
    rag_service = RagSummarizeService()
    print(rag_service.rag_summarize("小户型适合哪种机器人"))
