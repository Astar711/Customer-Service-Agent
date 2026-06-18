"""向量存储服务：将知识库文档分块、嵌入并存入 Chroma 向量数据库"""
import os
import re
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from datetime import datetime
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from utils.config_handler import chroma_config

from model.factory import embed_model
from utils.file_handler import pdf_loader, txt_loader, listdir_with_allowed_type, get_file_md5_hex
from utils.logger_handler import logger
from utils.path_tool import get_abs_path


class VectorStoreService:
    """向量存储服务：负责知识库文档的分块、嵌入和 Chroma 入库。

    分块策略：
      - Markdown 文件按 # / ## / ### 标题层级切分，无大小限制，无重叠。
      - TXT / PDF 文件使用 RecursiveCharacterTextSplitter 按配置的 chunk_size 切分。
      - 每个块携带 metadata：file_name、h1/h2/h3、language、image_tags、chunk_id。
      - 入库时为每个块添加"资料来源"前缀，增强检索语义信号。
    """

    def __init__(self):
        """初始化向量存储服务。

        加载 Chroma 向量库、通用文本切割器（用于 TXT/PDF）、
        Markdown 标题切割器（用于 .md 文件）以及图片标签正则。
        """
        # ── Chroma 向量库 ──
        self.vector_store = Chroma(
            collection_name=chroma_config["collection_name"],
            embedding_function=embed_model,
            persist_directory=get_abs_path(chroma_config["persist_directory"]),
        )
        # ── 通用文本切割器（TXT/PDF）──
        self.spliter = RecursiveCharacterTextSplitter(
            chunk_size=chroma_config["chunk_size"],
            chunk_overlap=chroma_config["chunk_overlap"],
            separators=chroma_config["separators"],
            length_function=len
        )
        # ── Markdown 标题切割器（仅按 h1/h2/h3 切分）──
        self.markdown_header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[
                ("#", "h1"),
                ("##", "h2"),
                ("###", "h3"),
            ],
            strip_headers=False,  # 保留标题文本，用于检索增强
        )
        # ── 图片标签正则 ──
        self.pic_pattern = re.compile(r"<PIC:([^>]+)>")

    # ───────────────────── 公开方法 ─────────────────────

    def get_retriever(self):
        """获取 Chroma 检索器"""
        return self.vector_store.as_retriever(search_kwargs={"k": chroma_config["k"]})

    def chunk_markdown_file(self, file_path: str) -> list[Document]:
        """对外暴露的分块接口：对单个 Markdown 文件按标题切分并附加元数据。

        Args:
            file_path: Markdown 文件路径（必须是 .md）

        Returns:
            Document 列表，每个 Document 携带完整的 chunk metadata。
        """
        if not file_path.lower().endswith(".md"):
            raise ValueError("Only .md files are supported")
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        return self._chunk_markdown_with_metadata(file_path)

    def prepare_documents_for_chroma(self, docs: list[Document]) -> list[Document]:
        """入库前预处理：为每个块的 page_content 添加"资料来源"前缀，清洗 metadata。

        前缀格式：
          有标题: 【资料来源：《文件名》> h1 > h2 > h3】\n\n{原文}
          无标题: 【资料来源：《文件名》】\n\n{原文}

        前缀帮助 embedding 模型在检索阶段感知文档来源和章节路径。
        metadata 中不合 Chroma 规范的字段（None/空列表等）会被移除。
        """
        prepared_docs: list[Document] = []
        for doc in docs:
            prefix = self._build_embedding_prefix(dict(doc.metadata or {}))
            prepared_docs.append(
                Document(
                    page_content=f"{prefix}{doc.page_content}" if prefix else doc.page_content,
                    metadata=self._sanitize_metadata_for_chroma(dict(doc.metadata or {})),
                )
            )
        return prepared_docs

    def add_documents_to_store(self, docs: list[Document], collection_name: str | None = None) -> None:
        """将文档列表存入 Chroma 向量库。

        Args:
            docs: 待入库的 Document 列表。
            collection_name: 指定 collection 名称（可选）。
                             若为 None 则存入默认 collection；
                             若指定则创建/使用独立 collection，名称会被净化以符合 Chroma 约束。
        """
        prepared_docs = self.prepare_documents_for_chroma(docs)

        # 存入默认 collection
        if collection_name is None:
            self.vector_store.add_documents(prepared_docs)
            return

        # ── 净化 collection_name 以符合 Chroma 命名约束 ──
        # 约束：仅 [A-Za-z0-9._-]，首尾为字母数字，长度 3~512
        safe = re.sub(r'[^A-Za-z0-9._-]', '_', collection_name)
        if not re.match(r'^[A-Za-z0-9]', safe):
            safe = 'a' + safe
        if not re.match(r'.*[A-Za-z0-9]$', safe):
            safe = safe + 'a'
        if len(safe) < 3:
            safe = safe.ljust(3, 'a')
        if len(safe) > 512:
            safe = safe[:512]
            if not re.match(r'^[A-Za-z0-9]', safe):
                safe = 'a' + safe[1:]
            if not re.match(r'.*[A-Za-z0-9]$', safe):
                safe = safe[:-1] + 'a'

        safe_name = safe
        temp_chroma = Chroma(
            collection_name=safe_name,
            embedding_function=embed_model,
            persist_directory=get_abs_path(chroma_config["persist_directory"]),
        )
        temp_chroma.add_documents(prepared_docs)

    def load_document(self):
        """主入口：遍历 data/ 目录，将全部知识库文件分块并存入向量库。

        流程：
          1. 列出 data/ 下允许的文件类型（md/txt/pdf）。
          2. 对每个文件计算 MD5，跳过已处理过的（去重）。
          3. 根据文件类型选择分块策略：
             - .md → 按 h1/h2/h3 标题切分（不限制块大小）
             - .txt/.pdf → 使用 RecursiveCharacterTextSplitter 切分
          4. 调用 add_documents_to_store 存入 Chroma。
          5. 记录 MD5 到本地文件，下次运行自动跳过。
        """
        # ── 内嵌函数：检查 MD5 是否已处理 ──
        def check_md5_hex(md5_for_check: str):
            """读取 MD5 记录文件，判断该文件是否已入库过"""
            if not os.path.exists(get_abs_path(chroma_config["md5_hex_store"])):
                open(get_abs_path(chroma_config["md5_hex_store"]), "w", encoding="utf-8").close()
                return False

            with open(get_abs_path(chroma_config["md5_hex_store"]), "r", encoding="utf-8") as f:
                for line in f.readlines():
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split("\t")
                    if parts[0] == md5_for_check:
                        return True  # 已处理过
                return False

        # ── 内嵌函数：保存 MD5 记录 ──
        def save_md5_hex(md5_for_check: str):
            """将 MD5 写入记录文件，格式：MD5\t时间\t文件名"""
            entry = f"{md5_for_check}\t{datetime.utcnow().isoformat()}\t{os.path.basename(path)}\n"
            with open(get_abs_path(chroma_config["md5_hex_store"]), "a", encoding="utf-8") as f:
                f.write(entry)

        # ── 内嵌函数：按文件类型分派加载器 ──
        def get_file_documents(read_path: str):
            """根据文件扩展名返回 Document 列表"""
            if read_path.endswith(".md"):
                return self._chunk_markdown_with_metadata(read_path)
            if read_path.endswith(".txt"):
                return txt_loader(read_path)
            if read_path.endswith(".pdf"):
                return pdf_loader(read_path)
            return []

        # ── 收集 data/ 下所有合规文件 ──
        allow_files_path: list[str] = listdir_with_allowed_type(
            get_abs_path(chroma_config["data_path"]),
            tuple(chroma_config["allow_knowledge_file_type"]),
        )

        for path in allow_files_path:
            # MD5 去重
            md5_hex = get_file_md5_hex(path)
            if check_md5_hex(md5_hex):
                logger.info(f"[加载知识库]{path}内容已经存在知识库中")
                continue

            try:
                documents: list[Document] = get_file_documents(path)
                if not documents:
                    logger.warning(f"[加载知识库]{path}内没有有效内容")
                    continue

                # Markdown 文件已自带 metadata，无需二次处理
                if path.endswith(".md"):
                    split_document = documents
                else:
                    # TXT/PDF：补充 file_name 和 language 元数据后递归切割
                    file_name = Path(path).stem
                    language = self._detect_language(file_name)
                    for d in documents:
                        meta = dict(d.metadata or {})
                        meta.setdefault("file_name", file_name)
                        meta.setdefault("language", language)
                        d.metadata = meta
                    split_document = self.spliter.split_documents(documents)

                if not split_document:
                    logger.warning(f"[加载知识库]{path}分片后没有有效文本内容")
                    continue

                # 入库（metadata 会在 prepare_documents_for_chroma 中自动清洗）
                self.add_documents_to_store(split_document)

                # 记录 MD5，避免下次重复处理
                save_md5_hex(md5_hex)

                logger.info(f"[加载知识库]{path}内容加载成功")

            except Exception as e:
                logger.error(f"[加载知识库]{path}加载失败{str(e)}", exc_info=True)

    # ───────────────────── 内部方法 ─────────────────────

    def _extract_pic_tags(self, text: str) -> list[str]:
        """从文本中提取所有 <PIC:ImageID> 标签 ID，去重返回"""
        tags: list[str] = []
        for match in self.pic_pattern.findall(text):
            normalized = match.strip()
            if normalized and normalized not in tags:
                tags.append(normalized)
        return tags

    def _detect_language(self, file_name: str) -> str:
        """根据文件名检测语言：含有中文 → Chinese，否则 English"""
        if re.search(r"[一-鿿]", file_name):
            return "Chinese"
        return "English"

    def _sanitize_metadata_for_chroma(self, metadata: dict) -> dict:
        """清洗 metadata 以兼容 Chroma 要求。

        Chroma metadata 必须为标量或非空标量列表：
          - None 值 → 移除
          - 空列表 → 移除
          - 复合类型 → 转为字符串
        """
        sanitized: dict = {}
        for key, value in (metadata or {}).items():
            if value is None:
                continue

            if isinstance(value, list):
                if not value:
                    continue  # Chroma 拒绝空列表
                normalized_list: list[str | int | float | bool] = []
                for item in value:
                    if isinstance(item, (str, int, float, bool)):
                        normalized_list.append(item)
                    else:
                        normalized_list.append(str(item))
                if normalized_list:
                    sanitized[key] = normalized_list
                continue

            if isinstance(value, (str, int, float, bool)):
                sanitized[key] = value
                continue

            sanitized[key] = str(value)

        return sanitized

    def _build_embedding_prefix(self, metadata: dict) -> str:
        """构建"资料来源"前缀，注入到块内容开头，增强检索语义信号。

        根据 h1/h2/h3 的可用性动态拼接面包屑路径：
          h1+h2+h3 → 【资料来源：《文件》> h1 > h2 > h3】
          h1+h2    → 【资料来源：《文件》> h1 > h2】
          h1       → 【资料来源：《文件》> h1】
          无       → 【资料来源：《文件》】
        """
        file_name = (metadata or {}).get("file_name", "")
        h1 = str((metadata or {}).get("h1", "")).strip()
        h2 = str((metadata or {}).get("h2", "")).strip()
        h3 = str((metadata or {}).get("h3", "")).strip()

        crumbs = [h for h in [h1, h2, h3] if h]
        if crumbs:
            path = " > ".join(crumbs)
            return f"【资料来源：《{file_name}》> {path}】\n\n"
        else:
            return f"【资料来源：《{file_name}》】\n\n"

    def _chunk_markdown_with_metadata(self, file_path: str) -> list[Document]:
        """Markdown 文件分块核心逻辑。

        流程：
          1. 用 MarkdownHeaderTextSplitter 按 #/##/### 切分。
          2. 每个块提取 image_tags、h1/h2/h3、language 元数据。
          3. 分配 chunk_id（格式：{file_name}_{index:05d}），便于后续上下文补全时定位。
        """
        with open(file_path, "r", encoding="utf-8") as file:
            markdown_text = file.read()

        # 按标题切分
        header_docs = self.markdown_header_splitter.split_text(markdown_text)
        file_name = Path(file_path).stem
        language = self._detect_language(file_name)
        final_docs: list[Document] = []

        # 为每个标题段创建 Document（携带元数据）
        for header_doc in header_docs:
            content = header_doc.page_content.strip()
            if not content:
                continue

            image_tags = self._extract_pic_tags(content)

            h1 = str(header_doc.metadata.get("h1", "")).strip()
            h2 = str(header_doc.metadata.get("h2", "")).strip()
            h3 = str(header_doc.metadata.get("h3", "")).strip()

            final_docs.append(
                Document(
                    page_content=content,
                    metadata={
                        "file_name": file_name,
                        "image_tags": image_tags,
                        "language": language,
                        "h1": h1,
                        "h2": h2,
                        "h3": h3,
                    },
                )
            )

        # 分配 chunk_id 并规范化 image_tags 格式
        for index, doc in enumerate(final_docs, start=1):
            meta = dict(doc.metadata or {})
            if isinstance(meta.get("image_tags"), str):
                meta["image_tags"] = [t for t in meta.get("image_tags").split(",") if t]
            elif meta.get("image_tags") is None:
                meta["image_tags"] = []

            meta["chunk_id"] = f"{file_name}_{index:05d}"
            doc.metadata = meta

        return final_docs


if __name__ == "__main__":
    vs = VectorStoreService()

    vs.load_document()

    retriever = vs.get_retriever()

    res = retriever.invoke("迷路")

    for r in res:
        print(r.page_content)
        print("="*20)
