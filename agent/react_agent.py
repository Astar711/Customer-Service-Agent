"""ReactAgent — 核心智能体，Pipeline 编排与问题路由

负责：
  1. Pipeline 执行（语言检测→归一化→分类→产品路由）
  2. 产品问题：RAG 检索 + LLM 总结（文本/多模态）
  3. 通识问题：客服 Agent 直接回答
  4. 会话管理（加载/保存历史）
"""
import re

from langchain.agents import create_agent
from langchain_core.messages import AIMessage

from agent.pipeline import (
    QuestionProcessingPipeline,
    LanguageDetector,
    QuestionNormalizer,
    ProductRouter,
)
from agent.pipeline.full_question_classifier import FullQuestionClassifier
from agent.tools.agent_tools import get_rag_instance
from agent.tools.middleware import log_before_model
from model.factory import chat_model
from utils.conversation_history import create_session_id, load_session_history, save_session_history
from utils.prompt_loader import load_other_prompts, load_rag_prompts, load_rag_en_prompts, load_system_prompts


class ReactAgent:
    _MARKDOWN_HEADER_PATTERN = re.compile(r"^\s*#{1,6}\s+")
    _MARKDOWN_QUOTE_PATTERN = re.compile(r"^\s*>+\s*")
    
    def __init__(self):
        self.last_session_id: str | None = None
        self.rag_service = get_rag_instance()
        self.last_prompt: str | None = None  # 用于记录最后一次输入给大模型的提示词

        # 加载产品问题提示词模板（供多模态模式使用）
        from langchain_core.prompts import PromptTemplate
        from pathlib import Path as _Path
        _prompt_dir = _Path(__file__).resolve().parents[1] / "prompts"
        self.prompt_template_zh = PromptTemplate.from_template(load_rag_prompts())
        self.prompt_template_en = PromptTemplate.from_template(load_rag_en_prompts())
        # 纯图片问题的轻量 prompt（无 RAG 上下文）
        self.vision_simple_zh = PromptTemplate.from_template(
            (_prompt_dir / "vision_simple.txt").read_text(encoding="utf-8"))
        self.vision_simple_en = PromptTemplate.from_template(
            (_prompt_dir / "vision_simple_en.txt").read_text(encoding="utf-8"))
        
        # 初始化问题处理管道
        # 顺序：语言判断 → 问题归一化 → 完整问题分类 → 产品路由
        self.pipeline = QuestionProcessingPipeline([
            LanguageDetector(),        # 1. 先判断语言（中文/英文）
            QuestionNormalizer(),      # 2. 问题归一化（引号处理、标点规范）
            FullQuestionClassifier(),  # 3. 对完整问题进行分类（产品/通识）
            ProductRouter(),           # 4. 产品路由：识别产品名 → 映射到知识库文件
        ])
        
        base_prompt = load_system_prompts()
        self.other_agent_cn = create_agent(
            model=chat_model,
            system_prompt=f"{base_prompt}\n\n{load_other_prompts('Chinese')}",
            tools=[],
            middleware=[log_before_model]
        )
        self.other_agent_en = create_agent(
            model=chat_model,
            system_prompt=f"{base_prompt}\n\n{load_other_prompts('English')}",
            tools=[],
            middleware=[log_before_model]
        )
    
    def _clean_markdown_format(self, text: str) -> str:
        """清理 Markdown 格式，去除标题、引用块和分隔线"""
        lines = text.splitlines()
        cleaned_lines: list[str] = []
        
        for line in lines:
            stripped = line.strip()
            
            # 跳过 Markdown 标题行（### 开头）
            if self._MARKDOWN_HEADER_PATTERN.match(stripped):
                continue
            
            # 跳过引用块行（> 开头）
            if self._MARKDOWN_QUOTE_PATTERN.match(stripped):
                continue
            
            # 跳过水平分隔线（--- 或 ***）
            if stripped in ("---", "***", "___"):
                continue
            
            cleaned_lines.append(line)
        
        return "\n".join(cleaned_lines).strip()

    def _answer_product_with_rag(self, query: str, language: str = "Chinese", file_filter: list[str] | None = None) -> str:
        """使用RAG回答产品问题（向量检索 top-50 → Reranker 重排序 → top-3）

        Args:
            query: 用户问题
            language: 问题语言
            file_filter: 产品路由匹配到的知识库文件名列表，用于缩小检索范围
        """
        docs_with_scores = self.rag_service.retrieve_docs_with_scores(query, language=language, file_filter=file_filter)
        if docs_with_scores:
            # 传递已检索的文档，避免重复检索
            docs = [doc for doc, _score in docs_with_scores]
            answer = self.rag_service.rag_summarize(query, context_docs=docs, language=language)
            # 获取RAG服务记录的提示词
            if hasattr(self.rag_service, 'last_prompt') and self.rag_service.last_prompt:
                self.last_prompt = self.rag_service.last_prompt
            return answer
        
        # 根据查询语言返回对应语言的回答
        if language == "English":
            return "The manual does not cover this part in detail. You may:\n- Check the model number on the product label or packaging\n- Share the model number so I can look up the exact manual\n- Contact the brand support for guidance"
        else:
            return "资料中没有提到这部分的具体细节。建议您：\n- 查看机身或包装上的型号\n- 提供型号后我可以帮您查更准确的说明书\n- 或联系品牌售后获取指引"

    def _answer_product_with_multimodal(self, query: str, images: list[str],
                                         language: str = "Chinese",
                                         file_filter: list[str] | None = None,
                                         question_type: str = "other") -> str:
        """使用 RAG 检索 + 多模态大模型回答（图片 + 文本 → 文本）。

        产品问题 → 与文本版完全相同的检索策略（向量+BM25→RRF→Reranker→补全）→ RAG prompt。
        通识问题 → 跳过 RAG，用轻量 vision_simple prompt。
        """
        from model.factory import call_multimodal

        context = ""
        real_tags: list[str] = []
        if question_type == "product":
            docs_with_scores = self.rag_service.retrieve_docs_with_scores(
                query, language=language, file_filter=file_filter,
            )
            if docs_with_scores:
                docs = [doc for doc, _score in docs_with_scores]
                # 标记排名（_enrich_context 需要这些标记）
                for rank, doc in enumerate(docs, 1):
                    doc.metadata["_rank"] = rank
                    doc.metadata["_origin"] = "top"
                docs = self.rag_service._enrich_context(docs)
                context, assembled_tags = self._build_context_for_multimodal(docs)
                if isinstance(assembled_tags, list):
                    real_tags = assembled_tags

        if question_type == "product" and context:
            if language == "English":
                prompt = self.prompt_template_en.format(input=query, context=context, language=language)
            else:
                prompt = self.prompt_template_zh.format(input=query, context=context, language=language)
        else:
            if language == "English":
                prompt = self.vision_simple_en.format(input=query)
            else:
                prompt = self.vision_simple_zh.format(input=query)

        answer = call_multimodal(prompt, images)

        self.last_prompt = str({"input": query, "context": context, "language": language,
                                "question_type": question_type, "file_filter": file_filter})
        answer = self.rag_service._normalize_pic_output(answer, real_tags)
        return answer

    def _build_context_for_multimodal(self, docs):
        """为多模态模式组装与文本版一致的上下文（块框架格式），同时提取 image_tags。"""
        context = ""
        real_tags: list[str] = []
        for doc in docs:
            rank = doc.metadata.get("_rank", "?")
            origin = doc.metadata.get("_origin", "top")
            direction = doc.metadata.get("_direction", "")
            if origin == "top":
                label = f"【Top-{rank}】检索排名 {rank}"
            else:
                arrow = "↑" if direction == "prev" else "↓"
                label = f"【Top-{rank} {arrow}】上下文补全"
            cleaned = self.rag_service._strip_embedding_prefix(doc.page_content)
            cleaned = self.rag_service._clean_markdown_format_for_context(cleaned)
            chunk_imgs = re.findall(r"<PIC:([^>]+)>", cleaned)
            if chunk_imgs:
                context += f"─── {label} · 图片清单：{', '.join(chunk_imgs)} ───\n"
            else:
                context += f"─── {label} · 图片清单：无 ───\n"
            context += f"{cleaned}\n─── 块结束 ───\n\n"
            tags = doc.metadata.get("image_tags", [])
            if isinstance(tags, list):
                real_tags.extend(tags)
        return context, real_tags

    def _run_agent(self, agent, query: str, history_messages: list[dict]):
        input_dict = {
            "messages": [
                *history_messages,
                {"role": "user", "content": query},
            ]
        }
        # 记录输入给大模型的提示词
        self.last_prompt = str(input_dict)
        # Use invoke to avoid stream tail-state overwrite that can cause truncated answers.
        result = agent.invoke(input_dict)
        messages = result.get("messages", [])
        for message in reversed(messages):
            if isinstance(message, AIMessage) and message.content:
                if isinstance(message.content, str):
                    return message.content.strip()
                # Some models may return list-style content blocks.
                return str(message.content).strip()

        return ""

    def execute_system(self, query: str, session_id: str | None = None):
        if session_id is None:
            session_id = create_session_id()

        self.last_session_id = session_id
        history_messages = load_session_history(session_id)
        
        # 使用简化后的管道处理问题
        pipeline_result = self.pipeline.process(query)
        
        # 获取处理结果
        language = pipeline_result.get("language", "Chinese")
        question_type = pipeline_result.get("question_type", "other")
        normalized_query = pipeline_result.get("normalized_query", query)
        product_files = pipeline_result.get("product_files", [])
        product_file_count = pipeline_result.get("product_file_count", 0)
        
        updated_history = list(history_messages)
        assistant_message = ""
        
        # 根据问题类型和语言选择处理方式
        if question_type == "product":
            # 产品问题：使用RAG
            assistant_message = self._answer_product_with_rag(normalized_query, language=language, file_filter=product_files)
        else:
            # 通识问题：使用other_agent
            other_agent = self.other_agent_cn if language == "Chinese" else self.other_agent_en
            assistant_message = self._run_agent(other_agent, normalized_query, updated_history)
            # 对通识问题的回答进行格式清理
            assistant_message = self._clean_markdown_format(assistant_message)
        
        if assistant_message:
            yield assistant_message + "\n"
            updated_history.extend([
                {"role": "user", "content": normalized_query},
                {"role": "assistant", "content": assistant_message},
            ])
            save_session_history(session_id, updated_history)

if __name__ == "__main__":
    agent = ReactAgent()
    for chunk in agent.execute_system("扫地机器人在我所在的地区下如何保养"):
        print(chunk, end="", flush=True)
