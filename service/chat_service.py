"""聊天服务 — 文本与多模态问题统一入口

ChatService 封装 ReactAgent，根据是否传入图片路由到：
  - 文本路径：execute_system() → RAG 检索 → 文本模型
  - 多模态路径：_answer_product_with_multimodal() → RAG 检索 → 多模态模型
"""
from agent.react_agent import ReactAgent


class ChatService:
    """聊天服务：协调文本/多模态路由，管理会话"""
    def __init__(self):
        self.agent = ReactAgent()

    def chat(
        self,
        question: str,
        session_id: str | None = None,
        images: list[str] | None = None,
    ) -> tuple[str, str | None, str | None]:
        image_count = len(images or [])

        # ── 多模态路径（有图片时）──
        if image_count:
            from agent.pipeline import QuestionProcessingPipeline, LanguageDetector, QuestionNormalizer, ProductRouter
            from agent.pipeline.full_question_classifier import FullQuestionClassifier  # noqa: F811
            mini_pipeline = QuestionProcessingPipeline([
                LanguageDetector(), QuestionNormalizer(),
                FullQuestionClassifier(), ProductRouter(),
            ])
            result = mini_pipeline.process(question)
            lang = result.get("language", "Chinese")
            question_type = result.get("question_type", "other")
            file_filter = result.get("product_files") or None

            answer = self.agent._answer_product_with_multimodal(
                question, images=images or [], language=lang,
                file_filter=file_filter, question_type=question_type,
            )
            prompt = self.agent.last_prompt if hasattr(self.agent, "last_prompt") else None
            return answer, self.agent.last_session_id, prompt

        # ── 文本路径（无图片时，不变）──
        chunks = list(self.agent.execute_system(question, session_id=session_id))
        answer = "".join(chunks).strip()
        return answer, self.agent.last_session_id, self.agent.last_prompt
