"""模型工厂 — 统一管理文本模型、多模态模型、Embedding 模型

提供：
  - chat_model        — DashScope 文本模型（LangChain 封装，批处理用）
  - embed_model       — DashScope Embedding（Chroma 向量化）
  - call_multimodal() — 多模态模型调用（图片+文本→文本）
"""
import os
from abc import ABC, abstractmethod
from typing import Optional, Any, List

import dashscope
from dashscope import Generation
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from utils.config_handler import raf_config


dashscope.base_http_api_url = "https://dashscope.aliyuncs.com/api/v1"


class BaseModelFactory(ABC):
    @abstractmethod
    def generator(self) -> Optional[Embeddings | BaseChatModel]:
        pass


class DashScopeChatModel(BaseChatModel):
    model: str

    def _generate(self, messages: List[BaseMessage], **kwargs: Any) -> ChatResult:
        chat_messages = []
        for msg in messages:
            if isinstance(msg, HumanMessage):
                chat_messages.append({"role": "user", "content": msg.content})
            elif isinstance(msg, AIMessage):
                chat_messages.append({"role": "assistant", "content": msg.content})
            elif isinstance(msg, SystemMessage):
                chat_messages.append({"role": "system", "content": msg.content})

        api_key = raf_config.get("api_key") or os.getenv("DASHSCOPE_API_KEY")

        response = Generation.call(
            model=self.model,
            messages=chat_messages,
            api_key=api_key,
            result_format="message",
            enable_thinking=False,
        )

        if response.status_code == 200:
            content = response.output.choices[0].message.content
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content=content))]
            )
        else:
            raise ValueError(f"API error: {response.code} - {response.message}")

    @property
    def _llm_type(self) -> str:
        return "dashscope"


class ChatModelFactory(BaseModelFactory):
    def generator(self) -> Optional[BaseChatModel]:
        return DashScopeChatModel(model=raf_config["chat_model_name"])


class EmbeddingsFactory(BaseModelFactory):
    def generator(self) -> Optional[Embeddings]:
        return DashScopeEmbeddings(model=raf_config["embedding_model_name"], dashscope_api_key=raf_config["api_key"])


chat_model = ChatModelFactory().generator()
embed_model = EmbeddingsFactory().generator()

# ── 多模态模型（图片 + 文本 → 文本）──
MULTIMODAL_MODEL = raf_config.get("multimodal_model_name", "qwen3.7-plus")


def call_multimodal(prompt_text: str, images_base64: list[str]) -> str:
    """调用 qwen3.7-plus 多模态：图片 + 提示词 → 文本回答。

    使用标准 Generation.call，messages 中包含 image_url 类型的 content block。
    与纯文本调用的区别仅在于 messages 格式，不走 MultiModalConversation。

    Args:
        prompt_text: 完整的提示词（含参考资料和用户问题）。
        images_base64: Base64 图片列表（含 data:image/xxx;base64, 前缀）。

    Returns:
        模型的文本回答。
    """
    import logging
    _log = logging.getLogger("agent")

    api_key = raf_config.get("api_key") or os.getenv("DASHSCOPE_API_KEY")

    images = images_base64

    # 构建多模态消息：图片在前，文字在后
    content = [{"image": img} for img in images]
    content.append({"text": prompt_text})

    _log.info(f"[Multimodal] 发送请求: model={MULTIMODAL_MODEL}, "
              f"images={len(images)}, prompt_len={len(prompt_text)}")

    response = dashscope.MultiModalConversation.call(
        api_key=api_key,
        model=MULTIMODAL_MODEL,
        messages=[{"role": "user", "content": content}],
    )

    if response.status_code == 200:
        return response.output.choices[0].message.content[0]["text"]
    else:
        _log.error(f"[Multimodal] API error: code={response.code}, msg={response.message}")
        raise ValueError(f"Multimodal API error: {response.code} - {response.message}")