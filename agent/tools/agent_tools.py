from typing import Optional

from langchain_core.tools import tool

from rag.rag_service import RagSummarizeService

# 延迟初始化，避免模块导入即创建重型对象
_rag_instance: Optional[RagSummarizeService] = None


def _get_rag() -> RagSummarizeService:
    global _rag_instance
    if _rag_instance is None:
        _rag_instance = RagSummarizeService()
    return _rag_instance


def get_rag_instance() -> RagSummarizeService:
    return _get_rag()


@tool(description="从向量存储中检索参考资料（用于产品问题）")
def rag_summarize(query: str) -> str:
    rag = _get_rag()
    return rag.rag_summarize(query)



