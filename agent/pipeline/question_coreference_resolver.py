"""问题重写管道组件 - 使用大模型对子问题进行智能重写"""
import re
from typing import Any, Dict, List

from agent.pipeline.base import PipelineComponent
from langchain_core.messages import HumanMessage, SystemMessage


class QuestionCoreferenceResolver(PipelineComponent):
    """问题重写组件 - 使用大模型进行智能问题重写

    处理逻辑：
    1. 单子问题 → 跳过（无需重写）
    2. 多子问题 → 逐个处理，每个子问题都考虑前文：
       - 第一个子问题：直接放入新列表
       - 后续子问题：交给大模型判断是否需要重写并进行重写
       - 大模型会自动判断是否存在指代关系，并决定是否需要补充主语

    设计理念：
    - 不再使用规则判断，完全由大模型智能判断
    - 大模型可以理解上下文语义，处理未知情况
    - 一次性完成判断和重写，减少大模型调用次数
    """

    _chat_model = None

    @classmethod
    def _get_chat_model(cls):
        """延迟加载大模型"""
        if cls._chat_model is None:
            try:
                from model.factory import chat_model
                cls._chat_model = chat_model
            except Exception as e:
                cls._chat_model = None
        return cls._chat_model

    def execute(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """执行问题重写逻辑"""
        segments = data.get("segments", [])
        segment_count = data.get("segment_count", 0)
        language = data.get("language", "Chinese")

        # 如果只有一个子问题，直接跳过
        if segment_count <= 1:
            data["rewritten_segments"] = segments
            data["rewrite_count"] = 0
            data["rewrite_method"] = "none"
            return data

        # 逐个处理子问题
        rewritten_segments = []
        rewrite_count = 0

        for i, segment in enumerate(segments):
            if i == 0:
                # 第一个子问题直接放入
                rewritten_segments.append(segment)
            else:
                # 交给大模型判断是否需要重写并进行重写
                previous_segments = rewritten_segments.copy()
                rewritten_segment = self._rewrite_with_llm(segment, previous_segments, language)

                if rewritten_segment and rewritten_segment != segment:
                    rewritten_segments.append(rewritten_segment)
                    rewrite_count += 1
                else:
                    rewritten_segments.append(segment)

        data["rewritten_segments"] = rewritten_segments
        data["rewritten_segment_count"] = len(rewritten_segments)
        data["rewrite_count"] = rewrite_count
        data["rewrite_method"] = "llm" if rewrite_count > 0 else "none"

        return data

    def _rewrite_with_llm(self, segment: str, previous_segments: List[str], language: str) -> str:
        """使用大模型判断是否需要重写并进行重写"""
        chat_model = self._get_chat_model()
        if not chat_model:
            return segment

        try:
            if language == "Chinese":
                system_prompt = self._get_chinese_system_prompt()
                user_prompt = self._build_chinese_user_prompt(segment, previous_segments)
            else:
                system_prompt = self._get_english_system_prompt()
                user_prompt = self._build_english_user_prompt(segment, previous_segments)

            response = chat_model.invoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ])

            content = getattr(response, "content", "")
            if isinstance(content, str):
                result = content.strip()
            else:
                result = str(content).strip()

            parsed_result = self._parse_llm_response(result)
            return parsed_result

        except Exception as e:
            return segment

    def _get_chinese_system_prompt(self) -> str:
        """获取中文系统提示词"""
        return """
你是一个智能问题重写助手。请根据前文信息，智能判断当前问题是否需要重写，并输出处理后的结果。

判断与重写规则：
1. 仔细分析当前问题与前文的关系
2. 如果当前问题存在代词，需要从前文提取主语进行重写
3. 如果当前问题缺少主语，且与前文有关联，需要从前文提取主语进行重写
4. 如果当前问题存在其他指代不清晰的情况，根据前文并结合常识进行重写
5. 如果当前问题与前文无关且是一个完整独立问题，保持原样

输出要求：
1. 只输出处理后的一个问题，不要添加额外解释
2. 不要改变问题的原意
3. 确保输出是一个完整的问题

"""

    def _build_chinese_user_prompt(self, segment: str, previous_segments: List[str]) -> str:
        """构建中文用户提示词"""
        previous_text = "\n".join([f"问题{i+1}: {seg}" for i, seg in enumerate(previous_segments)])

        return f"""
前文问题：
{previous_text}

当前问题：
{segment}

请根据前文判断当前问题是否需要重写，如果需要请输出重写后的完整问题，如果不需要请直接输出原问题。

示例：
前文问题：请问你们家的商品支持7天无理由退换货吗？
当前问题：需要自己承担运费吗？
重写后问题：7天无理由退换货需要自己承担运费吗？

示例：
前文问题：我想了解一下你们的退款政策，退款多久能到账？
当前问题：信用卡会原路返回吗？
重写后问题：信用卡支付申请退款后会原路返回吗？
"""

    def _get_english_system_prompt(self) -> str:
        """获取英文系统提示词"""
        return """
You are an intelligent question rewriting assistant. Based on the previous context, intelligently determine if the current question needs to be rewritten and output the processed result.

Judgment and rewriting rules:
1. Analyze the relationship between the current question and previous context
2. If the current question contains pronouns, extract the subject from the previous context for rewriting
3. If the current question is missing a subject and is related to the previous context, extract the subject from the previous context for rewriting
4. If the current question has other unclear references, rewrite it based on the previous context combined with common sense
5. If the current question is unrelated to the previous context and is a complete independent question, keep it unchanged

Output requirements:
1. Output only ONE processed question, no extra explanation
2. Do not change the original meaning
3. Ensure the output is a complete question
"""

    def _build_english_user_prompt(self, segment: str, previous_segments: List[str]) -> str:
        """构建英文用户提示词"""
        previous_text = "\n".join([f"Question {i+1}: {seg}" for i, seg in enumerate(previous_segments)])

        return f"""
Previous context:
{previous_text}

Current question:
{segment}

Based on the previous context, determine if the current question needs rewriting. If yes, output the rewritten complete question; if not, output the original question.

Examples:
Previous context: Does your product support 7-day no-reason return?
Current question: Do I need to pay the shipping fee myself?
Rewritten question: Do I need to pay the shipping fee myself for 7-day no-reason return?

Example:
Previous context: I want to know about your refund policy. How long does it take for the refund to arrive?
Current question: Will credit card be returned to the original account?
Rewritten question: Will the credit card payment be returned to the original account after applying for a refund?
"""

    def _parse_llm_response(self, response: str) -> str:
        """解析大模型的响应，返回单个问题"""
        # 移除行号前缀
        line = re.sub(r'^\s*\d+\s*[.\uff0e、:：]\s*', '', response)
        line = re.sub(r'^\s*[答答案问問題題]\s*\d*\s*[.:：]\s*', '', line, flags=re.IGNORECASE)
        line = re.sub(r'^\s*Question\s*\d*\s*[.:：]\s*', '', line, flags=re.IGNORECASE)
        return line.strip()
