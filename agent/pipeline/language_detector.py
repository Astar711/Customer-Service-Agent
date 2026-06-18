"""语言检测管道组件"""
from typing import Any, Dict, List

from agent.pipeline.base import PipelineComponent


class LanguageDetector(PipelineComponent):
    """语言检测组件 - 判断问题语言是中文还是英文"""
    
    def _detect_language(self, text: str) -> str:
        """检测单个文本的语言"""
        if any("\u4e00" <= ch <= "\u9fff" for ch in text):
            return "Chinese"
        return "English"
    
    def execute(self, data: Dict[str, Any]) -> Dict[str, Any]:
        # 获取原始查询和分段
        original_query = data.get("original_query", "")
        segments: List[str] = data.get("segments", [])
        
        # 检测原始查询的语言
        data["language"] = self._detect_language(original_query)
        
        # 如果有多段，检测每段的语言
        if segments:
            data["segment_languages"] = [
                {"segment": seg, "language": self._detect_language(seg)}
                for seg in segments
            ]
            
            # 统计语言分布
            lang_counts = {}
            for seg_lang in data["segment_languages"]:
                lang = seg_lang["language"]
                lang_counts[lang] = lang_counts.get(lang, 0) + 1
            
            data["language_distribution"] = lang_counts
        
        return data
