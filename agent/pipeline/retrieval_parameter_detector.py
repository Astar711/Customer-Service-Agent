"""动态检索参数检测管道组件"""
from typing import Any, Dict

from agent.pipeline.base import PipelineComponent


class RetrievalParameterDetector(PipelineComponent):
    """检索参数检测组件 - 智能判断所需的检索文档条数k值"""
    
    DEFAULT_K = 3
    MIN_K = 3
    MAX_K = 10
    
    # 需要扩展检索的关键词（中文）- 根据问题列表优化
    EXPANDED_KEYWORDS_CN = [
        # 明确要求多条结果
        "前五条", "前几条", "前条", "前几个", "前几项", "前两", "前三", "前四", "前六",
        "最后几", "最后三", "最后两",
        
        # 列举类问题
        "有哪些", "哪些", "有什么", "包括什么", "包含什么", "涉及哪些",
        
        # 组成/部件类
        "组成部件", "部件有", "核心部件", "重要组成", "组成部分", "构成",
        
        # 步骤/流程类
        "步骤是什么", "步骤有哪些", "流程是什么", "流程有哪些", "遵循哪些步骤",
        
        # 功能/模式类
        "功能有哪些", "模式有哪些", "功能是什么", "模式是什么", "特点是什么",
        
        # 概述/介绍类
        "介绍一下", "介绍", "概述", "说明", "说明一下", "技术规格", "规格",
        
        # 目录/索引类
        "目录", "索引", "主要内容", "总览", "概要", "列表", "清单", "全部内容", "完整内容",
        
        # 多方面问题（包含多个子问题）
        "和", "以及", "同时", "另外", "此外", "还有",
    ]
    
    # 需要扩展检索的关键词（英文）- 根据问题列表优化
    EXPANDED_KEYWORDS_EN = [
        # 明确要求多条结果
        "first few", "first three", "first two", "last three", "last two", "last few",
        
        # 列举类问题
        "what are", "what is", "which", "include", "including", "consist of",
        
        # 组成/部件类
        "components", "parts", "main parts", "key components", "core components",
        
        # 步骤/流程类
        "steps", "procedure", "process", "how to", "follow steps",
        
        # 功能/模式类
        "functions", "features", "modes", "capabilities",
        
        # 概述/介绍类
        "describe", "explain", "overview", "specifications", "specs",
        
        # 目录/索引类
        "contents", "index", "overview", "summary", "list of", "all", "complete",
    ]
    
    def _needs_expanded_retrieval(self, query: str) -> bool:
        """检测是否需要扩展检索"""
        query_lower = query.lower()
        
        # 检查中文关键词
        for kw in self.EXPANDED_KEYWORDS_CN:
            if kw in query:
                return True
        
        # 检查英文关键词
        for kw in self.EXPANDED_KEYWORDS_EN:
            if kw in query_lower:
                return True
        
        # 检查是否包含多个问题标记（复合问题）
        question_count = query.count("？") + query.count("?") + query.count("。") + query.count(".")
        if question_count >= 3:
            return True
        
        # 检查是否包含多个分句（可能涉及多个方面）
        clause_count = query.count("，") + query.count(",")
        if clause_count >= 4:
            return True
        
        return False
    
    def _calculate_k(self, query: str, is_product: bool) -> int:
        """计算合适的k值"""
        k = self.DEFAULT_K
        
        # 只有产品问题才需要考虑动态k值
        if not is_product:
            return k
        
        # 如果需要扩展检索，增加k值
        if self._needs_expanded_retrieval(query):
            # 根据问题复杂度调整k值
            k = self._calculate_complexity_k(query)
        
        # 确保k值在有效范围内
        return max(self.MIN_K, min(k, self.MAX_K))
    
    def _calculate_complexity_k(self, query: str) -> int:
        """根据问题复杂度计算k值"""
        base_k = self.DEFAULT_K * 2  # 默认扩展到6
        
        # 检测是否明确要求数量
        # "前五条" -> k=5
        # "前三条" -> k=3
        # "前两个步骤" -> k=2
        import re
        
        # 检测数字
        num_match = re.search(r"(\d+)(条|个|项|步|部分|点)", query)
        if num_match:
            requested_num = int(num_match.group(1))
            return max(base_k, requested_num)
        
        # 检测"几"
        if "几" in query:
            return base_k
        
        # 检测多问题/多方面
        question_count = query.count("？") + query.count("?")
        clause_count = query.count("，") + query.count(",")
        
        if question_count >= 3 or clause_count >= 4:
            return min(base_k + 2, self.MAX_K)
        
        return base_k
    
    def execute(self, data: Dict[str, Any]) -> Dict[str, Any]:
        # 获取原始查询和分类结果
        query = data.get("original_query", "")
        classifications = data.get("classifications", [])
        
        # 判断是否为产品问题
        is_product = any(c["type"] == "product" for c in classifications)
        
        # 计算k值
        k = self._calculate_k(query, is_product)
        
        # 为每个产品问题分段设置k值
        if classifications:
            for classification in classifications:
                if classification["type"] == "product":
                    classification["retrieval_k"] = k
        
        data["retrieval_k"] = k
        data["is_product"] = is_product
        
        return data
