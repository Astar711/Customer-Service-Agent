"""基础管道组件类"""
from abc import ABC, abstractmethod
from typing import Any, Dict


class PipelineComponent(ABC):
    """管道组件基类"""
    
    @abstractmethod
    def execute(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """执行组件逻辑，接收输入数据并返回处理后的数据"""
        pass


class QuestionProcessingPipeline:
    """问题处理管道 - 按固定顺序执行所有组件"""
    
    def __init__(self, components: list[PipelineComponent]):
        self.components = components
    
    def process(self, query: str) -> Dict[str, Any]:
        """按顺序执行所有管道组件"""
        result = {"original_query": query}
        for component in self.components:
            result = component.execute(result)
        return result
