"""问题归一化管道组件"""
import re
from typing import Any, Dict

from .base import PipelineComponent


class QuestionNormalizer(PipelineComponent):
    """问题归一化组件 - 对问题进行预处理
    
    功能：
    1. 去除问题末尾的多余逗号和引号
    2. 处理引号包裹的问题：合并多个引号为一对引号
    3. 规范标点：全角转半角、连续换行合并、首尾空格去除
    4. 统一问题格式
    """
    
    # 全角标点到半角的映射
    FULLWIDTH_TO_HALFWIDTH = {
        '，': ',',
        '。': '.',
        '！': '!',
        '？': '?',
        '；': ';',
        '：': ':',
        '「': '"',
        '」': '"',
        '『': '"',
        '』': '"',
        '（': '(',
        '）': ')',
        '【': '[',
        '】': ']',
        '《': '<',
        '》': '>',
        '？': '?',
        '！': '!',
    }
    
    # 引号相关字符
    QUOTES = ['"', '\"', '"', '"', '「', '」', '『', '』', "'", '’']
    
    def _normalize_quotes(self, text: str) -> str:
        """处理引号包裹的问题
        
        合并多个引号为一对引号，将多个引号中的内容合并为一个完整问题
        """
        # 先处理多个引号的情况
        text = text.strip()
        
        # 统计引号数量
        quote_count = sum(1 for c in text if c in self.QUOTES)
        
        if quote_count <= 2:
            # 引号数量正常，直接返回
            # 先替换所有引号为标准双引号
            for q in self.QUOTES:
                text = text.replace(q, '"')
            return text
        
        # 多个引号的情况：提取所有引号内的内容合并
        # 使用正则提取所有引号内的内容（非贪婪匹配）
        pattern = r'[' + ''.join(re.escape(q) for q in self.QUOTES) + r']([^' + ''.join(re.escape(q) for q in self.QUOTES) + r']+?)[' + ''.join(re.escape(q) for q in self.QUOTES) + r']'
        matches = re.findall(pattern, text)
        
        if matches:
            # 合并所有引号内的内容（用换行分隔，让问题切分器能正确识别）
            merged_content = '\n'.join(matches)
            return f'"{merged_content}"'
        
        # 如果提取失败，直接移除多余的引号，只保留首尾
        # 先替换所有引号为标准双引号
        for q in self.QUOTES:
            text = text.replace(q, '"')
        
        # 移除中间的引号
        first_quote = text.find('"')
        last_quote = text.rfind('"')
        
        if first_quote != -1 and last_quote != -1 and first_quote != last_quote:
            # 只保留首尾引号，移除中间的
            content = text[first_quote + 1:last_quote].replace('"', '')
            return f'"{content}"'
        
        return text
    
    def _convert_fullwidth_to_halfwidth(self, text: str) -> str:
        """全角标点转半角"""
        result = []
        for char in text:
            if char in self.FULLWIDTH_TO_HALFWIDTH:
                result.append(self.FULLWIDTH_TO_HALFWIDTH[char])
            else:
                result.append(char)
        return ''.join(result)
    
    def _normalize_newlines(self, text: str) -> str:
        """合并连续换行"""
        # 先统一换行符
        text = text.replace('\r\n', '\n').replace('\r', '\n')
        # 合并连续换行
        text = re.sub(r'\n+', '\n', text)
        return text
    
    def _normalize_spaces(self, text: str) -> str:
        """规范空格"""
        # 去除首尾空格
        text = text.strip()
        # 合并连续空格
        text = re.sub(r'[ \t]+', ' ', text)
        return text
    
    def _remove_trailing_comma(self, text: str) -> str:
        """去除末尾的多余逗号"""
        # 处理引号包裹的情况
        text = text.strip()
        
        if text.startswith('"') and text.endswith('"'):
            # 引号包裹的情况，处理引号内的末尾
            content = text[1:-1].rstrip(',，')
            # 也处理内容中的多余逗号（引号包裹的问题中间的）
            content = re.sub(r',+', ',', content)
            # 规范逗号后面的空格
            content = re.sub(r',\s*', ',', content)
            content = content.strip(',')
            return f'"{content}"'
        
        # 直接去除末尾的逗号
        return text.rstrip(',，')
    
    def _normalize_quoted_segments(self, text: str) -> str:
        """
        处理引号内多个子问题的情况
        
        示例: "问题1","问题2","问题3" -> "问题1，问题2，问题3"
        
        参考 question_public.csv 的格式:
        - 多个引号包裹的问题需要合并为一个
        """
        # 先替换所有引号为标准双引号
        for q in self.QUOTES:
            text = text.replace(q, '"')
        
        # 处理多行引号包裹的情况，比如：
        # """问题1""",
        # """问题2"""
        # 合并为："问题1，问题2"
        
        # 先合并换行
        text = text.replace('\n', ' ')
        
        # 处理多个引号段用逗号分隔的情况："a","b","c"
        # 先去除多余的引号对，合并为一个
        # 查找所有引号内容
        parts = []
        current_pos = 0
        quote_start = -1
        
        while current_pos < len(text):
            char = text[current_pos]
            
            if char == '"':
                if quote_start == -1:
                    # 开始引号
                    quote_start = current_pos
                else:
                    # 结束引号
                    content = text[quote_start + 1:current_pos].strip()
                    if content:
                        parts.append(content)
                    quote_start = -1
            
            current_pos += 1
        
        if parts:
            # 检查是否所有部分都是独立疑问句（问号结尾）
            all_questions = all(p.endswith('？') or p.endswith('?') for p in parts)
            
            if len(parts) > 1 and all_questions:
                # 多个独立疑问句，用空格连接（保留问号作为分隔符）
                merged = ' '.join(p.rstrip('？?').strip() + '？' for p in parts)
                return merged
            elif len(parts) > 1:
                # 多个片段但不是全部独立疑问句，用逗号连接
                merged = '，'.join(parts)
                # 去除多余的逗号
                merged = re.sub(r'[，,]+', '，', merged).strip('，')
                return merged  # 不加引号
            else:
                # 单个问题，不加引号
                return parts[0]
        
        # 如果没有匹配到多个引号段，尝试简单处理
        # 移除连续引号和多余的引号
        text = re.sub(r'""+', '"', text)
        text = text.replace('""', '"')

        # 如果首尾都是引号，处理中间内容
        if text.startswith('"') and text.endswith('"'):
            content = text[1:-1]
            # 处理内容中的多余逗号
            content = re.sub(r'[，,]+', '，', content).strip('，')
            return content  # 不加引号

        return text
    
    def _fix_multiple_quotes(self, text: str) -> str:
        """
        修复多个连续引号的问题
        
        示例: 双引号a双引号双引号双引号, 双引号b双引号双引号双引号 -> "a，b"
        """
        text = text.strip()
        
        # 统一替换所有引号字符为标准双引号
        for q in self.QUOTES:
            text = text.replace(q, '"')
        
        # 处理多个连续引号："""""""" → ""
        text = re.sub(r'"+', '"', text)
        
        # 现在处理多个引号包裹的内容，比如：
        # "a","b","c" → "a，b，c"
        # 先提取所有引号内的内容
        # 使用更安全的方式提取
        parts = []
        temp_text = text
        while True:
            # 找到第一个引号
            start = temp_text.find('"')
            if start == -1:
                if temp_text.strip():
                    parts.append(temp_text.strip())
                break
            
            # 找到下一个引号
            end = temp_text.find('"', start + 1)
            if end == -1:
                # 只有一个引号，直接添加
                if temp_text.strip():
                    parts.append(temp_text.strip())
                break
            
            # 提取引号内的内容
            content = temp_text[start + 1:end].strip()
            if content:
                parts.append(content)
            
            # 更新 temp_text
            temp_text = temp_text[end + 1:].strip()
        
        if parts:
            # 检查是否所有部分都是独立疑问句（问号结尾）
            all_questions = all(p.endswith('？') or p.endswith('?') for p in parts)
            
            if len(parts) > 1 and all_questions:
                # 多个独立疑问句，用空格连接（保留问号作为分隔符）
                # 每个问题保留问号结尾
                merged = ' '.join(p.rstrip('？?').strip() + '？' for p in parts)
                return f'"{merged}"'
            else:
                # 合并为一个引号包裹的内容
                merged = '，'.join(parts)
                # 规范逗号
                merged = re.sub(r'[，,]+', '，', merged).strip('，')
                return f'"{merged}"'
        
        return text
    
    def _clean_tail(self, text: str) -> str:
        """清理末尾的多余标点（保留引号）"""
        text = text.strip()
        
        # 如果是引号包裹的问题，处理引号内的内容
        if text.startswith('"') and text.endswith('"'):
            content = text[1:-1]
            # 清理引号内末尾的逗号、句号
            content = content.rstrip(',，.。').strip()
            return f'"{content}"'
        
        # 非引号包裹的问题，直接清理末尾标点
        return text.rstrip(',，.。').strip()
    
    def execute(self, data: Dict[str, Any]) -> Dict[str, Any]:
        original_query = data.get("original_query", "")
        
        if not original_query:
            data["normalized_query"] = ""
            return data
        
        # 处理步骤：
        # 1. 先处理引号问题（最关键）
        normalized = self._fix_multiple_quotes(original_query)
        
        # 2. 处理引号包裹的归一化
        normalized = self._normalize_quotes(normalized)
        
        # 3. 全角转半角
        normalized = self._convert_fullwidth_to_halfwidth(normalized)

        # 3a. 修复全角逗号被误用为撇号的情况（如 I，ve → I've, don，t → don't）
        normalized = re.sub(r"([a-zA-Z]),([a-zA-Z])", r"\1'\2", normalized)
        
        # 4. 规范换行
        normalized = self._normalize_newlines(normalized)
        
        # 5. 规范空格
        normalized = self._normalize_spaces(normalized)
        
        # 6. 去除末尾多余逗号
        normalized = self._remove_trailing_comma(normalized)
        
        # 7. 最后清理
        normalized = self._clean_tail(normalized)
        
        # 8. 移除首尾引号（确保最终输出无引号）
        if normalized.startswith('"') and normalized.endswith('"'):
            normalized = normalized[1:-1].strip()
        
        # 保存归一化后的问题
        data["original_query"] = normalized
        data["normalized_query"] = normalized
        
        return data


# 为了保持向后兼容，也暴露一个函数版本
def normalize_question(query: str) -> str:
    normalizer = QuestionNormalizer()
    return normalizer.execute({"original_query": query})["normalized_query"]
