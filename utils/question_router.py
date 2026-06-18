"""问题路由工具 - 调用管道组件实现"""

from agent.pipeline import QuestionSplitter, FullQuestionClassifier, LanguageDetector


def split_question(query: str) -> list[str]:
    """拆分问题为多个分段 - 调用管道组件"""
    splitter = QuestionSplitter()
    result = splitter.execute({"original_query": query})
    return result.get("segments", [query])


def classify_question(segment: str) -> str:
    """分类问题 - 调用管道组件"""
    detector = LanguageDetector()
    lang_result = detector.execute({"original_query": segment})
    language = lang_result.get("language", "Chinese")

    classifier = FullQuestionClassifier()
    result = classifier.execute({"original_query": segment, "language": language})
    return result.get("question_type", "other")


def classify_question_rule_only(segment: str) -> str:
    """仅使用规则分类问题（保留用于兼容性）"""
    return classify_question(segment)


def detect_language(query: str) -> str:
    """检测语言 - 调用管道组件"""
    detector = LanguageDetector()
    result = detector.execute({"original_query": query})
    return result.get("language", "English")