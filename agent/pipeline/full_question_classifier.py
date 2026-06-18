"""完整问题分类管道组件 - 对完整问题进行分类（不拆分）"""
import re
from typing import Any, Dict

from agent.pipeline.base import PipelineComponent
from model.factory import chat_model
from langchain_core.messages import HumanMessage, SystemMessage


# ============================================================
# 产品关键词
# ============================================================
PRODUCT_KEYWORDS = (
    # ---- 中文产品名称 ----
    "VR头显", "人体工学椅", "健身单车", "健身追踪器", "儿童电动摩托车",
    "冰箱", "功能键盘", "发电机", "可编程温控器", "吹风机", "摩托艇",
    "水泵", "洗碗机", "烤箱", "电钻", "相机", "空气净化器", "空调",
    "蒸汽清洁机", "蓝牙激光鼠标", "空气炸锅", "净水器", "咖啡机", "热泵",
    "扫地机器人",
    # ---- 英文产品名称 ----
    # 中文手册的英文名
    "vr", "headset", "chair", "bike", "fitness", "tracker", "motorcycle",
    "refrigerator", "fridge", "keyboard", "generator", "thermostat", "blower",
    "boat", "pump", "dishwasher", "oven", "drill", "camera", "air purifier",
    "purifier", "air conditioner", "ac", "cleaner", "steamer", "mouse", "remote",
    "jetski", "jet ski", "jet-ski", "personal watercraft", "pwc",
    "airfryer", "air fryer", "coffee maker", "coffee", "furnace", "grill",
    # 英文手册（之前缺失，导致33题需要LLM）
    "fax", "earphones", "earphone", "landline", "cordless phone",
    "lawn mower", "mower", "microwave", "motherboard", "snowmobile",
    "television", "dvd", "monitor", "e-reader", "e reader",
    "toothbrush", "electric toothbrush",
    "washing machine", "security camera", "pressure cooker",
    # ---- 中文产品操作词（去除泛化词，避免误匹配投诉/售后上下文）----
    # 中文操作词 — 仅保留强产品信号（移除"颜色""功能"等在投诉语境中歧义的词）
    "如何使用", "使用方法", "使用步骤", "如何操作", "操作步骤",
    "安装", "拆卸", "清洁", "更换", "调节", "设置", "启动", "关闭",
    "充电", "排查", "保养", "清洗", "排除", "复位", "重置",
    "型号", "规格", "参数", "尺寸", "重量", "材质",
    "安装方法", "故障排查", "维护方法", "配件", "续航",
    "部件", "组件", "零件", "步骤", "模式", "指示灯",
    # ---- 英文产品操作词（扩充）----
    # 核心操作
    "how to", "how do", "how can", "how should", "what are the steps",
    "install", "disassemble", "disassembly", "clean", "replace", "remove",
    "adjust", "set up", "setup", "start", "turn on", "turn off",
    "charge", "troubleshoot", "maintenance", "assemble", "assembly",
    "specification", "specifications", "dimension", "size", "weight",
    "material", "usage", "component", "part", "operate", "operation",
    "battery", "reset", "reheat", "recipe",
    # 扩展操作（微波炉/主板/割草机/雪地摩托等）
    "overview", "connecting", "indicator", "load", "unload",
    "engine oil", "riding", "uphill", "downhill", "slope",
    "caption", "on-screen", "base station", "roll bar",
    "bios", "raid", "chassis", "pci", "customize",
    "preparation check", "proper technique", "properly connect",
    "enable", "update", "create",
)

# ============================================================
# 通识关键词（物流/售后/投诉/订单）
# ============================================================
OTHER_KEYWORDS = (
    # ---- 中文 ----
    "物流", "快递", "订单", "运费", "发货", "揽收", "到货", "售后",
    "退款", "退货", "维修", "工单", "客服", "签收", "收货", "配送",
    "发票", "乡镇", "运到", "多久能到", "保质期", "赔偿", "投诉",
    "包装破损", "质量问题", "临期", "优惠", "优惠券", "以旧换新",
    "无理由", "七天", "7天", "翻新", "假货", "虚假宣传", "二手",
    "补发", "过期", "拆封", "污渍", "划痕", "少了一件",
    "辱骂", "态度", "没人管", "没修好", "没补发",
    "换货",
    # 售后/服务语境词（避免"安装""更换""故障"在非产品语境下误触发）
    "上门", "安装服务", "上门安装", "收费", "安装费", "配件费",
    "试用", "试用期", "怎么处理", "怎么收费", "怎么算",
    "能换吗", "能退吗", "能不能换", "能不能退",
    "说明书", "纸质版", "电子版", "保修政策", "保修条款",
    "检修", "拉回", "不规范", "额外收取",
    # ---- 英文 ----
    "delivery", "shipping", "order", "refund", "invoice", "support",
    "service", "return", "workorder", "tracking", "warranty", "claim",
    "complaint", "expired", "discount", "coupon", "quality issue",
    "broken", "damaged", "fake", "counterfeit",
    "defective", "no reason return", "money back",
    "installation service", "trial", "extend",
    "service policy", "warranty policy",
)

# ============================================================
# 强投诉信号 — 命中这些词时，优先判为通识问题
# （即使问题中也包含 "使用" "更换" 等产品操作词）
# ============================================================
COMPLAINT_SIGNALS = (
    # 投诉/售后语境 — 命中这些词且无产品名时，直接判为 other
    "投诉", "假货", "翻新", "虚假宣传", "二手", "质量问题",
    "辱骂", "态度差", "没人管", "没修好", "没补发", "赔偿",
    "上门安装", "安装费", "额外收取", "检修", "不规范",
    "complaint", "fake", "counterfeit", "defective",
)

# ============================================================
# 短词边界 — ≤N字符的英文操作词需要用 \b 避免误匹配
# 例如 "use" 不应匹配 "because", "refuse"
# ============================================================
_SHORT_WORD_BOUNDARY = 5  # ≤5字符的英文词用词边界
_SHORT_EN_OPS = {
    kw for kw in PRODUCT_KEYWORDS
    if len(kw) <= _SHORT_WORD_BOUNDARY and kw.isascii() and kw.replace(" ", "").isalpha()
} - {"how to", "how do", "set up", "turn on", "turn off", "air purifier",
     "air conditioner", "air fryer", "coffee maker", "jet ski",
     "lawn mower", "washing machine", "security camera", "pressure cooker",
     "electric toothbrush", "e-reader", "personal watercraft",
     "cordless phone", "base station", "roll bar", "engine oil",
     "preparation check", "proper technique", "properly connect",
     "on-screen", "how can", "how should", "what are the steps",
     "ear phone", "e reader",
}


class FullQuestionClassifier(PipelineComponent):
    """完整问题分类组件 - 判断完整问题是产品问题还是通识问题
    
    设计理念：
    - 不拆分子问题，直接对完整问题进行分类
    - 通过大模型智能判断，结合规则兜底
    - 判断标准：是否涉及具体产品的技术细节、使用方法、故障排查等
    """

    def _parse_llm_label(self, text: str) -> str:
        """解析大模型输出的分类标签"""
        normalized = text.strip().lower()
        if "product" in normalized:
            return "product"
        if "general" in normalized or "other" in normalized:
            return "other"
        return ""

    def _classify_with_llm(self, text: str, language: str) -> str:
        """使用大模型进行分类"""
        try:
            if language == "Chinese":
                system_prompt = self._get_chinese_system_prompt()
            else:
                system_prompt = self._get_english_system_prompt()

            response = chat_model.invoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=text),
            ])

            content = getattr(response, "content", "")
            if isinstance(content, str):
                return self._parse_llm_label(content)
            return self._parse_llm_label(str(content))
        except Exception:
            return ""

    def _get_chinese_system_prompt(self) -> str:
        """获取中文系统提示词"""
        return """
你是问题分类器。请判断用户的问题是"产品问题"还是"通识问题"。

分类标准：
- 产品问题（product）：涉及具体产品的技术细节、使用方法、安装步骤、故障排查、保养维护、配件信息等
  例如：如何使用空调的遥控器？吹风机如何启动？空调有哪些部件？如何清洁洗碗机？
- 通识问题（other）：涉及物流、订单、运费、售后流程、退款、发票、客服咨询等非产品技术细节
  例如：快递多久能到？如何申请退款？发票怎么开？你们支持7天无理由退货吗？

判断依据：
1. 如果问题中提到具体产品名称（如空调、吹风机、洗碗机等）或产品相关技术术语（如安装、使用、清洁、故障等），倾向于产品问题
2. 如果问题中提到订单、快递、退款、发票、客服等流程性词汇，倾向于通识问题
3. 如果问题同时涉及两者，优先判断为产品问题（因为产品问题需要知识库支持）

输出要求：
- 只输出一个标签：product 或 other
- 不要输出任何其他内容或解释
"""

    def _get_english_system_prompt(self) -> str:
        """获取英文系统提示词"""
        return """
You are a question classifier. Determine if the user's question is a "product question" or "general question".

Classification criteria:
- Product question (product): Involves technical details, usage methods, installation steps, troubleshooting, maintenance, or accessories of specific products
  Examples: How to use the AC remote? How to start the blower? What are the components of the AC? How to clean the dishwasher?
- General question (other): Involves logistics, orders, shipping, after-sales processes, refunds, invoices, customer service inquiries, etc. (non-product technical details)
  Examples: How long will delivery take? How to apply for a refund? How to get an invoice? Do you support 7-day returns?

Judgment basis:
1. If the question mentions specific product names (AC, blower, dishwasher, etc.) or product-related technical terms (install, use, clean, troubleshooting, etc.),倾向于 product question
2. If the question mentions order, delivery, refund, invoice, customer service, etc.,倾向于 general question
3. If the question involves both, prioritize as product question (since product questions need knowledge base support)

Output requirements:
- Output only one label: product or other
- Do not output any other content or explanation
"""

    def _match_keyword(self, text_lower: str, keyword: str) -> bool:
        """检查关键词是否在文本中匹配（短英文词使用词边界避免误匹配）"""
        kw_lower = keyword.lower()
        if keyword in _SHORT_EN_OPS:
            return bool(re.search(rf"\b{re.escape(kw_lower)}\b", text_lower))
        return kw_lower in text_lower

    def _has_keyword_match(self, text_lower: str, keywords: tuple) -> bool:
        """检查文本中是否包含任意关键词"""
        return any(self._match_keyword(text_lower, kw) for kw in keywords)

    _MUST_BE_PRODUCT_NAMES = (
        # 这些词明确指向某款产品的手册内容（含保修条款、技术参数等）
        "VR头显", "人体工学椅", "健身单车", "健身追踪器", "儿童电动摩托车",
        "冰箱", "功能键盘", "发电机", "可编程温控器", "吹风机", "摩托艇",
        "水泵", "洗碗机", "烤箱", "电钻", "相机", "空气净化器", "空调",
        "蒸汽清洁机", "蓝牙激光鼠标", "空气炸锅", "净水器", "咖啡机", "热泵",
        "扫地机器人",
        "generator", "air condition", "camera", "boat", "dishwasher", "oven",
        "refrigerator", "fridge", "drill", "purifier", "bike", "tracker",
        "thermostat", "blower", "jetski", "jet ski", "snowmobile",
        "vacuum", "coffee", "microwave", "television", "tv",
        "washing machine", "toothbrush", "earphone", "earphones",
        "keyboard", "mouse", "grill", "fax", "lawn mower", "mower",
        "motherboard", "security camera", "e-reader", "airfryer", "air fryer",
        "pressure cooker", "cordless phone", "landline", "dvd",
        "monitor", "headset", "motorcycle", "steamer", "cleaner",
    )

    def _classify_with_rules(self, text: str) -> str:
        """使用规则进行分类

        优先级：
        1. 投诉信号 + 无产品名 → other（纯售后投诉）
        2. 投诉信号 + 有产品名 → product（手册可能含保修条款）
        3. 产品关键词 → product
        4. 通识关键词 → other
        5. 都不匹配 → 交给 LLM
        """
        text_lower = text.lower()

        has_product = self._has_keyword_match(text_lower, PRODUCT_KEYWORDS)
        has_other = self._has_keyword_match(text_lower, OTHER_KEYWORDS)
        has_complaint = any(kw in text_lower for kw in COMPLAINT_SIGNALS)
        has_product_name = any(kw.lower() in text_lower for kw in self._MUST_BE_PRODUCT_NAMES)

        # 投诉信号 + 无产品名 → pure complaint, no RAG needed
        if has_complaint and not has_product_name:
            return "other"

        # 两者都命中 → 有产品名时产品优先，无产品名时通识优先
        # （避免"怎么算运费""能换吗"等售后问法被泛化产品词误判）
        if has_product and has_other:
            return "product" if has_product_name else "other"
        if has_product:
            return "product"
        if has_other:
            return "other"

        # 无法判断，交给 LLM
        return ""

    def execute(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """执行完整问题分类"""
        query = data.get("original_query", "")
        language = data.get("language", "Chinese")

        if not query:
            data["question_type"] = "other"
            data["classification_method"] = "empty"
            return data

        # 第一步：规则分类（关键词 + 投诉信号优先）
        rule_label = self._classify_with_rules(query)
        if rule_label in ("product", "other"):
            data["question_type"] = rule_label
            data["classification_method"] = "rule"
            return data

        # 第二步：规则无法确定 → LLM 智能判断兜底
        llm_label = self._classify_with_llm(query, language)
        if llm_label in ("product", "other"):
            data["question_type"] = llm_label
            data["classification_method"] = "llm"
            return data

        # 第三步：最终兜底 → 默认通识问题
        data["question_type"] = "other"
        data["classification_method"] = "fallback"

        return data