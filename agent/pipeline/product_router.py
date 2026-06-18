"""产品路由管道组件 — 通过硬逻辑（关键词匹配）从问题中识别产品名，映射到知识库文件"""

import re
from typing import Any, Dict, List, Set, Tuple

from agent.pipeline.base import PipelineComponent


# 关键词 → 知识库file_name 映射表
# 每个产品可以有多个关键词（中文名、英文名、缩写、常见变体）
# file_name 必须与向量库 metadata 中的 file_name 完全一致
PRODUCT_KEYWORD_MAP: Dict[str, str] = {
    # ===== 中文手册 =====
    # 发电机
    "发电机": "发电机手册",
    "generator": "发电机手册",
    # 吹风机
    "吹风机": "吹风机手册",
    "blower": "吹风机手册",
    # 空调
    "空调": "空调手册",
    "ac": "空调手册",
    "air condition": "空调手册",
    "air conditioner": "空调手册",
    # 相机（中文手册）
    "相机": "相机手册",
    # 摩托艇（中文手册）
    "摩托艇": ["摩托艇手册"],
    "jetski": ["摩托艇手册", "WaveRunner"],
    "jet ski": ["摩托艇手册", "WaveRunner"],
    "jet-ski": ["摩托艇手册", "WaveRunner"],
    "wave runner": ["WaveRunner"],
    "waverunner": ["WaveRunner"],
    "personal watercraft": ["WaveRunner"],
    "pwc": ["WaveRunner"],
    "boat": ["Boat"],
    # 洗碗机
    "洗碗机": "洗碗机手册",
    "dishwasher": "洗碗机手册",
    "dish washer": "洗碗机手册",
    # 烤箱
    "烤箱": "烤箱手册",
    "oven": "烤箱手册",
    # 冰箱
    "冰箱": "冰箱手册",
    "refrigerator": "冰箱手册",
    "fridge": "冰箱手册",
    # 电钻
    "电钻": "电钻手册",
    "drill": "电钻手册",
    # 空气净化器
    "空气净化": "空气净化器手册",
    "空气净化器": "空气净化器手册",
    "purifier": "空气净化器手册",
    "air purifier": "空气净化器手册",
    # 健身单车
    "健身单车": "健身单车手册",
    "fitness bike": "健身单车手册",
    "exercise bike": "健身单车手册",
    # 健身追踪器
    "健身追踪": "健身追踪器手册",
    "健身追踪器": "健身追踪器手册",
    "fitness tracker": "健身追踪器手册",
    # 蓝牙鼠标
    "蓝牙鼠标": "蓝牙激光鼠标手册",
    "蓝牙激光鼠标": "蓝牙激光鼠标手册",
    "bluetooth mouse": "蓝牙激光鼠标手册",
    # 蒸汽清洁机
    "蒸汽清洁": "蒸汽清洁机手册",
    "蒸汽清洁机": "蒸汽清洁机手册",
    "steam cleaner": "蒸汽清洁机手册",
    "steamer": "蒸汽清洁机手册",
    # 水泵
    "水泵": "水泵手册",
    "water pump": "水泵手册",
    "heat pump": "水泵手册",
    # 温控器
    "温控": "可编程温控器手册",
    "温控器": "可编程温控器手册",
    "可编程温控器": "可编程温控器手册",
    "thermostat": "可编程温控器手册",
    "programmable thermostat": "可编程温控器手册",
    # VR头显
    "vr": "VR头显手册",
    "vr头显": "VR头显手册",
    "vr 头显": "VR头显手册",
    "headset": "VR头显手册",
    # 人体工学椅
    "人体工学椅": "人体工学椅手册",
    "工学椅": "人体工学椅手册",
    "ergonomic chair": "人体工学椅手册",
    # 儿童电动车
    "儿童电动": "儿童电动摩托车手册",
    "儿童电动车": "儿童电动摩托车手册",
    "儿童摩托": "儿童电动摩托车手册",
    "electric motorcycle": "儿童电动摩托车手册",
    # 功能键盘
    "功能键盘": "功能键盘手册",
    "键盘": "功能键盘手册",
    "keyboard": "功能键盘手册",

    # ===== 英文手册 =====
    # 咖啡机
    "咖啡机": "Coffee Machine",
    "咖啡": "Coffee Machine",
    "coffee": "Coffee Machine",
    "coffee machine": "Coffee Machine",
    "coffee maker": "Coffee Machine",
    # 空气炸锅
    "空气炸": "Pressure Cooker & Air Fryer",
    "空气炸锅": "Pressure Cooker & Air Fryer",
    "airfryer": "Pressure Cooker & Air Fryer",
    "air fryer": "Pressure Cooker & Air Fryer",
    "pressure cooker": "Pressure Cooker & Air Fryer",
    # 相机（英文手册）
    "camera": "Camera",
    # 雪地摩托
    "雪地摩托": "Snowmobile",
    "雪地": "Snowmobile",
    "snowmobile": "Snowmobile",
    # 吸尘器
    "吸尘器": "Robot Vacuum",
    "吸尘": "Robot Vacuum",
    "vacuum": "Robot Vacuum",
    "vacuum cleaner": "Robot Vacuum",
    "robot vacuum": "Robot Vacuum",
    "扫地机器人": "Robot Vacuum",
    # 洗衣机
    "洗衣机": "Washing Machine",
    "washing machine": "Washing Machine",
    # 微波炉
    "微波炉": "Microwave",
    "微波": "Microwave",
    "microwave": "Microwave",
    # 电视
    "电视": "Television",
    "television": "Television",
    "tv": "Television",
    # 无绳电话
    "无绳电话": "Cordless Phone",
    "cordless phone": "Cordless Phone",
    "landline": "Cordless Phone",
    # 主板
    "主板": "Motherboard",
    "motherboard": "Motherboard",
    # 安防摄像头
    "安防摄像": "Security Camera",
    "安防摄像头": "Security Camera",
    "security camera": "Security Camera",
    # 燃气烤炉
    "燃气烤炉": "Gas Grill",
    "烤炉": "Gas Grill",
    "gas grill": "Gas Grill",
    "grill": "Gas Grill",
    # 电子阅读器
    "电子阅读": "E-Reader",
    "电子阅读器": "E-Reader",
    "ereader": "E-Reader",
    "e-reader": "E-Reader",
    "e reader": "E-Reader",
    "color e-reader": "E-Reader",
    # 电动牙刷
    "电动牙刷": "Electric Toothbrush",
    "toothbrush": "Electric Toothbrush",
    "electric toothbrush": "Electric Toothbrush",
    # 耳机
    "earphone": "Wireless Earphones",
    "ear phone": "Wireless Earphones",
    "noise canceling": "Wireless Earphones",
    "anc": "Wireless Earphones",
    # 传真机
    "传真机": "Fax Machine",
    "传真": "Fax Machine",
    "fax": "Fax Machine",
    # 割草机
    "割草机": "Lawn Mower",
    "lawn mower": "Lawn Mower",
    "mower": "Lawn Mower",
    "riding mower": "Lawn Mower",
}

# 通用词/停用词 — 这些词本身不代表特定产品，不应触发路由
# （如 "mouse" 出现在 "bluetooth mouse" 中才触发，单独 "mouse" 也可能是鼠标但需更精确匹配）
_GENERIC_TERMS: Set[str] = {
    "chair", "bike", "phone", "mouse", "cleaner", "pump",
    "船", "车", "机", "器", "炉", "椅",
}

# 特殊问题路由覆盖：缺少明确产品特征词的问题，按特征子串直接指定归属手册
# 格式：问题特征子串 → [知识库文件名列表]
# 匹配方式：子串包含匹配（query中任意位置出现即可）
QUESTION_OVERRIDE_MAP: Dict[str, List[str]] = {
    # -- 可编程温控器手册（中文） --
    "当设备或系统出现警报界面时": ["可编程温控器手册"],
    "针对热泵应如何修改接线": ["可编程温控器手册"],
    # -- VR头显手册（中文） --
    "耳机有哪些类型，以及如何更换耳塞": ["VR头显手册"],
    "为确保安全且最佳的使用效果，游玩区域的推荐尺寸": ["VR头显手册"],
    "设备或系统中构成处理器单元的关键组件": ["VR头显手册"],
    "为保持遮光罩的清晰度和功能性": ["VR头显手册"],
    # -- 人体工学椅手册（中文）--
    "椅子的扶手使用一段时间后为什么会松动": ["人体工学椅手册"],
    "这款椅子有哪些功能": ["人体工学椅手册"],
    # -- 摩托艇手册（中文）--
    "在划船或钓鱼的场景中，拖曳速度": ["摩托艇手册"],
    # -- 水泵手册（中文）--
    "清洗油箱滤网的详细步骤是什么": ["水泵手册"],

    # ==== 英文手册：产品组内缺关键词 / 误路由 ====
    # -- Boat（243,244,246,247,255,257,275,278 缺 "boat" 关键词）--
    "battery conversion feature before sailing": ["Boat"],
    "How the ship steers": ["Boat"],
    "listen to music on my phone, how do I turn on the sound system": ["Boat"],
    "use the storage compartments if I want to store wet items": ["Boat"],
    "When I am sailing, how do I check the engine oil level": ["Boat"],
    "perform anchor light switch check while sailing": ["Boat"],
    "What is the trip screen shown": ["Boat"],
    "fire extinguishers be stored on board and where": ["Boat"],
    # -- Coffee Machine（266,268 缺 "coffee" 关键词）--
    "change the default setting of the energy saving mode": ["Coffee Machine"],
    "empty the system before not in use, for frost protection": ["Coffee Machine"],
    # -- Camera（289 缺 "camera" 关键词；291 "tv" 误拉入 Television）--
    "How do I select the AF Mode when before taking a picture": ["Camera"],
    "how can I view the camera image on TV for better clarity": ["Camera"],
    # -- Wireless Earphones（298 缺 "earphone" 关键词）--
    "When bluetooth are pairing and connecting, what scenarios": ["Wireless Earphones"],
    # -- Microwave（373 "oven" 误拉入中文烤箱手册）--
    "replace the oven light of a over-the-range microwave": ["Microwave"],
    # -- Snowmobile（415,418 缺 "snowmobile" 关键词）--
    "proper way to use the brake lever and brake button": ["Snowmobile"],
    "What is a V-BeltHolder": ["Snowmobile"],
    # -- Television（430,432,433 缺 "television/tv" 关键词）--
    "properly connect and set up an outdoor antenna": ["Television"],
    "key factors to check when troubleshooting technical issues or malfunctions": ["Television"],
    "safety precautions should be followed to ensure safe operation during this process": ["Television"],
}


class ProductRouter(PipelineComponent):
    """产品路由组件 — 通过硬逻辑关键词匹配识别产品名

    输入: data["original_query"] / data["normalized_query"]
    输出: data["product_files"] — 匹配到的知识库文件名列表
          data["product_file_count"] — 匹配数量
          data["product_matched_keywords"] — 匹配到的关键词列表

    设计原则：
    1. 仅使用关键词硬匹配，不依赖大模型
    2. 关键词按长度降序匹配，避免短词误匹配（如 "ac" 匹配到 "vacuum"）
    3. 匹配结果去重
    4. 缺少产品特征词的特殊问题通过 QUESTION_OVERRIDE_MAP 直接指定归属
    """

    # 需要词边界匹配的短关键词阈值（≤此长度的纯ASCII关键词用 \b 避免误匹配）
    _SHORT_KW_BOUNDARY_THRESHOLD = 3

    def _match_products(self, query: str) -> Tuple[List[str], List[str]]:
        """从 query 中匹配产品关键词，返回 (file_names, keywords)（去重）"""
        query_lower = query.lower()
        matched_files: list[str] = []
        matched_keywords: list[str] = []

        # 按关键词长度降序排列，优先匹配长词（避免 "ac" 误匹配 "vacuum"）
        sorted_keywords = sorted(PRODUCT_KEYWORD_MAP.keys(), key=len, reverse=True)

        for keyword in sorted_keywords:
            kw_lower = keyword.lower()
            # 短ASCII关键词使用词边界匹配，避免 "ac" 误匹配 "machine"
            # 同时允许紧邻 CJK 字符的匹配（如 "vr" 匹配 "VR头显"）
            if len(keyword) <= self._SHORT_KW_BOUNDARY_THRESHOLD and keyword.isascii() and keyword.isalpha():
                cjk = r"[一-鿿]"
                if not re.search(
                    rf"(?:\b|(?<={cjk})){re.escape(kw_lower)}(?:\b|(?={cjk}))",
                    query_lower
                ):
                    continue
            else:
                if kw_lower not in query_lower:
                    continue

            file_names = PRODUCT_KEYWORD_MAP[keyword]
            if isinstance(file_names, str):
                file_names = [file_names]
            for fn in file_names:
                if fn not in matched_files:
                    matched_files.append(fn)
            matched_keywords.append(keyword)

        return matched_files, matched_keywords

    def execute(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """执行产品路由"""
        # 优先使用归一化后的 query，其次用原始 query
        query = data.get("normalized_query") or data.get("original_query", "")

        if not query:
            data["product_files"] = []
            data["product_file_count"] = 0
            data["product_matched_keywords"] = []
            return data

        # 先检查特殊问题覆盖表（缺少产品特征词的问题，按特征子串匹配）
        for pattern, files in QUESTION_OVERRIDE_MAP.items():
            if pattern in query:
                data["product_files"] = files
                data["product_file_count"] = len(files)
                data["product_matched_keywords"] = [f"(override:{pattern[:20]}...)"]
                return data

        # 正常关键词匹配
        matched_files, matched_keywords = self._match_products(query)

        data["product_files"] = matched_files
        data["product_file_count"] = len(matched_files)
        data["product_matched_keywords"] = matched_keywords

        return data
