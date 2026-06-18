"""测试多模态 API — 验证 Base64 vs URL"""
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import dashscope
from utils.config_handler import raf_config

api_key = raf_config.get("api_key") or os.getenv("DASHSCOPE_API_KEY")
import base64, requests

url_img = "https://dashscope.oss-cn-beijing.aliyuncs.com/images/dog_and_girl.jpeg"
img_data = requests.get(url_img).content
img_b64 = f"data:image/jpeg;base64,{base64.b64encode(img_data).decode()}"

tests = [
    # ── qwen-vl-max + MultiModalConversation（金标准）──
    ("MultiModalConversation", "qwen-vl-max",
     [{"image": url_img}, {"text": "图中描绘的是什么景象?"}],
     "MultiModalConversation + qwen-vl-max + HTTPS URL"),
    ("MultiModalConversation", "qwen-vl-max",
     [{"image": img_b64}, {"text": "图中描绘的是什么景象?"}],
     "MultiModalConversation + qwen-vl-max + Base64"),
    # ── qwen3.7-plus + MultiModalConversation ──
    ("MultiModalConversation", "qwen3.7-plus",
     [{"image": url_img}, {"text": "图中描绘的是什么景象?"}],
     "MultiModalConversation + qwen3.7-plus + HTTPS URL"),
    ("MultiModalConversation", "qwen3.7-plus",
     [{"image": img_b64}, {"text": "图中描绘的是什么景象?"}],
     "MultiModalConversation + qwen3.7-plus + Base64"),
    # ── qwen3.7-plus + Generation（image_url 格式）──
    ("Generation", "qwen3.7-plus",
     [{"type": "image_url", "image_url": {"url": url_img}}, {"type": "text", "text": "图中描绘的是什么景象?"}],
     "Generation + qwen3.7-plus + image_url format"),
]

for api_name, model, content, label in tests:
    print(f"\n{'='*50}")
    print(f"{label}")
    print(f"{'='*50}")
    try:
        if api_name == "MultiModalConversation":
            response = dashscope.MultiModalConversation.call(
                api_key=api_key, model=model,
                messages=[{"role": "user", "content": content}],
            )
            if response.status_code == 200:
                print(f"✅ 成功: {response.output.choices[0].message.content[0]['text']}")
            else:
                print(f"❌ 失败: {response.code} - {response.message}")
        else:
            response = dashscope.Generation.call(
                api_key=api_key, model=model,
                messages=[{"role": "user", "content": content}],
                result_format="message",
            )
            if response.status_code == 200:
                print(f"✅ 成功: {response.output.choices[0].message.content}")
            else:
                print(f"❌ 失败: {response.code} - {response.message}")
    except Exception as e:
        print(f"❌ 异常: {type(e).__name__}: {e}")
