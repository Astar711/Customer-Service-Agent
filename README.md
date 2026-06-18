# 客服RAG智能体 — 运动控制队

面向产品客服场景的 RAG 智能问答系统，支持**纯文本**和**多模态（图片+文本）**两种输入模式。

## 系统运行流程

### 纯文本问题

```
用户输入文字
    ↓
Pipeline（顺序执行）
  LanguageDetector     → 判语言（中文/英文）
  QuestionNormalizer   → 引号归一化、全角半角
  FullQuestionClassifier → 判"product"还是"other"
  ProductRouter        → 关键词+覆盖表→匹配知识库文件名
    ↓
问题路由
  ├── product → RAG检索
  │     ├── 向量检索 top-50（Chroma + DashScope embedding）
  │     ├── BM25 检索 top-50（jieba 分词）
  │     ├── RRF 融合（k=60）
  │     ├── bge-reranker-v2-m3 重排序 → top-3
  │     ├── 上下文补全（±1块，h1 章节边界过滤）
  │     ├── 组装块框架 context → 填入 rag_summarize.txt
  │     └── qwen3.6-max-preview 生成回答
  └── other → 通识 Agent（无 RAG）
    ↓
硬代码后处理：<PIC:ImageID> → <PIC> + 尾数组
    ↓
输出："回答正文<PIC>正文, [\"id1\",\"id2\"]"
```

### 含图片问题

```
用户上传图片+文字
    ↓
Pipeline → ProductRouter → file_filter + question_type
    ↓
  ├── product → RAG检索（同文本链路）→ ±1补全 → RAG prompt
  │                                       → qwen3.7-plus（MultiModalConversation）
  └── other  → vision_simple.txt → qwen3.7-plus（同上）
    ↓
硬代码后处理（同文本）
```

## 项目结构

```
Customer-Service-Agent/
├── agent/                     # 核心智能体
│   ├── react_agent.py         # 主Agent：Pipeline编排 + 问题路由
│   └── pipeline/              # Pipeline组件
│       ├── language_detector.py         # 语言检测
│       ├── question_normalizer.py       # 问题归一化
│       ├── full_question_classifier.py  # 问题分类（产品/通识）
│       └── product_router.py           # 产品路由（关键词+覆盖表）
├── rag/                       # RAG服务
│   ├── rag_service.py         # 双路检索+RRF+Reranker+LLM总结
│   ├── vector_store.py        # 向量存储（按h1/h2/h3分块）
│   └── bm25_retriever.py      # BM25关键词检索（jieba分词）
├── model/                     # 模型工厂
│   └── factory.py             # 文本模型+多模态模型+embedding
├── service/                   # 业务服务
│   └── chat_service.py        # 聊天服务入口（文本/多模态路由）
├── api/                       # API层
│   └── main.py                # FastAPI应用（/chat, /health）
├── app/                       # Web界面
│   └── streamlit_app.py       # Streamlit聊天界面
├── prompts/                   # 提示词模板
│   ├── rag_summarize.txt      # 中文产品问题
│   ├── rag_summarize_en.txt   # 英文产品问题
│   ├── vision_simple.txt      # 中文纯图片问题
│   ├── vision_simple_en.txt   # 英文纯图片问题
│   ├── eval_answer.txt        # 中文评分
│   ├── eval_answer_en.txt     # 英文评分
│   ├── eval_multidim.txt      # 多维度评分
│   └── rag_fallback.txt       # 资料不足降级
├── scripts/                   # 脚本工具
│   ├── batch_answer_questions.py  # 批量回答（支持--ids/--debug/--eval/--quiet）
│   └── eval_output.py             # 评估已有输出
├── tests/                     # 测试
│   └── test_multimodal.py     # 多模态API连通性测试
├── data/                      # 知识库（.md/.txt/.pdf）+ 插图
├── config/                    # 配置文件
│   ├── chroma.yml             # Chroma向量库配置
│   └── rag.yml                # LLM模型+embedding+API配置
├── utils/                     # 工具函数
└── logs/                      # 日志
```

## 安装与启动

### 安装依赖

```bash
pip install -r requirements.txt
```

### GPU加速（Reranker，可选）

```bash
pip uninstall torch torchvision torchaudio -y
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 1. 构建知识库

```bash
rm -rf chroma_db/ md5.text
python -m rag.vector_store
```

### 2. 启动API服务

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

### 3. 启动Web界面

```bash
streamlit run app/streamlit_app.py
```

### 4. 批量回答问题

```bash
# 基本用法（前100题）
python scripts/batch_answer_questions.py

# 指定ID
python scripts/batch_answer_questions.py --ids 65,66,67

# 调试模式（单文件含prompt）
python scripts/batch_answer_questions.py --debug --ids 65,66,67

# 评分模式（LLM打分1-5）
python scripts/batch_answer_questions.py --eval --ids 65,66,67

# 指定范围+静默
python scripts/batch_answer_questions.py --quiet --start 200 --limit 150

# 处理全部350题
python scripts/batch_answer_questions.py --quiet --limit 350
```

### 5. 评估已有输出

```bash
python scripts/eval_output.py output_20260618_125939
```

### 6. 测试多模态API

```bash
python tests/test_multimodal.py
```

## API接口

### POST /chat

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| question | string | 是 | 用户问题 |
| images | array | 否 | Base64图片列表（data:image/xxx;base64,...） |
| session_id | string | 否 | 会话ID，不传自动生成 |

```bash
curl -X POST "http://127.0.0.1:8000/chat" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer test-token" \
  -d '{"question":"如何清洁空调滤网？"}'
```

## RAG检索策略

| 阶段 | 说明 |
|------|------|
| 向量检索 | Chroma similarity_search top-50，按语言+产品过滤 |
| BM25检索 | jieba分词+BM25Okapi top-50，同条件过滤 |
| RRF融合 | k=60，双向合并去重 |
| Reranker | bge-reranker-v2-m3 全量重排，sigmoid评分 |
| Top-K | 取top-3 |
| 上下文补全 | 每个top块±1邻居，h1章节边界过滤，按chunk_id排序 |
| LLM总结 | 块框架包裹+内联`<PIC:ImageID>`→硬代码提取为`<PIC>`+尾数组 |

## 图片处理架构

```
参考资料：<PIC:Manual16_9>
    ↓ LLM原样保留
回答内容：步骤1<PIC:Manual16_9>步骤2<PIC:Manual16_10>
    ↓ 硬代码解析（_normalize_pic_output）
最终输出：步骤1<PIC>步骤2<PIC>, ["Manual16_9","Manual16_10"]
```

LLM只负责保留`<PIC:ImageID>`标记，不负责选图、不负责拼数组。图片ID提取、校验、去重、数组生成全部由硬代码完成。

## 产品路由

- **关键词匹配**：`PRODUCT_KEYWORD_MAP`（~180条中英文映射）
- **覆盖表**：`QUESTION_OVERRIDE_MAP`（~30条特征子串→强制路由到指定手册）
- **短ASCII关键词**：词边界匹配+CJK邻接修正

## 分块策略

Markdown文件按`#` `##` `###`标题层级切分，不做大小限制，不设重叠。每个块携带元数据：file_name、h1/h2/h3、language、image_tags、chunk_id。前缀格式：`【资料来源：《手册名》> h1 > h2 > h3】`。

## 多模态支持

| 模型 | 用途 |
|------|------|
| qwen3.7-max 产品问题 |
| qwen3.7-plus | 含图片问题（MultiModalConversation） |
| text-embedding-v4 | 向量嵌入 |
| bge-reranker-v2-m3 | 本地GPU重排序 |

## 环境变量

| 变量名 | 说明 | 默认值 |
|--------|------|--------|
| DASHSCOPE_API_KEY | 阿里云DashScope API Key | - |
| RERANKER_MODEL_PATH | Reranker模型路径 | ./bge-reanker-v2-m3 |
| HF_ENDPOINT | HuggingFace镜像 | https://hf-mirror.com |
| CHAT_API_BASE_URL | API地址（Streamlit用） | http://127.0.0.1:8000 |
| CHAT_API_TOKEN | API Token | test-token |
