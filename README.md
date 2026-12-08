# 🏔️ 旅游智能问答助手（Travel RAG）

基于 **RAG（检索增强生成）** 的旅游攻略问答 Web 应用：用户在网页提问旅游问题，系统从**本地旅游攻略知识库**检索相关内容，调用大模型生成**有据可依**的回答，**实时流式输出**并附**引用来源**。

- 后端：Python + FastAPI + LangChain + Chroma
- 向量化：本地开源模型 `bge-small-zh-v1.5`（sentence-transformers，无需付费 Embedding API）
- 大模型：DeepSeek API（OpenAI 兼容接口）
- 前端：单文件 HTML + CSS + 原生 JS，零 npm 依赖

## 技术架构

```mermaid
flowchart LR
    A[data/docs/*.md<br>旅游攻略知识库] -->|ingest.py<br>文本切分 500字/50重叠| B[文本块 Chunks]
    B -->|bge-small-zh-v1.5<br>本地向量化| C[(Chroma<br>向量数据库)]
    D[用户提问] --> E[FastAPI 后端]
    E -->|查询向量化| C
    C -->|Top-3 相似检索| F[相关资料片段]
    F --> G[Prompt 组装<br>仅依据资料+引用标注]
    G --> H[DeepSeek API<br>deepseek-chat]
    H -->|SSE 流式| I[前端打字机展示<br>Markdown 渲染 + 引用来源]
```

## 快速开始

### 1. 环境准备

- Python 3.10+
- DeepSeek API Key（[申请地址](https://platform.deepseek.com)）

### 2. 安装依赖

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. 配置环境变量

```bash
# Windows
copy .env.example .env
# Linux / macOS
cp .env.example .env
```

编辑 `.env`，填入你的 API Key：

```
DEEPSEEK_API_KEY=sk-xxxxxxxxxxxxxxxx
```

> **安全说明**：API Key 只从环境变量或 `.env` 读取，绝不写入代码；`.env` 已被 `.gitignore` 忽略。
> 国内网络下载 Embedding 模型默认走 `HF_ENDPOINT=https://hf-mirror.com` 镜像，海外网络可在 `.env` 中改回官方地址。

### 4. 构建知识库

```bash
python ingest.py
```

首次运行会自动下载 bge-small-zh-v1.5 模型（约 100MB），随后完成切分、向量化并写入 Chroma。

### 5. 启动服务

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

浏览器访问 **http://127.0.0.1:8000** 即可开始问答。

## API 说明

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/api/ask` | 常规问答，返回回答 + 引用来源 |
| POST | `/api/ask/stream` | SSE 流式问答（打字机效果） |
| GET | `/api/documents` | 知识库文档清单（标题 / 字数 / 分块数） |
| GET | `/api/health` | 健康检查（模型信息、向量数、文档数） |
| GET | `/` | 前端页面 |

### 请求示例

```bash
curl -X POST http://127.0.0.1:8000/api/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "大理洱海怎么环湖？"}'
```

### 响应示例

```json
{
  "answer": "洱海环湖约130公里，推荐方式如下：[1] ...",
  "sources": [
    {
      "index": 1,
      "document": "大理旅游攻略.md",
      "snippet": "洱海环湖一圈约130公里，可选择租电动车……",
      "score": 0.76
    }
  ],
  "model": "deepseek-chat"
}
```

### SSE 事件格式

```
data: {"type":"sources","sources":[...]}   # 检索结果
data: {"type":"delta","content":"洱海"}     # 逐 token 输出
data: {"type":"delta","content":"环湖"}
data: {"type":"done"}                       # 结束
```

## 项目结构

```
travel-rag/
├── app/
│   ├── main.py              # FastAPI 入口：CORS、统一异常处理、静态文件、启动日志
│   ├── config.py            # pydantic-settings 配置（环境变量 / .env）
│   ├── routers/
│   │   ├── chat.py          # /api/ask、/api/ask/stream
│   │   └── documents.py     # /api/documents、/api/health
│   ├── schemas/chat.py      # Pydantic 请求 / 响应模型
│   └── services/
│       ├── embeddings.py    # 本地 Embedding 懒加载单例
│       ├── vector_store.py  # Chroma 检索（Top-K + 相关度）
│       └── rag_service.py   # Prompt 组装 + DeepSeek 流式/非流式调用
├── ingest.py                # 知识库构建：切分 → 向量化 → 入库 → manifest
├── data/
│   ├── docs/                # 6 篇原创旅游攻略（大理/丽江/香格里拉/西双版纳/昆明/避坑指南）
│   ├── chroma/              # Chroma 持久化数据（gitignore）
│   └── manifest.json        # 文档清单（ingest 生成）
├── static/index.html        # 单文件前端
├── requirements.txt
└── .env.example
```

## 功能特性

- 💬 现代化聊天界面：渐变背景 + 玻璃拟态、Markdown 渲染、流式打字机效果
- 📎 引用溯源：每条回答附引用来源，可展开查看文档名、相关片段与相关度
- 📚 知识库侧边栏：实时展示文档清单与入库统计，健康状态一目了然
- 🛡️ 防幻觉 Prompt：模型仅依据资料回答，资料缺失时明确回复"根据现有资料无法回答"
- 📱 移动端自适应：侧边栏抽屉化、气泡自适应

## 技术亮点

1. **零成本向量化**：Embedding 全部本地完成（bge-small-zh-v1.5 + query 指令前缀），不依赖任何付费 API
2. **SSE 流式输出**：自研事件协议（sources → delta → done），前端 fetch + ReadableStream 手动解析（EventSource 不支持 POST）
3. **懒加载单例**：Embedding 模型与 Chroma 实例线程安全懒加载，健康检查秒回、知识库热更新无需重启
4. **可复现的入库管线**：中文分隔符切分（500 字 / 50 重叠）、幂等全量重建、manifest 统计清单
5. **RAG 边界可控**：提示词强制引用标注 [n] 与"不知道"兜底，检索相关度透明展示
6. **工程规范**：Pydantic 模型校验、统一异常处理（422 字段级错误 / 502 上游错误 / 500 兜底）、配置全部环境变量化

## 界面预览

> 占位：应用运行截图
>
> ![主界面截图](docs/screenshot-main.png)
> ![引用来源截图](docs/screenshot-sources.png)

## 常见问题

**Q：首次问答很慢？** 首次请求需要加载本地 Embedding 模型（约 10-20 秒），之后会常驻内存。

**Q：提示"向量库尚未构建"？** 先运行 `python ingest.py` 完成知识库入库。

**Q：回答"根据现有资料无法回答"？** 这是预期行为——知识库仅收录云南方向攻略，提问超出范围时模型会诚实拒答而不是编造。
