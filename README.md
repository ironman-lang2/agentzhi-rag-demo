# AgentZhi RAG Demo

[![Demo](https://img.shields.io/badge/Live_Demo-agentzhi.tishen.de5.net-blue)](https://agentzhi.tishen.de5.net)
[![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green)]()
[![LangChain](https://img.shields.io/badge/LangChain-v0.2-1C3C3C?logo=langchain)](https://langchain.com)
[![FastAPI](https://img.shields.io/badge/FastAPI-v0.111-009688?logo=fastapi)](https://fastapi.tiangolo.com)

> 基于 RAG（检索增强生成）的企业知识库 AI 问答系统 · 求职作品 Demo  
> 上传你的文档 → 语义切分 → 向量检索 → AI 精准回答，带来源引用  
> 🌐 **在线体验**：[agentzhi.tishen.de5.net](https://agentzhi.tishen.de5.net)

---

## 功能亮点

### 🤖 核心能力

| 功能 | 说明 |
|------|------|
| 📄 多格式上传 | PDF / TXT / Markdown，拖拽上传，单文件 ≤20MB |
| ✂️ 智能分块 | SemanticChunker 语义分块优先，失败自动降级递归分块 |
| 🔍 分层检索 | 自动识别问题类型（总结类 k=10 / 细节类 k=4），准确回答 |
| 💬 多轮对话 | condense_question 指代消解 + 对话历史持久化，支持追问 |
| 🗂 文档选择器 | 多文档场景下可选择「全部」或指定文档检索 |
| 🏷️ 来源引用 | 每句回答标注文件名 + 页码 + 原文片段 |
| 🔒 设备隔离 | 每客户端独立向量库，数据互不可见 |
| ⚡ 流式输出 | SSE 逐字实时渲染，Markdown 富文本显示 |
| 💡 追问推荐 | 每次回答后自动生成 3 个相关追问 |
| ❓ 动态示例 | 根据文档内容智能生成 4 个示例问题 |

### 🎨 用户体验

- **白色商务风 UI**：简洁专业，单文件纯静态前端
- **📋 一键复制**：hover 显示复制按钮，点击复制回答
- **🗑 单文件管理**：可单独删除某个文档，自动从向量库移除
- **📊 实时状态**：文件列表、设备 ID、问答状态栏

---

## 快速启动

### 前置条件

- Python 3.12+
- DeepSeek API Key（[获取地址](https://platform.deepseek.com)）

### 1. 配置环境

```bash
cd backend
cp .env.example .env
# 编辑 .env，填入你的 DeepSeek API Key
```

`.env` 示例：

```env
OPENAI_API_KEY=sk-your-deepseek-key
OPENAI_API_BASE=https://api.deepseek.com/v1
CHAT_MODEL=deepseek-chat
EMBED_MODEL=local
```

> `EMBED_MODEL=local` 使用 BAAI/bge-small-zh-v1.5 本地推理，**免费，无需额外 API Key**。

### 2. 安装依赖

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 3. 启动服务

```bash
cd backend && python main.py
```

浏览器打开 → `http://localhost:8766`

---

## 技术架构

```
┌─────────────────────────────────────────────────┐
│                   用户浏览器                       │
│         纯 HTML/CSS/JS（零框架依赖）               │
└─────────────────┬───────────────────────────────┘
                  │ HTTP/SSE
┌─────────────────▼───────────────────────────────┐
│              FastAPI 后端（8766）                  │
│  ┌──────────┐  ┌────────────┐  ┌─────────────┐  │
│  │ Upload   │  │   Chat     │  │ Suggestions │  │
│  ├──────────┤  ├────────────┤  └─────────────┘  │
│  │ PDF Load │  │ Condense   │                    │
│  │ Semantic │  │  Question  │                    │
│  │ Chunking │  │ Retrieve   │   ┌───────────┐   │
│  │→VectorDB│  │  k=4/10    │   │ Follow Up │   │
│  └──────────┘  │  Generate  │   └───────────┘   │
│                │  SSE Stream │                    │
│                └────────────┘                    │
└─────────────────┬───────────────────────────────┘
                  │
    ┌─────────────┼─────────────┐
    ▼             ▼             ▼
┌────────┐  ┌──────────┐  ┌──────────┐
│ChromaDB│  │DeepSeek  │  │BAAI/bge │
│向量存储 │  │Chat API  │  │本地Embed │
└────────┘  └──────────┘  └──────────┘
```

### 技术栈

| 层级 | 技术 |
|------|------|
| 后端框架 | FastAPI |
| RAG 框架 | LangChain + langchain-classic |
| 向量数据库 | ChromaDB（本地持久化） |
| LLM 对话 | DeepSeek Chat（OpenAI 兼容 API） |
| Embedding | BAAI/bge-small-zh-v1.5（本地 CPU 推理） |
| 文档加载 | PyPDFLoader / TextLoader |
| 语义分块 | langchain-experimental SemanticChunker |
| 前后端通信 | REST + SSE（流式输出） |
| 前端 | 纯 HTML/CSS/JS，marked.js 渲染 Markdown |

### 查询处理流程

```
用户问题
  │
  ├─ 总结类？（关键词匹配）
  │   ├─ 是 → k=10 检索 → 结构化 Summary Prompt → SSE 流式
  │   └─ 否 → condense_question（多轮指代消解）→ k=4 检索 → SSE 流式
  │
  ├─ 文档过滤？（选择了特定文档）
  │   └─ ChromaDB where={"file_id": "xxx"}
  │
  ├─ 流式逐字输出 → 前端实时渲染（Markdown）
  ├─ 追问生成（LLM 生成 3 个相关追问）
  └─ 来源标注（文件名 + 页码 + 原文片段）
```

---

## 目录结构

```
agenttingdemo/
├── backend/
│   ├── main.py              # FastAPI 主入口（含全部 API）
│   ├── requirements.txt     # Python 依赖
│   └── .env.example         # 环境变量模板
├── frontend/
│   └── index.html           # 完整前端（单文件，零框架）
├── .gitignore
└── README.md
```

---

## 设计决策

| 决策 | 选择 | 理由 |
|------|------|------|
| 前端 | 纯 HTML/CSS/JS | 求职 Demo 轻量展示，无构建工具负担 |
| Embedding | 本地 BAAI/bge | 免费、离线可用、中文友好 |
| 分层检索 | k=4/10 | 总结类多取 + 好 prompt，避免层级索引的复杂度 |
| 多轮对话 | condense_question | 指代消解后再检索，不浪费 LLM 调用做路由判断 |
| 流式输出 | SSE | 比 WebSocket 轻量，浏览器原生支持 |
| 部署 | Cloudflare Tunnel | 无需公网 IP/端口转发，免费内网穿透 |

---

## API 接口

| 方法 | 路径 | 说明 |
|------|------|------|
| `GET` | `/api/health` | 健康检查 |
| `POST` | `/api/upload` | 上传文档（PDF/TXT/MD） |
| `POST` | `/api/chat` | 问答（SSE 流式响应） |
| `GET` | `/api/suggestions` | 动态示例问题 |
| `GET` | `/api/files` | 文件列表 |
| `DELETE` | `/api/files/{id}` | 删除指定文件 |
| `DELETE` | `/api/reset` | 清空知识库 |

所有接口需携带 `X-Device-ID` Header（设备隔离）。

---

## License

MIT

---

📩 **求职方向**：AI Agent / RAG / LLM 应用开发  
🏗️ **作者**：AgentZhi（李英志）
