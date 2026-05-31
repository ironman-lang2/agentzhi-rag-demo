"""
AgentZhi RAG Demo — 企业知识库 AI 问答
支持：设备隔离、文档来源追踪、单文件删除、流式响应
"""
import os
import uuid
import json
import shutil
import time
import asyncio
from pathlib import Path
from typing import List, Optional
from collections import defaultdict

from fastapi import FastAPI, UploadFile, File, HTTPException, Header, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse, StreamingResponse
from pydantic import BaseModel
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_classic.memory import ConversationBufferMemory

load_dotenv()

# DeepSeek API 是国内服务，不需要代理；清除代理环境变量避免连接失败
for _proxy_key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_proxy_key, None)

app = FastAPI(title="AgentZhi RAG Demo", version="2.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)
CHROMA_DIR = Path("chroma_db")
CHROMA_DIR.mkdir(exist_ok=True)
META_DIR = Path("meta")
META_DIR.mkdir(exist_ok=True)

# ── 限制 ──
MAX_FILE_SIZE = 20 * 1024 * 1024  # 20MB
ALLOWED_SUFFIXES = {".pdf", ".txt", ".md"}

# ── 每设备状态 ──
# device_states[device_id] = { vectorstore, qa_chain, files, chat_history }
device_states: dict = {}
embeddings_cache = None

# ── 模型配置 ──
API_BASE   = os.getenv("OPENAI_API_BASE",  "https://api.deepseek.com/v1")
API_KEY    = os.getenv("OPENAI_API_KEY",   "")
CHAT_MODEL = os.getenv("CHAT_MODEL",       "deepseek-chat")
EMBED_MODEL = os.getenv("EMBED_MODEL",     "local")


def get_device_id(x_device_id: Optional[str] = None) -> str:
    """从 Header 提取设备 ID，无效则拒绝"""
    if not x_device_id or len(x_device_id) < 8:
        raise HTTPException(400, "缺少设备标识，请刷新页面重试")
    # 只允许字母数字和横线
    if not all(c.isalnum() or c in "-_" for c in x_device_id):
        raise HTTPException(400, "设备标识格式无效")
    return x_device_id


def get_device_state(device_id: str) -> dict:
    """获取或创建设备状态，从 JSON 恢复文件列表和聊天历史"""
    if device_id not in device_states:
        files = _load_meta(device_id)
        history = _load_history(device_id)
        device_states[device_id] = {
            "vectorstore": None,
            "qa_chain": None,
            "files": files,
            "chat_history": history,
        }
    return device_states[device_id]


def _meta_path(device_id: str) -> Path:
    return META_DIR / f"{device_id}.json"


def _save_meta(device_id: str, files: list):
    """持久化文件列表到 JSON"""
    p = _meta_path(device_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(files, f, ensure_ascii=False, indent=2)


def _load_meta(device_id: str) -> list:
    """从 JSON 恢复文件列表"""
    p = _meta_path(device_id)
    if p.exists():
        try:
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return []


def get_embeddings():
    """Embedding 单例"""
    global embeddings_cache
    if embeddings_cache is not None:
        return embeddings_cache
    if EMBED_MODEL == "local":
        from langchain_community.embeddings import HuggingFaceEmbeddings
        embeddings_cache = HuggingFaceEmbeddings(
            model_name="BAAI/bge-small-zh-v1.5",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    else:
        from langchain_openai import OpenAIEmbeddings
        embeddings_cache = OpenAIEmbeddings(
            openai_api_base=API_BASE,
            openai_api_key=API_KEY,
            model=EMBED_MODEL,
        )
    return embeddings_cache


# ── 查询意图分类 ──────────────────────────────────────────
SUMMARY_KEYWORDS = [
    "总结", "概括", "概述", "归纳", "提炼", "全文", "整体",
    "主要内容", "核心内容", "讲了什么", "全貌", "大纲", "框架",
    "总结一下", "概述一下", "归纳一下",
]
def is_summary_query(question: str) -> bool:
    """检测是否为总结类查询"""
    q = question.lower().strip()
    for kw in SUMMARY_KEYWORDS:
        if kw in q:
            return True
    return False

# ── 聊天历史持久化 ─────────────────────────────────────────
def _history_path(device_id: str) -> Path:
    return META_DIR / f"{device_id}_history.json"

def _save_history(device_id: str, history: list):
    """保存聊天历史到磁盘"""
    p = _history_path(device_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    # 只保存最近 20 轮
    recent = history[-20:] if len(history) > 20 else history
    with open(p, "w", encoding="utf-8") as f:
        json.dump(recent, f, ensure_ascii=False, indent=2)

def _load_history(device_id: str) -> list:
    """从磁盘加载聊天历史"""
    p = _history_path(device_id)
    if p.exists():
        try:
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return []

# ── 切片策略（Semantic Chunking + Recursive 降级）──────────
CHUNK_STRATEGY = os.getenv("CHUNK_STRATEGY", "semantic")  # "semantic" | "recursive"


def split_documents(docs, emb):
    """智能切片：优先语义分块，失败则降级为递归分块"""
    if CHUNK_STRATEGY == "semantic":
        try:
            semantic_splitter = SemanticChunker(
                embeddings=emb,
                breakpoint_threshold_type="percentile",
                breakpoint_threshold_amount=75,
            )
            chunks = semantic_splitter.split_documents(docs)
            # 过滤过短的 chunk（< 50 字符通常无检索价值）
            chunks = [c for c in chunks if len(c.page_content.strip()) >= 50]
            if chunks:
                print(f"  [Semantic Chunking] 生成 {len(chunks)} 个语义块")
                return chunks
            print("  [Semantic Chunking] 无有效块，降级为递归分块")
        except Exception as e:
            print(f"  [Semantic Chunking] 失败: {e}，降级为递归分块")

    # 降级方案：递归字符分块（中文优化分隔符）
    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=80,
        separators=["\n\n", "\n", "。", "！", "？", ". ", " ", ""],
    )
    chunks = recursive_splitter.split_documents(docs)
    print(f"  [Recursive Chunking] 生成 {len(chunks)} 个文本块")
    return chunks


def get_or_create_vectorstore(device_id: str):
    """获取已有 vectorstore 或从持久化目录加载"""
    state = get_device_state(device_id)
    if state["vectorstore"] is not None:
        return state["vectorstore"]

    emb = get_embeddings()
    # 尝试从持久化目录加载
    device_chroma = CHROMA_DIR / device_id
    if device_chroma.exists() and any(device_chroma.iterdir()):
        try:
            vs = Chroma(
                collection_name=f"device_{device_id}",
                persist_directory=str(device_chroma),
                embedding_function=emb,
            )
            if vs._collection.count() > 0:
                state["vectorstore"] = vs
                return vs
        except Exception:
            pass
    return None


def build_qa_chain(vs, chat_history=None):
    # DeepSeek API 是国内服务，顶部已清除代理环境变量，此处直接创建即可
    llm = ChatOpenAI(
        openai_api_base=API_BASE,
        openai_api_key=API_KEY,
        model_name=CHAT_MODEL,
        temperature=0.2,
        streaming=True,
    )
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer",
    )
    # 加载已有聊天历史到 memory
    if chat_history:
        for msg in chat_history:
            if msg["role"] == "user":
                memory.chat_memory.add_user_message(msg["content"])
            elif msg["role"] == "assistant":
                memory.chat_memory.add_ai_message(msg["content"])
    return ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vs.as_retriever(search_kwargs={"k": 4}),
        memory=memory,
        return_source_documents=True,
        verbose=False,
    )


# ── 上传文档 ──────────────────────────────────────────────
class UploadResponse(BaseModel):
    success: bool
    filename: str
    file_id: str
    chunks: int
    message: str


@app.post("/api/upload", response_model=UploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    x_device_id: Optional[str] = Header(None),
):
    device_id = get_device_id(x_device_id)
    state = get_device_state(device_id)

    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(400, f"不支持的格式：{suffix}，请上传 PDF / TXT / MD 文件")

    # 读取内容并检查大小
    content = await file.read()
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(400, f"文件过大（{len(content)//1024//1024}MB），上限 20MB")

    try:
        file_id = uuid.uuid4().hex[:8]
        device_upload = UPLOAD_DIR / device_id
        device_upload.mkdir(parents=True, exist_ok=True)
        save_path = device_upload / f"{file_id}_{file.filename}"
        with open(save_path, "wb") as f:
            f.write(content)

        # 加载 & 切分
        if suffix == ".pdf":
            loader = PyPDFLoader(str(save_path))
        else:
            loader = TextLoader(str(save_path), encoding="utf-8")

        docs = loader.load()
        # 给每个 chunk 打上设备 ID 和文件 ID 元数据
        for doc in docs:
            doc.metadata["device_id"] = device_id
            doc.metadata["file_id"] = file_id
            doc.metadata["filename"] = file.filename

        emb = get_embeddings()
        chunks = split_documents(docs, emb)

        device_chroma = CHROMA_DIR / device_id
        device_chroma.mkdir(parents=True, exist_ok=True)

        vs = get_or_create_vectorstore(device_id)
        if vs is None:
            vs = Chroma.from_documents(
                chunks, emb,
                collection_name=f"device_{device_id}",
                persist_directory=str(device_chroma),
            )
        else:
            vs.add_documents(chunks)

        state["vectorstore"] = vs
        if state["qa_chain"] is None:
            state["qa_chain"] = build_qa_chain(vs, state.get("chat_history", []))
        state["files"].append({
            "name": file.filename,
            "file_id": file_id,
            "chunks": len(chunks),
            "size": len(content),
            "upload_time": time.strftime("%H:%M"),
        })
        _save_meta(device_id, state["files"])

        return UploadResponse(
            success=True,
            filename=file.filename,
            file_id=file_id,
            chunks=len(chunks),
            message=f"成功导入 {len(chunks)} 个文本块，可以开始提问了",
        )
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(500, f"处理文档失败：{type(e).__name__}: {str(e)}")


# ── 动态示例问题 ──────────────────────────────────────────
@app.get("/api/suggestions")
async def get_suggestions(x_device_id: Optional[str] = Header(None)):
    """根据已上传文档生成动态示例问题（多位置采样 + 结构感知）"""
    device_id = get_device_id(x_device_id)
    state = get_device_state(device_id)
    vs = state.get("vectorstore")
    files = state.get("files", [])

    if vs is None or not files:
        return {"questions": [
            "这份文档的主要内容是什么？",
            "帮我总结一下关键信息",
            "有哪些重要的数据或指标？",
            "这份文件的结论是什么？",
        ]}

    try:
        total_chunks = vs._collection.count()
        if total_chunks == 0:
            return {"questions": [
                "这份文档的主要内容是什么？",
                "帮我总结一下关键信息",
                "有哪些重要的数据或指标？",
                "这份文件的结论是什么？",
            ]}

        # ── 1. 提取文档结构（文件名 + 尝试取标题） ──
        structure_lines = []
        file_names = [f.get("name", "未知文档") for f in files]
        structure_lines.append(f"知识库包含 {len(files)} 个文档：{', '.join(file_names)}")

        # 尝试用特定查询取各文档的起始 chunk（含标题概率高）
        for f in files:
            try:
                start_docs = vs.similarity_search("文档标题 章节 目录", k=1,
                    filter={"file_id": f["file_id"]})
                if start_docs:
                    snippet = start_docs[0].page_content[:200].strip()
                    # 尝试提取类似标题的行
                    for line in snippet.split("\n"):
                        line = line.strip()
                        if line and (line.startswith("#") or line.startswith("第") or len(line) < 80):
                            structure_lines.append(f"  [{f['name']}] {line}")
            except Exception:
                pass

        structure_text = "\n".join(structure_lines[:20])

        # ── 2. 多位置采样：从前/中/后各取代表性内容 ──
        samples = []
        positions = ["文档开头 概述 引言", "核心内容 主要章节", "结论 总结 结尾"]
        for pos_query in positions:
            try:
                docs = vs.similarity_search(pos_query, k=2)
                for d in docs:
                    text = d.page_content[:500].strip()
                    fname = d.metadata.get("filename", "")
                    if text and text not in samples:
                        samples.append(f"[{fname}] {text}")
            except Exception:
                pass

        # 去重并限制总长度
        seen = set()
        unique_samples = []
        for s in samples:
            key = s[:60]
            if key not in seen:
                seen.add(key)
                unique_samples.append(s)
        sample_text = "\n\n---\n\n".join(unique_samples[:6])[:4000]

        # ── 3. LLM 生成多样化问题 ──
        llm = ChatOpenAI(
            openai_api_base=API_BASE,
            openai_api_key=API_KEY,
            model_name=CHAT_MODEL,
            temperature=0.7,
            max_tokens=250,
        )
        prompt = (
            f"你是一个知识库助手。根据以下文档的结构和内容片段，"
            f"生成 4 个用户可能想问的问题。\n"
            f"要求：\n"
            f"- 问题要多样化，覆盖不同文档和不同角度\n"
            f"- 包括：总结概括类、细节追问类、数据提取类、对比分析类等\n"
            f"- 每行一个问题，不要编号和前缀\n\n"
            f"文档结构：\n{structure_text}\n\n"
            f"内容片段：\n{sample_text[:3500]}\n\n"
            f"问题："
        )
        result = llm.invoke(prompt)
        lines = [
            l.strip().lstrip("0123456789.、-* ").strip()
            for l in result.content.strip().split("\n")
            if l.strip() and len(l.strip()) > 8
        ]
        questions = lines[:4] if len(lines) >= 3 else [
            "这份文档的主要内容是什么？",
            "帮我总结一下关键信息",
            "有哪些重要的数据或指标？",
            "这份文件的结论是什么？",
        ]
        # 不足 4 个时用默认补足
        defaults = ["帮我总结一下关键信息", "有哪些重要的数据或指标？", "这份文件的结论是什么？"]
        while len(questions) < 4 and defaults:
            q = defaults.pop(0)
            if q not in questions:
                questions.append(q)

        return {"questions": questions}
    except Exception as e:
        print(f"  [Suggestions] 生成失败: {e}")
        import traceback; traceback.print_exc()
        return {"questions": [
            "这份文档的主要内容是什么？",
            "帮我总结一下关键信息",
            "有哪些重要的数据或指标？",
            "这份文件的结论是什么？",
        ]}


# ── 问答（流式） ──────────────────────────────────────────
class ChatRequest(BaseModel):
    question: str
    file_id: Optional[str] = None  # 可选，指定只检索某个文档


class Source(BaseModel):
    filename: str
    page: int
    snippet: str


class ChatResponse(BaseModel):
    answer: str
    sources: List[Source]
    follow_ups: List[str] = []


# ── 追问生成 ──────────────────────────────────────────────
async def generate_follow_ups(question: str, answer: str) -> List[str]:
    """基于当前问答生成 3 个自然追问"""
    try:
        llm = ChatOpenAI(
            openai_api_base=API_BASE,
            openai_api_key=API_KEY,
            model_name=CHAT_MODEL,
            temperature=0.7,
            max_tokens=120,
        )
        # 截取答案前 500 字避免 token 过多
        short_answer = answer[:500] if len(answer) > 500 else answer
        prompt = (
            f"基于以下问答，生成 3 个用户可能接着追问的问题。"
            f"问题要简短、自然、有递进关系。每行一个，不要编号。\n\n"
            f"用户：{question[:100]}\n助手：{short_answer}\n\n追问："
        )
        result = await asyncio.wait_for(llm.ainvoke(prompt), timeout=15.0)
        lines = [
            l.strip().lstrip("0123456789.、-* ").strip()
            for l in result.content.strip().split("\n")
            if l.strip() and len(l.strip()) > 4
        ]
        return lines[:3]
    except Exception as e:
        print(f"  [FollowUps] 生成失败: {e}")
        return []


@app.post("/api/chat")
async def chat(
    req: ChatRequest,
    x_device_id: Optional[str] = Header(None),
):
    device_id = get_device_id(x_device_id)
    state = get_device_state(device_id)

    if state["qa_chain"] is None:
        raise HTTPException(400, "请先上传文档再提问")

    async def stream():
        try:
            summary_mode = is_summary_query(req.question)
            vs = state["vectorstore"]
            chain = state["qa_chain"]

            # ── 文档过滤 ──
            search_kwargs = {"k": 4}
            if req.file_id:
                search_kwargs["filter"] = {"file_id": req.file_id}

            if summary_mode:
                # ── 总结类：检索 + 流式生成 ──
                search_kwargs["k"] = 10
                docs = vs.similarity_search(req.question, **search_kwargs)
                context = "\n\n---\n\n".join([
                    f"[片段 {i+1}]\n{d.page_content}" for i, d in enumerate(docs)
                ])
                prompt = (
                    "你是一个专业的文档分析助手。请基于以下文档内容，"
                    "生成一份结构化的总结。要求：\n"
                    "1. 先用一句话概括整体主题\n"
                    "2. 然后分点列出关键内容（至少 3 点）\n"
                    "3. 最后给出核心结论或要点\n"
                    "如果文档内容不足以全面总结，请诚实说明覆盖范围。\n\n"
                    f"文档内容：\n{context}\n\n"
                    f"用户问题：{req.question}\n\n总结："
                )
                stream_llm = ChatOpenAI(
                    openai_api_base=API_BASE, openai_api_key=API_KEY,
                    model_name=CHAT_MODEL, temperature=0.2, streaming=True,
                )
                full_answer = ""
                async for chunk in stream_llm.astream(prompt):
                    token = chunk.content if hasattr(chunk, 'content') else str(chunk)
                    if token:
                        full_answer += token
                        yield f"data: {json.dumps({'t': token})}\n\n"
                source_docs = docs
                chain.memory.chat_memory.add_user_message(req.question)
                chain.memory.chat_memory.add_ai_message(full_answer)
            else:
                # ── 细节类：condense_question → 检索 → 流式生成 ──
                # 用 chain 的 question_generator 压缩历史+当前问题
                if chain.memory.chat_memory.messages:
                    try:
                        standalone_result = chain.question_generator.invoke({
                            "chat_history": chain.memory.chat_memory.messages,
                            "question": req.question,
                        })
                        standalone_q = standalone_result.get("text", "").strip() or req.question
                    except Exception:
                        standalone_q = req.question
                else:
                    standalone_q = req.question

                chain.retriever.search_kwargs = search_kwargs
                docs = chain.retriever.invoke(standalone_q)

                context_parts = [d.page_content for d in docs]
                context = "\n\n---\n\n".join([f"[相关段落]\n{c}" for c in context_parts])

                # 构造对话上下文
                history_text = ""
                for msg in chain.memory.chat_memory.messages[-6:]:
                    role = "用户" if msg.type == "human" else "助手"
                    history_text += f"{role}: {msg.content}\n"

                prompt = (
                    "你是一个专业的知识库助手，基于文档内容回答问题。"
                    "如果文档中有相关信息，请准确引用；如果没有，请明确说明。\n\n"
                    f"{'对话历史：\n' + history_text if history_text else ''}"
                    f"文档内容：\n{context}\n\n"
                    f"用户问题：{req.question}\n\n回答："
                )

                stream_llm = ChatOpenAI(
                    openai_api_base=API_BASE, openai_api_key=API_KEY,
                    model_name=CHAT_MODEL, temperature=0.2, streaming=True,
                )
                full_answer = ""
                async for chunk in stream_llm.astream(prompt):
                    token = chunk.content if hasattr(chunk, 'content') else str(chunk)
                    if token:
                        full_answer += token
                        yield f"data: {json.dumps({'t': token})}\n\n"
                source_docs = docs
                chain.memory.chat_memory.add_user_message(req.question)
                chain.memory.chat_memory.add_ai_message(full_answer)

            # ── 去重来源 ──
            seen = set()
            sources = []
            for doc in source_docs[:6]:
                fname = doc.metadata.get("filename", "未知文档")
                page = doc.metadata.get("page", 0)
                key = f"{fname}:{page}"
                if key in seen:
                    continue
                seen.add(key)
                snippet = doc.page_content[:120].replace("\n", " ")
                sources.append({"filename": fname, "page": page + 1, "snippet": snippet})

            # ── 持久化 ──
            state["chat_history"].append({"role": "user", "content": req.question})
            state["chat_history"].append({"role": "assistant", "content": full_answer})
            _save_history(device_id, state["chat_history"])

            # ── 追问推荐 ──
            follow_ups = await generate_follow_ups(req.question, full_answer)

            # ── 发送结束事件 ──
            yield f"data: {json.dumps({'t': '__DONE__', 'sources': sources, 'follow_ups': follow_ups}, ensure_ascii=False)}\n\n"

        except Exception as e:
            import traceback
            traceback.print_exc()
            yield f"data: {json.dumps({'t': '__ERROR__', 'msg': f'{type(e).__name__}: {str(e)}'}, ensure_ascii=False)}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")


# ── 文件列表 ──────────────────────────────────────────────
@app.get("/api/files")
async def list_files(x_device_id: Optional[str] = Header(None)):
    device_id = get_device_id(x_device_id)
    state = get_device_state(device_id)
    return {"files": state["files"]}


# ── 删除单个文件 ──────────────────────────────────────────
@app.delete("/api/files/{file_id}")
async def delete_file(
    file_id: str,
    x_device_id: Optional[str] = Header(None),
):
    device_id = get_device_id(x_device_id)
    state = get_device_state(device_id)

    # 找到文件
    target = None
    for f in state["files"]:
        if f["file_id"] == file_id:
            target = f
            break
    if not target:
        raise HTTPException(404, "文件不存在")

    # 删除物理文件
    device_upload = UPLOAD_DIR / device_id
    if device_upload.exists():
        for f in device_upload.iterdir():
            if f.name.startswith(file_id + "_"):
                f.unlink()
                break

    # 从 ChromaDB 删除该文件的所有 chunks（通过 metadata filter）
    vs = state.get("vectorstore")
    if vs is not None:
        try:
            vs._collection.delete(where={"file_id": file_id})
        except Exception:
            pass

    # 从列表移除
    state["files"] = [f for f in state["files"] if f["file_id"] != file_id]
    _save_meta(device_id, state["files"])

    # 如果无剩余文件，清空 chain 和 vectorstore
    if not state["files"] or vs is None or vs._collection.count() == 0:
        state["qa_chain"] = None
        state["vectorstore"] = None

    return {"message": f"已删除 {target['name']}", "remaining": len(state["files"])}


# ── 清空知识库 ────────────────────────────────────────────
@app.delete("/api/reset")
async def reset(x_device_id: Optional[str] = Header(None)):
    device_id = get_device_id(x_device_id)
    state = get_device_state(device_id)

    state["vectorstore"] = None
    state["qa_chain"] = None
    state["files"] = []
    state["chat_history"] = []

    # 删除设备的 ChromaDB
    device_chroma = CHROMA_DIR / device_id
    if device_chroma.exists():
        shutil.rmtree(device_chroma)

    # 删除设备的上传文件
    device_upload = UPLOAD_DIR / device_id
    if device_upload.exists():
        shutil.rmtree(device_upload)

    # 删除 meta
    meta_file = _meta_path(device_id)
    if meta_file.exists():
        meta_file.unlink()
    # 删除聊天历史
    history_file = _history_path(device_id)
    if history_file.exists():
        history_file.unlink()

    return {"message": "知识库已清空"}


# ── 健康检查 ──────────────────────────────────────────────
@app.get("/api/health")
async def health():
    total_devices = len(device_states)
    total_files = sum(len(s["files"]) for s in device_states.values())
    return {
        "status": "ok",
        "version": "2.1.0",
        "devices": total_devices,
        "total_files": total_files,
    }


# ── 静态文件（前端） ──────────────────────────────────────
frontend_path = Path(__file__).parent.parent / "frontend"
if frontend_path.exists():
    app.mount("/", StaticFiles(directory=str(frontend_path), html=True), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8766, reload=True)
