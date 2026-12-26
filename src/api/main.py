# -*- coding: utf-8 -*-
"""
FastAPI 应用主模块
===================
基于 FastAPI 构建药典智能问答 RESTful API。

API 端点：
  POST /api/v1/chat          - 智能问答（支持多轮对话）
  POST /api/v1/chat/stream   - 流式问答（SSE 实时输出）
  GET  /api/v1/search        - 检索查询
  GET  /api/v1/drugs         - 药品列表查询
  GET  /api/v1/graph         - 知识图谱（空查询=全图总览）
  GET  /api/v1/stats         - 系统统计信息
  GET  /api/v1/health        - 健康检查
  GET  /api/v1/sessions      - 会话列表
  POST /api/v1/sessions      - 创建会话
  DELETE /api/v1/sessions/{id} - 删除会话
  GET  /api/v1/memory/facts  - 当前用户长期记忆
  DELETE /api/v1/memory/facts/{id} - 删除一条长期记忆
  POST /api/v1/asr           - 语音转写（X-ASR，不自动问答）
  GET  /docs                 - Swagger UI 文档

启动方式：
  python scripts/run/run_api.py
  或
  uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
"""
import sys
import time
import json
import logging
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Depends, Query, Header, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

# 确保 src 目录在 Python 路径中
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from api.schemas import (
    ChatRequest, ChatResponse, SourceItem,
    SearchRequest, SearchResultItem, SearchResponse,
    DrugListResponse, DrugGraphResponse,
    HealthResponse, StatsResponse,
    SessionCreateResponse, SessionInfo, SessionListResponse,
    ImageSearchResponse, ReferenceImageItem, AsrResponse,
    UserFactItem, UserFactListResponse,
    ErrorResponse,
)
from api.session import SessionManager
from config import ENABLE_MEMORY_PERSIST
from generation.generator import Generator
from retrieval.retriever import Retriever
from indexing.metadata_store import MetadataStore

logger = logging.getLogger(__name__)

# ============================================================
# 工具
# ============================================================

def _body_without_table(content: str, table: Optional[str],
                        drug_name: str = "", section: str = "") -> str:
    """剔除正文中的表格，表格由 table_markdown 字段单独返回。

    表格在切片阶段被拼进了 chunk 正文，接口若同时返回 content 与
    table_markdown，前端无条件渲染会出现两遍。这里统一剥掉，
    让 content 只承载正文，前端「正文 + 表格」各渲染一次即可。

    【处方】这类表格型章节剥表后常只剩首行实体锚点「药名 · 章节」，
    与接口已有的 drug_name/section 字段重复，一并去掉。
    """
    body = content or ""
    if table:
        body = body.replace(table, "")
    body = body.strip()
    if drug_name and section and body == f"{drug_name} · {section}":
        return ""
    return body


# ============================================================
# 全局单例（延迟初始化）
# ============================================================

_generator: Optional[Generator] = None
_session_manager: Optional[SessionManager] = None
_meta_store: Optional[MetadataStore] = None


def get_generator() -> Generator:
    """获取全局 Generator 单例"""
    global _generator
    if _generator is None:
        _generator = Generator()
    return _generator


def get_session_manager() -> SessionManager:
    """获取全局会话管理器"""
    global _session_manager
    if _session_manager is None:
        _session_manager = SessionManager()
    return _session_manager


def get_meta_store() -> MetadataStore:
    """获取全局元数据存储"""
    global _meta_store
    if _meta_store is None:
        _meta_store = MetadataStore()
    return _meta_store


# ============================================================
# FastAPI 应用
# ============================================================

app = FastAPI(
    title="中国药典智能问答系统 API",
    description="""
基于 RAG 架构的《中国药典》2020年版一部智能问答系统。

## 功能
- **智能问答**：基于药典原文的自然语言问答
- **多轮对话**：支持上下文理解和指代消解
- **检索查询**：支持按药品名、章节过滤的精确检索
- **药品列表**：查询药典收录的所有药品
- **知识图谱**：以一味药为中心查看饮片、成方组成等可点击关系

## 技术架构
- 检索：FAISS 向量检索 + BM25 关键词检索 + RRF 融合 + BGE 重排
- 生成：任意 OpenAI 兼容大语言模型（端点与模型由 .env 配置）
- 后处理：引用标注 + 一致性校验 + 用药安全提醒
    """,
    version="1.0.0",
    contact={
        "name": "Chinese Medicine RAG",
    },
)

# CORS 中间件（允许前端跨域访问）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],           # 生产环境应限制为特定域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# 健康检查 & 统计
# ============================================================

@app.get("/api/v1/health", response_model=HealthResponse, tags=["系统"])
async def health_check():
    """健康检查"""
    try:
        gen = get_generator()
        store = get_meta_store()
        return HealthResponse(
            status="ok",
            version="1.0.0",
            model=gen.llm_client.model,
            chunks_count=gen.retriever.vector_index.count(),
            drug_count=len(gen.retriever.query_parser.drug_names),
        )
    except Exception as e:
        logger.error(f"健康检查失败: {e}")
        raise HTTPException(status_code=503, detail=f"服务不可用: {e}")


@app.get("/api/v1/stats", response_model=StatsResponse, tags=["系统"])
async def get_stats():
    """获取系统统计信息"""
    store = get_meta_store()
    stats = store.stats()
    gen = get_generator()
    return StatsResponse(
        total_chunks=stats["total_chunks"],
        total_drugs=stats["total_drugs"],
        by_category=stats["by_category"],
        by_chunk_type=stats["by_chunk_type"],
        index_status={
            "vector_index": gen.retriever.vector_index.count(),
            "bm25_index": gen.retriever.bm25_index.count(),
            "metadata_store": store.count(),
        },
    )


# ============================================================
# 智能问答
# ============================================================

@app.post("/api/v1/chat", response_model=ChatResponse, tags=["问答"])
async def chat(
    request: ChatRequest,
    x_user_id: str = Header(default="default", alias="X-User-Id"),
):
    """
    智能问答接口

    支持多轮对话，传入 session_id 可保持上下文。
    首次对话不传 session_id，系统会自动创建新会话。
    请求头 X-User-Id 标识用户（缺省 default），会话归属与后续长期记忆都按它聚合。
    """
    gen = get_generator()
    sm = get_session_manager()

    # 获取或创建会话（归属不一致会另开一个，不会把别人的历史交出去）
    session_id = sm.get_or_create(request.session_id, user_id=x_user_id)
    session = sm.get_session(session_id)

    try:
        # 会话私有的对话管理器与守卫随请求传入：历史、指代消解、信任状态、
        # 落库都基于它们，不再与全局 Generator 共享状态
        # （此前靠“拷历史”同步，并发时会互相覆盖）
        response = gen.answer(
            request.question,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            dialogue_manager=session.dialogue_manager if session else None,
            guard=session.guard if session else None,
        )

        # 构建响应
        sources = []
        if request.return_sources and response.retrieval:
            for r in response.retrieval.results:
                sources.append(SourceItem(
                    chunk_id=r.chunk_id,
                    drug_name=r.drug_name,
                    section=r.section,
                    category=r.category,
                    content=_body_without_table(
                        r.content, r.table_markdown, r.drug_name, r.section,
                    )[:500],
                    table_markdown=r.table_markdown,  # 完整表格（不受 500 字截断影响）
                    score=r.score,
                    rerank_score=r.rerank_score,
                    sources=r.sources,
                    source_scores=r.source_scores,
                ))

        return ChatResponse(
            answer=response.answer,
            session_id=session_id,
            sources=sources,
            citations=response.citations,
            resolved_query=response.resolved_query,
            latency_ms=int(response.latency * 1000),
            component_latency=response.component_latency,
            dialogue_turn=response.dialogue_turn,
            consistency_issues=response.consistency_issues,
        )

    except Exception as e:
        logger.error(f"问答失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"问答处理失败: {str(e)}")


@app.post("/api/v1/chat/stream", tags=["问答"])
async def chat_stream(
    request: ChatRequest,
    x_user_id: str = Header(default="default", alias="X-User-Id"),
):
    """
    流式问答接口（SSE）

    逐 token 返回 LLM 生成内容，适用于实时显示场景。
    使用 Server-Sent Events (SSE) 格式；X-User-Id 语义同 /chat。
    """
    gen = get_generator()
    sm = get_session_manager()

    session_id = sm.get_or_create(request.session_id, user_id=x_user_id)
    session = sm.get_session(session_id)

    # 流式路径每 yield 一次就会让出事件循环，必须使用会话私有的对话管理器与守卫，
    # 否则并发请求会把彼此的 session_id / history / 信任状态覆盖掉。
    session_dm = session.dialogue_manager if session else None
    session_guard = session.guard if session else None

    async def event_stream():
        try:
            for event in gen.answer_stream(
                request.question,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                dialogue_manager=session_dm,
                guard=session_guard,
            ):
                # 非医药问题拒绝
                if "rejected" in event:
                    data = json.dumps({
                        "content": event["content"],
                        "rejected": True,
                        "session_id": session_id,
                    }, ensure_ascii=False)
                    yield f"data: {data}\n\n"
                    return

                # 流式内容片段
                if "content" in event:
                    data = json.dumps({"content": event["content"]}, ensure_ascii=False)
                    yield f"data: {data}\n\n"

                # 元数据（来源、引用等）——流式结束后一次性返回
                if "metadata" in event:
                    meta = event["metadata"]

                    data = json.dumps({
                        "done": True,
                        "session_id": session_id,
                        "sources": meta["sources"],
                        "citations": meta["citations"],
                        "consistency_issues": meta["consistency_issues"],
                        "latency_ms": meta["latency_ms"],
                        "dialogue_turn": meta["dialogue_turn"],
                        "resolved_query": meta["resolved_query"],
                    }, ensure_ascii=False)
                    yield f"data: {data}\n\n"

        except Exception as e:
            error_data = json.dumps({"error": str(e)}, ensure_ascii=False)
            yield f"data: {error_data}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ============================================================
# 检索查询
# ============================================================

@app.get("/api/v1/search", response_model=SearchResponse, tags=["检索"])
async def search(
    q: str = Query(..., min_length=1, max_length=500, description="查询关键词"),
    drug: Optional[str] = Query(None, description="药品名过滤"),
    section: Optional[str] = Query(None, description="章节过滤"),
    top_k: int = Query(5, ge=1, le=30, description="返回结果数"),
):
    """
    检索查询接口

    支持按药品名、章节过滤，返回检索结果。
    """
    gen = get_generator()

    try:
        t0 = time.time()
        response = gen.retriever.search(q, top_k=top_k, drug_filter=drug)
        latency_ms = int((time.time() - t0) * 1000)

        results = []
        for r in response.results:
            # 如果指定了章节过滤，在 Python 层面过滤
            if section and r.section != section:
                continue
            results.append(SearchResultItem(
                chunk_id=r.chunk_id,
                drug_name=r.drug_name,
                section=r.section,
                category=r.category,
                content=_body_without_table(
                    r.content, r.table_markdown, r.drug_name, r.section,
                )[:500],
                table_markdown=r.table_markdown,
                score=r.score,
                rerank_score=r.rerank_score,
                sources=r.sources,
                source_scores=r.source_scores,
            ))

        return SearchResponse(
            query=q,
            results=results,
            total=len(results),
            latency_ms=latency_ms,
        )

    except Exception as e:
        logger.error(f"检索失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"检索失败: {str(e)}")


# ============================================================
# 药品列表
# ============================================================

@app.get("/api/v1/drugs", response_model=DrugListResponse, tags=["药品"])
async def list_drugs(
    keyword: Optional[str] = Query(None, description="搜索关键词（前缀匹配）"),
    category: Optional[str] = Query(None, description="分类过滤"),
    limit: int = Query(100, ge=1, le=1000, description="返回数量限制"),
):
    """
    获取药品列表

    支持按关键词搜索和分类过滤。
    """
    store = get_meta_store()

    try:
        all_drugs = store.get_all_drug_names()

        # 关键词过滤
        if keyword:
            all_drugs = [d for d in all_drugs if keyword in d]

        # 分类过滤（需要查 SQLite）
        if category:
            # 先按分类查出该分类下的所有药品名
            chunks = store.filter(category=category)
            category_drugs = set(c["drug_name"] for c in chunks)
            all_drugs = [d for d in all_drugs if d in category_drugs]

        # 限制数量
        all_drugs = all_drugs[:limit]

        return DrugListResponse(
            total=len(all_drugs),
            drugs=all_drugs,
        )

    except Exception as e:
        logger.error(f"药品列表查询失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"查询失败: {str(e)}")


@app.get("/api/v1/graph", response_model=DrugGraphResponse, tags=["药品"])
async def drug_graph(
    q: Optional[str] = Query(None, max_length=80, description="药名/病证；不传则返回全图枢纽总览"),
    relation: Optional[str] = Query(None, max_length=20, description="限定关系，如 主治、组成、性味"),
    max_neighbors: int = Query(32, ge=6, le=80, description="邻域或总览节点上限"),
):
    """完整知识图谱：空查询看全库枢纽，有查询看该实体的主治/组成/性味等邻域。"""
    from retrieval.knowledge_graph import query_graph

    store = get_meta_store()
    try:
        graph = query_graph(store, query=q or "", relation=relation, max_neighbors=max_neighbors)
    except Exception as e:
        logger.error(f"知识图谱构建失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"图谱查询失败: {str(e)}")
    if not graph:
        raise HTTPException(status_code=404, detail="未在药典中找到该药品或病证")
    return DrugGraphResponse(**graph)


# ============================================================
# 语音识别（交大 X-ASR）
# ============================================================

@app.post("/api/v1/asr", response_model=AsrResponse, tags=["语音"])
async def speech_to_text(
    file: UploadFile = File(..., description="wav / mp3 / m4a / aac 录音，最长约 30 秒"),
):
    """把语音转成文字。只转写，不调用问答。"""
    import asyncio

    from speech.asr import AsrError, AsrNotReady, transcribe_bytes

    data = await file.read()
    loop = asyncio.get_event_loop()
    try:
        text, duration_ms = await loop.run_in_executor(
            None, transcribe_bytes, data, file.filename or "audio.wav"
        )
    except AsrNotReady as e:
        raise HTTPException(status_code=503, detail=str(e))
    except AsrError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"语音识别失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="语音识别失败，请改用文字输入")
    return AsrResponse(text=text, duration_ms=duration_ms)


# ============================================================
# 形态参考图
# ============================================================

@app.get("/api/v1/images", response_model=ImageSearchResponse, tags=["检索"])
async def reference_images(
    q: str = Query(..., min_length=1, max_length=80, description="药名或问句"),
    limit: int = Query(3, ge=1, le=6, description="返回图片数"),
):
    """检索药材形态参考图（网络图片，非药典原图）。

    仅在能识别出药典药名时检索；否则返回空列表，避免乱推无关图片。
    """
    from retrieval.image_search import (
        DISCLAIMER,
        pick_drug_name,
        search_reference_images,
    )

    parser = None
    try:
        parser = get_generator().retriever.query_parser
    except Exception:
        parser = None
    drug = pick_drug_name(q, parser=parser)
    if not drug:
        return ImageSearchResponse(
            query=q,
            drug_name="",
            images=[],
            disclaimer=DISCLAIMER,
        )

    items = search_reference_images(drug, limit=limit)
    return ImageSearchResponse(
        query=q,
        drug_name=drug,
        images=[ReferenceImageItem(**it) for it in items],
        disclaimer=DISCLAIMER,
    )


# ============================================================
# 会话管理
# ============================================================

@app.post("/api/v1/sessions", response_model=SessionCreateResponse, tags=["会话"])
async def create_session(
    x_user_id: str = Header(default="default", alias="X-User-Id"),
):
    """创建新会话（X-User-Id 决定归属）"""
    sm = get_session_manager()
    session_id = sm.create_session(user_id=x_user_id)
    return SessionCreateResponse(
        session_id=session_id,
        created_at=time.strftime("%Y-%m-%d %H:%M:%S"),
    )


@app.get("/api/v1/sessions", response_model=SessionListResponse, tags=["会话"])
async def list_sessions(
    x_user_id: Optional[str] = Header(default=None, alias="X-User-Id"),
):
    """列出活跃会话（含历史会话）；带 X-User-Id 时只看该用户的"""
    sm = get_session_manager()
    items = sm.list_persisted_sessions(user_id=x_user_id)
    return SessionListResponse(
        total=len(items),
        sessions=items,
    )


@app.get("/api/v1/sessions/{session_id}", response_model=SessionInfo, tags=["会话"])
async def get_session_info(
    session_id: str,
    x_user_id: str = Header(default="default", alias="X-User-Id"),
):
    """获取会话详情（含完整对话历史）。

    内存里没有时自动从库恢复；X-User-Id 用于归属校验（不能看别人的会话）。
    """
    sm = get_session_manager()
    session = sm.get_session_or_restore(session_id, user_id=x_user_id)
    if not session:
        raise HTTPException(status_code=404, detail="会话不存在")
    # 展示历史给全量轮次（内存窗口只恢复最近 N 轮，展示以库为准）
    history = session.get_history()
    if ENABLE_MEMORY_PERSIST:
        try:
            from memory.store import get_memory_store
            rows = get_memory_store().load_turns(session_id, max_turns=200)
            if rows:
                history = [{"role": r["role"], "content": r["content"]} for r in rows]
        except Exception as e:
            logger.warning(f"读取会话全量历史失败（退回窗口历史）: {e}")
    return SessionInfo(
        session_id=session_id,
        turn_count=len(history) // 2,
        history=history,
    )


@app.get("/api/v1/memory/facts", response_model=UserFactListResponse, tags=["记忆"])
async def list_user_facts(
    x_user_id: str = Header(default="default", alias="X-User-Id"),
):
    """列出当前身份的长期记忆（过敏 / 在服药 / 人群 / 病况）"""
    from memory.store import get_memory_store
    from memory.facts import FACT_TYPE_LABELS

    rows = get_memory_store().load_facts(x_user_id)
    facts = [
        UserFactItem(
            id=int(r["id"]),
            fact_type=r.get("fact_type") or "other",
            type_label=FACT_TYPE_LABELS.get(r.get("fact_type") or "", "其他"),
            content=r.get("content") or "",
            protected=bool(r.get("protected")),
            updated_at=r.get("updated_at") or "",
        )
        for r in rows
        if r.get("content")
    ]
    return UserFactListResponse(total=len(facts), facts=facts)


@app.delete("/api/v1/memory/facts/{fact_id}", tags=["记忆"])
async def delete_user_fact(
    fact_id: int,
    x_user_id: str = Header(default="default", alias="X-User-Id"),
):
    """删除一条长期记忆（只能删自己的）"""
    from memory.store import get_memory_store

    n = get_memory_store().delete_fact_by_id(x_user_id, fact_id)
    if n:
        return {"message": "已删除", "id": fact_id}
    raise HTTPException(status_code=404, detail="事实不存在或不属于当前用户")


@app.delete("/api/v1/sessions/{session_id}", tags=["会话"])
async def delete_session(session_id: str):
    """删除会话"""
    sm = get_session_manager()
    if sm.delete_session(session_id):
        return {"message": "会话已删除", "session_id": session_id}
    raise HTTPException(status_code=404, detail="会话不存在")


# ============================================================
# 根路由
# ============================================================

@app.get("/", tags=["根"])
async def root():
    """根路由 - 重定向到 API 文档"""
    return {
        "name": "中国药典智能问答系统 API",
        "version": "1.0.0",
        "docs": "/docs",
        "endpoints": {
            "chat": "POST /api/v1/chat",
            "chat_stream": "POST /api/v1/chat/stream",
            "search": "GET /api/v1/search",
            "drugs": "GET /api/v1/drugs",
            "images": "GET /api/v1/images",
            "asr": "POST /api/v1/asr",
            "health": "GET /api/v1/health",
            "stats": "GET /api/v1/stats",
            "sessions": "GET /api/v1/sessions",
            "memory_facts": "GET /api/v1/memory/facts",
        },
    }
