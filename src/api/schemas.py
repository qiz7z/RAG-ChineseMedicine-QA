# -*- coding: utf-8 -*-
"""
API 数据模型（Pydantic Schemas）
=================================
定义所有 API 接口的请求体和响应体结构。
"""
from typing import List, Dict, Optional, Any
from pydantic import BaseModel, Field


# ============================================================
# 通用模型
# ============================================================

class HealthResponse(BaseModel):
    """健康检查响应"""
    status: str = Field(..., description="服务状态: ok / error")
    version: str = Field(..., description="系统版本")
    model: str = Field(..., description="LLM 模型名称")
    chunks_count: int = Field(..., description="索引中的 chunk 总数")
    drug_count: int = Field(..., description="药品总数")


class StatsResponse(BaseModel):
    """系统统计信息响应"""
    total_chunks: int = Field(..., description="chunk 总数")
    total_drugs: int = Field(..., description="药品总数")
    by_category: Dict[str, int] = Field(..., description="按分类统计")
    by_chunk_type: Dict[str, int] = Field(..., description="按 chunk 类型统计")
    index_status: Dict[str, Any] = Field(..., description="各索引状态")


# ============================================================
# 问答接口
# ============================================================

class ChatRequest(BaseModel):
    """问答请求"""
    question: str = Field(..., min_length=1, max_length=500, description="用户问题")
    session_id: Optional[str] = Field(None, description="会话 ID（多轮对话用），不传则创建新会话")
    return_sources: bool = Field(True, description="是否返回检索来源")
    temperature: Optional[float] = Field(None, ge=0.0, le=2.0, description="LLM 温度参数")
    max_tokens: Optional[int] = Field(None, ge=100, le=8192, description="LLM 最大输出 token 数")


class SourceItem(BaseModel):
    """检索来源项"""
    chunk_id: str = Field(..., description="chunk ID")
    drug_name: str = Field(..., description="药品名")
    section: str = Field(..., description="章节")
    category: str = Field(..., description="分类")
    content: str = Field(..., description="chunk 内容")
    table_markdown: Optional[str] = Field(
        None, description="命中的表格（Markdown）；无表格时为 null，前端可直接渲染"
    )
    score: float = Field(..., description="相关性分数")
    rerank_score: Optional[float] = Field(None, description="重排分数")
    sources: List[str] = Field(default_factory=list, description="命中来源（vector/bm25）")
    source_scores: Dict[str, float] = Field(
        default_factory=dict, description="各路原始分（vector 余弦相似度 / BM25 分）"
    )


class ChatResponse(BaseModel):
    """问答响应"""
    answer: str = Field(..., description="回答文本")
    session_id: str = Field(..., description="会话 ID")
    sources: List[SourceItem] = Field(default_factory=list, description="检索来源")
    citations: List[str] = Field(default_factory=list, description="引用标注")
    resolved_query: str = Field(..., description="指代消解后的查询")
    latency_ms: int = Field(..., description="总耗时（毫秒）")
    component_latency: Dict[str, float] = Field(default_factory=dict, description="各阶段耗时（秒）")
    dialogue_turn: int = Field(..., description="对话轮次")
    consistency_issues: List[str] = Field(default_factory=list, description="一致性问题")


# ============================================================
# 检索接口
# ============================================================

class SearchRequest(BaseModel):
    """检索请求"""
    q: str = Field(..., min_length=1, max_length=500, description="查询关键词")
    drug: Optional[str] = Field(None, description="药品名过滤")
    section: Optional[str] = Field(None, description="章节过滤")
    top_k: int = Field(5, ge=1, le=30, description="返回结果数")


class SearchResultItem(BaseModel):
    """检索结果项"""
    chunk_id: str
    drug_name: str
    section: str
    category: str
    content: str
    table_markdown: Optional[str] = None
    score: float
    rerank_score: Optional[float] = None
    sources: List[str] = Field(default_factory=list)
    source_scores: Dict[str, float] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    """检索响应"""
    query: str
    results: List[SearchResultItem]
    total: int
    latency_ms: int


# ============================================================
# 药品列表接口
# ============================================================

class DrugListResponse(BaseModel):
    """药品列表响应"""
    total: int = Field(..., description="药品总数")
    drugs: List[str] = Field(..., description="药品名列表")


class GraphNode(BaseModel):
    id: str
    label: str
    kind: str = Field(..., description="drug / 预留扩展")
    relation: str = Field(..., description="center / parent / yinpian / ingredient / in_formula …")
    hint: str = ""


class GraphEdge(BaseModel):
    source: str
    target: str
    relation: str
    label: str = Field("", description="关系中文名，如 主治、组成")


class GraphSection(BaseModel):
    name: str
    chunk_type: str = ""
    preview: str = ""


class GraphCenter(BaseModel):
    name: str
    kind: str = Field("drug", description="drug / disease / graph")
    pinyin: str = ""
    latin: str = ""
    category: str = ""
    is_yinpian: bool = False
    is_sub_formulation: bool = False
    parent_drug: str = ""
    overview: str = ""
    sections: List[GraphSection] = Field(default_factory=list)


class GraphStats(BaseModel):
    nodes: int = 0
    edges: int = 0
    drugs: int = 0
    diseases: int = 0
    relations: Dict[str, int] = Field(default_factory=dict)


class DrugGraphResponse(BaseModel):
    query: str = ""
    center: GraphCenter
    nodes: List[GraphNode] = Field(default_factory=list)
    edges: List[GraphEdge] = Field(default_factory=list)
    stats: Optional[GraphStats] = None


class ReferenceImageItem(BaseModel):
    """形态参考图"""
    title: str = ""
    thumb_url: str
    page_url: str = ""


class ImageSearchResponse(BaseModel):
    """药材形态参考图检索响应"""
    query: str
    drug_name: str = Field("", description="识别到的药典药名；识别不到则为空")
    images: List[ReferenceImageItem] = Field(default_factory=list)
    disclaimer: str = ""


class AsrResponse(BaseModel):
    """语音识别结果，只转写，不自动提问。"""
    text: str = Field("", description="识别文本；听不清时为空")
    duration_ms: int = 0
    engine: str = "x-asr-zh-en"


# ============================================================
# 会话管理接口
# ============================================================

class UserFactItem(BaseModel):
    """长期记忆中的一条用户事实"""
    id: int
    fact_type: str
    type_label: str
    content: str
    protected: bool = False
    updated_at: str = ""


class UserFactListResponse(BaseModel):
    total: int
    facts: List[UserFactItem] = Field(default_factory=list)


class SessionCreateResponse(BaseModel):
    """创建会话响应"""
    session_id: str = Field(..., description="会话 ID")
    created_at: str = Field(..., description="创建时间")


class SessionInfo(BaseModel):
    """会话信息"""
    session_id: str
    turn_count: int = Field(..., description="对话轮次")
    history: List[Dict[str, str]] = Field(default_factory=list, description="对话历史")


class SessionListItem(BaseModel):
    """会话列表条目（历史会话恢复用）"""
    session_id: str
    user_id: str
    created_at: str
    last_active: str
    turns: int = Field(..., description="对话消息条数")
    title: Optional[str] = Field(None, description="首条用户提问（列表展示用）")


class SessionListResponse(BaseModel):
    """会话列表响应"""
    total: int
    sessions: List[SessionListItem] = Field(..., description="会话列表")


# ============================================================
# 错误响应
# ============================================================

class ErrorResponse(BaseModel):
    """错误响应"""
    detail: str
    error_code: Optional[str] = None
