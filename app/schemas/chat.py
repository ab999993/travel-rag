"""问答与知识库相关的 Pydantic 模型。"""
from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000, description="用户提问")
    top_k: int | None = Field(None, ge=1, le=10, description="检索条数，默认取配置 TOP_K")


class SourceItem(BaseModel):
    index: int = Field(..., description="引用编号，与回答中 [n] 对应")
    document: str = Field(..., description="来源文档名")
    snippet: str = Field(..., description="相关片段（截断）")
    score: float = Field(..., description="相关度（0-1，越大越相关）")


class AskResponse(BaseModel):
    answer: str = Field(..., description="模型回答")
    sources: list[SourceItem] = Field(default_factory=list, description="引用来源")
    model: str = Field("", description="使用的 LLM 模型名")


class DocumentItem(BaseModel):
    filename: str
    title: str
    chars: int = Field(..., description="文档字数")
    chunks: int = Field(..., description="入库分块数")


class HealthResponse(BaseModel):
    status: str
    embedding_model: str
    llm_model: str
    vector_count: int | None = Field(None, description="向量库中向量数，未构建时为 null")
    document_count: int = Field(..., description="知识库文档数")
