"""知识库文档清单与健康检查接口。"""
import json
import logging
import sqlite3

from fastapi import APIRouter

from app.config import get_settings
from app.schemas.chat import DocumentItem, HealthResponse

router = APIRouter(prefix="/api", tags=["知识库"])
logger = logging.getLogger(__name__)


def _read_manifest() -> list[dict]:
    """读取 ingest 生成的清单；未构建时回退为扫描文档目录。"""
    settings = get_settings()
    if settings.manifest_path.exists():
        try:
            return json.loads(settings.manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("manifest.json 解析失败：%s", exc)

    items = []
    if settings.docs_dir.exists():
        for path in sorted(settings.docs_dir.glob("*.md")):
            text = path.read_text(encoding="utf-8")
            title = path.stem
            for line in text.splitlines():
                if line.startswith("# "):
                    title = line[2:].strip()
                    break
            items.append({"filename": path.name, "title": title, "chars": len(text), "chunks": 0})
    return items


@router.get("/documents", response_model=list[DocumentItem], summary="知识库文档清单")
async def list_documents():
    """返回文档名、标题、字数与入库分块数。"""
    return [DocumentItem.model_validate(item) for item in _read_manifest()]


@router.get("/health", response_model=HealthResponse, summary="健康检查")
async def health():
    """服务状态 + 模型信息 + 知识库统计（不触发模型加载，秒回）。"""
    settings = get_settings()

    vector_count: int | None = None
    sqlite_file = settings.chroma_dir / "chroma.sqlite3"
    if sqlite_file.exists():
        try:
            with sqlite3.connect(sqlite_file) as conn:
                vector_count = conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
        except Exception as exc:
            logger.warning("向量库统计失败：%s", exc)

    documents = _read_manifest()
    return HealthResponse(
        status="ok",
        embedding_model=settings.embedding_model,
        llm_model=settings.deepseek_model,
        vector_count=vector_count,
        document_count=len(documents),
    )
