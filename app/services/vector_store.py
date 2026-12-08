"""Chroma 向量库管理：懒加载单例 + Top-K 相似检索。"""
import logging
import threading

from app.config import get_settings

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_vector_store = None


def get_vector_store():
    """获取全局唯一的 Chroma 实例（线程安全懒加载）。"""
    global _vector_store
    if _vector_store is None:
        with _lock:
            if _vector_store is None:
                settings = get_settings()
                from langchain_chroma import Chroma

                from app.services.embeddings import get_embeddings

                logger.info("加载 Chroma 向量库：%s", settings.chroma_dir)
                _vector_store = Chroma(
                    collection_name=settings.collection_name,
                    embedding_function=get_embeddings(),
                    persist_directory=str(settings.chroma_dir),
                )
                logger.info("向量库加载完成，当前 %d 条向量", _vector_store._collection.count())
    return _vector_store


def search(query: str, top_k: int | None = None) -> list[dict]:
    """检索与问题最相关的文本块，返回带相关度的来源列表。

    返回字段：document（文档名）、title（文档标题）、content（完整片段）、
    score（相关度，0-1，越大越相关）。
    """
    settings = get_settings()
    store = get_vector_store()
    k = top_k or settings.top_k

    # 查询向量由本地 bge 模型计算后直接传入（query_embeddings），
    # 避免 Chroma 回退到其内置默认 Embedding（会在境外下载模型、被墙超时）
    from app.services.embeddings import get_embeddings

    query_embedding = get_embeddings().embed_query(query)

    result = store._collection.query(
        query_embeddings=[query_embedding],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    sources = []
    documents = result.get("documents") or [[]]
    metadatas = result.get("metadatas") or [[]]
    distances = result.get("distances") or [[]]
    for content, meta, dist in zip(documents[0], metadatas[0], distances[0]):
        # 距离 -> 相关度：距离 0 => 1.0，距离越大相关度越低
        score = round(1.0 / (1.0 + float(dist)), 4)
        sources.append(
            {
                "document": meta.get("source", "未知文档"),
                "title": meta.get("title", ""),
                "content": content or "",
                "score": score,
            }
        )
    return sources
