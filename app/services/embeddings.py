"""本地 Embedding：基于 sentence-transformers 的自定义 LangChain Embeddings 适配器。

懒加载单例，首次调用时加载模型（并自动下载）。
bge 系列模型在查询侧拼接官方指令前缀，可显著提升检索效果。
"""
import logging
import os
import threading

from langchain_core.embeddings import Embeddings

from app.config import get_settings

logger = logging.getLogger(__name__)

# bge 官方推荐的中文查询指令前缀
BGE_QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："


class LocalBgeEmbeddings(Embeddings):
    """bge 中文模型的本地向量化封装（实现 LangChain Embeddings 接口）。

    - 文档侧：原文直接编码
    - 查询侧：拼接指令前缀后编码（bge 官方推荐用法）
    - 向量归一化，检索效果更稳定
    """

    def __init__(self, model_name: str, query_instruction: str = BGE_QUERY_INSTRUCTION):
        import torch
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._query_instruction = query_instruction
        logger.info("加载 SentenceTransformer 模型：%s", model_name)
        self._model = SentenceTransformer(model_name, device="cpu")
        self._model.eval()
        logger.info("模型加载完成（%s）", "cpu")

    def _encode(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(
            texts,
            normalize_embeddings=True,
            batch_size=16,
            show_progress_bar=False,
        )
        return [vec.tolist() for vec in vectors]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """文档侧向量化（入库时调用）。"""
        return self._encode(list(texts))

    def embed_query(self, text: str) -> list[float]:
        """查询侧向量化（检索时调用），带 bge 指令前缀。"""
        return self._encode([self._query_instruction + text])[0]


_lock = threading.Lock()
_embeddings: LocalBgeEmbeddings | None = None


def get_embeddings() -> LocalBgeEmbeddings:
    """获取全局唯一的 Embedding 实例（线程安全懒加载）。"""
    global _embeddings
    if _embeddings is None:
        with _lock:
            if _embeddings is None:
                settings = get_settings()
                # 国内网络走镜像下载模型（须在下载前设置）
                os.environ.setdefault("HF_ENDPOINT", settings.hf_endpoint)
                _embeddings = LocalBgeEmbeddings(model_name=settings.embedding_model)
                logger.info("Embedding 实例就绪")
    return _embeddings
