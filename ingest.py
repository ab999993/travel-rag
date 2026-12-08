"""知识库构建脚本：data/docs/*.md -> 切分 -> 本地向量化 -> Chroma 入库。

用法：
    python ingest.py          # 全量重建知识库
"""
import json
import logging
import os
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("ingest")


def load_documents(docs_dir: Path) -> list:
    """读取所有 markdown，提取标题写入 metadata。"""
    from langchain_core.documents import Document

    documents = []
    for path in sorted(docs_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        title = path.stem
        for line in text.splitlines():
            if line.startswith("# "):
                title = line[2:].strip()
                break
        documents.append(
            Document(page_content=text, metadata={"source": path.name, "title": title})
        )
        logger.info("读取文档：《%s》（%s，%d 字）", title, path.name, len(text))
    return documents


def main() -> None:
    from app.config import get_settings
    from app.services.embeddings import get_embeddings

    settings = get_settings()
    os.environ.setdefault("HF_ENDPOINT", settings.hf_endpoint)

    if not settings.docs_dir.exists():
        sys.exit(f"未找到文档目录：{settings.docs_dir}，请先准备知识库文档")

    logger.info("开始构建知识库（chunk=%d，overlap=%d）", settings.chunk_size, settings.chunk_overlap)
    start = time.time()

    # 1. 加载 + 切分
    docs = load_documents(settings.docs_dir)
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
        keep_separator=False,
    )
    chunks = []
    for doc in docs:
        pieces = splitter.split_text(doc.page_content)
        for i, piece in enumerate(pieces):
            chunks.append(
                doc.__class__(
                    page_content=piece,
                    metadata={**doc.metadata, "chunk": i},
                )
            )
    logger.info("切分完成：%d 篇文档 -> %d 个文本块", len(docs), len(chunks))

    # 2. 向量化 + 入库（全量重建）
    from langchain_chroma import Chroma

    embeddings = get_embeddings()
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)

    vector_store = Chroma(
        collection_name=settings.collection_name,
        embedding_function=embeddings,
        persist_directory=str(settings.chroma_dir),
    )
    if vector_store._collection.count() > 0:
        logger.info("检测到旧向量库（%d 条），删除后重建", vector_store._collection.count())
        vector_store.delete_collection()
        vector_store = Chroma(
            collection_name=settings.collection_name,
            embedding_function=embeddings,
            persist_directory=str(settings.chroma_dir),
        )

    vector_store.add_documents(chunks)
    logger.info("入库完成：%d 条向量已写入 %s", vector_store._collection.count(), settings.chroma_dir)

    # 3. 生成文档清单 manifest
    manifest = []
    for doc in docs:
        count = sum(1 for c in chunks if c.metadata["source"] == doc.metadata["source"])
        manifest.append(
            {
                "filename": doc.metadata["source"],
                "title": doc.metadata["title"],
                "chars": len(doc.page_content),
                "chunks": count,
            }
        )
    settings.manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("已生成文档清单：%s", settings.manifest_path)

    elapsed = time.time() - start
    logger.info("知识库构建完成，耗时 %.1f 秒", elapsed)


if __name__ == "__main__":
    main()
