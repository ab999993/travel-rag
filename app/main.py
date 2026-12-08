"""FastAPI 应用入口：路由挂载、CORS、统一异常处理、静态文件与启动日志。"""
import logging
import sqlite3
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.config import BASE_DIR, get_settings
from app.routers import chat, documents

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("travel-rag")

VERSION = "1.0.0"


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logger.info("=" * 56)
    logger.info("Travel RAG Assistant v%s 启动", VERSION)
    logger.info("LLM: %s @ %s（Key: %s）",
                settings.deepseek_model, settings.deepseek_base_url,
                "已配置" if settings.deepseek_api_key else "未配置！")
    logger.info("Embedding: %s | Top-K: %d | Chunk: %d/%d",
                settings.embedding_model, settings.top_k,
                settings.chunk_size, settings.chunk_overlap)
    logger.info("知识库目录: %s", settings.docs_dir)

    sqlite_file = settings.chroma_dir / "chroma.sqlite3"
    if sqlite_file.exists():
        try:
            with sqlite3.connect(sqlite_file) as conn:
                count = conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
            logger.info("向量库就绪：%d 条向量", count)
        except Exception as exc:
            logger.warning("向量库读取失败：%s", exc)
    else:
        logger.warning("向量库尚未构建！请先运行：python ingest.py")
    logger.info("=" * 56)
    yield
    logger.info("服务已停止")


app = FastAPI(
    title="旅游智能问答助手 API",
    description="基于 RAG（LangChain + Chroma + 本地 Embedding + DeepSeek）的旅游攻略问答服务",
    version=VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat.router)
app.include_router(documents.router)


# ---- 统一异常处理 ----
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    errors = [{"loc": e["loc"], "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
    return JSONResponse(
        status_code=422,
        content={"detail": "请求参数校验失败", "errors": errors},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("未处理异常：%s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "服务器内部错误，请稍后重试"})


# 静态文件最后挂载，避免覆盖 API 路由（"/" 返回前端页面）
app.mount("/", StaticFiles(directory=str(BASE_DIR / "static"), html=True), name="static")
