"""问答接口：常规问答 + SSE 流式问答。"""
import json
import logging

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from app.config import get_settings
from app.schemas.chat import AskRequest, AskResponse, SourceItem
from app.services import rag_service

router = APIRouter(prefix="/api", tags=["问答"])
logger = logging.getLogger(__name__)


def _sse(payload: dict) -> str:
    """把事件编码为 SSE data 帧。"""
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@router.post("/ask", response_model=AskResponse, summary="常规问答（含引用来源）")
async def ask(req: AskRequest):
    """检索知识库后调用 LLM 生成回答，一次性返回。"""
    try:
        sources = rag_service.retrieve(req.question, req.top_k)
        answer_text = rag_service.answer(req.question, sources)
    except RuntimeError as exc:  # 配置缺失、LLM 调用失败等
        logger.error("问答失败：%s", exc)
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("问答服务异常")
        raise HTTPException(status_code=502, detail=f"大模型调用失败：{exc}") from exc

    return AskResponse(
        answer=answer_text,
        sources=[SourceItem(**{k: v for k, v in s.items() if k != "content"}) for s in sources],
        model=get_settings().deepseek_model,
    )


@router.post("/ask/stream", summary="流式问答（SSE）")
async def ask_stream(req: AskRequest):
    """SSE 事件序列：sources -> delta* -> done；出错时发送 error 事件。"""

    async def event_generator():
        try:
            sources = rag_service.retrieve(req.question, req.top_k)
            yield _sse({"type": "sources", "sources": sources})
            async for text in rag_service.astream_answer(req.question, sources):
                yield _sse({"type": "delta", "content": text})
            yield _sse({"type": "done"})
        except Exception as exc:
            logger.exception("流式问答出错")
            yield _sse({"type": "error", "detail": str(exc)})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
