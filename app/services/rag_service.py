"""RAG 核心服务：检索 -> Prompt 组装 -> DeepSeek 生成（流式 / 非流式）。"""
import logging
from collections.abc import AsyncIterator

from langchain_core.prompts import ChatPromptTemplate

from app.config import get_settings
from app.services.vector_store import search

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """你是一位专业的旅游攻略助手，请严格遵循以下规则回答问题：
1. 只能依据用户提供的【资料】回答，禁止使用资料以外的知识，禁止编造任何信息。
2. 回答中涉及资料内容时，在对应位置标注引用编号（如 [1]、[2]），编号对应资料块前的编号。
3. 如果资料中没有相关内容，必须明确回答："根据现有资料无法回答这个问题。"，不要给出任何猜测。
4. 用中文回答，结构清晰、实用具体；涉及行程、交通、费用等内容可用列表呈现。"""


def _build_messages(question: str, sources: list[dict]) -> list:
    """把检索到的资料按 [n] 编号拼进 Prompt。"""
    blocks = []
    for src in sources:
        blocks.append(f"[{src['index']}] 《{src['document']}》\n{src['content']}")
    context = "\n\n".join(blocks) if blocks else "（未检索到相关资料）"

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "【资料】\n{context}\n\n【问题】\n{question}"),
        ]
    )
    return prompt.format_messages(context=context, question=question)


def _get_llm(streaming: bool = False):
    settings = get_settings()
    if not settings.deepseek_api_key:
        raise RuntimeError("未检测到环境变量 DEEPSEEK_API_KEY，请先配置后重启服务")
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=settings.deepseek_model,
        api_key=settings.deepseek_api_key,
        base_url=settings.deepseek_base_url,
        temperature=settings.deepseek_temperature,
        max_tokens=settings.deepseek_max_tokens,
        timeout=settings.deepseek_timeout,
        streaming=streaming,
    )


def retrieve(question: str, top_k: int | None = None) -> list[dict]:
    """检索 Top-K 相关片段并格式化（含截断 snippet 与引用编号）。"""
    settings = get_settings()
    raw_sources = search(question, top_k)
    sources = []
    for i, src in enumerate(raw_sources, start=1):
        content = (src["content"] or "").strip()
        snippet = (
            content[: settings.snippet_length] + "…"
            if len(content) > settings.snippet_length
            else content
        )
        sources.append(
            {
                "index": i,
                "document": src["document"],
                "title": src["title"],
                "content": content,
                "snippet": snippet,
                "score": src["score"],
            }
        )
    return sources


def answer(question: str, sources: list[dict]) -> str:
    """非流式生成回答。"""
    llm = _get_llm(streaming=False)
    messages = _build_messages(question, sources)
    result = llm.invoke(messages)
    return result.content or ""


async def astream_answer(question: str, sources: list[dict]) -> AsyncIterator[str]:
    """流式生成回答，逐 token 产出文本片段。"""
    llm = _get_llm(streaming=True)
    messages = _build_messages(question, sources)
    async for chunk in llm.astream(messages):
        text = chunk.content
        if text:
            yield text
