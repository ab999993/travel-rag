"""全局配置：全部通过环境变量或 .env 文件注入，代码中不含任何密钥。"""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ---- DeepSeek 大模型（Key 只从环境变量 / .env 读取，绝不写入代码）----
    deepseek_api_key: str = ""
    deepseek_model: str = "deepseek-chat"
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_temperature: float = 0.3
    deepseek_max_tokens: int = 1024
    deepseek_timeout: int = 120

    # ---- 本地 Embedding ----
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    hf_endpoint: str = "https://hf-mirror.com"  # 国内网络下载模型用镜像，可覆盖

    # ---- 知识库路径与切分 / 检索参数 ----
    docs_dir: Path = BASE_DIR / "data" / "docs"
    chroma_dir: Path = BASE_DIR / "data" / "chroma"
    manifest_path: Path = BASE_DIR / "data" / "manifest.json"
    collection_name: str = "travel_guides"
    chunk_size: int = 500
    chunk_overlap: int = 50
    top_k: int = 3
    snippet_length: int = 200


@lru_cache
def get_settings() -> Settings:
    return Settings()
