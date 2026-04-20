from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()


@dataclass(frozen=True)
class AppConfig:
    project_root: Path = Path(__file__).resolve().parent.parent
    inference_provider: str = os.getenv("INFERENCE_PROVIDER", "huggingface").strip().lower()
    base_model_name: str = os.getenv("BASE_MODEL_NAME", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    finetuned_model_name: str = os.getenv("FINETUNED_MODEL_NAME", "").strip()
    ollama_api_url: str = os.getenv("OLLAMA_API_URL", "http://localhost:11434").rstrip("/")
    ollama_connect_timeout_seconds: float = float(os.getenv("OLLAMA_CONNECT_TIMEOUT_SECONDS", "10"))
    ollama_read_timeout_seconds: float = float(os.getenv("OLLAMA_READ_TIMEOUT_SECONDS", "600"))
    embedding_model_name: str = os.getenv(
        "EMBEDDING_MODEL_NAME",
        "sentence-transformers/all-MiniLM-L6-v2",
    )
    paper_url: str = os.getenv("PAPER_URL", "https://arxiv.org/pdf/2307.09288.pdf")
    paper_path: Path = Path(os.getenv("PAPER_PATH", "data/llama2_research_paper.pdf"))
    vector_index_dir: Path = Path(os.getenv("VECTOR_INDEX_DIR", "data/vector_index"))
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1200"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))
    top_k: int = int(os.getenv("TOP_K", "4"))
    max_new_tokens: int = int(os.getenv("MAX_NEW_TOKENS", "500"))
    temperature: float = float(os.getenv("TEMPERATURE", "0.2"))
    ollama_context_char_limit: int = int(os.getenv("OLLAMA_CONTEXT_CHAR_LIMIT", "1400"))

    def resolved_paper_path(self) -> Path:
        return (self.project_root / self.paper_path).resolve()

    def resolved_vector_dir(self) -> Path:
        return (self.project_root / self.vector_index_dir).resolve()

    def finetuned_or_base_model(self) -> str:
        return self.finetuned_model_name or self.base_model_name


CONFIG = AppConfig()
