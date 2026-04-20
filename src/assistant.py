from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from src.config import AppConfig
from src.document_store import format_sources, load_or_create_vectorstore
from src.models import generate


Mode = Literal["Hybrid", "RAG Only", "Fine-Tuned Only"]


@dataclass
class AssistantResponse:
    mode: str
    answer: str
    sources: list[dict]


class HybridLlamaAssistant:
    def __init__(self, config: AppConfig):
        self.config = config
        self.vectorstore = load_or_create_vectorstore(config)

    def _retrieve(self, question: str, top_k: int | None = None):
        return self.vectorstore.similarity_search(question, k=top_k or self.config.top_k)

    def answer(self, question: str, mode: Mode, top_k: int | None = None) -> AssistantResponse:
        if mode == "Fine-Tuned Only":
            return self._answer_finetuned(question)
        if mode == "RAG Only":
            return self._answer_rag(question, top_k=top_k)
        return self._answer_hybrid(question, top_k=top_k)

    def _build_context(self, docs: list) -> str:
        sections: list[str] = []
        remaining = self.config.ollama_context_char_limit

        for idx, doc in enumerate(docs, start=1):
            if remaining <= 0:
                break

            page = doc.metadata.get("page", "unknown")
            header = f"[Source {idx} | Page {page}]\n"
            budget = max(0, remaining - len(header))
            snippet = doc.page_content[:budget].strip()
            if not snippet:
                continue

            sections.append(f"{header}{snippet}")
            remaining -= len(header) + len(snippet) + 2

        return "\n\n".join(sections)

    def _answer_finetuned(self, question: str) -> AssistantResponse:
        system_prompt = (
            "You are an AI researcher assistant for Llama 2. Answer briefly, clearly, and "
            "accurately. Prefer 1 short paragraph and a short bullet list if helpful."
        )
        answer = generate(
            model_name=self.config.finetuned_or_base_model(),
            system_prompt=system_prompt,
            user_prompt=question,
            config=self.config,
        )
        return AssistantResponse(mode="Fine-Tuned Only", answer=answer, sources=[])

    def _answer_rag(self, question: str, top_k: int | None = None) -> AssistantResponse:
        docs = self._retrieve(question, top_k=top_k)
        context = self._build_context(docs)
        system_prompt = (
            "You are a retrieval-grounded Llama 2 research assistant. Answer only from the "
            "provided context. Be concise. If the context is insufficient, say that."
        )
        user_prompt = (
            f"Question:\n{question}\n\n"
            f"Retrieved context:\n{context}\n\n"
            "Return:\n"
            "1. A short answer\n"
            "2. One short evidence note with page reference"
        )
        answer = generate(
            model_name=self.config.base_model_name,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            config=self.config,
        )
        return AssistantResponse(mode="RAG Only", answer=answer, sources=format_sources(docs))

    def _answer_hybrid(self, question: str, top_k: int | None = None) -> AssistantResponse:
        docs = self._retrieve(question, top_k=top_k)
        context = self._build_context(docs)
        system_prompt = (
            "You are a hybrid Llama 2 research assistant. Use the retrieved paper evidence first. "
            "Add only light interpretation. Keep answers concise and practical."
        )
        user_prompt = (
            f"Question:\n{question}\n\n"
            f"Retrieved context:\n{context}\n\n"
            "Return exactly three short sections:\n"
            "1. Direct answer\n"
            "2. Evidence from the paper\n"
            "3. Brief interpretation"
        )
        answer = generate(
            model_name=self.config.finetuned_or_base_model(),
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            config=self.config,
        )
        return AssistantResponse(mode="Hybrid", answer=answer, sources=format_sources(docs))
