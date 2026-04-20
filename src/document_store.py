from __future__ import annotations

from pathlib import Path
from typing import List

import requests
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS

from src.config import AppConfig


def ensure_paper_available(config: AppConfig) -> Path:
    pdf_path = config.resolved_paper_path()
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    if pdf_path.exists():
        return pdf_path

    response = requests.get(config.paper_url, timeout=60)
    response.raise_for_status()
    pdf_path.write_bytes(response.content)
    return pdf_path


def load_pdf_documents(config: AppConfig):
    pdf_path = ensure_paper_available(config)
    loader = PyPDFLoader(str(pdf_path))
    return loader.load()


def split_documents(documents, config: AppConfig):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def build_embeddings(config: AppConfig) -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=config.embedding_model_name)


def load_or_create_vectorstore(config: AppConfig) -> FAISS:
    index_dir = config.resolved_vector_dir()
    embeddings = build_embeddings(config)

    if index_dir.exists():
        try:
            return FAISS.load_local(
                str(index_dir),
                embeddings,
                allow_dangerous_deserialization=True,
            )
        except Exception:
            pass

    documents = load_pdf_documents(config)
    chunks = split_documents(documents, config)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    index_dir.parent.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(index_dir))
    return vectorstore


def format_sources(docs: List) -> List[dict]:
    formatted = []
    for doc in docs:
        metadata = doc.metadata or {}
        page = metadata.get("page", metadata.get("page_number", "unknown"))
        formatted.append(
            {
                "page": page,
                "source": metadata.get("source", "Llama2 Paper"),
                "preview": doc.page_content[:350].strip(),
            }
        )
    return formatted
