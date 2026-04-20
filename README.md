# Hybrid Llama2 RAG Assistant

This project implements a hybrid LLM assistant that combines:

- retrieval-augmented generation over the full Llama2 research paper
- a configurable fine-tuned Llama2 checkpoint
- a Streamlit conversational interface for comparing `RAG Only`, `Fine-Tuned Only`, and `Hybrid` responses

## What is included

- `app.py`: Streamlit application
- `src/document_store.py`: PDF download, loading, chunking, embeddings, FAISS indexing
- `src/models.py`: Hugging Face model loading and text generation
- `src/assistant.py`: hybrid orchestration logic
- `scripts/download_llama2_paper.py`: utility to fetch the Llama2 paper
- `scripts/generate_report.py`: creates the assignment report in Markdown and PDF

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Update `.env` with the path or model id for your fine-tuned Llama2 checkpoint:

```env
FINETUNED_MODEL_NAME=C:/models/llama2-finetuned
```

## Run the app

```powershell
streamlit run app.py
```

## Architecture summary

1. The app downloads and loads the Llama2 research paper with LangChain's `PyPDFLoader`.
2. The paper is chunked with `RecursiveCharacterTextSplitter`.
3. Chunks are embedded with a Sentence Transformers encoder and stored in a FAISS index.
4. At query time, the app can answer in three modes:
   - `RAG Only`: retrieved paper chunks + baseline model
   - `Fine-Tuned Only`: fine-tuned checkpoint without retrieval
   - `Hybrid`: retrieved chunks + fine-tuned checkpoint
5. The UI exposes retrieved evidence so the user can inspect why a response was generated.

## Suggested assignment workflow

1. Run `python scripts/download_llama2_paper.py`
2. Start the Streamlit app
3. Ask the same three evaluation questions in all modes
4. Save screenshots and copy responses into the report
5. Run `python scripts/generate_report.py` to create the Markdown and PDF draft
