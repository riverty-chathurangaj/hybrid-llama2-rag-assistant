from __future__ import annotations

import textwrap

import streamlit as st

from src.assistant import HybridLlamaAssistant
from src.config import CONFIG
from src.models import ModelInferenceError


st.set_page_config(
    page_title="Hybrid Llama2 Research Assistant",
    page_icon="📚",
    layout="wide",
)


def inject_styles() -> None:
    st.markdown(
        """
        <style>
            :root {
                --accent: #0f766e;
                --accent-soft: #ccfbf1;
                --panel: linear-gradient(135deg, #f4f9f8 0%, #eef7f4 100%);
                --ink: #16302b;
            }

            .stApp {
                background:
                    radial-gradient(circle at top left, rgba(15,118,110,0.10), transparent 34%),
                    radial-gradient(circle at top right, rgba(245,158,11,0.12), transparent 24%),
                    linear-gradient(180deg, #fcfffe 0%, #f5fbf8 100%);
            }

            .hero {
                padding: 1.25rem 1.5rem;
                border: 1px solid rgba(15,118,110,0.15);
                border-radius: 22px;
                background: var(--panel);
                color: var(--ink);
                margin-bottom: 1rem;
                box-shadow: 0 12px 32px rgba(15, 118, 110, 0.10);
            }

            .hero h1 {
                margin: 0;
                font-size: 2.1rem;
            }

            .hero p {
                margin: 0.5rem 0 0 0;
                font-size: 1rem;
                line-height: 1.5;
            }

            .caption-card {
                border-left: 4px solid var(--accent);
                padding: 0.75rem 1rem;
                background: rgba(255,255,255,0.72);
                border-radius: 12px;
                margin-bottom: 0.75rem;
            }

            [data-testid="stChatMessageContent"],
            [data-testid="stChatMessageContent"] p,
            [data-testid="stChatMessageContent"] li,
            [data-testid="stChatMessageContent"] span,
            [data-testid="stChatMessageContent"] strong,
            [data-testid="stChatMessageContent"] h1,
            [data-testid="stChatMessageContent"] h2,
            [data-testid="stChatMessageContent"] h3,
            [data-testid="stExpanderDetails"],
            [data-testid="stExpanderDetails"] p,
            [data-testid="stExpanderDetails"] li,
            [data-testid="stExpanderDetails"] span,
            [data-testid="stExpanderDetails"] strong {
                color: var(--ink) !important;
            }

            [data-testid="stChatMessageContent"] code,
            [data-testid="stExpanderDetails"] code {
                color: #d1fae5 !important;
                background: #1f2937 !important;
                border-radius: 6px;
                padding: 0.1rem 0.35rem;
            }

            [data-testid="stChatMessageContent"] pre,
            [data-testid="stExpanderDetails"] pre {
                background: #1f2937 !important;
                color: #f8fafc !important;
                border-radius: 12px;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def load_assistant() -> HybridLlamaAssistant:
    return HybridLlamaAssistant(CONFIG)


def render_sources(sources: list[dict]) -> None:
    if not sources:
        st.info("No retrieved source chunks were used for this answer.")
        return

    with st.expander("Retrieved evidence", expanded=False):
        for idx, source in enumerate(sources, start=1):
            st.markdown(
                textwrap.dedent(
                    f"""
                    **Chunk {idx}**  
                    Page: `{source['page']}`  
                    Source: `{source['source']}`

                    {source['preview']}
                    """
                )
            )


def main() -> None:
    inject_styles()
    assistant = load_assistant()

    st.markdown(
        """
        <div class="hero">
            <h1>Hybrid Llama2 Research Assistant</h1>
            <p>
                A Streamlit app that compares retrieval-augmented generation, a fine-tuned model,
                and a hybrid workflow for answering questions about the Llama2 research paper.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Configuration")
        mode = st.selectbox(
            "Response mode",
            options=["Hybrid", "RAG Only", "Fine-Tuned Only", "Compare All"],
            index=1,
        )
        top_k = st.slider("Retrieved chunks", min_value=1, max_value=6, value=CONFIG.top_k)
        st.markdown(
            f"""
            <div class="caption-card">
                <strong>Inference provider</strong><br>
                <code>{CONFIG.inference_provider}</code>
            </div>
            <div class="caption-card">
                <strong>Baseline model</strong><br>
                <code>{CONFIG.base_model_name}</code>
            </div>
            <div class="caption-card">
                <strong>Fine-tuned model</strong><br>
                <code>{CONFIG.finetuned_or_base_model()}</code>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if CONFIG.inference_provider == "ollama":
            st.info(
                "Running inference through the local Ollama server. Slower local generations can "
                f"use up to {int(CONFIG.ollama_read_timeout_seconds)} seconds per response."
            )
            st.caption(
                "For faster responses on local hardware, start with `RAG Only`, use 1-2 chunks, "
                "and avoid `Compare All`."
            )
        if not CONFIG.finetuned_model_name:
            st.warning(
                "FINETUNED_MODEL_NAME is not set. The app will fall back to the baseline model "
                "until you point it at your fine-tuned Llama2 checkpoint."
            )

    prompt = st.chat_input("Ask a complex question about Llama2, safety tuning, benchmarks, or training design...")

    if "history" not in st.session_state:
        st.session_state.history = []

    for message in st.session_state.history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                render_sources(message["sources"])

    if not prompt:
        st.markdown(
            """
            Try: `How do pretraining, supervised fine-tuning, and RLHF interact in Llama2, and what trade-offs do they introduce for helpfulness and safety?`
            """
        )
        return

    st.session_state.history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Generating response and retrieving evidence..."):
                if mode == "Compare All":
                    tabs = st.tabs(["Hybrid", "RAG Only", "Fine-Tuned Only"])
                    modes = ["Hybrid", "RAG Only", "Fine-Tuned Only"]
                    combined_output = []

                    for tab, selected_mode in zip(tabs, modes):
                        result = assistant.answer(prompt, selected_mode, top_k=top_k)
                        with tab:
                            st.markdown(result.answer)
                            render_sources(result.sources)
                        combined_output.append(f"## {selected_mode}\n\n{result.answer}")

                    final_content = "\n\n".join(combined_output)
                    st.session_state.history.append(
                        {"role": "assistant", "content": final_content, "sources": []}
                    )
                else:
                    result = assistant.answer(prompt, mode, top_k=top_k)
                    st.markdown(result.answer)
                    render_sources(result.sources)
                    st.session_state.history.append(
                        {
                            "role": "assistant",
                            "content": result.answer,
                            "sources": result.sources,
                        }
                    )
        except ModelInferenceError as exc:
            st.error(str(exc))
            st.caption(
                "Tip: for local Ollama runs, try `RAG Only`, reduce retrieved chunks, or lower "
                "`MAX_NEW_TOKENS` in `.env` if responses are slow."
            )
        except Exception as exc:
            st.error(f"Unexpected error while generating the response: {exc}")


if __name__ == "__main__":
    main()
