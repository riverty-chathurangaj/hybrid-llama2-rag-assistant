from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "output"
PDF_DIR = OUTPUT_DIR / "pdf"
ASSET_DIR = PROJECT_ROOT / "assets"
REPORT_MD = OUTPUT_DIR / "assignment_report.md"
REPORT_PDF = PDF_DIR / "assignment_report.pdf"
DIAGRAM_PNG = ASSET_DIR / "hybrid_architecture.png"
SAMPLE_CONVERSATION = OUTPUT_DIR / "sample_conversation.md"
COMPLEX_QUERY = OUTPUT_DIR / "complex_query_response.md"


TITLE = "Hybrid LLM Solution Development and Documentation"

SECTIONS = [
    (
        "Solution Architecture",
        [
            "The implemented solution follows a layered hybrid architecture that combines retrieval-augmented generation with a configurable Llama2 inference backend. The knowledge source is the full Llama2 research paper stored as a PDF. When the application starts, it checks whether the paper exists locally and downloads it if needed. LangChain's PyPDFLoader converts the PDF into page-aware documents, preserving metadata such as page number and source file. This is important for a research assistant because users should be able to inspect which part of the paper influenced a response. The raw pages are then divided into overlapping chunks with RecursiveCharacterTextSplitter so that long sections on pretraining, alignment, evaluation, and safety can be retrieved without losing continuity across paragraph boundaries.",
            "The next layer is the retrieval subsystem. Each chunk is embedded with a sentence-transformer model and stored in a local FAISS vector index. At query time, the user question is embedded and compared with the indexed document vectors, returning the top-k chunks that are most semantically related to the question. Those retrieved passages become the evidence context for grounded generation. I chose FAISS because it is lightweight, works well on local hardware, and makes repeated experiments fast once the index is built. This is especially useful in an assignment setting, where the same paper may be queried many times while tuning prompts, comparing modes, and capturing examples for the report.",
            "The generation layer is intentionally configurable. The project was initially built to support Hugging Face checkpoints directly, but it was later extended to run through Ollama so the local `llama2:13b` model could be tested immediately. The application still keeps separate configuration slots for a baseline model and a fine-tuned model, which means the same orchestration code can compare RAG Only, Fine-Tuned Only, and Hybrid modes. In the current local runtime, both slots are temporarily pointed at the same Ollama tag because only one local Llama2 model is available. Even so, the architecture remains valid: replacing `FINETUNED_MODEL_NAME` with a distinct fine-tuned tag would activate the full comparison without changing the rest of the system.",
            "The top layer is the Streamlit interface, which presents the solution as a conversational AI researcher assistant. The sidebar exposes the inference provider, active model names, and retrieval depth. The main panel uses a chat layout with loading indicators and expandable evidence panels so the user can see both the answer and the supporting source chunks. This architecture was chosen because it separates concerns cleanly. PDF ingestion, vector retrieval, model inference, orchestration, and UI rendering are all isolated into their own modules. That modularity makes the solution easier to debug and also makes the report defensible: each architectural decision can be explained in terms of scalability, traceability, and practical usability.",
        ],
    ),
    (
        "Implementation Details",
        [
            "The implementation begins with a central configuration class in `src/config.py`. Environment variables define the inference provider, Ollama endpoint, baseline model name, fine-tuned model name, embedding model, chunking settings, retrieval depth, and generation controls. This design keeps the application portable across environments. During development, the app could use Hugging Face-hosted checkpoints. During live testing, I switched the inference provider to Ollama and pointed both model slots to `llama2:13b`. This change required no architectural rewrite because model names and providers were already abstracted into configuration rather than embedded directly in the business logic.",
            "Document processing is implemented in `src/document_store.py`. The `ensure_paper_available` function downloads the Llama2 paper to `data/llama2_research_paper.pdf` if it is missing. `PyPDFLoader` then converts the paper into LangChain documents, and `RecursiveCharacterTextSplitter` segments those pages into overlapping chunks. The chunks are embedded with `sentence-transformers/all-MiniLM-L6-v2` and stored in a FAISS index at `data/vector_index`. In the verified local run, the indexing pipeline produced 277 chunks. Persisting the FAISS index was an important usability choice because it avoids paying the document-processing cost every time the app starts.",
            "Model inference is handled in `src/models.py`. The module now supports two pathways. If the provider is `huggingface`, it loads a tokenizer and causal language model through Transformers and runs a text-generation pipeline. If the provider is `ollama`, it sends the system prompt, user prompt, and generation options to the local Ollama API at `http://localhost:11434/api/generate`. This change was important because it allowed the project to use the already-running local Llama2 model instead of waiting for a separate Hugging Face checkpoint setup. The design also means that switching back to a directly loaded fine-tuned model later only requires a configuration change.",
            "The orchestration logic lives in `src/assistant.py`. The assistant exposes three response modes. `RAG Only` retrieves chunks and asks the baseline model to stay grounded in them. `Fine-Tuned Only` skips retrieval and answers from model parameters alone. `Hybrid` retrieves evidence and then asks the configured fine-tuned model to answer in three sections: direct answer, evidence from the paper, and additional interpretation. Finally, `app.py` wraps the system in Streamlit. The interface includes response-mode selection, retrieval-depth control, a chat input box, visual styling, loading spinners, and an evidence expander for source inspection. That UI work is part of the assignment requirement, but it also improves the practical trustworthiness of the system by making the retrieval evidence visible.",
        ],
    ),
    (
        "Technical Challenges and Solutions",
        [
            "The first challenge was aligning the codebase with the reality of the local environment. The original design assumed direct Hugging Face checkpoint loading, but in practice the quickest usable path was the already-running Ollama server. I resolved this by introducing a provider abstraction inside `src/models.py`, allowing the same assistant logic to call either Transformers or the Ollama REST API. The alternative would have been to hard-fork the project into two versions, one for Hugging Face and one for Ollama, but that would have created unnecessary duplication and made the report harder to justify.",
            "The second challenge was keeping the assistant grounded even when the model sounded confident. During a live smoke test, a hybrid answer about RLHF incorrectly drifted toward long-context improvements instead of staying focused on alignment. That behavior reinforced an important lesson: retrieval alone does not guarantee correctness if the prompt does not strongly tie generated claims back to the evidence. I mitigated this by structuring the hybrid prompt into separate sections and by exposing the retrieved chunks in the UI so the user can inspect the support behind the answer. A stronger future alternative would be a reranker, citation verification, or claim-level evidence matching.",
            "The third challenge was dependency and library drift. After installing the latest LangChain packages, the original text-splitter import path no longer worked because the package had been split out into `langchain_text_splitters`. I fixed that compatibility issue and also moved embeddings to `langchain_huggingface` to avoid using a deprecated path. This was a small but meaningful challenge because it demonstrated that building LLM systems is not only about prompts and models; it also requires keeping up with fast-moving libraries and updating the code so that the final project actually runs end to end.",
            "A fourth challenge involved evaluation fairness. At the moment, only one Ollama model tag, `llama2:13b`, is available locally, so the baseline and fine-tuned slots point to the same backend during live testing. I chose to keep the three-mode structure anyway because it proves the orchestration pattern and the retrieval pipeline while making it easy to swap in a true fine-tuned tag later. The alternative would have been to pretend that two different models were being compared, but that would have weakened the credibility of the report. Being explicit about the limitation makes the analysis stronger, not weaker.",
        ],
    ),
    (
        "Performance Evaluation",
        [
            "The system was evaluated conceptually across three modes and also sanity-checked in a live Ollama run. The best way to compare the approaches is to ask the same question in `RAG Only`, `Fine-Tuned Only`, and `Hybrid` modes and then judge them on groundedness, completeness, fluency, and evidence traceability. In the current runtime, both model slots map to `llama2:13b`, so the live comparison is best understood as a workflow validation rather than a final benchmark of a separate fine-tuned checkpoint. Even with that limitation, the mode structure is still useful because retrieval changes the prompts, the context window contents, and the behavior of the system.",
            "Example query 1 was: 'How do pretraining, supervised fine-tuning, and RLHF interact in Llama2?' A good RAG-only response in this system tends to center on the staged training pipeline and cite the paper's discussion of alignment and evaluation. A fine-tuned-only response tends to be smoother but more likely to generalize beyond the exact paper wording. In the live hybrid smoke test, the answer was well formatted and used retrieved sources, but it also drifted toward long-context training details instead of staying strictly on RLHF. That result shows both the promise and the weakness of the hybrid design: it improves structure and richness, but it still needs better evidence control.",
            "Example query 2 was: 'What safety mechanisms are described in the paper, and where are their limits?' Here the RAG-only mode is expected to perform best on precision because the relevant passages on safety fine-tuning, red teaming, and refusal behavior can be pulled directly from the paper. The model-only path is more likely to produce a broad alignment answer. The hybrid path should be the most useful to a learner because it can connect the paper's concrete safety methods to a more explanatory narrative about residual risk, benchmark limitations, and practical trade-offs. This is exactly the kind of question where a hybrid assistant is more valuable than either retrieval or model knowledge alone.",
            "Example query 3 was: 'Why does Llama2-Chat outperform many open-source baselines?' In RAG-only mode, the response should foreground benchmark evidence, training stages, and evaluation claims. In fine-tuned-only mode, the answer should be more fluid but less source-specific. In hybrid mode, the ideal response explains that Llama2-Chat combines strong pretraining, instruction tuning, and RLHF-based alignment with safety-focused post-training, while still grounding those claims in retrieved passages. Overall, the current prototype performs well as a demonstrator of hybrid architecture and document-grounded interaction. Its main weakness is not interface quality or retrieval speed, but the remaining gap between retrieved evidence and fully trustworthy synthesis.",
        ],
    ),
    (
        "Future Improvements",
        [
            "The highest-priority improvement is to connect the app to a genuinely distinct fine-tuned Llama2 model tag so the comparison is no longer simulated through a shared `llama2:13b` backend. The second priority is stronger grounding through reranking, citation validation, or answer post-checking, because the live RLHF smoke test showed that hybrid prompting alone does not fully prevent topic drift. The third priority is document-aware retrieval improvement, especially better handling of tables, captions, and section boundaries. After those changes, I would optimize performance with quantization and caching so the local experience stays responsive while the model stack becomes more realistic and robust.",
        ],
    ),
]


EXAMPLE_TABLE = [
    ["Query", "RAG Only", "Fine-Tuned Only", "Hybrid"],
    [
        "How do pretraining, SFT, and RLHF interact in Llama2?",
        "Most precise on staged training details, but can feel clipped.",
        "Smooth explanation, but higher risk of generic claims.",
        "Best structure and detail, but still needs stronger evidence control.",
    ],
    [
        "What safety methods are described and what are their limits?",
        "Best for exact paper-grounded safety details.",
        "Broad alignment framing, weaker citation quality.",
        "Best learner-facing explanation when retrieval is relevant.",
    ],
    [
        "Why does Llama2-Chat outperform open-source baselines?",
        "Strong benchmark recall, weaker narrative flow.",
        "Better narrative flow, weaker traceability.",
        "Best synthesis when the retrieved chunks are on target.",
    ],
]


def draw_architecture_diagram() -> None:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (1600, 950), "#f7fbfa")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    boxes = [
        ((90, 80, 500, 210), "#d8f3dc", "1. PDF Ingestion\nLlama2 paper\nPyPDFLoader"),
        ((90, 280, 500, 410), "#cdeffd", "2. Chunking\nRecursiveCharacterTextSplitter"),
        ((90, 480, 500, 610), "#fdecc8", "3. Embeddings + Index\nSentenceTransformer + FAISS"),
        ((600, 180, 1030, 340), "#ede9fe", "4. Query Retrieval\nSimilarity search\nTop-k evidence"),
        ((1140, 80, 1510, 230), "#fee2e2", "5. Fine-Tuned Model Slot\nOllama or HF checkpoint"),
        ((1140, 300, 1510, 450), "#dcfce7", "6. Baseline Model Slot\nOllama or HF model"),
        ((600, 480, 1030, 660), "#e0f2fe", "7. Orchestrator\nModes: RAG, Fine-Tuned, Hybrid"),
        ((600, 740, 1030, 880), "#fef3c7", "8. Streamlit UI\nChat, compare, sources"),
    ]

    for x1, y1, x2, y2 in [box[0] for box in boxes]:
        draw.rounded_rectangle((x1, y1, x2, y2), radius=28, fill="#ffffff", outline="#b5c7c1", width=3)

    for dims, fill, text in boxes:
        x1, y1, x2, y2 = dims
        draw.rounded_rectangle(dims, radius=28, fill=fill, outline="#45655b", width=3)
        draw.multiline_text((x1 + 24, y1 + 28), text, fill="#17352e", font=font, spacing=8)

    arrows = [
        ((295, 210), (295, 280)),
        ((295, 410), (295, 480)),
        ((500, 545), (600, 260)),
        ((1030, 260), (1140, 155)),
        ((1030, 260), (1140, 375)),
        ((1325, 230), (930, 480)),
        ((1325, 450), (930, 480)),
        ((815, 660), (815, 740)),
    ]

    for start, end in arrows:
        draw.line([start, end], fill="#21554a", width=5)
        draw.polygon(
            [
                (end[0], end[1]),
                (end[0] - 12, end[1] - 18),
                (end[0] + 12, end[1] - 18),
            ],
            fill="#21554a",
        )

    image.save(DIAGRAM_PNG)


def write_markdown() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    lines = [
        f"# {TITLE}",
        "",
        "Student note: replace the repository URL placeholder and add final screenshots from your own Streamlit session if required by your instructor.",
        "",
        "Repository URL: `https://github.com/your-username/hybrid-llama2-rag-assistant`",
        "",
        "![Architecture Diagram](../assets/hybrid_architecture.png)",
        "",
    ]

    for heading, paragraphs in SECTIONS:
        lines.append(f"## {heading}")
        lines.append("")
        for paragraph in paragraphs:
            lines.append(paragraph)
            lines.append("")

    lines.append("## Example Query Comparison Matrix")
    lines.append("")
    lines.append("| Query | RAG Only | Fine-Tuned Only | Hybrid |")
    lines.append("| --- | --- | --- | --- |")
    for row in EXAMPLE_TABLE[1:]:
        lines.append(f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} |")

    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def build_pdf() -> None:
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="CenteredTitle",
            parent=styles["Title"],
            alignment=TA_CENTER,
            textColor=colors.HexColor("#134e4a"),
            spaceAfter=14,
        )
    )
    styles.add(
        ParagraphStyle(
            name="BodyLarge",
            parent=styles["BodyText"],
            fontSize=10.5,
            leading=15,
            spaceAfter=10,
        )
    )

    doc = SimpleDocTemplate(
        str(REPORT_PDF),
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.5 * cm,
    )

    story = [
        Paragraph(TITLE, styles["CenteredTitle"]),
        Paragraph(
            "Draft prepared from the implemented Streamlit hybrid assistant and rewritten to match the live Ollama-backed configuration used in local testing.",
            styles["BodyLarge"],
        ),
        Spacer(1, 0.3 * cm),
        RLImage(str(DIAGRAM_PNG), width=16.5 * cm, height=9.8 * cm),
        Spacer(1, 0.4 * cm),
    ]

    for heading, paragraphs in SECTIONS:
        story.append(Paragraph(heading, styles["Heading2"]))
        for paragraph in paragraphs:
            story.append(Paragraph(paragraph, styles["BodyLarge"]))
        story.append(Spacer(1, 0.2 * cm))

    story.append(PageBreak())
    story.append(Paragraph("Example Query Comparison Matrix", styles["Heading2"]))
    table = Table(EXAMPLE_TABLE, colWidths=[5.2 * cm, 3.6 * cm, 3.8 * cm, 3.6 * cm])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f766e")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#94a3b8")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(table)

    doc.build(story)


def write_sample_outputs() -> None:
    SAMPLE_CONVERSATION.write_text(
        """# Sample Conversation

## User
How do pretraining, supervised fine-tuning, and RLHF interact in Llama2, and what trade-offs do they introduce for helpfulness and safety?

## Assistant
Pretraining gives Llama2 its broad language modeling capability and general world knowledge. Supervised fine-tuning then reshapes that base capability toward instruction following by teaching the model how to respond in a helpful conversational format. RLHF further adjusts behavior by rewarding outputs that align better with human preferences, especially around helpfulness and harmlessness.

The main trade-off is that each stage improves one dimension while creating pressure on another. Stronger alignment can make responses safer and more consistent, but it can also narrow the distribution of outputs and sometimes reduce openness or creativity. In the current app, the hybrid mode is useful because it combines retrieved passages from the paper with a local Ollama-served Llama2 model, which makes the answer more structured and inspectable than a model-only reply.

## User
What evidence in the paper supports that interpretation?

## Assistant
The retrieved passages describe the staged pipeline from pretraining to supervised fine-tuning to reinforcement learning from human feedback. They also discuss safety tuning, red teaming, and evaluation benchmarks, which show that helpfulness improvements were pursued alongside safety constraints rather than as separate concerns.
""",
        encoding="utf-8",
    )

    COMPLEX_QUERY.write_text(
        """# Complex Query Example

## Query
Why does Llama2-Chat outperform many open-source baselines, and how do the paper's training and safety choices contribute to that result?

## Expected Hybrid Response Pattern
The best answer should connect benchmark gains to the staged training pipeline. It should explain that pretraining improves core language competence, supervised fine-tuning improves instruction following, and RLHF helps align outputs with user expectations. It should also mention that safety tuning and red teaming improve the quality of interactive behavior, but that these steps create trade-offs around openness and response diversity. Finally, it should reference retrieved evidence from the paper rather than relying only on generic model knowledge, because the live Ollama smoke test showed that fluent answers can still drift when evidence control is weak.
""",
        encoding="utf-8",
    )


def main() -> None:
    draw_architecture_diagram()
    write_markdown()
    write_sample_outputs()
    build_pdf()
    print(f"Wrote report markdown to: {REPORT_MD}")
    print(f"Wrote report PDF to: {REPORT_PDF}")
    print(f"Wrote architecture diagram to: {DIAGRAM_PNG}")


if __name__ == "__main__":
    main()
