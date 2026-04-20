from __future__ import annotations

from src.config import CONFIG
from src.document_store import ensure_paper_available


def main() -> None:
    pdf_path = ensure_paper_available(CONFIG)
    print(f"Saved research paper to: {pdf_path}")


if __name__ == "__main__":
    main()
