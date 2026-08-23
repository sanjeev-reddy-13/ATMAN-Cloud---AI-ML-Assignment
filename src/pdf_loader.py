from dataclasses import dataclass
from pathlib import Path
import re

from pypdf import PdfReader


@dataclass
class PageText:
    document: str
    page: int
    text: str


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = text.replace("\x7f", "-")
    text = text.replace("\ufffd", "-")
    text = text.replace("\u2013", "-")
    text = text.replace("\u2014", "-")
    text = text.replace("\u2018", "'")
    text = text.replace("\u2019", "'")
    text = text.replace("\u201c", '"')
    text = text.replace("\u201d", '"')
    text = re.sub(
        r"(?<!@)\b(?:https?://)?(?:www\.)?[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?:/[^\s]*)?",
        "",
        text,
    )
    text = re.sub(r"\bApply at\s+with proof of eligibility\.?", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_pdf_pages(pdf_path: Path) -> list[PageText]:
    reader = PdfReader(str(pdf_path))
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        extracted = page.extract_text() or ""
        cleaned = clean_text(extracted)
        if cleaned:
            pages.append(
                PageText(
                    document=pdf_path.name,
                    page=page_number,
                    text=cleaned,
                )
            )

    return pages


def load_all_pdfs(pdf_dir: Path) -> list[PageText]:
    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {pdf_dir}")

    pages = []
    for pdf_path in pdf_files:
        pages.extend(load_pdf_pages(pdf_path))
    return pages
