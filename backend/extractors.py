"""
One extractor per file type. Every extractor returns a list of chunk dicts
with the same shape, so rag_engine can treat them identically:

    {
        "location": str,        e.g. "Page 3", "Paragraph 12", "Sheet1 row 8", "Slide 4"
        "text": str,
        "page": int | None,     only PDFs have a real page number for the viewer
        "bbox": [x0,y0,x1,y1] | None,   only PDFs have a highlightable box
        "page_size": [w,h] | None,
    }
"""
import fitz  # PyMuPDF
import docx
from pptx import Presentation
import pandas as pd

MIN_CHUNK_CHARS = 40


def extract_pdf(path: str) -> list[dict]:
    doc = fitz.open(path)
    chunks = []
    for page_index in range(len(doc)):
        page = doc[page_index]
        page_w, page_h = page.rect.width, page.rect.height
        for b in page.get_text("blocks"):
            x0, y0, x1, y1, text = b[0], b[1], b[2], b[3], b[4]
            text = text.strip()
            if len(text) < MIN_CHUNK_CHARS:
                continue
            chunks.append(
                {
                    "location": f"Page {page_index + 1}",
                    "text": text,
                    "page": page_index + 1,
                    "bbox": [x0, y0, x1, y1],
                    "page_size": [page_w, page_h],
                }
            )
    doc.close()
    return chunks


def extract_docx(path: str) -> list[dict]:
    d = docx.Document(path)
    chunks = []
    for i, para in enumerate(d.paragraphs):
        text = para.text.strip()
        if len(text) < MIN_CHUNK_CHARS:
            continue
        chunks.append(
            {
                "location": f"Paragraph {i + 1}",
                "text": text,
                "page": None,
                "bbox": None,
                "page_size": None,
            }
        )
    # Tables often carry the real content in reports/specs
    for t_idx, table in enumerate(d.tables):
        for r_idx, row in enumerate(table.rows):
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if not cells:
                continue
            text = " | ".join(cells)
            if len(text) < MIN_CHUNK_CHARS:
                continue
            chunks.append(
                {
                    "location": f"Table {t_idx + 1}, row {r_idx + 1}",
                    "text": text,
                    "page": None,
                    "bbox": None,
                    "page_size": None,
                }
            )
    return chunks


def extract_pptx(path: str) -> list[dict]:
    prs = Presentation(path)
    chunks = []
    for i, slide in enumerate(prs.slides):
        texts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                t = shape.text_frame.text.strip()
                if t:
                    texts.append(t)
        combined = "\n".join(texts).strip()
        if len(combined) < MIN_CHUNK_CHARS:
            continue
        chunks.append(
            {
                "location": f"Slide {i + 1}",
                "text": combined,
                "page": None,
                "bbox": None,
                "page_size": None,
            }
        )
    return chunks


def extract_spreadsheet(path: str) -> list[dict]:
    """Handles .xlsx, .xls, .csv. One chunk per non-empty row: 'col: val, col: val'."""
    chunks = []
    if path.lower().endswith(".csv"):
        sheets = {"Sheet1": pd.read_csv(path)}
    else:
        sheets = pd.read_excel(path, sheet_name=None)  # dict of {sheet_name: df}

    for sheet_name, df in sheets.items():
        df = df.dropna(how="all")
        for row_idx, row in df.iterrows():
            parts = [f"{col}: {val}" for col, val in row.items() if pd.notna(val) and str(val).strip()]
            if not parts:
                continue
            text = ", ".join(parts)
            if len(text) < MIN_CHUNK_CHARS:
                continue
            chunks.append(
                {
                    "location": f"{sheet_name}, row {row_idx + 2}",  # +2: header row + 0-index
                    "text": text,
                    "page": None,
                    "bbox": None,
                    "page_size": None,
                }
            )
    return chunks


def extract_text(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read()
    paragraphs = [p.strip() for p in raw.split("\n\n")]
    chunks = []
    for i, p in enumerate(paragraphs):
        if len(p) < MIN_CHUNK_CHARS:
            continue
        chunks.append(
            {
                "location": f"Paragraph {i + 1}",
                "text": p,
                "page": None,
                "bbox": None,
                "page_size": None,
            }
        )
    return chunks


EXTRACTORS = {
    ".pdf": extract_pdf,
    ".docx": extract_docx,
    ".pptx": extract_pptx,
    ".xlsx": extract_spreadsheet,
    ".xls": extract_spreadsheet,
    ".csv": extract_spreadsheet,
    ".txt": extract_text,
    ".md": extract_text,
}


def extract(path: str, ext: str) -> list[dict]:
    fn = EXTRACTORS.get(ext.lower())
    if fn is None:
        raise ValueError(f"Unsupported file type: {ext}")
    return fn(path)
