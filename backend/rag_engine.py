"""
Multi-file, multi-format RAG engine.

A "workspace" is a bag of files (PDF, DOCX, PPTX, XLSX/CSV, TXT/MD) that get
searched together. Every chunk — a page-block, a paragraph, a table row, a
slide, a spreadsheet row — is embedded once and cached in memory alongside
which file and location it came from.

Only PDFs carry a bbox/page_size, since only PDF.js gives us pixel-accurate
paragraph highlighting. Other formats are surfaced via their location label
(e.g. "Sheet1, row 8", "Slide 4") and a text snippet instead.
"""
import os
import uuid
import numpy as np

import extractors
from llm_client import embed_texts, embed_query, chat_answer

# workspace_id -> {
#   "files": {file_id: {"filename": str, "ext": str, "path": str}},
#   "chunks": [ {file_id, filename, ext, location, text, page, bbox, page_size} ],
#   "embeddings": np.ndarray (N, D)
# }
_WORKSPACES: dict[str, dict] = {}


def _get_or_create_workspace(workspace_id: str | None) -> str:
    if workspace_id and workspace_id in _WORKSPACES:
        return workspace_id
    new_id = workspace_id or str(uuid.uuid4())
    _WORKSPACES[new_id] = {
        "files": {},
        "chunks": [],
        "embeddings": np.zeros((0, 1), dtype=np.float32),
    }
    return new_id


def add_file(workspace_id: str | None, file_path: str, filename: str) -> dict:
    """Extract + embed one file's chunks, append to the workspace. Returns a summary."""
    workspace_id = _get_or_create_workspace(workspace_id)
    ws = _WORKSPACES[workspace_id]

    ext = os.path.splitext(filename)[1].lower()
    raw_chunks = extractors.extract(file_path, ext)
    if not raw_chunks:
        raise ValueError(
            f"No extractable text found in '{filename}' "
            "(scanned PDF with no text layer, empty file, or unsupported layout)."
        )

    file_id = str(uuid.uuid4())
    ws["files"][file_id] = {"filename": filename, "ext": ext, "path": file_path}

    for c in raw_chunks:
        c["file_id"] = file_id
        c["filename"] = filename
        c["ext"] = ext
    ws["chunks"].extend(raw_chunks)

    new_texts = [c["text"] for c in raw_chunks]
    new_embeddings = embed_texts(new_texts)  # (n, D) normalized

    if ws["embeddings"].shape[0] == 0:
        ws["embeddings"] = new_embeddings
    else:
        ws["embeddings"] = np.vstack([ws["embeddings"], new_embeddings])

    return {
        "workspace_id": workspace_id,
        "file_id": file_id,
        "filename": filename,
        "num_chunks_added": len(raw_chunks),
        "total_files": len(ws["files"]),
        "total_chunks": len(ws["chunks"]),
    }


def list_files(workspace_id: str) -> list[dict]:
    if workspace_id not in _WORKSPACES:
        raise KeyError("Unknown workspace_id")
    ws = _WORKSPACES[workspace_id]
    return [
        {"file_id": fid, "filename": f["filename"], "ext": f["ext"]}
        for fid, f in ws["files"].items()
    ]


def get_file_path(file_id: str, workspace_id: str) -> tuple[str, str]:
    if workspace_id not in _WORKSPACES:
        raise KeyError("Unknown workspace_id")
    files = _WORKSPACES[workspace_id]["files"]
    if file_id not in files:
        raise KeyError("Unknown file_id")
    return files[file_id]["path"], files[file_id]["filename"]


def ask(workspace_id: str, question: str, top_k: int = 6) -> dict:
    if workspace_id not in _WORKSPACES:
        raise KeyError("Unknown workspace_id — upload files first.")

    ws = _WORKSPACES[workspace_id]
    chunks = ws["chunks"]
    embeddings = ws["embeddings"]
    if len(chunks) == 0:
        raise ValueError("This workspace has no files yet.")

    q_vec = embed_query(question)
    sims = embeddings @ q_vec

    order = np.argsort(-sims)
    top_indices = order[:top_k]

    top_chunks = []
    for i in top_indices:
        c = chunks[i]
        top_chunks.append({**c, "score": float(sims[i])})

    answer = chat_answer(
        question,
        [{"page": c.get("location", c.get("filename")), "text": c["text"]} for c in top_chunks],
    )

    # Heatmap: best score per (file_id, location) pair
    best_by_key: dict[tuple, dict] = {}
    for i, s in enumerate(sims):
        c = chunks[i]
        key = (c["file_id"], c["location"])
        s = float(s)
        if key not in best_by_key or s > best_by_key[key]["score"]:
            best_by_key[key] = {"score": s, "chunk_index": i}

    heatmap = []
    for key, entry in best_by_key.items():
        c = chunks[entry["chunk_index"]]
        heatmap.append(
            {
                "file_id": c["file_id"],
                "filename": c["filename"],
                "ext": c["ext"],
                "location": c["location"],
                "score": round(entry["score"], 4),
                "bbox": c["bbox"],
                "page": c["page"],
                "page_size": c["page_size"],
                "snippet": c["text"][:220],
            }
        )
    heatmap.sort(key=lambda h: h["score"], reverse=True)

    top_overall = top_chunks[0] if top_chunks else None

    return {
        "answer": answer,
        "heatmap": heatmap,
        "top_chunks": [
            {
                "file_id": c["file_id"],
                "filename": c["filename"],
                "ext": c["ext"],
                "location": c["location"],
                "score": round(c["score"], 4),
                "bbox": c["bbox"],
                "page": c["page"],
                "page_size": c["page_size"],
                "text": c["text"],
            }
            for c in top_chunks
        ],
        "best_chunk": (
            {
                "file_id": top_overall["file_id"],
                "filename": top_overall["filename"],
                "ext": top_overall["ext"],
                "location": top_overall["location"],
                "page": top_overall["page"],
                "bbox": top_overall["bbox"],
                "page_size": top_overall["page_size"],
                "text": top_overall["text"],
            }
            if top_overall
            else None
        ),
    }
