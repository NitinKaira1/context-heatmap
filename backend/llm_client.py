"""
Thin client for two local llama.cpp `llama-server` instances:
  - CHAT_URL:      your Qwen instruct model, for generating the final answer
  - EMBED_URL:     a dedicated embedding model (e.g. bge-base-en-v1.5), for retrieval

Both are just the OpenAI-compatible HTTP server that ships with llama.cpp
(`llama-server.exe` in your llama-b9606-bin-win-cpu-x64 folder).
"""
import os
import requests
import numpy as np
from dotenv import load_dotenv

load_dotenv()

CHAT_URL = os.environ.get("CHAT_URL", "http://127.0.0.1:8080")
EMBED_URL = os.environ.get("EMBED_URL", "http://127.0.0.1:8081")

TIMEOUT = 120


def embed_texts(texts: list[str]) -> np.ndarray:
    """Embed a list of strings, return an (N, D) float32 array, L2-normalized."""
    if not texts:
        return np.zeros((0, 1), dtype=np.float32)

    vectors = []
    # llama-server's /v1/embeddings accepts a batch via "input": [...]
    try:
        r = requests.post(
            f"{EMBED_URL}/v1/embeddings",
            json={"input": texts},
            timeout=TIMEOUT,
        )
        r.raise_for_status()
        data = r.json()["data"]
        vectors = [d["embedding"] for d in data]
    except Exception:
        # Fallback: older llama.cpp server, one at a time via /embedding
        vectors = []
        for t in texts:
            r = requests.post(f"{EMBED_URL}/embedding", json={"content": t}, timeout=TIMEOUT)
            r.raise_for_status()
            body = r.json()
            vec = body["embedding"] if "embedding" in body else body[0]["embedding"]
            vectors.append(vec)

    arr = np.array(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


def embed_query(text: str) -> np.ndarray:
    return embed_texts([text])[0]


def chat_answer(question: str, context_blocks: list[dict], temperature: float = 0.2) -> str:
    """
    context_blocks: list of {"page": int, "text": str} already selected as top-k.
    Builds a grounded prompt and asks the chat model to answer using only that context.
    """
    context_str = "\n\n".join(
        f"[Page {b['page']}]\n{b['text']}" for b in context_blocks
    )
    system = (
        "You are a precise assistant answering questions about a PDF document. "
        "Only use the provided context. If the context does not contain the answer, "
        "say so clearly instead of guessing. When you use a fact, mention which page "
        "it came from, e.g. '(page 12)'."
    )
    user = f"Context from the document:\n\n{context_str}\n\nQuestion: {question}"

    r = requests.post(
        f"{CHAT_URL}/v1/chat/completions",
        json={
            "model": "local",
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "max_tokens": 700,
        },
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]
