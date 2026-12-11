import hashlib
import math
import os
import pickle
import re
import time
from io import BytesIO
from pathlib import Path

import numpy as np
import requests
from pypdf import PdfReader

OLLAMA_URL = "http://localhost:11434"
LOCAL_CHAT_MODEL = "qwen2.5:1.5b"
LOCAL_EMBED_MODEL = "nomic-embed-text"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "openai/gpt-oss-20b"


def extract_pdf_path(file_path):
    reader = PdfReader(str(file_path))
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append({"text": text, "page": page_number, "file": Path(file_path).name})
    return pages


def extract_pdf_bytes(file_bytes, filename):
    reader = PdfReader(BytesIO(file_bytes))
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append({"text": text, "page": page_number, "file": filename})
    return pages


def split_into_chunks(pages, chunk_size=1100, overlap=160):
    chunks = []
    for page in pages:
        text = re.sub(r"\s+", " ", page["text"]).strip()
        start = 0
        while start < len(text):
            piece = text[start:start + chunk_size].strip()
            if piece:
                chunks.append({"text": piece, "page": page["page"], "file": page["file"]})
            start += chunk_size - overlap
    return chunks


def _file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def create_embeddings(texts):
    all_embeddings = []
    batch_size = 16
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        response = requests.post(
            f"{OLLAMA_URL}/api/embed",
            json={"model": LOCAL_EMBED_MODEL, "input": batch},
            timeout=240,
        )
        response.raise_for_status()
        all_embeddings.extend(response.json()["embeddings"])
    return all_embeddings


def _build_local_index(documents_dir, cache_dir):
    documents_path = Path(documents_dir)
    cache_path = Path(cache_dir)
    documents_path.mkdir(parents=True, exist_ok=True)
    cache_path.mkdir(parents=True, exist_ok=True)
    index_file = cache_path / "local_index.pkl"

    old_cache = {}
    if index_file.exists():
        try:
            with open(index_file, "rb") as file:
                old_cache = pickle.load(file)
        except Exception:
            old_cache = {}

    pdf_paths = sorted(documents_path.glob("*.pdf"))
    new_cache = {}
    newly_processed = []
    for path in pdf_paths:
        fingerprint = _file_hash(path)
        if fingerprint in old_cache:
            new_cache[fingerprint] = old_cache[fingerprint]
            continue
        pages = extract_pdf_path(path)
        chunks = split_into_chunks(pages)
        embeddings = create_embeddings([item["text"] for item in chunks]) if chunks else []
        new_cache[fingerprint] = {"filename": path.name, "chunks": chunks, "embeddings": embeddings}
        newly_processed.append(path.name)

    temp_file = index_file.with_suffix(".tmp")
    with open(temp_file, "wb") as file:
        pickle.dump(new_cache, file, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temp_file, index_file)

    all_chunks, all_embeddings, files = [], [], []
    for item in new_cache.values():
        all_chunks.extend(item["chunks"])
        all_embeddings.extend(item["embeddings"])
        files.append(item["filename"])
    return {"chunks": all_chunks, "embeddings": all_embeddings, "files": sorted(files), "new_files": newly_processed, "mode": "local"}


def _tokens(text):
    return re.findall(r"[a-z0-9_]+", text.lower())


class BM25Index:
    """Small dependency-free BM25 index for the hosted version."""
    def __init__(self, chunks, k1=1.5, b=0.75):
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.doc_tokens = [_tokens(item["text"]) for item in chunks]
        self.doc_lengths = [len(tokens) for tokens in self.doc_tokens]
        self.avg_length = sum(self.doc_lengths) / max(1, len(self.doc_lengths))
        self.document_frequency = {}
        for tokens in self.doc_tokens:
            for token in set(tokens):
                self.document_frequency[token] = self.document_frequency.get(token, 0) + 1
        self.total_docs = len(self.doc_tokens)

    def search(self, question, top_k=4):
        query_tokens = set(_tokens(question))
        if not query_tokens or not self.chunks:
            return []
        scores = []
        for index, tokens in enumerate(self.doc_tokens):
            if not tokens:
                continue
            frequencies = {}
            for token in tokens:
                frequencies[token] = frequencies.get(token, 0) + 1
            score = 0.0
            length = self.doc_lengths[index]
            for token in query_tokens:
                frequency = frequencies.get(token, 0)
                if not frequency:
                    continue
                df = self.document_frequency.get(token, 0)
                idf = math.log(1 + (self.total_docs - df + 0.5) / (df + 0.5))
                denominator = frequency + self.k1 * (1 - self.b + self.b * length / max(1, self.avg_length))
                score += idf * (frequency * (self.k1 + 1)) / denominator
            if score > 0:
                scores.append((score, index))
        scores.sort(reverse=True)
        return [{**self.chunks[index], "score": score} for score, index in scores[:top_k]]


def _cosine_similarity(a, b):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denominator) if denominator else 0.0


def retrieve_documents(question, index, top_k=4):
    if index["mode"] == "cloud":
        return index["bm25"].search(question, top_k=top_k)
    if not index["chunks"]:
        return []
    query_embedding = create_embeddings([question])[0]
    scores = [(_cosine_similarity(query_embedding, vector), i) for i, vector in enumerate(index["embeddings"])]
    scores.sort(reverse=True)
    return [{**index["chunks"][i], "score": score} for score, i in scores[:top_k]]


def generate_answer(question, retrieved_chunks, mode="local", api_key=None, history=None):
    if not retrieved_chunks:
        return "I couldn't find relevant information for that question in the available DBMS documents. Try asking with a more specific database-related term, or add a relevant document."

    context_parts = []
    for item in retrieved_chunks:
        context_parts.append(f"Source: {item['file']} | Page: {item['page']}\n{item['text']}")
    context = "\n\n---\n\n".join(context_parts)
    system_prompt = (
        "You are DataBuddy AI, a friendly and accurate Database Management Systems tutor. "
        "Answer using the supplied retrieved document context. Explain in clear, student-friendly language. "
        "Use Microsoft SQL Server and T-SQL syntax for SQL examples. Do not claim that unsupported details came from the documents. "
        "If the context does not contain enough information, say so clearly. Distinguish general explanation from source-supported facts. "
        "Use headings or short bullet lists when they improve clarity."
    )
    user_prompt = f"RETRIEVED DBMS CONTEXT:\n{context}\n\nSTUDENT QUESTION:\n{question}"
    messages = [{"role": "system", "content": system_prompt}]
    if history:
        messages.extend(history[-4:])
    messages.append({"role": "user", "content": user_prompt})

    if mode == "cloud":
        if not api_key:
            raise RuntimeError("Groq API key is missing. Add GROQ_API_KEY in Streamlit Secrets.")
        response = requests.post(
            GROQ_URL,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={"model": GROQ_MODEL, "messages": messages, "temperature": 0.2, "max_completion_tokens": 1200},
            timeout=120,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]

    response = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={"model": LOCAL_CHAT_MODEL, "messages": messages, "stream": False, "options": {"temperature": 0.2}},
        timeout=180,
    )
    response.raise_for_status()
    return response.json()["message"]["content"]


def build_index(mode, documents_dir, cache_dir):
    if mode == "local":
        return _build_local_index(documents_dir, cache_dir)
    documents_path = Path(documents_dir)
    documents_path.mkdir(parents=True, exist_ok=True)
    pages, files = [], []
    for path in sorted(documents_path.glob("*.pdf")):
        pages.extend(extract_pdf_path(path))
        files.append(path.name)
    chunks = split_into_chunks(pages)
    return {"chunks": chunks, "embeddings": [], "files": files, "new_files": files, "mode": "cloud", "bm25": BM25Index(chunks)}
