import hashlib
import os
import pickle
import re
from io import BytesIO
from pathlib import Path

import faiss
import numpy as np
import requests
from pypdf import PdfReader

OLLAMA_URL = "http://localhost:11434"
LOCAL_CHAT_MODEL = "qwen2.5:1.5b"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
MODEL_DIR = Path(__file__).parent / ".databuddy_cache" / "models"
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


_embedder = None


def create_embeddings(texts):
    """Turn texts into normalised vectors. The same model is used in both modes."""
    global _embedder
    if _embedder is None:
        from fastembed import TextEmbedding

        _embedder = TextEmbedding(EMBED_MODEL, cache_dir=str(MODEL_DIR))
    vectors = np.array(list(_embedder.embed(texts, batch_size=32)), dtype=np.float32)
    faiss.normalize_L2(vectors)
    return vectors


def make_index(chunks, vectors, files):
    """Build a FAISS index. Inner product of normalised vectors = cosine similarity."""
    store = None
    if chunks:
        store = faiss.IndexFlatIP(vectors.shape[1])
        store.add(vectors)
    return {"chunks": chunks, "vectors": vectors, "faiss": store, "files": files}


def add_to_index(index, chunks, vectors):
    """Return a new index with extra chunks, leaving the main index unchanged."""
    if index["chunks"]:
        vectors = np.vstack([index["vectors"], vectors])
    return make_index(index["chunks"] + chunks, vectors, index["files"])


def build_index(documents_dir, cache_dir):
    documents_path = Path(documents_dir)
    cache_path = Path(cache_dir)
    documents_path.mkdir(parents=True, exist_ok=True)
    cache_path.mkdir(parents=True, exist_ok=True)
    cache_file = cache_path / "faiss_cache.pkl"

    old_cache = {}
    if cache_file.exists():
        try:
            with open(cache_file, "rb") as file:
                old_cache = pickle.load(file)
        except Exception:
            old_cache = {}

    new_cache = {}
    all_chunks, all_vectors, files = [], [], []
    for path in sorted(documents_path.glob("*.pdf")):
        key = f"{EMBED_MODEL}:{_file_hash(path)}"
        item = old_cache.get(key)
        if item is None:
            chunks = split_into_chunks(extract_pdf_path(path))
            vectors = create_embeddings([c["text"] for c in chunks]) if chunks else None
            item = {"chunks": chunks, "vectors": vectors}
        new_cache[key] = item
        files.append(path.name)
        if item["chunks"]:
            all_chunks.extend(item["chunks"])
            all_vectors.append(item["vectors"])

    temp_file = cache_file.with_suffix(".tmp")
    with open(temp_file, "wb") as file:
        pickle.dump(new_cache, file, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temp_file, cache_file)

    vectors = np.vstack(all_vectors) if all_vectors else None
    return make_index(all_chunks, vectors, files)


def retrieve_documents(question, index, top_k=4):
    if index["faiss"] is None:
        return []
    scores, ids = index["faiss"].search(create_embeddings([question]), top_k)
    return [
        {**index["chunks"][i], "score": float(score)}
        for score, i in zip(scores[0], ids[0])
        if i >= 0
    ]


SMALL_TALK = [
    (r"(hi+|hello+|hey+|salam|assalam ?o ?alaikum|assalamu ?alaikum|aoa|good (morning|afternoon|evening))( there| databuddy)?",
     "Hello! 👋 I'm DataBuddy, your database study assistant. What would you like to learn today?"),
    (r"(how are you|how r u|how are you doing)",
     "I'm doing well, thank you for asking! Which database topic can I help you with?"),
    (r"(thanks|thank you|thank u|thankyou|jazakallah)( so much| very much| a lot| databuddy)?",
     "You're welcome! 😊 Ask me anything else about databases."),
    (r"(bye+|goodbye|good bye|see you|see ya|allah hafiz|khuda hafiz|good night)( databuddy)?",
     "Goodbye! 👋 Good luck with your studies."),
    (r"(who are you|what are you|what can you do|help)",
     "I'm DataBuddy AI. I answer questions about DBMS, database design and Microsoft SQL Server "
     "using my documents, and show the pages I used."),
    (r"(ok|okay|great|nice|cool|good)",
     "Great! Ask me another database question whenever you're ready."),
]


def small_talk_reply(text):
    """Answer greetings and goodbyes directly. Real questions return None."""
    cleaned = " ".join(re.sub(r"[^a-z ]", " ", text.lower()).split())
    for pattern, reply in SMALL_TALK:
        if re.fullmatch(pattern, cleaned):
            return reply
    return None


def _chat(messages, mode, api_key, max_tokens):
    if mode == "cloud":
        if not api_key:
            raise RuntimeError("Groq API key is missing. Add GROQ_API_KEY in Streamlit Secrets.")
        response = requests.post(
            GROQ_URL,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={"model": GROQ_MODEL, "messages": messages, "temperature": 0.2,
                  "reasoning_effort": "low", "max_completion_tokens": max_tokens},
            timeout=120,
        )
        if response.status_code == 429:
            raise RuntimeError("The free Groq limit was reached. Please wait a minute and try again.")
        response.raise_for_status()
        return (response.json()["choices"][0]["message"]["content"] or "").strip()

    response = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={"model": LOCAL_CHAT_MODEL, "messages": messages, "stream": False,
              "options": {"temperature": 0.2}},
        timeout=180,
    )
    response.raise_for_status()
    return response.json()["message"]["content"].strip()


def rewrite_question(question, history, mode, api_key):
    """Turn a follow-up such as "give an example of it" into a complete question."""
    if not history:
        return question
    talk = "\n".join(f"{m['role']}: {m['content'][:500]}" for m in history[-4:])
    prompt = (
        "Rewrite the last message as one complete, standalone question, using the "
        "conversation only to replace words such as 'it' or 'that'. If it is already "
        "complete or starts a new topic, return it unchanged. Return only the question.\n\n"
        f"CONVERSATION:\n{talk}\n\nLAST MESSAGE: {question}"
    )
    try:
        rewritten = _chat([{"role": "user", "content": prompt}], mode, api_key, 600) or question
    except Exception:
        rewritten = question
    # Small models sometimes leave "it" unchanged, so add the previous question.
    if rewritten == question and re.search(r"\b(it|its|that|this|them|those|more)\b", question.lower()):
        previous = [m["content"] for m in history if m["role"] == "user"]
        if previous:
            return f"{previous[-1]} {question}"
    return rewritten


OUT_OF_SCOPE_REPLY = (
    "Sorry, I can only help with databases: DBMS concepts, database design, SQL and "
    "Microsoft SQL Server. Please ask me something about those."
)


DB_WORDS = re.compile(
    r"\b(sql|t-sql|dbms|rdbms|databases?|tables?|quer(y|ies)|(primary|foreign|candidate|composite) keys?|"
    r"normali[sz]\w*|[123]nf|joins?|index(es)?|views?|schema|transactions?|acid|deadlocks?|triggers?|"
    r"stored procedures?|tuples?|entit(y|ies)|constraints?|cardinality)\b",
    re.IGNORECASE,
)
MIN_SCORE = 0.66  # FAISS similarity needed when the question has no database word


def is_in_scope(question, chunks):
    """Checked in code, so it works even if a small model ignores instructions."""
    if DB_WORDS.search(question):
        return True
    return bool(chunks) and chunks[0]["score"] >= MIN_SCORE


def generate_answer(question, retrieved_chunks, mode="local", api_key=None, has_attachment=False):
    """Return (answer, sources). Unrelated questions get no sources."""
    if not has_attachment and not is_in_scope(question, retrieved_chunks):
        return OUT_OF_SCOPE_REPLY, []

    context = "\n\n---\n\n".join(
        f"Source: {item['file']} | Page: {item['page']}\n{item['text']}"
        for item in retrieved_chunks
    )
    allowed = "databases, DBMS, database design, SQL or Microsoft SQL Server"
    if has_attachment:
        allowed += ", or about the PDF the student attached"
    system_prompt = (
        "You are DataBuddy AI, a friendly and accurate Database Management Systems tutor. "
        f"If the question is not about {allowed}, reply with exactly OUT_OF_SCOPE and nothing else. "
        "Otherwise answer using the supplied document context, in clear, student-friendly language. "
        "Use Microsoft SQL Server and T-SQL syntax for SQL examples. You may write your own short examples. "
        "If the context does not contain enough information, say so clearly before adding general knowledge. "
        "Use headings or short bullet lists when they improve clarity."
    )
    user_prompt = f"RETRIEVED CONTEXT:\n{context}\n\nSTUDENT QUESTION:\n{question}"
    answer = _chat(
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        mode, api_key, 1800,
    )
    if "OUT_OF_SCOPE" in answer:
        return OUT_OF_SCOPE_REPLY, []
    return answer, retrieved_chunks
