import json
import os
import time
import uuid
from pathlib import Path

import streamlit as st

from rag import (
    build_index,
    extract_pdf_bytes,
    split_into_chunks,
    create_embeddings,
    retrieve_documents,
    generate_answer,
    BM25Index,
)

BASE_DIR = Path(__file__).parent
DOCUMENTS_DIR = BASE_DIR / "documents"
CACHE_DIR = BASE_DIR / ".databuddy_cache"
CHAT_DIR = BASE_DIR / ".databuddy_chats"
CHAT_FILE = CHAT_DIR / "chat_history.json"

st.set_page_config(
    page_title="DataBuddy AI",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --db-navy: #14233f;
        --db-blue: #3767d5;
        --db-light: #f4f7fc;
        --db-border: #e4eaf3;
    }
    .stApp { background: var(--db-light); }
    .main .block-container {
        max-width: 1180px;
        padding-top: 1.6rem;
        padding-bottom: 5rem;
    }
    [data-testid="stSidebar"] {
        background: #14233f;
        border-right: 1px solid #263a5e;
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.1rem; }
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] small {
        color: #edf3ff !important;
    }
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
        color: #b9c8e3 !important;
    }

    /* Sidebar buttons: keep labels visible in every state. */
    [data-testid="stSidebar"] div[data-testid="stButton"] button {
        width: 100% !important;
        min-height: 2.55rem !important;
        border-radius: 10px !important;
        border: 1px solid #52698f !important;
        background-color: #1d3153 !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        text-align: left !important;
        justify-content: flex-start !important;
        white-space: normal !important;
        overflow-wrap: anywhere !important;
        padding: .45rem .7rem !important;
        opacity: 1 !important;
    }
    [data-testid="stSidebar"] div[data-testid="stButton"] button *,
    [data-testid="stSidebar"] div[data-testid="stButton"] button p,
    [data-testid="stSidebar"] div[data-testid="stButton"] button span,
    [data-testid="stSidebar"] div[data-testid="stButton"] button div {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        opacity: 1 !important;
    }
    [data-testid="stSidebar"] div[data-testid="stButton"] button:hover {
        border-color: #9bbaff !important;
        background-color: #31517f !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }

    .db-hero {
        background: linear-gradient(120deg, #14233f, #315fae);
        padding: 1.55rem 1.8rem;
        border-radius: 20px;
        color: white;
        margin-bottom: 1.25rem;
        box-shadow: 0 12px 30px rgba(26, 55, 105, .13);
    }
    .db-hero h1 {
        color: white !important;
        margin: 0;
        font-size: 2.15rem;
        letter-spacing: -.5px;
    }
    .db-hero p { color: #e0eaff; margin: .45rem 0 0 0; }
    .db-pill {
        display: inline-block;
        border: 1px solid rgba(255,255,255,.38);
        border-radius: 30px;
        padding: 4px 11px;
        font-size: 11px;
        letter-spacing: .7px;
        margin-bottom: 10px;
    }
    div[data-testid="stChatMessage"] {
        background: #ffffff;
        border: 1px solid var(--db-border);
        border-radius: 16px;
        padding: 1rem 1.1rem;
        box-shadow: 0 3px 12px rgba(30, 55, 90, .035);
    }
    .stChatInput textarea { border-radius: 14px !important; }
    div.stButton > button { border-radius: 11px; }
    .db-muted { color: #66748b; font-size: .94rem; }
    .db-section-label {
        color: #b9c8e3;
        font-size: .76rem;
        font-weight: 700;
        letter-spacing: .09em;
        text-transform: uppercase;
        margin: .25rem 0 .55rem 0;
    }
    .db-attachment-note {
        color: #66748b;
        font-size: .88rem;
        margin-top: -.35rem;
        margin-bottom: .8rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_mode():
    try:
        return st.secrets.get(
            "DATABUDDY_MODE", os.getenv("DATABUDDY_MODE", "local")
        ).lower()
    except Exception:
        return os.getenv("DATABUDDY_MODE", "local").lower()


@st.cache_resource(show_spinner=False)
def load_knowledge_base(mode, documents_dir, cache_dir):
    return build_index(mode, documents_dir, cache_dir)


def make_empty_chat():
    """Create a fresh conversation for the current visitor/session."""
    first_id = str(uuid.uuid4())
    first_chat = {
        "title": "New chat",
        "messages": [],
        "updated": time.time(),
    }
    return {first_id: first_chat}, first_id


def save_chats():
    """Persist chat history only in local mode, never in the shared cloud app."""
    if get_mode() == "cloud":
        return

    CHAT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "current_chat": st.session_state.current_chat,
        "chats": st.session_state.chats,
    }
    temporary_file = CHAT_FILE.with_suffix(".tmp")
    with temporary_file.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
    temporary_file.replace(CHAT_FILE)


def load_chats():
    """Load saved local conversations or create a fresh conversation."""
    if CHAT_FILE.exists():
        try:
            with CHAT_FILE.open("r", encoding="utf-8") as file:
                payload = json.load(file)
            chats = payload.get("chats", {})
            if isinstance(chats, dict) and chats:
                current_id = payload.get("current_chat")
                if current_id not in chats:
                    current_id = next(reversed(chats))
                return chats, current_id
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass

    return make_empty_chat()


def init_state(mode):
    if mode == "cloud":
        # Remove the legacy shared cloud history file created by older versions.
        # This does not affect the local copy of the project or its chat history.
        try:
            CHAT_FILE.unlink(missing_ok=True)
        except OSError:
            pass
        # Cloud chat history must never be loaded from or saved to a shared file.
        # Initialize once for each visitor's Streamlit session.
        if not st.session_state.get("_db_cloud_session_initialized", False):
            st.session_state.chats, st.session_state.current_chat = make_empty_chat()
            st.session_state.chat_documents = {}
            st.session_state._db_cloud_session_initialized = True
    elif "chats" not in st.session_state:
        st.session_state.chats, st.session_state.current_chat = load_chats()
        save_chats()

    if "pending_question" not in st.session_state:
        st.session_state.pending_question = ""
    # Uploaded PDF chunks remain only in this visitor's session and chat.
    if "chat_documents" not in st.session_state:
        st.session_state.chat_documents = {}


def create_new_chat():
    new_id = str(uuid.uuid4())
    st.session_state.chats[new_id] = {
        "title": "New chat",
        "messages": [],
        "updated": time.time(),
    }
    st.session_state.current_chat = new_id
    save_chats()


def make_chat_title(question):
    clean_title = " ".join(question.strip().split())
    if len(clean_title) > 32:
        return clean_title[:31].rstrip() + "…"
    return clean_title or "New chat"


def render_sources(sources):
    if sources:
        with st.expander("📖 Sources used"):
            for source in sources:
                st.markdown(
                    f"**{source.get('file', 'Document')}** · "
                    f"Page {source.get('page', '?')}"
                )


def add_chat_pdf(uploaded_file, chat_id, mode):
    """Read a PDF into this chat only; never save it in the main knowledge base."""
    file_bytes = uploaded_file.getvalue()
    pages = extract_pdf_bytes(file_bytes, uploaded_file.name)
    new_chunks = split_into_chunks(pages)

    if not new_chunks:
        raise ValueError(
            "No readable text was found in this PDF. "
            "Please use a text-based PDF rather than a scanned image PDF."
        )

    if mode == "local":
        new_embeddings = create_embeddings(
            [item["text"] for item in new_chunks]
        )
    else:
        new_embeddings = []

    chat_data = st.session_state.chat_documents.setdefault(
        chat_id,
        {"chunks": [], "embeddings": [], "files": []},
    )
    chat_data["chunks"].extend(new_chunks)
    chat_data["embeddings"].extend(new_embeddings)
    if uploaded_file.name not in chat_data["files"]:
        chat_data["files"].append(uploaded_file.name)

    return len(new_chunks)


def build_chat_index(base_index, chat_id, mode):
    """Combine the permanent knowledge base with only the current chat's PDFs."""
    chat_data = st.session_state.chat_documents.get(
        chat_id, {"chunks": [], "embeddings": [], "files": []}
    )
    if not chat_data["chunks"]:
        return base_index

    combined_chunks = base_index["chunks"] + chat_data["chunks"]

    if mode == "local":
        combined_embeddings = (
            base_index["embeddings"] + chat_data["embeddings"]
        )
        return {
            **base_index,
            "chunks": combined_chunks,
            "embeddings": combined_embeddings,
        }

    return {
        **base_index,
        "chunks": combined_chunks,
        "bm25": BM25Index(combined_chunks),
    }


mode = get_mode()
if mode not in ("local", "cloud"):
    mode = "local"
init_state(mode)

st.markdown(
    """
    <div class="db-hero">
      <span class="db-pill">DATABASE LEARNING ASSISTANT</span>
      <h1>📘 DataBuddy AI</h1>
      <p>Understand DBMS concepts, database design and Microsoft SQL Server — one question at a time.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## 📘 DataBuddy AI")
    st.caption("Your personal DBMS study companion")
    st.divider()

    st.markdown(
        '<div class="db-section-label">Your conversations</div>',
        unsafe_allow_html=True,
    )
    if st.button(
        "＋  New chat",
        key="new_chat_button",
        use_container_width=True,
    ):
        create_new_chat()
        st.rerun()

    ordered_chats = sorted(
        st.session_state.chats.items(),
        key=lambda item: item[1].get("updated", 0),
        reverse=True,
    )
    for chat_id, saved_chat in ordered_chats:
        title = saved_chat.get("title") or "New chat"
        prefix = "●  " if chat_id == st.session_state.current_chat else "　 "
        if st.button(
            prefix + title,
            key=f"open_chat_{chat_id}",
            use_container_width=True,
            help=title,
        ):
            st.session_state.current_chat = chat_id
            save_chats()
            st.rerun()

    st.divider()
    st.markdown(
        '<div class="db-section-label">Knowledge base</div>',
        unsafe_allow_html=True,
    )
    if mode == "local":
        st.caption("Local mode · Ollama · Can work offline")
    else:
        st.caption("Public mode · Groq API · Internet required")

    st.caption(
        "The main DBMS knowledge base is managed by the app owner. "
        "Its PDFs are loaded from the documents folder."
    )

    st.divider()
    if st.button(
        "Clear messages in this chat",
        key="clear_chat_button",
        use_container_width=True,
    ):
        st.session_state.chats[st.session_state.current_chat]["messages"] = []
        st.session_state.chats[st.session_state.current_chat]["title"] = "New chat"
        st.session_state.chats[st.session_state.current_chat]["updated"] = time.time()
        # Also remove this chat's temporary PDF context when its messages are cleared.
        st.session_state.chat_documents.pop(st.session_state.current_chat, None)
        save_chats()
        st.rerun()

    if st.button(
        "Delete this chat",
        key="delete_chat_button",
        use_container_width=True,
    ):
        current_id = st.session_state.current_chat
        st.session_state.chats.pop(current_id, None)
        st.session_state.chat_documents.pop(current_id, None)
        if not st.session_state.chats:
            create_new_chat()
        else:
            st.session_state.current_chat = max(
                st.session_state.chats,
                key=lambda item: st.session_state.chats[item].get("updated", 0),
            )
            save_chats()
        st.rerun()

    if mode == "cloud":
        st.caption(
            "Your chats are private to this browser session and are not shared "
            "with other visitors. Cloud chat history is temporary. PDFs attached "
            "to a chat are also temporary."
        )
    else:
        st.caption(
            "Chat history is saved on this computer. PDFs attached to a chat are "
            "temporary and are not added to the permanent knowledge base."
        )

try:
    with st.spinner("Loading DataBuddy's DBMS knowledge base..."):
        base_index = load_knowledge_base(
            mode, str(DOCUMENTS_DIR), str(CACHE_DIR)
        )
except Exception as error:
    st.error(f"Could not load the knowledge base: {error}")
    st.stop()

chat_id = st.session_state.current_chat
chat = st.session_state.chats[chat_id]
chat_index = build_chat_index(base_index, chat_id, mode)

if not base_index["chunks"]:
    st.warning(
        "No readable PDFs were found in the main documents folder. "
        "The app owner needs to add the DBMS knowledge-base PDFs there."
    )
else:
    st.caption(
        f"{len(base_index['files'])} main knowledge-base PDF(s)  ·  "
        f"{len(base_index['chunks'])} searchable main-document chunks"
    )

st.markdown(f"### {chat.get('title', 'New chat')}")

# Show the PDFs attached only to the currently selected conversation.
current_chat_files = st.session_state.chat_documents.get(
    chat_id, {"files": []}
)["files"]
if current_chat_files:
    st.markdown("**PDFs attached to this chat**")
    for filename in current_chat_files:
        st.caption(f"📎 {filename}")
    st.markdown(
        '<div class="db-attachment-note">These PDFs are available only in this conversation.</div>',
        unsafe_allow_html=True,
    )

if not chat["messages"]:
    st.markdown("### What would you like to learn today?")
    st.markdown(
        '<p class="db-muted">Choose a suggested question, type your own DBMS question, '
        "or attach a PDF using the plus icon beside the chat box.</p>",
        unsafe_allow_html=True,
    )
    suggestions = [
        "What is a DBMS and why is it used?",
        "Explain primary key vs foreign key.",
        "What is database normalization?",
        "Explain INNER JOIN and LEFT JOIN with T-SQL examples.",
    ]
    columns = st.columns(2)
    for i, suggestion in enumerate(suggestions):
        if columns[i % 2].button(
            suggestion,
            use_container_width=True,
            key=f"suggestion_{chat_id}_{i}",
        ):
            st.session_state.pending_question = suggestion
            st.rerun()

for message in chat["messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message.get("content", ""))
        if message["role"] == "assistant":
            render_sources(message.get("sources", []))

# The built-in attachment control appears as a plus icon beside the message box.
chat_input_value = st.chat_input(
    "Ask DataBuddy a DBMS question...",
    accept_file="multiple",
    file_type=["pdf"],
)

question = ""
uploaded_files = []

if chat_input_value is not None:
    question = chat_input_value.text.strip()
    uploaded_files = list(chat_input_value.files)

if not question and st.session_state.pending_question:
    question = st.session_state.pending_question
    st.session_state.pending_question = ""

if uploaded_files:
    with st.spinner("Reading PDF attachment(s) for this chat..."):
        for uploaded_file in uploaded_files:
            try:
                chunk_count = add_chat_pdf(uploaded_file, chat_id, mode)
                st.success(
                    f"Attached {uploaded_file.name} to this chat "
                    f"({chunk_count} text section(s))."
                )
            except Exception as error:
                st.error(
                    f"Could not attach {uploaded_file.name}: {error}"
                )

    # Refresh the temporary index after processing any attached documents.
    chat_index = build_chat_index(base_index, chat_id, mode)

if uploaded_files and not question:
    st.info(
        "Your PDF is attached to this conversation. "
        "Now type a question about it in the chat box."
    )

if question:
    if not chat_index["chunks"]:
        st.warning(
            "There are no readable DBMS documents available yet. "
            "The app owner needs to add PDFs to the main documents folder."
        )
    else:
        chat["messages"].append({"role": "user", "content": question})
        if chat.get("title", "New chat") == "New chat":
            chat["title"] = make_chat_title(question)
        chat["updated"] = time.time()
        save_chats()

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            status = st.status(
                "Searching your DBMS documents...",
                expanded=False,
            )
            start_time = time.perf_counter()
            try:
                retrieved = retrieve_documents(
                    question,
                    chat_index,
                    top_k=4,
                )
                status.update(
                    label="Generating your answer...",
                    state="running",
                )

                api_key = None
                if mode == "cloud":
                    try:
                        api_key = st.secrets["GROQ_API_KEY"]
                    except Exception:
                        api_key = os.getenv("GROQ_API_KEY")

                history = []
                for old in chat["messages"][-5:-1]:
                    if old["role"] in ("user", "assistant"):
                        history.append(
                            {
                                "role": old["role"],
                                "content": old["content"],
                            }
                        )

                answer = generate_answer(
                    question,
                    retrieved,
                    mode=mode,
                    api_key=api_key,
                    history=history,
                )
                elapsed = time.perf_counter() - start_time
                status.update(
                    label=f"Answered in {elapsed:.1f} seconds",
                    state="complete",
                )
                st.markdown(answer)
                render_sources(retrieved)
                st.caption(f"Response time: {elapsed:.1f}s")

                chat["messages"].append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": retrieved,
                    }
                )
                chat["updated"] = time.time()
                save_chats()

            except Exception as error:
                status.update(
                    label="Something went wrong",
                    state="error",
                )
                st.error(
                    f"DataBuddy could not complete the answer: {error}"
                )
                chat["messages"].append(
                    {
                        "role": "assistant",
                        "content": f"I ran into an error: {error}",
                        "sources": [],
                    }
                )
                chat["updated"] = time.time()
                save_chats()
