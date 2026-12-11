# DataBuddy AI

A Retrieval-Augmented Generation (RAG) learning assistant focused on Database Management Systems and Microsoft SQL Server/T-SQL.

## Modes

- **Local mode:** Streamlit + Ollama (`qwen2.5:1.5b` for chat and `nomic-embed-text` for embeddings). Designed to run offline after the models and Python packages have been installed. A persistent local index avoids re-embedding unchanged PDFs on every app restart.
- **Cloud mode:** Streamlit Community Cloud + Groq chat completions. It uses a lightweight BM25 retrieval index so the hosted app does not need access to Ollama or download a large embedding model. The public mode requires internet access and a Groq API key.

Both modes use retrieval-augmented generation: relevant document passages are retrieved and supplied to the language model as context. The retrieval method differs by deployment mode (dense embeddings locally; BM25 in the hosted version).

## Local setup

1. Install Ollama and pull the models:
   - `ollama pull qwen2.5:1.5b`
   - `ollama pull nomic-embed-text`
2. Put DBMS PDFs in `documents/`.
3. Create/activate a Python 3.12 virtual environment.
4. Install packages: `python -m pip install -r requirements.txt`
5. Run: `python -m streamlit run app.py`
6. Open `http://localhost:8501`.

The first indexing run can take time. After that, unchanged PDFs reuse their saved embeddings in `.databuddy_cache/local_index.pkl`. New or modified PDFs are processed separately.

## Public deployment

1. Push the project to a GitHub repository.
2. Ensure `documents/` contains only DBMS PDFs you are legally allowed to redistribute. Do not upload university-restricted material or copyrighted files without permission.
3. Create a Streamlit Community Cloud app from the GitHub repository; set the entrypoint to `app.py` and choose the subdomain `databuddy-ai` if available.
4. In the deployment's Advanced settings / Secrets, add:

   ```toml
   DATABUDDY_MODE = "cloud"
   GROQ_API_KEY = "your-real-key"
   ```

5. Deploy. The resulting URL should be `https://databuddy-ai.streamlit.app` if that subdomain is available.

Never commit `.streamlit/secrets.toml`, `.env`, API keys, `.venv/`, or `.databuddy_cache/` to GitHub.

## Notes

- Public mode uses Groq for answer generation and BM25 for retrieval; it does not call the Ollama server on your personal computer.
- PDFs uploaded by a visitor in public mode are processed for that visitor's current session only. They are not saved as shared knowledge-base files.
- PDFs uploaded in local mode are saved in `documents/` and indexed. The local index is cached on disk.
- Streamlit Community Cloud storage is not a durable database. Keep the canonical knowledge base in the GitHub repository and update it through controlled repository changes.
