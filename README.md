# DataBuddy AI

A Retrieval-Augmented Generation (RAG) chatbot for Database Management Systems and Microsoft SQL Server / T-SQL.

## How it works
1. The PDFs in `documents/` are split into overlapping text chunks.
2. Each chunk is turned into a vector with `BAAI/bge-small-en-v1.5` (FastEmbed).
3. The vectors are stored in a **FAISS** index (`IndexFlatIP`, cosine similarity).
4. A follow-up question is rewritten into a complete question.
5. FAISS returns the 4 closest chunks, and the language model answers from them.

Greetings and goodbyes are answered directly. Questions unrelated to databases are politely refused.

The interface is built with **Streamlit**.

## Two ways to write the answer
Search is identical in both. Only the language model differs.

| Mode | Model | Use |
| --- | --- | --- |
| `cloud` | Groq `openai/gpt-oss-20b` | The deployed app |
| `local` | Ollama `qwen2.5:1.5b` | Offline on your computer |

## Run it (Python 3.12)
1. `python -m pip install -r requirements.txt`
2. Either copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and add your Groq key, or install Ollama and run `ollama pull qwen2.5:1.5b`.
3. `python -m streamlit run app.py`

The first run needs internet to download the embedding model and takes longer while the PDFs are indexed.

## Deploy on Streamlit Community Cloud
Entrypoint `app.py`, Python 3.12, and these secrets:

```toml
DATABUDDY_MODE = "cloud"
GROQ_API_KEY = "your-key"
```

## Notes
- PDFs attached in a chat are kept only for that session; they are not saved to `documents/`.
- Chat history is saved in each visitor's own browser (localStorage). Other devices cannot see it.
- Never commit API keys.

## Fine-tuning experiment
`finetune/` holds a small Q&A dataset and a Google Colab notebook that fine-tunes a small model with LoRA. It is separate from the app.
