---
title: AI Marketing Proposal Generator
emoji: 📊
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: 1.35.0
app_file: app.py
pinned: false
---

# AI Marketing Proposal Generator

A prototype RAG-powered marketing application built with:
- **OpenRouter** (LLM generation; configure `OPENROUTER_API_KEY`)
- **Sentence Transformers** (`sentence-transformers/all-MiniLM-L6-v2`) for local semantic embeddings
- **FAISS** (vector store)
- **Streamlit** (UI)

## Important after the semantic-embedding update

The embedding model now produces 384-dimensional vectors. The previously supplied FAISS index was built with a different embedding representation and must not be reused. Start the app and use **Rebuild** to recreate the index from files in `data/documents` before asking questions or generating outputs. The first embedding run downloads the model and may take some time.

Upload your previous proposals and case studies, then generate tailored proposals for new clients instantly.
