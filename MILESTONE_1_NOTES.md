# Milestone 1 — RAG Foundation

## What changed

- Replaced the deterministic hash-based vectorizer with the local Sentence Transformers model `sentence-transformers/all-MiniLM-L6-v2`.
- Changed the expected embedding dimension from 768 to 384.
- Added explicit vector shape and chunk/embedding count validation.
- Added FAISS index and metadata consistency checks. An incompatible saved index is rejected rather than silently used or overwritten.
- Added a visible warning in the Streamlit UI when the saved index must be rebuilt.
- Added TXT loading and included TXT files during rebuilds.
- Added best-effort document type inference from filenames during rebuilds; unrecognized files are classified as `Other`.
- Aligned the OpenRouter model/API-key configuration with the actual generation service.
- Updated the README to describe the actual generation and embedding providers.

## Required first run after updating

1. Install the updated dependencies (`pip install -r requirements.txt`).
2. Configure `OPENROUTER_API_KEY` in the environment or Streamlit secrets if you want AI generation.
3. Start the app.
4. Use **Rebuild** in the sidebar before querying or generating documents. The old FAISS index is incompatible with the new embedding model.
5. Wait for the first model download and indexing run to finish.

## Validation performed in this workspace

- Python syntax compilation passed for all Python source files.
- Embedding service interface was tested with a test double: 384-dimensional output, batch encoding, and normalization passed.
- TXT document loading test passed.
- A full live FAISS + Sentence Transformers + OpenRouter end-to-end run was not performed because those runtime dependencies and API credentials were not available in this audit environment.

## Known limitations not solved in this milestone

- The six Alfa V1 deliverables and their fixed input/validation architecture are not implemented yet.
- Knowledge governance, approval/activation, and organization/client separation are not implemented yet.
- The supplied FAISS index must be rebuilt from the files currently present in `data/documents`; old indexed documents not present in that folder cannot be recovered from the source files in this repository.
- Rebuild document-type inference is based on filenames and is only a convenience; it is not an approval or authoritative classification process.
- Duplicate-file replacement and incremental re-indexing still need a dedicated design.
