import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"
FAISS_DIR = DATA_DIR / "faiss"

FAISS_INDEX_PATH = FAISS_DIR / "index.faiss"
FAISS_METADATA_PATH = FAISS_DIR / "metadata.json"

DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
FAISS_DIR.mkdir(parents=True, exist_ok=True)

# ── Generation provider ───────────────────────────────────────────────────────
# The current generation service calls OpenRouter (despite its legacy class name).
OPENROUTER_API_KEY: str = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL: str = os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3.5-lightning:free")

# ── Semantic embeddings ───────────────────────────────────────────────────────
# Local Sentence Transformers model. Changing this model requires rebuilding FAISS.
EMBEDDING_MODEL: str = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
EMBEDDING_DIMENSION: int = 384

# ── Retrieval ─────────────────────────────────────────────────────────────────
TOP_K: int = int(os.getenv("TOP_K", "5"))
MAX_CHUNK_TOKENS: int = int(os.getenv("MAX_CHUNK_TOKENS", "500"))  # reduced from 500

# ── Section headers ───────────────────────────────────────────────────────────
SECTION_HEADERS: list[str] = [
    "executive summary", "client background", "business objectives",
    "services included", "scope of work", "deliverables", "timeline",
    "pricing", "investment", "budget", "kpis", "key performance indicators",
    "marketing strategy", "seo strategy", "paid ads strategy",
    "social media strategy", "content strategy", "case study", "results",
    "recommendations", "next steps", "about us", "our approach",
    "target audience", "competitive analysis", "introduction",
    "overview", "conclusion", "contact", "appendix",
]

DOCUMENT_TYPES: list[str] = [
    "Marketing Proposal", "Case Study", "Pricing Document",
    "Service Description", "Marketing Plan", "Other",
]

LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
