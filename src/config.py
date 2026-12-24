"""Central configuration for the RAG Expense Tracker."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "expenses.db"
CHROMA_DIR = DATA_DIR / "chroma_db"
RECEIPTS_DIR = DATA_DIR / "receipts"

CURRENCY_SYMBOL = "₹"
NO_MATCH_MESSAGE = "I couldn't find that"

DEFAULT_CATEGORIES = [
    "Food & Dining",
    "Groceries",
    "Transport",
    "Utilities & Bills",
    "Rent & Housing",
    "Shopping",
    "Healthcare",
    "Entertainment",
    "Education",
    "Travel",
    "Subscriptions",
    "Other",
]

MAX_AMOUNT = 10_000_000.0  # ₹1 crore sanity cap for single expense input
MAX_NOTE_LENGTH = 500
MAX_TAG_LENGTH = 60

# Vector Store & Embeddings (Phase 3)
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "expenses")
# Cosine distance threshold (lower = more similar; 0 is identical, 2 is opposite)
RAG_MAX_DISTANCE = float(os.getenv("RAG_MAX_DISTANCE", "0.78"))
RAG_TOP_K = int(os.getenv("RAG_TOP_K", "12"))

# LLM Configuration (Phase 3 — see src/llm_client.py to switch provider)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")  # "ollama" or "api"
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
LLM_TIMEOUT_SECONDS = int(os.getenv("LLM_TIMEOUT_SECONDS", "45"))

# Optional API provider settings (for switching away from Ollama later)
LLM_API_BASE_URL = os.getenv("LLM_API_BASE_URL", "https://api.openai.com/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_API_MODEL = os.getenv("LLM_API_MODEL", "gpt-4o-mini")

# OCR Configuration (Phase 4)
TESSERACT_CMD = os.getenv("TESSERACT_CMD", "")
ALLOWED_RECEIPT_EXTENSIONS = ("png", "jpg", "jpeg", "webp")
