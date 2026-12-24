# ₹ RAG Expense Tracker

A local-first personal expense tracker built with **Streamlit**, **SQLite**, **ChromaDB**, **Sentence Transformers**, **Tesseract OCR**, and **Ollama** (currency: **₹ INR**).

## Key Guarantees

- **No LLM math or LLM-written SQL**: Totals, counts, averages, and category breakdowns are computed strictly via parameterized SQLite queries (`src/db.py`) or `Decimal` summation in Python.
- **SQLite ↔ ChromaDB sync**: Adding, editing, or deleting an expense triggers sync hooks immediately (`src/db.py` → `src/vector_store.py`). A manual **Sync Vector Index** button in the sidebar also reconciles any drift.
- **Single-file LLM integration**: All LLM code lives in `src/llm_client.py`. Switching from local Ollama to an OpenAI-compatible API model requires only setting environment variables or editing that one file.
- **Source attribution & honesty**: Every chat answer displays the exact expense records used. When there is no match, it replies strictly with **`"I couldn't find that"`**.
- **Human-in-the-loop OCR**: Receipt uploads extract fields with Tesseract OCR, highlight uncertainties, and require you to confirm/correct and tick the confirmation box before saving.
- **Graceful error handling**: Empty inputs, invalid amounts/dates, unreadable receipts, missing Tesseract, missing vector packages, and offline Ollama are all handled cleanly without crashing.

---

## Folder Structure

```text
rag-expense-tracker/
├── app.py                       # Main Streamlit app (Dashboard, CRUD, OCR, RAG Chat)
├── requirements.txt             # Python dependencies
├── README.md                    # Setup and usage guide
├── data/                        # Runtime storage (SQLite DB, ChromaDB, receipts)
│   └── .gitkeep
├── src/
│   ├── __init__.py
│   ├── config.py                # Paths, categories, ₹ currency, model/OCR settings
│   ├── validators.py            # Input validation & Indian ₹ formatter
│   ├── db.py                    # SQLite schema, parameterized CRUD & totals + sync hooks
│   ├── dashboard.py             # Plotly dashboard (monthly KPIs, category & date charts)
│   ├── llm_client.py            # ALL LLM code in one file (Ollama + API swap-in stub)
│   ├── vector_store.py          # ChromaDB + Sentence Transformers vector store
│   ├── rag_engine.py            # Safe query router (SQL / RAG / Mixed + source tracking)
│   ├── ocr.py                   # Tesseract OCR preprocessing & receipt field parser
│   └── sample_data.py           # 50 realistic Indian sample expenses (Oct–Dec 2026)
├── scripts/
│   ├── verify_phase1.py         # Quick stdlib smoke test for DB & CRUD
│   └── seed_sample_data.py      # CLI script to seed the 50 sample expenses
└── tests/
    ├── test_totals.py           # Unit tests for totals, sync, OCR parser & RAG router
    └── test_questions.md        # 20 test questions with verified expected answers
```

---

## Setup Steps

### 1. Create and activate a virtual environment

```powershell
cd "D:\New Project\rag-expense-tracker"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

*(On macOS/Linux: `source .venv/bin/activate`.)*

### 2. Install Python dependencies

```powershell
pip install -r requirements.txt
```

> **Note for minimal quick start (Dashboard + CRUD only):**
> `pip install "streamlit>=1.50.0" "pandas>=2.2.0" "plotly>=5.24.0" "requests>=2.32.0"`

### 3. Install Tesseract OCR (for Receipt Upload)

- **Windows**: Download the installer from UB Mannheim Tesseract OCR, install to `C:\Program Files\Tesseract-OCR\tesseract.exe` (auto-detected by `src/ocr.py`), and optionally add it to `PATH`.
- **macOS**: `brew install tesseract`
- **Ubuntu/Debian**: `sudo apt-get install tesseract-ocr`

Verify:
```powershell
tesseract --version
```
If installed in a custom location, set the `TESSERACT_CMD` environment variable to the full executable path.

### 4. Install and start Ollama (for local LLM phrasing in Chat)

1. Install Ollama from [https://ollama.com](https://ollama.com).
2. Pull the default model:
   ```powershell
   ollama pull llama3.2
   ```
3. Ensure the server is running:
   ```powershell
   ollama serve
   ```

*(If Ollama is not running, RAG Chat still works and returns exact SQL/RAG answers with an offline notice.)*

---

## Seeding the 50 Sample Expenses

Load via the sidebar button **Load 50 Sample Expenses** inside the app, **or** via CLI:

```powershell
python scripts/seed_sample_data.py --reset
```

This inserts 50 realistic Indian expenses across **October, November, and December 2026** (total **₹1,10,852.50**) and syncs them into ChromaDB if `chromadb` and `sentence-transformers` are installed.

---

## Running the App

```powershell
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## Running Tests

With `pytest`:
```powershell
pytest -v
```

Or with Python's built-in `unittest` (zero extra packages needed):
```powershell
python -m unittest tests/test_totals.py -v
```

See [tests/test_questions.md](tests/test_questions.md) for 20 manual RAG/SQL/Mixed/No-Match test questions with verified expected answers.

---

## Switching from Ollama to an API Model Later

All LLM code is isolated in **`src/llm_client.py`**. To switch to OpenAI, Gemini (OpenAI-compatible endpoint), Groq, or OpenRouter, set these environment variables and restart Streamlit:

```powershell
$env:LLM_PROVIDER = "api"
$env:LLM_API_BASE_URL = "https://api.openai.com/v1"
$env:LLM_API_KEY = "your-api-key"
$env:LLM_API_MODEL = "gpt-4o-mini"
streamlit run app.py
```

No other files need to be changed.
