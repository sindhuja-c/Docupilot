# DocuPilot — AI Business Document Intelligence Assistant

DocuPilot is a full-stack RAG (Retrieval-Augmented Generation) SaaS application that transforms static business PDFs—contracts, employee handbooks, company policies, financial reports, and technical manuals—into an interactive, source-cited knowledge base.

---

## 1. The Problem

Organizations rely heavily on dense PDF documents for legal obligations, HR policies, vendor agreements, and operational guidelines. Teams routinely face three challenges:

1. **Slow Manual Review**: Searching across dozens of multi-page PDFs for specific clauses, dates, payment terms, or policy rules takes significant time.
2. **Unverified AI Answers**: Generic AI chatbots often hallucinate facts, mix outside assumptions with internal policies, or omit the exact document and page where a claim originated.
3. **Weak Document Hygiene**: Many prototype RAG tools silently fail on scanned image-only PDFs, index duplicate copies of the same document, leave orphaned vector chunks behind on deletion, or pass untrusted PDF text directly to LLMs without prompt-injection safeguards.

---

## 2. The Solution

DocuPilot solves this with a clean, modular **5-tab SaaS workspace** backed by a local vector index and grounded **Google Gemini** generation:

- **Source-Grounded Q&A with Exact Citations**: Every document-based answer includes the exact **source filename**, **page number**, and expandable **supporting text excerpts**. If uploaded documents lack evidence to answer a question, DocuPilot explicitly states so instead of guessing.
- **Strict Untrusted-Data Isolation**: Extracted document text is wrapped inside `<untrusted_document_excerpt>` / `<untrusted_document_content>` boundaries so embedded prompt-injection attempts cannot override system behavior.
- **Local Vector Storage & Deduplication**: Embeddings are computed locally (`all-MiniLM-L6-v2`) and persisted in **ChromaDB**. SHA-256 hashing prevents duplicate indexing, and document deletion cleanly removes stored PDFs, metadata, and vectors together.
- **Resilient PDF Validation**: Built on **PyMuPDF**, DocuPilot validates PDF structure and size, preserves 1-based page numbers, rejects corrupted or encrypted files cleanly, and explicitly detects scanned/image-only PDFs that require OCR.
- **Unified Business Intelligence Tools**: Beyond chat, DocuPilot provides **Semantic Search**, **Overview & Section-Wise Summarization**, **Structured Information Extraction** (dates, organizations, amounts, clauses, obligations/deadlines), and **Side-by-Side Document Comparison**.

---

## 3. Architecture

DocuPilot separates presentation, REST orchestration, and domain services into three clean layers:

```mermaid
flowchart LR
    User["User Browser"] --> UI["Streamlit SaaS Frontend\n(app.py + frontend/)"]
    UI -->|REST / NDJSON Stream| API["FastAPI Backend\n(backend/main.py + routes/)"]
    API --> DocSvc["Document Service\n(PDF Validation, SHA-256, Registry)"]
    API --> RagSvc["RAG Pipeline\n(Q&A, Search, Summary, Extract, Compare)"]
    DocSvc --> PyMuPDF["PyMuPDF\nPage Extraction"]
    DocSvc --> Splitter["LangChain Text Splitter\nPage-Preserving Chunks"]
    DocSvc --> Embed["Sentence Transformers\nall-MiniLM-L6-v2"]
    DocSvc --> Chroma[("ChromaDB\nPersistent Vector Store")]
    RagSvc --> Embed
    RagSvc --> Chroma
    RagSvc --> Gemini["Google Gemini API\ngoogle-genai SDK"]
```

### Workspace Navigation (5 Tabs)
1. **Dashboard**: Real-time metrics (documents, pages, indexed sections, storage), processing status counts, quick actions, recently uploaded files, and persistent activity feed.
2. **Documents**: Unified multi-PDF upload, filename search, status filtering, section details preview, re-indexing, confirmation-protected deletion, and direct launches into AI Assistant / Summarization / Extraction.
3. **AI Assistant**: Full-width streaming chat interface with multi-document scope filtering, conversation history, follow-up contextualization, inline `[Document, Page X]` citation badges, and supporting excerpts.
4. **Search & Insights**: Four integrated analysis modes—**Semantic Search**, **Summarization**, **Information Extraction**, and **Document Comparison**.
5. **Settings**: Five backend-connected configuration sections—**API Configuration** (`Configured` / `Not Configured` status only), **AI Model**, **Retrieval Configuration** (`top_k`, `similarity_threshold`, `chunk_size`, `chunk_overlap`), **System Health** (including live ChromaDB inspector), and **Storage**.

### Project Structure

```text
Docupilot/
├── app.py                     # Streamlit SaaS frontend entrypoint (5-tab workspace)
├── run_docupilot.py           # Unified launcher (starts FastAPI + Streamlit cleanly)
├── run_backend.py             # Standalone FastAPI uvicorn runner
├── requirements.txt           # Python 3.12+ compatible dependencies
├── .env.example               # Environment variable template
├── .gitignore                 # Excludes .env, .venv, uploads, ChromaDB data, and logs
├── backend/
│   ├── main.py                # FastAPI application, CORS, lifespan, error handler
│   ├── config.py              # Pydantic settings & secret-redacting log filter
│   ├── models.py              # Pydantic v2 request/response schemas
│   ├── dependencies.py        # ServiceContainer & dependency injection
│   └── routes/
│       ├── health.py          # /api/health, settings, reload-config, models, vector-db
│       ├── upload.py          # /api/upload (multi-PDF upload & validation)
│       ├── documents.py       # /api/documents (CRUD, reindex, search, summarize, compare, extract)
│       └── chat.py            # /api/chat and /api/chat/stream (NDJSON streaming)
├── services/
│   ├── pdf_processor.py       # PyMuPDF validation, page extraction, OCR detection
│   ├── text_splitter.py       # Page-aware RecursiveCharacterTextSplitter
│   ├── embedding_service.py   # Thread-safe local SentenceTransformer encoder
│   ├── vector_store.py        # ChromaDB PersistentClient wrapper & collection inspector
│   ├── gemini_service.py      # Google GenAI SDK wrapper (retries, model fallbacks, streaming)
│   ├── rag_pipeline.py        # Grounded Q&A, summary, comparison, extraction, hybrid search
│   ├── document_service.py    # SHA-256 deduplication, metadata registry, safe deletion
│   └── activity_service.py    # Persistent JSON activity event tracker
├── frontend/
│   ├── api_client.py          # REST & NDJSON streaming client for FastAPI
│   ├── styles.py              # SaaS design system & indentation-safe HTML renderer
│   ├── dashboard.py           # Workspace metrics, status, recent docs & activity
│   ├── documents.py           # Unified upload, library, details, re-index & delete
│   ├── chat.py                # AI Assistant chat workspace
│   ├── insights.py            # Search & Insights (Search, Summary, Extract, Compare)
│   ├── settings.py            # Backend-connected Settings & Vector DB inspector
│   └── upload.py              # Compatibility shim pointing to unified Documents view
├── scripts/
│   ├── create_sample_pdf.py   # Generates sample business PDFs for quick testing
│   ├── inspect_db.py          # CLI inspector for ChromaDB collections and chunks
│   └── start_docupilot.ps1    # Windows PowerShell launcher script
├── tests/
│   ├── conftest.py            # Offline deterministic embedder, fake LLM & PDF fixtures
│   ├── test_pdf_processor.py  # PDF validation, corruption, empty & OCR tests
│   ├── test_rag_pipeline.py   # Grounding, prompt-injection safety, summary, compare & delete tests
│   └── test_api.py            # End-to-end FastAPI TestClient integration tests
├── data/uploads/              # Stored PDFs, documents_metadata.json, activity_log.json (gitignored)
├── database/chroma_db/        # Persistent ChromaDB storage (gitignored)
└── logs/                      # Rotating application logs with key redaction (gitignored)
```

---

## 4. Technologies Used

| Layer | Technology | Role |
| :--- | :--- | :--- |
| **Frontend** | **Streamlit**, Custom CSS | Responsive 5-tab SaaS UI, streaming chat, data tables |
| **Backend API** | **FastAPI**, **Pydantic v2**, **Uvicorn** | Typed REST endpoints, streaming NDJSON, input validation |
| **LLM Integration** | **Google Gemini API** (`google-genai`) | Grounded Q&A, streaming, summaries, extraction, comparison |
| **Text Chunking** | **LangChain** (`langchain-text-splitters`) | Page-preserving `RecursiveCharacterTextSplitter` |
| **Embeddings** | **Sentence Transformers** (`all-MiniLM-L6-v2`) | Local dense vector generation without external embedding calls |
| **Vector Database** | **ChromaDB** (`PersistentClient`) | Local cosine-similarity vector index with metadata filtering |
| **PDF Engine** | **PyMuPDF** (`pymupdf`) | Fast page-by-page text extraction and scanned-PDF detection |
| **Configuration** | **Pydantic Settings**, **python-dotenv** | `.env` management with secret redaction in logs and UI |
| **Testing** | **Pytest**, **HTTPX** / FastAPI `TestClient` | Deterministic offline unit and REST API test suite |

### Core REST API Endpoints

| Endpoint | Method | Purpose |
| :--- | :--- | :--- |
| `/api/health` | `GET` | Backend, Gemini key status, ChromaDB health, and aggregate metrics |
| `/api/health/settings` | `GET` / `PUT` | Read and update live model, Top-K, similarity threshold, chunking, and upload limits |
| `/api/health/vector-db` | `GET` | Inspect ChromaDB collection summary and stored chunks |
| `/api/upload` | `POST` | Upload, validate, deduplicate, and index one or more PDFs |
| `/api/documents` | `GET` | List indexed documents, workspace statistics, and recent activity |
| `/api/documents/{id}/details` | `GET` | Fetch document metadata, disk availability, and section previews |
| `/api/documents/{id}/reindex` | `POST` | Re-chunk and re-embed a stored PDF with current retrieval settings |
| `/api/documents/{id}` | `DELETE` | Safely remove PDF file, metadata entry, and ChromaDB vectors |
| `/api/documents/search` | `POST` | Hybrid keyword + semantic passage search |
| `/api/documents/{id}/summarize` | `POST` | Generate overview and section-wise summary with page citations |
| `/api/documents/{id}/extract` | `POST` | Extract dates, organizations, amounts, clauses, and obligations |
| `/api/documents/compare` | `POST` | Compare two documents side by side with page references |
| `/api/chat` & `/api/chat/stream` | `POST` | Grounded RAG Q&A (standard JSON and live NDJSON streaming) |

---

## 5. Getting Started

### Prerequisites
- **Python 3.12+**
- A **Google Gemini API key** from [Google AI Studio](https://aistudio.google.com/apikey)

### Installation (Windows PowerShell)

1. **Clone the repository and enter the project folder:**
   ```powershell
   git clone <your-repo-url>
   cd Docupilot
   ```

2. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependencies:**
   ```powershell
   .\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

4. **Configure environment variables:**
   ```powershell
   Copy-Item .env.example .env
   ```
   Open `.env` (never `.env.example`) and set your key:
   ```env
   GEMINI_API_KEY=your_actual_gemini_api_key_here
   ```

5. **Run the automated tests (runs offline with test doubles):**
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v
   ```

6. **Generate sample PDFs (optional) and launch DocuPilot:**
   ```powershell
   .\.venv\Scripts\python.exe scripts\create_sample_pdf.py
   .\.venv\Scripts\python.exe run_docupilot.py
   ```

> **macOS / Linux:** Create the venv with `python3 -m venv .venv`, install with `.venv/bin/python -m pip install -r requirements.txt`, copy `.env.example` to `.env`, run tests with `.venv/bin/python -m pytest -v`, and launch with `.venv/bin/python run_docupilot.py`.

Once running:
- **DocuPilot App**: http://localhost:8501
- **FastAPI Interactive Docs (Swagger)**: http://127.0.0.1:8000/docs

### Inspecting the Local Vector Database
You can inspect stored documents and chunks from **Settings → D. System Health → Inspect Vector Database**, or from the terminal:
```powershell
.\.venv\Scripts\python.exe scripts\inspect_db.py
```

---

## 6. Security & Privacy Notes

- **Secret Protection**: `.env` is excluded in `.gitignore`. The API returns only `Configured` or `Not Configured` status (never exposing key characters), and `SecretRedactingFilter` masks keys if any error mentions them in `logs/docupilot.log`.
- **Untrusted Document Handling**: PDF content is strictly isolated in passive XML-style data tags inside prompts and never executed.
- **Local vs. Cloud Boundary**: PDF parsing and embedding generation run locally on your machine; only retrieved excerpts or selected document text are sent to Google Gemini when running Q&A, summarization, extraction, or comparison.
- **Scanned PDFs**: Image-only PDFs without an embedded text layer are flagged as `ocr_required` rather than returning empty or fabricated results.
