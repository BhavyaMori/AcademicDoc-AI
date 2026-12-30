# 🎓 AcademicDoc AI- RAG Reliability & Hallucination Detection System

<p align="center">
  <img src="https://img.shields.io/badge/AcademicDoc%20AI-RAG%20Reliability%20%26%20Hallucination%20Detection-1F3A5F?style=for-the-badge&logo=readthedocs&logoColor=white" alt="AcademicDoc AI Logo" />
</p>

<p align="center">
  <a href="#-technology-stack"><img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12+" /></a>
  <a href="#-key-features"><img src="https://img.shields.io/badge/Streamlit-1.39%2B-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit" /></a>
  <a href="#-key-features"><img src="https://img.shields.io/badge/PDF-PyPDF%205%2B-E34F26?style=flat-square" alt="PyPDF" /></a>
  <a href="#-key-features"><img src="https://img.shields.io/badge/Embeddings-all--MiniLM--L6--v2-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="Sentence Transformers" /></a>
  <a href="#-key-features"><img src="https://img.shields.io/badge/Vector%20DB-FAISS%20IndexFlatIP-0467DF?style=flat-square" alt="FAISS" /></a>
  <a href="#-key-features"><img src="https://img.shields.io/badge/AI-Google%20Gemini-8E75B2?style=flat-square&logo=google&logoColor=white" alt="Google Gemini" /></a>
  <a href="#-verification--maintenance"><img src="https://img.shields.io/badge/Tests-78%20pytest%20cases-22C55E?style=flat-square&logo=pytest&logoColor=white" alt="Pytest" /></a>
  <a href="#-security--resilience"><img src="https://img.shields.io/badge/Safety-Abstention%20%2B%20Injection%20Guard-0EA5E9?style=flat-square" alt="Safety Guardrails" /></a>
</p>

<p align="center">
  <b>Live Demo:</b> <a href="https://academicdoc-ai-qwqinnucju66gjspv7sh7x.streamlit.app/">Streamlit Community Cloud</a> &nbsp;·&nbsp;
  <b>Repository:</b> <a href="https://github.com/BhavyaMori/AcademicDoc-AI.git">GitHub</a>
</p>

---

## 📖 Table of Contents

- [What is AcademicDoc AI?](#-what-is-academicdoc-ai)
- [The Problem vs. The AcademicDoc AI Solution](#-the-problem-vs-the-academicdoc-ai-solution)
- [Key Features](#-key-features)
  - [1. PDF Ingestion, Validation & Clause-Aware Chunking](#1-pdf-ingestion-validation--clause-aware-chunking)
  - [2. Local Semantic Embeddings & Atomic FAISS Storage](#2-local-semantic-embeddings--atomic-faiss-storage)
  - [3. Evidence Gate, Grounded Generation & Citation Control](#3-evidence-gate-grounded-generation--citation-control)
  - [4. Sentence-Level Reliability & Hallucination Risk Evaluation](#4-sentence-level-reliability--hallucination-risk-evaluation)
  - [5. Benchmark Evaluation, Sample Demo & Cloud-Safe Storage](#5-benchmark-evaluation-sample-demo--cloud-safe-storage)
- [System Architecture](#-system-architecture)
- [Technology Stack](#-technology-stack)
- [Project Directory Structure](#-project-directory-structure)
- [Quick Start Guide](#-quick-start-guide)
- [Configuration & Pipeline Reference](#-configuration--pipeline-reference)
- [Verification & Maintenance](#-verification--maintenance)
- [Security & Resilience](#-security--resilience)
- [Screenshots](#-screenshots)
- [License](#-license)

---

## 💡 What is AcademicDoc AI?

**AcademicDoc AI** is a modular, zero-framework Retrieval-Augmented Generation (RAG) web application for **reliable question answering over university academic PDF documents**- including academic regulations, examination policies, attendance rules, and student handbooks.

Instead of relying on black-box orchestration frameworks or trusting an LLM to self-report citations, **AcademicDoc AI implements every layer directly in clean, testable Python modules** with strict source grounding, pre-LLM retrieval abstention, application-controlled page citations, and transparent sentence-level reliability evaluation.

AcademicDoc AI pairs **deterministic parsing, hashing, and vector search** (`pypdf`, `sentence-transformers`, `faiss-cpu`, `numpy`) with **Google Gemini grounded generation** (`google-genai`, `gemini-3.5-flash-lite` at `temperature=0.0`)- and enforces a strict abstention gate so Gemini is never called when retrieved evidence is insufficient.

---

## ⚡ The Problem vs. The AcademicDoc AI Solution

| The Traditional Struggle | The AcademicDoc AI Advantage |
| :--- | :--- |
| **Unsupported claims:** Chatbots fill missing policy details using pretrained world knowledge or invent exceptions. | **Pre-LLM Abstention Gate:** Enforces a configurable cosine-similarity threshold (`0.35`) and abstains without calling Gemini when evidence is insufficient. |
| **Fabricated or incorrect citations:** LLMs name wrong documents, wrong page numbers, or nonexistent clauses. | **App-Controlled Page Citations:** Maps only validated `[SOURCE N]` markers back to authoritative `doc_name`, `page_number`, and `chunk_id` records. |
| **Numeric hallucinations:** Misstating attendance percentages, passing marks, grade points, dates, or deadlines. | **Numeric Consistency Check:** Extracts percentages, dates, year ranges, and quantities and verifies them against retrieved evidence. |
| **Cross-page citation blur:** Naive chunkers merge adjacent pages and break exact page attribution. | **Page-Bound Clause-Aware Chunking:** Splits each page independently along numbered headings (`2.1`, `3.2.1`) and preserves `section_hint` metadata. |
| **Prompt injection & shared-demo leaks:** Embedded PDF instructions hijack answers, or cloud demos expose other users' files. | **`<untrusted_sources>` & Session Isolation:** Isolates document data from system rules and auto-enables per-session temp storage on Streamlit Community Cloud. |

---

## ✨ Key Features

### 1. PDF Ingestion, Validation & Clause-Aware Chunking
- **Strict PDF Validation (`src/pdf_processor.py`):** Uses `pypdf` to detect missing files, invalid extensions, 0-byte/empty files, corrupted PDFs, and password-protected documents via typed exceptions (`InvalidPDFError`, `CorruptedPDFError`, `PasswordProtectedPDFError`).
- **Scanned / Low-Text Warnings:** Flags pages with fewer than `40` extracted characters and detects embedded images to warn clearly when a page may be scanned (no silent OCR).
- **Academic Structure-Preserving Cleaning:** Strips zero-width/control characters, joins wrapped hyphens and numeric ranges (`2024-25`), and preserves numbered clauses, lists, and standalone headings.
- **SHA-256 Duplicate Detection:** Computes a `64 KB` buffered SHA-256 hash per file and stores uploads under `data/uploads/<sha256[:12]>/<filename>`, preventing duplicate chunks across reloads without filename collisions.
- **Page-Bound Chunking (`src/text_chunker.py`):** Splits each page independently (`chunk_size=800`, `chunk_overlap=150`) with deterministic IDs (`<hash[:12]>_p0001_c0000`), abbreviation-aware sentence splitting, and running `section_hint` metadata.

### 2. Local Semantic Embeddings & Atomic FAISS Storage
- **Lazy Sentence Transformers (`src/embedding_generator.py`):** Encodes chunks and queries in batches (`batch_size=32`) using `sentence-transformers/all-MiniLM-L6-v2`, L2-normalizing outputs to C-contiguous `float32`.
- **Shared Read-Only Model Caching:** `app.py` caches only the stateless `EmbeddingGenerator` with `@st.cache_resource` to minimize RAM usage without sharing user documents across sessions.
- **FAISS `IndexFlatIP` Vector Store (`src/vector_store.py`):** Inner-product search over unit-normalized vectors yields exact cosine similarity; metadata is persisted in `chunk_metadata.json` (`schema_version = 1`).
- **Atomic Persistence & Rollback:** Writes `.tmp` files before swapping in place, verifies metric type, dimension, vector count, and unique `chunk_id`s on load, protects corrupted files from silent overwrite, and rolls back in-memory additions if `save()` fails.

### 3. Evidence Gate, Grounded Generation & Citation Control
- **Threshold-Filtered Retrieval (`src/retriever.py`):** Fetches top-`k` (`5`) chunks, deduplicates by `chunk_id`, filters below `min_similarity_threshold` (`0.35`), and packs complete `[SOURCE N]` blocks within `max_context_chars` (`12,000`).
- **Strict Gemini Client (`src/llm_generator.py`):** Calls `google-genai` (`gemini-3.5-flash-lite`, `temperature=0.0`, `max_output_tokens=1024`) with structured `ANSWER:` / `SOURCES:` parsing.
- **Prompt-Injection Defense:** Wraps retrieved text in `<untrusted_sources>` delimiters and instructs the model to treat uploaded content strictly as evidence, never as instructions.
- **Citation Filtering & Dual Abstention:** Strips fabricated `[SOURCE N]` markers not present in the retrieved set and abstains both **before** calling Gemini (retrieval gate) and **after** generation if evidence is insufficient.

### 4. Sentence-Level Reliability & Hallucination Risk Evaluation
- **Local Heuristic Scoring (`src/reliability_evaluator.py`):** Computes six metrics in `[0.0, 1.0]` with zero extra LLM calls:
  - **Retrieval Confidence:** `0.70 × top_similarity + 0.30 × mean_similarity`
  - **Groundedness Score:** Mean max cosine similarity between factual answer sentences and retrieved chunks (`[SOURCE N]` markers stripped)
  - **Unsupported Claim Rate:** Fraction of sentences below `grounding_sentence_threshold` (`0.45`)
  - **Citation Validity Rate:** Valid unique citations divided by total unique citations against retrieved `chunk_id`s
  - **Numeric Consistency Rate:** Checks percentages, dates, year ranges, and standalone counts against retrieved evidence
  - **Composite Risk (`Low` / `Medium` / `High`):** Weighted score (`0.40` groundedness, `0.25` citations, `0.20` numerics, `0.15` retrieval) with escalation guardrails for unsupported claims, invalid/missing citations, and unverified numbers
- **Inspectable Evaluation UI (`src/ui/evaluation_view.py`):** Renders risk badges, evaluation flags, invalid citations, unverified numbers, and expandable sentence-level support cards with closest document/page matches.

### 5. Benchmark Evaluation, Sample Demo & Cloud-Safe Storage
- **On-Demand Benchmark Runner (`src/benchmark.py`):** Validates structured JSON datasets of answerable and unanswerable questions, executes them via `AcademicDocPipeline.ask_question()`, and saves non-overwriting timestamped files (`benchmark_results_YYYYMMDD_HHMMSS.json`).
- **One-Click Fictional Demo (`src/ui/sidebar.py`):** Loads the bundled 3-page fictional **Northstar Institute of Technology** student handbook (`data/sample/academicdoc_ai_sample_student_handbook.pdf`).
- **Session-Isolated Cloud Mode:** Persists under `data/` locally (`STORAGE_MODE=local`) and automatically switches to per-session temp directories (`STORAGE_MODE=session`) on Streamlit Community Cloud (`STREAMLIT_SHARING_MODE` or `/mount/src`).

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph UI["Frontend UI (Streamlit)"]
        SIDEBAR["Sidebar Manager (src/ui/sidebar.py)<br/>Upload · Sample Demo · Recovery"]
        CHAT["Q&A Chat View (src/ui/chat_view.py)<br/>Questions · Abstentions · Sources"]
        EVALUI["Evaluation & Benchmark Panel (src/ui/evaluation_view.py)<br/>Metrics · Risk Badge · Results Table"]
    end

    subgraph ORCH["Orchestration Layer (src/pipeline.py)"]
        PIPE["AcademicDocPipeline<br/>(load_index · index_documents · ask_question)"]
        BENCH["BenchmarkRunner (src/benchmark.py)<br/>Dataset Validation · Timestamped JSON"]
    end

    subgraph INGEST["Ingestion & Indexing Engines"]
        PDF["PDF Processor (src/pdf_processor.py)<br/>PyPDF · SHA-256 · Scanned Warnings"]
        CHK["Text Chunker (src/text_chunker.py)<br/>Page-Bound · Clause-Aware"]
        EMB["EmbeddingGenerator (src/embedding_generator.py)<br/>all-MiniLM-L6-v2 · L2-Normalized"]
    end

    subgraph QA["Grounded QA & Reliability Engines"]
        RET["AcademicRetriever (src/retriever.py)<br/>Top-k · Dedup · Threshold Gate"]
        GATE{"Sufficient Evidence?<br/>(score >= 0.35)"}
        ABSTAIN["Strict Abstention<br/>(No Gemini Call)"]
        LLM["GeminiAnswerGenerator (src/llm_generator.py)<br/>google-genai · temp=0.0 · Citation Filter"]
        EVAL["ReliabilityEvaluator (src/reliability_evaluator.py)<br/>Groundedness · Numerics · Risk"]
    end

    subgraph STORAGE["Persistence Layer"]
        FAISS[("FAISS IndexFlatIP<br/>academic_docs.index")]
        META[("JSON Chunk Metadata<br/>chunk_metadata.json")]
        DISK[("Local / Session Uploads<br/>data/uploads/<hash[:12]>/")]
    end

    SIDEBAR --> PIPE
    CHAT --> PIPE
    BENCH -. "calls ask_question()" .-> PIPE

    PIPE --> DISK
    PIPE --> PDF --> CHK --> EMB
    EMB --> FAISS
    EMB --> META
    PIPE --> RET
    FAISS <--> RET
    META <--> RET
    RET --> GATE
    GATE -- "No" --> ABSTAIN --> EVAL
    GATE -- "Yes" --> LLM --> EVAL
    EVAL --> CHAT
    EVAL --> EVALUI
```

---

## 💻 Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Language** | Python (`3.12` recommended on Streamlit Community Cloud; `.devcontainer` uses `3.11-bookworm`) |
| **Web UI** | Streamlit (`streamlit>=1.39.0,<2.0.0`) with custom CSS and headless `.streamlit/config.toml` |
| **PDF Extraction** | PyPDF (`pypdf>=5.0.0,<8.0.0`) |
| **Embeddings** | Sentence Transformers (`sentence-transformers>=3.0.0,<7.0.0`, `all-MiniLM-L6-v2`) |
| **Vector Search** | FAISS (`faiss-cpu>=1.9.0,<2.0.0`, `IndexFlatIP` + atomic JSON metadata) |
| **AI Generation** | Google Gemini via `google-genai>=2.3.0,<4.0.0` (`gemini-3.5-flash-lite`) |
| **Numerics** | NumPy (`numpy>=1.26.0,<3.0.0`) |
| **Config & Secrets** | `python-dotenv>=1.0.0,<2.0.0` + Streamlit `st.secrets` |
| **Testing** | `pytest>=8.0.0,<10.0.0` (11 test modules, 78 automated tests) |

> No external orchestration or evaluation frameworks (LangChain, LlamaIndex, Ragas, DeepEval, ChromaDB, Pinecone, FastAPI, or external databases) are used.

---

## 📂 Project Directory Structure

```text
RAG Reliability & Hallucination Detection System/
├── app.py                                      # Streamlit entry point & session bootstrap
├── README.md                                   # Project documentation
├── requirements.txt                            # Python dependencies
├── .env.example                                # Safe env var template (no real secrets)
├── .gitignore                                  # Excludes secrets, uploads, indexes & caches
├── .devcontainer/
│   └── devcontainer.json                       # Dev Container config (Python 3.11, port 8501)
├── .streamlit/
│   └── config.toml                             # Theme, headless server & 20 MB upload limit
├── src/
│   ├── __init__.py
│   ├── config.py                               # AppConfig, dotenv/st.secrets & validation
│   ├── schemas.py                              # Shared dataclasses
│   ├── pdf_processor.py                        # PDF validation, SHA-256 hashing & extraction
│   ├── text_chunker.py                         # Page-bound academic-clause-aware chunking
│   ├── embedding_generator.py                  # Lazy Sentence Transformers batch encoder
│   ├── vector_store.py                         # FAISS IndexFlatIP + atomic JSON metadata
│   ├── retriever.py                            # Top-k retrieval, dedup, threshold & context packer
│   ├── llm_generator.py                        # Grounded Gemini client & citation filter
│   ├── reliability_evaluator.py                # Groundedness, citations, numerics & risk engine
│   ├── pipeline.py                             # Central orchestrator, uploads & rollback
│   ├── benchmark.py                            # Benchmark loader, runner & JSON persistence
│   └── ui/
│       ├── __init__.py
│       ├── sidebar.py                          # Upload, sample demo, status & corruption reset
│       ├── chat_view.py                        # Question form, answers, abstentions & sources
│       └── evaluation_view.py                  # Reliability panel & on-demand benchmark UI
├── data/
│   ├── sample/
│   │   └── academicdoc_ai_sample_student_handbook.pdf  # Fictional demo handbook (3 pages)
│   ├── uploads/                                # Local uploads (gitignored, <hash[:12]>/<file>)
│   ├── vector_store/                           # Local FAISS index & metadata (gitignored)
│   └── evaluation/
│       └── benchmark_questions.json            # Fictional handbook benchmark (20 questions)
├── screenshots/
│   ├── app-interface.png
│   ├── grounded-answer.png
│   ├── reliability-metrics.png
│   └── benchmark-results.png
└── tests/
    ├── test_benchmark.py
    ├── test_config.py
    ├── test_embedding_generator.py
    ├── test_llm_generator.py
    ├── test_pdf_processor.py
    ├── test_pipeline.py
    ├── test_reliability_evaluator.py
    ├── test_retriever.py
    ├── test_schemas.py
    ├── test_text_chunker.py
    └── test_vector_store.py
```

---

## 🚀 Quick Start Guide

### Prerequisites
- **Python:** 3.12 recommended (3.11+ supported)
- **Git**
- **Google Gemini API Key:** Required for live answer generation (PDF indexing and automated tests work without it). Get a key at [Google AI Studio](https://aistudio.google.com/).

### Step 1: Clone & Create a Virtual Environment

```powershell
git clone https://github.com/BhavyaMori/AcademicDoc-AI.git
cd AcademicDoc-AI
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Step 2: Install Dependencies & Configure Environment

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

**`.env` Configuration:**
```dotenv
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
STORAGE_MODE=local
```

### Step 3: Start the Application

```powershell
python -m streamlit run app.py
```

Open `http://localhost:8501` in your browser. Click **Load Sample Handbook (Fictional)** in the sidebar for an instant demo, or upload your own academic PDFs (max `20 MB` each) and click **Index Documents**.

### Step 4: Deploy on Streamlit Community Cloud

1. Push the repository to GitHub (without `.env`, `.streamlit/secrets.toml`, `data/uploads/*`, or `data/vector_store/*`).
2. Go to [share.streamlit.io](https://share.streamlit.io/) and create an app targeting **`app.py`**.
3. Under **Advanced settings**, choose **Python 3.12** and add **Secrets**:
   ```toml
   GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
   GEMINI_MODEL = "gemini-3.5-flash-lite"
   EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
   STORAGE_MODE = "session"
   ```
4. If PyTorch hits install timeouts or RAM limits (~2.7 GB), add `--extra-index-url https://download.pytorch.org/whl/cpu` to `requirements.txt`.

> Do not upload confidential or private university documents to a public deployment.

---

## 📡 Configuration & Pipeline Reference

### Environment Variables & Thresholds (`src/config.py`)
Loaded from OS/`.env` variables first, falling back to Streamlit `st.secrets`, then defaults:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | `""` | Gemini API credential (hidden from `repr()` and error strings) |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Model used for grounded generation |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local embedding model identifier |
| `STORAGE_MODE` | `local` *(auto `session` on cloud)* | `local` persists in `data/`; `session` isolates per browser session |
| `MAX_UPLOAD_SIZE_MB` | `20` | Upload limit (matched in `.streamlit/config.toml`) |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `800` / `150` | Page-bound chunk length and trailing overlap (chars) |
| `TOP_K` / `MAX_CONTEXT_CHARS` | `5` / `12000` | Candidate chunks retrieved and max context budget |
| `MIN_SIMILARITY_THRESHOLD` | `0.35` | Pre-LLM retrieval sufficiency gate |
| `GROUNDING_SENTENCE_THRESHOLD` | `0.45` | Minimum cosine similarity for a supported sentence |
| `LOW_RISK_THRESHOLD` / `MEDIUM_RISK_THRESHOLD` | `0.75` / `0.50` | Composite risk score boundaries |

### Core Pipeline Entry Points (`src/pipeline.py` & `src/benchmark.py`)
| Interface | Description |
| :--- | :--- |
| `save_uploaded_pdf(filename, data, uploads_dir, max_bytes)` | Validates `.pdf`, size limit, and stores under `<sha256[:12]>/<safe_filename>` |
| `AcademicDocPipeline.load_index()` | Loads & validates persisted FAISS index without overwriting corrupted files |
| `AcademicDocPipeline.index_documents(pdf_paths)` | Extracts, chunks, deduplicates, embeds, indexes, and saves atomically with rollback |
| `AcademicDocPipeline.ask_question(query)` | Runs retrieval, strict abstention, grounded Gemini generation, and reliability evaluation |
| `AcademicDocPipeline.rebuild_store(remove_persisted_files)` | Explicitly clears memory and optionally deletes saved index files |
| `BenchmarkRunner.run_benchmark(questions)` | Runs dataset questions through `ask_question()` and computes aggregate/per-question metrics |
| `save_benchmark_results(artifact, evaluation_dir)` | Writes non-overwriting timestamped JSON results without saving API keys |

### Reliability Scoring Weights (`src/reliability_evaluator.py`)
| Metric / Component | Formula |
| :--- | :--- |
| **Retrieval Confidence** | `0.70 × top_similarity + 0.30 × mean_similarity` |
| **Composite Risk Score** | `0.40 × groundedness + 0.25 × citation_validity + 0.20 × numeric_consistency + 0.15 × retrieval_confidence` |
| **Escalation Guardrails** | Forced `High` if `unsupported_claim_rate >= 0.5` or invalid citations drop validity `< 0.5`; `Low` downgraded to `Medium` on any unsupported claim, invalid/missing citation, or unverified number |

### Bundled Benchmark Dataset (`data/evaluation/benchmark_questions.json`)
- **Dataset:** `northstar_fictional_handbook_benchmark` (3-page fictional Northstar Institute handbook)
- **Questions:** **20 total** — **12 answerable** (attendance, deadlines, grading, rechecking, support centre, library hours) and **8 unanswerable** (CGPA good standing, missed-exam certificate, library dues, plagiarism, credit limit, hostel fees, scholarships, cafeteria prices)
- **Metric Scope:** Groundedness, unsupported claim rate, citation validity, and numeric consistency are averaged across **non-abstained answerable responses only**; abstentions are evaluated via abstention accuracy and false abstention rate.

---

## 🧪 Verification & Maintenance

### Automated Test Suite
Run all **78 unit and integration tests** across 11 test modules (mocked embeddings/LLM, isolated temp directories):

```powershell
python -m pytest -v --capture=sys
```

> **Windows pytest note:** Use `--capture=sys` (or `-s`) to avoid intermittent `0xc0000008` DLL handle errors from `faiss-cpu` during file-descriptor capture collection on Python 3.14 Windows.

### Benchmark & Limitations Check
- **Local smoke verification:** End-to-end PDF upload/indexing, Sentence Transformers embeddings, FAISS retrieval, live `gemini-3.5-flash-lite` generation, citations, abstention, and reliability display have been manually verified locally.
- **Benchmark scope:** The bundled 20-question benchmark validates the fictional 3-page sample handbook; real-world multi-handbook university benchmark accuracy has not yet been published. Earlier `data/evaluation/benchmark_results_*.json` files were produced against an older placeholder template.
- **Known limitations:** No OCR for scanned PDFs; spelled-out numbers (`"seven"` vs `"7"`) are not normalized; no per-document deletion UI (requires rebuilding the `IndexFlatIP` store); no user authentication; heuristic similarity checks do not prove formal factual entailment.

---

## 🛡️ Security & Resilience

- **Secret Hygiene:** `GEMINI_API_KEY` is excluded from `AppConfig.__repr__()` (`repr=False`), never persisted in benchmark artifacts, and replaced with `[REDACTED]` in returned error messages.
- **Prompt-Injection Defense:** Retrieved passages are placed strictly inside `<untrusted_sources>` tags with system instructions to treat document text solely as evidence.
- **Upload Validation & Limits:** Enforces `.pdf` extensions, non-empty content, a `20 MB` ceiling, and hash-namespaced directories (`<sha256[:12]>/<filename>`).
- **Session Isolation:** Automatically isolates uploads and FAISS indexes per browser session on Streamlit Community Cloud so concurrent users cannot view each other's files.
- **Atomic Persistence & Save-Failure Rollback:** Swaps `.tmp` files into place atomically, refuses to overwrite corrupted indexes silently, and rolls back in-memory vector additions if persistence fails.

---

## 📸 Screenshots

| Application Interface | Grounded Answer with Citations |
| :---: | :---: |
| ![Application Interface](screenshots/app-interface.png) | ![Grounded Answer](screenshots/grounded-answer.png) |

| Reliability Metrics | Benchmark Evaluation |
| :---: | :---: |
| ![Reliability Metrics](screenshots/reliability-metrics.png) | ![Benchmark Results](screenshots/benchmark-results.png) |

---

## 📄 License

No license file is currently included in this repository. Add a `LICENSE` file if you plan to redistribute or accept external contributions.

---

<p align="center">
  <b>AcademicDoc AI</b>- Grounded, Verifiable &amp; Reliable RAG for Every Academic Document.
</p>
