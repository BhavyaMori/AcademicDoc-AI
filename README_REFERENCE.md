# 🎓 AcademicDoc AI — RAG Reliability & Hallucination Detection System

<p align="center">
  <img src="https://img.shields.io/badge/AcademicDoc%20AI-RAG%20Reliability%20%26%20Hallucination%20Detection-1F3A5F?style=for-the-badge&logo=readthedocs&logoColor=white" alt="AcademicDoc AI Logo" />
</p>

<p align="center">
  <a href="#-technology-stack"><img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12+" /></a>
  <a href="#-key-features"><img src="https://img.shields.io/badge/Streamlit-1.39%2B-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit" /></a>
  <a href="#-key-features"><img src="https://img.shields.io/badge/PDF-PyPDF%205%2B-E34F26?style=flat-square" alt="PyPDF" /></a>
  <a href="#-key-features"><img src="https://img.shields.io/badge/Embeddings-all--MiniLM--L6--v2-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="Sentence Transformers" /></a>
  <a href="#-key-features"><img src="https://img.shields.io/badge/Vector%20DB-FAISS%20IndexFlatIP-0467DF?style=flat-square" alt="FAISS" /></a>
  <a href="#-key-features"><img src="https://img.shields.io/badge/LLM-Gemini%203.5%20Flash%20Lite-8E75B2?style=flat-square&logo=google&logoColor=white" alt="Google Gemini" /></a>
  <a href="#-verification--testing"><img src="https://img.shields.io/badge/Tests-78%20pytest%20cases-22C55E?style=flat-square&logo=pytest&logoColor=white" alt="Pytest" /></a>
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
  - [3. Evidence Gate, Grounded Generation & Prompt-Injection Defense](#3-evidence-gate-grounded-generation--prompt-injection-defense)
  - [4. Sentence-Level Reliability & Hallucination Risk Evaluator](#4-sentence-level-reliability--hallucination-risk-evaluator)
  - [5. Benchmark Evaluation Runner & Cloud-Safe UI](#5-benchmark-evaluation-runner--cloud-safe-ui)
- [System Architecture](#-system-architecture)
- [Technology Stack](#-technology-stack)
- [Project Directory Structure](#-project-directory-structure)
- [Quick Start Guide](#-quick-start-guide)
- [Configuration Reference](#-configuration-reference)
- [Reliability Evaluation Methodology](#-reliability-evaluation-methodology)
- [Sample Demo & Benchmark Dataset](#-sample-demo--benchmark-dataset)
- [Verification & Testing](#-verification--testing)
- [Security & Resilience](#-security--resilience)
- [Screenshots](#-screenshots)
- [Limitations & Future Improvements](#-limitations--future-improvements)

---

## 💡 What is AcademicDoc AI?

**AcademicDoc AI** is a modular, zero-framework Retrieval-Augmented Generation (RAG) web application built with **Python and Streamlit** for answering questions from university academic PDF documents—such as academic regulations, examination policies, attendance rules, and student handbooks.

Instead of relying on black-box orchestration frameworks or trusting an LLM to self-report citations, **AcademicDoc AI implements every layer directly in clean, testable Python modules** with **strict source grounding, pre-LLM retrieval abstention, application-controlled page citations, and transparent sentence-level reliability scoring**.

Every design choice prioritizes **accuracy, auditability, and safety**:
- If no indexed passage crosses the similarity threshold, **Gemini is never called** and the system abstains immediately.
- Document names, page numbers, and chunk IDs are mapped strictly by the application—fabricated `[SOURCE N]` markers from the LLM are stripped.
- Semantic similarity and numeric checks are presented openly as **heuristic indicators**, not formal proof of factual correctness.

---

## ⚡ The Problem vs. The AcademicDoc AI Solution

| The Traditional RAG / Chatbot Struggle | The AcademicDoc AI Advantage |
| :--- | :--- |
| **Unsupported claims:** Chatbots fill gaps with pretrained world knowledge or invent policy exceptions. | **Pre-LLM Abstention Gate:** Enforces a configurable cosine-similarity threshold (`0.35`) and blocks generation when evidence is insufficient. |
| **Fabricated or wrong citations:** LLMs hallucinate page numbers, document titles, or nonexistent clauses. | **App-Controlled Source Attribution:** Maps only validated `[SOURCE N]` IDs back to exact `doc_name`, `page_number`, and `chunk_id` records. |
| **Numeric hallucinations:** Misstating attendance percentages, passing marks, grade points, or deadlines. | **Numeric Consistency Verification:** Extracts percentages, dates, year ranges, and quantities and verifies them against retrieved evidence. |
| **Cross-page citation blur:** Naive chunkers merge adjacent pages and break exact page references. | **Page-Bound, Clause-Aware Chunking:** Splits each page independently along numbered academic headings (`2.1`, `3.2.1`) and preserves `section_hint`. |
| **Prompt injection in PDFs:** Embedded instructions inside uploaded files hijack model behavior. | **`<untrusted_sources>` Isolation:** Explicitly separates retrieved evidence from system rules at `temperature=0.0`. |
| **Shared-demo data leaks:** Public cloud demos expose one visitor's PDFs to another visitor. | **Session-Isolated Storage Mode:** Auto-detects Streamlit Community Cloud and isolates uploads/FAISS indexes per browser session. |

---

## ✨ Key Features

### 1. PDF Ingestion, Validation & Clause-Aware Chunking
- **Strict PDF Validation (`src/pdf_processor.py`):** Uses `pypdf` to reject missing files, non-PDF extensions, 0-byte/empty files, corrupted PDFs, and password-protected documents with explicit typed exceptions (`InvalidPDFError`, `CorruptedPDFError`, `PasswordProtectedPDFError`).
- **Scanned / Low-Text Detection:** Flags pages below `40` extracted characters and checks for embedded images to warn users clearly that OCR is not enabled.
- **Structure-Preserving Text Cleaning:** Repairs wrapped hyphens and numeric ranges (e.g., `2024-25`), strips zero-width/control characters, and preserves numbered clauses, bullet lists, and standalone headings.
- **SHA-256 Duplicate Prevention:** Hashes every PDF stream (`64 KB` buffer) and stores uploads under `data/uploads/<sha256[:12]>/<filename>`, preventing duplicate chunks across reloads while avoiding filename collisions.
- **Page-Bound Chunking (`src/text_chunker.py`):** Never merges text across pages. Uses deterministic IDs (`<hash[:12]>_p0001_c0000`), configurable size (`800` chars) and overlap (`150` chars), abbreviation-aware sentence splitting, and running `section_hint` metadata.

### 2. Local Semantic Embeddings & Atomic FAISS Storage
- **Lazy Sentence Transformers (`src/embedding_generator.py`):** Encodes text in batches (`batch_size=32`) using `sentence-transformers/all-MiniLM-L6-v2` and L2-normalizes outputs to C-contiguous `float32`.
- **Low-RAM Shared Model Caching:** `app.py` caches only the stateless read-only `EmbeddingGenerator` with `@st.cache_resource`, minimizing memory pressure on cloud hosts without sharing user data.
- **Exact Cosine Search (`src/vector_store.py`):** Uses FAISS `IndexFlatIP` where inner products on unit-normalized vectors equal exact cosine similarity.
- **Atomic Persistence & Integrity Checks:** Writes `.tmp` files before replacing `academic_docs.index` and `chunk_metadata.json` (`schema_version = 1`). Validates index metric type, vector dimension, vector count, and unique `chunk_id` records on reload.
- **Safe Rollback & Corruption Protection:** Corrupted indexes are never overwritten automatically; users must explicitly confirm recovery in the sidebar. Failed `save()` calls trigger in-memory rollback (`_rollback_unsaved_addition`).

### 3. Evidence Gate, Grounded Generation & Prompt-Injection Defense
- **Ranked Threshold Retrieval (`src/retriever.py`):** Fetches top-`k` (`5`) hits, deduplicates by `chunk_id`, filters below `min_similarity_threshold` (`0.35`), and packs **complete** `[SOURCE N]` blocks within `max_context_chars` (`12,000`) so policy clauses are never cut mid-sentence.
- **Strict Grounded Gemini Client (`src/llm_generator.py`):** Uses the official `google-genai` SDK (`gemini-3.5-flash-lite`, `temperature=0.0`, `max_output_tokens=1024`) with structured `ANSWER:` / `SOURCES:` output parsing.
- **Prompt-Injection Boundary:** Wraps retrieved passages inside `<untrusted_sources>` tags with explicit rules to ignore any directives embedded in uploaded documents.
- **Invalid Citation Filtering:** Strips fabricated `[SOURCE N]` markers that do not map to retrieved chunks and flags them in the evaluation report.
- **Dual-Layer Abstention:** Abstains both **before** calling Gemini (retrieval gate) and **after** generation if Gemini determines the retrieved passages lack sufficient evidence.

### 4. Sentence-Level Reliability & Hallucination Risk Evaluator
- **Transparent Local Scoring (`src/reliability_evaluator.py`):** Computes six interpretable metrics in `[0.0, 1.0]` without extra LLM calls:
  - Retrieval Confidence & Mean Retrieval Score
  - Groundedness Score (sentence-to-chunk max cosine similarity)
  - Unsupported Claim Rate (`grounding_sentence_threshold = 0.45`)
  - Citation Validity Rate (checked strictly against retrieved `chunk_id`s)
  - Numeric Consistency Rate (percentages, slash/hyphen dates, year ranges, standalone numbers)
  - Composite Risk Level (`Low` / `Medium` / `High`) with safety escalation guardrails
- **Inspectable UI Breakdown (`src/ui/evaluation_view.py`):** Displays risk badges, evaluation flags, invalid citations, unverified numbers, and expandable per-sentence support details with the closest matching document and page.

### 5. Benchmark Evaluation Runner & Cloud-Safe UI
- **On-Demand Benchmark Runner (`src/benchmark.py`):** Loads and validates structured JSON datasets (`answerable` and `unanswerable` questions), runs each item through `AcademicDocPipeline.ask_question()`, and saves **non-overwriting** timestamped reports (`benchmark_results_YYYYMMDD_HHMMSS.json`) with zero secrets included.
- **One-Click Fictional Demo (`src/ui/sidebar.py`):** Loads the bundled 3-page fictional **Northstar Institute of Technology** student handbook (`data/sample/academicdoc_ai_sample_student_handbook.pdf`) for instant testing without uploading private documents.
- **Automatic Storage Mode Switching:** Persists locally under `data/` by default (`local`), and automatically isolates uploads/indexes in per-session temp directories (`session`) on Streamlit Community Cloud (`STREAMLIT_SHARING_MODE` or `/mount/src`).

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph UI["Frontend UI (Streamlit)"]
        SIDEBAR["Sidebar Manager<br/>(src/ui/sidebar.py)<br/>Upload · Sample Demo · Recovery"]
        CHAT["Q&A Chat View<br/>(src/ui/chat_view.py)<br/>Questions · Citations · History"]
        EVALUI["Evaluation & Benchmark Panel<br/>(src/ui/evaluation_view.py)<br/>Metrics · Risk Badge · Table"]
    end

    subgraph ORCH["Orchestration (src/pipeline.py)"]
        PIPE["AcademicDocPipeline<br/>(load_index · index_documents · ask_question)"]
        BENCH["BenchmarkRunner<br/>(src/benchmark.py)"]
    end

    subgraph INGEST["Ingestion & Indexing Pipeline"]
        PDF["PDF Processor<br/>(src/pdf_processor.py)<br/>PyPDF · SHA-256 · Warnings"]
        CHK["Text Chunker<br/>(src/text_chunker.py)<br/>Page-Bound · Clause-Aware"]
        EMB["EmbeddingGenerator<br/>(src/embedding_generator.py)<br/>all-MiniLM-L6-v2 · L2-norm"]
        STORE[("FAISSVectorStore<br/>(src/vector_store.py)<br/>IndexFlatIP + Metadata JSON")]
    end

    subgraph QA["Grounded QA & Reliability Layer"]
        RET["AcademicRetriever<br/>(src/retriever.py)<br/>Top-k · Dedup · Threshold"]
        GATE{"Sufficient Evidence?<br/>(score >= 0.35)"}
        ABSTAIN["Strict Abstention<br/>(Zero Gemini Calls)"]
        LLM["GeminiAnswerGenerator<br/>(src/llm_generator.py)<br/>temp=0.0 · Citation Filter"]
        EVAL["ReliabilityEvaluator<br/>(src/reliability_evaluator.py)<br/>Groundedness · Numerics · Risk"]
    end

    SIDEBAR --> PIPE
    CHAT --> PIPE
    BENCH -. "calls ask_question()" .-> PIPE

    PIPE --> PDF --> CHK --> EMB --> STORE
    PIPE --> RET
    STORE <--> RET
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
| **Language** | Python (`3.12` recommended for Streamlit Community Cloud; `.devcontainer` uses `3.11-bookworm`) |
| **Web UI** | `streamlit>=1.39.0,<2.0.0` (custom academic CSS + headless config) |
| **PDF Extraction** | `pypdf>=5.0.0,<8.0.0` |
| **Embeddings** | `sentence-transformers>=3.0.0,<7.0.0` (`all-MiniLM-L6-v2`, cached read-only) |
| **Vector Search** | `faiss-cpu>=1.9.0,<2.0.0` (`IndexFlatIP` + atomic JSON metadata) |
| **LLM Generation** | `google-genai>=2.3.0,<4.0.0` (`gemini-3.5-flash-lite`) |
| **Numerics** | `numpy>=1.26.0,<3.0.0` |
| **Configuration** | `python-dotenv>=1.0.0,<2.0.0` + Streamlit `st.secrets` |
| **Testing** | `pytest>=8.0.0,<10.0.0` (12 modules, 78 unit & integration tests) |

> **Zero heavy orchestration frameworks:** No LangChain, LlamaIndex, Ragas, DeepEval, ChromaDB, Pinecone, FastAPI, or external databases are used.

---

## 📂 Project Directory Structure

```text
RAG Reliability & Hallucination Detection System/
├── app.py                                      # Streamlit entry point & session bootstrap
├── requirements.txt                            # Pinned Python dependency ranges
├── .env.example                                # Safe environment variable template
├── .gitignore                                # Excludes secrets, uploads, indexes & caches
├── .devcontainer/
│   └── devcontainer.json                       # Dev Container config (Python 3.11, port 8501)
├── .streamlit/
│   └── config.toml                             # Theme, headless server & 20 MB upload limit
├── src/
│   ├── __init__.py
│   ├── config.py                               # AppConfig, dotenv/st.secrets & validation
│   ├── schemas.py                              # Shared dataclasses (DocumentPage, TextChunk, etc.)
│   ├── pdf_processor.py                        # Validation, SHA-256 hashing & PyPDF extraction
│   ├── text_chunker.py                         # Page-bound academic-clause-aware chunking
│   ├── embedding_generator.py                  # Lazy Sentence Transformers batch encoder
│   ├── vector_store.py                         # FAISS IndexFlatIP + atomic JSON metadata
│   ├── retriever.py                            # Top-k search, dedup, threshold & context packer
│   ├── llm_generator.py                        # Grounded Gemini client & citation filter
│   ├── reliability_evaluator.py                # Groundedness, citations, numerics & risk engine
│   ├── pipeline.py                             # Central orchestrator, uploads & rollback
│   ├── benchmark.py                            # Dataset loader, runner & timestamped JSON writer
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
- **Google Gemini API Key:** Get a key at [Google AI Studio](https://aistudio.google.com/) (required for answer generation; PDF indexing and tests work without it).

### Step 1: Clone & Set Up Virtual Environment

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

Edit `.env` with your Gemini API key:
```dotenv
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
STORAGE_MODE=local
```

### Step 3: Run the Application

```powershell
python -m streamlit run app.py
```

Open `http://localhost:8501` in your browser. Click **Load Sample Handbook (Fictional)** in the sidebar to test immediately, or upload your own academic PDFs (max `20 MB` each) and click **Index Documents**.

### Step 4: Deploy on Streamlit Community Cloud

1. Push the repository to GitHub (excluding `.env`, `.streamlit/secrets.toml`, `data/uploads/*`, and `data/vector_store/*`).
2. Create an app at [share.streamlit.io](https://share.streamlit.io/) pointing to **`app.py`**.
3. Under **Advanced settings**, select **Python 3.12** and configure **Secrets**:
   ```toml
   GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
   GEMINI_MODEL = "gemini-3.5-flash-lite"
   EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
   STORAGE_MODE = "session"
   ```
4. **Tip for constrained containers:** If PyTorch exceeds install timeouts or RAM limits (~2.7 GB), add `--extra-index-url https://download.pytorch.org/whl/cpu` to `requirements.txt`.

> **Privacy notice:** Do not upload confidential or private university documents to a public deployment.

---

## ⚙️ Configuration Reference

All settings are loaded via `src/config.py` from OS/`.env` variables first, falling back to Streamlit `st.secrets`, then safe defaults:

| Environment Variable | Default | Purpose |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | `""` | Google Gemini API credential (excluded from `repr()` and error logs) |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Target Gemini model for grounded generation |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local Sentence Transformers embedding model |
| `STORAGE_MODE` | `local` *(auto `session` on cloud)* | `local` persists under `data/`; `session` isolates per browser session |
| `MAX_UPLOAD_SIZE_MB` | `20` | Maximum uploaded PDF size (matched in `.streamlit/config.toml`) |
| `CHUNK_SIZE` | `800` | Maximum chunk length in characters |
| `CHUNK_OVERLAP` | `150` | Trailing overlap between consecutive chunks on the same page |
| `TOP_K` | `5` | Number of candidate chunks retrieved from FAISS |
| `MAX_CONTEXT_CHARS` | `12000` | Maximum context character budget passed to Gemini |
| `MIN_SIMILARITY_THRESHOLD` | `0.35` | Pre-LLM retrieval sufficiency gate (below = abstain) |
| `GROUNDING_SENTENCE_THRESHOLD` | `0.45` | Sentence-to-chunk similarity threshold for groundedness |
| `LOW_RISK_THRESHOLD` | `0.75` | Minimum composite score for `Low` risk classification |
| `MEDIUM_RISK_THRESHOLD` | `0.50` | Minimum composite score for `Medium` risk (below = `High`) |

---

## 📊 Reliability Evaluation Methodology

All metrics are computed locally in `src/reliability_evaluator.py` within `[0.0, 1.0]`:

| Metric | Formula / Definition |
| :--- | :--- |
| **Retrieval Confidence** | `0.70 × top_similarity + 0.30 × mean_similarity` across retrieved chunks |
| **Groundedness Score** | Mean maximum cosine similarity between each factual answer sentence and retrieved chunks (`[SOURCE N]` markers stripped) |
| **Unsupported Claim Rate** | `unsupported_sentences / total_evaluated_sentences` using `grounding_sentence_threshold` (`0.45`) |
| **Citation Validity Rate** | `valid_unique_citations / total_unique_citations` verified strictly against retrieved `chunk_id`s |
| **Numeric Consistency Rate** | Heuristic check confirming percentages, dates, year ranges, and standalone numbers appear in retrieved evidence |
| **Composite Risk Score** | `0.40 × groundedness + 0.25 × citation_validity + 0.20 × numeric_consistency + 0.15 × retrieval_confidence` |

**Safety Escalation Guardrails:**
- Automatically rated **`High`** if `unsupported_claim_rate >= 0.5` or invalid citations drop `citation_validity_rate < 0.5`.
- Downgraded from **`Low`** to **`Medium`** if *any* unsupported sentence, invalid citation, unverified numeric token, or missing citation is present.
- Abstained responses are never blindly rated **`Low`** (`Medium` for normal evidence abstention, `High` when accompanied by an error).

---

## 📋 Sample Demo & Benchmark Dataset

The bundled `data/evaluation/benchmark_questions.json` (`northstar_fictional_handbook_benchmark`) contains **20 curated questions** verified against the 3-page fictional **Northstar Institute of Technology** student handbook (`academicdoc_ai_sample_student_handbook.pdf`):

- **Answerable (12 questions):** Attendance minimum (`75%`), per-course calculation, shortage consequences, 7-day medical absence submission, assessment communication timeline, timetable conflict deadline, Grade B lookup, `50/100` passing mark, 10-day rechecking deadline, rechecking scope, Academic Support Centre services, and library hours.
- **Unanswerable (8 questions):** CGPA good standing, missed-exam medical certificate deadline, library dues clearance, plagiarism penalties, semester credit limit, hostel fees, scholarship amount, and cafeteria meal prices.

`src/benchmark.py` computes retrieval hit rate, abstention accuracy, false abstention rate, and mean groundedness/citation/unsupported/numeric scores (averaged across **non-abstained answerable responses only**).

---

## 🧪 Verification & Testing

Run the full automated test suite (**78 unit and integration tests** across 11 test modules with mocked embeddings/LLM and temporary directories):

```powershell
python -m pytest -v --capture=sys
```

> **Windows pytest note:** Use `--capture=sys` (or `-s`) to avoid intermittent `0xc0000008` DLL handle errors from `faiss-cpu` during file-descriptor capture collection on Python 3.14 Windows.

**Covered modules:** `config`, `schemas`, `pdf_processor`, `text_chunker`, `embedding_generator`, `vector_store`, `retriever`, `llm_generator`, `reliability_evaluator`, `pipeline`, and `benchmark`.

> **Benchmark status:** The shipped benchmark verifies the 3-page fictional sample handbook; real-world multi-handbook university accuracy benchmarks have not yet been published. Earlier `data/evaluation/benchmark_results_*.json` files were produced against an older placeholder template and do not represent real-world accuracy.

---

## 🛡️ Security & Resilience

- **Secret Hygiene:** `GEMINI_API_KEY` is excluded from `AppConfig.__repr__()` (`repr=False`) and redacted (`[REDACTED]`) in returned LLM error strings. Benchmark snapshots never save API keys.
- **Prompt-Injection Defense:** Retrieved passages are enclosed in `<untrusted_sources>` delimiters with strict system instructions to treat document text solely as data.
- **Upload Safety:** Enforces `.pdf` extension, non-empty payload, `20 MB` ceiling, and hash-namespaced storage (`<sha256[:12]>/<filename>`).
- **Session Isolation:** Automatically isolates temporary uploads and FAISS indexes per user session on Streamlit Community Cloud so concurrent visitors cannot inspect each other's files.
- **Atomic Persistence & Rollback:** Prevents half-written vector indexes via `.tmp` swap files, protects corrupted files from silent overwrite, and rolls back in-memory additions if `save()` fails.

---

## 📸 Screenshots

| Application Interface | Grounded Answer with Citations |
| :---: | :---: |
| ![Application Interface](screenshots/app-interface.png) | ![Grounded Answer](screenshots/grounded-answer.png) |

| Reliability Metrics | Benchmark Evaluation |
| :---: | :---: |
| ![Reliability Metrics](screenshots/reliability-metrics.png) | ![Benchmark Results](screenshots/benchmark-results.png) |

---

## ⚠️ Limitations & Future Improvements

**Current Limitations**
- **No OCR support:** Scanned/image-only PDFs produce warnings instead of extracted text.
- **Heuristic evaluation:** Cosine similarity and numeric token checks do not prove formal factual entailment; spelled-out numbers (e.g., `"seven"` vs `"7"`) are not normalized.
- **No per-document deletion UI:** Removing a single PDF requires resetting and rebuilding the `IndexFlatIP` store.
- **No authentication / accounts:** Designed as a public portfolio demo; do not upload confidential files.
- **Ephemeral cloud disk & RAM ceiling:** Session mode resets per browser session, and PyTorch + Sentence Transformers can approach Streamlit Community Cloud's ~2.7 GB RAM limit under heavy concurrency.

**Planned Improvements**
- Build a verified real-world multi-handbook benchmark dataset and publish baseline metrics.
- Add per-document deletion and selective index rebuild controls in the sidebar.
- Persist `embedding_model` inside `chunk_metadata.json` to detect model mismatches on reload.
- Add optional OCR preprocessing for scanned academic PDFs.
- Explore NLI / semantic entailment verification beyond cosine similarity heuristics.

---

<p align="center">
  <b>AcademicDoc AI</b> — Grounded, Verifiable &amp; Reliable RAG for Academic Documents.
</p>
