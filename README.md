# AcademicDoc AI — RAG Reliability & Hallucination Detection System

A modular Retrieval-Augmented Generation (RAG) web application for answering questions from university academic PDF documents—such as academic regulations, examination policies, attendance rules, and student handbooks—with **strict source grounding, retrieval-based abstention, verifiable page citations, and transparent reliability evaluation**.


- **GitHub Repository:** `https://github.com/BhavyaMori/AcademicDoc-AI.git`
- **Live Demo (Streamlit Community Cloud):** `https://academicdoc-ai-qwqinnucju66gjspv7sh7x.streamlit.app/`

---

## 1. Problem Statement

General-purpose chatbots and naive RAG demos frequently generate fluent yet unreliable responses when queried about institutional policies. Common failure modes include:

- **Unsupported claims:** Introducing facts or exceptions absent from the uploaded documents.
- **Fabricated or incorrect citations:** Naming wrong documents, wrong page numbers, or nonexistent clauses.
- **Unwarranted answers:** Answering out-of-scope questions using pretrained world knowledge instead of abstaining.
- **Numeric errors:** Misstating percentages, credit limits, marks, dates, or deadlines.
- **Cross-user leakage in shared demos:** Exposing one visitor's uploaded PDFs to another visitor when cloud storage is shared globally.

---

## 2. Project Objectives

1. Ground every generated answer strictly in retrieved passages from uploaded academic PDFs.
2. Refuse to answer (without invoking the LLM) when retrieval evidence is insufficient.
3. Keep document names, page numbers, and chunk IDs under application control rather than trusting LLM-generated citations.
4. Surface measurable, interpretable reliability heuristics for every response.
5. Support safe public deployment on Streamlit Community Cloud with session-isolated storage and shared read-only model caching.

---

## 3. Key Features

- **Multi-PDF ingestion & validation** (`pypdf`) detecting invalid extensions, empty/corrupted files, password-protected PDFs, and scanned/low-text pages (with explicit warnings; no silent OCR).
- **SHA-256 content-based duplicate detection** preventing duplicate chunks/embeddings across batches and reloads.
- **Page-bound, academic-clause-aware chunking** preserving numbered headings (e.g., `2.1`, `3.2.1`) and exact page attribution without merging text across pages.
- **Local Sentence Transformers embeddings** (`sentence-transformers/all-MiniLM-L6-v2`) L2-normalized to `float32` and cached as a stateless shared resource across Streamlit sessions.
- **FAISS `IndexFlatIP` vector store** with atomic JSON metadata persistence, corruption protection, and in-memory rollback on save failures.
- **Pre-LLM evidence sufficiency gate** enforcing strict abstention when the store is empty or similarity falls below threshold.
- **Grounded Gemini generation** (`google-genai`, `gemini-3.5-flash-lite`, `temperature=0.0`) with `<untrusted_sources>` prompt-injection boundaries and invalid-source-ID filtering.
- **Sentence-level reliability evaluator** measuring retrieval confidence, groundedness, unsupported claim rate, citation validity, numeric consistency, and composite risk (`Low` / `Medium` / `High`).
- **One-click fictional sample demo** using the bundled Northstar Institute sample handbook (`data/sample/academicdoc_ai_sample_student_handbook.pdf`).
- **Session-isolated storage mode** automatically enabled on Streamlit Community Cloud so concurrent visitors cannot view each other's uploaded documents.
- **On-demand benchmark runner** supporting answerable/unanswerable datasets and non-overwriting timestamped JSON results.

---

## 4. System Architecture

```mermaid
flowchart TD
    UPLOAD["PDF Upload or Fictional Sample<br/>(src/ui/sidebar.py)"]
    PDF["PDF Validation, Hash & Extraction<br/>(src/pdf_processor.py · PyPDF)"]
    CHK["Page-Bound Clause Chunking<br/>(src/text_chunker.py)"]
    EMB["Embeddings (L2-normalized, cached model)<br/>(src/embedding_generator.py)"]
    FAISS[("FAISS IndexFlatIP + Metadata JSON<br/>(src/vector_store.py)")]

    Q["Student Question<br/>(src/ui/chat_view.py)"]
    RET["Semantic Retrieval & Filtering<br/>(src/retriever.py)"]
    GATE{"Sufficient Evidence?<br/>(score >= threshold)"}

    ABSTAIN["Strict Abstention<br/>(No Gemini Call)"]
    LLM["Gemini Grounded Generation<br/>(src/llm_generator.py · google-genai)"]
    EVAL["Reliability Evaluation<br/>(src/reliability_evaluator.py)"]
    UI["Answer, Sources & Risk Panel<br/>(app.py · src/ui/)"]
    BENCH["Benchmark Runner<br/>(src/benchmark.py)"]

    UPLOAD --> PDF --> CHK --> EMB --> FAISS
    Q --> RET
    FAISS <--> RET
    RET --> GATE
    GATE -- "No" --> ABSTAIN --> EVAL
    GATE -- "Yes" --> LLM --> EVAL
    EVAL --> UI
    BENCH -. "calls ask_question()" .-> RET
```

---

## 5. Technology Stack

| Layer | Technology |
|---|---|
| Language | Python (`3.12` recommended on Streamlit Community Cloud; locally verified on `3.14.3`) |
| Web UI | Streamlit (`streamlit`) |
| PDF Extraction | PyPDF (`pypdf`) |
| Embeddings | Hugging Face Sentence Transformers (`sentence-transformers/all-MiniLM-L6-v2`) |
| Vector Search | FAISS (`faiss-cpu`, `IndexFlatIP`) |
| LLM Generation | Gemini API (`google-genai`, `gemini-3.5-flash-lite`) |
| Numerics | NumPy (`numpy`) |
| Configuration | `python-dotenv` + Streamlit `st.secrets` |
| Testing | `pytest` |

No external orchestration or evaluation frameworks (LangChain, LlamaIndex, Ragas, DeepEval, ChromaDB, Pinecone, FastAPI, databases) are used.

---

## 6. RAG Workflow

1. **PDF Processing:** Validates extension, readability, size (max 20 MB), and encryption; computes SHA-256 hash; extracts cleaned page-numbered text; warns on blank/scanned pages.
2. **Chunking:** Splits each page independently along paragraphs, numbered academic clauses, sentences, and word boundaries with configurable overlap and running `section_hint` metadata.
3. **Embedding Generation:** Encodes chunks in batches using `all-MiniLM-L6-v2` and L2-normalizes vectors to C-contiguous `float32`.
4. **FAISS Similarity Search:** Indexes vectors inside `IndexFlatIP` so inner products equal exact cosine similarity; metadata JSON maps index rows strictly to `TextChunk` records.
5. **Retrieval Sufficiency Threshold:** Retrieves top-`k` chunks, deduplicates by `chunk_id`, and filters out chunks below `min_similarity_threshold`. If none qualify, abstains immediately.
6. **Gemini Grounded Generation:** Sends `<untrusted_sources>` passages separate from system instructions at `temperature=0.0`, requiring `[SOURCE N]` citations and ignoring embedded document instructions.
7. **Source Citations:** Maps only valid `[SOURCE N]` identifiers back to application-controlled document name, page number, and chunk ID; strips fabricated markers.
8. **Abstention:** Returns a clear abstention notice both when retrieval fails the threshold and when Gemini determines passages lack sufficient information.
9. **Sentence-Level Reliability Evaluation:** Scores each factual sentence against retrieved passages and validates citations and numeric values.

---

## 7. Reliability Evaluation Methodology

All metrics are computed locally in `src/reliability_evaluator.py` within `[0.0, 1.0]`:

| Metric | Definition |
|---|---|
| **Retrieval Confidence** | `0.70 × top_similarity + 0.30 × mean_similarity` across retrieved passages. |
| **Groundedness Score** | Mean maximum cosine similarity between each factual answer sentence and retrieved chunks (source lists and citation markers excluded). |
| **Unsupported Claim Rate** | `unsupported_sentences / total_evaluated_sentences` using `grounding_sentence_threshold`. |
| **Citation Validity Rate** | `valid_unique_citations / total_unique_citations` verified strictly against retrieved chunk IDs. |
| **Numeric Consistency Rate** | Heuristic check confirming percentages, dates, year ranges, and standalone counts appear in retrieved evidence. |
| **Risk Classification** | Weighted composite (`0.40` groundedness, `0.25` citations, `0.20` numerics, `0.15` retrieval) mapped to `Low`, `Medium`, or `High` with escalation guardrails for unsupported claims, invalid/missing citations, and unverified numbers. Abstained answers are never blindly rated `Low`. |

> **Important:** Semantic similarity and numeric-token overlap are **heuristic indicators**, not formal proof of factual entailment or production-grade hallucination prevention.

---

## 8. Project Directory Structure

```text
RAG Reliability & Hallucination Detection System/
├── app.py                                      # Streamlit entry point
├── README.md                                   # Documentation
├── requirements.txt                            # Python dependencies
├── .env.example                                # Empty env var template (safe for Git)
├── .gitignore                                  # Excludes secrets, uploads, indexes, caches
├── .streamlit/
│   └── config.toml                             # Streamlit theme, upload limit (20 MB), headless config
├── src/
│   ├── __init__.py
│   ├── config.py                               # Env + st.secrets loading, storage mode & validation
│   ├── schemas.py                              # Shared dataclasses
│   ├── pdf_processor.py                        # PDF validation, SHA-256 hashing & extraction
│   ├── text_chunker.py                         # Page-bound academic-clause-aware chunking
│   ├── embedding_generator.py                  # Lazy Sentence Transformers batch encoder
│   ├── vector_store.py                         # FAISS IndexFlatIP + atomic JSON metadata
│   ├── retriever.py                            # Top-k retrieval, dedup, threshold gate & context builder
│   ├── llm_generator.py                        # Grounded Gemini API client & citation filter
│   ├── reliability_evaluator.py                # Groundedness, citations, numeric & risk metrics
│   ├── pipeline.py                             # Orchestrator, save-failure rollback & upload guard
│   ├── benchmark.py                            # Benchmark loader, runner & JSON persistence
│   └── ui/
│       ├── __init__.py
│       ├── sidebar.py                          # Upload, sample handbook demo, status & recovery
│       ├── chat_view.py                        # Question form, answers, abstentions & sources
│       └── evaluation_view.py                  # Reliability panel & on-demand benchmark UI
├── data/
│   ├── sample/
│   │   └── academicdoc_ai_sample_student_handbook.pdf  # Fictional demo handbook (3 pages)
│   ├── uploads/                                # Local uploads (gitignored)
│   ├── vector_store/                           # Local FAISS index & metadata (gitignored)
│   └── evaluation/
│       └── benchmark_questions.json           # Fictional handbook benchmark (20 questions)
└── tests/
    ├── __init__.py
    ├── test_config.py
    ├── test_schemas.py
    ├── test_pdf_processor.py
    ├── test_text_chunker.py
    ├── test_embedding_generator.py
    ├── test_vector_store.py
    ├── test_retriever.py
    ├── test_llm_generator.py
    ├── test_reliability_evaluator.py
    ├── test_pipeline.py
    └── test_benchmark.py
```

---

## 9. Local Setup and Installation

### Prerequisites

- Python 3.12 recommended.
- Git.
- A Gemini API key from [Google AI Studio](https://aistudio.google.com/).

### Step 1: Clone the Repository

Open PowerShell or the VS Code terminal:

```powershell
git clone https://github.com/BhavyaMori/AcademicDoc-AI.git
cd AcademicDoc-AI
```

### Step 2: Create a Virtual Environment

```powershell
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Step 4: Configure the Gemini API Key

Create a local environment file:

```powershell
Copy-Item .env.example .env
```

Open `.env` and add your Gemini API key:

```env
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
```

Keep your API key private. Never commit `.env` to GitHub.

### Step 5: Run Automated Tests (Optional)

```powershell
python -m pytest -v --capture=sys
```

### Step 6: Start the Application

```powershell
python -m streamlit run app.py
```

Streamlit will start the application and display a local URL, usually:

```text
http://localhost:8501
```

Open this URL in your browser.

---

## 10. Using the Application

1. Open the application in your browser.
2. Select **Load Sample Handbook (Fictional)** in the sidebar to load the bundled Northstar Institute handbook, or upload your own academic PDF documents.
3. If uploading documents, select **Index Documents** to extract, chunk, embed and index their content.
4. Enter an academic question in the question input area.
5. Click **Ask Question** to retrieve relevant passages and generate a grounded response.
6. Review the answer, supporting document names, page citations and reliability metrics.
7. Open the evaluation section and run the benchmark to evaluate answerable and unanswerable questions.

The application may abstain when retrieved evidence is insufficient. Gemini API availability and rate limits can affect live generation and benchmark execution.

> Do not upload confidential or private university documents to a public deployment.


---

## 11. Deploying on Streamlit Community Cloud

1. Push this repository (without `.env`, `.streamlit/secrets.toml`, `data/uploads/*`, or `data/vector_store/*`) to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and click **Create app**.
3. Select your repository, branch, and main file path: **`app.py`**.
4. Under **Advanced settings**:
   - Select **Python 3.12**.
   - Paste the following into **Secrets** (replacing with your real key):
     ```toml
     GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
     GEMINI_MODEL = "gemini-3.5-flash-lite"
     EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
     STORAGE_MODE = "session"
     ```
5. Click **Deploy**.
   - On Streamlit Community Cloud, **session storage mode** is automatically enforced (even if `STORAGE_MODE` is omitted) so concurrent visitors remain isolated.
   - Local disk storage on Streamlit Community Cloud is ephemeral across restarts/redeployments.
   - If the container hits install timeouts or RAM pressure (~2.7 GB limit) due to PyTorch's default Linux wheel, you can add CPU-only PyTorch index configuration (`--extra-index-url https://download.pytorch.org/whl/cpu`) in `requirements.txt`.

---

## 12. How to Use

1. **Quick Demo:** Click **Load Sample Handbook (Fictional)** in the sidebar, *or* upload one or more academic PDFs (max 20 MB each) and click **Index Documents**.
2. **Ask a Question:** Enter an academic policy question in the main form and click **Ask Question**.
3. **Review Sources & Reliability:** Inspect the grounded answer (or abstention notice), expand **Sources** to verify exact document names and page numbers, and review the **Reliability Evaluation** panel.

> Do **not** upload confidential or private university documents to a public deployment.

---

## 13. Sample Testing Questions (for the Fictional Handbook)

The benchmark uses the bundled fictional `academicdoc_ai_sample_student_handbook.pdf` from Northstar Institute of Technology.

**Answerable questions (12):**
- What is the minimum attendance requirement per course?
- Is attendance calculated separately for each course?
- What happens if a student does not meet the attendance requirement?
- Within how many calendar days must medical absence documents be submitted after returning to classes?
- When are assessment details communicated to students?
- What is the deadline for reporting an end-semester exam timetable conflict?
- What marks range corresponds to Grade B?
- What grade point is assigned to Grade B?
- What is the minimum passing mark out of 100?
- What is the deadline for requesting rechecking?
- Does rechecking involve fresh evaluation?
- What services does the Academic Support Centre provide?


**Unanswerable questions (8):**
- What CGPA is required for good academic standing?
- What is the medical certificate deadline for a missed end-semester examination?
- Must library dues be cleared before appearing for examinations?
- What are the penalties for plagiarism?
- What is the maximum credit limit per semester?
- What are the hostel fees per semester?
- What scholarship amount is offered to top-ranked students?
- What are the cafeteria meal prices?

> **Benchmark Scope:** The shipped `data/evaluation/benchmark_questions.json` contains 20 questions (12 answerable and 8 unanswerable) based on the fictional Northstar Institute sample handbook. This is a controlled demo benchmark, not a real-world university document accuracy benchmark.

## 14. Benchmark Evaluation

`src/benchmark.py` executes structured JSON datasets against `AcademicDocPipeline.ask_question()` and calculates:
- Retrieval hit rate (`(document, page)` match in retrieved chunks)
- Abstention accuracy (correct abstentions on unanswerable items)
- False abstention rate (unexpected abstentions on answerable items)
- Mean groundedness, citation validity, unsupported claim rate, and numeric consistency (averaged across **non-abstained answerable responses only**)
- Mean top retrieval similarity

Results are written to non-overwriting timestamped files (`data/evaluation/benchmark_results_YYYYMMDD_HHMMSS.json`) with no API keys saved.



---

## 15. Testing Results

Clearly separating test categories:

- **Automated unit & integration tests (mocked embeddings/LLM, temp dirs):**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -v --capture=sys
  ```
  - Covers config/secrets/validation, schemas, PDF extraction & clause heading cleanup, text chunking, embeddings, FAISS persistence, retriever thresholding, Gemini citation filtering & error handling, reliability evaluator, pipeline orchestration & save-failure rollback, session isolation, upload size limit, and benchmark runner/persistence.
- **Manual local verification:** End-to-end PDF upload/indexing, Sentence Transformers embeddings, FAISS retrieval, live `gemini-3.5-flash-lite` generation, citations, abstention, and reliability display were manually tested locally.
- **Real-world benchmark scores:** **Not yet published** (the bundled benchmark verifies the fictional 3-page handbook; real multi-handbook university benchmark evaluation has not been recorded).
> **API Availability:** Benchmark results can be affected by Gemini API rate limits, temporary service unavailability, and free-tier quotas. API errors should be distinguished from actual retrieval or answer-quality failures.

> **Windows pytest note:** Use `--capture=sys` (or `-s`) to avoid intermittent `0xc0000008` DLL handle errors from `faiss-cpu 1.16.1` during fd-capture collection on Python 3.14 Windows.

---

## 16. Limitations

- Expand the benchmark using verified Q&A pairs from additional academic handbooks and record baseline evaluation metrics.
- **No OCR support:** Image-only/scanned PDFs trigger warnings rather than extracted text.
- **Ephemeral cloud storage:** Streamlit Community Cloud does not guarantee durable local disk across restarts; session mode resets per browser session.
- **Memory footprint:** PyTorch + Sentence Transformers can approach Streamlit Community Cloud's ~2.7 GB RAM ceiling under heavy concurrent traffic (mitigated by sharing one stateless cached model instance).
- **No per-document deletion UI:** Removing one document requires resetting/rebuilding the `IndexFlatIP` store.
- **Fictional-handbook benchmark scope:** `data/evaluation/benchmark_questions.json` targets the bundled 3-page fictional handbook; real multi-document university benchmark evaluation has not yet been performed.
- **No authentication / accounts:** Intended as a public portfolio demo; do not upload confidential files.
- **Spelled-out numbers:** Written-out values (e.g., `"seven calendar days"`) are not normalized against digits (e.g., `"7"`).

---

## 17. Future Improvements

- Replace placeholder benchmark items with verified real-handbook Q&A pairs and record baseline evaluation metrics.
- Add per-document removal & index rebuild controls in the sidebar.
- Store `embedding_model` inside `chunk_metadata.json` to catch model mismatches on reload.
- Optional OCR pipeline for scanned academic PDFs.
- Semantic entailment / NLI verification layer beyond cosine similarity heuristics.


## Screenshots

### Application Interface
![Application Interface](screenshots/app-interface.png)

### Grounded Answer with Source Citations
![Grounded Answer](screenshots/grounded-answer.png)

### Reliability Metrics
![Reliability Metrics](screenshots/reliability-metrics.png)

### Benchmark Evaluation
![Benchmark Results](screenshots/benchmark-results.png)
