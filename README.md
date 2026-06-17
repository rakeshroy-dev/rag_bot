# HR Assistant v2.0 — Production-Ready RAG Chatbot

A scalable, professional HR Self-Service chatbot powered by RAG (Retrieval-Augmented Generation).
Built for real company deployments — supports any file format, live database connections,
auto-generated contextual questions, and a professional employee-facing UI.

## Architecture

```
                        ┌─────────────────────────────────┐
                        │         data/ folder            │
                        │  .pdf .csv .xlsx .db .docx      │
                        │  .json .txt .md  (any format)   │
                        └──────────────┬──────────────────┘
                                       │
                        ┌─────────────────────────────────┐
                        │   Optional: LIVE_DB_URL          │
                        │  PostgreSQL / MySQL / MSSQL      │
                        │  (queries at ingest + runtime)   │
                        └──────────────┬──────────────────┘
                                       │
                               ingest.py (universal)
                                       │
                        ┌─────────────▼──────────────────┐
                        │   ChromaDB · hr_knowledge       │
                        │   (single unified collection)   │
                        └─────────────┬──────────────────┘
                                       │
                    Employee Question  │  Vector Retrieval (k=9)
                           │           │
                    ┌──────▼───────────▼──────────────────┐
                    │     RAG Chain (LangChain)            │
                    │  System Prompt + Retrieved Context   │
                    │  → Qwen3-32B on Groq (streaming)    │
                    └─────────────────┬────────────────────┘
                                      │
                    ┌─────────────────▼────────────────────┐
                    │     Streamlit Professional UI         │
                    │  Chat + Auto Questions + Admin Panel  │
                    └──────────────────────────────────────┘
```

## Files

```
hr_bot/
├── app.py          # Streamlit UI (professional, with Admin panel)
├── ingest.py       # Universal ingestion engine (all formats + live DB)
├── retriever.py    # Unified retriever (single Chroma collection)
├── rag_chain.py    # RAG chain + auto sample question generator
├── main.py         # CLI fallback
├── data/           # Drop any HR files here
├── chroma_store/   # Vector DB (auto-created on ingest)
├── pyproject.toml
└── .env.example
```

## Supported File Formats

| Format | Extension | How ingested |
|---|---|---|
| PDF | `.pdf` | Page-by-page, chunked (600 chars) |
| CSV | `.csv` | Each row = one document |
| Excel | `.xlsx`, `.xls` | Each row across all sheets |
| SQLite | `.db`, `.sqlite` | Each row from all tables |
| Word | `.docx` | Paragraphs, chunked |
| JSON | `.json` | Each array object |
| Plain text | `.txt`, `.md` | Chunked |
| **Live DB** | PostgreSQL/MySQL/MSSQL | Queried fresh on ingest |

## Setup

```bash
# 1. Install
pip install -e .

# 2. Configure
copy .env.example .env        # Windows
# cp .env.example .env        # Mac/Linux
# Add GROQ_API_KEY (required)
# Add LIVE_DB_URL (optional)

# 3. Drop your HR files into data/
#    data/leave_policy.pdf
#    data/salary_structure.xlsx
#    data/hr_cases.db
#    etc.

# 4. Ingest everything (one command)
python ingest.py

# 5. Run
streamlit run app.py
```

## Live Database Connection

Set `LIVE_DB_URL` in `.env` to connect your company's HRMS:

```bash
# PostgreSQL (Django HRMS, SAP, etc.)
LIVE_DB_URL=postgresql://hrms_user:password@db.company.com:5432/hrms

# MySQL
LIVE_DB_URL=mysql+pymysql://user:password@host/hrms_db

# SQL Server
LIVE_DB_URL=mssql+pyodbc://user:password@host/db?driver=ODBC+Driver+17+for+SQL+Server

# Specific tables only (recommended for large DBs)
LIVE_DB_TABLES=employee_master,leave_policy,salary_components,payroll_config
```

When configured, the bot queries live data at ingest time (for embedding) and also
pulls recent rows at query time as supplementary context.

## Auto Sample Questions

Questions in the sidebar are **automatically generated from your actual knowledge base** using the LLM.
They update whenever:
- You add new files and re-run `python ingest.py`
- You click "Regenerate Quick Questions" in the Admin panel

No manual maintenance needed.

## Adding New HR Documents

```bash
# Just copy files into data/ and re-run ingest
data/updated_leave_policy_2025.pdf     ← new file
data/salary_revision_circular.docx    ← new file
data/new_hr_cases.xlsx                ← new file

python ingest.py    # rebuilds knowledge base automatically
```

## Admin Panel

Access via the sidebar → ⚙️ Admin tab:
- Upload documents directly from browser
- Trigger re-ingest with one click
- View knowledge base statistics (vectors, files, formats)
- Configure live DB connection info
- Regenerate quick questions

## License
MIT — adapt freely for your organisation.
