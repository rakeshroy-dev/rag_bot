"""
ingest.py — Universal HR Knowledge Base Ingestion Engine
=========================================================
Drop ANY supported file into data/ and run:  python ingest.py

Supported formats (auto-detected by extension):
  .pdf          — PDF documents (multi-page, chunked)
  .csv          — CSV tables  (each row = one document)
  .xlsx / .xls  — Excel workbooks (each sheet processed)
  .db / .sqlite — SQLite databases (each table = documents)
  .docx         — Word documents (paragraphs chunked)
  .json         — JSON array of objects (each object = document)
  .txt / .md    — Plain text / Markdown (chunked)

Architecture:
  data/ files → loaders/ (per-format) → Document list
  → RecursiveCharacterTextSplitter (for long-form)
  → HuggingFace embeddings → ChromaDB 'hr_knowledge' collection
  (single unified collection — no per-format silos)

Live DB connection:
  Set LIVE_DB_URL in .env for PostgreSQL/MySQL/MSSQL.
  Tables are queried fresh on each ingest run.
  Example: postgresql://user:pass@host:5432/hrms_db
"""
import os
import glob
import json
import sqlite3
import logging
from pathlib import Path
from typing import Generator

os.environ["TRANSFORMERS_VERBOSITY"] = "error"

import pandas as pd
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# ── Configuration ─────────────────────────────────────────────────────────────
CHROMA_DIR    = "chroma_store"
COLLECTION    = "hr_knowledge"
DATA_DIR      = "data"
EMBED_MODEL   = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE    = 700
CHUNK_OVERLAP = 120
LIVE_DB_URL   = os.getenv("LIVE_DB_URL", "")        # optional live DB
LIVE_DB_TABLES = os.getenv("LIVE_DB_TABLES", "")    # comma-sep table names

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ".", " "],
)


# ══════════════════════════════════════════════════════════════════════════════
# Per-format loaders  (each yields Document objects)
# ══════════════════════════════════════════════════════════════════════════════

def _meta(filename: str, fmt: str, **extra) -> dict:
    return {"source": "hr_knowledge", "source_file": filename, "format": fmt, **extra}


def load_pdf(path: Path) -> list[Document]:
    from langchain_community.document_loaders import PyPDFLoader
    pages = PyPDFLoader(str(path)).load()
    chunks = splitter.split_documents(pages)
    for i, c in enumerate(chunks):
        c.metadata.update(_meta(path.name, "pdf", chunk_index=i, page=c.metadata.get("page", 0)))
    log.info(f"    PDF  : {len(pages)} pages → {len(chunks)} chunks")
    return chunks


def load_csv(path: Path) -> list[Document]:
    df = pd.read_csv(path, dtype=str).fillna("")
    docs = []
    for i, row in df.iterrows():
        content = "\n".join(f"{col}: {val}" for col, val in row.items() if val.strip())
        docs.append(Document(page_content=content,
                             metadata=_meta(path.name, "csv", row_index=i)))
    log.info(f"    CSV  : {len(docs)} rows → {len(docs)} documents")
    return docs


def load_excel(path: Path) -> list[Document]:
    xl = pd.ExcelFile(path)
    docs = []
    for sheet in xl.sheet_names:
        df = xl.parse(sheet, dtype=str).fillna("")
        for i, row in df.iterrows():
            content = "\n".join(f"{col}: {val}" for col, val in row.items() if str(val).strip())
            docs.append(Document(page_content=content,
                                 metadata=_meta(path.name, "excel", sheet=sheet, row_index=i)))
    log.info(f"    XLSX : {len(xl.sheet_names)} sheets → {len(docs)} documents")
    return docs


def load_sqlite(path: Path) -> list[Document]:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    tables = [r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall()]
    docs = []
    for table in tables:
        rows = conn.execute(f"SELECT * FROM [{table}]").fetchall()
        for row in rows:
            content = "\n".join(f"{k}: {v}" for k, v in dict(row).items() if v is not None)
            docs.append(Document(page_content=content,
                                 metadata=_meta(path.name, "sqlite", table=table)))
    conn.close()
    log.info(f"    SQLite: {len(tables)} tables → {len(docs)} documents")
    return docs


def load_docx(path: Path) -> list[Document]:
    import docx
    doc = docx.Document(str(path))
    full_text = "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())
    raw = [Document(page_content=full_text, metadata=_meta(path.name, "docx"))]
    chunks = splitter.split_documents(raw)
    for i, c in enumerate(chunks):
        c.metadata["chunk_index"] = i
    log.info(f"    DOCX : {len(doc.paragraphs)} paragraphs → {len(chunks)} chunks")
    return chunks


def load_json(path: Path) -> list[Document]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = [data]
    docs = []
    for i, item in enumerate(data):
        content = "\n".join(f"{k}: {v}" for k, v in item.items())
        docs.append(Document(page_content=content,
                             metadata=_meta(path.name, "json", item_index=i)))
    log.info(f"    JSON : {len(docs)} objects → {len(docs)} documents")
    return docs


def load_text(path: Path) -> list[Document]:
    text = path.read_text(encoding="utf-8", errors="replace")
    raw = [Document(page_content=text, metadata=_meta(path.name, "text"))]
    chunks = splitter.split_documents(raw)
    for i, c in enumerate(chunks):
        c.metadata["chunk_index"] = i
    log.info(f"    TEXT : {len(text)} chars → {len(chunks)} chunks")
    return chunks


# ── Extension → loader map ────────────────────────────────────────────────────
LOADERS = {
    ".pdf":    load_pdf,
    ".csv":    load_csv,
    ".xlsx":   load_excel,
    ".xls":    load_excel,
    ".db":     load_sqlite,
    ".sqlite": load_sqlite,
    ".sqlite3":load_sqlite,
    ".docx":   load_docx,
    ".json":   load_json,
    ".txt":    load_text,
    ".md":     load_text,
}


# ══════════════════════════════════════════════════════════════════════════════
# Live database connector  (PostgreSQL / MySQL / MSSQL via SQLAlchemy)
# ══════════════════════════════════════════════════════════════════════════════

def load_live_db() -> list[Document]:
    """
    Connect to LIVE_DB_URL and ingest rows from LIVE_DB_TABLES.
    Tables listed in LIVE_DB_TABLES (comma-separated) are fully ingested.
    If LIVE_DB_TABLES is empty, all non-system tables are used.
    """
    if not LIVE_DB_URL:
        return []

    try:
        from sqlalchemy import create_engine, inspect, text
    except ImportError:
        log.warning("  sqlalchemy not installed. Skipping live DB. Run: pip install sqlalchemy")
        return []

    log.info(f"\n  Connecting to live DB: {LIVE_DB_URL.split('@')[-1]}")
    engine = create_engine(LIVE_DB_URL)
    inspector = inspect(engine)

    tables = (
        [t.strip() for t in LIVE_DB_TABLES.split(",") if t.strip()]
        if LIVE_DB_TABLES
        else inspector.get_table_names()
    )

    docs = []
    with engine.connect() as conn:
        for table in tables:
            try:
                rows = conn.execute(text(f"SELECT * FROM {table} LIMIT 5000")).mappings().fetchall()
                for row in rows:
                    content = "\n".join(f"{k}: {v}" for k, v in row.items() if v is not None)
                    docs.append(Document(
                        page_content=content,
                        metadata=_meta(f"live_db:{LIVE_DB_URL.split('@')[-1]}", "live_db", table=table)
                    ))
                log.info(f"    LiveDB [{table}]: {len(rows)} rows ingested")
            except Exception as e:
                log.warning(f"    LiveDB [{table}]: skipped ({e})")

    return docs


# ══════════════════════════════════════════════════════════════════════════════
# Main ingestion runner
# ══════════════════════════════════════════════════════════════════════════════

def scan_data_dir(data_dir: str) -> list[Document]:
    all_docs: list[Document] = []
    files = sorted(Path(data_dir).iterdir())

    supported = [f for f in files if f.suffix.lower() in LOADERS and f.is_file()]
    skipped   = [f for f in files if f.suffix.lower() not in LOADERS and f.is_file()]

    if not supported:
        log.info(f"  No supported files found in {data_dir}/")
        return []

    for fpath in supported:
        log.info(f"  Loading: {fpath.name}")
        try:
            loader_fn = LOADERS[fpath.suffix.lower()]
            docs = loader_fn(fpath)
            all_docs.extend(docs)
        except Exception as e:
            log.warning(f"    ERROR loading {fpath.name}: {e}")

    if skipped:
        log.info(f"\n  Skipped (unsupported): {[f.name for f in skipped]}")

    return all_docs


def main():
    log.info("=" * 60)
    log.info("  HR Knowledge Base — Universal Ingest Engine")
    log.info("=" * 60)

    # 1. Scan data/ folder
    log.info(f"\nScanning {DATA_DIR}/ ...")
    all_docs = scan_data_dir(DATA_DIR)

    # 2. Live DB (optional)
    live_docs = load_live_db()
    all_docs.extend(live_docs)

    if not all_docs:
        log.info("\nNothing to ingest. Add files to data/ or configure LIVE_DB_URL.")
        return

    log.info(f"\nTotal documents to embed: {len(all_docs)}")

    # 3. Embed
    log.info("\nLoading embedding model...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    # 4. Delete old collection → rebuild clean
    log.info(f"Rebuilding Chroma collection '{COLLECTION}'...")
    old = Chroma(collection_name=COLLECTION, embedding_function=embeddings,
                 persist_directory=CHROMA_DIR)
    old.delete_collection()

    vectorstore = Chroma.from_documents(
        documents=all_docs,
        embedding=embeddings,
        collection_name=COLLECTION,
        persist_directory=CHROMA_DIR,
    )

    count = vectorstore._collection.count()
    log.info(f"\nDone. {count} vectors stored in '{COLLECTION}'.")

    # 5. Summary table
    from collections import Counter
    by_file = Counter(d.metadata.get("source_file", "unknown") for d in all_docs)
    by_fmt  = Counter(d.metadata.get("format", "unknown") for d in all_docs)

    log.info(f"\nBy file ({len(by_file)} sources):")
    for fname, cnt in sorted(by_file.items()):
        log.info(f"  {fname:50s} {cnt:>5} docs")

    log.info(f"\nBy format:")
    for fmt, cnt in sorted(by_fmt.items()):
        log.info(f"  {fmt:15s} {cnt:>5} docs")

    log.info("\nRe-run anytime files change: python ingest.py")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
