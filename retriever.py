"""
retriever.py — Unified HR Knowledge Retriever
===============================================
Single Chroma collection 'hr_knowledge' that holds all ingested sources.
Supports optional live DB query passthrough for real-time structured data.
"""
import os
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.runnables import RunnableLambda
from langchain_core.documents import Document

CHROMA_DIR  = "chroma_store"
COLLECTION  = "hr_knowledge"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LIVE_DB_URL = os.getenv("LIVE_DB_URL", "")


def _live_db_lookup(query: str, k: int = 3) -> list[Document]:
    """
    Optional: run a semantic-like search against a live relational DB.
    Fetches recent/relevant rows from configured tables and wraps as Documents.
    Only used when LIVE_DB_URL is set in .env.
    """
    if not LIVE_DB_URL:
        return []
    try:
        from sqlalchemy import create_engine, text
        import os
        tables = [t.strip() for t in os.getenv("LIVE_DB_TABLES", "").split(",") if t.strip()]
        if not tables:
            return []
        engine = create_engine(LIVE_DB_URL)
        docs = []
        # Pull a small recent sample from each configured table as live context
        with engine.connect() as conn:
            for table in tables[:3]:
                try:
                    rows = conn.execute(
                        text(f"SELECT * FROM {table} ORDER BY 1 DESC LIMIT 10")
                    ).mappings().fetchall()
                    for row in rows:
                        content = "\n".join(f"{k}: {v}" for k, v in row.items() if v is not None)
                        docs.append(Document(
                            page_content=content,
                            metadata={"source": "live_db", "table": table, "format": "live_db"}
                        ))
                except Exception:
                    pass
        return docs[:k]
    except Exception:
        return []


def build_retriever(k: int = 9) -> RunnableLambda:
    """
    Build a unified retriever over the single 'hr_knowledge' collection.
    k = total documents to retrieve (split across vector + optional live DB).
    """
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    store = Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )

    k_vector = k - 2 if LIVE_DB_URL else k
    vector_retriever = store.as_retriever(search_kwargs={"k": k_vector})

    def retrieve(query: str) -> list[Document]:
        vector_docs = vector_retriever.invoke(query)
        live_docs   = _live_db_lookup(query, k=2) if LIVE_DB_URL else []
        return vector_docs + live_docs

    return RunnableLambda(retrieve)
