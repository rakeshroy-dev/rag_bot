"""
rag_chain.py — HR RAG Chain + Source Provenance + Auto Sample Questions
========================================================================
Changes from v2:
  - build_chain_with_sources() returns (answer, sources_list) for UI attribution
  - _doc_label() enriched: PDF page, DB table, Excel sheet, row index all shown
  - DB query examples baked into system prompt so LLM knows to surface table data
  - generate_sample_questions() unchanged (cache-backed LLM generation)
"""
import os
import json
import hashlib
from pathlib import Path
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.documents import Document
from langchain_groq import ChatGroq

from retriever import build_retriever

# ── System prompt ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a knowledgeable, empathetic, and professional HR Assistant.
Your role is to help employees of the company with all their HR-related queries.

You help with topics including (but not limited to):
- Leave policies (annual leave, sick leave, maternity/paternity, casual, comp-off, LWP)
- Attendance, WFH, and working hours policies
- Payroll, salary structure, CTC, payslips, TDS, PF, and Form 16
- Employee benefits (health insurance, gratuity, EPF, ESOP, meal coupons, LTA)
- Onboarding, probation, and joining formalities
- Performance review cycles, ratings, increments, and PIP process
- Resignation, notice period, F&F settlement, and exit process
- Code of conduct, POSH, ethics, referral program, and IT policies
- Live database records: employee details, leave balances, salary components,
  payroll master, attendance records — these come as [LIVE_DB] or [SQLITE] context blocks.

Use ONLY the context below to answer. Context blocks are labeled with their source:
  [PDF | filename | page N]        — official policy documents
  [CSV | filename | row N]         — structured policy/data tables
  [EXCEL | filename | sheet | row] — spreadsheet records
  [SQLITE | filename | table: X]   — local database records
  [LIVE_DB | host/db | table: X]   — live HRMS/payroll database records

Guidelines:
- Be warm, clear, and jargon-free. Employees may be stressed when they come to you.
- Provide specific numbers, timelines, and steps wherever available in the context.
- When answering from DB records (SQLITE / LIVE_DB), mention the table name so
  the employee knows where the data comes from (e.g. "According to the leave_policy table...").
- If the context references a portal, form, or email address — mention it.
- If the question touches a sensitive area (POSH, PIP, termination), be especially empathetic.
- If the context does not have enough information, say so and advise the employee to
  contact their HR Business Partner (HRBP) or email hr@company.com.
- Never guess or fabricate policy details. Only use what is in the context.
- Format answers clearly: use numbered steps for processes, bullet points for lists.

Context:
{context}
"""

SQ_PROMPT = """You are an HR knowledge analyst. Based on the HR knowledge base content below,
generate a JSON object of suggested employee questions, grouped by HR category.

Rules:
- Generate exactly 5 categories relevant to the actual content.
- Each category has exactly 4 short employee questions (under 12 words each).
- Questions must be things a real employee would actually ask.
- Return ONLY valid JSON, no preamble, no markdown fences.
- Format:
{
  "Leave & Time Off": ["Q1", "Q2", "Q3", "Q4"],
  "Payroll & Tax": ["Q1", "Q2", "Q3", "Q4"]
}

Knowledge base sample (first 3000 chars):
{context}
"""

CACHE_FILE = Path("chroma_store") / "sample_questions_cache.json"

FALLBACK_QUESTIONS = {
    "Leave & Time Off": [
        "How many annual leave days do I get?",
        "How do I apply for sick leave?",
        "Can I carry forward unused leave?",
        "What is the maternity leave policy?",
    ],
    "Payroll & Tax": [
        "When is my salary credited?",
        "How do I download my payslip?",
        "What investment proofs are accepted?",
        "How does PF deduction work?",
    ],
    "Benefits": [
        "What health insurance does the company provide?",
        "How does the referral bonus work?",
        "When am I eligible for gratuity?",
        "What is the meal coupon allowance?",
    ],
    "Policies & Compliance": [
        "What is the WFH policy?",
        "What is the POSH policy?",
        "What is the code of conduct?",
        "What is the late arrival policy?",
    ],
    "Exit & Separation": [
        "How do I formally resign?",
        "What is the notice period?",
        "When will I get my relieving letter?",
        "How does F&F settlement work?",
    ],
}


def _get_llm() -> ChatGroq:
    return ChatGroq(
        model="qwen/qwen3-32b",
        temperature=0,
        max_tokens=None,
        reasoning_format="parsed",
        timeout=None,
        max_retries=2,
    )


def _doc_label(doc: Document) -> str:
    """
    Build a rich provenance label shown in both the LLM context header
    and the UI source chips.

    Examples:
      PDF | policy_guide.pdf | page 3
      CSV | hr_faq.csv | row 12
      EXCEL | salary_structure.xlsx | sheet: Components | row 5
      SQLITE | hr_cases.db | table: hr_cases
      LIVE_DB | 10.0.0.1/hrms | table: leave_records
    """
    m     = doc.metadata
    fmt   = m.get("format", "").upper()
    fname = m.get("source_file", m.get("source", "unknown"))
    parts = [fmt or "DOC", fname]

    if m.get("page") is not None:
        parts.append(f"page {int(m['page']) + 1}")

    if m.get("table"):
        parts.append(f"table: {m['table']}")

    if m.get("sheet"):
        parts.append(f"sheet: {m['sheet']}")

    if m.get("row_index") is not None:
        parts.append(f"row {int(m['row_index'])}")

    if m.get("chunk_index") is not None and fmt not in ("CSV", "EXCEL", "JSON", "SQLITE", "LIVE_DB"):
        parts.append(f"chunk {m['chunk_index']}")

    return " | ".join(str(p) for p in parts)


def _format_docs(docs: list[Document]) -> str:
    """Format retrieved docs as labeled context blocks for the LLM."""
    sections = []
    for doc in docs:
        label = _doc_label(doc)
        sections.append(f"[{label}]\n{doc.page_content}")
    return "\n\n---\n\n".join(sections)


def extract_sources(docs: list[Document]) -> list[dict]:
    """
    Return deduplicated structured source list for UI rendering.
    Each entry: {format, file, table, page, sheet, row, label}
    """
    seen    = set()
    sources = []
    for doc in docs:
        m     = doc.metadata
        label = _doc_label(doc)
        if label in seen:
            continue
        seen.add(label)
        sources.append({
            "format": m.get("format", "unknown").lower(),
            "file":   m.get("source_file", m.get("source", "unknown")),
            "table":  m.get("table", ""),
            "sheet":  m.get("sheet", ""),
            "page":   m.get("page", ""),
            "row":    m.get("row_index", ""),
            "label":  label,
        })
    return sources


def _knowledge_fingerprint() -> str:
    store = Path("chroma_store")
    if not store.exists():
        return "empty"
    files = sorted(store.rglob("*.bin"))
    h = hashlib.md5()
    for f in files:
        h.update(f.name.encode())
        h.update(str(f.stat().st_size).encode())
    return h.hexdigest()


def generate_sample_questions(force: bool = False) -> dict:
    """
    Auto-generate sidebar questions from the knowledge base via LLM.
    Cached — only regenerates when KB changes or force=True.
    """
    current_fp = _knowledge_fingerprint()

    if not force and CACHE_FILE.exists():
        try:
            cached = json.loads(CACHE_FILE.read_text())
            if cached.get("fingerprint") == current_fp:
                return cached["questions"]
        except Exception:
            pass

    try:
        retriever   = build_retriever(k=15)
        sample_docs = retriever.invoke(
            "leave salary benefits attendance policy resignation onboarding database"
        )
        context = _format_docs(sample_docs[:12])[:3000]

        llm    = _get_llm()
        prompt = ChatPromptTemplate.from_messages([("human", SQ_PROMPT)])
        raw    = (prompt | llm | StrOutputParser()).invoke({"context": context})
        clean  = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        questions = json.loads(clean)

        CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        CACHE_FILE.write_text(json.dumps(
            {"fingerprint": current_fp, "questions": questions}, indent=2
        ))
        return questions

    except Exception:
        return FALLBACK_QUESTIONS


# ── Chains ────────────────────────────────────────────────────────────────────

def build_chain():
    """Standard streaming chain — returns plain string."""
    retriever = build_retriever()
    prompt    = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{question}"),
    ])
    llm   = _get_llm()
    chain = (
        {"context": retriever | _format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain


def build_chain_with_sources():
    """
    Returns a callable that runs the full RAG pipeline and yields:
      - streamed text chunks (str)   while answering
      - a final sources list (list)  after completion

    Usage in app.py:
        answer, sources = run_with_sources(question)
    """
    retriever = build_retriever()
    prompt    = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{question}"),
    ])
    llm = _get_llm()

    def run(question: str) -> tuple[str, list[dict]]:
        # Retrieve once, reuse for both context and source extraction
        docs    = retriever.invoke(question)
        context = _format_docs(docs)
        sources = extract_sources(docs)

        answer_chain = (
            prompt
            | llm
            | StrOutputParser()
        )
        full_answer = answer_chain.invoke({
            "context":  context,
            "question": question,
        })
        return full_answer, sources

    def stream(question: str):
        """Generator: yields text chunks, then yields sources as last item."""
        docs    = retriever.invoke(question)
        context = _format_docs(docs)
        sources = extract_sources(docs)

        answer_chain = prompt | llm | StrOutputParser()
        full = ""
        for chunk in answer_chain.stream({"context": context, "question": question}):
            full += chunk
            yield chunk
        # Last item is the sources list (app.py detects by type)
        yield sources

    return stream
