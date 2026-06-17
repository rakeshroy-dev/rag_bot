"""
app.py — HR Assistant v2.1 · Professional Streamlit Interface
=============================================================
Changes from v2:
  - Source attribution panel shown under every answer (page / table / sheet / row)
  - Re-ingest runs in-process (no subprocess) → no package errors
  - DB query guidance shown contextually in chat
  - Source chips color-coded by format (PDF/CSV/DB/Excel/Live)
"""
import os
import sys
import json
import datetime
import importlib
from pathlib import Path

os.environ["TRANSFORMERS_VERBOSITY"] = "error"

import streamlit as st
from dotenv import load_dotenv
from rag_chain import build_chain_with_sources, generate_sample_questions
from retriever import build_retriever

load_dotenv()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="HR Assistant",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": "mailto:hr@company.com",
        "About": "HR Assistant v2.1 — RAG + Qwen3-32B on Groq"
    }
)

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
html, body, [class*="css"] { font-family: 'Inter','Segoe UI',sans-serif; }

.hr-header {
    background: linear-gradient(135deg,#1e3a5f 0%,#2563eb 100%);
    border-radius: 12px; padding: 20px 28px; margin-bottom: 20px;
    display: flex; align-items: center; justify-content: space-between;
}
.hr-header-title { color:white; font-size:1.5rem; font-weight:700; margin:0; letter-spacing:-0.02em; }
.hr-header-sub   { color:rgba(255,255,255,0.75); font-size:0.85rem; margin-top:2px; }
.hr-header-badge {
    background:rgba(255,255,255,0.15); border:1px solid rgba(255,255,255,0.3);
    color:white; font-size:0.72rem; font-weight:600; padding:4px 12px;
    border-radius:20px; letter-spacing:0.03em;
}

.status-pill {
    display:inline-flex; align-items:center; gap:5px;
    font-size:0.72rem; font-weight:600; padding:3px 10px; border-radius:20px; margin:2px;
}
.status-online  { background:#dcfce7; color:#166534; }
.status-offline { background:#fef2f2; color:#991b1b; }
.status-info    { background:#eff6ff; color:#1e40af; }

section[data-testid="stSidebar"] {
    background:#f8fafc; border-right:1px solid #e2e8f0;
}
section[data-testid="stSidebar"] .stButton > button {
    background:white; border:1px solid #e2e8f0; border-radius:8px;
    font-size:0.80rem; text-align:left; padding:8px 12px; color:#374151;
    width:100%; transition:all 0.15s; margin-bottom:3px;
    white-space:normal; height:auto; line-height:1.4;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    background:#eff6ff; border-color:#2563eb; color:#1e40af; transform:translateX(2px);
}

.cat-label {
    font-size:0.68rem; font-weight:700; letter-spacing:0.1em; text-transform:uppercase;
    color:#6b7280; padding:10px 0 4px 0; border-top:1px solid #e5e7eb;
    margin-top:4px; display:block;
}

/* Source attribution panel */
.source-panel {
    background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px;
    padding:8px 12px; margin-top:8px;
}
.source-panel-title {
    font-size:0.68rem; font-weight:700; color:#6b7280;
    text-transform:uppercase; letter-spacing:0.06em; margin-bottom:6px;
}
.src-chip {
    display:inline-block; font-size:0.68rem; font-weight:600;
    padding:3px 8px; border-radius:4px; margin:2px;
    border:1px solid #e2e8f0; white-space:nowrap;
}
.src-pdf   { background:#fef2f2; color:#991b1b;  border-color:#fecaca; }
.src-csv   { background:#f0fdf4; color:#166534;  border-color:#bbf7d0; }
.src-excel { background:#f0fdf4; color:#166534;  border-color:#bbf7d0; }
.src-sqlite{ background:#eff6ff; color:#1e40af;  border-color:#bfdbfe; }
.src-live_db{background:#faf5ff; color:#6b21a8; border-color:#e9d5ff; }
.src-text  { background:#fffbeb; color:#92400e;  border-color:#fde68a; }
.src-json  { background:#fff7ed; color:#9a3412;  border-color:#fdba74; }
.src-docx  { background:#f0f9ff; color:#0c4a6e;  border-color:#bae6fd; }
.src-other { background:#f1f5f9; color:#475569;  border-color:#e2e8f0; }

/* DB hint box */
.db-hint {
    background:linear-gradient(135deg,#eff6ff,#f8faff);
    border:1px solid #bfdbfe; border-radius:10px;
    padding:14px 16px; margin:12px 0; font-size:0.82rem; color:#1e3a5f;
}
.db-hint strong { color:#1e40af; }

/* Welcome card */
.welcome-card {
    background:linear-gradient(135deg,#eff6ff 0%,#f8faff 100%);
    border:1px solid #bfdbfe; border-radius:12px; padding:20px 24px; margin-bottom:16px;
}
.topic-chip {
    display:inline-block; background:white; border:1px solid #bfdbfe;
    color:#1e40af; font-size:0.75rem; font-weight:500;
    padding:4px 10px; border-radius:20px; margin:3px;
}

.kb-stat { background:white; border:1px solid #e2e8f0; border-radius:10px;
           padding:12px 16px; text-align:center; margin:4px 0; }
.kb-stat-value { font-size:1.4rem; font-weight:700; color:#1e3a5f; }
.kb-stat-label { font-size:0.72rem; color:#6b7280; margin-top:2px; }
</style>
""", unsafe_allow_html=True)


# ── Session state ─────────────────────────────────────────────────────────────
for k, v in {
    "messages":        [],      # [{role, content, sources}]
    "pending_q":       None,
    "sample_questions": None,
}.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ── Cached resources ──────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_stream_fn():
    return build_chain_with_sources()


@st.cache_data(show_spinner=False, ttl=300)
def get_sample_questions():
    return generate_sample_questions()


@st.cache_data(show_spinner=False, ttl=60)
def get_kb_stats():
    try:
        from langchain_chroma import Chroma
        from langchain_huggingface import HuggingFaceEmbeddings
        emb   = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        store = Chroma(collection_name="hr_knowledge",
                       embedding_function=emb, persist_directory="chroma_store")
        count = store._collection.count()
        meta  = store._collection.get(include=["metadatas"]).get("metadatas", []) or []
        files   = {m.get("source_file","?") for m in meta if m}
        formats = {m.get("format","?")      for m in meta if m}
        tables  = {m.get("table","")        for m in meta if m and m.get("table")}
        return {
            "total":   count,
            "files":   sorted(files - {"?", "unknown"}),
            "formats": sorted(formats - {"?", "unknown"}),
            "tables":  sorted(tables),
        }
    except Exception as e:
        return {"total": 0, "files": [], "formats": [], "tables": [], "error": str(e)}


# ── Source chip renderer ───────────────────────────────────────────────────────
def render_sources(sources: list[dict]):
    if not sources:
        return
    fmt_icon = {
        "pdf":"📄","csv":"📊","excel":"📊","xlsx":"📊","sqlite":"🗄️",
        "live_db":"🔴","text":"📃","txt":"📃","md":"📃",
        "json":"🔣","docx":"📝","unknown":"📁",
    }
    chips = ""
    for s in sources:
        fmt   = s.get("format","other").lower()
        icon  = fmt_icon.get(fmt, "📁")
        label = s.get("label","")
        css   = f"src-{fmt}" if fmt in ("pdf","csv","excel","sqlite","live_db","text","json","docx") else "src-other"
        chips += f'<span class="src-chip {css}" title="{label}">{icon} {label}</span>'

    st.markdown(f"""
    <div class="source-panel">
        <div class="source-panel-title">📍 Sources used</div>
        <div>{chips}</div>
    </div>
    """, unsafe_allow_html=True)


# ── In-process ingest (no subprocess → no env issues) ─────────────────────────
def run_ingest_inprocess() -> tuple[bool, str]:
    """
    Import and run ingest.main() in the same Python process.
    This avoids all subprocess / virtual-env / package resolution issues.
    """
    import io
    import logging
    from contextlib import redirect_stdout

    buf = io.StringIO()
    try:
        # Dynamically import ingest.py from current directory
        import importlib.util
        spec = importlib.util.spec_from_file_location("ingest", Path("ingest.py"))
        mod  = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # Capture print output
        import unittest.mock as mock
        output_lines = []
        original_info = logging.getLogger("root").info

        with mock.patch("builtins.print", side_effect=lambda *a, **k: output_lines.append(" ".join(str(x) for x in a))):
            mod.main()

        return True, "\n".join(output_lines)
    except Exception as e:
        import traceback
        return False, traceback.format_exc()


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding:16px 0 8px;">
        <div style="display:flex;align-items:center;gap:10px;">
            <div style="width:36px;height:36px;background:linear-gradient(135deg,#1e3a5f,#2563eb);
                        border-radius:8px;display:flex;align-items:center;justify-content:center;">
                <span style="color:white;font-size:18px;">🏢</span>
            </div>
            <div>
                <div style="font-weight:700;font-size:0.95rem;color:#1e3a5f;">HR Assistant</div>
                <div style="font-size:0.70rem;color:#6b7280;">Employee Self-Service Portal</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    kb  = get_kb_stats()
    ldb = bool(os.getenv("LIVE_DB_URL",""))
    st.markdown(f"""
    <div style="margin:8px 0 12px;">
        <span class="status-pill status-{'online' if kb['total']>0 else 'offline'}">
            {'● KB Online' if kb['total']>0 else '● KB Offline'}
        </span>
        <span class="status-pill status-{'online' if ldb else 'info'}">
            {'● Live DB' if ldb else '○ Local DB'}
        </span>
    </div>
    """, unsafe_allow_html=True)

    tab_chat, tab_admin = st.tabs(["💬 Chat", "⚙️ Admin"])

    # ── CHAT TAB ──────────────────────────────────────────────────────────────
    with tab_chat:
        st.markdown("**Quick Questions**")
        st.caption("Tap any topic to ask instantly.")

        if st.session_state.sample_questions is None:
            try:
                st.session_state.sample_questions = get_sample_questions()
            except Exception:
                st.session_state.sample_questions = {}

        sq = st.session_state.sample_questions or {}
        for category, questions in sq.items():
            st.markdown(f'<span class="cat-label">{category}</span>', unsafe_allow_html=True)
            for q in questions:
                if st.button(q, key=f"sq_{hash(q)}", use_container_width=True):
                    st.session_state.pending_q = q

        st.divider()
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🗑️ Clear", use_container_width=True):
                st.session_state.messages = []
                st.rerun()
        with col2:
            if st.session_state.messages:
                export_lines = []
                for m in st.session_state.messages:
                    role = "You" if m["role"] == "user" else "HR Assistant"
                    export_lines.append(f"{role}: {m['content']}")
                    if m.get("sources"):
                        export_lines.append("Sources: " + " | ".join(s["label"] for s in m["sources"]))
                    export_lines.append("")
                ts = datetime.datetime.now().strftime("%Y%m%d_%H%M")
                st.download_button("📥 Export", data="\n".join(export_lines).encode(),
                                   file_name=f"hr_chat_{ts}.txt", mime="text/plain",
                                   use_container_width=True)
            else:
                st.button("📥 Export", use_container_width=True, disabled=True)

        # KB file list
        st.divider()
        st.markdown('<div style="font-size:0.72rem;color:#6b7280;"><strong>Knowledge Sources</strong></div>',
                    unsafe_allow_html=True)
        fmt_icon = {"pdf":"📄","csv":"📊","xlsx":"📊","excel":"📊","db":"🗄️",
                    "sqlite":"🗄️","docx":"📝","json":"🔣","txt":"📃","md":"📃"}
        for f in kb["files"][:8]:
            ext  = Path(f).suffix.lower().strip(".")
            icon = fmt_icon.get(ext, "📁")
            st.markdown(f'<div style="font-size:0.70rem;color:#374151;padding:1px 0;">{icon} {f}</div>',
                        unsafe_allow_html=True)
        if len(kb["files"]) > 8:
            st.caption(f"+ {len(kb['files'])-8} more files")
        if kb["tables"]:
            st.markdown('<div style="font-size:0.68rem;color:#6b7280;margin-top:4px;"><strong>DB Tables</strong></div>',
                        unsafe_allow_html=True)
            for t in kb["tables"][:5]:
                st.markdown(f'<div style="font-size:0.70rem;color:#374151;">🗄️ {t}</div>',
                            unsafe_allow_html=True)

        st.markdown(f'<div style="font-size:0.70rem;color:#9ca3af;margin-top:6px;">{kb["total"]:,} vectors · {len(kb["files"])} files</div>',
                    unsafe_allow_html=True)
        st.divider()
        st.markdown('<div style="font-size:0.70rem;color:#9ca3af;line-height:1.6;">⚠️ For urgent matters contact your <strong>HRBP</strong> or email <strong>hr@company.com</strong></div>',
                    unsafe_allow_html=True)

    # ── ADMIN TAB ─────────────────────────────────────────────────────────────
    with tab_admin:
        st.markdown("**Knowledge Base Stats**")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f'<div class="kb-stat"><div class="kb-stat-value">{kb["total"]:,}</div><div class="kb-stat-label">Vectors</div></div>', unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="kb-stat"><div class="kb-stat-value">{len(kb["files"])}</div><div class="kb-stat-label">Files</div></div>', unsafe_allow_html=True)
        if kb["formats"]:
            st.caption("Formats: " + " · ".join(f"`{f}`" for f in kb["formats"]))

        st.divider()
        st.markdown("**Upload HR Documents**")
        uploaded = st.file_uploader(
            "PDF, CSV, Excel, Word, SQLite, JSON, TXT",
            type=["pdf","csv","xlsx","xls","docx","json","txt","md","db","sqlite"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )

        if uploaded:
            data_dir = Path("data")
            data_dir.mkdir(exist_ok=True)
            saved = []
            for f in uploaded:
                dest = data_dir / f.name
                dest.write_bytes(f.read())
                saved.append(f.name)
            st.success(f"Saved: {', '.join(saved)}")

        if st.button("🔄 Re-ingest Knowledge Base", type="primary", use_container_width=True):
            with st.spinner("Ingesting... this may take 1-2 minutes."):
                ok, output = run_ingest_inprocess()
            if ok:
                st.success("Knowledge base updated!")
                with st.expander("Ingest log"):
                    st.code(output or "(no output captured)")
                # Clear caches
                get_kb_stats.clear()
                get_sample_questions.clear()
                st.cache_resource.clear()
                st.session_state.sample_questions = None
                st.rerun()
            else:
                st.error("Ingest failed — see details below.")
                st.code(output)

        st.divider()

        # Live DB config
        st.markdown("**Live Database**")
        cur_db = os.getenv("LIVE_DB_URL","")
        if cur_db:
            host = cur_db.split("@")[-1] if "@" in cur_db else cur_db
            st.markdown(f'<span class="status-pill status-online">● {host}</span>', unsafe_allow_html=True)
            if kb["tables"]:
                st.caption("Tables indexed: " + ", ".join(f"`{t}`" for t in kb["tables"]))
        else:
            st.markdown('<span class="status-pill status-info">○ Not configured</span>', unsafe_allow_html=True)
            with st.expander("Setup guide"):
                st.code("""# .env
LIVE_DB_URL=postgresql://user:pass@host:5432/hrms_db
# or MySQL:
LIVE_DB_URL=mysql+pymysql://user:pass@host/hrms_db

# Tables to index (blank = all tables)
LIVE_DB_TABLES=employees,leave_records,payroll_master
""")

        st.divider()
        if st.button("🔁 Regenerate Quick Questions", use_container_width=True):
            with st.spinner("Generating from knowledge base..."):
                get_sample_questions.clear()
                st.session_state.sample_questions = generate_sample_questions(force=True)
            st.success("Done!")
            st.rerun()


# ── Main chat ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hr-header">
    <div>
        <div class="hr-header-title">🏢 HR Assistant</div>
        <div class="hr-header-sub">Your company's official HR knowledge portal</div>
    </div>
    <div class="hr-header-badge">EMPLOYEE SELF-SERVICE</div>
</div>
""", unsafe_allow_html=True)

# DB query hint (shown only when a live DB or SQLite is indexed)
kb_now = get_kb_stats()
if kb_now["tables"] or bool(os.getenv("LIVE_DB_URL","")):
    st.markdown(f"""
    <div class="db-hint">
        🗄️ <strong>Database queries supported.</strong>
        Ask about data from tables:
        <strong>{', '.join(kb_now['tables'][:5]) or 'your connected DB'}</strong><br>
        Examples: <em>"What leave types are in the leave_policy table?"</em> ·
        <em>"Show me salary components from payroll_master"</em> ·
        <em>"Which employees are in the employees table?"</em>
    </div>
    """, unsafe_allow_html=True)

# Welcome screen
if not st.session_state.messages:
    st.markdown("""
    <div class="welcome-card">
        <div style="font-size:1.1rem;font-weight:700;color:#1e3a5f;margin-bottom:8px;">
            👋 Welcome! How can I help you today?
        </div>
        <div style="font-size:0.85rem;color:#374151;line-height:1.6;">
            I answer from your company's complete HR knowledge base — policy PDFs,
            spreadsheets, database records, and resolved HR cases. Every answer
            shows exactly which file, page, or table the information came from.
        </div>
        <div style="margin-top:10px;">
            <span class="topic-chip">🗓️ Leave</span>
            <span class="topic-chip">💰 Payroll & Tax</span>
            <span class="topic-chip">🏥 Benefits</span>
            <span class="topic-chip">📋 Policies</span>
            <span class="topic-chip">🗄️ DB Queries</span>
            <span class="topic-chip">🚪 Exit</span>
            <span class="topic-chip">🛡️ POSH</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

# Render existing messages
for msg in st.session_state.messages:
    avatar = "🧑‍💼" if msg["role"] == "user" else "🏢"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])
        if msg.get("sources"):
            render_sources(msg["sources"])

# Input
question = st.chat_input("Ask your HR question here…")
if st.session_state.pending_q:
    question = st.session_state.pending_q
    st.session_state.pending_q = None

if question:
    st.session_state.messages.append({"role":"user","content":question,"sources":[]})
    with st.chat_message("user", avatar="🧑‍💼"):
        st.markdown(question)

    with st.chat_message("assistant", avatar="🏢"):
        stream_fn    = get_stream_fn()
        placeholder  = st.empty()
        full_text    = ""
        final_sources= []

        for chunk in stream_fn(question):
            if isinstance(chunk, list):
                # Last yielded item is the sources list
                final_sources = chunk
            else:
                full_text += chunk
                placeholder.markdown(full_text + "▌")

        placeholder.markdown(full_text)
        # render_sources(final_sources)

    st.session_state.messages.append({
        "role":    "assistant",
        "content": full_text,
        "sources": final_sources,
    })
