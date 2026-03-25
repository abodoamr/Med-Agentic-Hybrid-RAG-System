"""Professional Streamlit frontend for the Med-Agentic Hybrid RAG System."""

import os
import time

import requests
import streamlit as st

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Med-Agentic RAG | Hybrid Clinical Intelligence",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000/ask")
HEALTH_URL = API_URL.replace("/ask", "/health")

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
    /* ── Global ── */
    .block-container { padding-top: 2rem; max-width: 1100px; }

    /* ── Hero header ── */
    .hero {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 50%, #0f766e 100%);
        padding: 2.5rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        color: white;
        text-align: center;
    }
    .hero h1 { font-size: 2.2rem; margin-bottom: 0.3rem; font-weight: 700; }
    .hero p { font-size: 1.05rem; opacity: 0.85; margin: 0; }

    /* ── Pill badges ── */
    .badge-row { display: flex; gap: 0.5rem; justify-content: center; margin-top: 1rem; flex-wrap: wrap; }
    .badge {
        background: rgba(255,255,255,0.15);
        border: 1px solid rgba(255,255,255,0.25);
        padding: 0.3rem 0.9rem;
        border-radius: 999px;
        font-size: 0.8rem;
        color: white;
        backdrop-filter: blur(4px);
    }

    /* ── Tool indicator ── */
    .tool-chip {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 0.4rem;
        margin-bottom: 0.4rem;
    }
    .tool-sql { background: #dbeafe; color: #1e40af; border: 1px solid #93c5fd; }
    .tool-vector { background: #d1fae5; color: #065f46; border: 1px solid #6ee7b7; }
    .tool-hybrid { background: #fef3c7; color: #92400e; border: 1px solid #fcd34d; }

    /* ── Response card ── */
    .response-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.5rem 2rem;
        margin-top: 1rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
        line-height: 1.7;
        font-size: 1rem;
        color: #1e293b;
    }

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] { background: #f8fafc; }
    .sidebar-section {
        background: white;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 1rem;
    }
    .sidebar-section h4 { margin: 0 0 0.5rem 0; font-size: 0.9rem; color: #334155; }

    /* ── Example buttons ── */
    .stButton > button {
        border-radius: 8px;
        font-size: 0.85rem;
        padding: 0.5rem 1rem;
        transition: all 0.2s;
    }

    /* ── Metrics row ── */
    .metric-row { display: flex; gap: 1rem; margin-top: 0.75rem; }
    .metric-box {
        flex: 1;
        background: #f1f5f9;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        text-align: center;
    }
    .metric-box .label { font-size: 0.72rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.05em; }
    .metric-box .value { font-size: 1.3rem; font-weight: 700; color: #0f172a; }

    /* ── Status dot ── */
    .status-dot {
        display: inline-block;
        width: 8px; height: 8px;
        border-radius: 50%;
        margin-right: 6px;
        position: relative;
        top: -1px;
    }
    .status-online { background: #22c55e; }
    .status-offline { background: #ef4444; }

    /* ── Chat history ── */
    .chat-q {
        background: #eff6ff;
        border-left: 3px solid #3b82f6;
        padding: 0.75rem 1rem;
        border-radius: 0 8px 8px 0;
        margin-bottom: 0.5rem;
        font-size: 0.95rem;
        color: #1e3a5f;
    }
</style>
""",
    unsafe_allow_html=True,
)


# ── Helper: detect query type ────────────────────────────────────────────────
def classify_query(q: str) -> str:
    q_lower = q.lower()
    sql_keywords = ["how many", "patient", "appointment", "doctor", "billing", "treatment", "count", "list", "show me"]
    vector_keywords = ["eeg", "seizure", "research", "signal", "epilepsy", "auraalert", "frequency", "clinical study"]
    has_sql = any(k in q_lower for k in sql_keywords)
    has_vector = any(k in q_lower for k in vector_keywords)
    if has_sql and has_vector:
        return "hybrid"
    if has_vector:
        return "vector"
    return "sql"


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🧬 Med-Agentic RAG")
    st.caption("Enterprise Hybrid Retrieval System")
    st.divider()

    # System status
    st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
    st.markdown("<h4>System Status</h4>", unsafe_allow_html=True)
    try:
        health = requests.get(HEALTH_URL, timeout=3).json()
        st.markdown(
            '<span class="status-dot status-online"></span> **API Online** &nbsp;·&nbsp; v'
            + health.get("version", "?"),
            unsafe_allow_html=True,
        )
    except Exception:
        st.markdown(
            '<span class="status-dot status-offline"></span> **API Offline**',
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)

    # Architecture info
    st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
    st.markdown("<h4>Architecture</h4>", unsafe_allow_html=True)
    st.markdown(
        """
- **Agent:** LangGraph ReAct
- **LLM:** GPT-4o-mini via OpenRouter
- **Structured:** PostgreSQL + SQLToolkit
- **Unstructured:** Pinecone + Embeddings
- **Framework:** FastAPI + Streamlit
""",
    )
    st.markdown("</div>", unsafe_allow_html=True)

    # Example questions
    st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
    st.markdown("<h4>Try These Questions</h4>", unsafe_allow_html=True)

    examples = [
        ("How many patients are registered?", "sql"),
        ("List all doctors and their specialties", "sql"),
        ("What EEG features predict seizures?", "vector"),
        ("Explain the AuraAlert system", "vector"),
        ("Show patient appointments and explain EEG signal processing", "hybrid"),
    ]

    for q, qtype in examples:
        icon = {"sql": "🗃️", "vector": "📄", "hybrid": "🔀"}[qtype]
        if st.button(f"{icon} {q}", key=f"ex_{q[:20]}", use_container_width=True):
            st.session_state["prefill"] = q

    st.markdown("</div>", unsafe_allow_html=True)

    st.divider()
    st.caption("Built by **Abdulrahman** · MIT License")


# ── Hero ─────────────────────────────────────────────────────────────────────
st.markdown(
    """
<div class="hero">
    <h1>🧬 Med-Agentic Hybrid RAG</h1>
    <p>Enterprise Clinical Intelligence — SQL Patient Data + EEG Research Vector Search</p>
    <div class="badge-row">
        <span class="badge">LangGraph ReAct Agent</span>
        <span class="badge">PostgreSQL</span>
        <span class="badge">Pinecone Vector DB</span>
        <span class="badge">GPT-4o-mini</span>
        <span class="badge">FastAPI</span>
    </div>
</div>
""",
    unsafe_allow_html=True,
)

# ── Initialize session state ─────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


def submit_question():
    """Callback — copies the input value into pending_question before Streamlit clears it."""
    val = st.session_state.get("q_input", "").strip()
    if val:
        st.session_state.pending_question = val


# ── Input area ───────────────────────────────────────────────────────────────

prefill = st.session_state.pop("prefill", "")

col_input, col_btn = st.columns([5, 1])
with col_input:
    st.text_input(
        "Ask a clinical question",
        value=prefill,
        placeholder="e.g. How many patients have appointments this month?",
        label_visibility="collapsed",
        key="q_input",
        on_change=submit_question,
    )
with col_btn:
    if st.button("Send  →", type="primary", use_container_width=True):
        submit_question()

# ── Handle query ─────────────────────────────────────────────────────────────
if st.session_state.pending_question:
    question = st.session_state.pending_question
    st.session_state.pending_question = None
    qtype = classify_query(question)

    # Add to history
    st.session_state.messages.append({"role": "user", "content": question})

    with st.spinner("Agent is reasoning..."):
        start = time.time()
        try:
            resp = requests.post(API_URL, json={"question": question}, timeout=120)
            elapsed = time.time() - start

            if resp.status_code == 200:
                data = resp.json()
                answer = data.get("agent_response", "No response received.")
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "time": elapsed, "qtype": qtype}
                )
            else:
                st.error(f"API returned status {resp.status_code}: {resp.text}")

        except requests.exceptions.ConnectionError:
            st.error("Could not connect to the API. Make sure the FastAPI server is running.")
        except requests.exceptions.Timeout:
            st.error("Request timed out. The agent took too long to respond.")
        except Exception as e:
            st.error(f"Unexpected error: {e}")

# ── Render chat history ──────────────────────────────────────────────────────
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f'<div class="chat-q">💬 &nbsp; {msg["content"]}</div>', unsafe_allow_html=True)
    else:
        qtype = msg.get("qtype", "sql")
        elapsed = msg.get("time", 0)
        chip_class = {"sql": "tool-sql", "vector": "tool-vector", "hybrid": "tool-hybrid"}[qtype]
        chip_label = {"sql": "🗃️ SQL Database", "vector": "📄 Vector Search", "hybrid": "🔀 Hybrid"}[qtype]

        st.markdown(
            f'<span class="tool-chip {chip_class}">{chip_label}</span>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="response-card">{msg["content"]}</div>',
            unsafe_allow_html=True,
        )

        # Metrics row
        word_count = len(msg["content"].split())
        st.markdown(
            f"""
            <div class="metric-row">
                <div class="metric-box">
                    <div class="label">Response Time</div>
                    <div class="value">{elapsed:.1f}s</div>
                </div>
                <div class="metric-box">
                    <div class="label">Words</div>
                    <div class="value">{word_count}</div>
                </div>
                <div class="metric-box">
                    <div class="label">Routing</div>
                    <div class="value">{qtype.upper()}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<br>", unsafe_allow_html=True)

# ── Empty state ──────────────────────────────────────────────────────────────
if not st.session_state.messages:
    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            """
            <div style="text-align:center; padding:1.5rem; background:#f8fafc; border-radius:12px; border:1px solid #e2e8f0;">
                <div style="font-size:2rem;">🗃️</div>
                <div style="font-weight:600; margin:0.5rem 0; color:#1e3a5f;">SQL Queries</div>
                <div style="font-size:0.85rem; color:#64748b;">Patient records, appointments, billing, doctors — structured hospital data</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            """
            <div style="text-align:center; padding:1.5rem; background:#f8fafc; border-radius:12px; border:1px solid #e2e8f0;">
                <div style="font-size:2rem;">📄</div>
                <div style="font-weight:600; margin:0.5rem 0; color:#065f46;">Vector Search</div>
                <div style="font-size:0.85rem; color:#64748b;">EEG research papers, seizure prediction, clinical studies — via Pinecone</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            """
            <div style="text-align:center; padding:1.5rem; background:#f8fafc; border-radius:12px; border:1px solid #e2e8f0;">
                <div style="font-size:2rem;">🔀</div>
                <div style="font-weight:600; margin:0.5rem 0; color:#92400e;">Hybrid</div>
                <div style="font-size:0.85rem; color:#64748b;">Complex questions that need both data sources — the agent decides automatically</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
