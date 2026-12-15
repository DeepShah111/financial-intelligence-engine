"""
Gradio Interactive Demo — Financial Intelligence Engine.
Built for Gradio 4.44.1. Deploys on Render (Jina embeddings, Groq LLM).
"""

from __future__ import annotations

import os
import sqlite3
import sys
import html as _html
import threading
from pathlib import Path
from typing import Optional

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import gradio as gr
from dotenv import load_dotenv

load_dotenv()

from src.config import setup_environment, get_logger, VECTOR_DB_DIR
from src.data_ingestion import load_and_chunk_pdfs
from src.retrieval_engine import HybridRetrievalEngine
from src.generation_agent import FinancialGenerationAgent
from src.evaluation import RAGEvaluator
from src.conversation import ConversationMemory
from langchain_core.documents import Document

logger = get_logger("gradio_app")


# ── Example Questions ─────────────────────────────────────────────────────────
EXAMPLE_QUESTIONS: list[str] = [
    "What were Google's total R&D expenses in FY2025?",
    "Compare Meta and Microsoft's net income for their most recent fiscal year.",
    "What AI infrastructure investments did Google announce in their 10-K?",
    "How did Meta's Reality Labs perform — what was its operating loss?",
    "Compare the capital expenditures of all three companies.",
    "What regulatory and AI-related risks did Microsoft highlight in their filing?",
]


# ── Global State (module-level) ───────────────────────────────────────────────
# The agent and evaluator hold no per-user data, so one shared copy is safe.
# Conversation memory is NOT here any more: it lives in a per-session gr.State,
# so each visitor gets their own history (see chat() and the UI wiring below).
_agent:       Optional[FinancialGenerationAgent] = None
_evaluator:   Optional[RAGEvaluator]             = None
_initialized: bool                               = False

# Start-up status, shown in the "Pipeline Status" box and polled by the page.
# States: starting -> loading -> (building) -> ready, or failed.
_init_lock: threading.Lock = threading.Lock()   # only one initialisation at a time
_init_state: str = "starting"
_init_message: str = ("Starting up: loading the search index. "
                      "This page updates by itself, no need to click anything.")
_WAITING_STATES = ("starting", "loading", "building")


def _set_status(state: str, message: str) -> None:
    global _init_state, _init_message
    _init_state, _init_message = state, message


def get_status() -> str:
    """Current start-up status text (used by the status box on page load)."""
    return _init_message


# ── Pipeline Initialisation ───────────────────────────────────────────────────
_LFS_POINTER_START = b"version https://git-lfs.github.com/spec"


def _shipped_index_problem() -> Optional[str]:
    """Look at the saved index files BEFORE ChromaDB opens them.

    Returns None when there is nothing to complain about, or a short reason
    when a file is clearly unusable (for example a Git-LFS pointer text file
    instead of the real data, or a file that is not a SQLite database).
    Opening a broken file with ChromaDB leaves a half-built client in memory,
    so we check first with plain Python and rebuild cleanly if needed."""
    root = VECTOR_DB_DIR
    if not os.path.isdir(root):
        return None
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            path = os.path.join(dirpath, name)
            try:
                size = os.path.getsize(path)
                with open(path, "rb") as fh:
                    head = fh.read(64)
            except OSError as exc:
                return f"cannot read {name}: {exc}"
            if head.startswith(_LFS_POINTER_START):
                return f"{name} is a Git-LFS pointer, not the real file (size {size} bytes)"
            if name == "chroma.sqlite3":
                if not head.startswith(b"SQLite format 3\x00"):
                    return (f"chroma.sqlite3 is not a SQLite database "
                            f"(size {size} bytes, starts with {head[:24]!r})")
                try:
                    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
                    try:
                        con.execute("SELECT count(*) FROM sqlite_master").fetchone()
                    finally:
                        con.close()
                except sqlite3.Error as exc:
                    return f"chroma.sqlite3 cannot be read as SQLite ({exc})"
    return None


def _lfs_pointer_files() -> list[str]:
    """Index files that are Git-LFS pointer stubs instead of the real data,
    as paths relative to the project folder (forward slashes).

    Why this happens: on a Hugging Face Space, big files (and *.bin, *.pkl,
    *.pickle) are stored with Git-LFS / Xet, and inside the running container
    they can appear as tiny pointer text files until they are downloaded."""
    found: list[str] = []
    root = os.path.abspath(VECTOR_DB_DIR)
    if not os.path.isdir(root):
        return found
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            path = os.path.join(dirpath, name)
            try:
                with open(path, "rb") as fh:
                    head = fh.read(64)
            except OSError:
                continue
            if head.startswith(_LFS_POINTER_START):
                found.append(os.path.relpath(path, str(_ROOT)).replace(os.sep, "/"))
    return found


def _fetch_real_files(rel_paths: list[str]) -> bool:
    """Download the real copies of pointer files from this Space's own repo.

    Returns True when every file was fetched. Takes a few seconds, far faster
    than rebuilding the index from the PDFs."""
    space_id = os.getenv("SPACE_ID")
    if not space_id:
        return False
    try:
        from huggingface_hub import hf_hub_download
    except Exception as exc:
        logger.warning("[Gradio] huggingface_hub not available (%s).", exc)
        return False
    for rel in rel_paths:
        try:
            hf_hub_download(repo_id=space_id, repo_type="space", filename=rel,
                            local_dir=str(_ROOT), force_download=True)
        except Exception as exc:
            logger.warning("[Gradio] Could not download %s from the Space repo: %s",
                           rel, exc)
            return False
    logger.info("[Gradio] Downloaded %d real index file(s) from the Space repo.",
                len(rel_paths))
    return True


def _forget_chroma_clients() -> None:
    """Make ChromaDB forget any client it cached for the index folder, so a
    rebuild starts from a clean slate (a failed open can poison that cache)."""
    for modpath in ("chromadb.api.shared_system_client", "chromadb.api.client"):
        try:
            module = __import__(modpath, fromlist=["SharedSystemClient"])
            module.SharedSystemClient.clear_system_cache()
            return
        except Exception:
            continue


def _cold_build(engine: HybridRetrievalEngine):
    """Build both indexes from the PDFs (slow: about 15 minutes on the free tier)."""
    _set_status("building",
                "Building the search index from the PDFs. This takes roughly 7-15 minutes "
                "after a restart. This page updates by itself; you can come back soon.")
    logger.info("[Gradio] Cold start: building indexes from PDFs...")
    chunks = load_and_chunk_pdfs()
    return engine.build_indexes(document_chunks=chunks)


def initialize_pipeline() -> str:
    global _agent, _evaluator, _initialized

    # The lock stops the automatic start-up run and a click on the button from
    # building the index twice at the same time.
    with _init_lock:
        if _initialized:
            return "Pipeline already initialized and ready."

        api_key: Optional[str] = os.getenv("GROQ_API_KEY")
        if not api_key:
            msg = ("GROQ_API_KEY not found. Add it as an environment variable "
                   "(Render / Hugging Face secret) or in a .env file (local).")
            _set_status("failed", msg)
            return msg

        try:
            _set_status("loading", "Loading the search index...")
            setup_environment()
            engine = HybridRetrievalEngine()
            if os.getenv("SPACE_ID"):
                pointers = _lfs_pointer_files()
                if pointers:
                    _set_status("loading", "Downloading the saved search index...")
                    logger.info("[Gradio] %d index file(s) are Git-LFS pointers; "
                                "downloading the real files.", len(pointers))
                    _fetch_real_files(pointers)
                problem = _shipped_index_problem()
                if problem:
                    logger.warning("[Gradio] Shipped index is unusable: %s. "
                                   "Rebuilding from the PDFs.", problem)
                    engine._clear_partial_index()
                    _forget_chroma_clients()
            try:
                retriever = engine.build_indexes()
                logger.info("[Gradio] Warm start: indexes loaded from disk.")
            except ValueError:
                retriever = _cold_build(engine)
            except Exception as exc:
                # An index that exists but cannot be read (for example a
                # ChromaDB version mismatch or a failed integrity check). On the
                # Hugging Face Space the disk is temporary, so rebuilding is safe.
                # On a local machine we keep the old behaviour (report the error)
                # so a good local index is never deleted by accident.
                if not os.getenv("SPACE_ID"):
                    raise
                logger.warning("[Gradio] Shipped index could not be loaded (%s). "
                               "Rebuilding from the PDFs.", exc)
                _forget_chroma_clients()
                engine._clear_partial_index()
                retriever = _cold_build(engine)

            _agent     = FinancialGenerationAgent(retriever=retriever, api_key=api_key)
            _evaluator = RAGEvaluator(api_key=api_key)
            _initialized = True
            msg = "Pipeline initialized and ready. Ask your first question below."
            _set_status("ready", msg)
            return msg

        except FileNotFoundError as exc:
            msg = f"PDF files not found: {exc}. Place 10-K PDFs in data/raw_pdfs/."
            _set_status("failed", msg)
            return msg
        except Exception as exc:
            logger.error("[Gradio] Initialization error: %s", exc)
            msg = f"Initialization failed: {exc}"
            _set_status("failed", msg)
            return msg


# ── Display Formatters ────────────────────────────────────────────────────────
def _format_sources(docs: list[Document]) -> str:
    if not docs:
        return "*No source chunks were retrieved for this query.*"
    parts: list[str] = []
    for i, doc in enumerate(docs, 1):
        company  = doc.metadata.get("company", "Unknown")
        page     = doc.metadata.get("page", "N/A")
        # PyPDFLoader counts pages from 0, but a PDF viewer shows page 1 first.
        # Add 1 so the number shown here matches the real page in the filing.
        if isinstance(page, int):
            page = page + 1
        src_file = doc.metadata.get("source_file", "")
        content  = doc.page_content[:600].strip()
        ellipsis = "…" if len(doc.page_content) > 600 else ""
        parts.append(
            f"### Source {i} — {company} 10-K &nbsp;·&nbsp; Page {page}\n"
            f"*`{src_file}`*\n\n{content}{ellipsis}"
        )
    return "\n\n---\n\n".join(parts)


def _format_scores(scores: dict) -> str:
    if not scores:
        return "*Evaluation scores will appear here when enabled.*"

    def _emoji(val: float) -> str:
        return "🟢" if val >= 0.85 else "🟡" if val >= 0.70 else "🔴"

    def _bar(val: float) -> str:
        filled = round(val * 10)
        return "█" * filled + "░" * (10 - filled)

    lines: list[str] = [
        "### Real-Time Evaluation Scores",
        "*Judge model: a different family from the generator (anti-circular-bias)*\n",
    ]
    for metric, val in scores.items():
        if isinstance(val, float):
            lines.append(f"**{metric.capitalize()}** &nbsp; {_emoji(val)} &nbsp; "
                         f"`{val:.3f}` &nbsp; `[{_bar(val)}]`")
        else:
            lines.append(f"**{metric.capitalize()}**: `{val}`")
    lines.append("\n---\n*Thresholds — 🟢 ≥ 0.85 · 🟡 ≥ 0.70 · 🔴 < 0.70*")
    return "\n\n".join(lines)


def _format_reasoning(sub_queries: list[str], docs: list[Document]) -> str:
    if not sub_queries:
        return "*Enable 'Query Decomposition' to see the reasoning chain here.*"
    companies: dict[str, int] = {}
    for doc in docs:
        company = doc.metadata.get("company", "Unknown")
        companies[company] = companies.get(company, 0) + 1
    company_breakdown = "  ·  ".join(
        f"**{co}** {cnt} chunk{'s' if cnt > 1 else ''}"
        for co, cnt in sorted(companies.items())
    )
    lines: list[str] = [
        "### Query Decomposition Reasoning Chain",
        f"Original query split into **{len(sub_queries)} sub-queries**, "
        f"each retrieved independently, then merged and synthesised.\n",
    ]
    for i, sq in enumerate(sub_queries, 1):
        lines.append(f"**Sub-query {i}:** {sq}")
    lines.append(f"\n**Merged retrieval:** {len(docs)} unique chunks  \n"
                 f"**By company:** {company_breakdown}")
    return "\n\n".join(lines)


# ── Main Chat Handler (tuple history format for Gradio 4.x) ───────────────────
def chat(user_message, history, use_decomposition, run_evaluation, memory):
    history = history or []
    # Per-session memory: gr.State starts as None for a new visitor.
    if memory is None:
        memory = ConversationMemory(max_turns=3)

    if not user_message.strip():
        return history, "", "", "", memory

    if not _initialized:
        if _init_state in _WAITING_STATES:
            warning = (f"The pipeline is still starting up. {_init_message} "
                       "Please send your question again in a moment.")
        else:
            warning = ("The pipeline could not start. Please reload the page to try again.")
        return history + [[user_message, warning]], "", "", "", memory

    retrieval_query = memory.reformulate_query(user_message)
    sources_md = scores_md = reasoning_md = ""

    try:
        if use_decomposition:
            final_answer, docs, sub_queries = _agent.generate_answer_decomposed(retrieval_query)
            reasoning_md = _format_reasoning(sub_queries, docs)
        else:
            final_answer, docs = _agent.generate_answer(retrieval_query)

        sources_md = _format_sources(docs)

        if run_evaluation and _evaluator is not None:
            scores = _evaluator.evaluate(question=retrieval_query,
                                         answer=final_answer, context_docs=docs)
            scores_md = _format_scores(scores)

        memory.add_turn(user_message, final_answer)
        return history + [[user_message, final_answer]], sources_md, scores_md, reasoning_md, memory

    except Exception as exc:
        logger.error("[Gradio] Generation error: %s", exc)
        error_msg = (f"An error occurred during generation: `{exc}`. "
                     "This may be a rate-limit or network issue; the pipeline retries "
                     "automatically. If it persists, wait 30s and try again.")
        return history + [[user_message, error_msg]], "", "", "", memory


def clear_conversation(memory):
    if memory is not None:
        memory.clear()
    return [], "", "", "", memory


# ── Status display (the pill in the page header) ──────────────────────────────
def _status_html() -> str:
    """Small HTML badge + one line of detail, built from the live start-up state."""
    if _init_state == "ready":
        css, label = "ready", "Ready"
    elif _init_state == "failed":
        css, label = "failed", "Needs attention"
    elif _init_state == "building":
        css, label = "loading", "Building index"
    else:
        css, label = "loading", "Starting up"
    detail = _html.escape(_init_message)
    return (f'<div class="status-wrap"><span class="status-pill {css}">'
            f'<span class="dot"></span>{label}</span>'
            f'<div class="status-detail">{detail}</div></div>')


def get_status_html() -> str:
    return _status_html()


def page_open() -> str:
    """Runs when a visitor opens the page. If start-up failed earlier (for
    example a network hiccup), try once more, so no button is needed."""
    if _init_state == "failed" and not _initialized and not _init_lock.locked():
        _set_status("loading", "Retrying start-up...")
        threading.Thread(target=initialize_pipeline, name="pipeline-retry",
                         daemon=True).start()
    return _status_html()


# ── Gradio UI ─────────────────────────────────────────────────────────────────
_CUSTOM_CSS = """
:root { color-scheme: light; }
.gradio-container { max-width: 1240px !important; margin: 0 auto !important; }

/* Header band */
.hero { background: linear-gradient(135deg, #eef2ff 0%, #e6f3ff 55%, #f0fbff 100%);
        border: 1px solid #dbe4f5; border-radius: 20px; padding: 14px 22px;
        align-items: center !important; box-shadow: 0 6px 24px rgba(79,70,229,.06); }
.hero-text .eyebrow { font-size: .72rem; letter-spacing: .14em; font-weight: 700;
                      color: #4f46e5; margin-bottom: 4px; }
.hero-text h1 { font-size: 1.85rem; line-height: 1.15; margin: 0 0 6px 0; color: #111827; }
.hero-text p { margin: 0 0 10px 0; color: #4b5563; font-size: .93rem; line-height: 1.5; }
.hero-text .chips span { display: inline-block; margin: 0 6px 6px 0; padding: 3px 11px;
                         font-size: .74rem; font-weight: 600; color: #3730a3;
                         background: #ffffffcc; border: 1px solid #c7d2fe; border-radius: 999px; }

/* Live status pill */
.status-box { background: transparent !important; border: none !important; box-shadow: none !important; }
.status-wrap { text-align: right; }
.status-pill { display: inline-flex; align-items: center; gap: 8px; padding: 6px 14px;
               border-radius: 999px; font-weight: 700; font-size: .85rem; }
.status-pill .dot { width: 9px; height: 9px; border-radius: 50%; background: currentColor; }
.status-pill.ready   { background: #e7f8ee; color: #12794a; }
.status-pill.loading { background: #fff3d6; color: #8a5a00; }
.status-pill.loading .dot { animation: pulse 1.2s ease-in-out infinite; }
.status-pill.failed  { background: #fde8e8; color: #a12626; }
.status-detail { margin-top: 8px; font-size: .78rem; color: #6b7280; line-height: 1.4; }
@keyframes pulse { 0%,100% { opacity: 1; transform: scale(1); } 50% { opacity: .35; transform: scale(.8); } }

/* Cards */
.card { background: #ffffff !important; border: 1px solid #e3e8f0 !important;
        border-radius: 18px !important; padding: 14px !important;
        box-shadow: 0 1px 2px rgba(16,24,40,.04), 0 8px 24px rgba(16,24,40,.05) !important; }

/* Panels and buttons */
.source-panel .prose { font-size: 0.84em; line-height: 1.55; }
.score-panel  .prose { font-size: 0.88em; }
.example-btn { font-size: 0.80em !important; padding: 4px 8px !important;
               border-radius: 999px !important; background: #f5f7ff !important;
               border: 1px solid #d8def5 !important; color: #3730a3 !important; }
.example-btn:hover { background: #eaeeff !important; }
.app-footer { font-size: 0.78em; color: #6b7280; text-align: center; margin-top: 1rem; line-height: 1.6; }
"""

# Keep the page in light mode even when the browser or Hugging Face asks for dark.
_FORCE_LIGHT_JS = """
() => {
  const light = () => {
    document.body.classList.remove('dark');
    document.documentElement.classList.remove('dark');
  };
  light();
  new MutationObserver(light).observe(document.body,
      { attributes: true, attributeFilter: ['class'] });
}
"""

_HERO_HTML = """
<div class="hero-text">
  <div class="eyebrow">AGENTIC RAG &middot; SEC 10-K ANALYSIS</div>
  <h1>Financial Intelligence Engine</h1>
  <p>Ask any question about the Google, Meta and Microsoft 10-K filings. The engine
  retrieves context via <b>Hybrid Dense + BM25</b> retrieval fused with <b>Custom RRF</b>,
  generates a cited answer through a <b>Chain-of-Thought &rarr; Compliance Auditor</b>
  pipeline, and optionally scores the response with an independent
  <b>LLM-as-a-Judge</b> in real time.</p>
  <div class="chips"><span>Hybrid retrieval</span><span>Compliance auditor</span>
  <span>Independent judge</span><span>Cited sources</span></div>
</div>
"""


def _build_theme():
    """Soft light theme. Styling only: if any option is unavailable in this
    Gradio build we fall back to a simpler theme instead of failing."""
    try:
        theme = gr.themes.Soft(
            primary_hue="indigo", secondary_hue="blue", neutral_hue="slate",
            radius_size=gr.themes.sizes.radius_lg,
            font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
        )
    except Exception as exc:
        logger.warning("[Gradio] Custom theme unavailable (%s); using the default.", exc)
        return None
    try:
        theme = theme.set(
            body_background_fill="#f4f6fb", body_background_fill_dark="#f4f6fb",
            block_background_fill="#ffffff", block_background_fill_dark="#ffffff",
            block_border_color="#e3e8f0", block_border_color_dark="#e3e8f0",
            body_text_color="#1f2937", body_text_color_dark="#1f2937",
        )
    except Exception as exc:
        logger.warning("[Gradio] Theme colour overrides skipped (%s).", exc)
    return theme


with gr.Blocks(title="Financial Intelligence Engine", css=_CUSTOM_CSS,
               theme=_build_theme(), js=_FORCE_LIGHT_JS) as demo:

    # Header: title and description on the left, live status on the right.
    with gr.Row(elem_classes=["hero"]):
        with gr.Column(scale=5, min_width=320):
            gr.HTML(_HERO_HTML)
        with gr.Column(scale=2, min_width=240):
            status_html = gr.HTML(value=_status_html(), elem_classes=["status-box"])

    # Per-visitor conversation memory (None until the visitor's first message).
    memory_state = gr.State(None)

    with gr.Row(equal_height=False):
        with gr.Column(scale=3, min_width=400, elem_classes=["card"]):
            chatbot = gr.Chatbot(label="Conversation", height=480)

            with gr.Row():
                msg_input = gr.Textbox(
                    placeholder="Ask a question about the 10-K filings…",
                    label="Your Question", lines=2, scale=5, show_label=False,
                )
                submit_btn = gr.Button("Send", variant="primary", scale=1, min_width=80)

            with gr.Row():
                use_decomp = gr.Checkbox(
                    label="Query Decomposition (recommended for multi-company / multi-metric questions)",
                    value=False,
                )
            with gr.Row():
                run_eval = gr.Checkbox(
                    label="Real-Time Evaluation Scores (adds a few seconds per query)",
                    value=True,
                )

            gr.Markdown("**Example questions — click to load:**")
            with gr.Row():
                for q in EXAMPLE_QUESTIONS[:3]:
                    gr.Button(q, size="sm", elem_classes=["example-btn"]).click(
                        fn=lambda x=q: x, outputs=msg_input,
                    )
            with gr.Row():
                for q in EXAMPLE_QUESTIONS[3:]:
                    gr.Button(q, size="sm", elem_classes=["example-btn"]).click(
                        fn=lambda x=q: x, outputs=msg_input,
                    )

            clear_btn = gr.Button("Clear Conversation", variant="secondary", size="sm")

        with gr.Column(scale=2, min_width=320, elem_classes=["card"]):
            with gr.Tabs():
                with gr.Tab("Retrieved Sources"):
                    sources_display = gr.Markdown(
                        "*Sources will appear here after your first query.*",
                        elem_classes=["source-panel"])
                with gr.Tab("Evaluation Scores"):
                    scores_display = gr.Markdown(
                        "*Enable 'Real-Time Evaluation Scores' and submit a query.*",
                        elem_classes=["score-panel"])
                with gr.Tab("Reasoning Chain"):
                    reasoning_display = gr.Markdown(
                        "*Enable 'Query Decomposition' to see the sub-query reasoning chain.*")
                with gr.Tab("How It Works"):
                    gr.Markdown("""
**Retrieval** — your query goes to ChromaDB (dense) and BM25 (sparse) simultaneously,
fused via Custom Reciprocal Rank Fusion. A company-balance filter caps any single
company at 3 chunks to prevent corpus bias.

**Generation** — Stage 1 (Chain-of-Thought) extracts facts and writes a cited analysis;
Stage 2 (Compliance Auditor) removes any claim not grounded in the retrieved context.

**Query Decomposition** *(optional)* — complex questions are split into focused
sub-queries, each retrieved independently, then merged (deduplicated by SHA-256 chunk id)
and synthesised.

**Evaluation** *(optional)* — an independent LLM-as-a-Judge scores Faithfulness and
Relevance in real time.

**Conversation Memory** — the last 3 turns are stored; follow-up questions are
automatically enriched with prior context before retrieval.
                    """)

    gr.Markdown("""
---
<div class="app-footer">
Hybrid Dense (ChromaDB) + BM25 → Custom RRF → Chain-of-Thought → independent Judge.
Corpus: Google, Meta, Microsoft 10-K filings — 1,617 annotated chunks.
<br>
Data note: Microsoft's filing covers the fiscal year ended June 30, 2024 (one year earlier
than the others), so comparisons across companies may span different periods.
</div>
    """)

    # ── Event Wiring ──────────────────────────────────────────────────────────
    # Show the live start-up status when a visitor opens the page (retrying once
    # if start-up failed earlier), and keep it fresh while the pipeline loads.
    # (If this Gradio build does not accept `every`, the page-load refresh remains.)
    demo.load(fn=page_open, inputs=None, outputs=status_html)
    try:
        demo.load(fn=get_status_html, inputs=None, outputs=status_html, every=5)
    except TypeError:
        pass

    _inputs  = [msg_input, chatbot, use_decomp, run_eval, memory_state]
    _outputs = [chatbot, sources_display, scores_display, reasoning_display, memory_state]

    submit_btn.click(fn=chat, inputs=_inputs, outputs=_outputs).then(
        fn=lambda: "", outputs=msg_input)
    msg_input.submit(fn=chat, inputs=_inputs, outputs=_outputs).then(
        fn=lambda: "", outputs=msg_input)
    clear_btn.click(fn=clear_conversation,
                    inputs=[memory_state],
                    outputs=[chatbot, sources_display, scores_display, reasoning_display, memory_state])


def _start_background_init() -> None:
    """Initialise the pipeline at start-up so visitors never have to click.

    Set the environment variable AUTO_INIT=0 to turn this off."""
    if os.getenv("AUTO_INIT", "1") == "0":
        return
    threading.Thread(target=initialize_pipeline, name="pipeline-init",
                     daemon=True).start()


_start_background_init()


if __name__ == "__main__":
    demo.queue()
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))