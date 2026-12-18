"""AI Assistant screen: clean grounded streaming Q&A with exact page citations and supporting excerpts."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional
import streamlit as st

from frontend.api_client import BackendAPIError, BackendConnectionError, DocuPilotClient
from frontend.styles import escape, render_html, render_page_header


def _init_assistant_state(indexed_docs: List[Dict]) -> None:
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None

    valid_ids = {d["document_id"] for d in indexed_docs}
    existing_scope = st.session_state.get("assistant_scope_ids")
    if existing_scope:
        st.session_state["assistant_scope_ids"] = [i for i in existing_scope if i in valid_ids]


def _render_message_citations(msg: Dict) -> None:
    citations = msg.get("citations") or []
    grounded = msg.get("grounded_evidence_found", True)

    if not grounded:
        st.caption("No supporting evidence was found in the selected documents.")
        return

    if not citations:
        return

    pills_html = "".join(
        f'<span class="dp-badge dp-badge-info" style="margin:0.15rem 0.35rem 0.15rem 0;">'
        f'{escape(c["filename"])} &bull; Page {c["page_number"]}</span>'
        for c in citations[:6]
    )
    render_html(f'<div style="margin-top:0.35rem;margin-bottom:0.35rem;">{pills_html}</div>')

    with st.expander(f"Supporting Text Excerpts ({len(citations)})", expanded=False):
        for idx, c in enumerate(citations, start=1):
            score_pct = int(round(float(c.get("score", 0.0)) * 100))
            render_html(
                f"""
                <div class="dp-excerpt-box">
                    <div style="font-weight:600;color:#1d4ed8;margin-bottom:0.2rem;">
                        [{idx}] {escape(c.get('filename'))} — Page {c.get('page_number')}
                        <span style="font-weight:400;color:#64748b;">({score_pct}% relevance)</span>
                    </div>
                    <div>{escape(c.get('excerpt'))}</div>
                </div>
                """
            )


def render_ai_assistant_page(client: DocuPilotClient, navigate_to: Callable[[str], None]) -> None:
    """Render the DocuPilot AI Assistant chat interface."""
    render_page_header("AI Assistant")

    try:
        docs_payload = client.list_documents()
    except BackendConnectionError as exc:
        st.error(str(exc))
        return
    except BackendAPIError as exc:
        st.error(f"Could not load documents: {exc.detail}")
        return

    indexed_docs = [d for d in docs_payload.get("documents", []) if d.get("status") == "indexed"]
    if not indexed_docs:
        render_html(
            """
            <div class="dp-empty-state">
                <div class="dp-empty-title">No indexed documents available</div>
                <div class="dp-empty-text">Upload at least one PDF document before asking questions.</div>
            </div>
            """
        )
        st.button(
            "Go to Documents",
            type="primary",
            on_click=navigate_to,
            args=("Documents",),
        )
        return

    _init_assistant_state(indexed_docs)

    doc_map = {f"{d['filename']} ({d['page_count']}p)": d["document_id"] for d in indexed_docs}
    id_to_label = {v: k for k, v in doc_map.items()}
    default_labels = [
        id_to_label[did]
        for did in (st.session_state.get("assistant_scope_ids") or [])
        if did in id_to_label
    ]

    # Top Workspace Controls
    c_scope, c_new = st.columns([3.6, 1.1])
    with c_scope:
        selected_labels = st.multiselect(
            "Document Scope",
            options=list(doc_map.keys()),
            default=default_labels,
            placeholder="All indexed documents",
            label_visibility="collapsed",
        )
        selected_doc_ids: Optional[List[str]] = (
            [doc_map[lbl] for lbl in selected_labels] if selected_labels else None
        )
        st.session_state["assistant_scope_ids"] = selected_doc_ids or []

    with c_new:
        if st.button("+ New Conversation", type="primary", use_container_width=True):
            st.session_state.chat_messages = []
            st.session_state.pending_prompt = None
            st.rerun()

    chat_container = st.container(height=540, border=True)
    with chat_container:
        if not st.session_state.chat_messages:
            starters = [
                ("Summarize", "Summarize the key points of this document."),
                ("Key Dates", "What are the important dates and deadlines?"),
                ("Payment Terms", "What are the payment terms or amounts?"),
                ("Termination", "Where does the document mention termination?"),
            ]
            s_cols = st.columns(4)
            for i, (btn_label, full_prompt) in enumerate(starters):
                if s_cols[i].button(btn_label, key=f"starter_{i}", use_container_width=True):
                    st.session_state.pending_prompt = full_prompt

        for msg in st.session_state.chat_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant":
                    _render_message_citations(msg)

    user_input = st.chat_input("Ask a question about your documents...")
    active_prompt = user_input or st.session_state.pop("pending_prompt", None)

    if active_prompt:
        clean_prompt = active_prompt.strip()
        if not clean_prompt:
            return

        history_payload = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.chat_messages[-10:]
        ]

        st.session_state.chat_messages.append({"role": "user", "content": clean_prompt})
        with chat_container:
            with st.chat_message("user"):
                st.markdown(clean_prompt)

            with st.chat_message("assistant"):
                stream_meta: Dict = {
                    "answer": "",
                    "citations": [],
                    "grounded_evidence_found": True,
                    "error": None,
                    "fallback_needed": False,
                }

                def _stream_deltas():
                    try:
                        for event in client.stream_chat(
                            question=clean_prompt,
                            history=history_payload,
                            document_ids=selected_doc_ids,
                        ):
                            etype = event.get("type")
                            if etype == "chunk":
                                delta = event.get("delta", "")
                                if delta:
                                    yield delta
                            elif etype == "done":
                                stream_meta["answer"] = event.get("answer", "")
                                stream_meta["citations"] = event.get("citations", [])
                                stream_meta["grounded_evidence_found"] = event.get(
                                    "grounded_evidence_found", True
                                )
                            elif etype == "error":
                                stream_meta["error"] = event.get("detail", "Unknown streaming error.")
                    except BackendAPIError as exc:
                        if exc.status_code == 404:
                            stream_meta["fallback_needed"] = True
                        else:
                            stream_meta["error"] = exc.detail
                    except BackendConnectionError as exc:
                        stream_meta["error"] = str(exc)

                with st.spinner("Analyzing documents..."):
                    written_text = st.write_stream(_stream_deltas())

                if stream_meta["fallback_needed"]:
                    try:
                        fallback_reply = client.chat(
                            question=clean_prompt,
                            history=history_payload,
                            document_ids=selected_doc_ids,
                        )
                        stream_meta["answer"] = fallback_reply.get("answer", "")
                        stream_meta["citations"] = fallback_reply.get("citations", [])
                        stream_meta["grounded_evidence_found"] = fallback_reply.get(
                            "grounded_evidence_found", True
                        )
                        st.markdown(stream_meta["answer"])
                    except (BackendConnectionError, BackendAPIError) as exc:
                        st.error(str(exc))
                        return
                elif stream_meta["error"]:
                    st.error(stream_meta["error"])
                    return

                final_answer = stream_meta["answer"] or (
                    written_text if isinstance(written_text, str) else "".join(written_text or [])
                )
                assistant_record = {
                    "role": "assistant",
                    "content": final_answer,
                    "citations": stream_meta["citations"],
                    "grounded_evidence_found": stream_meta["grounded_evidence_found"],
                }
                st.session_state.chat_messages.append(assistant_record)
                _render_message_citations(assistant_record)
