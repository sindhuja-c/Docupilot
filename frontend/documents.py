"""Unified Documents page: multi-PDF upload, search, filtering, inspection, re-indexing, and actions."""

from __future__ import annotations

from typing import Callable, List, Tuple
import streamlit as st

from frontend.api_client import BackendAPIError, BackendConnectionError, DocuPilotClient
from frontend.styles import escape, render_html, render_page_header, status_badge_html


def _open_in_assistant(navigate_to: Callable[[str], None], doc_id: str) -> None:
    st.session_state["assistant_scope_ids"] = [doc_id]
    navigate_to("AI Assistant")


def _open_in_insights(navigate_to: Callable[[str], None], section: str, doc_id: str) -> None:
    st.session_state["insights_section"] = section
    st.session_state["insights_selected_doc_id"] = doc_id
    st.session_state["sum_doc_select"] = doc_id
    st.session_state["ext_doc_select"] = doc_id
    navigate_to("Search & Insights")


def _render_upload_section(client: DocuPilotClient) -> None:
    max_mb = 25
    try:
        cfg = client.get_settings()
        max_mb = int(cfg.get("max_upload_size_mb", 25))
    except (BackendConnectionError, BackendAPIError):
        pass

    with st.expander("Upload New PDF Documents", expanded=False):
        uploaded_files = st.file_uploader(
            f"Select PDF files (max {max_mb} MB each)",
            type=["pdf"],
            accept_multiple_files=True,
            key="unified_pdf_uploader",
        )
        if uploaded_files:
            for f in uploaded_files:
                size_mb = len(f.getvalue()) / (1024 * 1024)
                note = f" (exceeds {max_mb} MB limit)" if size_mb > max_mb else ""
                st.caption(f"• {f.name} — {size_mb:.2f} MB{note}")

            if st.button("Upload & Index Selected PDFs", type="primary", key="btn_unified_upload"):
                payload: List[Tuple[str, bytes]] = [(f.name, f.getvalue()) for f in uploaded_files]
                with st.spinner("Extracting pages and indexing..."):
                    try:
                        res = client.upload_documents(payload)
                        st.session_state["last_upload_results"] = res
                        st.rerun()
                    except BackendConnectionError as exc:
                        st.error(str(exc))
                    except BackendAPIError as exc:
                        st.error(f"Upload failed: {exc.detail}")

    last_upload = st.session_state.pop("last_upload_results", None)
    if last_upload:
        for item in last_upload.get("results", []):
            status = item.get("status", "error")
            msg = f"**{item.get('filename')}**: {item.get('message')}"
            if status == "indexed":
                st.success(msg)
            elif status == "duplicate":
                st.info(msg)
            elif status in ("ocr_required", "empty"):
                st.warning(msg)
            else:
                st.error(msg)


def _render_document_details(client: DocuPilotClient, doc_id: str) -> None:
    try:
        details = client.get_document_details(doc_id)
    except (BackendConnectionError, BackendAPIError) as exc:
        st.error(f"Could not load document details: {exc}")
        return

    doc = details.get("document", {})
    previews = details.get("chunk_preview", [])
    pdf_available = details.get("pdf_available", False)

    render_html(
        f"""
        <div class="dp-card" style="background-color:#f8fafc;">
            <div style="font-weight:600;font-size:15px;color:#0f172a;margin-bottom:0.3rem;">
                Document Details — {escape(doc.get('filename'))}
            </div>
            <div style="font-size:13.5px;color:#334155;">
                Characters: <strong>{doc.get('character_count', 0):,}</strong> &bull;
                Sections: <strong>{doc.get('chunk_count', 0)}</strong> &bull;
                PDF Stored: <strong>{'Yes' if pdf_available else 'No'}</strong>
            </div>
        </div>
        """
    )
    if previews:
        with st.expander(f"Section Previews ({len(previews)} shown)", expanded=True):
            for p in previews[:8]:
                render_html(
                    f"""
                    <div class="dp-excerpt-box">
                        <div style="font-weight:600;color:#1d4ed8;font-size:13px;margin-bottom:0.2rem;">
                            Page {p.get('page_number')}
                        </div>
                        <div>{escape(p.get('excerpt'))}</div>
                    </div>
                    """
                )


def render_documents_page(client: DocuPilotClient, navigate_to: Callable[[str], None]) -> None:
    """Render the unified Documents page (upload, search, filter, details, re-index, actions, delete)."""
    render_page_header("Documents")

    _render_upload_section(client)

    try:
        payload = client.list_documents()
    except BackendConnectionError as exc:
        st.error(str(exc))
        return
    except BackendAPIError as exc:
        st.error(f"Could not fetch documents: {exc.detail}")
        return

    documents = payload.get("documents", [])
    if not documents:
        render_html(
            """
            <div class="dp-empty-state">
                <div class="dp-empty-title">No documents in your workspace</div>
                <div class="dp-empty-text">Expand "Upload New PDF Documents" above to add your first PDF.</div>
            </div>
            """
        )
        return

    # Search by Name & Filter by Status
    f1, f2 = st.columns([2.2, 1.0])
    with f1:
        name_query = st.text_input(
            "Search documents by name",
            placeholder="Filter by filename...",
            key="docs_name_search",
        ).strip().lower()
    with f2:
        status_options = ["All Statuses", "indexed", "ocr_required", "error"]
        status_filter = st.selectbox(
            "Filter by status",
            options=status_options,
            format_func=lambda s: {
                "All Statuses": "All Statuses",
                "indexed": "Indexed",
                "ocr_required": "OCR Required",
                "error": "Error",
            }.get(s, s),
            key="docs_status_filter",
        )

    filtered = [
        d for d in documents
        if (not name_query or name_query in (d.get("filename") or "").lower())
        and (status_filter == "All Statuses" or d.get("status") == status_filter)
    ]

    if not filtered:
        st.info("No documents match the current search or status filter.")
        return

    selected_detail_id = st.session_state.get("selected_detail_doc_id")
    pending_delete_id = st.session_state.get("confirm_delete_doc_id")

    for doc in filtered:
        doc_id = doc["document_id"]
        size_kb = round(doc.get("file_size_bytes", 0) / 1024, 1)
        upload_day = (doc.get("upload_date") or "")[:10]
        badge = status_badge_html(doc.get("status", "indexed"))
        warnings_html = "".join(
            f'<div style="font-size:13px;color:#92400e;margin-top:0.25rem;">{escape(w)}</div>'
            for w in doc.get("warnings", [])
        )

        render_html(
            f"""
            <div class="dp-card">
                <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                    <div>
                        <div style="font-weight:600;font-size:15.5px;color:#0f172a;">{escape(doc.get('filename'))}</div>
                        <div style="font-size:13.5px;color:#64748b;margin-top:0.2rem;">
                            Uploaded {escape(upload_day)} &bull;
                            {doc.get('page_count', 0)} pages &bull;
                            {size_kb} KB &bull;
                            {doc.get('chunk_count', 0)} sections
                        </div>
                        {warnings_html}
                    </div>
                    <div>{badge}</div>
                </div>
            </div>
            """
        )

        # Unified Document Actions Row
        b1, b2, b3, b4, b5, b6 = st.columns([1.2, 1.0, 1.25, 0.95, 0.95, 0.9])
        with b1:
            st.button(
                "AI Assistant",
                key=f"act_chat_{doc_id}",
                type="primary",
                use_container_width=True,
                on_click=_open_in_assistant,
                args=(navigate_to, doc_id),
            )
        with b2:
            st.button(
                "Summarize",
                key=f"act_sum_{doc_id}",
                use_container_width=True,
                on_click=_open_in_insights,
                args=(navigate_to, "Summarization", doc_id),
            )
        with b3:
            st.button(
                "Extract Key Info",
                key=f"act_ext_{doc_id}",
                use_container_width=True,
                on_click=_open_in_insights,
                args=(navigate_to, "Information Extraction", doc_id),
            )
        with b4:
            is_open = selected_detail_id == doc_id
            if st.button("Hide Details" if is_open else "Details", key=f"act_det_{doc_id}", use_container_width=True):
                st.session_state["selected_detail_doc_id"] = None if is_open else doc_id
                st.rerun()
        with b5:
            if st.button("Re-index", key=f"act_reidx_{doc_id}", use_container_width=True):
                with st.spinner(f"Re-indexing {doc.get('filename')}..."):
                    try:
                        res = client.reindex_document(doc_id)
                        st.success(res.get("message", "Document re-indexed."))
                        st.rerun()
                    except (BackendConnectionError, BackendAPIError) as exc:
                        st.error(str(exc))
        with b6:
            if st.button("Delete", key=f"act_del_{doc_id}", use_container_width=True):
                st.session_state["confirm_delete_doc_id"] = doc_id
                st.rerun()

        if pending_delete_id == doc_id:
            st.warning(f"Permanently delete **{doc.get('filename')}** and all its vector embeddings?")
            c_yes, c_no, _ = st.columns([1.0, 1.0, 3.0])
            if c_yes.button("Confirm Delete", key=f"yes_del_{doc_id}", type="primary", use_container_width=True):
                try:
                    res = client.delete_document(doc_id)
                    st.session_state.pop("confirm_delete_doc_id", None)
                    if st.session_state.get("selected_detail_doc_id") == doc_id:
                        st.session_state.pop("selected_detail_doc_id", None)
                    st.success(res.get("message", "Document deleted."))
                    st.rerun()
                except (BackendConnectionError, BackendAPIError) as exc:
                    st.error(str(exc))
            if c_no.button("Cancel", key=f"no_del_{doc_id}", use_container_width=True):
                st.session_state.pop("confirm_delete_doc_id", None)
                st.rerun()

        if selected_detail_id == doc_id:
            _render_document_details(client, doc_id)
