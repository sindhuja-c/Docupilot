"""Dashboard screen displaying real workspace metrics, status, documents, activity, and quick actions."""

from __future__ import annotations

from typing import Callable
import streamlit as st

from frontend.api_client import BackendAPIError, BackendConnectionError, DocuPilotClient
from frontend.styles import (
    escape,
    render_html,
    render_metric_card,
    render_page_header,
    status_badge_html,
)


def _jump_to_search(navigate_to: Callable[[str], None]) -> None:
    st.session_state["insights_section"] = "Semantic Search"
    navigate_to("Search & Insights")


def render_dashboard(client: DocuPilotClient, navigate_to: Callable[[str], None]) -> None:
    """Render the DocuPilot workspace dashboard from real application data."""
    render_page_header("Dashboard")

    try:
        docs_payload = client.list_documents()
    except BackendConnectionError as exc:
        st.error(str(exc))
        return
    except BackendAPIError as exc:
        st.error(f"Could not load dashboard data: {exc.detail}")
        return

    stats = docs_payload.get("stats", {})
    documents = docs_payload.get("documents", [])
    recent_activity = docs_payload.get("recent_activity", [])

    # 1. Statistics Cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("Total Documents", str(stats.get("total_documents", 0)))
    with c2:
        render_metric_card("Total Pages", str(stats.get("total_pages", 0)))
    with c3:
        render_metric_card("Indexed Sections", str(stats.get("total_chunks", 0)))
    with c4:
        render_metric_card("Storage Used", f"{stats.get('total_storage_mb', 0.0):.2f} MB")

    # 2. Quick Actions
    render_html('<div class="dp-section-title">Quick Actions</div>')
    qa1, qa2, qa3 = st.columns(3)
    with qa1:
        st.button(
            "Upload Document",
            key="dash_quick_upload",
            type="primary",
            use_container_width=True,
            on_click=navigate_to,
            args=("Documents",),
        )
    with qa2:
        st.button(
            "Ask AI",
            key="dash_quick_chat",
            use_container_width=True,
            on_click=navigate_to,
            args=("AI Assistant",),
        )
    with qa3:
        st.button(
            "Search Documents",
            key="dash_quick_search",
            use_container_width=True,
            on_click=_jump_to_search,
            args=(navigate_to,),
        )

    # 3. Document Processing Status
    indexed_count = sum(1 for d in documents if d.get("status") == "indexed")
    ocr_count = sum(1 for d in documents if d.get("status") == "ocr_required")
    error_count = sum(1 for d in documents if d.get("status") == "error")
    warning_docs = sum(1 for d in documents if d.get("warnings"))

    render_html('<div class="dp-section-title">Document Processing Status</div>')
    ps1, ps2, ps3, ps4 = st.columns(4)
    with ps1:
        render_metric_card("Indexed", str(indexed_count))
    with ps2:
        render_metric_card("OCR Required", str(ocr_count))
    with ps3:
        render_metric_card("Errors", str(error_count))
    with ps4:
        render_metric_card("Page Notices", str(warning_docs))

    # 4. Recently Uploaded Documents & Recent Activity
    left_col, right_col = st.columns([1.15, 1.0])

    with left_col:
        render_html('<div class="dp-section-title">Recently Uploaded Documents</div>')
        if not documents:
            render_html(
                """
                <div class="dp-empty-state">
                    <div class="dp-empty-title">No documents uploaded yet</div>
                    <div class="dp-empty-text">Upload your first PDF from the Documents tab.</div>
                </div>
                """
            )
        else:
            for doc in documents[:5]:
                size_kb = round(doc.get("file_size_bytes", 0) / 1024, 1)
                upload_day = (doc.get("upload_date") or "")[:10]
                badge = status_badge_html(doc.get("status", "indexed"))
                render_html(
                    f"""
                    <div class="dp-card" style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;">
                        <div>
                            <div style="font-weight:600;font-size:15px;color:#0f172a;">{escape(doc.get('filename'))}</div>
                            <div style="font-size:13px;color:#64748b;margin-top:0.2rem;">
                                {doc.get('page_count', 0)} pages &bull; {size_kb} KB &bull; {escape(upload_day)}
                            </div>
                        </div>
                        <div>{badge}</div>
                    </div>
                    """
                )

    with right_col:
        render_html('<div class="dp-section-title">Recent Activity</div>')
        if not recent_activity:
            render_html(
                """
                <div class="dp-empty-state">
                    <div class="dp-empty-title">No recent activity</div>
                    <div class="dp-empty-text">Document events will appear here.</div>
                </div>
                """
            )
        else:
            for event in recent_activity[:6]:
                ts = (event.get("timestamp") or "").replace("T", " ")[:16]
                badge = status_badge_html(event.get("status", "info"))
                render_html(
                    f"""
                    <div class="dp-card">
                        <div style="display:flex;justify-content:space-between;align-items:center;gap:0.4rem;">
                            <strong style="font-size:14.5px;color:#0f172a;">{escape(event.get('action'))}</strong>
                            <div>{badge}</div>
                        </div>
                        <div style="font-size:13.5px;color:#334155;margin-top:0.25rem;">
                            <strong>{escape(event.get('target'))}</strong> — {escape(event.get('detail'))}
                        </div>
                        <div style="font-size:12px;color:#94a3b8;margin-top:0.2rem;">{escape(ts)} UTC</div>
                    </div>
                    """
                )
