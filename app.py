"""DocuPilot Streamlit SaaS application entrypoint with 5-tab navigation."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
import streamlit as st

from frontend.api_client import BackendAPIError, BackendConnectionError, DocuPilotClient
from frontend.chat import render_ai_assistant_page
from frontend.dashboard import render_dashboard
from frontend.documents import render_documents_page
from frontend.insights import render_insights_page
from frontend.settings import render_settings_page
from frontend.styles import inject_custom_css, render_html

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")

NAV_ITEMS = [
    ("Dashboard", "▦  Dashboard"),
    ("Documents", "▤  Documents"),
    ("AI Assistant", "✦  AI Assistant"),
    ("Search & Insights", "⌕  Search & Insights"),
    ("Settings", "⚙  Settings"),
]
NAV_PAGES = [item[0] for item in NAV_ITEMS]


def _set_page(page_name: str) -> None:
    if page_name in NAV_PAGES:
        st.session_state["active_page"] = page_name


def main() -> None:
    st.set_page_config(
        page_title="DocuPilot | Business Document Intelligence",
        page_icon="📄",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_custom_css()
    client = DocuPilotClient(base_url=BACKEND_URL)

    if "active_page" not in st.session_state or st.session_state["active_page"] not in NAV_PAGES:
        st.session_state["active_page"] = "Dashboard"

    with st.sidebar:
        render_html(
            """
            <div class="dp-brand">
                <div class="dp-brand-logo">
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#ffffff" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>
                        <polyline points="14 2 14 8 20 8"></polyline>
                        <line x1="16" y1="13" x2="8" y2="13"></line>
                        <line x1="16" y1="17" x2="8" y2="17"></line>
                    </svg>
                </div>
                <div>
                    <div class="dp-brand-title">DocuPilot</div>
                    <div class="dp-brand-sub">Document Intelligence</div>
                </div>
            </div>
            """
        )

        for page_key, page_label in NAV_ITEMS:
            is_active = st.session_state["active_page"] == page_key
            st.button(
                page_label,
                key=f"nav_btn_{page_key}",
                use_container_width=True,
                type="primary" if is_active else "secondary",
                on_click=_set_page,
                args=(page_key,),
            )

        # Compact Knowledge Base & Workspace Status (real backend telemetry)
        doc_count = 0
        page_count = 0
        chunk_count = 0
        backend_online = True
        try:
            health = client.health()
            doc_count = int(health.get("total_documents", 0))
            page_count = int(health.get("total_pages", 0))
            chunk_count = int(health.get("total_chunks", 0))
        except (BackendConnectionError, BackendAPIError):
            backend_online = False

        status_dot = "dp-dot-online" if backend_online else "dp-dot-offline"
        status_label = "Operational" if backend_online else "Backend Offline"

        render_html(
            f"""
            <div class="dp-sidebar-box">
                <div class="dp-sidebar-box-title">Knowledge Base</div>
                <div style="display:flex;justify-content:space-between;margin-bottom:0.25rem;">
                    <span>Documents</span><strong>{doc_count}</strong>
                </div>
                <div style="display:flex;justify-content:space-between;margin-bottom:0.25rem;">
                    <span>Pages</span><strong>{page_count}</strong>
                </div>
                <div style="display:flex;justify-content:space-between;">
                    <span>Sections</span><strong>{chunk_count}</strong>
                </div>
            </div>
            <div class="dp-sidebar-box" style="margin-top:0.55rem;">
                <div class="dp-sidebar-box-title">Workspace Status</div>
                <div><span class="dp-status-dot {status_dot}"></span><strong>{status_label}</strong></div>
            </div>
            """
        )

    selected_page = st.session_state["active_page"]
    if selected_page == "Dashboard":
        render_dashboard(client=client, navigate_to=_set_page)
    elif selected_page == "Documents":
        render_documents_page(client=client, navigate_to=_set_page)
    elif selected_page == "AI Assistant":
        render_ai_assistant_page(client=client, navigate_to=_set_page)
    elif selected_page == "Search & Insights":
        render_insights_page(client=client, navigate_to=_set_page)
    elif selected_page == "Settings":
        render_settings_page(client=client)


if __name__ == "__main__":
    main()
