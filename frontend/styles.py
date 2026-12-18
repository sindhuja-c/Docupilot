"""DocuPilot SaaS Design System with consistent typography and HTML-safe rendering."""

from __future__ import annotations

import html
import streamlit as st


CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, .stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    color: #0f172a;
    background-color: #f8fafc;
}

/* Uniform readable typography across Streamlit markdown & widgets */
.stMarkdown p, .stMarkdown li, .stTextInput input, .stSelectbox div, .stMultiSelect div {
    font-size: 14.5px !important;
    line-height: 1.55;
}

label[data-testid="stWidgetLabel"] p {
    font-size: 13.5px !important;
    font-weight: 500 !important;
    color: #334155 !important;
}

/* Hide Streamlit developer chrome */
#MainMenu, footer, [data-testid="stAppDeployButton"], .stDeployButton {
    display: none !important;
    visibility: hidden !important;
}

.main .block-container {
    padding-top: 1.25rem;
    padding-bottom: 2rem;
    max-width: 1280px;
}

/* Buttons */
.stButton > button {
    font-size: 14px !important;
    border-radius: 8px;
    min-height: 2.45rem;
}
.stButton > button p {
    font-size: 14px !important;
    line-height: 1.3 !important;
}
.stButton > button[kind="primary"] {
    background-color: #2563eb;
    color: #ffffff;
    border: 1px solid #2563eb;
    font-weight: 600;
}
.stButton > button[kind="primary"] p {
    color: #ffffff !important;
    font-weight: 600 !important;
}
.stButton > button[kind="primary"]:hover {
    background-color: #1d4ed8;
    border-color: #1d4ed8;
}
.stButton > button[kind="secondary"] {
    background-color: #ffffff;
    color: #0f172a;
    border: 1px solid #e2e8f0;
    font-weight: 500;
}
.stButton > button[kind="secondary"]:hover {
    border-color: #93c5fd;
    color: #1d4ed8;
    background-color: #f8fafc;
}

/* Sidebar: Clean White SaaS Navigation (strictly left-aligned) */
[data-testid="stSidebar"] {
    background-color: #ffffff;
    border-right: 1px solid #e2e8f0;
}
[data-testid="stSidebar"] .stButton > button {
    justify-content: flex-start !important;
    text-align: left !important;
    border-radius: 8px;
    padding: 0.55rem 0.9rem;
    margin-bottom: 0.15rem;
}
[data-testid="stSidebar"] .stButton > button > div {
    width: 100%;
    display: flex;
    justify-content: flex-start !important;
    text-align: left !important;
}
[data-testid="stSidebar"] .stButton > button p {
    font-size: 14.5px !important;
    text-align: left !important;
    margin: 0 !important;
}
[data-testid="stSidebar"] .stButton > button[kind="secondary"] {
    background-color: transparent;
    border: 1px solid transparent;
    color: #334155;
    box-shadow: none;
}
[data-testid="stSidebar"] .stButton > button[kind="secondary"] p {
    color: #334155 !important;
    font-weight: 500 !important;
}
[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
    background-color: #f1f5f9;
    border-color: #e2e8f0;
}
[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background-color: #eff6ff;
    border: 1px solid #bfdbfe;
    color: #1d4ed8;
    box-shadow: none;
}
[data-testid="stSidebar"] .stButton > button[kind="primary"] p {
    color: #1d4ed8 !important;
    font-weight: 600 !important;
}

/* Brand Header */
.dp-brand {
    display: flex;
    align-items: center;
    gap: 0.7rem;
    padding: 0.2rem 0 0.95rem 0;
    border-bottom: 1px solid #e2e8f0;
    margin-bottom: 0.95rem;
}
.dp-brand-logo {
    width: 36px;
    height: 36px;
    border-radius: 9px;
    background-color: #2563eb;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.dp-brand-title {
    font-size: 18px;
    font-weight: 700;
    color: #0f172a;
    letter-spacing: -0.02em;
    line-height: 1.2;
}
.dp-brand-sub {
    font-size: 12.5px;
    color: #64748b;
    line-height: 1.25;
}

/* Compact Sidebar Widgets */
.dp-sidebar-box {
    background-color: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 0.8rem 0.9rem;
    margin-top: 0.85rem;
    font-size: 13.5px;
    color: #334155;
}
.dp-sidebar-box-title {
    font-size: 11.5px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #64748b;
    margin-bottom: 0.45rem;
}
.dp-status-dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 999px;
    margin-right: 0.45rem;
}
.dp-dot-online { background-color: #16a34a; }
.dp-dot-offline { background-color: #dc2626; }

/* Page Header */
.dp-page-header {
    margin-bottom: 1.15rem;
    padding-bottom: 0.7rem;
    border-bottom: 1px solid #e2e8f0;
}
.dp-page-title {
    font-size: 26px;
    font-weight: 700;
    color: #0f172a;
    letter-spacing: -0.025em;
    line-height: 1.25;
    margin: 0;
}
.dp-page-subtitle {
    font-size: 14px;
    color: #64748b;
    margin-top: 0.25rem;
}

/* Cards & Metrics */
.dp-metric-card {
    background-color: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 1rem 1.15rem;
    margin-bottom: 0.65rem;
}
.dp-metric-label {
    font-size: 12.5px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #64748b;
    margin-bottom: 0.35rem;
}
.dp-metric-value {
    font-size: 28px;
    font-weight: 700;
    color: #0f172a;
    letter-spacing: -0.02em;
    line-height: 1.15;
}
.dp-metric-sub {
    font-size: 13px;
    color: #64748b;
    margin-top: 0.25rem;
}

.dp-card {
    background-color: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.65rem;
}

.dp-section-title {
    font-size: 16px;
    font-weight: 600;
    color: #0f172a;
    margin: 0.75rem 0 0.65rem 0;
}

/* Status Badges */
.dp-badge {
    display: inline-block;
    padding: 0.22rem 0.7rem;
    border-radius: 999px;
    font-size: 12.5px;
    font-weight: 600;
    line-height: 1.3;
    white-space: nowrap;
}
.dp-badge-success { background-color: #dcfce7; color: #166534; border: 1px solid #bbf7d0; }
.dp-badge-warning { background-color: #fef3c7; color: #92400e; border: 1px solid #fde68a; }
.dp-badge-error   { background-color: #fee2e2; color: #991b1b; border: 1px solid #fecaca; }
.dp-badge-info    { background-color: #eff6ff; color: #1d4ed8; border: 1px solid #bfdbfe; }
.dp-badge-neutral { background-color: #f1f5f9; color: #334155; border: 1px solid #cbd5e1; }

/* Excerpt & Viewer Boxes */
.dp-excerpt-box {
    background-color: #ffffff;
    border: 1px solid #e2e8f0;
    border-left: 3px solid #2563eb;
    border-radius: 8px;
    padding: 0.75rem 1rem;
    margin-bottom: 0.55rem;
    font-size: 14px;
    line-height: 1.5;
    color: #1e293b;
}

.dp-viewer-frame {
    background-color: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 0.9rem;
    font-size: 13.5px;
    line-height: 1.5;
}

/* Empty State */
.dp-empty-state {
    text-align: center;
    background-color: #ffffff;
    border: 1px dashed #cbd5e1;
    border-radius: 12px;
    padding: 2rem 1.25rem;
    margin: 0.5rem 0 0.85rem 0;
}
.dp-empty-title {
    font-size: 16px;
    font-weight: 600;
    color: #0f172a;
    margin-bottom: 0.3rem;
}
.dp-empty-text {
    font-size: 14px;
    color: #64748b;
    margin: 0;
}
</style>
"""


def inject_custom_css() -> None:
    """Inject DocuPilot's SaaS stylesheet into Streamlit."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_html(raw_html: str) -> None:
    """Strip line indentation before rendering HTML so Markdown never treats lines as code blocks."""
    compact = " ".join(line.strip() for line in raw_html.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def escape(value: object) -> str:
    """Safely HTML-escape untrusted document strings before rendering."""
    return html.escape(str(value or ""), quote=True)


def render_page_header(title: str, subtitle: str = "") -> None:
    """Render a clean single-line or titled page header per view."""
    sub_html = f'<div class="dp-page-subtitle">{escape(subtitle)}</div>' if subtitle else ""
    render_html(
        f"""
        <div class="dp-page-header">
            <div class="dp-page-title">{escape(title)}</div>
            {sub_html}
        </div>
        """
    )


def render_metric_card(label: str, value: str, subtext: str = "") -> None:
    """Render a rounded KPI metric card."""
    sub_html = f'<div class="dp-metric-sub">{escape(subtext)}</div>' if subtext else ""
    render_html(
        f"""
        <div class="dp-metric-card">
            <div class="dp-metric-label">{escape(label)}</div>
            <div class="dp-metric-value">{escape(value)}</div>
            {sub_html}
        </div>
        """
    )


def status_badge_html(status: str) -> str:
    """Return an HTML badge matching document/event status."""
    mapping = {
        "indexed": ("Indexed", "dp-badge-success"),
        "success": ("Completed", "dp-badge-success"),
        "duplicate": ("Duplicate", "dp-badge-info"),
        "info": ("Info", "dp-badge-info"),
        "ocr_required": ("OCR Required", "dp-badge-warning"),
        "warning": ("Notice", "dp-badge-warning"),
        "empty": ("Empty PDF", "dp-badge-warning"),
        "error": ("Error", "dp-badge-error"),
    }
    label, css_class = mapping.get(status, (status.title(), "dp-badge-neutral"))
    return f'<span class="dp-badge {css_class}">{escape(label)}</span>'
