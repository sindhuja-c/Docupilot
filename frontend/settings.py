"""Settings screen with five clearly separated, backend-connected sections (A through E)."""

from __future__ import annotations

import streamlit as st

from frontend.api_client import BackendAPIError, BackendConnectionError, DocuPilotClient
from frontend.styles import escape, render_html, render_metric_card, render_page_header


_PRESET_MODELS = [
    "gemini-3.6-flash",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-pro-preview",
    "gemini-3-flash-preview",
    "gemini-2.5-flash",
]


def render_settings_page(client: DocuPilotClient) -> None:
    """Render Settings across API Configuration, AI Model, Retrieval, System Health, and Storage."""
    render_page_header("Settings")

    try:
        cfg = client.get_settings()
        health = client.health()
    except BackendConnectionError as exc:
        st.error(str(exc))
        return
    except BackendAPIError as exc:
        st.error(f"Could not load settings: {exc.detail}")
        return

    is_configured = bool(cfg.get("gemini_configured"))

    # A. API Configuration (Configured / Not Configured ONLY — never reveals key characters)
    render_html('<div class="dp-section-title">A. API Configuration</div>')
    status_text = "Configured" if is_configured else "Not Configured"
    badge_bg = "#dcfce7" if is_configured else "#fee2e2"
    badge_fg = "#166534" if is_configured else "#991b1b"

    render_html(
        f"""
        <div class="dp-card" style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
            <div>
                <div style="font-weight:600;font-size:15px;color:#0f172a;">Gemini API Configuration</div>
                <div style="font-size:13.5px;color:#64748b;">
                    Loaded from environment configuration (<code>.env</code>).
                </div>
            </div>
            <span class="dp-badge" style="background:{badge_bg};color:{badge_fg};">{escape(status_text)}</span>
        </div>
        """
    )

    if not is_configured:
        st.info(
            "Add `GEMINI_API_KEY=...` inside `D:\\PROJECTS\\Docupilot\\.env`, save the file, "
            "and click **Reload Configuration** below."
        )

    col_reload, col_test, _ = st.columns([1.2, 1.5, 2.3])
    with col_reload:
        if st.button("Reload Configuration", use_container_width=True):
            try:
                updated = client.reload_config()
                if updated.get("gemini_configured"):
                    st.success("Configuration reloaded: Configured")
                else:
                    st.warning("Configuration reloaded: Not Configured")
                st.rerun()
            except (BackendConnectionError, BackendAPIError) as exc:
                st.error(str(exc))

    with col_test:
        if st.button("Verify Gemini Connectivity", use_container_width=True):
            with st.spinner("Testing Gemini API connectivity..."):
                try:
                    models_res = client.list_models()
                    st.session_state["discovered_gemini_models"] = models_res.get("models", [])
                    st.session_state["gemini_connectivity_ok"] = True
                    st.success(f"Gemini API connected ({len(st.session_state['discovered_gemini_models'])} models).")
                except (BackendConnectionError, BackendAPIError) as exc:
                    st.session_state["gemini_connectivity_ok"] = False
                    st.error(str(exc))

    st.divider()

    # B. AI Model & C. Retrieval Configuration
    discovered = st.session_state.get("discovered_gemini_models") or []
    current_model = cfg.get("gemini_model", "gemini-3.6-flash")
    model_choices = list(dict.fromkeys([current_model, *_PRESET_MODELS, *discovered]))

    with st.form("model_and_retrieval_form"):
        render_html('<div class="dp-section-title">B. AI Model</div>')
        m_col1, m_col2, m_col3 = st.columns([1.6, 1.0, 1.0])
        with m_col1:
            selected_model = st.selectbox(
                "Current Gemini Model",
                options=model_choices,
                index=model_choices.index(current_model),
            )
        with m_col2:
            temperature = st.slider(
                "Temperature",
                min_value=0.0,
                max_value=1.0,
                value=float(cfg.get("gemini_temperature", 0.1)),
                step=0.05,
            )
        with m_col3:
            render_html("<div style='font-size:13.5px;font-weight:500;margin-bottom:0.35rem;'>Model Status</div>")
            render_html(
                f"<div style='padding:0.5rem 0.75rem;border-radius:8px;border:1px solid #e2e8f0;background:#f8fafc;font-size:14px;'>"
                f"{'Ready' if is_configured else 'API Key Required'}</div>"
            )

        st.divider()
        render_html('<div class="dp-section-title">C. Retrieval Configuration</div>')
        r1, r2, r3, r4 = st.columns(4)
        with r1:
            top_k = st.number_input(
                "Top-K Results",
                min_value=1,
                max_value=20,
                value=int(cfg.get("top_k_results", 5)),
                step=1,
            )
        with r2:
            similarity_threshold = st.slider(
                "Similarity Threshold",
                min_value=0.0,
                max_value=0.95,
                value=float(cfg.get("similarity_threshold", 0.0)),
                step=0.05,
                help="Minimum relevance score required for retrieved passages.",
            )
        with r3:
            chunk_size = st.number_input(
                "Chunk Size (chars)",
                min_value=200,
                max_value=4000,
                value=int(cfg.get("chunk_size", 1000)),
                step=100,
            )
        with r4:
            chunk_overlap = st.number_input(
                "Chunk Overlap (chars)",
                min_value=0,
                max_value=1000,
                value=int(cfg.get("chunk_overlap", 200)),
                step=50,
            )

        st.caption(f"Embedding Model: `{cfg.get('embedding_model', 'all-MiniLM-L6-v2')}`")

        save_ai = st.form_submit_button("Save Model & Retrieval Settings", type="primary")
        if save_ai:
            if int(chunk_overlap) >= int(chunk_size):
                st.error("Chunk overlap must be smaller than chunk size.")
            else:
                try:
                    client.update_settings(
                        gemini_model=selected_model,
                        gemini_temperature=float(temperature),
                        top_k_results=int(top_k),
                        similarity_threshold=float(similarity_threshold),
                        chunk_size=int(chunk_size),
                        chunk_overlap=int(chunk_overlap),
                    )
                    st.success("Model and retrieval settings saved to backend.")
                except (BackendConnectionError, BackendAPIError) as exc:
                    st.error(f"Failed to save settings: {exc}")

    st.divider()

    # D. System Health
    render_html('<div class="dp-section-title">D. System Health</div>')
    h1, h2, h3, h4 = st.columns(4)
    with h1:
        render_metric_card("Backend", "Online" if health.get("status") == "ok" else "Offline")
    with h2:
        conn_state = st.session_state.get("gemini_connectivity_ok")
        gemini_health = "Verified" if conn_state is True else ("Error" if conn_state is False else status_text)
        render_metric_card("Gemini API", gemini_health)
    with h3:
        raw_v_status = health.get("vector_db_status")
        if raw_v_status == "error":
            v_status = "Error"
        elif raw_v_status == "connected" or health.get("status") == "ok":
            v_status = "Connected"
        else:
            v_status = "Offline"
        vec_count = health.get("vector_count", health.get("total_chunks", 0))
        render_metric_card("Vector Database", v_status, f"{vec_count} vectors")
    with h4:
        idx_count = int(health.get("total_documents", 0))
        render_metric_card("Document Indexing", "Active" if idx_count > 0 else "Ready", f"{idx_count} document(s)")

    if st.button("Inspect Vector Database", key="btn_inspect_vdb"):
        try:
            vdb_info = client.inspect_vector_db(limit=50)
            st.session_state["vdb_inspector_data"] = vdb_info
        except BackendAPIError as exc:
            if exc.status_code == 404:
                st.warning("Restart the backend server (`run_docupilot.py`) to enable the Vector DB inspector endpoint.")
            else:
                st.error(f"Could not inspect vector DB: {exc.detail}")
        except BackendConnectionError as exc:
            st.error(str(exc))

    vdb_info = st.session_state.get("vdb_inspector_data")
    if vdb_info:
        st.caption(
            f"Collection: `{vdb_info.get('collection_name')}` | "
            f"Path: `{vdb_info.get('persist_directory')}` | "
            f"Total Vectors: {vdb_info.get('total_vectors', 0)}"
        )
        doc_rows = vdb_info.get("documents_summary") or []
        sample_rows = vdb_info.get("sample_records") or []
        if doc_rows:
            st.dataframe(doc_rows, use_container_width=True, hide_index=True)
        if sample_rows:
            with st.expander(f"Stored Chunks ({len(sample_rows)} shown)", expanded=False):
                st.dataframe(sample_rows, use_container_width=True, hide_index=True)
        if not doc_rows and not sample_rows:
            st.info("Vector database collection is currently empty.")

    st.divider()

    # E. Storage
    render_html('<div class="dp-section-title">E. Storage</div>')
    with st.form("storage_settings_form"):
        s1, s2, s3 = st.columns(3)
        with s1:
            max_upload_mb = st.number_input(
                "Max PDF Upload Size (MB)",
                min_value=1,
                max_value=200,
                value=int(cfg.get("max_upload_size_mb", 25)),
                step=1,
            )
        with s2:
            render_metric_card("Current Storage Usage", f"{health.get('total_storage_mb', 0.0):.2f} MB")
        with s3:
            render_metric_card("Indexed Documents", str(health.get("total_documents", 0)))

        save_storage = st.form_submit_button("Save Storage Limit")
        if save_storage:
            try:
                client.update_settings(max_upload_size_mb=int(max_upload_mb))
                st.success(f"Max PDF upload size updated to {int(max_upload_mb)} MB.")
            except (BackendConnectionError, BackendAPIError) as exc:
                st.error(f"Failed to update storage limit: {exc}")
