"""Unified Search & Insights page with 4 sub-sections: Semantic Search, Summarization, Extraction, Comparison."""

from __future__ import annotations

from typing import Callable, Dict, List
import streamlit as st

from frontend.api_client import BackendAPIError, BackendConnectionError, DocuPilotClient
from frontend.styles import escape, render_html, render_page_header


_SECTIONS = [
    "Semantic Search",
    "Summarization",
    "Information Extraction",
    "Document Comparison",
]


def _render_semantic_search(
    client: DocuPilotClient,
    indexed_docs: List[Dict],
) -> None:
    doc_map = {f"{d['filename']} ({d['page_count']}p)": d["document_id"] for d in indexed_docs}

    c1, c2 = st.columns([2.3, 1.3])
    with c1:
        query = st.text_input(
            "Search query",
            placeholder="e.g., termination notice, leave policy, indemnity, net 30...",
            key="insights_search_query",
        )
    with c2:
        scope_labels = st.multiselect(
            "Filter documents (optional)",
            options=list(doc_map.keys()),
            key="insights_search_scope",
        )

    if st.button("Search", type="primary", key="btn_insights_search"):
        if not query.strip():
            st.warning("Enter a search query.")
            return
        doc_ids = [doc_map[lbl] for lbl in scope_labels] if scope_labels else None
        with st.spinner("Searching indexed sections..."):
            try:
                res = client.search_documents(query=query.strip(), document_ids=doc_ids, limit=15)
                st.session_state["insights_search_results"] = res
            except (BackendConnectionError, BackendAPIError) as exc:
                st.error(str(exc))

    search_res = st.session_state.get("insights_search_results")
    if search_res:
        hits = search_res.get("results", [])
        if not hits:
            st.info("No matching passages found in the selected documents.")
            return

        st.caption(f"{len(hits)} relevant passage(s) found for \"{search_res.get('query', '')}\"")
        for idx, hit in enumerate(hits, start=1):
            score_pct = int(round(float(hit.get("score", 0.0)) * 100))
            render_html(
                f"""
                <div class="dp-excerpt-box">
                    <div style="font-weight:600;color:#1d4ed8;margin-bottom:0.2rem;">
                        #{idx} &bull; {escape(hit.get('filename'))} — Page {hit.get('page_number')}
                        <span style="font-weight:400;color:#64748b;">({score_pct}% relevance)</span>
                    </div>
                    <div>{escape(hit.get('excerpt'))}</div>
                </div>
                """
            )


def _render_summarization(client: DocuPilotClient, indexed_docs: List[Dict]) -> None:
    doc_ids = [d["document_id"] for d in indexed_docs]
    doc_by_id = {d["document_id"]: d for d in indexed_docs}
    if st.session_state.get("sum_doc_select") not in doc_ids:
        preferred = st.session_state.get("insights_selected_doc_id")
        st.session_state["sum_doc_select"] = preferred if preferred in doc_ids else doc_ids[0]

    selected_id = st.selectbox(
        "Select document to summarize",
        options=doc_ids,
        format_func=lambda did: f"{doc_by_id[did]['filename']} ({doc_by_id[did]['page_count']} pages)",
        key="sum_doc_select",
    )
    st.session_state["insights_selected_doc_id"] = selected_id

    if st.button("Generate Document & Section Summary", type="primary", key="btn_insights_sum"):
        with st.spinner("Generating overview and section-wise summary..."):
            try:
                res = client.summarize_document(selected_id)
                st.session_state["insights_summary_res"] = res
            except (BackendConnectionError, BackendAPIError) as exc:
                st.error(str(exc))

    res = st.session_state.get("insights_summary_res")
    if res and res.get("document_id") == selected_id:
        st.markdown(f"#### Summary — {res['filename']}")
        if res.get("truncated"):
            st.caption("Large document: summary covers the initial page budget.")
        st.markdown(res.get("summary", ""))
        st.caption(f"Pages covered: {res.get('pages_covered', 0)}")


def _render_extraction(client: DocuPilotClient, indexed_docs: List[Dict]) -> None:
    doc_ids = [d["document_id"] for d in indexed_docs]
    doc_by_id = {d["document_id"]: d for d in indexed_docs}
    if st.session_state.get("ext_doc_select") not in doc_ids:
        preferred = st.session_state.get("insights_selected_doc_id")
        st.session_state["ext_doc_select"] = preferred if preferred in doc_ids else doc_ids[0]

    selected_id = st.selectbox(
        "Select document to extract from",
        options=doc_ids,
        format_func=lambda did: f"{doc_by_id[did]['filename']} ({doc_by_id[did]['page_count']} pages)",
        key="ext_doc_select",
    )
    st.session_state["insights_selected_doc_id"] = selected_id

    if st.button("Extract Key Information", type="primary", key="btn_insights_ext"):
        with st.spinner("Extracting dates, organizations, amounts, clauses, and obligations..."):
            try:
                res = client.extract_key_info(selected_id)
                st.session_state["insights_extract_res"] = res
            except (BackendConnectionError, BackendAPIError) as exc:
                st.error(str(exc))

    res = st.session_state.get("insights_extract_res")
    if res and res.get("document_id") == selected_id:
        st.markdown(f"#### Extracted Intelligence — {res['filename']}")
        t_dates, t_orgs, t_amts, t_clauses, t_obls = st.tabs(
            [
                "Dates",
                "Names & Organizations",
                "Financial Amounts",
                "Important Clauses",
                "Obligations & Deadlines",
            ]
        )
        with t_dates:
            rows = res.get("dates") or []
            st.dataframe(rows, use_container_width=True, hide_index=True) if rows else st.info("No dates found.")
        with t_orgs:
            rows = res.get("names_and_entities") or []
            st.dataframe(rows, use_container_width=True, hide_index=True) if rows else st.info("No names or organizations found.")
        with t_amts:
            rows = res.get("amounts_and_numbers") or []
            st.dataframe(rows, use_container_width=True, hide_index=True) if rows else st.info("No financial amounts found.")
        with t_clauses:
            clauses = res.get("important_clauses") or []
            if clauses:
                for clause in clauses:
                    st.markdown(
                        f"**{clause.get('clause_title', 'Clause')}** *(Page {clause.get('page_number', '?')})*\n\n"
                        f"{clause.get('summary', '')}"
                    )
                    st.divider()
            else:
                st.info("No important clauses extracted.")
        with t_obls:
            rows = res.get("obligations_and_deadlines") or []
            st.dataframe(rows, use_container_width=True, hide_index=True) if rows else st.info("No obligations or deadlines extracted.")


def _render_comparison(client: DocuPilotClient, indexed_docs: List[Dict]) -> None:
    if len(indexed_docs) < 2:
        st.info("Upload at least 2 indexed documents to compare them side by side.")
        return

    doc_ids = [d["document_id"] for d in indexed_docs]
    doc_by_id = {d["document_id"]: d for d in indexed_docs}

    c1, c2 = st.columns(2)
    with c1:
        doc_a_id = st.selectbox(
            "Document A",
            options=doc_ids,
            index=0,
            format_func=lambda did: f"{doc_by_id[did]['filename']} ({doc_by_id[did]['page_count']}p)",
            key="cmp_a_id",
        )
    with c2:
        doc_b_id = st.selectbox(
            "Document B",
            options=doc_ids,
            index=1,
            format_func=lambda did: f"{doc_by_id[did]['filename']} ({doc_by_id[did]['page_count']}p)",
            key="cmp_b_id",
        )

    focus = st.text_input(
        "Comparison focus (optional)",
        placeholder="e.g., Compare payment terms, missing clauses, and termination notice",
        key="insights_cmp_focus",
    )

    if st.button("Compare Documents", type="primary", key="btn_insights_cmp"):
        if doc_a_id == doc_b_id:
            st.warning("Please select two different documents.")
            return
        with st.spinner("Comparing documents and highlighting differences..."):
            try:
                res = client.compare_documents(
                    doc_a_id=doc_a_id,
                    doc_b_id=doc_b_id,
                    focus=focus.strip() or None,
                )
                st.session_state["insights_cmp_res"] = res
            except (BackendConnectionError, BackendAPIError) as exc:
                st.error(str(exc))

    valid_ids = set(doc_ids)
    res = st.session_state.get("insights_cmp_res")
    if res and res.get("doc_a_id") in valid_ids and res.get("doc_b_id") in valid_ids:
        st.markdown(f"#### Comparison: {res['doc_a_filename']} vs {res['doc_b_filename']}")
        st.markdown(res.get("comparison", ""))


def render_insights_page(client: DocuPilotClient, navigate_to: Callable[[str], None]) -> None:
    """Render the unified Search & Insights workspace."""
    render_page_header("Search & Insights")

    try:
        payload = client.list_documents()
    except BackendConnectionError as exc:
        st.error(str(exc))
        return
    except BackendAPIError as exc:
        st.error(f"Could not load documents: {exc.detail}")
        return

    indexed_docs = [d for d in payload.get("documents", []) if d.get("status") == "indexed"]
    if not indexed_docs:
        render_html(
            """
            <div class="dp-empty-state">
                <div class="dp-empty-title">No indexed documents available</div>
                <div class="dp-empty-text">Upload documents first to run search, summaries, extraction, or comparisons.</div>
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

    if "insights_section" not in st.session_state or st.session_state["insights_section"] not in _SECTIONS:
        st.session_state["insights_section"] = _SECTIONS[0]

    selected_section = st.radio(
        "Analysis Mode",
        options=_SECTIONS,
        key="insights_section",
        horizontal=True,
        label_visibility="collapsed",
    )
    st.divider()

    if selected_section == "Semantic Search":
        _render_semantic_search(client, indexed_docs)
    elif selected_section == "Summarization":
        _render_summarization(client, indexed_docs)
    elif selected_section == "Information Extraction":
        _render_extraction(client, indexed_docs)
    elif selected_section == "Document Comparison":
        _render_comparison(client, indexed_docs)
