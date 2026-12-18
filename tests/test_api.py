"""End-to-end REST API tests using FastAPI TestClient."""

from __future__ import annotations

import json
from fastapi.testclient import TestClient

from backend.main import app
from tests.conftest import make_scanned_image_pdf_bytes, make_text_pdf_bytes


def test_health_and_settings_never_expose_raw_api_key(isolated_container):
    with TestClient(app) as client:
        res = client.get("/api/health")
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "ok"
        assert data["vector_db_status"] == "connected"
        assert data["vector_count"] == 0
        assert data["masked_api_key"] in ("Configured", "Not Configured")
        assert "test-key-for-unit-tests-only" not in str(data)

        vdb_res = client.get("/api/health/vector-db")
        assert vdb_res.status_code == 200
        assert vdb_res.json()["total_vectors"] == 0

        settings_res = client.get("/api/health/settings")
        assert settings_res.status_code == 200
        settings_data = settings_res.json()
        assert settings_data["masked_api_key"] in ("Configured", "Not Configured")
        assert "test-key-for-unit-tests-only" not in settings_res.text

        # Updating retrieval settings validates and persists cleanly
        upd_res = client.put(
            "/api/health/settings",
            json={"top_k_results": 7, "similarity_threshold": 0.25, "chunk_size": 800, "chunk_overlap": 100},
        )
        assert upd_res.status_code == 200
        assert upd_res.json()["top_k_results"] == 7
        assert upd_res.json()["similarity_threshold"] == 0.25

        bad_upd = client.put(
            "/api/health/settings",
            json={"chunk_size": 500, "chunk_overlap": 500},
        )
        assert bad_upd.status_code == 400


def test_full_upload_chat_stream_preview_reindex_and_delete_workflow(isolated_container):
    policy_pdf = make_text_pdf_bytes(
        [
            "Employee Handbook 2026 - Table of Contents",
            "Parental Leave Policy: Eligible staff receive 16 weeks of paid parental leave.",
        ]
    )
    contract_pdf = make_text_pdf_bytes(
        [
            "Master Services Agreement: Payment terms are Net 45 days.",
            "Termination Clause: Either party may terminate upon 60 days prior written notice.",
        ]
    )
    scanned_pdf = make_scanned_image_pdf_bytes()

    with TestClient(app) as client:
        # 1. Upload valid PDFs + scanned PDF in one batch
        upload_res = client.post(
            "/api/upload",
            files=[
                ("files", ("Handbook.pdf", policy_pdf, "application/pdf")),
                ("files", ("Contract.pdf", contract_pdf, "application/pdf")),
                ("files", ("Scanned.pdf", scanned_pdf, "application/pdf")),
            ],
        )
        assert upload_res.status_code == 200
        upload_body = upload_res.json()
        assert upload_body["indexed_count"] == 2
        assert upload_body["failed_count"] == 1

        statuses = {item["filename"]: item["status"] for item in upload_body["results"]}
        assert statuses["Handbook.pdf"] == "indexed"
        assert statuses["Contract.pdf"] == "indexed"
        assert statuses["Scanned.pdf"] == "ocr_required"

        # 2. Duplicate upload should be skipped
        dup_res = client.post(
            "/api/upload",
            files=[("files", ("Handbook_Duplicate.pdf", policy_pdf, "application/pdf"))],
        )
        assert dup_res.status_code == 200
        assert dup_res.json()["duplicate_count"] == 1
        assert dup_res.json()["indexed_count"] == 0

        # 3. Document library listing + real activity feed
        docs_res = client.get("/api/documents")
        assert docs_res.status_code == 200
        docs_data = docs_res.json()
        assert docs_data["stats"]["total_documents"] == 2
        assert len(docs_data["recent_activity"]) >= 2
        doc_ids = {d["filename"]: d["document_id"] for d in docs_data["documents"]}

        # 4. Page preview + Details + Reindex
        handbook_id = doc_ids["Handbook.pdf"]
        details_res = client.get(f"/api/documents/{handbook_id}/details")
        assert details_res.status_code == 200
        assert details_res.json()["pdf_available"] is True

        page_res = client.get(f"/api/documents/{handbook_id}/page/2")
        assert page_res.status_code == 200
        assert page_res.json()["image_base64"] is not None
        assert "Parental Leave Policy" in page_res.json()["text"]

        reindex_res = client.post(f"/api/documents/{handbook_id}/reindex")
        assert reindex_res.status_code == 200
        assert reindex_res.json()["status"] == "indexed"

        # 5. Ask a grounded question (standard + streaming)
        chat_res = client.post(
            "/api/chat",
            json={"question": "What is the parental leave policy?", "history": []},
        )
        assert chat_res.status_code == 200
        chat_data = chat_res.json()
        assert chat_data["grounded_evidence_found"] is True
        assert "Handbook.pdf" in chat_data["answer"]
        assert any(c["filename"] == "Handbook.pdf" and c["page_number"] == 2 for c in chat_data["citations"])

        stream_res = client.post(
            "/api/chat/stream",
            json={"question": "What is the parental leave policy?", "history": []},
        )
        assert stream_res.status_code == 200
        events = [json.loads(line) for line in stream_res.text.strip().splitlines() if line]
        assert any(e["type"] == "chunk" for e in events)
        done_events = [e for e in events if e["type"] == "done"]
        assert len(done_events) == 1
        assert done_events[0]["grounded_evidence_found"] is True

        # 6. Ask a question not covered by the documents
        missing_res = client.post(
            "/api/chat",
            json={"question": "What is the submarine maintenance schedule?", "history": []},
        )
        assert missing_res.status_code == 200
        assert missing_res.json()["grounded_evidence_found"] is False

        # 7. Search, summarize, extract, compare
        search_res = client.post("/api/documents/search", json={"query": "Net 45"})
        assert search_res.status_code == 200
        assert search_res.json()["total_hits"] >= 1

        sum_res = client.post(f"/api/documents/{doc_ids['Contract.pdf']}/summarize")
        assert sum_res.status_code == 200
        assert sum_res.json()["filename"] == "Contract.pdf"

        ext_res = client.post(f"/api/documents/{doc_ids['Contract.pdf']}/extract")
        assert ext_res.status_code == 200
        assert "important_clauses" in ext_res.json()
        assert "obligations_and_deadlines" in ext_res.json()

        cmp_res = client.post(
            "/api/documents/compare",
            json={
                "doc_a_id": handbook_id,
                "doc_b_id": doc_ids["Contract.pdf"],
            },
        )
        assert cmp_res.status_code == 200
        assert cmp_res.json()["doc_a_filename"] == "Handbook.pdf"

        # 8. Delete document and verify removal
        del_res = client.delete(f"/api/documents/{handbook_id}")
        assert del_res.status_code == 200
        assert del_res.json()["deleted"] is True

        get_deleted = client.get(f"/api/documents/{handbook_id}")
        assert get_deleted.status_code == 404

        after_docs = client.get("/api/documents").json()
        assert after_docs["stats"]["total_documents"] == 1
