"""Compatibility wrapper forwarding legacy upload imports to unified Documents view."""

from __future__ import annotations

from frontend.documents import render_documents_page as render_upload_page

__all__ = ["render_upload_page"]
