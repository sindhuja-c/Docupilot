"""Standalone CLI tool to inspect DocuPilot's local ChromaDB vector store and metadata."""

from __future__ import annotations

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import get_settings
from services.vector_store import ChromaVectorStore


def main() -> None:
    settings = get_settings()
    store = ChromaVectorStore(
        persist_directory=settings.chroma_dir,
        collection_name=settings.chroma_collection_name,
    )
    info = store.inspect_collection(limit=25)

    print("=== DocuPilot Vector Database ===")
    print(f"ChromaDB Path   : {info['persist_directory']}")
    print(f"Collection Name : {info['collection_name']}")
    print(f"Total Vectors   : {info['total_vectors']}")

    if settings.metadata_file_path.exists():
        registry = json.loads(settings.metadata_file_path.read_text(encoding="utf-8"))
        print(f"Metadata File   : {settings.metadata_file_path} ({len(registry)} document(s))")

    print("\n--- Documents in Vector Store ---")
    if not info["documents_summary"]:
        print("  (empty)")
    for item in info["documents_summary"]:
        print(
            f"  • {item['filename']} | id={item['document_id']} | "
            f"vectors={item['vectors']} | pages={item['pages_indexed']}"
        )

    print("\n--- Sample Stored Chunks ---")
    for rec in info["sample_records"][:10]:
        print(
            f"  [{rec['filename']} p.{rec['page_number']} #{rec['chunk_index']}] "
            f"{rec['text_preview']}"
        )


if __name__ == "__main__":
    main()
