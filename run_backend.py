"""Convenience runner for the DocuPilot FastAPI backend server."""

from __future__ import annotations

import uvicorn

from backend.config import get_settings


def main() -> None:
    settings = get_settings()
    uvicorn.run(
        "backend.main:app",
        host=settings.backend_host,
        port=settings.backend_port,
        reload=False,
        log_level=(settings.log_level or "info").lower(),
    )


if __name__ == "__main__":
    main()
