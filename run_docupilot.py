"""Cross-platform single-command launcher for DocuPilot (FastAPI + Streamlit)."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

PROJECT_ROOT = Path(__file__).resolve().parent


def _ensure_env_file() -> Path:
    env_path = PROJECT_ROOT / ".env"
    example_path = PROJECT_ROOT / ".env.example"
    if not env_path.exists() and example_path.exists():
        shutil.copyfile(example_path, env_path)
        print(f"[DocuPilot] Created {env_path} from .env.example.")
        print("[DocuPilot] Open .env and add GEMINI_API_KEY=your_key_here to enable AI answers.")
    return env_path


def _check_dependencies() -> bool:
    missing = []
    for pkg in ("fastapi", "uvicorn", "streamlit", "dotenv", "pymupdf", "chromadb"):
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"[DocuPilot] Missing Python packages: {', '.join(missing)}")
        print("[DocuPilot] Install them first with:")
        print(f"  {sys.executable} -m pip install -r requirements.txt")
        return False
    return True


def _wait_for_backend(health_url: str, backend_proc: subprocess.Popen, timeout_sec: float = 20.0) -> bool:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        if backend_proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(health_url, timeout=1.5) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(0.5)
    return False


def main() -> int:
    if not _check_dependencies():
        return 1

    from dotenv import load_dotenv

    env_path = _ensure_env_file()
    if env_path.exists():
        load_dotenv(dotenv_path=env_path, override=False)

    host = os.getenv("BACKEND_HOST", "127.0.0.1")
    port = os.getenv("BACKEND_PORT", "8000")
    health_url = f"http://{host}:{port}/api/health"

    print(f"[DocuPilot] Starting FastAPI backend on http://{host}:{port} ...")
    backend_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", host, "--port", str(port)],
        cwd=str(PROJECT_ROOT),
    )

    frontend_proc: subprocess.Popen | None = None
    try:
        if not _wait_for_backend(health_url, backend_proc):
            print("[DocuPilot] Backend failed to start cleanly. Check the output above or logs/docupilot.log.")
            return 1

        print("[DocuPilot] Backend is healthy!")
        print("[DocuPilot] Starting Streamlit frontend on http://localhost:8501 ...")
        frontend_proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                str(PROJECT_ROOT / "app.py"),
                "--server.port",
                "8501",
            ],
            cwd=str(PROJECT_ROOT),
        )
        return frontend_proc.wait()
    except KeyboardInterrupt:
        print("\n[DocuPilot] Shutting down...")
        return 0
    finally:
        for proc in (frontend_proc, backend_proc):
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
