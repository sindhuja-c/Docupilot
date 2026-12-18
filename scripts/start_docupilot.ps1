# DocuPilot PowerShell Launcher
# Launches FastAPI backend (port 8000) and Streamlit frontend (port 8501) using .venv.

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    Write-Host "Virtual environment not found at $VenvPython" -ForegroundColor Red
    Write-Host "Create it first with: python -m venv .venv" -ForegroundColor Yellow
    exit 1
}

Set-Location $ProjectRoot

Write-Host "Starting DocuPilot FastAPI Backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
$backendProcess = Start-Process -FilePath $VenvPython `
    -ArgumentList "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000" `
    -WorkingDirectory $ProjectRoot `
    -PassThru `
    -NoNewWindow

Start-Sleep -Seconds 2

Write-Host "Starting DocuPilot Streamlit Frontend on http://localhost:8501 ..." -ForegroundColor Green
try {
    & $VenvPython -m streamlit run app.py --server.port 8501
}
finally {
    if ($backendProcess -and -not $backendProcess.HasExited) {
        Write-Host "Stopping FastAPI Backend..." -ForegroundColor Yellow
        Stop-Process -Id $backendProcess.Id -Force -ErrorAction SilentlyContinue
    }
}
