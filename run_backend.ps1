# Start the FastAPI backend (Agent.md §2 — Windows/PowerShell, no .sh).
# Settings come from the repo-root .env (Agent.md §3 rule 9) — nothing hardcoded.
# Phase 4 will create backend/app/main.py; until then uvicorn will report it missing.

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# Load .env into this process (KEY=VALUE lines; comments/blank lines skipped).
$envFile = Join-Path $PSScriptRoot ".env"
if (Test-Path $envFile) {
    Get-Content $envFile | ForEach-Object {
        if ($_ -match '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$') {
            Set-Item -Path "env:$($matches[1])" -Value $matches[2].Trim()
        }
    }
}

$host_ = if ($env:BACKEND_HOST) { $env:BACKEND_HOST } else { "127.0.0.1" }
$port  = if ($env:BACKEND_PORT)  { $env:BACKEND_PORT }  else { "8000" }

Write-Host "Backend -> http://$($host_):$($port)  (docs at /docs)" -ForegroundColor Cyan
Set-Location (Join-Path $PSScriptRoot "backend")
uvicorn app.main:app --reload --host $host_ --port $port
