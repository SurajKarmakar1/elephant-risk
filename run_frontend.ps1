# Start the Next.js frontend dev server (Agent.md §2 — Windows/PowerShell, no .sh).
# Frontend talks only to the FastAPI REST API (Agent.md §2 boundary rule).

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# Load .env into this process so the app can read BACKEND_* / FRONTEND_ORIGIN.
$envFile = Join-Path $PSScriptRoot ".env"
if (Test-Path $envFile) {
    Get-Content $envFile | ForEach-Object {
        if ($_ -match '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$') {
            Set-Item -Path "env:$($matches[1])" -Value $matches[2].Trim()
        }
    }
}

Write-Host "Frontend -> http://localhost:3000" -ForegroundColor Cyan
Set-Location (Join-Path $PSScriptRoot "frontend_hec")
npm.cmd run dev
