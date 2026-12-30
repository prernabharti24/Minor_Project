# One-time setup for Qwen2.5-VL-3B building understanding on CPU (llama.cpp GGUF backend).
# Usage (from anywhere):
#   powershell -ExecutionPolicy Bypass -File backend/scripts/setup_qwen_gguf.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
python "$root\backend\scripts\setup_qwen_gguf.py"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "Qwen2.5-VL-3B GGUF backend installed under backend\models" -ForegroundColor Green
