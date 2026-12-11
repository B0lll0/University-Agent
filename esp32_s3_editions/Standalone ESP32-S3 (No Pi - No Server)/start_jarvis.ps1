# One-Click Windows Launcher for Jarvis (Offline Edge AI Campus Assistant)
# Starts local Ollama (qwen2.5:1.5b + nomic-embed-text), Flask on port 5050, and opens Jarvis Kiosk.

$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPy = Join-Path $Root ".venv\Scripts\python.exe"

# Clear any proxy env vars so 127.0.0.1 loopback works cleanly
Remove-Item Env:HTTP_PROXY, Env:HTTPS_PROXY, Env:http_proxy, Env:https_proxy -ErrorAction SilentlyContinue
$env:NO_PROXY = "127.0.0.1,localhost"
$env:OLLAMA_KEEP_ALIVE = "60m"

# Auto-detect relocated Ollama models folder if present
if (-not $env:OLLAMA_MODELS -and (Test-Path "E:\MovedFromC\Ollama\models")) {
    $env:OLLAMA_MODELS = "E:\MovedFromC\Ollama\models"
}

# Start Ollama if not already listening on 11434
$ollamaUp = $false
try {
    $r = Invoke-WebRequest -Uri "http://127.0.0.1:11434/api/tags" -UseBasicParsing -TimeoutSec 2
    if ($r.StatusCode -eq 200) { $ollamaUp = $true }
} catch {}

if (-not $ollamaUp) {
    $ollamaExe = "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe"
    if (-not (Test-Path $ollamaExe)) { $ollamaExe = "ollama" }
    Write-Host "Starting local Ollama server..." -ForegroundColor Cyan
    Start-Process -FilePath $ollamaExe -ArgumentList "serve" -WindowStyle Minimized
    Start-Sleep -Seconds 3
}

# Verify offline Piper & Whisper voice models exist (downloads once if missing)
$missingVoice = (-not (Test-Path (Join-Path $Root "data\piper_voices\ar_JO-kareem-medium.onnx"))) -or (-not (Test-Path (Join-Path $Root "data\whisper_models\base\model.bin")))
if ($missingVoice) {
    Write-Host "Downloading offline Piper & Whisper voice models..." -ForegroundColor Yellow
    & $VenvPy (Join-Path $Root "scripts\setup_offline_models.py")
}

Write-Host "Launching Jarvis Offline Campus Guide at http://127.0.0.1:5050/edge ..." -ForegroundColor Green
Start-Process "http://127.0.0.1:5050/edge"
& $VenvPy (Join-Path $Root "app.py")
