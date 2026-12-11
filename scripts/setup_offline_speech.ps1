# One-time download of the offline speech tools for Windows (run from the repo root):
#   powershell -ExecutionPolicy Bypass -File scripts\setup_offline_speech.ps1
# After this, NO internet is needed: Whisper.cpp (speech-to-text) and Piper (text-to-speech)
# run entirely on this computer. Anything already downloaded is skipped, so it is safe to re-run.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$root = Split-Path $PSScriptRoot -Parent
$dl = Join-Path $root '_downloads'
New-Item -ItemType Directory -Force $dl, "$root\tools\whisper", "$root\tools\models", "$root\tools\voices" | Out-Null

Write-Host '[1/4] Whisper.cpp (speech-to-text engine, OpenBLAS accelerated CPU build)'
if (-not (Get-ChildItem "$root\tools\whisper" -Recurse -Filter 'whisper-server.exe' -ErrorAction SilentlyContinue)) {
  Invoke-WebRequest 'https://github.com/ggml-org/whisper.cpp/releases/download/b5907/whisper-blas-bin-x64.zip' -OutFile "$dl\whisper-blas-bin-x64.zip"
  Expand-Archive "$dl\whisper-blas-bin-x64.zip" "$root\tools\whisper" -Force
}

Write-Host '[2/4] Whisper models: base (142 MB, English), tiny (75 MB, wake word), small-q8_0 (252 MB, lossless 8-bit Arabic)'
foreach ($m in 'ggml-base.bin', 'ggml-tiny.bin', 'ggml-small-q8_0.bin') {
  if (-not (Test-Path "$root\tools\models\$m")) {
    Write-Host "      downloading $m"
    Invoke-WebRequest "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/$m" -OutFile "$root\tools\models\$m.part"
    Move-Item "$root\tools\models\$m.part" "$root\tools\models\$m" -Force
  }
}

Write-Host '[3/4] Piper (neural text-to-speech engine)'
if (-not (Test-Path "$root\tools\piper\piper.exe")) {
  Invoke-WebRequest 'https://github.com/rhasspy/piper/releases/download/2023.11.14-2/piper_windows_amd64.zip' -OutFile "$dl\piper_windows_amd64.zip"
  Expand-Archive "$dl\piper_windows_amd64.zip" "$root\tools" -Force
}

Write-Host '[4/4] Piper English voice (en_US ryan, male; Egyptian Arabic uses Nile-XTTS Damien Black)'
foreach ($v in 'en/en_US/ryan/medium/en_US-ryan-medium') {
  $n = Split-Path $v -Leaf
  foreach ($ext in '.onnx', '.onnx.json') {
    if (-not (Test-Path "$root\tools\voices\$n$ext")) {
      Invoke-WebRequest "https://huggingface.co/rhasspy/piper-voices/resolve/main/$v$ext" -OutFile "$root\tools\voices\$n$ext"
    }
  }
}
Write-Host 'Done. Offline speech tools are in tools\ (Whisper.cpp + Piper).'
