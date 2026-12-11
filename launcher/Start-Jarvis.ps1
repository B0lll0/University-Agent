# Jarvis app button: starts the local AI (Ollama) and the kiosk server if they are
# not already running, and opens Jarvis in its own window (Edge app mode).
# When that window is closed, whatever this script started is stopped again.
# Started hidden by Jarvis.vbs, which is what the Desktop / Start menu shortcut runs.

$ErrorActionPreference = "Continue"
$here = $PSScriptRoot
$root = Split-Path -Parent $here
$logs = Join-Path $here "logs"
New-Item -ItemType Directory -Force $logs | Out-Null
$log = Join-Path $logs "launcher.log"
function Write-Log($msg) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg" | Out-File $log -Append -Encoding utf8 }

$OllamaPort = 11435
$AppPort = 5050
$AppUrl = "http://127.0.0.1:$AppPort/edge"

function Test-Port($port) {
    try {
        $c = New-Object System.Net.Sockets.TcpClient
        $ok = $c.ConnectAsync("127.0.0.1", $port).Wait(400)
        $c.Close()
        return $ok
    } catch { return $false }
}

$started = @()

# ---- 1. local AI (Ollama) on port 11435
if (-not (Test-Port $OllamaPort)) {
    $ollama = @(
        (Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"),
        (Get-Command ollama -ErrorAction SilentlyContinue).Source
    ) | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
    if ($ollama) {
        $env:OLLAMA_HOST = "127.0.0.1:$OllamaPort"   # models: Ollama's default folder (or OLLAMA_MODELS if set)
        $p = Start-Process $ollama -ArgumentList "serve" -WindowStyle Hidden -PassThru `
            -RedirectStandardOutput (Join-Path $logs "ollama.out.log") -RedirectStandardError (Join-Path $logs "ollama.err.log")
        $started += $p
        Write-Log "started Ollama (pid $($p.Id))"
    } else {
        Write-Log "Ollama not found - AI answers will fall back to prepared/RAG answers"
    }
} else { Write-Log "Ollama already running" }

# ---- 2. Jarvis server on port 5050
if (-not (Test-Port $AppPort)) {
    $env:OLLAMA_HOST = "127.0.0.1:$OllamaPort"
    $env:PYTHONIOENCODING = "utf-8"
    $py = Join-Path $root ".venv\Scripts\python.exe"
    $p = Start-Process $py -ArgumentList "`"$(Join-Path $root 'app.py')`"" -WorkingDirectory $root -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $logs "app.out.log") -RedirectStandardError (Join-Path $logs "app.err.log")
    $started += $p
    Write-Log "started Jarvis server (pid $($p.Id))"
} else { Write-Log "Jarvis server already running" }

# ---- 3. the Jarvis window (shows a loading screen until the server answers)
$edge = @(
    "${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe",
    "$env:ProgramFiles\Microsoft\Edge\Application\msedge.exe"
) | Where-Object { Test-Path $_ } | Select-Object -First 1
$loading = ([Uri](Join-Path $here "loading.html")).AbsoluteUri + "#" + [Uri]::EscapeDataString($AppUrl)

if ($edge) {
    $profileDir = Join-Path $here "edge-profile"   # own profile = own window process + remembered mic permission
    $edgeArgs = @(
        "--app=`"$loading`"", "--user-data-dir=`"$profileDir`"", "--window-size=1440,900",
        "--autoplay-policy=no-user-gesture-required", "--no-first-run", "--no-default-browser-check",
        "--allow-file-access-from-files"
    )
    $win = Start-Process $edge -ArgumentList $edgeArgs -PassThru
    Write-Log "opened Jarvis window (edge pid $($win.Id))"
    if ($started.Count) {
        # Wait until every Edge process using this profile has closed, then stop what we started.
        do {
            Start-Sleep -Seconds 2
            $alive = Get-CimInstance Win32_Process -Filter "Name='msedge.exe'" |
                Where-Object { $_.CommandLine -like "*$profileDir*" }
        } while ($alive)
        foreach ($p in $started) {
            if (-not $p.HasExited) {
                Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
                Write-Log "stopped pid $($p.Id)"
            }
        }
    }
} else {
    Write-Log "Edge not found - opening the default browser"
    Start-Process $loading
}
