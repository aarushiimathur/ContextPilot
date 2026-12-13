param(
    [int]$ApiPort = 8000,
    [int]$WebPort = 5173,
    [string]$Python = "python",
    [switch]$Offline
)

$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ui = Join-Path $repo "frontend"
$logs = Join-Path $repo ".contextpilot"
$pythonPath = (Get-Command $Python -CommandType Application).Source
$node = (Get-Command node -CommandType Application).Source
if (-not (Test-Path -LiteralPath (Join-Path $ui "node_modules/vite/bin/vite.js"))) {
    throw "Install frontend dependencies with npm.cmd ci in the frontend directory first."
}
New-Item -ItemType Directory -Path $logs -Force | Out-Null
$env:CONTEXTPILOT_HOST = "127.0.0.1"
$env:CONTEXTPILOT_PORT = "$ApiPort"
$env:CONTEXTPILOT_API_PROXY = "http://127.0.0.1:$ApiPort"
if ($Offline) { $env:HF_HUB_OFFLINE = "1" }
$backend = $null
$frontend = $null
try {
    $backendArgs = @{
        FilePath = $pythonPath
        ArgumentList = @("-m", "contextpilot.api")
        WorkingDirectory = $repo
        RedirectStandardOutput = (Join-Path $logs "backend.log")
        RedirectStandardError = (Join-Path $logs "backend-error.log")
        WindowStyle = "Hidden"
        PassThru = $true
    }
    $frontendArgs = @{
        FilePath = $node
        ArgumentList = @("node_modules/vite/bin/vite.js", "--host", "127.0.0.1", "--port", "$WebPort", "--strictPort")
        WorkingDirectory = $ui
        RedirectStandardOutput = (Join-Path $logs "frontend.log")
        RedirectStandardError = (Join-Path $logs "frontend-error.log")
        WindowStyle = "Hidden"
        PassThru = $true
    }
    $backend = Start-Process @backendArgs
    $frontend = Start-Process @frontendArgs
    $deadline = (Get-Date).AddSeconds(90)
    $ready = $false
    do {
        if ($backend.HasExited -or $frontend.HasExited) { throw "A development service stopped. Check .contextpilot logs." }
        try {
            Invoke-WebRequest -Uri "http://127.0.0.1:$ApiPort/health" -UseBasicParsing -TimeoutSec 2 | Out-Null
            Invoke-WebRequest -Uri "http://127.0.0.1:$WebPort/" -UseBasicParsing -TimeoutSec 2 | Out-Null
            $ready = $true
        }
        catch { Start-Sleep -Milliseconds 700 }
    } until ($ready -or (Get-Date) -ge $deadline)
    if (-not $ready) { throw "The application did not become ready. Check .contextpilot logs." }
    Write-Host "Dashboard http://127.0.0.1:$WebPort"
    Write-Host "Swagger UI http://127.0.0.1:$ApiPort/docs"
    Write-Host "Use Ctrl+C to stop both services. Logs are in .contextpilot."
    while (-not $backend.HasExited -and -not $frontend.HasExited) { Start-Sleep -Seconds 1 }
    throw "A development service stopped. Check .contextpilot logs."
}
finally {
    if ($frontend -and -not $frontend.HasExited) { Stop-Process -Id $frontend.Id }
    if ($backend -and -not $backend.HasExited) { Stop-Process -Id $backend.Id }
}
