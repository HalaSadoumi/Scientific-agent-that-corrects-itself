# Shared by start.ps1 and stop.ps1. Scope host processes to this checkout.
$projectRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $projectRoot '.venv\Scripts\python.exe'
$services = @('garage', 'redis', 'redis-exporter', 'prometheus', 'grafana', 'searxng', 'n8n')
$hostsToManage = [ordered]@{
    api = '-m uvicorn agent.api.main:app --host 127.0.0.1 --port 8000'
    worker = '-m agent.ingestion.worker'
}

function Invoke-StackCompose {
    & docker compose --project-directory $projectRoot --profile mlops @args
    if ($LASTEXITCODE -ne 0) { throw "Docker Compose failed: $args" }
}

function Get-StackProcess([string]$role) {
    $arguments = $hostsToManage[$role]
    Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object {
        # Windows PowerShell 5 appends a space to the process command line.
        $_.ExecutablePath -eq $python -and $_.CommandLine.TrimEnd().EndsWith(" $arguments")
    }
}

function Invoke-StackAction([scriptblock]$action) {
    $logDir = Join-Path $projectRoot 'data\logs'
    New-Item -ItemType Directory -Path $logDir -Force | Out-Null
    $lock = [System.IO.File]::Open((Join-Path $logDir 'stack.lock'), 'OpenOrCreate', 'Write', 'None')
    Push-Location -LiteralPath $projectRoot
    try {
        & $action
    } finally {
        Pop-Location
        $lock.Dispose()
    }
}
