# Run from Windows PowerShell or PowerShell 7.
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\ops\windows-stack.ps1"

Invoke-StackAction {
    if (-not (Test-Path -LiteralPath $python)) { throw 'Run uv sync first.' }
    & docker desktop start --timeout 120
    if ($LASTEXITCODE -ne 0) { throw 'Start Docker Desktop and retry.' }
    Invoke-StackCompose up -d --wait --wait-timeout 120 @services

    foreach ($role in $hostsToManage.Keys) {
        if (Get-StackProcess $role) { continue }
        $port = if ($role -eq 'api') { 8000 } else { 19101 }
        $network = [System.Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties()
        if ($network.GetActiveTcpListeners().Port -contains $port) {
            throw "Port $port is already in use. Check the existing $role process."
        }
        $options = @{
            FilePath = $python
            ArgumentList = $hostsToManage[$role]
            WorkingDirectory = $projectRoot
            WindowStyle = 'Hidden'
            RedirectStandardError = "$logDir\$role.err.log"
            RedirectStandardOutput = "$logDir\$role.log"
        }
        Start-Process @options
    }

    $prom = 'http://' + (Invoke-StackCompose port prometheus 9090)
    $grafana = 'http://' + (Invoke-StackCompose port grafana 3000)
    $query = [uri]::EscapeDataString('redis_up{job="redis"} == 1 or cluster_healthy{job="garage"} == 1')
    $deadline = (Get-Date).AddSeconds(90)
    do {
        foreach ($role in $hostsToManage.Keys) {
            if (-not (Get-StackProcess $role)) { throw "Check $logDir\$role.err.log. The process exited." }
        }
        try {
            $api = Invoke-RestMethod 'http://127.0.0.1:8000/health' -TimeoutSec 3
            $dashboard = Invoke-RestMethod "$grafana/api/health" -TimeoutSec 3
            $targets = (Invoke-RestMethod "$prom/api/v1/targets" -TimeoutSec 3).data.activeTargets
            $healthy = @($targets | Where-Object health -eq 'up' | ForEach-Object { $_.labels.job })
            $missing = @('agent-api','agent-worker','garage','redis','prometheus') | Where-Object { $_ -notin $healthy }
            $backends = (Invoke-RestMethod "$prom/api/v1/query?query=$query" -TimeoutSec 3).data.result
            $reason = "Waiting for healthy Redis, Garage and scrape targets $missing. Check $prom/targets"
            if ($api.status -eq 'ok' -and $dashboard.database -eq 'ok' -and -not $missing -and $backends.Count -eq 2) {
                Write-Output "SATCI http://127.0.0.1:8000"
                Write-Output "Monitoring $grafana/d/agent-infrastructure/garage-and-redis"
                Write-Output "Prometheus $prom/targets"
                return
            }
        } catch {
            $reason = $_.Exception.Message
        }
        Start-Sleep -Seconds 2
    } while ((Get-Date) -lt $deadline)
    throw "Startup health check timed out. $reason"
}
