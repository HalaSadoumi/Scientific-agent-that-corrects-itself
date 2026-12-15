$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\ops\windows-stack.ps1"

Invoke-StackAction {
    $running = @(Invoke-StackCompose ps --status running --services)
    foreach ($role in $hostsToManage.Keys) {
        # Stop new submissions first, then let the worker drain the stream.
        if ($role -eq 'worker' -and 'redis' -in $running) {
            $deadline = (Get-Date).AddSeconds(60)
            while ([int](Invoke-StackCompose exec -T redis redis-cli XLEN ingestion:stream) -gt 0) {
                if ((Get-Date) -ge $deadline) {
                    throw 'The API is stopped. The worker is still processing jobs. Retry after the queue drains.'
                }
                Start-Sleep -Seconds 1
            }
        }
        foreach ($launcher in (Get-StackProcess $role)) {
            # Python on Windows starts a child interpreter from the venv launcher.
            $children = Get-CimInstance Win32_Process -Filter "ParentProcessId=$($launcher.ProcessId) AND Name='python.exe'"
            foreach ($child in $children) {
                if ($child.CommandLine.TrimEnd().EndsWith(" $($hostsToManage[$role])")) {
                    Stop-Process -Id $child.ProcessId
                }
            }
            $process = Get-Process -Id $launcher.ProcessId -ErrorAction SilentlyContinue
            if ($process -and -not $process.WaitForExit(2000)) { Stop-Process -InputObject $process }
        }
    }
    Invoke-StackCompose stop @services
    Write-Output 'SATCI stopped.'
}
