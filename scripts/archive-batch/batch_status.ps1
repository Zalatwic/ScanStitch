# batch_status.ps1 - one-line batch progress summary for monitoring.
$ErrorActionPreference = 'SilentlyContinue'
$work = 'D:\PROCESS_WORK'
$rows = @()
if (Test-Path "$work\progress.csv") { $rows = @(Import-Csv "$work\progress.csv") }
$ok = @($rows | Where-Object status -eq 'ok').Count
$retry = @($rows | Where-Object status -like 'retry*').Count
$failed = @($rows | Where-Object { $_.status -like 'failed*' -or $_.status -eq 'ok_no_derivatives' }).Count
$manifestTotal = (Get-Content "$work\manifest.csv" | Measure-Object -Line).Lines - 1
$free = [math]::Round((Get-PSDrive D).Free/1GB)
$os = Get-CimInstance Win32_OperatingSystem
$freeRam = [math]::Round($os.FreePhysicalMemory/1MB, 1)
$procs = @(Get-Process scanstitch -ErrorAction SilentlyContinue).Count
# Rate from the last 40 ok/failed events
$recent = @($rows | Where-Object { $_.status -eq 'ok' -or $_.status -like 'failed*' } | Select-Object -Last 40)
$eta = ''
if ($recent.Count -ge 8) {
    $t0 = [datetime]$recent[0].timestamp; $t1 = [datetime]$recent[-1].timestamp
    $span = ($t1 - $t0).TotalSeconds
    if ($span -gt 0) {
        $rate = ($recent.Count - 1) / $span * 3600
        $remaining = $manifestTotal - $ok - $failed
        if ($rate -gt 0) { $eta = ' rate={0:n0}/h etaH={1:n1}' -f $rate, ($remaining / $rate) }
    }
}
"batch ok=$ok/$manifestTotal retry=$retry failed=$failed running=$procs freeGB=$free freeRAM=${freeRam}GB$eta"
if ($free -lt 300) { "ALERT: disk below 300GB" }
if ($freeRam -lt 3) { "ALERT: free RAM ${freeRam}GB" }
