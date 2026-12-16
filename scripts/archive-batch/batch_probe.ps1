# Emits one space-separated status line: ok fail running freeRAM_GB freeDisk_GB total
$ErrorActionPreference = 'SilentlyContinue'
$rows = @()
if (Test-Path 'D:\PROCESS_WORK\progress.csv') { $rows = @(Import-Csv 'D:\PROCESS_WORK\progress.csv') }
$ok = @($rows | Where-Object { $_.status -eq 'ok' }).Count
$fail = @($rows | Where-Object { $_.status -like 'failed*' }).Count
$procs = @(Get-Process scanstitch -ErrorAction SilentlyContinue).Count
$os = Get-CimInstance Win32_OperatingSystem
$ram = [math]::Round($os.FreePhysicalMemory / 1MB, 1)
$disk = [math]::Round((Get-PSDrive D).Free / 1GB)
Write-Output "$ok $fail $procs $ram $disk"
