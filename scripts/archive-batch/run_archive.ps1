# run_archive.ps1 - Resumable parallel batch driver: manifest.csv -> scanstitch -> per-frame work dirs.
# Originals are never written; all output goes under $WorkDir\<id>\.
param(
    [string]$WorkDir = 'D:\PROCESS_WORK',
    [int]$MaxJobs = 4,
    [string]$Exe = 'D:\target\release\scanstitch.exe',
    [string]$Ffmpeg = 'D:\ffmpeg.exe',
    [int]$LimitFrames = 0   # 0 = all; >0 = first N pending (for smoke runs)
)

$ErrorActionPreference = 'Continue'
$manifestPath = Join-Path $WorkDir 'manifest.csv'
$progressPath = Join-Path $WorkDir 'progress.csv'
$failuresPath = Join-Path $WorkDir 'failures.csv'
if (-not (Test-Path $manifestPath)) { throw "manifest not found: $manifestPath" }
if (-not (Test-Path $progressPath)) { 'timestamp,id,mode,attempt,exit,seconds,status,flags' | Out-File -Encoding utf8 $progressPath }
if (-not (Test-Path $failuresPath)) { 'id,src,mode,exit,reason' | Out-File -Encoding utf8 $failuresPath }

function Get-Report($dir) {
    $p = Join-Path $dir 'report.json'
    if (-not (Test-Path $p)) { return $null }
    try { return (Get-Content $p -Raw | ConvertFrom-Json) } catch { return $null }
}

function Test-ReportOk($report) {
    if ($null -eq $report -or $null -eq $report.phases -or $report.phases.Count -eq 0) { return $false }
    return [bool]$report.phases[-1].success
}

function Get-NegativeLike($report) {
    # positive-mode suitability inspection; $null when absent
    foreach ($ph in $report.phases) {
        $insp = $ph.metrics.positive_input_inspection
        if ($null -ne $insp) { return [bool]$insp.likely_negative_like }
    }
    return $null
}

function Invoke-PostProcess($dir) {
    # Drop the 32-bit master to save disk; salvaged full/thumb JPEGs are generated separately
    # by make_derivatives.py (which applies the publish salvage grade so ranking judges the
    # final look). Completion no longer depends on derivatives existing here.
    $master = Join-Path $dir 'master_scene_referred.tiff'
    if (Test-Path $master) { Remove-Item -Force $master }
    return $true
}

function Test-FrameComplete($dir) {
    if (-not (Test-Path (Join-Path $dir 'output.tiff'))) { return $false }
    return (Test-ReportOk (Get-Report $dir))
}

function Write-Progress2($id, $mode, $attempt, $exit, $seconds, $status, $flags) {
    "{0},{1},{2},{3},{4},{5:n0},{6},{7}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $id, $mode, $attempt, $exit, $seconds, $status, $flags |
        Add-Content -Encoding utf8 $progressPath
}

# ---- Build pending queue (resume-aware) ----
$manifest = Import-Csv $manifestPath
$queue = New-Object System.Collections.Queue
$doneCount = 0
foreach ($row in $manifest) {
    $dir = Join-Path $WorkDir $row.id
    if (Test-FrameComplete $dir) {
        $master = Join-Path $dir 'master_scene_referred.tiff'
        if (Test-Path $master) { Remove-Item -Force $master }
        $doneCount++
        continue
    }
    $queue.Enqueue(@{ row = $row; mode = $row.mode; attempt = 1 })
    if ($LimitFrames -gt 0 -and $queue.Count -ge $LimitFrames) { break }
}
Write-Host "Resume: $doneCount already complete; $($queue.Count) pending; $MaxJobs concurrent jobs."

# ---- Main scheduler loop ----
$running = New-Object System.Collections.ArrayList

function Start-Frame($item) {
    $dir = Join-Path $WorkDir $item.row.id
    if (Test-Path $dir) { Remove-Item -Recurse -Force $dir }
    New-Item -ItemType Directory -Force $dir | Out-Null
    # DNG camera raws carry 14-bit linear data; scanner TIFFs are 16-bit.
    $bits = if ($item.row.src -imatch '\.dng$') { '14' } else { '16' }
    $args = @("`"$($item.row.src)`"", "`"$($item.row.src)`"", '--force-no-stitch',
              '--input-mode', $item.mode, '--bit-depth', $bits, '--quality-mode', 'perfect',
              '-o', "`"$dir`"")
    $p = Start-Process -FilePath $Exe -ArgumentList $args -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $dir 'stdout.log') -RedirectStandardError (Join-Path $dir 'stderr.log')
    $null = $p.Handle  # cache handle so .ExitCode is retained after exit (Start-Process quirk)
    [void]$running.Add(@{ proc = $p; item = $item; dir = $dir; sw = [System.Diagnostics.Stopwatch]::StartNew() })
}

function Complete-Frame($slot) {
    $item = $slot.item; $row = $item.row; $dir = $slot.dir
    try { $exit = $slot.proc.ExitCode } catch { $exit = $null }
    $secs = $slot.sw.Elapsed.TotalSeconds
    $report = Get-Report $dir
    $flags = ''
    if ($item.attempt -eq 2) { $flags = "fallback_$($item.mode)" }

    # Success is judged by the artifact, not the exit code: a written output.tiff plus a
    # report whose final phase succeeded. (Start-Process ExitCode is unreliable here.)
    if ((Test-Path (Join-Path $dir 'output.tiff')) -and (Test-ReportOk $report)) {
        # Manifest modes are pilot-validated per roll (see classify_modes/apply_overrides), so we
        # trust them rather than re-flipping on the orange-mask probe, which misfires on
        # orange-faded positives (e.g. EUROPE) and dark negatives.
        [void](Invoke-PostProcess $dir)
        Write-Progress2 $row.id $item.mode $item.attempt $exit $secs 'ok' $flags
        return
    }

    # Hard failure. Modes are validated, so retry the SAME mode once (most hard failures are
    # transient OOM under parallel load), then give up. Never flip a validated mode to garbage.
    if ($item.attempt -eq 1) {
        Write-Progress2 $row.id $item.mode $item.attempt $exit $secs 'retry_same_mode' $flags
        $queue.Enqueue(@{ row = $row; mode = $item.mode; attempt = 2 })
    } else {
        Write-Progress2 $row.id $item.mode $item.attempt $exit $secs 'failed' $flags
        $err = ''
        $errLog = Join-Path $dir 'stderr.log'
        if (Test-Path $errLog) { $err = ((Get-Content $errLog -Tail 1) -replace ',', ';') }
        "$($row.id),$($row.src),$($item.mode),$exit,$err" | Add-Content -Encoding utf8 $failuresPath
    }
}

while ($queue.Count -gt 0 -or $running.Count -gt 0) {
    while ($running.Count -lt $MaxJobs -and $queue.Count -gt 0) {
        Start-Frame $queue.Dequeue()
    }
    Start-Sleep -Seconds 3
    for ($i = $running.Count - 1; $i -ge 0; $i--) {
        $slot = $running[$i]
        if ($slot.proc.HasExited) {
            $running.RemoveAt($i)
            Complete-Frame $slot
        }
    }
}

$okCount = (Import-Csv $progressPath | Where-Object status -eq 'ok').Count
$failCount = (Import-Csv $failuresPath).Count
Write-Host "Batch complete. ok=$okCount failures=$failCount (see $failuresPath)"
