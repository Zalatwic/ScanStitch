# refix_modes.ps1 - render mode-flip validation frames as NEGATIVE (manifest said positive).
param(
    [string]$WorkDir = 'D:\PROCESS_WORK\refix',
    [string]$Exe = 'D:\target\release\scanstitch.exe'
)
$ErrorActionPreference = 'Continue'
$frames = @(
    @{ id = 'F0962'; src = 'D:\ANALOGUE\EUROPE\RAW\EUROPE20.tif' },
    @{ id = 'F2048'; src = 'D:\ANALOGUE\OLD\0010.tif' },
    @{ id = 'F0685'; src = 'D:\ANALOGUE\CHRISTMAS\LOGAN045.tif' },
    @{ id = 'F1829'; src = 'D:\ANALOGUE\LOCAL\2024-05-21-0011.tif' }
)
foreach ($f in $frames) {
    $dir = Join-Path $WorkDir "$($f.id)_neg"
    if (Test-Path (Join-Path $dir 'review_srgb.png')) { Write-Host "skip $($f.id) (done)"; continue }
    if (-not (Test-Path $f.src)) { Write-Host "MISSING SRC: $($f.src)"; continue }
    New-Item -ItemType Directory -Force $dir | Out-Null
    Write-Host "render $($f.id) [negative] $($f.src)"
    & $Exe $f.src $f.src --force-no-stitch --input-mode negative --bit-depth 16 `
        --quality-mode perfect -o $dir *> (Join-Path $dir 'run.log')
    if (Test-Path (Join-Path $dir 'output.tiff')) { Write-Host "  ok" } else { Write-Host "  FAILED (see run.log)" }
}
Write-Host 'done'
