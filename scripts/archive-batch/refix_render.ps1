# refix_render.ps1 - re-render exemplar frames with the current scanstitch build for
# before/after verification. Renders into D:\PROCESS_WORK\refix\<id>; originals untouched.
param(
    [string]$WorkDir = 'D:\PROCESS_WORK\refix',
    [string]$Exe = 'D:\target\release\scanstitch.exe'
)
$ErrorActionPreference = 'Continue'

# id, src, mode  (mode = corrected mode where the manifest was wrong)
$frames = @(
    @{ id = 'F0309'; src = 'D:\ANALOGUE\BASEBALL1600\RAW\BASEBALLR07.tif';    mode = 'negative' },
    @{ id = 'F1584'; src = 'D:\ANALOGUE\LAKE\RAW\LAKE239.tif';                mode = 'negative' },
    @{ id = 'F2218'; src = 'D:\ANALOGUE\SCOTLAND\RAW\SCOTLAND46.tif';         mode = 'negative' },
    @{ id = 'F0038'; src = 'D:\ANALOGUE\21P\RAW\21PR09.tif';                  mode = 'negative' },
    @{ id = 'F2403'; src = 'D:\ANALOGUE\SLIDE\RVP10045.tif';                  mode = 'positive' },
    @{ id = 'F0985'; src = 'D:\ANALOGUE\EUROSLIDES\SCAN\EUROSLIDES15.tif';    mode = 'positive' },
    @{ id = 'F0257'; src = 'D:\ANALOGUE\BANFF\RAW\BANFF10.tif';               mode = 'negative' },
    @{ id = 'F0601'; src = 'D:\ANALOGUE\CHRISTMAS\CHRISTMAS001_VARIED_EXPOSURE.tif'; mode = 'positive' },
    @{ id = 'F2306'; src = 'D:\ANALOGUE\SLIDE\EIR10034.tif';                  mode = 'positive' },
    @{ id = 'F2987'; src = 'D:\ANALOGUE\WY25\RAW\WY25r34.tif';                mode = 'negative' }  # manifest said positive (wrong)
)

foreach ($f in $frames) {
    $dir = Join-Path $WorkDir $f.id
    if (Test-Path (Join-Path $dir 'review_srgb.png')) { Write-Host "skip $($f.id) (done)"; continue }
    if (-not (Test-Path $f.src)) { Write-Host "MISSING SRC: $($f.src)"; continue }
    New-Item -ItemType Directory -Force $dir | Out-Null
    $bits = if ($f.src -imatch '\.dng$') { '14' } else { '16' }
    Write-Host "render $($f.id) [$($f.mode)] $($f.src)"
    & $Exe $f.src $f.src --force-no-stitch --input-mode $f.mode --bit-depth $bits `
        --quality-mode perfect -o $dir *> (Join-Path $dir 'run.log')
    if (Test-Path (Join-Path $dir 'output.tiff')) { Write-Host "  ok" } else { Write-Host "  FAILED (see run.log)" }
}
Write-Host 'done'
