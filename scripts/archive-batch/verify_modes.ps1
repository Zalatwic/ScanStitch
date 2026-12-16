# verify_modes.ps1 - render one representative frame per source dir in a chosen mode,
# so the result contact sheet reveals true negatives (recognizable) vs already-positives
# fed to the wrong mode (psychedelic). Writes to PROCESS_WORK\modeverify\<slug>.
param([string]$Mode = 'negative', [string[]]$Dirs)
$ErrorActionPreference = 'Continue'
$exe = 'D:\target\release\scanstitch-validate.exe'
$root = "D:\PROCESS_WORK\modeverify\$Mode"
New-Item -ItemType Directory -Force $root | Out-Null
$m = Import-Csv D:\PROCESS_WORK\manifest.csv

foreach ($d in $Dirs) {
    $first = ($m | Where-Object { (Split-Path $_.src -Parent) -eq $d } | Select-Object -First 1)
    if (-not $first) { Write-Host "no frame for $d"; continue }
    $stem = [System.IO.Path]::GetFileNameWithoutExtension($first.src)
    $slug = ($d -replace '[:\\/ ]', '_').TrimStart('_')
    $out = Join-Path $root $slug
    $bits = if ($first.src -imatch '\.dng$') { '14' } else { '16' }
    & $exe --roll-dir $d --roll-suite --roll-suite-frame $stem --input-mode $Mode `
        --bit-depth $bits --quality-mode balanced --output-dir $out `
        --summary-json (Join-Path $out 'suite.json') --quiet 2>$null | Out-Null
    "{0}`t{1}`texit={2}" -f $slug, $stem, $LASTEXITCODE
}
