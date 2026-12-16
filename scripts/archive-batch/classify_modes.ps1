# classify_modes.ps1 - Use the pipeline's own positive_input_probe to set per-frame mode.
# Runs --roll-inventory (no render) on every unique source dir in the manifest, reads
# positive_input_probe.likely_negative_like per stem, and rewrites manifest.csv mode column.
# Read-only on ANALOGUE; rewrites only manifest.csv (after backing it up).
param(
    [string]$WorkDir = 'D:\PROCESS_WORK',
    [string]$Exe = 'D:\target\release\scanstitch-validate.exe',
    [switch]$ValidateOnly,                 # classify but don't rewrite; print disagreements vs current mode
    [string[]]$OnlyDirs = @()              # limit to specific source dirs (for validation runs)
)
$ErrorActionPreference = 'Stop'
$manifestPath = Join-Path $WorkDir 'manifest.csv'
$manifest = Import-Csv $manifestPath
$invRoot = Join-Path $WorkDir 'inventory'
New-Item -ItemType Directory -Force $invRoot | Out-Null

# DNGs: the probe needs a positive-mode read; group every source by its parent dir.
$byDir = $manifest | Group-Object { Split-Path $_.src -Parent }
if ($OnlyDirs.Count) { $byDir = $byDir | Where-Object { $OnlyDirs -contains $_.Name } }
Write-Host "Classifying $($manifest.Count) frames across $($byDir.Count) source dirs ..."

$probe = @{}   # stem(lower) -> likely_negative_like
$i = 0
foreach ($g in $byDir) {
    $i++
    $dir = $g.Name
    $slug = ($dir -replace '[:\\/ ]', '_').TrimStart('_')
    $outDir = Join-Path $invRoot $slug
    $jsonPath = Join-Path $outDir 'roll-inventory.json'
    if (-not (Test-Path $jsonPath)) {
        & $Exe --roll-dir $dir --roll-inventory --input-mode positive --bit-depth 16 `
            --quiet --output-dir $outDir --summary-json $jsonPath 2>$null | Out-Null
    }
    if (-not (Test-Path $jsonPath)) { Write-Warning "no inventory for $dir"; continue }
    $j = Get-Content $jsonPath -Raw | ConvertFrom-Json
    foreach ($fr in $j.frames) {
        if ($null -ne $fr.positive_input_probe) {
            $probe[$fr.stem.ToLower()] = [bool]$fr.positive_input_probe.likely_negative_like
        }
    }
    Write-Host "  [$i/$($byDir.Count)] $dir -> $($j.frames.Count) frames"
}

# Apply: negative_like=true -> negative; false -> positive. Preserve VARIED_EXPOSURE/slide priors
# as a tie-break only when the probe is missing.
$flipped = 0; $missing = 0
foreach ($row in $manifest) {
    $stem = [System.IO.Path]::GetFileNameWithoutExtension($row.src).ToLower()
    if ($probe.ContainsKey($stem)) {
        $newMode = if ($probe[$stem]) { 'negative' } else { 'positive' }
        if ($newMode -ne $row.mode) { $flipped++; if ($ValidateOnly) { Write-Host "  FLIP $($row.id) $($row.src): $($row.mode) -> $newMode" } }
        if (-not $ValidateOnly) { $row.mode = $newMode }
    } else { $missing++ }
}
Write-Host "probe-classified: $($probe.Count) stems; manifest flips: $flipped; missing-probe: $missing"

if (-not $ValidateOnly) {
    Copy-Item $manifestPath (Join-Path $WorkDir 'manifest.premode.csv') -Force
    $manifest | Export-Csv -NoTypeInformation -Encoding UTF8 $manifestPath
    $manifest | Group-Object mode | ForEach-Object { Write-Host "  mode $($_.Name): $($_.Count)" }
}
