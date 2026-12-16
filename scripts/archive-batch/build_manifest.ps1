# build_manifest.ps1 - Inventory original scans in ANALOGUE, dedupe, emit manifest for batch processing.
# Read-only with respect to ANALOGUE; writes only to $WorkDir.
param(
    [string]$AnalogueRoot = 'D:\ANALOGUE',
    [string]$WorkDir = 'D:\PROCESS_WORK',
    [long]$MinSizeBytes = 5MB,
    [switch]$PreferDng   # drop TIFF\<n>.tif when sibling RAW\RAW_<n>.dng exists (DNG rows appended separately)
)

$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force $WorkDir | Out-Null

# Folders that never contain originals worth processing (derivatives, tooling, discards).
$excludeSegments = @(
    'TRASH','ERROR','SYNC','AUTODEV','SITEFILES','_TEMP','SCANSTITCH_OUTPUT','DEFAULT',
    'NIKON','1080P','280T','EDITED','chemvert','LIGHTROOM','TORRENT','4K','__pycache__'
)

# Top-level roll folders that are positive (slide) film. Anything with SLIDE in the path also counts.
# BIRDING is the positive reference roll from docs/image-quality-workflow.md.
$positiveRolls = @('EUROSLIDES','THINSLIDES','SLIDE','SLIDEBANFF','SLIDECREEK','EIR','BIRDING')

Write-Host "Scanning $AnalogueRoot ..."
$all = Get-ChildItem $AnalogueRoot -Recurse -File |
    Where-Object { $_.Extension -match '^\.tiff?$' -and $_.Length -ge $MinSizeBytes }

$candidates = @()
$dropLog = New-Object System.Collections.Generic.List[string]

# Collapse RAW-tier suffix variants for SCAN<->RAW matching: strip every r/R/+ from the
# base name (applied to BOTH sides, so legitimate r's cancel out: FIRSTROLL00 still matches).
function Get-NormalizedKey([string]$baseName) {
    return ($baseName -replace '[rR\+]', '').ToLowerInvariant()
}
$rawKeyCache = @{}

foreach ($f in $all) {
    $rel = $f.FullName.Substring($AnalogueRoot.Length).TrimStart('\')
    $segments = $rel -split '\\'
    $dirSegments = $segments[0..([Math]::Max($segments.Count - 2, 0))]

    $excluded = $false
    foreach ($seg in $dirSegments) {
        if ($excludeSegments -contains $seg) { $excluded = $true; break }
    }
    if ($excluded) { $dropLog.Add("excluded-dir`t$rel"); continue }

    # Prefer RAW tier: drop SCAN\name.tif when sibling RAW\name.tif exists.
    # Names are also compared with r/R/+ stripped, because several rolls suffix the RAW
    # tier (21PR00 vs 21P00, WY25r00 vs WY2500, BASEBALL00r+ vs BASEBALL00, ...).
    if ($f.Directory.Name -ieq 'SCAN') {
        $rawDir = Join-Path $f.Directory.Parent.FullName 'RAW'
        $rawSibling = Join-Path $rawDir $f.Name
        if (Test-Path $rawSibling) { $dropLog.Add("scan-has-raw`t$rel"); continue }
        if (Test-Path $rawDir) {
            if (-not $rawKeyCache.ContainsKey($rawDir)) {
                $set = @{}
                Get-ChildItem $rawDir -File | Where-Object { $_.Extension -match '^\.tiff?$' } |
                    ForEach-Object { $set[(Get-NormalizedKey $_.BaseName)] = $true }
                $rawKeyCache[$rawDir] = $set
            }
            if ($rawKeyCache[$rawDir].ContainsKey((Get-NormalizedKey $f.BaseName))) {
                $dropLog.Add("scan-has-raw-suffix`t$rel"); continue
            }
        }
    }

    # Prefer RAW tier for camera scans: drop TIFF\<n>.tif when sibling RAW\RAW_<n>.tif
    # exists (always), or RAW\RAW_<n>.dng (only with -PreferDng; DNGs are appended separately).
    if ($f.Directory.Name -ieq 'TIFF') {
        $rawDir = Join-Path $f.Directory.Parent.FullName 'RAW'
        if (Test-Path (Join-Path $rawDir ("RAW_" + $f.Name))) { $dropLog.Add("tiff-has-raw`t$rel"); continue }
        if ($PreferDng -and (Test-Path (Join-Path $rawDir ("RAW_" + $f.BaseName + ".dng")))) {
            $dropLog.Add("tiff-has-dng`t$rel"); continue
        }
    }

    # Input mode: positive for slide rolls and for VueScan already-inverted rescans
    # (every *_VARIED_EXPOSURE file is an already-positive image; verified 2026-06-05).
    $topFolder = $segments[0]
    $mode = 'negative'
    if (($positiveRolls -contains $topFolder) -or ($rel -imatch 'SLIDE') -or
        ($f.BaseName -imatch '_VARIED_EXPOSURE$')) { $mode = 'positive' }

    $candidates += [pscustomobject]@{ src = $f.FullName; rel = $rel; size = $f.Length; mode = $mode }
}

Write-Host "Candidates after exclusion rules: $($candidates.Count)"

# Content dedupe: SHA-256 only within identical-size groups; first occurrence (sorted path) wins.
$kept = New-Object System.Collections.Generic.List[object]
$sizeGroups = $candidates | Group-Object size
foreach ($g in $sizeGroups) {
    if ($g.Count -eq 1) {
        $g.Group[0] | Add-Member -NotePropertyName sha256 -NotePropertyValue '' -PassThru | ForEach-Object { $kept.Add($_) }
        continue
    }
    $seen = @{}
    foreach ($c in ($g.Group | Sort-Object rel)) {
        $h = (Get-FileHash -Algorithm SHA256 -Path $c.src).Hash
        if ($seen.ContainsKey($h)) {
            $dropLog.Add("dup-of`t$($c.rel)`t$($seen[$h])")
        } else {
            $seen[$h] = $c.rel
            $c | Add-Member -NotePropertyName sha256 -NotePropertyValue $h -PassThru | ForEach-Object { $kept.Add($_) }
        }
    }
}

# Stable ids sorted by relative path.
$sorted = $kept | Sort-Object rel
$i = 0
$manifest = foreach ($c in $sorted) {
    $i++
    [pscustomobject]@{
        id = 'F{0:0000}' -f $i
        src = $c.src
        mode = $c.mode
        size = $c.size
        sha256 = $c.sha256
    }
}

$manifestPath = Join-Path $WorkDir 'manifest.csv'
$manifest | Export-Csv -NoTypeInformation -Encoding UTF8 $manifestPath
$dropLog | Out-File -Encoding utf8 (Join-Path $WorkDir 'dedupe.log')

Write-Host "Manifest: $manifestPath  ($($manifest.Count) frames; $($dropLog.Count) dropped entries logged)"
$manifest | Group-Object mode | ForEach-Object { Write-Host "  mode $($_.Name): $($_.Count)" }
