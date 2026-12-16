# append_dng_manifest.ps1 - Append camera-scan DNG originals (every *\RAW\*.dng under
# ANALOGUE) to the batch manifest. DNG won the tier A/B over the converted TIFFs, so the
# manifest must be built with -PreferDng first (which drops the sibling TIFF\<n>.tif rows).
# Read-only with respect to ANALOGUE; appends rows with ids continuing after the max existing id.
param(
    [string]$AnalogueRoot = 'D:\ANALOGUE',
    [string]$WorkDir = 'D:\PROCESS_WORK',
    [long]$MinSizeBytes = 5MB
)

$ErrorActionPreference = 'Stop'
$manifestPath = Join-Path $WorkDir 'manifest.csv'
if (-not (Test-Path $manifestPath)) { throw "manifest not found: $manifestPath" }

$existing = Import-Csv $manifestPath
if ($existing | Where-Object { $_.src -imatch '\.dng$' }) { throw 'manifest already contains DNG rows; refusing to double-append' }
$maxId = ($existing | ForEach-Object { [int]($_.id.Substring(1)) } | Measure-Object -Maximum).Maximum
Write-Host "Existing manifest: $($existing.Count) rows; max id F$('{0:0000}' -f $maxId)"

# All camera-scan DNGs live in *\RAW dirs; exclude the same derivative/tooling segments build_manifest skips.
$excludeSegments = @('TRASH','ERROR','SYNC','AUTODEV','SITEFILES','_TEMP','SCANSTITCH_OUTPUT','DEFAULT')
$files = Get-ChildItem $AnalogueRoot -Recurse -File -Filter *.dng | Where-Object {
    $_.Length -ge $MinSizeBytes -and
    -not (($_.FullName.Substring($AnalogueRoot.Length).TrimStart('\') -split '\\') | Where-Object { $excludeSegments -contains $_ })
} | Sort-Object FullName
Write-Host "DNG candidates: $($files.Count)"

$dropLog = New-Object System.Collections.Generic.List[string]
$seen = @{}
$i = $maxId
$rows = foreach ($f in $files) {
    $h = (Get-FileHash -Algorithm SHA256 -Path $f.FullName).Hash
    if ($seen.ContainsKey($h)) { $dropLog.Add("dup-of`t$($f.Name)`t$($seen[$h])"); continue }
    $seen[$h] = $f.Name
    $i++
    [pscustomobject]@{
        id = 'F{0:0000}' -f $i
        src = $f.FullName
        mode = 'negative'   # all DNG rolls are camera-scanned negatives
        size = $f.Length
        sha256 = $h
    }
}

$rows | Export-Csv -NoTypeInformation -Encoding UTF8 -Append $manifestPath
if ($dropLog.Count -gt 0) { $dropLog | Add-Content -Encoding utf8 (Join-Path $WorkDir 'dedupe.log') }
Write-Host "Appended $($rows.Count) DNG rows (F$('{0:0000}' -f ($maxId+1))..F$('{0:0000}' -f $i)); $($dropLog.Count) dups dropped. Manifest now $((Import-Csv $manifestPath).Count) rows."
