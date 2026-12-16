# pilot.ps1 - Smoke-test 5 representative frames before the full archive run.
$ErrorActionPreference = 'Continue'
$exe = 'D:\target\release\scanstitch.exe'
$pilotRoot = 'D:\PROCESS_WORK\pilot'
New-Item -ItemType Directory -Force $pilotRoot | Out-Null

$frames = @(
    @{ name = 'banff_raw';      src = 'D:\ANALOGUE\BANFF\RAW\BANFF00.tif';              mode = 'negative' },
    @{ name = 'home_loose';     src = 'D:\ANALOGUE\HOME\HOME029_VARIED_EXPOSURE.tif';   mode = 'negative' },
    @{ name = 'jackson_camera'; src = 'D:\ANALOGUE\JACKSON\TIFF\0000.tif';              mode = 'negative' },
    @{ name = 'euroslide_pos';  src = 'D:\ANALOGUE\EUROSLIDES\RAW\EUROSLIDESr00.tif';   mode = 'positive' },
    @{ name = 'scotland_raw';   src = 'D:\ANALOGUE\SCOTLAND\RAW\SCOTLAND00.tif';        mode = 'negative' }
)

foreach ($f in $frames) {
    $out = Join-Path $pilotRoot $f.name
    New-Item -ItemType Directory -Force $out | Out-Null
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    & $exe $f.src $f.src --force-no-stitch --input-mode $f.mode --bit-depth 16 --quality-mode perfect -o $out
    $code = $LASTEXITCODE
    $sw.Stop()
    "{0}`t exit={1}`t {2:n0}s" -f $f.name, $code, $sw.Elapsed.TotalSeconds | Tee-Object -Append (Join-Path $pilotRoot 'pilot_timing.log')
}
