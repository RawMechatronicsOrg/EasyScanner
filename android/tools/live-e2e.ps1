<#
.SYNOPSIS
  The live end-to-end test: the app's own stream code (on the JVM, here on Windows) against
  the PC's own host program, easyscanner-host (in WSL), both ways of connecting.

.DESCRIPTION
  1. Builds easyscanner-host and the host crate's example live-e2e-film in WSL (release).
  2. Renders the film into android/app/build/live-e2e/film (about 9 s, 21 MB; -KeepFilm
     keeps one that is there): the engine's synthetic camera encoded by libx264 as a phone's
     encoder writes a stream, which stands in for the camera and MediaCodec.
  3. Runs LiveHostE2eTest (android/app/src/test/) with the settings it reads:
     EASYSCANNER_E2E_HOST (the host, run through wsl.exe), EASYSCANNER_E2E_FILM,
     EASYSCANNER_E2E_WSL, EASYSCANNER_E2E_PHONE_ADDR (the address WSL reaches Windows at:
     its default gateway under NAT networking, 127.0.0.1 when mirrored) and
     EASYSCANNER_E2E_OUT. Phone-led, the JVM connects to `serve` on 127.0.0.1 through WSL's
     localhost forwarding; hosted, `live` connects from WSL to the JVM's node.
  4. Prints what each way measured (report.json beside its captures, in
     android/app/build/live-e2e/out), and stops every host process the run left in WSL, by
     PID: each one's command line names the out folder. Each host also runs under
     `timeout`, so none outlives 10 minutes in any case.

  Changes nothing outside the worktree's build folders and WSL's cargo target folder: no
  firewall, network or WSL setting. Hosted needs Windows to let WSL reach java.exe.

.EXAMPLE
  .\live-e2e.ps1
  .\live-e2e.ps1 -KeepFilm -Tests 'com.rawmechatronics.easyscanner.LiveHostE2eTest.hosted*'
#>
param(
    [string]$Distro = 'Ubuntu-24.04',
    # the desktop OpenCV the host links to, in WSL
    [string]$OpenCv = '/opt/opencv-4.14.0',
    # cargo's target folder in WSL (on WSL's own disk: building on /mnt/d is slow)
    [string]$Target = '$HOME/target/e2e',
    [switch]$KeepFilm,
    [string]$Tests = 'com.rawmechatronics.easyscanner.LiveHostE2eTest',
    # where the host reaches this JVM; default: found from WSL's network
    [string]$PhoneAddr = ''
)
$ErrorActionPreference = 'Stop'

$Android = Split-Path $PSScriptRoot -Parent
$FilmDir = Join-Path $Android 'app\build\live-e2e\film'
$OutDir = Join-Path $Android 'app\build\live-e2e\out'

function ConvertTo-WslPath([string]$Path) {
    $full = [IO.Path]::GetFullPath($Path)
    '/mnt/' + $full.Substring(0, 1).ToLower() + $full.Substring(2).Replace('\', '/')
}

# a login shell's PATH carries Windows' (Anaconda's libraries among them): set it whole
$Setup = "export PATH=`$HOME/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin; " +
    "export PKG_CONFIG_PATH=$OpenCv/lib/pkgconfig; export LD_LIBRARY_PATH=$OpenCv/lib; export CARGO_TARGET_DIR=$Target"

function Invoke-Wsl([string]$Script) {
    # -e: the script reaches bash as it is, not through another shell first
    & wsl.exe -d $Distro -e bash -lc "$Setup; $Script"
    if ($LASTEXITCODE) { throw "WSL: '$Script' failed ($LASTEXITCODE)" }
}

$Core = ConvertTo-WslPath (Join-Path $Android 'core')
Write-Host '== building easyscanner-host and live-e2e-film in WSL'
Invoke-Wsl "cd '$Core' && cargo build --release -p easyscanner-host --bin easyscanner-host --example live-e2e-film"
$TargetDir = "$(& wsl.exe -d $Distro -e bash -lc "$Setup; echo `$CARGO_TARGET_DIR")".Trim()
$HostBin = "$TargetDir/release/easyscanner-host"

if ($KeepFilm -and (Test-Path (Join-Path $FilmDir 'film.json'))) {
    Write-Host "== the film in $FilmDir, kept"
} else {
    Write-Host "== rendering the film into $FilmDir"
    Invoke-Wsl "'$TargetDir/release/examples/live-e2e-film' '$(ConvertTo-WslPath $FilmDir)'"
}

if (-not $PhoneAddr) {
    $mode = "$(& wsl.exe -d $Distro -e sh -c 'wslinfo --networking-mode 2>/dev/null')".Trim()
    if ($mode -eq 'mirrored') {
        $PhoneAddr = '127.0.0.1'
    } else {
        # NAT: Windows is WSL's default gateway
        $PhoneAddr = ("$(& wsl.exe -d $Distro -e sh -c 'ip route show default')".Trim() -split '\s+')[2]
    }
}
Write-Host "== the host reaches the JVM at $PhoneAddr; the JVM reaches serve at 127.0.0.1"

$env:EASYSCANNER_E2E_HOST = "wsl.exe -d $Distro -e /usr/bin/env PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin " +
    "LD_LIBRARY_PATH=$OpenCv/lib /usr/bin/timeout -k 10 600 $HostBin"
$env:EASYSCANNER_E2E_FILM = $FilmDir
$env:EASYSCANNER_E2E_WSL = '1'
$env:EASYSCANNER_E2E_PHONE_ADDR = $PhoneAddr
$env:EASYSCANNER_E2E_OUT = $OutDir
if (-not $env:JAVA_HOME) { $env:JAVA_HOME = 'C:\Program Files\Android\Android Studio\jbr' }

$code = 1
Push-Location $Android
try {
    Write-Host "== $Tests"
    # --rerun: the settings above are no input Gradle knows of, so it would take the last result as up to date
    & .\gradlew.bat --console=plain :app:testDebugUnitTest --tests $Tests --rerun
    $code = $LASTEXITCODE
} finally {
    Pop-Location
    # whatever host the run left in WSL: its command line names the out folder
    $out = ConvertTo-WslPath $OutDir
    $left = @(& wsl.exe -d $Distro -e pgrep -f -- $out) | Where-Object { $_ -match '^\d+$' }
    if ($left.Count) {
        Write-Host "== stopping host processes left in WSL: $($left -join ', ')"
        & wsl.exe -d $Distro -e kill @left
    }
}

foreach ($r in Get-ChildItem $OutDir -Filter report.json -Recurse -ErrorAction SilentlyContinue) {
    $j = Get-Content $r.FullName -Raw | ConvertFrom-Json
    $s = $j.capture_stream
    $line = ("== {0}: {1} frames sent, {2} results back (age median {3} ms, p95 {4} ms); host: {5} received, {6} processed, " +
        "{7} key frames asked; poses rms {8} mm; replay events {9}, check {10}, poses worst {11} mm; {12}") -f
        $j.mode, $j.frames_sent, $j.results, $j.result_age_ms.median, $j.result_age_ms.p95, $s.frames_received,
        $s.frames_processed, $s.key_frames_asked, $j.poses.rms_mm, $j.replay.events_as_logged, $j.replay.check_as_logged,
        $j.replay.pose_worst_mm, $r.FullName
    Write-Host $line
}
Write-Host "== the JVM test report: $(Join-Path $Android 'app\build\reports\tests\testDebugUnitTest\index.html')"
exit $code
