# Easy Scanner — Android app

A one-camera laser line scanner that runs entirely on the phone: the phone's
camera, a line laser rigidly mounted to it, and a ChArUco board as the world
anchor. It is a native port of an earlier desktop prototype (Python + OpenCV,
not part of this repository), which is why some file formats and tuning units
below are described as "the desktop prototype's".

The screen leads through the steps a scan needs — Board (pick the printed
board, confirm it in view; markers seen without corners say the settings do
not match the print), Focus (lock the lens where autofocus settled, or at the
saved calibration's focus), Camera, Laser plane, Scan, Saved — each one done
when its state holds (`Wizard.kt`: a confirmed board, a locked focus, a
calibration at that focus, a plane fitted with that calibration), so a step
whose prerequisite breaks comes back by itself. Settings → Expert mode shows
the four tool modes underneath instead:

| mode | does |
|------|------|
| **View** | ChArUco pose overlay (grid, outline, axes, working volume) + 6-DOF pose, reprojection RMS, pose-flip margin, focus |
| **Camera** | live intrinsics calibration from varied board views, solved in the background, gated on RMS and plausibility |
| **Laser** | laser-plane calibration: on-board stripes at varied tilts → RANSAC plane `n·X = d` (camera frame) |
| **Scan** | triangulate the stripe against the plane, keep points inside the working volume that pass the [scan gates](#scan-gates), accumulate in the board frame, confirm them by voxel consensus, export PLY; **Photos** takes posed full-resolution keyframes for the photogrammetry pass |

How the phone's position in the world is determined is deliberately left
open: today it is the ChArUco board pose (IPPE + temporal disambiguation),
produced in one place (`core/android/src/board.rs`) so another source can
replace it.

## Layout

```
android/
  app/                    Android app (Kotlin): Camera2, resolution governor, overlay, UI
  core/                   Rust workspace
    algo/                 pure Rust, host-testable: laser detector, geometry, plane fit,
                          stripe reconstruction, volume ROI, overlay geometry, focus,
                          point cloud + voxel consensus + PLY, config and calibration
                          file formats
    android/              cdylib libeasyscanner_core.so: OpenCV ChArUco + PnP +
                          calibrateCamera, the per-frame engine, JNI bridge
```

Data flow per frame, all on one processing thread:

```
Camera2 YUV_420_888 ──(direct ByteBuffers, no copy)──▶ nativeProcess
  luma plane wrapped as cv::Mat ─▶ CharucoDetector (tracking ROI) ─▶ solvePnPGeneric IPPE
  YUV planes ─▶ laser response inside the projected volume (rayon bands)
            ─▶ per-line peaks + centroids (+ peak mass) ─▶ chains ─▶ board-plane / laser-plane rays
  points in the working volume ─▶ frame gate (pose track, hysteresis) ─▶ point gate
            ─▶ kept points + frame number + camera centre ─▶ cloud + voxel grid
  ─▶ float[] header + layers ──▶ TripleBuffer ──▶ OverlayView (drawn in place) + HUD
```

## Voxel consensus

A frame with a bad board pose triangulates its whole stripe into the wrong
place, and nothing in that frame can tell. So a point counts only once
independent looks agree on it (`core/algo/src/voxel.rs`): the board frame is
cut into 3 mm voxels, and each voxel the cloud's points fall into keeps its
point and frame counts, the viewpoints it was seen from (directions from the
point to the camera centre, distinct when ≥ 8° apart) and the Welford mean
and covariance of its points. A voxel is **confirmed** when ≥ 3 frames and
≥ 8 points fell in it from ≥ 2 distinct viewpoints (each with ≥ 3 points of
its own) and its points lie within 0.6 mm RMS of their best-fit plane; one
seen from enough viewpoints but thicker than that is a **conflict** (the
looks disagree) and stays unconfirmed until agreeing observations outweigh
the stray ones. A slow pass from one place puts hundreds of points in a
voxel and still gives one viewpoint: it stays pending. Where only side-by-side
stripes cross a voxel, its thickness cannot tell a steep surface from two
disagreeing layers, and the 3 mm voxel itself is the tolerance. Every threshold, and
why it has its value, is documented on `VoxelCfg` (config section `voxel`;
a new voxel size applies from the next clear).

The cloud keeps every raw point with its voxel, so a voxel confirmed later
brings all its earlier points along, at full detail. **Every export writes
only the points of confirmed voxels**: the session's `laser.ply` and
`scan.ply` (checkpoints, Finish), the expert-mode Export, and so the cloud
`orbiter-recon` reads. While nothing is confirmed no cloud file is written.

Live, the cloud is drawn one dot per voxel (its points' mean), coloured by
level: **grey** pending (one viewpoint, too little evidence, or a conflict;
not saved), **amber** confirmed by two viewpoints, **lime** three, **green**
four or more — the same spot swept again from elsewhere moves up the ramp,
so the colours show where the scan still needs another look. Each level is
its own layer (kinds 13–16) with its own `Paint` and a dark rim, so the
overlay stays a plain Canvas `drawPoints`. The header's `CLOUD_POINTS` is the
confirmed count (what an export writes); `CLOUD_RAW` holds all points,
`VOXELS` / `VOXELS_CONFIRMED` / `VOXELS_CONFLICT` the grid and `CLOUD_FULL`
says points are being refused (6 M points or 500 k voxels); the HUD and the
Scan step show confirmed and pending counts.

## Performance design

- **No pixel copies or colour conversion.** ArUco runs on the luma plane wrapped
  in place. The laser response is computed straight from YUV: the desktop prototype's
  HSV `S·V/255` equals the chroma `max − min` of the clamped RGB, and its hue
  window reduces to integer comparisons, so there is no HSV pass. Chroma is
  upsampled with libjpeg's 9/3/3/1 triangle filter so the stripe centroid keeps
  sub-pixel precision (nearest-neighbour chroma would quantise it to 2-px
  blocks).
- **Only the working volume is scanned.** With a pose, the laser search covers
  the projected cube's convex hull, rasterised to row spans; rows run in
  parallel bands (rayon), allocation-free once warmed up.
- **Board tracking ROI.** After a hit the next search is a padded window around
  the board; a miss, a resolution switch, or every 15th frame falls back to the
  full frame. OpenCV's ArUco3 fast mode is available in Settings but **off by
  default**: it loses small boards outright (a 280-px board at 640x480 gave 0
  corners vs 46 without it), and small boards are exactly what the resolution
  governor produces.
- **Hardware preview.** The preview is a separate Camera2 stream composited by
  the GPU; the CPU only sees the analysis stream. It streams at the analysis
  size whenever the camera can: some HALs scale only to the largest stream and
  cut the smaller ones from its top-left corner (a Galaxy A23 gave a 640x480
  YUV that held 640x480 pixels of the 1440x1080 preview — the board and the
  laser landed in the wrong place on the overlay), so no stream may be larger
  than the analysis one. The photo JPEG stream does not have this effect.
- **Zero-copy results.** The core writes one `float[]` (header + layers in frame
  pixels) into a triple buffer; the overlay draws the floats directly with a
  single rotate/scale matrix.
- **Auto resolution.** `ResolutionGovernor` measures processing time per frame
  (p80 over 1 s windows) and remembers it per size. It steps down when p80
  exceeds 92 % of the frame budget (straight to the first size expected to fit
  in 80 %), and steps up when the larger size is remembered to fit in 85 % or,
  unmeasured, as a probe when the current size leaves real headroom (≤ 60 %).
  A failed probe is remembered for 60 s, so there is no oscillation. It measures
  rather than extrapolating "time ∝ pixels" because fixed per-frame costs make
  that badly pessimistic at small sizes. Only sizes with the sensor's aspect
  ratio that the camera can deliver at the target fps are candidates. It locks
  while the camera calibration collects views (one resolution per solve). A
  frame rate held back by the camera itself (long exposure) is reported, not
  "fixed" by shrinking.

## Scan gates

A laser point is the frame's board pose applied to a camera-frame point, so
one bad pose spoils every point of its frame at once, magnified by their
distance from the camera. The cloud therefore takes a frame's points only when
its pose is trustworthy, and of those only the ones that triangulate well —
at the cost of a slower point rate, never of a wrong point
(`core/algo/src/gate.rs`, config section `gate`; the defaults' reasons are in
its doc comments). The yardstick is the laser plane's own 0.35 mm rms on a
real phone: a gated error source should cost about as much, not more.

**Frame gate** (every frame, posed or not), the first failing check is the reason:

| check | default | why |
|---|---|---|
| corners | ≥ 12 (≤ 2/3 of the board's) | a planar pose from a handful of corners has a weak tilt; orbiter-native's `MIN_POSE_CORNERS` |
| reprojection RMS | ≤ 1.2 px | a sharp board fits 0.7–1.0 px on the A23 at every analysis size; stricter than photos (1.5), which recon still refines |
| IPPE margin | ≥ 3 | below 3 the board tracker calls the view ambiguous and may keep the worse-fitting branch for continuity; a pose without a margin (iterative PnP) is rejected too. Costs views within ~15–20° of looking straight down: tilt the phone |
| gyro vs board rotation | ≤ 1° | when an IMU source supplies it (none in this engine yet: the check is idle) |
| pose jump | ≤ 3 mm | the pose against a constant-velocity prediction from the posed frames of the last 250 ms (the pair of frames whose line explains the most of them, so a flipped frame in the history is outvoted), measured as the farthest any point of the working volume would move — max over its corners, which bounds every point inside. Catches single-frame flips and jitter that the 200 ms speed average smooths over |
| speed / turn | ≤ 50 mm/s, ≤ 10°/s | a rolling shutter reads the frame out over ~20 ms: 10 ms × 50 mm/s = 0.5 mm, and 0.1° at 300 mm is 0.5 mm |
| hysteresis | 5 frames | after any reject (a board loss included) the frame must pass 5 in a row before its points count: a pose coming back from a flip wobbles |

**Point gate** (each in-volume point of an accepted frame): range from the
camera 120–600 mm (inside the close focus the stripe is blurred; depth error
grows with the square of the range), the angle between the camera ray and the
laser plane ≥ 15° (the depth error grows as 1/sin of it: ×3.9 at 15°), and the
stripe peak's windowed mass ≥ 100 in the detector's 1920-px reference units
(twice the detector's own floor: the faint fringe of a stripe rests on a
couple of noisy pixels). `LaserDetector::masses()` gives the mass per point,
parallel to the points.

On screen, in-volume points the gates hold back are drawn **red** (the frame
was rejected) or **cyan** (the point was); yellow ones go into the cloud.
The HUD's `gate:` line says why a frame is held (`pose jumped`, `steadying
2/5`, …), the share of the last 30 frames accepted and the prediction jump;
the guided Scan step says it while scanning. The thresholds are editable in
Settings → Scan gates (expert mode).

## Calibration notes

- All analysis sizes share the sensor's aspect ratio, so Camera2 scales them
  from the same crop and a calibration taken at one size is **exact** at every
  other (pixel-centre scaling). The desktop prototype had to guess across the
  stills / video crop mismatch.
- Before calibration the core uses the vendor's `LENS_INTRINSIC_CALIBRATION`
  when the phone reports it, else focal length ÷ sensor width. A principal
  point far off the centre is taken as unset and replaced by the centre (the
  Galaxy A23 reports `[3125, 3125, 0, 0, 0]`).
- Video stabilisation, OIS and distortion correction are switched off when the
  camera allows it, so the image geometry stays fixed.
- Lock focus (Settings → Camera → Manual focus) before calibrating: the focal
  length breathes with focus. The focus is stored with the calibration and the
  HUD warns when it differs.
- Calibration files keep the desktop prototype's formats, in the app's files dir:
  `live_intrinsics.json` (plus `camera_id`, `focus_diopters`, `rms_px`) and
  `laser_plane.json` (plus `camera_id` and `k`, the camera model it was
  fitted with); a file taken with another camera is ignored, and a plane
  whose `k` is not the current calibration (or that has none, as the desktop
  prototype's) is kept but not used — the stripe rays it was fitted from
  changed with the camera model. Expert-mode Export writes the confirmed
  points (see Voxel consensus) to
  `/sdcard/Android/data/com.rawmechatronics.easyscanner/files/scans/scan_<time>.ply`
  (binary PLY, XYZ mm + RGB, Z up: the board frame turned 180° about its X
  axis and shifted by the board height, so the object stands on +Z over
  [0, W] × [0, H]; OpenCV's own board +Z points into the board); a copy goes to
  `Download/EasyScanner/` and the share sheet opens with it. The originals:

  ```
  adb pull /sdcard/Android/data/com.rawmechatronics.easyscanner/files/scans/
  ```

  Or keep a computer in sync: [`tools/pull-scans.ps1`](tools/pull-scans.ps1)
  copies new scans and photo sessions into `~\EasyScanner\{scans,sessions}`,
  over USB or, after `adb tcpip 5555`, over Wi-Fi (`-Watch` repeats every
  20 s). It never deletes anything on the phone.

## Viewing scans on the phone

The gallery button (top right, next to Settings) opens **Scans**: every session
in `files/sessions/` and every expert-mode export in `files/scans/`, newest
first, with its point count and photos. A scan opens on its cloud, OpenGL ES 2
points in their own colours (`scan.ply`, else `laser.ply`; clouds over 1.5 M
points are thinned by a stride): one finger orbits about the cloud's median,
two fingers zoom and pan, a double tap frames it again. The session's photos
sit under it; a tap shows one full screen, turned the way the preview showed
it, and taps on the right or left third step through them. `PlyCloud.kt` reads
any binary little-endian PLY, not only the engine's layout.

## Photo keyframes → dense mesh and texture

Every guided scan runs in a session (expert mode: **Scan → Photos ▶**); with
Settings → Photos → *Take photos during every scan* off it keeps only the
cloud. The scan's confirmed points go into the session as `laser.ply` (native
frame) and `scan.ply` (Z up) on every pause, whenever the app leaves the screen
(the session stays open and carries on after the resume) and on Finish,
which also copies the session to `Download/EasyScanner/<id>/` through
MediaStore (`SessionExport.kt`; an `exported.json` marker remembers it). A
session that never got there — the process was killed — is offered for
copying on the next start; a session is deleted only when nothing was
captured, or on Discard. In a session the phone takes a
full-resolution still on its own, either every N seconds or once the camera
has moved / turned far enough since the last one (Settings → Photos; long
press on the button takes one at the next steady frame). A due keyframe waits
while the board is out of view, the pose fits badly or rests on fewer than 12
corners, or the camera moves faster than the blur limits (measured over
200 ms, shown in the HUD). A still that fails (capture, disk, no pose at its
exposure) is retried after 3 s; five failures in a row close the session.

- **Exact pose.** The still is captured in one request with the preview and
  the analysis stream, so the analysis frame of the same exposure has the same
  sensor timestamp. `PoseTrack` (`core/algo/src/keyframe.rs`) keeps the last
  ~2 s of frames by timestamp: a still gets its own frame's ChArUco pose, or —
  when the processing thread skipped that frame — the pose interpolated
  between its neighbours (≤ 140 ms apart, slerp + straight centre; the row
  says `easyscanner:interpolated`). No board at the exposure → the still is
  dropped.
- **Same camera model.** JPEG sizes must have exactly the analysis stream's
  aspect (Camera2 crops each stream to its own aspect, so only an equal one is
  the same crop; a calibrated session refuses anything else), stills keep the
  raw sensor orientation, and focus / exposure / stabilisation-off are the
  stream's own, so the calibrated K scales to the still exactly. The
  resolution governor is locked for the session.
- **Format = orbiter-native's photo session** (`orbiter.native.photo_session.v1`,
  [`native/orbiter_native/photos.py`](https://github.com/RawMechatronicsOrg/Orbiter/blob/main/native/orbiter_native/photos.py)
  in [Orbiter](https://github.com/RawMechatronicsOrg/Orbiter)), written by `core/algo/src/photo_session.rs`
  into `/sdcard/Android/data/com.rawmechatronics.easyscanner/files/sessions/<yyyyMMdd-HHmmss>/`:

  ```
  session.json          board, frame, volume, one eye "left" with K at the photo size
  photos.jsonl          one row per photo: pose (board->camera, q_wxyz + t_mm), pose rms,
                        corners, sharpness, laser_on / pass_id, sensor timestamp
  photos/left_0001.jpg  the camera's JPEG
  laser.ply             the laser cloud's confirmed points, written when Photos is stopped
  frames.jsonl          EasyScanner's own diagnostics, one row per posed analysis frame:
                        ts_ns, corners, rms_px, margin, speed_mm_s, turn_deg_s, jump_mm,
                        jump_deg, imu_disagree_deg, verdict (accept or the reject reason),
                        good_run, stripe_px, in_volume, points {kept, frame_gated, too_near,
                        too_far, grazing, faint}, scanning; null = not measured
  ```

  Everything is in native's board frame: origin at the board centre, +Z out
  of the printed face, +Y up, mm (`geom::FaceOutFrame::centred`). The phone
  is a one-eyed rig (no extrinsics, `pose_gap_*` null). `laser_on` is false
  only when the detector is on and saw no stripe within ±1 s of the exposure;
  recon copies those photos verbatim and prefers them for the atlas, so turn
  the laser off by hand for a clean pass and keep the detector on.
  No `stripe/*.npz` sidecars: recon masks the stripe from the pixels instead
  (its documented fallback).

`frames.jsonl` is buffered and written about once a second (and on every
pause / checkpoint); orbiter-recon ignores it, and a session that captured
nothing is removed with it. `session.json`'s `params.gate` records the
thresholds the cloud was gated with.

So the reconstruction is Orbiter's own `orbiter-recon` (Path B in
[`native/docs/PHOTOGRAMMETRY.md`](https://github.com/RawMechatronicsOrg/Orbiter/blob/main/native/docs/PHOTOGRAMMETRY.md);
install it from [`native/`](https://github.com/RawMechatronicsOrg/Orbiter/tree/main/native)):

```
adb pull /sdcard/Android/data/com.rawmechatronics.easyscanner/files/sessions/<id> <dir>
orbiter-recon --session <dir> --mode texture-only   # Poisson mesh of laser.ply + mesh_texturer + GLB
orbiter-recon --session <dir> --mode dense          # + PatchMatch / fusion merged with the laser cloud
```

A session directory that already exists is never written into.
recon needs ≥ 1000 laser points and ≥ 20 selected photos (each seeing the
object fill ≥ 25 % of the frame from 150–500 mm; `views.SelectParams`), so
scan with the laser and take photos in the same session. Changing the board
or the camera, re-calibrating the camera, or (expert mode) leaving Scan mode
closes the session, its files kept.

## Toolchain

Built on Windows; the same steps work on Linux/macOS.

1. Android SDK (build-tools 36.1.0, platform 36) and **NDK 28.2.13676358**
   (`sdkmanager "ndk;28.2.13676358"`), JDK 17+ (Android Studio's `jbr`).
2. Rust ≥ 1.88 with the Android targets:
   `rustup target add aarch64-linux-android x86_64-linux-android`.
3. **libclang** for the `opencv` crate's binding generator. The NDK does not
   ship it; the `libclang` wheel from PyPI does:
   `python -m pip download libclang==18.1.1 --no-deps --only-binary :all: --platform win_amd64`,
   unzip it, and point `local.properties` at `…/platlib/clang/native`:

   ```properties
   sdk.dir=C\:/Users/<you>/AppData/Local/Android/Sdk
   libclang.dir=C\:/path/to/libclang/native
   ```

   (`LIBCLANG_PATH` works too.)

OpenCV itself comes from Maven (`org.opencv:opencv:4.14.0`): Gradle packages its
`libopencv_java4.so`, and the `cargoBuild-<abi>` tasks extract the AAR's prefab
headers for cargo to link against the same library. The Rust build is wired
into `preBuild`:

```
gradlew assembleDebug        # or assembleRelease (signed with the debug key)
gradlew testDebugUnitTest    # Kotlin governor tests
cd core && cargo test -p scan-algo   # Rust algorithm tests (host)
```

The engine's end-to-end tests (`core/android/src/e2e_tests.rs`) render ChArUco
frames from a known pose and laser plane, push them through the engine as YUV
and check the recovered pose, intrinsics and plane. They need OpenCV, so they
run on a device or emulator: build the test binary with the same environment
the Gradle task sets (`cargo test --release --target x86_64-linux-android -p
easyscanner-core --no-run`), then

```
adb push <test binary> /data/local/tmp/es/e2e
adb push app/build/opencv-prefab/libs/android.x86_64/libopencv_java4.so /data/local/tmp/es/
adb push <ndk>/toolchains/llvm/prebuilt/<host>/sysroot/usr/lib/x86_64-linux-android/libc++_shared.so /data/local/tmp/es/
adb shell "cd /data/local/tmp/es && LD_LIBRARY_PATH=. ./e2e --test-threads=1 --nocapture"
```

On the emulator (x86_64, 1280x960): camera position within 0.07–1.3 mm at
~500 mm, reprojection 0.04–0.27 px; a calibration started 8 % off converges to
fx within 0.01 % (rms 0.13 px, ~2 s); the laser plane comes back within
0.005° / 0.01 mm; tracking survives a 1280→640 switch; a `cv::Exception`
surfaces as an `Err` (the opencv wrapper shares `libc++_shared` with
`libopencv_java4.so`).

`easyscanner.abis` in `gradle.properties` selects the ABIs (default
`arm64-v8a`; add `x86_64` for the emulator).

Toolchain gotchas found on the way: the binding generator asks `CLANG_PATH` for
the system include order, so it must be the NDK's `<triple>29-clang++` wrapper
(a host clang puts its builtin headers ahead of libc++ and parsing fails);
`clang-sys` needs the `clang-runtime` feature with a DLL-only libclang; and
`OPENCV_CLANG_ARGS` is shell-split, so Windows paths are passed with forward
slashes.

## Status

- Ported: board detection + pose, live intrinsics calibration, laser detection,
  on-board reconstruction, laser-plane calibration, plane triangulation +
  volume classification, cloud accumulation + PLY export, overlay, HUD.
- Scan gates (frame + point, `gate.rs`) and the per-frame `frames.jsonl`:
  host tests pass; the engine e2e test (a steady pose accepted after the
  hysteresis, a 40 mm one-frame jump rejected, the rows logged) is built but
  not yet run on a device. The thresholds are reasoned from the error budget,
  not yet tuned on a phone's `frames.jsonl`.
- Voxel consensus (above): host-tested on synthetic scans (a slow one-place
  pass confirms nothing, a 4 mm ghost frame is never exported, 0.35 mm
  scatter raises no conflicts, nor did 0.5 mm in a trial); not yet run on a
  phone.
- Added beyond the desktop prototype: posed photo keyframes in orbiter-native's session
  format (above). Verified: engine e2e on the emulator (still pose 0.2 mm /
  0.02° from truth), orbiter-recon's `write_sparse` accepts a synthetic
  session (all 36 photos selected, laser seeds tracked); the still capture
  itself still needs a run on a real phone.
- On a real phone (2026-10-19): camera calibration, laser-plane calibration
  (rms 0.35 mm) and a scan exported as PLY (254 k points) — screenshots in the
  [main README](../README.md#first-scan-on-a-real-phone).
- The engine e2e tests on that phone (arm64, `--target aarch64-linux-android`,
  2026-10-29): 7/7 — camera within 1.3 mm, reprojection 0.27 px, a
  calibration from 8 % off back to fx 999.99 of 1000 in 10 s, the laser
  plane within 0.005°, a still's pose 0.21 mm / 0.02° from truth.
- Galaxy A23 (SM-A236B, 2026-10-28): the board pose holds at 1440x1080,
  960x720 and 640x480 (57–61 corners, 0.7–1.0 px, the camera position agrees
  within 1 mm across sizes) with the two HAL workarounds above. Keep ArUco3
  off there: it finds 56 corners at 1440x1080 and none at 960x720 or below.
- Not ported: the off-frame virtual margin, PNG snapshots (use the phone's
  screenshot), the Orbiter `orbiter_state.json` lookup (board parameters live in
  Settings; the default is 8x8, 45 mm squares, 33.3 mm markers, DICT_5X5_100).
- Laser colour in the cloud is sampled at the laser pixel (tinted), as in
  the desktop prototype.
