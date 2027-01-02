# Easy Scanner — Android app

A one-camera laser line scanner that runs entirely on the phone: the phone's
camera, a line laser rigidly mounted to it, and a ChArUco board as the world
anchor. It is a native port of an earlier desktop prototype (Python + OpenCV,
not part of this repository), which is why some file formats and tuning units
below are described as "the desktop prototype's".

The screen leads through a scan one step at a time, and calibration and
scanning never share it. **Every launch calibrates afresh** before it may
scan (`Wizard.kt`; nothing carries over from an earlier launch):

1. **Board**: pick the printed board, confirm it in view (markers seen
   without corners say the settings do not match the print).
2. **Focus**: the lens starts on autofocus; lock it where it settled, or at
   the saved calibration's focus.
3. **Camera**: a calibration saved for this focus is *checked* on twelve
   views (`cmd::CALIB_CHECK`: fitted with the saved intrinsics held fixed and
   freely; it holds within 1.25× or 0.15 px), which takes seconds; one that no
   longer fits, or none at all, turns into a full calibration.
4. **Laser plane**: fitted again every launch, since the ball-head mount may
   have moved.

Then **the scan's setup**, asked before every scan: photos on or off, when
to take one (by time, on movement, either) and how often (fewer, normal,
more), the object's size (the working volume's height: up to 80 mm, 160 mm,
or the board's size) and the laser colour. Only then **the scan's own
screen**, which carries no calibration controls: start, pause, finish,
discard, a photo now, and two ways back — Scan setup (between scans) and
Recalibrate (after a confirmation; an open session is closed and kept). A
finished scan shows its result; New scan asks for the setup again, the
calibration holds until the app is closed.

The calibration steps move on by themselves when their state holds and come
back when a prerequisite breaks (a new focus lock voids the camera check, a
new camera calibration the laser plane); Back undoes the previous step and
everything after it. Settings → Expert mode shows the desktop prototype's
four tool modes instead:

| mode | does |
|------|------|
| **View** | ChArUco pose overlay (grid, outline, axes, working volume) + 6-DOF pose, reprojection RMS, pose-flip margin, focus |
| **Camera** | live intrinsics calibration from varied board views, solved in the background, gated on RMS and plausibility |
| **Laser** | laser-plane calibration: on-board stripes at varied tilts and distances (≥ 40 mm of depth) → RANSAC plane `n·X = d` (camera frame), accepted at ≤ 0.8 mm rms once two new stripes agree with it along their rays ([the rules](../docs/SHARED_CORE.md)) |
| **Scan** | triangulate the stripe against the plane, keep points inside the working volume that pass the [scan gates](#scan-gates), accumulate in the board frame, confirm them by voxel consensus, export PLY; **Photos** takes posed full-resolution keyframes for the photogrammetry pass |

How the phone's position in the world is determined is deliberately left
open: today it is the ChArUco board pose (IPPE + temporal disambiguation),
produced in one place (`core/engine/src/board.rs`) so another source can
replace it. The first such source is ring markers, for where the object hides
the board (Settings → Ring markers, off by default): [`../docs/MARKER_POSE.md`](../docs/MARKER_POSE.md).

Besides scanning by hand, the phone has a [hosted mode](#hosted-mode): a PC
can control it over Wi-Fi (Settings → Hosted mode), over the
`easyscanner.hosted` protocol of [`../docs/HOSTED.md`](../docs/HOSTED.md). A
guided scan leaves a scan session, the format of
[`../docs/SCAN_SESSION.md`](../docs/SCAN_SESSION.md). With Settings → *Keep
raw data* on it also leaves the raw input it can be replayed from on a PC, a
[device capture](#keeping-raw-data-the-device-capture) of
[`../docs/CAPTURE.md`](../docs/CAPTURE.md), which
[`easyscanner-host`](#the-host-on-a-pc) replays through the same engine. The
[live stream](#live-stream) to a PC that runs the engine,
[`../docs/STREAM.md`](../docs/STREAM.md), goes either way: a PC in hosted mode
streams from the phone and the phone draws its results, or the scan screen runs
its [engine on a PC](#the-engine-on-a-pc) (Settings → Advanced → Engine).

## The scanner screen

Landscape, either way up (`sensorLandscape`; the other screens follow the
phone). The camera picture takes the height at its own 4:3 on the left,
the control panel the rest on the right (at least 300 dp), and the system
bars hide until swiped in.

- **Over the picture**: status chips — the board (corners, green when the
  pose fits within the gate's RMS), the gyro's calibration, the confirmed
  points, and while scanning why the gate holds points back — plus the frame
  rate. A tap on the picture shows or hides the full engineering HUD (shown
  by default in expert mode). While there is a cloud, a legend names its
  colours: pending, confirmed, +1 view, +2 views.
- **The panel**: during calibration its four steps as a progress rule (in
  expert mode the four tools, which it picks; the scan screen has Scan setup /
  Recalibrate there instead), the
  step's title and number, what to do, a mono read-out of how it goes, and
  the actions — the one amber action bottom right; up to two hairline actions
  share its row, three get a row of their own.

Debuggable builds open the flow as if calibrated with
`adb shell am start -n com.rawmechatronics.easyscanner/.MainActivity --ez ui_review true`,
so the setup and scan screens can be reviewed on an emulator, which has
neither a board nor a laser.

The code is split by job: `PreviewGeometry` (the picture's size and the
quarter turns between sensor, texture and display; `onDisplayChanged`
catches the 180° flip, which no layout pass reports), `Hud` (the chips' rules
and the HUD text, unit-tested), `StepStrip` and `ControlPanel` (the panel's
views; guided steps and expert modes both describe themselves as a
`PanelState`), and `MainActivity` (the state and the actions).

**Look**: the RawMechatronics identity — the portal's dark tokens
(`res/values/colors.xml`, converted from its OKLCH), Rajdhani upper case for
titles and buttons, Geist for text, Geist Mono for data (`res/font/`,
bundled; their OFL licences ship in `assets/licenses/`). Text gets its font
from a `TextAppearance.RWM.*` style: the theme sets no global
`android:fontFamily`, which would override every text appearance's font.

## Layout

```
android/
  app/                    Android app (Kotlin): Camera2, resolution governor, overlay, UI,
                          the hosted mode (HostedApi.kt, HostedHttp.kt, HostedRecording.kt,
                          StillPairing.kt, HostedCamera2.kt, HostedService.kt; the film:
                          Film*.kt) and the clock exchanges its recordings log
                          (ClockClient.kt, ClockLog.kt); a scan's device capture
                          (DeviceCapture.kt, CaptureFiles.kt)
  core/                   Rust workspace
    algo/                 scan-algo, pure Rust, host-testable: laser detector, geometry,
                          plane fit, stripe reconstruction, volume ROI, overlay geometry,
                          focus, point cloud + voxel consensus + PLY, gyroscope
                          (camera↔IMU calibration, rotation check, recording), config
                          and calibration file formats
    engine/               easyscanner-engine: OpenCV ChArUco + PnP + calibrateCamera and
                          the per-frame engine, behind a plain Rust API (no JNI, nothing
                          Android-only), with its end-to-end tests
    android/              easyscanner-jni, the cdylib libeasyscanner_core.so: the JNI
                          bridge from NativeLib to the engine
    host/                 easyscanner-host, the program for a PC: records a phone in
                          hosted mode as a capture, reads captures and replays them
                          through the engine (OpenCV and FFmpeg from the PC); Gradle
                          never builds it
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
a photogrammetry tool imports with the session. While nothing is confirmed no cloud file is written.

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
| corners | ≥ 12 (≤ 2/3 of the board's) | a planar pose from a handful of corners has a weak tilt; photos are posed on no fewer |
| reprojection RMS | ≤ 1.2 px | a sharp board fits 0.7–1.0 px on the A23 at every analysis size; stricter than photos (1.5), which a reconstruction still refines |
| IPPE margin | ≥ 3 | below 3 the board tracker calls the view ambiguous and may keep the worse-fitting branch for continuity; a pose without a margin (iterative PnP) is rejected too. Costs views within ~15–20° of looking straight down: tilt the phone |
| gyro vs board rotation | ≤ 1° | the [gyroscope](#gyroscope-imu)'s check of this frame's board rotation; idle until the camera↔IMU calibration is accepted. Stricter than the gyro's own 2.5° trust threshold, because a cloud point is final |
| tilt vs gravity | ≤ 5° | the accelerometer against where "down" was learned to be in the board's frame. It catches a wrong tilt the gyro has come to follow. Idle until the gyroscope is calibrated and while the phone is being pushed; a board that was moved is noticed after 2 s and learned again |
| pose jump | ≤ 3 mm | the pose against a constant-velocity prediction from the posed frames of the last 250 ms (the pair of frames whose line explains the most of them, so a flipped frame in the history is outvoted), measured as the farthest any point of the working volume would move — max over its corners, which bounds every point inside. Catches single-frame flips and jitter that the 200 ms speed average smooths over |
| blur | ≤ 8 px of a 1280-px-wide frame | with the frame's exposure known ([frame metadata](#frame-metadata-rolling-shutter-and-motion-blur)): the longest path a point of the board or the volume that the image shows draws on it while the shutter is open, from the gyro's turn and the pose track's speed, scaled to a 1280-px width. A blurred frame is refused on its own; only three in a row close the gate for the hysteresis below. Idle without the exposure, a pose or the motion |
| speed / turn | ≤ 50 mm/s, ≤ 10°/s | a rolling shutter reads the frame out over ~20 ms: 10 ms × 50 mm/s = 0.5 mm, and 0.1° at 300 mm is 0.5 mm. With the frame's skew known the engine corrects for it ([below](#frame-metadata-rolling-shutter-and-motion-blur)); the limits stay until real scans say how far that goes. Where a flash lights the frames, all rows at one moment, and the PC follows the way without the board (`--boardless`), it allows 200 mm/s and 40°/s |
| hysteresis | 5 frames | after any reject (a board loss included) the frame must pass 5 in a row before its points count: a pose coming back from a flip wobbles |

**Point gate** (each in-volume point of an accepted frame): range from the
camera 120–600 mm (inside the close focus the stripe is blurred; depth error
grows with the square of the range), the angle between the camera ray and the
laser plane ≥ 15° (the depth error grows as 1/sin of it: ×3.9 at 15°), and the
stripe peak's windowed mass ≥ 100 in the detector's 1920-px reference units
(twice the detector's own floor: the faint fringe of a stripe rests on a
couple of noisy pixels). `LaserDetector::masses()` gives the mass per point,
parallel to the points.

**Seen through** (`voxel.rs`, `carve`): a voxel that a ray passes on its way to a
confirmed surface, from three places 20 mm apart, is removed from the cloud and
from every export: a reflection, or a pose that was wrong the same way twice.
Measuring the place again in between keeps it.

On screen, in-volume points the gates hold back are drawn **red** (the frame
was rejected) or **cyan** (the point was); yellow ones go into the cloud.
The HUD's `gate:` line says why a frame is held (`pose jumped`, `steadying
2/5`, …), the share of the last 30 frames accepted and the prediction jump;
the guided Scan step says it while scanning. The thresholds are editable in
Settings → Advanced → Scan gates (expert mode), but for the gyro's, the
tilt's, the ring markers' and the blur's, which keep the engine's defaults.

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
- Lock focus (Settings → Advanced → Camera & exposure → Manual focus) before calibrating: the focal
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
first, as cards in a grid (two to three columns in landscape, one to two in
portrait, from the list's width: `ScanGrid.kt`). A card shows the first photo,
the capture time (read from the name), the point and photo counts, and
whether the scan is in Download (a session's `exported.json`; for an export,
its copy found through MediaStore); its buttons share the PLY, copy the scan
to Download and delete it from the phone (its Download copy stays). There is
no FileProvider, so sharing always hands over the copy in
`Download/EasyScanner/`, making it first when there is none.

A scan opens on its cloud, OpenGL ES 2 points (`scan.ply`, else `laser.ply`;
clouds over 1.5 M points are thinned by a stride), coloured by height by
default — viridis over the cloud's 1st–99th percentile of Z (`HeightRamp.kt`),
since the laser-tinted RGB is often one pink — or, by the toggle, in the
PLY's own colours. One finger orbits about the cloud's median, two fingers
zoom and pan, a double tap frames it again. The session's photos sit beside
it in landscape and under it in portrait; a tap shows one full screen, where
taps on the right or left third, or swipes, step through them. The action bar
shares the PLY or copies the scan to Download. `PlyCloud.kt` reads any binary
little-endian PLY, not only the engine's layout.

Photos are stored in the raw sensor orientation and nothing records how the
phone was held, so each photo is turned by its own pose (`Photos.kt`): the
board lies face up under the object, so its +Z in the camera frame is the
world's up, and the quarter turn that brings its image projection to the top
stands the photo upright — on any screen orientation, since the screen
follows the phone. Photos looking within ~15° of straight down take the
session's most common turn; a session without poses falls back to the
sensor orientation against the current screen rotation; an EXIF turn, when a
camera writes one, wins.

## Photo keyframes: the scan session

Every guided scan runs in a session (expert mode: **Scan → Photos off/on**); with
Settings → Photos → *Take photos during every scan* off it keeps only the
cloud. The scan's confirmed points go into the session as `laser.ply` (board
frame) and `scan.ply` (Z up) on every pause, whenever the app leaves the screen
(the session stays open and carries on after the resume) and on Finish,
which also copies the session to `Download/EasyScanner/<id>/` through
MediaStore (`SessionExport.kt`; an `exported.json` marker remembers it). A
session that never got there — the process was killed — is offered for
copying on the next start; a session is deleted only when nothing was
captured, or on Discard. In a session the phone takes a
full-resolution still on its own, either every N seconds or once the camera
has moved / turned far enough since the last one (Settings → Photos → Photo timing; long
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
- **Format: `easyscanner.scan.v1`**, specified in
  [`../docs/SCAN_SESSION.md`](../docs/SCAN_SESSION.md) and written by
  `core/algo/src/photo_session.rs` into
  `/sdcard/Android/data/com.rawmechatronics.easyscanner/files/sessions/<yyyyMMdd-HHmmss>/`:

  ```
  session.json          board, frame, volume, the camera ("left") with K at the photo size
  photos.jsonl          one row per photo: pose (board->camera, q_wxyz + t_mm), pose rms,
                        corners, sharpness, laser_on / pass_id, sensor timestamp
  photos/left_0001.jpg  the camera's JPEG
  laser.ply, scan.ply   the laser cloud's confirmed points, board-centred and Z up
  frames.jsonl          one row per posed analysis frame, for diagnosis: what the scan
                        gates saw and decided (verdict, points kept and why not)
  imu.bin               gyroscope + accelerometer while the session was open (see Gyroscope)
  imu_calib.json        the camera↔IMU calibration in use at the close, if any
  ```

  Everything is in the board frame: origin at the board centre, +Z out of the
  printed face, +Y up, mm (`geom::FaceOutFrame::centred`). The camera is the
  session's one eye (no extrinsics, `pose_gap_*` null; the specification
  marks such keys *compat*). `laser_on` is false only when the detector is on
  and saw no stripe within ±1 s of the exposure: a pass with the laser off by
  hand and the detector on gives photos without the stripe, for the texture.
  No `stripe/*.npz` sidecars: a reader that wants the stripe masked finds it
  in the pixels.

The session is meant for photogrammetry tools that import it: the poses, the
calibrated K and the laser cloud give a reconstruction its cameras and a
seed. `adb pull /sdcard/Android/data/com.rawmechatronics.easyscanner/files/sessions/<id>`
gets one without Download. `frames.jsonl` is buffered and written about once
a second (and on every pause / checkpoint); `session.json`'s `params.gate`
records the thresholds the cloud was gated with.

A session directory that already exists is never written into. Scan with
the laser and take photos in the same session: a reconstruction needs both.
Changing the board or the camera, re-calibrating the camera, or (expert mode)
leaving Scan mode closes the session, its files kept.

## Keeping raw data: the device capture

Settings → General → **Keep raw data** (off by default) keeps, beside every
scan session, what the phone's sensors gave while it was open: a *device
capture*, `easyscanner.capture.v1` of [`../docs/CAPTURE.md`](../docs/CAPTURE.md)
with `record.mode` `device`. A PC replays it through the same engine
(`easyscanner-host`), so a scan made on the phone can be run again, and its
settings changed, without the phone. The scan itself runs as it does
without the setting; the capture costs storage (the film is a few hundred
MB a minute) and a fourth camera stream.

- **Where.** `/sdcard/Android/data/com.rawmechatronics.easyscanner/files/captures/<capture_id>/`,
  named as the session it is beside (`yyyyMMdd-HHmmss`, `-2`, … when taken),
  its `capture.json` naming that session (`record.session_id`). On Finish it
  is copied with the session to `Download/EasyScanner/captures/<capture_id>/`
  (the Saved step says so), and a session offered for copying at the next
  start takes its capture along; `adb pull` of `files/captures/` works too.
  Deleting the session in the gallery deletes its capture; a discarded
  session, or one in which nothing was captured, leaves none. The gallery
  does not list captures.
- **What.**

  ```
  capture.json          written once the film has its first frame: the phone, the clocks
                        (boot_minus_mono_ns), the camera block, the IMU sensors,
                        record.notes for what the capture had to give up
  video_NNNN.mp4/.json  the analysis stream filmed at its own size, 5 s chunks, each with a
                        sidecar of its frames' capture results (HOSTED.md's film)
  imu_NNNN.bin          every gyroscope and accelerometer batch the engine was given
  still_NNNN.jpg        each photo keyframe's JPEG, and stills.jsonl a line each
  calibration/          the camera, laser plane and IMU calibrations as the engine loaded
                        them; close/ holds those that changed by the close
  engine.jsonl          the engine's own log of its inputs (LOG_OPEN / LOG_CLOSE)
  run.json              written at the close: chunks, samples, stills, frames logged
  ```

- **How.** `DeviceCapture` opens with the session (`MainActivity.startPhotos`)
  and closes with it. The encoder's surface is a fourth output of the
  scanner's camera session, a target of the same requests as the analysis
  stream (`CameraController.setFilm`), so every analysis frame has its twin
  in the film with the same timestamp; the resolution governor holds while a
  capture is open, and after a pause the camera comes back at the capture's
  size. A camera that refuses four outputs is asked for the film without the
  stills: if it takes that, the stills give way (the session takes no
  photos, as with no still stream); if it refuses the film there too, the
  film goes and the stills come back, and the scan runs as without a
  capture. Before Android 13 a camera that stamps `REALTIME` films on the
  monotonic clock: `video_timebase` `monotonic`, the sidecars keep the
  camera clock, and the film stops if the phone sleeps while the capture is
  open (the two clocks no longer join). The encoder is set up on the
  capture's own thread while the camera holds its rebuild for it, so the
  stills and the film join the session in one reconfiguration. The IMU is drained once
  for the engine and the capture (`ImuFanOut`). The engine's log opens with
  LOG_OPEN ahead of the session's first command, on the scanner's running
  engine, so its `open` line says `fresh: false` (see CAPTURE.md); an engine
  without the command answers `unknown command`, and the capture is kept
  without the log, saying so in `record.notes`.
- **Not kept:** clock exchanges (no reference on the phone), raw frames
  (`yuv_NNNN.bin`), the uncalibrated sensors (kinds 3 and 4: the scanner
  listens to kinds 1 and 2).

JVM tests: `CaptureFilesTest` (`capture.json`, `stills.jsonl`, `run.json`
against CAPTURE.md's examples, the calibration snapshot, the clocks, the IMU
fan-out), `FilmVideoTest` (the sidecar against HOSTED.md's example, a film on
the monotonic clock), `SettingsXmlTest`, `ScanLibraryTest`. Not yet run on a
phone: the session with the encoder, the encoder at the analysis size, the
monotonic film of Android 12, and the stills' capture results.

## Hosted mode

A program on a PC, the *host*, controls the phone over Wi-Fi: it locks the
camera, takes stills, films the stretches it chooses, reads the motion
sensors and pulls every file. The phone speaks `easyscanner.hosted`, protocol
version 1: routes, answers, the film, IMU and clock files and the clock
exchanges are specified in [`../docs/HOSTED.md`](../docs/HOSTED.md), with a
code map. This section is what the mode is on the phone.

- **Switching it on.** Settings → Hosted mode → **Let a PC control this
  phone** → *Start serving the camera*. The screen then shows the address to
  enter on the PC, for example `http://192.168.1.23:8080`; the port is
  Settings → Hosted mode → Connection → *Port* (`node_port`). The mode is
  switched on its own screen, or by a PC over adb (`python tools/phone.py up`,
  [`../docs/REMOTE.md`](../docs/REMOTE.md)); it does not start while a
  scan of the app's own is open, and while it runs the scan screen sends the
  user back to it.
- **Which camera.** The screen names the camera the host gets, in words —
  *Main camera (id 0) · 4080×3060 · autofocus*, *Ultra-wide camera (id 2) ·
  4000×3000 · fixed focus* — and a tap on that line, with the mode off,
  chooses another (`node_camera_id`; the app's own scans have their own
  camera setting). Unless one was chosen it is the main rear camera, or the
  first camera that can be locked when that one cannot.
- **Lock before a scan.** *Lock focus + exposure* on the phone, or a host's
  `POST /lock`, meters once and freezes exposure time, sensitivity, focus
  distance and white balance; *Unlock* goes back to metering. The preview on
  the screen is what the host sees, turned upright.
- **A foreground service** (`HostedService`) with a notification that
  shows the address and has a Stop action. It holds the camera, a wake lock
  and the Wi-Fi lock; the screen stays on while the mode's screen is shown.
  Leave that screen in front for a scan: with the screen off Android puts
  the Wi-Fi back into power saving, and the answers get slow.
  Permissions it adds: `INTERNET` and `ACCESS_NETWORK_STATE` (the listener,
  and a recording's clock exchanges sent over the Wi-Fi even when it has no
  internet; the clock reference speaks plain HTTP, so
  `network_security_config.xml` permits cleartext and `LocalAddress` keeps
  it to local addresses), `FOREGROUND_SERVICE`, `FOREGROUND_SERVICE_CAMERA`,
  `POST_NOTIFICATIONS` (asked on Android 13+; refused, the service still
  runs), `WAKE_LOCK`, and `HIGH_SAMPLING_RATE_SENSORS` for recordings that
  ask the IMU for more than 200 Hz.
- **Only on the local network, only while on.** It listens on the Wi-Fi
  interface's own address and nothing listens when the mode is off. There is
  no password: who is on that Wi-Fi can use the camera while the mode is on.
- **What it keeps.** Stills are in the app's cache until the host deletes
  them, and all of them are dropped when the mode stops or starts.
  Recordings are in `files/node-recordings/<rec_id>/` until the host has
  fetched and deleted every file; a recording an earlier version left is
  still served, its clock log under the old name `rig_NNNN.jsonl`.
- **A live stream.** A host that has locked the camera can also have it
  live, below.
- **The code.** `HostedApi.kt` (routes, status, shots, the profile rules),
  `HostedHttp.kt` (a small HTTP/1.1 server with keep-alive; the platform has
  none), `HostedRecording.kt`, `HostedStreaming.kt`, `StreamPairing.kt`,
  `ClockClient.kt`, `ClockLog.kt`, `ImuFiles.kt`, `FilmFiles.kt` and
  `StillPairing.kt` have no Android classes and are tested on the JVM, the
  routes, recordings and streams over real HTTP with a fake camera and a
  fake clock reference (`HostedApiTest`, `HostedRecordTest`,
  `HostedStreamTest`, `ClockClientTest`, `ClockLogTest`). `HostedCamera2.kt`
  is the camera, `HostedService.kt` the service; neither runs in a JVM test.

Not run on a phone yet in this version: the camera side (`HostedCamera2`:
`/tilt`'s readings, `device.thermal`, the calibration in the answers), the
film, the stream, and the clock exchanges against a real host on Wi-Fi.

## Live stream

The live stream `easyscanner.stream.v1` ([`../docs/STREAM.md`](../docs/STREAM.md))
sends a host on the PC every encoded frame with its capture result, the IMU
and the clock exchanges over one TCP connection, and brings each frame's
result back.

**How a PC starts a stream** (hosted mode, the PC is the brain):

1. The phone is in hosted mode (above). The PC checks `GET /capabilities`:
   `stream` is not `null` (else `stream_refusal` says why), and `stream.port`
   is where it will connect (Settings → Hosted mode → Connection → *Stream
   port*, `node_stream_port`, 8081 unless set; never the hosted port).
2. `POST /lock` (and `/profile` as it likes): the stream runs on the locked
   profile, with the white balance set by hand.
3. `POST /stream/open` with the stream's settings, every one optional:
   `{"fps": 30, "max_long_side": 1920, "imu_hz": 200, ...}`
   ([`HOSTED.md`](../docs/HOSTED.md#stream-post-streamopen-post-streamclose)).
   The answer has the `stream_id` and the `port`; the phone listens there and
   has set its encoder up next to the stills, but films nothing yet.
4. The PC connects to `<phone>:<port>`, sends its `HELLO` with that
   `stream_id`, reads the phone's. From then on the camera feeds the encoder:
   `CODEC_CONFIG`, a key frame, then every `FRAME` with its record, `IMU`
   every 20 ms, clock pings ten a second, a `STATUS` a second. The PC answers
   the pings, may send `RESULT`, `CLOUD`, `KEY_FRAME`, `STILL_REQUEST`
   (stills come back as `STILL`, taken with the next frame) and, when
   `/stream/open` asked for `calibration`, `CALIBRATION`. A lost connection is
   made again with the same `stream_id`; 60 s without one and the phone closes
   the stream.
5. `POST /stream/close`, or the PC's own `END`: the phone sends what is
   queued, then `END`, and the camera is the stills' again. While a stream is
   open the profile, `POST /shots` and `/record/open` answer `409`.

The echo host does steps 4–5 without an engine:
`cargo run -p easyscanner-stream --example stream-echo -- connect <phone-ip>:8081 <stream_id>`.

On the phone, `HostedStreaming.kt` (`HostedStreamer`: the two routes, the
`HELLO`, the IMU, the stills, the app's `STATUS` keys; the camera's stream
side behind `HostedStreamVideo`), `StreamPairing.kt` (each encoder output
paired with its frame's capture result by time, on the sensor's timebase or
the monotonic one of Android 12), `FilmEncoder`'s stream mode (the parameter
sets in front of every key frame, realtime priority, low latency where the
codec has it, sync frames on request) and `HostedCamera2`'s stream side (the
encoder in the session, fed only while a host is connected, stills in one
request with an encoder frame).

**What the hosted screen shows of a stream.** While a PC streams from the
phone, its engine's `RESULT`s are drawn over the preview by the overlay the
scan screen uses, turned as the preview is (the preview is refreshed ten
times a second then); its `CLOUD` turns in a small view beside the stream's
lines (the dots in the confirmation colours; drag, pinch, double-tap to
frame); and the lines say whether the PC is connected, how old the drawn
results were, the PC's `HOST_STATUS` (frames in and processed, engine time,
result latency, the capture it writes), a note when its engine is another
version (its header length differs: the slots both know are drawn), and the
engine's status lines (`MESSAGES`). The phone's `STATUS` says how old the
results were when drawn (`result_latency_ms`). `StreamResults.kt` maps a
`RESULT` into the app's `FrameResult` whatever the host's `header_len`, and
holds the hosted screen's state (`StreamScreen`).

**The room over the picture.** While the PC builds a room, a button lays what
is scanned of it over the camera's picture, as large as the screen: its model as
an engine on the PC draws it, or a wash over what is missing or over what is there
([HOSTED.md](../docs/HOSTED.md#the-room-over-the-picture)). The PC's `ROOM`
and `POSE` go into a `RoomLayer`, shown or not, and its `PICTURE`s, a film,
through `RoomFilm`, which is Android's decoder, onto a texture. `RoomPieces` keeps the newest
of every piece and packs what lies together for the graphics chip, on a thread
of its own; `RoomAhead` moves the newest pose on to the picture's moment by
the gyroscope (`GyroTrack`) and takes the jumps out of it; `Cover` keeps all
of it from flickering; `RoomView` draws
with OpenGL ES 3, once for each of the camera's small pictures
(`RoomPictures`, copied on the preview's thread). All but `RoomView` and `RoomFilm` run in
JVM tests (`RoomPoseTest`, `RoomPiecesTest`, `RoomLayerTest`). To try it
without a scan: `easyscanner-probe hosted … --trial FILE`
([research/ar](../research/ar/README.md)).

The protocol under it:
`StreamProtocol.kt` (every message, the reader, the `HELLO`s),
`StreamQueue.kt` (the send queue: at most 150 ms of video waits, pings go
first), `StreamSession.kt` (one stream across its connections: the writer,
the ping and status beat, the takeover, the end), `HostedStream.kt` (the
phone listens, the host connects) and `StreamClient.kt` (the phone connects
to a host on the local network, [the engine on a PC](#the-engine-on-a-pc)).
None of these but `HostedCamera2` and `FilmEncoder` has an Android class, and
the JVM tests run them over HTTP and the loopback interface
(`StreamProtocolTest`, `StreamQueueTest`, `StreamSessionTest`,
`StreamPairingTest`, `HostedStreamTest`, `StreamResultsTest`,
`RemoteEngineTest`). On the host,
the Rust crate `easyscanner-stream` (`core/stream`, no OpenCV: it builds and
tests on Windows and Linux) has the same messages, the clock fit, the host's
send queue and connection threads, and an echo host without an engine,
`cargo run -p easyscanner-stream --example stream-echo -- listen`. Both sides
read the same golden messages, written from the specification alone by
`tools/stream_fixtures.py` into `app/src/test/resources/stream/`
(`StreamFixturesTest`, `core/stream/tests/fixtures.rs`), and once `cargo test
-p easyscanner-stream` (or `cargo build -p easyscanner-stream --examples`)
has built the echo host, `StreamCrossTest` runs it against the Kotlin side
both ways, against a node whose stream it opened over HTTP, and against the
scan screen's `RemoteEngine`.

### The engine on a PC

Settings → Advanced → Engine → *Run the engine on a PC*, and the PC's
address as `easyscanner-host` shows it (`<ip>:<port>`, port 8090 when left
out; a host on the local network only, an IP address or a `.local` name):
the scan screen is the same screen, the guided flow the same steps, but the
engine runs on the PC (the phone-led way of
[`../docs/STREAM.md`](../docs/STREAM.md#two-ways-to-connect)). The phone
connects to the PC, streams the camera (a hardware encoder filming the
analysis stream in the same requests, as a device capture's film does), the
gyroscope and the accelerometer, and drives the PC's engine with the calls it
makes on its own: the settings as `CONFIG`, each button as a `COMMAND` whose
`COMMAND_ANSWER` the screen acts on as on its own engine's answer. The PC's
`RESULT`s drive the overlay, the chips, the read-out and the wizard; its
`MESSAGES` the panel's lines; a photo it asks for (`STILL_REQUEST`) is taken
as the phone's own engine's would be and goes to the PC, which poses it; a
calibration it saves (`CALIBRATION`) is kept in the phone's files, so the next
scan, on the phone or on the PC, starts from it. The phone acts on none of a
result's one-shot events (the PC may replace a result with a newer one before
it goes): the guided flow moves on from the `CALIBRATION`s and the
calibration state instead (`RemoteEngine`).

The PC writes the capture of the stream and the scan session: *Keep raw data*
writes nothing on the phone, the Saved step says where the PC put the
session, and an exported PLY stays on the PC. A chip under the frame rate says
how the PC is reached: how old its results are when drawn, *reconnecting*
(the phone connects again once a second; why it was lost is on the panel),
*no engine* (a PC that runs none, such as the echo host), *gone*. A stream
that is over (no connection for 60 s, the PC ended it, no encoder for the
camera) offers this phone's engine, or the PC again. Moving the engine, or
changing the camera or the frame rate, starts the screen again with a new
stream; the stream films at the first analysis size an encoder takes, with no
resolution governor. With the setting off the screen runs as it always did.

What a lost connection leaves. A command is answered `refused: …` on the
phone when it could not be sent (no connection to the PC), and also when the
connection went before its answer came, although the PC may then have run
it: the phone cannot tell the two apart. Finish, Discard, Recalibrate and the
expert Photos switch wait for the PC's answer to `PHOTOS_STOP`; refused, the
scan session stays open on the phone as it may still be on the PC, the screen
says so, and the stop is tried again once the PC is back (an engine that did
close it then answers as it answers a stop with no session open). A photo the
PC asked for is answered by the still taken for that request or by why it
failed, never by another (each request carries a tag of its own to the
camera); the requests a lost connection leaves are answered `connection
lost`, and one the camera says nothing more about fails after 10 s plus twice
the exposure. A PC whose program started again, or began another capture,
since the last connection (its `HELLO`'s `clock.boot`, `capture_id`) has a new
engine: the phone forgets the scan session, the camera check and the laser
plane are done again, and its `HELLO`, made anew for each connection, carries
the calibrations kept since. A film the camera stops taking (it refused it
next to the analysis stream, or the encoder failed) ends the stream, with why.
While the stream runs the phone holds a low-latency Wi-Fi lock, as the hosted
mode does. An address that is not a PC on the local network opens nothing and
says where to give one.

The PC is trusted with the calibrations. A `CALIBRATION` it sends is kept if
its content is a JSON object of at most 1 MiB; the phone does not check the
values. When the engine reads the files it ignores an implausible camera
matrix, and a laser plane made for another camera or with no normal; any
other plane is used as it is. Choose the PC as you would choose who may
calibrate the scanner.

`PhoneLed.kt` (the encoder, the camera's film, the `HELLO`, the connection),
`RemoteEngine.kt` (`ScanEngine`, the interface the screen drives, which
`FrameProcessor` also is; the commands, results, events, stills and sensors,
no Android classes) and `MainActivity` (which engine; the chip and the
offer). JVM tests: `RemoteEngineTest` against a PC made with the app's codec
over the loopback interface, `StreamCrossTest` against the Rust echo host,
and `LiveHostE2eTest` against `easyscanner-host serve` and its live engine
(below, "The host on a PC"). Not yet run on a phone.

### Measuring the stream: `easyscanner-probe`

`core/probe` is `easyscanner-probe`, a host without an engine that measures
a phone's stream on the PC's own clock: no decoding, no OpenCV, no FFmpeg,
so it builds with plain `cargo` on Windows (where the PC's clock is
trustworthy; WSL's drifts against it). It plays the host's part of the
protocol, maps the camera clock onto the PC's through the clock exchange's
lower-envelope fit, and gives per frame the latency from the start of its
exposure to its first and last byte on the PC, the part after the sensor's
readout (exposure plus rolling-shutter skew), the receive time, sizes,
gaps and jitter; per `IMU` batch how late it came; the phone's `STATUS`.

```
cd android/core
cargo build --release -p easyscanner-probe
# hosted: the phone in hosted mode (Settings → Hosted mode → Start serving the camera)
target/release/easyscanner-probe hosted http://<phone>:8080 --lock --seconds 20 --out runs/default
target/release/easyscanner-probe hosted http://<phone>:8080 --seconds 20 --bitrate 5M --max-long-side 960 --out runs/960-5M
# phone-led: adb reverse tcp:8090 tcp:8090, the phone's engine address 127.0.0.1:8090
target/release/easyscanner-probe serve --seconds 20 --out runs/led
```

The `/stream/open` keys go as flags (`--fps`, `--bitrate`, `--bitrate-mode`,
`--max-long-side`, `--key-frame-s`, `--imu-hz`, `--exposure-ns`, `--iso`,
`--low-latency`, `--results`, `--codec`, `--encoder-keys`); `--echo-results` answers each frame with a
`RESULT` of its size alone, so the phone's `STATUS` says how old a result
is when drawn (`result_latency_ms`); `--lock-exposure-ns N` or `--lock-iso N`
locks with that one fixed and the phone picks the other as bright; `--save-video` keeps the film as it came
(Annex B). A line a second, a summary at the end, and in `--out`:
`frames.csv` (a row a frame), `imu.csv`, `clock.jsonl` (the exchanges, as a
capture's), `status.jsonl`, `hello.json` (the phone's `HELLO`, the open and
close answers) and `summary.json`. `--trial FILE` gives a phone that draws a
room over its picture a room and a way through it, as the live host does
(`src/trial.rs`; `research/ar/trial.py` writes the files). `cargo test -p easyscanner-probe` runs it
against a phone made in the test, both ways.

First runs (2026-12-21, Galaxy A23, Wi-Fi, a dark scene locked at 30 ms and
ISO 2700, HEVC 1440 × 1080, 30 fps, 20 Mbit/s): from the exposure to the
frame's last byte 160 ms median (p95 176); of it the sensor's 50 ms
(exposure and skew), the network 2–5 ms, and about 105 ms between the end
of the readout and the first byte leaving the phone, with its queue empty.
A tenth of the bitrate, another key frame interval or a shorter exposure
leave that 105 ms; 960 × 720 makes it 72, 640 × 480 57. The IMU
comes 13 ms after its newest sample, the clock fit's round trip is 1.6 ms.

Where the phone records its own times in each `FRAME` (`result_ns`,
`encoded_ns`, `queued_ns`, `sent_ns`; docs/STREAM.md, "FRAME") the probe
splits that part (`phone_split_ms` in `summary.json`, a line of the summary,
columns of `frames.csv`): from the end of the readout to the capture result,
to the encoder's output, the wait to be paired, the queue, and from the
write to the first byte on the PC. On the A23 the encoder dominates
(docs/STREAM.md, "Keeping the delay down").

## Gyroscope (IMU)

A planar board pose is weakest in its rotation: near-frontal views tie the
two IPPE branches, few corners or blur make it jitter, and a planar PnP
trades tilt for shift. The rotation between two frames is exactly what the
phone's gyroscope measures well, so the app ties it to the camera and uses
it as a second witness. Only the inertial part — Android's `SensorManager`,
not ARCore's video tracking. Position is never taken from the IMU (the
accelerometer integrated twice drifts by centimetres within 0.1 s); the
accelerometer gives the direction of gravity, against which the pose's tilt is
checked, and is recorded.

- **Capture** (`ImuSource.kt`): `TYPE_GYROSCOPE` (the OS's bias estimate
  already removed) and `TYPE_ACCELEROMETER` on their own `HandlerThread`, at
  200 Hz (5000 µs) with no batching in the sensor hub, started and stopped
  with the camera. 200 Hz because visual-inertial pipelines use 200 Hz and
  hand motion has nothing above a few tens of Hz; the app declares
  `HIGH_SAMPLING_RATE_SENSORS` for the hosted mode's recordings, which
  may ask for more (without it Android 12+ caps listeners at 200 Hz). Each sensor appends to a
  batch; `FrameProcessor` swaps the batches out under a lock right before
  each frame and hands them to the engine (`nativeImu`), so the engine stays
  on its one thread, lock-free, and neither thread waits for the other.
- **Clocks**: sensor events are stamped with `CLOCK_BOOTTIME`
  (`elapsedRealtimeNanos`); the camera reports its clock in
  `SENSOR_INFO_TIMESTAMP_SOURCE` (sent as `camera.timestamp_source`).
  REALTIME is the same clock. Otherwise most HALs stamp `CLOCK_MONOTONIC`,
  which lags by the time spent in deep sleep: the app sends
  `imu.boot_minus_mono_ns` and the core takes whichever guess puts the
  newest gyro sample just after the frame being processed (−0.5 … +2 s); if
  neither fits, the HUD says so and the gyro is not used. Either way a small
  offset remains, and the calibration estimates it. Frames are joined to the
  gyro at one kind of time for the whole session (`Inertial::frame_time`):
  their timestamps, the start of the first row's exposure, until the first
  frame whose exposure is known
  ([frame metadata](#frame-metadata-rolling-shutter-and-motion-blur)); from
  then on the middle of the board's exposure, and the offset is the sensor
  pipeline's delay alone — unless the calibration in use was solved on
  timestamps without the frames' exposure, which has no offset for the
  middle of it and keeps the session on timestamps. On timestamps the offset
  also holds half the exposure and the readout down to the board's rows: it
  moves by half an exposure time when auto-exposure changes and with where
  the board is in the frame — a few ms, ≈ 0.1° at 20 °/s. A frame without
  metadata in a mid-exposure session is taken at the last known time from
  its timestamp to its board's mid-exposure; the kind never flips, and a
  calibration is never put aside for it.
- **Calibration** (`core/algo/src/imu.rs`, `Inertial`), automatic whenever
  the board is in view and this camera has none: good frames only (≥ 20
  corners, reprojection ≤ 1 px, IPPE margin ≥ 4) form pairs — a frame and the
  newest good one ≥ 250 ms before it, one pair per 100 ms, the newest 240
  kept with their gyro samples. For each candidate time offset (5 ms grid
  over ±100 ms, then 0.25 ms) the gyro is integrated over every pair's
  shifted interval (quaternions, ω linear between samples, prefix sums so an
  offset costs two lookups per pair), and `R_ci` follows in closed form —
  Horn's quaternion method on the rotation vectors (`r_cam = R_ci·r_imu`,
  the rotation-only hand-eye problem). The offset with the least residual
  wins; the gyro bias is then solved linearly from the residuals (a bias b
  adds b·Δt to a pair's rotation vector), the gyro re-integrated with it,
  four rounds; pairs off by more than 4× the median (≥ 1°) are dropped.
  Accepted with ≥ 60 consistent pairs, ≥ 3° rms turn about the second
  principal axis (turning about one axis leaves `R_ci` free about it), a fit
  ≤ 0.8° rms per pair, the best offset not at the end of the range, and
  `R_ci` within 10° of an axis-aligned rotation (a phone camera is mounted
  square to the body). On synthetic data (host tests: 0.08° board noise,
  0.45 °/s bias, 23 ms offset) it is accepted after ~8 s of turning with
  `R_ci` 0.11°, offset 1.3 ms and bias 0.03 °/s off; all 210 pairs of 28 s
  give 0.05°, 0.5 ms, 0.01 °/s. The solve runs on the processing thread
  every 15 new pairs until one is accepted: ~7 ms for 210 pairs on a desktop
  core, so expect a frame or two of hiccup per attempt on a phone.
- **Bias**: solved jointly — every pair constrains it while the phone turns,
  whereas a hand-held phone is never still enough to read it off at rest.
  In use, every 15 new pairs re-check the calibration on the newest 120: a
  median over 0.8° means it no longer fits (it is dropped and solved again);
  otherwise the bias takes half the correction those pairs suggest, which
  follows the OS's own re-calibrations and temperature drift.
- **`imu_calib.json`** (app files dir), one entry per camera id:
  `{"cameras": {"0": {"q_ci_wxyz", "offset_ms", "gyro_bias_rad_s",
  "rms_deg", "pairs", "spread_deg", "timestamp_source", "saved_unix_s"}}}`
  with `v_cam = R_ci·v_imu` and `t_imu = t_cam + base + offset`.
  `offset_ms` is always the offset on the frames' timestamps, as every
  version of the app reads it. A calibration solved while the frames'
  exposure was known also has `"mid_exposure_offset_ms"`, the offset on
  the middle of the board's exposure; each is the other translated by the
  mean time from a frame's timestamp to its board's mid-exposure over the
  frames it was solved on (on simulated frames, 0.00 ms on mid-exposure
  times translates to 21.97 ms on timestamps, where a solve on the
  timestamps alone finds 22.00). A calibration solved without the exposure
  is written exactly as before. Either kind is used by any session: one
  with both offsets by the kind of time the session runs on, one with
  `offset_ms` alone on timestamps. A calibration is replaced only by a
  completed solve, and the host and the phone ([calibration
  sync](../docs/STREAM.md#calibration-72)) never write one over for the
  kind of their frames. An entry solved with another timestamp source, or
  implausible, is ignored, as is one a development build wrote with a
  mid-exposure offset alone (`"frame_time": "mid_exposure"`).

Once calibrated:

- **Rotation check**: each posed frame's rotation against the last trusted
  rotation turned by the gyro since (normally the previous frame): header
  `GYRO_DISAGREE_DEG`, `Engine::gyro_disagreement_deg()` for the frame gate.
  A frame within `imu.disagree_deg` (2.5°, + 0.5°/s of bridged gap) becomes
  the next reference; one that is not, is not — a single flipped frame does
  not also condemn the correct one after it. Three frames in a row that
  disagree with the reference but agree with each other replace it (the
  board was first seen on the wrong branch); a new reference prefers an
  unambiguous frame (margin ≥ 3). Dropouts up to 3 s are bridged.
- **IPPE branch choice** (`board.rs` → `imu::choose_branch`): when the two
  branches tie (margin < 3) the one the gyro predicts is kept when it is
  clearly the nearer, else the one nearest the previous pose as before;
  never one fitting more than twice as badly. The prediction survives a lost
  board and a previous pose that was already wrong. The margin still means
  runner-up error / best error.
- **Rotation smoothing**, `imu.smooth`, **off by default** (Settings → Advanced →
  Motion sensors): a complementary filter — the gyro carries the rotation
  from frame to frame, the board pulls it back with gain dt/(τ + dt), τ =
  `imu.smooth_tau_s` 0.15 s — for the pose that places the volume and
  triangulates the laser points (photos keep the raw pose). The rotation
  turns about the board centre so the board stays where the camera saw it
  (a planar PnP's rotation error comes with a compensating shift). On
  synthetic data it cuts 0.3° of board jitter to about a third; the price is
  that calibration errors reach the cloud low-passed, and a wrong one lags
  the board by about τ. Frames the check does not trust are not followed.

**Recording**: every session gets `imu.bin` — all gyroscope and
accelerometer samples while it is open, raw, in the sensors' clock — and on
close the calibration in use as `imu_calib.json` (same format):

```
offset 0   "ESIMU01\n"
offset 8   u32 n, then n bytes of JSON header (space-padded: records start 8-aligned):
           schema, clock ("boottime"), requested_hz (200), camera_id,
           camera_timestamp_source, camera_to_imu_base_ns, boot_minus_mono_ns,
           calibration (an imu_calib.json entry), sensors (one object per kind),
           and sentences for a person
then       24-byte records, little-endian: i64 t_ns | u32 kind (1 gyro rad/s, 2 accel m/s²) | f32 x y z
```

The format is `easyscanner.imu.v1`, the same as a hosted recording's
`imu_NNNN.bin` files, with one header dialect
([`../docs/HOSTED.md`](../docs/HOSTED.md#imu-files-easyscannerimuv1)).

Each kind is in time order, the two come interleaved in batches (sort by
`t_ns`). `imu.record` turns it off. **HUD**: the `gyro` line (rate,
calibration progress or fit, this frame's disagreement); event bit 16 when a
calibration is saved. Config keys (`imu` section): `enabled`, `smooth`,
`smooth_tau_s`, `disagree_deg`, `record`, `boot_minus_mono_ns`, `requested_hz`, `sensors`,
`min_pairs`, `min_spread_deg`, `max_rms_deg`, `max_offset_ms`,
`min_corners`, `max_reproj_px`, `min_margin`.

**Not verified on a device**: all of it. The host tests cover integration
accuracy, the calibration recovering a known `R_ci`, offset and bias from
noisy synthetic data, the check flagging an injected flip (and not the frame
after), a wrong first reference, the branch choice across a dropout,
smoothing, the clock guess and the file formats; the engine e2e test
`gyro_checks_the_rendered_board_rotation` (rendered board + synthetic gyro,
a saved calibration) still has to run on a phone. Open on real hardware:
the actual sample rate and delivery latency, how the A23's camera stamps its
frames, the board's real rotation noise against the 0.8° acceptance and the
2.5° trust threshold, rolling-shutter skew during fast turns, and whether
smoothing helps a real scan.

## Frame metadata: rolling shutter and motion blur

A phone's camera reads its sensor out row by row, the last row starting
10–30 ms after the first, and the camera moves meanwhile. The engine takes
what each frame's capture result says of it —
`Engine::process_with(frame, ts_ns, &FrameMeta { exposure_ns, skew_ns,
duration_ns }, src)`, `core/algo/src/rolling.rs` — and uses it four ways.
Without it (`process`, `process_from`, or three −1s through JNI) the engine
runs exactly as before. A frame given none after frames given some (its
capture result came late) takes the last frame's; a new frame size or camera
forgets it. The phone's engine gets it from each analysis frame's capture
result ([below](#the-phones-side)).

- **Times.** By Android's definitions `SENSOR_TIMESTAMP` is the start of the
  first row's exposure, `SENSOR_ROLLING_SHUTTER_SKEW` the time from there to
  the start of one past the last row's, and each row is exposed
  `SENSOR_EXPOSURE_TIME` from its own start. Image row `y` of `H` bins its
  sensor rows, so its light is centred at `ts + exposure/2 + skew·(y + ½)/H`.
  A frame's moment is that of the rows its board's corners lie on (their
  mean; for a pose of the ring markers alone, where it puts the board's
  middle). Two assumptions the metadata cannot show: the image spans the
  sensor's height (a crop — `SCALER_CROP_REGION`, a digital zoom,
  stabilisation — would shift every row's time and shorten the skew; the
  analysis stream is 4:3 like the sensor, with none of them asked for), and
  image row 0 is read first. The guard below keeps a frame read out the
  other way from being corrected (below); a crop was not simulated.
- **The gyroscope** is joined at that moment from the session's first frame
  whose exposure is known, and its time offset is then the sensor
  pipeline's delay alone ([above](#gyroscope-imu): one kind of time per
  session; a calibration of either kind is kept). On simulated frames (12 ms
  exposure, 30 ms skew, no delay) the calibration finds 0.00 ms; on the
  timestamps, 22.0 ms: half the exposure and the readout to the board.
- **The board's pose** (`refine_pose`). A planar PnP takes the sheared board
  for a tilted one: at 30°/s and a 30 ms readout its camera is 18 mm rms off
  and the corners fit at 2 px. With the skew and the camera's motion — the
  gyro's angular velocity over the readout, else the pose track's, and the
  pose track's velocity — the pose is solved again with each corner projected
  from its own row's pose (Levenberg–Marquardt from the PnP's). The velocity
  is taken only between two poses of one kind (both as PnP solved them, or
  both solved again; both of the board or both of the markers; one camera
  model), whose errors are alike; a second pass with the velocity between the
  refined poses is kept when it fits better. **Guard**: the refined pose is
  taken only when its corners fit below 0.8 of the PnP's rms and it moves the
  camera by at most 8 times what the camera moved over the readout (plus
  0.1° and 1 mm). A shutter and a motion that explain the board's image take
  out most of the shear (the ratio's median on the rendered sweeps: 0.38 at
  8°/s, 0.21 at 30°/s); a skew claimed for a global shutter fitted worse on
  every frame (median 2.6 at 8°/s, 8.8 at 30°/s), a readout running the
  other way worse on all but one of 59 (1.7), a still camera exactly as well
  (1.00).
- **Stripe points** (`Shutter`), on frames whose refined pose was taken:
  each stripe pixel's point is mapped into the board from its own row's
  pose; the laser is rigid with the camera, so its camera coordinates stand
  and only the pose changes. For the scan and for the laser plane's
  calibration (`stripe::on_board_at_rows`). Other frames are triangulated
  from their one pose, as without metadata.
- **Blur gate** (`gate.max_blur_px`, 8 px of a 1280-px-wide frame; reject 14,
  `blurred`): the longest path the board's corners and the volume's probes
  draw over the exposure, from the camera's motion, at the points the image
  shows (off the image a turn smears far more than anywhere in view),
  scaled to a 1280-px width (`gate::BLUR_REF_WIDTH`) so the limit is the
  same share of the image at any resolution. On rendered frames the scan's
  error did not grow with blur up to ~10 px, and the board's corners gave out
  from ~15 px. A blurred frame is refused on its own; fewer than three in a
  row (`gate::BLUR_CLOSES_AFTER`) neither close the gate nor break a
  recovering run. Blur is the gate's last check: a frame that is blurred and
  also too fast, or unpredicted, is refused as that and closes the gate as it
  would without its exposure known. At 8°/s and 30 mm/s a 4 ms exposure is
  never refused; a 30 ms one (up to ~10 px) has 10 of 40 frames refused as
  blurred, around the sweep's fastest, and 9 accepted of the 19 the gate
  accepts without the blur check (it was 31 refused and none accepted with
  the earlier 3 px over every point, off the image too, and no hysteresis);
  the block's top of what it accepts is 0.093 mm rms. `frames.jsonl` has
  `blur_px` where it was measured.

`rolling_shutter.correct` (on) switches the pose and the stripe correction;
the blur gate is the gate's. A replay of a log gives each frame the `meta`
its line has (none for a line without), so it runs as the phone did; a
replay without a log gives none, as the capture's own engine had, unless
`--sidecar-meta` asks for the film sidecar records'; the live host gives
the `FRAME` record's.

Measured on frames rendered row by row (`synth::Renderer::render_moving`,
`core/engine/src/rolling_tests.rs`): a hand sweeping the phone to and fro
over the block at up to 30°/s and 100 mm/s, a 30 ms readout, the speed
limits lifted so that every run takes the same frames (80 frames, 72
accepted in each run):

| exposure | run | camera rms | block's top rms (worst) | points off the top |
|---|---|---|---|---|
| 5 ms | no metadata, or not corrected | 18.2 mm | 1.38 mm (3.04) | 43 % |
| 5 ms | corrected, gyroscope | 5.3 mm | 0.14 mm (0.46) | 11 % |
| 5 ms | corrected, pose track alone | 3.2 mm | 0.08 mm (0.22) | 10 % |
| 10 ms | no metadata, or not corrected | 18.3 mm | 1.23 mm (3.14) | 50 % |
| 10 ms | corrected, gyroscope | 5.8 mm | 0.18 mm (0.55) | 12 % |
| 10 ms | corrected, pose track alone | 3.1 mm | 0.09 mm (0.32) | 10 % |

The camera's centre is what a planar pose knows worst (an error along its
tilt-for-shift trade leaves the board's own points where they are); the
block's top is what the scan gets. At 20 ms (~15 px of blur at 30°/s) the
board's corners give out in a quarter of the frames and the poses of the rest
are refused, corrected or not; the blur gate refuses many of them first. The
laser plane calibrated on frames each turning at 30°/s: not corrected, the
poses are too loose to calibrate by and no plane is saved; corrected, 0.012°
and 0.03 mm off. At 10°/s: 0.094° / 0.09 mm not corrected, 0.066° / 0.08 mm
corrected.

Where the metadata does not fit the images, 60 frames at a 5 ms exposure:
the block's top rms (worst), the camera rms and the points off the top,
uncorrected, corrected before the guard and with it. Wherever the
metadata is wrong the guarded run is the uncorrected one to the last
digit:

| case | uncorrected | corrected, before the guard | corrected, with the guard |
|---|---|---|---|
| global shutter, 30 ms skew claimed, 8°/s | 0.074 mm (0.24), 0.35 mm, 3.8 % | 0.145 mm (0.48), 3.51 mm, 3.8 % | 0.074 mm (0.24), 0.35 mm, 3.8 % |
| the same at 30°/s | 0.074 mm (0.21), 0.33 mm, 7.6 % | 0.623 mm (1.63), 11.98 mm, 9.5 % | 0.074 mm (0.21), 0.33 mm, 7.6 % |
| readout reversed, 30°/s | 1.262 mm (3.06), 18.52 mm, 58.7 % | 1.497 mm (3.58), 25.15 mm, 81.7 % | 1.262 mm (3.06), 18.50 mm, 58.7 % |
| skew 0 claimed, 30°/s | 1.489 mm (3.04), 18.35 mm, 33.5 % | not corrected | 1.489 mm (3.04), 18.35 mm, 33.5 % |
| still camera, 30 ms claimed | 0.064 mm (0.14), 0.30 mm, 4.7 % | the same | the same |
| slow sweep, 2°/s (pose track's velocity mostly noise) | 0.095 mm (0.27), 1.43 mm, 1.4 % | 0.071 mm (0.23), 0.66 mm | 0.089 mm (0.27), 1.25 mm |

(Corrected with the gyroscope; with the pose track alone the same within
0.01 mm on the top, 0.082 mm at 2°/s.) The correction stays on by default:
with the guard it is no worse than none in every case where the metadata
does not fit, and as good as before at a sweep's speeds (the table above).
At 2°/s the shutter's shear is about the size of the corners' noise: the
guard takes few of those frames, and the correction gains less there than
it did without the guard (0.089 against 0.071 mm) — the price of never
taking a wrong one. A crop of the sensor's height was not simulated.

**Not verified on a device**: none of it has run on a phone — the
correction, the blur gate, the phone's side below — no real capture with its
metadata has been replayed through it, and no real phone's readout direction
or crop has been checked.

### The phone's side

The phone's engine gets each analysis frame's metadata. Built for arm64 and
JVM-tested; not yet run on a phone.

- **JNI**: `nativeProcess` takes three `long`s after `timestamp_ns`:
  `exposure_ns`, `skew_ns`, `duration_ns`, −1 for a value the result did not
  report. The bridge builds `FrameMeta::from_ns(exposure_ns, skew_ns,
  duration_ns)` (a negative value is `None`) and calls
  `engine.process_with(&frame, timestamp_ns, &meta, "analysis")`; with three
  −1s that is `process` exactly.
- **Keys**: `CameraController` makes of each `TotalCaptureResult` of a
  request that feeds the analysis stream — the repeating request's, and a
  still's, whose request feeds it too — the record `filmFrame`
  (`FilmEncoder.kt`) makes for a film's sidecar, and adds it to
  `FrameProcessor.frameMeta`, a `FrameMetaStore`, by its `SENSOR_TIMESTAMP`;
  the engine takes `SENSOR_EXPOSURE_TIME`, `SENSOR_ROLLING_SHUTTER_SKEW` and
  `SENSOR_FRAME_DURATION` from it. A device capture's film, a stream's
  frames and the engine read the keys through that one function.
- **Pairing** (`FrameMetaStore.kt`: no Android types, JVM tests in
  `FrameMetaStoreTest`): `FrameProcessor.onImageAvailable` asks, right before
  `nativeProcess`, for the analysis `Image`'s `timestamp` — the same
  request's `SENSOR_TIMESTAMP` — within 1 µs. A result can come after its
  image; the frame then gets the newest result's values (exposure and skew
  change slowly under auto-exposure, the skew not at all within a sensor
  mode) rather than none, so each frame's `meta` in the log is a result's
  (the engine would also take the last frame's for a frame given none).
  Only before the first result ever does a frame get −1s: those first frames
  keep the gyroscope's calibration and leave its kind of time undecided
  until a frame has its exposure. The store is not emptied when the camera
  opens again. Results are kept 1 s behind the newest.
- **The engine's log**: a frame line's `meta` is what the engine was given
  ([`../docs/CAPTURE.md`](../docs/CAPTURE.md)), so a replay of a device
  capture runs as the phone did. A frame that got the newest result's values
  has them in its `meta` and its own result in the film's sidecar: by
  `ts_ns`, the two tell how often a phone's results came late.
- **HUD**: `FrameResult.Gate.BLURRED` (14), "moved while the shutter was
  open" (it was `?`, also from a PC's engine).
- **Settings**: none new. `rolling_shutter.correct` (on) and
  `gate.max_blur_px` (8 px of a 1280-px-wide frame) are the engine's defaults: the app's
  configuration leaves them out, as it leaves out the gyro's, the tilt's and
  the ring markers' gate thresholds, which Settings → Scan gates does not
  offer either.
- **Open until a phone has run it**: that the analysis `ImageReader`'s
  timestamps equal the results' `SENSOR_TIMESTAMP` on every device, as
  Camera2 defines them (a phone where they never did would give every frame
  the newest result's values, not none); and how often a result comes after
  its image.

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
gradlew testDebugUnitTest    # Kotlin tests: governor, wizard, PLY reader, hosted mode, clock, film
cd core && cargo test -p scan-algo   # Rust algorithm tests (host)
```

The engine's end-to-end tests (`core/engine/src/e2e_tests.rs`) render ChArUco
frames from a known pose and laser plane, push them through the engine as YUV
and check the recovered pose, intrinsics and plane. They need OpenCV: on a
Linux host with a desktop OpenCV ([below](#the-host-on-a-pc)), or on a device
or emulator: build the test binary with the same environment
the Gradle task sets (`cargo test --release --target x86_64-linux-android -p
easyscanner-engine --no-run`; cargo prints the binary's path after
`Executable`), then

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

The engine has no JNI and nothing Android-only, so a desktop program links
it as well: `easyscanner-host` does, on Linux ([below](#the-host-on-a-pc)). A
desktop build needs a desktop OpenCV 4 (`calib3d`, `objdetect`, `imgproc`)
and libclang: the `opencv` crate finds OpenCV through pkg-config, cmake or
vcpkg, or through `OPENCV_INCLUDE_PATHS`, `OPENCV_LINK_PATHS` and
`OPENCV_LINK_LIBS` as the Gradle task sets them.

`easyscanner.abis` in `gradle.properties` selects the ABIs (default
`arm64-v8a`; add `x86_64` for the emulator).

Toolchain gotchas found on the way: the binding generator asks `CLANG_PATH` for
the system include order, so it must be the NDK's `<triple>29-clang++` wrapper
(a host clang puts its builtin headers ahead of libc++ and parsing fails);
`clang-sys` needs the `clang-runtime` feature with a DLL-only libclang; and
`OPENCV_CLANG_ARGS` is shell-split, so Windows paths are passed with forward
slashes.

## The host on a PC

`core/host` is `easyscanner-host`, EasyScanner's program for a PC. It
drives a phone in [hosted mode](#hosted-mode) and keeps what it filmed as a
capture ([`../docs/CAPTURE.md`](../docs/CAPTURE.md)), takes a phone's live
stream and runs the engine on it as it comes
([`../docs/STREAM.md`](../docs/STREAM.md)), reads captures, and
replays them through the same engine the phone runs, linked as a Rust
library over the PC's OpenCV. It is a member of the `core` workspace, but Gradle builds only
`easyscanner-jni`, so the Android build needs none of what follows.

Built and tested on Linux: Ubuntu 24.04 in WSL 2 on the Windows dev box. It
needs

- Rust (≥ 1.88; built with 1.100) and clang with libclang, for the `opencv`
  crate's binding generator (`apt install clang libclang-dev`);
- OpenCV 4 with `calib3d`, `objdetect` and `imgproc` that pkg-config finds:
  on the dev box 4.14.0, the app's version, in `/opt/opencv-4.14.0`;
- FFmpeg's `ffmpeg` and `ffprobe` on the `PATH` for a capture's film
  (`apt install ffmpeg`; 6.1 on the dev box). Raw frames and the tests of
  everything but the film need no FFmpeg.

```
export PKG_CONFIG_PATH=/opt/opencv-4.14.0/lib/pkgconfig
export LD_LIBRARY_PATH=/opt/opencv-4.14.0/lib
cd android/core
cargo build --release -p easyscanner-host
cargo test --release -p easyscanner-engine -p easyscanner-host -- --test-threads=1
target/release/easyscanner-host record http://<phone>:8080 --out <dir> --seconds 10 --lock
target/release/easyscanner-host replay <capture>      # --help for the options
target/release/easyscanner-host live http://<phone>:8080 --out <dir> --lock
target/release/easyscanner-host serve --out <dir>     # phones connect on port 8090
```

From Windows, through WSL, with the `PATH` reset first: WSL appends the
Windows `PATH`, and a build then picks up Windows programs and libraries.

```
wsl.exe -d Ubuntu-24.04 -- bash -lc 'export PATH=$HOME/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin; export PKG_CONFIG_PATH=/opt/opencv-4.14.0/lib/pkgconfig; export LD_LIBRARY_PATH=/opt/opencv-4.14.0/lib; export CARGO_TARGET_DIR=$HOME/target/es-host; cd /mnt/d/<checkout>/android/core; cargo test --release -p easyscanner-engine -p easyscanner-host -- --test-threads=1'
```

(A target folder inside WSL's own disk builds much faster than one on
`/mnt/d`. WSL's `/tmp`, where the tests write, is emptied when WSL stops.)

`easyscanner-host record <phone> --out <dir> (--seconds <s> | --until-enter)`
makes the PC the brain of a hosted recording ([`../docs/HOSTED.md`](../docs/HOSTED.md)).
It refuses a phone that does not answer `easyscanner.hosted` version 1; locks
the camera with `--lock`, or with `--lock-exposure-ns` or `--lock-iso` at a
given exposure or sensitivity (else it must be locked already); writes the app's
calibration files as they are on the phone into `calibration/` (`GET
/calibration`, each checked by its SHA-256; a phone from before that route
gives only its camera calibration, from `/capabilities`, as
`calibration/live_intrinsics.json`); opens the recording with the PC as its
clock reference (a small HTTP endpoint on the address the phone reaches the
PC by, `--clock-ip` to name another); takes `--stills <n>` before the film,
each fetched, checked and freed on the phone; films, asking after the
recording every quarter of the phone's idle close so that it stays open;
closes it; fetches every file under a temporary name, checks its size and
SHA-256 against the listing and `X-Sha256`, puts it in place and only then
frees it on the phone (`--keep-on-phone` keeps them); and writes
`capture.json` last. The capture is `<dir>/<rec_id>/`, the id
`scan-<UTC time>-<6 hex>` unless `--rec-id` names it; `--replay` replays it
into `<dir>/<rec_id>.replay`. The summary has the recording's outcome, the
files, the clock fit, and when, on the reference clock, the host asked for
the start and the stop and was answered. `--fps`, `--chunk-s`, `--bitrate`,
`--bitrate-mode` (`cq` by default), `--exposure-ns`, `--iso` and
`--imu-hz` (200 by default) go into `/record/open`. The phone must reach the
PC's address: from WSL 2 that needs mirrored networking (`networkingMode=mirrored`
in `.wslconfig`), since WSL's own NAT address is not on the Wi-Fi; the phone
then refuses the open with `502` (the clock reference does not answer).

`easyscanner-host replay <capture> [--out <dir>]` gives a new engine what
the capture holds. With the engine's log (`engine.jsonl`) it gives the same
inputs in the same order, the commands' paths moved into the output folder,
and compares the engine's events, check values and answers with the log's
(a calibration's solve is taken up at the frame the log names). A device
capture's log opens with its scan session on an engine that has run
(`fresh: false`): the replay starts from the capture's `calibration/`
snapshot and says from which frame on the comparison is exact. Without a
log it runs a script over every frame: check the capture's camera
calibration (or solve one), calibrate the laser plane unless the engine
has one, scan. Frames come from the raw frames where they hold them, else
from the film (`--source raw` or `film` to choose; `film` measures what the
film costs), without their capture metadata unless `--sidecar-meta` gives
each its film sidecar record's exposure, skew and duration
([frame metadata](#frame-metadata-rolling-shutter-and-motion-blur)). It
writes into a new folder (default `<capture>.replay`):
`engine/` (the calibrations at the start and what the engine saved),
`engine.jsonl` (its own log), `results.jsonl` (one line per frame: pose,
corners, gate, laser and cloud counts, events), `sessions/<name>/` (the scan
sessions, with `laser.ply` and `frames.jsonl`) and `exports/` (exported
clouds); a logged command whose paths cannot be moved into that folder is
not run. It prints a summary.

`easyscanner-host live <phone> --out <dir>` makes the PC the brain of a
phone's live stream (`easyscanner.stream.v1`, the hosted way): it refuses a
phone that does not answer `easyscanner.hosted` version 1 or cannot stream
(`capabilities.stream`), locks the camera with `--lock`, `--lock-exposure-ns`
or `--lock-iso` (else it must be locked), fetches the app's calibration files (`GET /calibration`, byte for
byte), opens the stream (`POST /stream/open`, its body from `--fps`,
`--bitrate`, `--bitrate-mode`, `--max-long-side`, `--key-frame-s`,
`--imu-hz`, `--exposure-ns`, `--iso`, `--calibration`, `--no-results`),
connects to the phone's stream port and speaks first, and connects again
with the same `stream_id`, once a second, when the connection is lost. It
leads the engine with a script, `--script calib,plane,scan` by default (the
replay's: check the phone's camera calibration or solve one, calibrate the
laser plane unless the engine has one, scan; `--photos` takes photo
keyframes through `STILL_REQUEST`; `none` for none), and runs any engine
command typed on its standard input (`SCAN_START`, `PLANE_START`,
`EXPORT_PLY out.ply`, …); Enter or `end` ends the stream, as `--seconds`
does and the phone's own `END`. Then `POST /stream/close`.

`easyscanner-host serve --out <dir> [--port 8090]` listens for phones that
stream on their own (the phone-led way: the app's scan screen with its
engine on the PC): one stream per phone, a reconnection taking over a
connection silent for 2 s; each phone's `CONFIG` and `COMMAND`s drive its
engine (`LOG_OPEN`, `LOG_CLOSE`, `PHOTO_ADD` and `PHOTO_FAILED` refused,
every path moved into the engine's folder). `q` on the standard input ends
every stream and stops; `--once` stops after the first stream. It takes at
most 8 streams at once, 3 from one address, and 16 connections whose
`HELLO` has not come; a phone's whole `HELLO` must come within 2 s. It
asks no phone who it is, so it listens on the address the PC reaches its
LAN from (`--bind <ip>` for another) and takes connections of that
interface's network alone (`--allow <ip>[/<n>]`, again for more).

Both write each stream as a capture (`record.mode` `stream`): the film
remuxed into MP4 chunks without re-encoding (presentation times the
records' `ts_ns / 1000`, absolute), the sidecars of the records as they
came, the IMU and the clock exchanges (`CLOCK_DONE`), the stills, the
phone's calibration files, `stream.jsonl` (the host's own view, a line a
second), the engine's log and `run.json`; `easyscanner-host replay` replays
it as the live run went. The engine runs on a folder of its own beside the
capture (`<capture_id>.engine`): the phone's calibration files at the
start, what it saved and the scan sessions by the end. Each frame is decoded
as it comes by an `ffmpeg` child fed through its standard input, as the
replay decodes the film (the same filters, the same pixels), and the engine
takes the newest decoded frame whenever it is free: before it, every IMU
sample not yet given. Back go each frame's `RESULT`, the cloud's preview
(`CLOUD`) when the engine samples it anew, `MESSAGES`, `CALIBRATION` for a
calibration it saved (where the phone takes them), `HOST_STATUS` once a
second, `KEY_FRAME` when the decoder cannot go on. `--max-side <px>` scales
the film down for the engine; `--chunk-s` cuts the film's chunks (5 s). A
line a second says the frames in, decoded and processed, and the latency:
from the exposure to the `FRAME`'s arrival (through the stream's clock fit),
from arrival to the decoded frame, the engine's time, and from the
exposure to the `RESULT` sent. In WSL 2 on the dev box the host's clock
drifts against Windows' and the phone's (its rate 1–6 % off, measured
idle), and the clock fit's rms was 18–29 ms in `LiveHostE2eTest` and
75–150 ms against a phone: there the fit's rms and the two latencies from
the exposure (in this line, `HOST_STATUS` and `run.json`) are not to be
trusted. The phone's own age of a result, on its camera clock
(`result_latency_ms` in its `STATUS`, and what its screens show), is.
Phone-led needs the phone to reach the PC:
from WSL 2, mirrored networking, as for `record`.

### Fitting a scan's frames to each other

`replay`, `live` and `serve` take `--adjust end` or `--adjust live` (`off` by
default; `tools/phone.py live` passes `live`). On the PC only: the engine is
the phone's, and nothing in it knows of the fit. Given the same frames it logs
and writes the same to the bit. (Where the host makes the configuration, it
turns `draw.corners` on: the board's corners are read from the result's layer.)

The engine places each frame's stripe by that frame's own board pose, which is
the weakest link: the stripe itself is several times better. `adjust` moves
all frames at once until each still sees the board's corners where it saw them
(through the rolling shutter, where that explains them), the stripes of
different frames lie in one plane in every 4 mm cell they share, the camera
turned as the gyroscope says, and the hand did not jerk: a bundle adjustment
with lines in place of points. One line fixes two or three of a frame's six
directions, so fitting each new line to what is there already gains far less
than fitting all together. That is quick enough to be done over and over while
the scan runs: 4360 frames take 0.5 s from the start and 0.2 s going on from
the last fit (on the dev box, in WSL).

- `live`: from the 60th frame, on half the PC's threads, each fit going on from
  the one before; the phone's picture of the cloud (`CLOUD`) is then the fitted
  one, and `status` on the control port says how it goes (`adjust`);
- when a session pauses (`SCAN_STOP`, on a thread of its own, the stream going
  on) or closes, and at `EXPORT_PLY`: from the start, whatever was fitted on the
  way, so a capture always gives the same files. A long scan holds the engine up
  for a few seconds at its close.

Beside the engine's `scan.ply` (an export's names begin with its own) it writes

| File | |
|---|---|
| `scan_adjusted.ply` | The frames fitted, the laser plane as calibrated |
| `scan_adjusted_laser.ply` | The laser plane fitted too: only where the part faces enough ways to show it, never on a flat one |
| `adjust.json` | What each fit did: how far apart visits to one place lay before and after; how far pieces of the scan kept out of the fit lie from its surface (`held_out_*`), with the others placed by their corners alone and fitted |

On simulated scans with the noise measured on phones (`host/src/adjust_tests.rs`;
a box, half a cylinder and a sphere's cap, 330 mm away; no glare, no motion
blur, no film compression, a true lens), the points' rms off the part's own
shape, mm:

| Scan | Engine | Each frame's corners alone, refined | Fitted | With the true poses |
|---|---|---|---|---|
| Four passes | 0.26 | 0.17 | 0.12 | 0.12 |
| Four passes at 100 mm/s | 0.35 | 0.17 | 0.12 | 0.12 |
| Two passes 30° apart | 0.22 | 0.18 | 0.13 | 0.13 |
| A flat plate | 0.26 | 0.20 | 0.15 | 0.15 |

**Passes that agree do not prove the size.** With a laser plane 0.3° and 0.5 mm
off, the fit still brings the visits together (0.5 to 0.2 mm) while the surface
stays 0.75 mm out; with the plane fitted too it is 0.13. The pieces kept back
show such a plane (0.40 against 0.12), an error of the lens may not. A real scan
is judged by calipers: [`../research/lines`](../research/lines/README.md). No
real scan has been yet.

### Scanning on without the board

`replay`, `live` and `serve` take `--boardless <file>`: the scan goes on where
the board is hidden, out of the picture or taken away. On the PC only, beside
the engine, as the fit above. `<file>` is the phone's `boardless.json`: the
lens, and how the gyroscope and the accelerometer sit in the phone. `python
research/boardless/phone.py <capture> --out <calibrations>` makes it from the
film the camera is calibrated on, with a `live_intrinsics.json` of the same
lens; the laser's plane is calibrated anew after.

- While the board is seen, 25 views of it from different sides give the print's real
  shape: a print lies up to 3 mm off flat, and by the poses of a flat one a fifth
  fewer frames were within 1.2 mm on one film, 6 % fewer on the other. Then pieces of the picture about it are followed
  and mapped, while the board gives ten more seconds of poses.
- From then on the pose comes from those pieces, each looked for in a small
  window where the phone's own motion puts it (`core/track`; how it works and
  how far it is to be trusted: [`../research/boardless`](../research/boardless/README.md)).
  The board is asked only where the way was lost, or where it is seen whole and near
  and says half a second long that the map is over 1 mm off.
- Where the way is lost for a third of a second and the laser's plane is known, it goes on in a part of its own:
  a new map from where the sensors put the camera, its size by the laser's line. The board's map is
  looked for all the while. Once both know the same place the part is laid on it, and only then do its laser
  points go into the fitted clouds; those of a part never laid are left out, and it is said how many
  frames that were. The board, seen, lays it too.
- A board moved by hand is noticed while it is seen, or once it is seen again and lies
  over 4 mm from its place, further where its pose is less sure. Its shape and what stands
  about it are then found anew, and that needs the board in sight again, the camera moving
  over it. **The scan goes on for what moved with the board**; for a thing that stayed
  begin a new one. So a board to be taken away goes while the camera does not see it. Of
  one moved out of sight nobody knows when: the frames since it was last seen in its place
  are left out of the fitted clouds, and it is said how many. So before a pause to turn
  the board with the thing on it, show the board once more. One moved and not seen again
  is not noticed. A new session, or an emptied cloud, needs the board again too; a pause
  does not.
- The result of a frame with such a pose is written anew before anybody gets it:
  the phone's screen, `--view` and the fit take it for a pose of ring markers
  (`POSE_FROM_MARKERS`). Its points go into the fitted clouds (so there is a fit,
  `live` or, in a replay, `end`, where `--adjust` says none), never into the
  engine's own `scan.ply`; the fitted ones are written though the engine has
  nothing confirmed of its own. The engine's log, and a replay of it, are the engine's.
- `boardless.jsonl` in the engine's folder has each frame's pose, and of a board moved by
  hand since when that is in doubt (`since_ns`). A pose in a part not laid yet is `"pose": "apart"` with the
  part's number, in that part's own frame; the event `joined` tells how it is moved. [`../research/postscan`](../research/postscan/README.md)
  builds the model from it. `status` on the
  control port says how it goes (`boardless`), whether the board is still needed
  (`needs_board`), how fast the camera may go, mm/s and deg/s (`limits`), whether a hand is turning it (`turning`), how often it was moved and how many seconds of the scan that put in
  doubt the last time (`moved`, `left_out_s`) and, where nothing can be followed, `why`.

`--board-s <s>` tries it out with the board on the table: from when the map begins it
gives poses for so many seconds and then no more (again when all is found anew), and
the summary tells how far the poses without it are from those it would have given.

`--room` is for a walk through a room that begins at the board ([`../scantool`](../scantool/README.md)): the board gives poses
for twelve seconds from when the map begins, and until the map stands or the walk has left it. After that it is only looked at.
Seen again up to 40 cm and 10 deg from where the map has it, or while the way is lost, all goes on from the board and the map
begins anew: the drift is out. Farther off it was carried away, and is not believed any more. The tracker takes in new places
faster and farther off, and the laser's line is looked for in the whole picture and told as it was found, wherever it falls.

`--room --no-board` is for such a walk with no board anywhere; `live` wants `--script none` with it, for the engine's own steps need
one. One that lies there all the same is not looked at. The walk begins with the first picture that shows the laser's line: its zero is
where the camera is then, its z points down by the accelerometer, and how large all is the laser tells. So the laser's plane must be known well:
it is the `laser_plane.json` beside `<file>`, or the engine's own, worse one where there is none, and is read again each second. A sensor that stops is said. Poses are told once
the map has grown, which takes some steps aside: from a turn alone no depth is known. After a loss the walk goes on in a part of its own, `"part"` in
`boardless.jsonl`, 0 being the first, with the way down in its frame, `"down"`; where the parts lie to each other is not found out here. What a program is told of
it: [docs/REMOTE.md](../docs/REMOTE.md#a-walk-with-no-board).

In a room only the 250 best of the known points are looked for in a picture, for there the time is short
([why](../research/boardless/README.md#points-made-by-the-laser-and-only-the-best-points-2026-12-30)); at a table all are. `--best <n>` sets another number, 0 all.
`boardless.jsonl` and the control port say of each frame how many were looked for (`looked`) and how many more should have been in the picture (`left`).

`--twin <file>` asks a model of a room that is known already, in every frame, what the camera should see: which points something
hides, and where the laser's line should fall. `boardless.jsonl` says how that agrees with what is seen (`twin`, `twin_line`), and the poses stay to the last bit what they
are; with `--twin-helps` what is hidden is not looked for either. The host built here has no such model and says so: it is the one of [`twin/`](twin/README.md), a
workspace of its own, so that nothing else here fetches the engine under it.

`replay --view <port>` gives a program on the PC what is seen, as a live run does ([docs/REMOTE.md](../docs/REMOTE.md)). `replay --pace` gives the
frames as the camera did and lets go those that come too fast: whether the PC
keeps up.

The library's modules: `capture` (the reader), `writer`
(the writer), `yuv` (frames, the colour conversion, raw frames), `film`
(FFmpeg), `replay`, `adjust` (the frames fitted to each other) and `refine`
(that, kept up beside the engine), `boardless` (the scan without the board), `hosted` (the hosted protocol's client), `clock` (the
clock reference), `record`, `annexb` (a stream's access units), `mp4` (the
MP4 a stream's film goes into), `decode` (the live decoder),
`stream_capture` (a stream's capture) and `live` (`live` and `serve`), and
`http` and `sha256` beneath them (no crate for either).

The tests: golden files for the reader (`host/tests/fixtures`), and an end
to end test (`host/tests/replay_e2e.rs`) that makes a device capture the way
the phone does: the e2e tests' synthetic camera (`engine/src/synth.rs`)
films the board and then a block on it at 1280x960, a phone engine with its
log open calibrates the laser plane and scans the block in four passes,
skipping one frame in seven, and the capture keeps the raw frames, the IMU,
the calibration and an H.264 film made by FFmpeg from the rendered RGB.
Golden files for the writer (`host/tests/fixtures/written`). A fake phone
(`host/tests/fake_phone`) answers `easyscanner.hosted` 1 as the app does
(routes, keys, statuses, refusals, idle close, `X-Sha256`, clock exchanges
as `ClockClient` makes them, a camera clock 25 ppm off) and films the
synthetic camera; `host/tests/hosted_client.rs` checks the client's routes
and refusals and a recording's clock fit against the fake phone's true
clock, `host/tests/record_e2e.rs` records it with the binary and replays
the capture against the truth. `host/tests/live_decode.rs` encodes the
synthetic camera with libx264 and libx265, writes the units with the host's
MP4 writer and checks every frame decoded live equals the replay's decoding
of the MP4, pixel for pixel. `host/tests/live_e2e.rs` is a phone made in
Rust that streams the synthetic camera (libx264 access units at 30 frames a
second on its camera clock, its records, the IMU, the pings, `STATUS`, its
stills when asked) over TCP to the binary, both ways: `serve`, the phone
leading with `CONFIG` and `COMMAND`s and dropping its connection once; and
`live` against a fake hosted phone, the host's script leading, and again
with a dropped connection and the host ending the stream. It checks what
came back, the capture, the plane and the cloud against the truth, and that
the replay of the capture is the live run.
`LiveHostE2eTest` (in `app/src/test/`) runs the same checks with the app's
own Kotlin for the phone: the scan screen's `RemoteEngine` and
`StreamClient` leading `serve` through the guided flow (the camera check,
the laser plane, a scan with photos, the export), and the hosted node
(`HostedApi`, `HostedStreamer`) led by `live`. In place of the camera and
the encoder, which run on a phone only, it plays a film that the example
`live-e2e-film` renders and encodes as `live_e2e.rs` does, with the
parameter sets before every key frame as a phone's encoder sends them. It
is skipped without `EASYSCANNER_E2E_HOST` (the command that runs the host)
and `EASYSCANNER_E2E_FILM`; `tools/live-e2e.ps1` builds both in WSL, runs
it from Windows and stops the hosts it started, and the `live-e2e` workflow
runs it on Linux ([Continuous integration](#continuous-integration)).
`host/tests/live_faults.rs` is the live host when things go wrong: a
stream that reconnects or is taken over stays connected past the give-up
time, a hosted host connects again only while it has no connection, a
key frame interval or a chunk length that is no time, two `HELLO`s of one
new stream at once, `accept` failing, connections past the caps, a
`HELLO` that trickles in, a phone outside the networks allowed, 36
connections at once, what may wait for the ingest, a still nobody asked
for, the exports and sessions a phone makes, a full disk, an SPS of
pictures too large, a `CODEC_CONFIG` of one kind of set, a note of every
frame.

### Two phones

`easyscanner-host pair <phone a> <phone b> --out <dir> --calibrations <dir>
--strobe http://<board>` takes two phones on one mount into one scan; the
design, the files and what is not tried yet are in
[`../docs/TWO_PHONES.md`](../docs/TWO_PHONES.md). Both are in hosted mode, a on
the left seen from behind the scanner:

```
target/release/easyscanner-host pair http://PHONE:8080 http://PHONE:8080 --out <dir> --calibrations <dir> \
    --strobe http://192.168.0.50 --lock --iso 200 --iso-b 320 --readout-ns 29650000 --readout-ns-b 15000000
target/release/easyscanner-host replay-pair <dir>/<pair_id>
target/release/easyscanner-host readout http://PHONE:8080 --strobe http://192.168.0.50 --lock
```

Each phone's stream is what `live` makes of one: a capture, an engine and a
tracker of its own. `pair` opens both at one frame rate and exposure, gives
both the same commands, and has one strobe board flash while every row of both
shutters is open (`pair_strobe.rs`). For that the board's flash is measured in
the pictures of a, then of b, which takes half a minute at 15 frames a second:
hold the scanner still over the board. `--readout-ns` and `--readout-ns-b` are
the cameras' readouts; `readout` measures one, for a phone may report it wrong.
Without `--fps` the rate is the highest at which one flash fits both however
the two cameras stand to each other.

What both saw of one flash goes to the joint (`joint.rs`), which owns the one
cloud; both phones show it. It needs `<calibrations>/two/pair.json`: without
that, as while the two are calibrated, each phone goes by itself.

A phone that loses its connection does not end the scan. The board flashes for
the other alone, and for both again once it is back; `pair.jsonl` and `status`
on the `--control` port say so. The run ends when it is asked to or when both
phones have ended.

`replay-pair` gives both captures to two new engines and a new joint, one frame
at a time in the order of the flashes, so that every replay is the same. By the
engines' logs it repeats the live run; without logs (`research/pair` renders
such captures) it runs `--script` with `--config` over both.

`host/tests/pair_e2e.rs` runs all of it with two fake phones and a fake board:
every frame said to be lit is held against what the board did.

## Continuous integration

GitHub Actions (`.github/workflows/`) runs on pushes to `main`, `feat/**` and
`ci/**` and on pull requests to `main`; a newer push to a branch cancels its
older runs. `android` runs `testDebugUnitTest assembleDebug` on Ubuntu (JDK 17,
SDK platform 36, NDK 28.2.13676358, apt `libclang-18-dev` via `LIBCLANG_PATH`)
and uploads the debug APK and the JVM test reports; it skips
`LiveHostE2eTest`, which needs the host and its film. `live-e2e` runs that
test: it builds `easyscanner-host` and the example `live-e2e-film` in
release against `host`'s OpenCV (the same cache), renders the film, and runs
`:app:testDebugUnitTest --tests '*LiveHostE2eTest'` with
`EASYSCANNER_E2E_HOST`, `EASYSCANNER_E2E_FILM` and `LD_LIBRARY_PATH` set,
leaving out the Android build of the Rust core (`-x copyRustLibs`: the JVM
tests load no native library); a run without both `report.json`s fails, and
a failed run uploads them, the hosts' logs and the test reports. It runs
only when `app/`, `core/`, the Gradle files or the workflow change;
`tools/live-e2e.ps1` runs the same test on the dev box. `rust` runs `cargo test`
and `cargo clippy` for the pure-Rust packages (`scan-algo`, and
`easyscanner-stream` where it exists). `host` builds OpenCV 4.14.0 from source
(core, imgproc, calib3d, features2d, flann, objdetect only) and runs the tests
of `easyscanner-engine` and `easyscanner-host` on the desktop, in parts at the
same time: the boardless tracker's in three, the host's other unit tests with
all of the engine's, and the host's `tests/`. A new test falls into its part by
itself. Caches: Gradle, the NDK,
`core/target` (Swatinem/rust-cache) and the OpenCV prefix. Nothing is signed or
published.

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
- Added beyond the desktop prototype: posed photo keyframes in a scan
  session (above). Verified: engine e2e on the emulator (still pose 0.2 mm /
  0.02° from truth), and a photogrammetry importer took a synthetic session
  of this layout, under its earlier schema name (all 36 photos selected,
  laser seeds tracked); the still capture itself still needs a run on a real
  phone.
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
  screenshot), the prototype's lookup of the board in a rig's state file (board
  parameters live in Settings; the default is 8x8, 45 mm squares, 33.3 mm markers, DICT_5X5_100).
- Laser colour in the cloud is sampled at the laser pixel (tinted), as in
  the desktop prototype.
- v0.5.0 (2026-12-21) joins the two lines of work after v0.3.1: the guided
  flow, the RWM screens, the scan gates, voxel consensus, the gyroscope and
  ring markers (`feat/marker-pose`), and a rig driven from the phone, its
  sweeps, the phone as a PC's camera and the uploads (`feat/normal-node`).
  The merged app has not run on a phone yet; each part's own state is in its
  section.
- v0.6.0: the rig control, the sweeps and the uploads are gone from the app;
  a PC drives the phone in the [hosted mode](#hosted-mode), which speaks the
  app's own protocol (`easyscanner.hosted` 1, [`../docs/HOSTED.md`](../docs/HOSTED.md)),
  and a guided scan leaves an `easyscanner.scan.v1` session
  ([`../docs/SCAN_SESSION.md`](../docs/SCAN_SESSION.md)). JVM and host tests
  pass; not yet run on a phone.
- v0.7.0: Settings → Keep raw data writes a
  [device capture](#keeping-raw-data-the-device-capture) beside every scan
  session. JVM tests pass; not yet run on a phone.
- `easyscanner-host` (2026-12-21, on Linux in WSL, OpenCV 4.14.0, FFmpeg 6.1):
  the engine's 14 tests pass there, its 11 end-to-end ones among them. A
  synthetic device capture (309 frames the engine processed) replays from its
  raw frames exactly as logged: every frame's events and check values and
  every answer, and the laser plane, `laser.ply`, the export and
  `frames.jsonl` equal the phone engine's byte for byte; against the truth the
  plane is 0.007° / 0.01 mm off, the camera 0.40 mm rms (98 % of frames within
  the e2e tests' 1.5 mm and 0.5 px; the rest are views the phone's engine has
  outside it too), the block's top 0.14 mm rms (0.98 mm at worst) in 5889
  points. From an H.264 film at 0.32 bit per pixel in limited-range BT.709:
  events as logged on every frame, the camera 0.12 mm rms from the phone's own
  result on the same frame, the plane 0.011° / 0.001 mm off the truth, the top
  0.14 mm rms in 6056 points. Without the log the script checks the
  calibration, fits the plane (0.011° / 0.08 mm) and scans the top to 0.13 mm
  rms. Not yet run on a capture from a phone. `easyscanner-host record` against the fake phone: a five-second
  recording (151 frames, H.264) fetched, checked and replayed: the app's
  calibration verified, the camera 0.41 mm rms from the truth, the plane
  0.005° / 0.06 mm, the block's top within 0.21 mm; the clock fit within
  24 µs of the fake phone's true clock over a recording on one machine. Not
  yet run against a phone.
- v0.7.0: the [live stream](#live-stream) both ways: a PC streams from
  the phone in hosted mode and the hosted screen draws its results and its
  cloud; the scan screen runs its [engine on a PC](#the-engine-on-a-pc). JVM
  tests pass, also against the Rust echo host; run on a phone both ways,
  with no board in view (below).
- `easyscanner-host live` and `serve` (2026-12-21, WSL, FFmpeg 6.1), against
  a phone made in Rust on the same machine streaming 416 frames of 1280x960
  (H.264, libx264) at 30 a second: the engine processed all but one or two
  (it takes the newest decoded frame), the camera 0.40 mm rms from the truth
  in the poses sent back (98 % within 1.5 mm and 0.5 px), the plane 0.013° /
  0.1 mm, the block's top within 1.3 mm in about 7000 points; the replay of
  the capture is the live run: every frame's events and check, every answer,
  the plane and `laser.ply` byte for byte. Latency on one machine: the
  phone's 40 ms from exposure to send, then the decoder 38 ms median from a
  `FRAME`'s arrival to its frame (FFmpeg 6 hands a frame on only when the
  next unit comes: about one frame interval and 5 ms of decoding), the
  engine 4 ms, 88 ms from exposure to the `RESULT` sent. Against the app's
  Kotlin side (`LiveHostE2eTest`, the JVM on Windows, the host in WSL, the
  same film): phone-led and hosted, all 416 frames sent and received, 413
  and 415 results back, 108 and 92 ms old (median, on the phone's camera
  clock, the 40 ms before the send included; p95 130 and 99 ms), the poses
  0.40 mm rms from the truth, every command answered, and the replay the live
  run. It found that the host asked for a key frame every second of a clean
  stream (FFmpeg's muxer warning taken for a decoder error; fixed, and the
  decoder now reads FFmpeg's log by its level, so no warning counts as an
  error). The `live-e2e` workflow runs it on Linux. Against a phone: the
  next bullet.
- First runs on a real phone (2026-12-21): a Samsung Galaxy A23 5G
  (SM-A236B, Android 14), app 0.7.0, the host in WSL on the dev box, on the
  same LAN. Hosted, `easyscanner-host live` over Wi-Fi for 20 s, the camera
  locked (its autofocus failed once in a dark scene, then the lock held
  100 ms at ISO 2432; the stream opened with `--exposure-ns 30000000 --iso
  3200`), HEVC 1440x1080 at 30 fps: 601 frames sent and received, none
  dropped, 601 decoded, 600 processed, 598 results sent back, no key frame
  asked, 17576 IMU samples. Every frame's record carried its capture
  result's metadata: exposure 30 ms, ISO 3200, frame duration 33.33 ms,
  rolling-shutter skew 20.09 ms (`SENSOR_ROLLING_SHUTTER_SKEW` at
  1440x1080). The phone's own result latency, from the exposure to the
  result back on its clock, was 228 ms, with the Wi-Fi ping to the phone
  66–241 ms at the time. The replay of the capture is the live run (events
  600/600, check 600/600). Phone-led, the scan screen's engine on the PC
  (`serve`), the phone connected over USB through `adb reverse tcp:8090` to
  127.0.0.1:8090, for 69 s: the hardware HEVC encoder
  (`c2.qti.hevc.encoder`) at 1440x1080 and 30 fps, 2072 frames received,
  none dropped, all decoded, 2071 processed, 2068 results sent; the phone's
  chip showed the PC's results 222 ms old; the replay is the live run
  (2071/2071). The host's own latencies and clock fit are left out: in
  WSL 2 its clock drifts ([the host on a PC](#the-host-on-a-pc)). No board
  was in view (the phone lay on a table), so no pose, plane or scan was
  checked on the phone: not yet.
- v0.7.0: [frame metadata](#frame-metadata-rolling-shutter-and-motion-blur).
  The engine takes each frame's exposure, rolling-shutter skew and duration
  (host tests on frames rendered row by row, above), and
  [the phone's engine](#the-phones-side) gets them from each analysis frame's
  capture result; the HUD names the blur gate's verdict. JVM tests pass and
  the arm64 library builds; the phone's own engine has not run with them on
  a phone yet, but in a hosted stream a phone's capture results gave them on
  every frame (above).
