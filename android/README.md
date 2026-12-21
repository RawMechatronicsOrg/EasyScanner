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
produced in one place (`core/android/src/board.rs`) so another source can
replace it. The first such source is ring markers, for where the object hides
the board (Settings → Ring markers, off by default): [`../docs/MARKER_POSE.md`](../docs/MARKER_POSE.md).

Besides scanning by hand, the phone works with an
[Orbiter](https://github.com/RawMechatronicsOrg/Orbiter) rig (Settings →
Orbiter): it drives the rig and films its laser sweeps
([Rig mode](#rig-mode-the-phone-drives-an-orbiter-rig)), serves as the Orbiter
server's camera ([Camera for the Orbiter server](#camera-for-the-orbiter-server)),
and sends its scan sessions to a host in the background
([Uploading sessions to a host](#uploading-sessions-to-a-host)).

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
                          the Orbiter rig client (Rig*.kt), the camera for the Orbiter server
                          (CaptureNode.kt, NodeHttp.kt, StillPairing.kt, Camera2Node.kt,
                          CaptureNodeService.kt),
                          the upload of sessions to a host (HostClient.kt, SessionUpload.kt,
                          UploadQueue.kt, Uploads.kt)
  core/                   Rust workspace
    algo/                 pure Rust, host-testable: laser detector, geometry, plane fit,
                          stripe reconstruction, volume ROI, overlay geometry, focus,
                          point cloud + voxel consensus + PLY, gyroscope (camera↔IMU
                          calibration, rotation check, recording), config and
                          calibration file formats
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
| gyro vs board rotation | ≤ 1° | the [gyroscope](#gyroscope-imu)'s check of this frame's board rotation; idle until the camera↔IMU calibration is accepted. Stricter than the gyro's own 2.5° trust threshold, because a cloud point is final |
| tilt vs gravity | ≤ 5° | the accelerometer against where "down" was learned to be in the board's frame. It catches a wrong tilt the gyro has come to follow. Idle until the gyroscope is calibrated and while the phone is being pushed; a board that was moved is noticed after 2 s and learned again |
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

**Seen through** (`voxel.rs`, `carve`): a voxel that a ray passes on its way to a
confirmed surface, from three places 20 mm apart, is removed from the cloud and
from every export: a reflection, or a pose that was wrong the same way twice.
Measuring the place again in between keeps it.

On screen, in-volume points the gates hold back are drawn **red** (the frame
was rejected) or **cyan** (the point was); yellow ones go into the cloud.
The HUD's `gate:` line says why a frame is held (`pose jumped`, `steadying
2/5`, …), the share of the last 30 frames accepted and the prediction jump;
the guided Scan step says it while scanning. The thresholds are editable in
Settings → Advanced → Scan gates (expert mode).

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

## Photo keyframes → dense mesh and texture

Every guided scan runs in a session (expert mode: **Scan → Photos off/on**); with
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
  imu.bin               gyroscope + accelerometer while the session was open (see Gyroscope)
  imu_calib.json        the camera↔IMU calibration in use at the close, if any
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

## Camera for the Orbiter server

The other way round from [rig mode](#rig-mode-the-phone-drives-an-orbiter-rig):
the Orbiter server on a computer drives the rig, and the phone on the arm is
its camera. Settings → Orbiter → **Camera for the Orbiter server** →
*Start serving the camera*. The screen then shows the address to enter in the
server (Orbiter UI → Machine config → Connections → camera URL), for example
`http://192.168.1.23:8080`; the port is Settings → Orbiter → Rig, server camera & host → *Camera port*.

**Which camera.** The mode's screen names the camera the server gets, in
words — *Main camera (id 0) · 4080×3060 · autofocus*, *Ultra-wide camera
(id 2) · 4000×3000 · fixed focus* — and a tap on that line, with the mode
off, chooses another. The lens is named by its angle of view (the focal
length as on a 35 mm frame: under 20 mm ultra-wide, over 40 mm tele); a
camera of several lenses that the phone switches between is its main one.
Unless one was chosen it is the main rear camera — or, should that one have
no manual exposure, the first camera that can be locked. The choice is the
mode's own (`node_camera_id`): Settings → Advanced → Camera & exposure → *Back camera* is the
camera of the app's own scans and is not used here. `/capabilities` says
the same of the open camera: `camera_id`, `lens` (`main`, `ultra_wide`,
`tele`, `unknown`), `equivalent_focal_mm`, `focus_fixed`, `still_size`.

The phone answers as a **capture node**: the HTTP contract of the owner's
CameraStreamer app (`docs/CAPTURE_API.md` there) as the server's
`camera_io.py`, `camera_stream.py` and `phone_sensor.py` use it, so the server
needs no change and does not know it is EasyScanner. `GET /status` says
`"app": "camerastreamer"` — what the server recognises a capture node by —
plus `"vendor": "easyscanner"` and the app's version.

| route | what |
|-------|------|
| `GET /status`, `GET /capabilities` | state (`ready`), mode (`locked` / `metering`), whether the camera is settled on its profile, the profile and its fingerprint, shot counts, battery and storage; the camera's `sensor_orientation`, which lens it is (`lens`, `focus_fixed`) and what it can be set to |
| `POST /lock`, `/profile`, `/unlock` | meter focus, exposure and white balance once and freeze them; patch the profile (`exposure_ns`, `iso`, `focus_diopters`, `torch`); back to auto |
| `POST /shots` `{id, meta, wait}` | one full-resolution still on the locked profile; answers when the exposure is over (`wait: "exposed"`), so the rig may move on; a known id is never shot twice |
| `GET /shots/{id}.jpg?wait_ms=` | the JPEG once it is written, with `X-Shot-Sha256` |
| `GET /shots/{id}`, `DELETE /shots/{id}`, `GET /shots` | the shot's record — state, the frame as the sensor reported it (`exposure_ns`, `iso`, `focus_diopters`, `sensor_timestamp_ns`), `verified` and `deviations` against the profile; free the phone's copy; what it still holds |
| `GET /video` | the preview, MJPEG, sensor-native like the stills, about 640 wide at up to 10 fps |
| `GET /sensors.json` | tilt: the rotation vector and the accelerometer in IP Webcam's layout |
| `POST /record/open`, `/start`, `/stop`, `/close` | a recording: the film of the sweeps between a scan's stops, the rig's clock log beside it and, with `imu_hz`, the phone's inertial samples (below) |
| `GET /record/{id}`, `GET`/`DELETE /record/{id}/files/{name}` | the recording's state, its files with size and SHA-256 (also as `X-File-Sha256`); free one the server has stored |

Stills are held in the app's cache until the server deletes them, and all of
them are dropped when the mode stops. A shot record also carries, under
`easyscanner`, the camera intrinsics the app holds — when it was calibrated
with this camera at the focus the still was shot at; the server ignores it
today. The board pose at the exposure is not added: it would put the whole
detection engine into this mode's loop.

**Recording** (Orbiter `docs/SWEEP.md`, "Capture node: recording"; record
version 2 as the Normal Scanner's `docs/CAPTURE.md` has it). `/record/open`
`{rec_id, rig, chunk_s, fps, bitrate, bitrate_mode, exposure_ns, iso,
imu_hz}` sets the encoder up next to the stills on the locked profile and
starts logging the rig's clock (`GET /poses` about ten times a second, into
`rig_NNNN.jsonl`); `/start` and `/stop` film a stretch into chunks of about
`chunk_s` seconds, `video_NNNN.mp4` with a sidecar `video_NNNN.json` of its
frames; `/close` writes `run.json`. A file is listed once it has its final
name (it is written as `.<name>.part`) and stays until the server deletes
it. No request about the recording or the stills for 60 s closes it as
`failed`. `/capabilities` says `record.version` 2 and `record.imu`, what the
phone's sensors are: `{"kinds": [1, 2, 3, 4], "max_hz": 500}` (`null` on a
phone with neither a gyroscope nor an accelerometer).

- **`imu_hz`** (0–1000, absent or 0 for none): the gyroscope and the
  accelerometer, and their uncalibrated twins where the phone has them,
  listen at about that rate from the open to the close — between a stop and
  the next start too — through `ImuSource` (its own thread; the same class
  the app's scan uses at 200 Hz, which is unchanged). Rates above 200 Hz
  need `HIGH_SAMPLING_RATE_SENSORS`, which the app declares (granted at
  install). Every 100 ms what they gave goes into `imu_NNNN.bin`, a sequence
  of its own, cut once a file holds `chunk_s` of sensor time and at the
  close; the files, read in order, are one stream. Each is an
  `easyscanner.imu.v1` file (the layout of `imu.bin`, [below](#gyroscope-imu),
  byte for byte): kinds 1 gyroscope, 2 accelerometer, 3 gyroscope
  uncalibrated (the raw rate without the system's bias correction), 4
  accelerometer uncalibrated, x/y/z in Android's sensor frame, `t_ns` the
  event's `CLOCK_BOOTTIME`. Its header: `schema`, `chunk`, `clock`
  (`boottime`), `requested_hz`, `camera_timestamp_source`,
  `boot_minus_mono_ns` (read at the open), `sensors` (per kind: `kind`,
  `name`, `vendor`, `resolution`, `max_range`, `min_delay_us`) and `dropped`
  (samples lost to a full buffer since the open, as that file began). The
  record answer gains `imu`: `requested_hz`, `chunks`, `samples`,
  `dropped`, `error`; `run.json` gains the totals `imu_chunks`,
  `imu_samples` and `imu_dropped` (drops after the last file began are in
  no header). A drain or a file that fails ends the IMU's part at once —
  the sensors off, the half-written file deleted, the reason in
  `imu.error` — and the recording closes `failed` with it; a close never
  drains beside a drain still under way (it waits 2 s, then gives the last
  file up).
- **The camera's geometry**: the `camera` block of the record answer gains
  `intrinsics` as the phone reports them — `calibration` `[fx, fy, cx, cy,
  s]` (`LENS_INTRINSIC_CALIBRATION`, pixels of the pre-correction active
  array), `distortion` (`LENS_DISTORTION`, `[k1, k2, k3, p1, p2]`),
  `pose_rotation` (x, y, z, w), `pose_translation` (m), `pose_reference`,
  `pixel_array`, `pre_correction_active_array`, `active_array_rect`,
  `physical_size_mm`, and from the first capture result of the session with
  the encoder `crop_region`, `distortion_correction` (`off`, `fast`,
  `high_quality`) and `video_stabilization` (`off`, `on`,
  `preview_stabilization`). The film's requests ask for both off where the
  camera offers the control; a camera that offers no such control says
  `off`, and `null` there means the mode could not be read (no result in
  1 s). What the characteristics lack is taken from that result; a key the
  phone does not report is `null`. Every frame of a
  sidecar gains `focal_length_mm`, `lens_state` (`stationary`, `moving`) and
  `intrinsic` (that frame's `[fx, fy, cx, cy, s]`, or `null`); the phone's
  own sweep writes them too.

- **A foreground service** (`CaptureNodeService`) with a notification that
  shows the address and has a Stop action. It holds the camera, a wake lock
  and the Wi-Fi lock; the screen stays on while the mode's screen is shown.
  Leave that screen in front for a scan: with the screen off Android puts
  the Wi-Fi back into power saving, and the answers get slow.
  Permissions it adds: `FOREGROUND_SERVICE`, `FOREGROUND_SERVICE_CAMERA`,
  `POST_NOTIFICATIONS` (asked on Android 13+; refused, the service still
  runs) and `WAKE_LOCK`.
- **Only on the local network, only while on.** It listens on the Wi-Fi
  interface's own address, not on every interface, and nothing listens when
  the mode is off. There is no token: the server's client sends no
  credentials, so a token would only lock the server out. Who is on that
  Wi-Fi can use the camera while the mode is on. What they can cost the
  phone is bounded: 32 connections at a time (the next is told `503`), a
  request that has begun must be whole within 10 s, bodies up to 256 KB.
  A preview whose viewer has stopped reading gives its connection back
  when somebody new connects. The phone may change access points: the
  listener stays on its Wi-Fi network while that one has an address and
  moves when it has not.
- **One master at a time.** The mode is switched on and off on its own
  screen and nowhere else. It does not start while a scan of the app's own
  is open; while it runs, the scan screen and the rig screen send the user
  back to it, the phone sends nothing to the rig, and no session is
  uploaded. The QR scan in Settings is refused meanwhile: the camera app
  would take the camera from the server.
- **A camera that is taken comes back.** Another app that opens the camera
  takes it from the mode: `/status` says `error`, and every still on its way
  fails at once. When the camera is free again the mode opens it again, on
  the profile it was locked on — a camera that fails again is tried at
  growing intervals, up to 30 s. A camera whose white balance could only be
  frozen (`auto_locked`, below) comes back unlocked: its white balance
  cannot be put back without metering, so the server is told to lock again
  (`409`) rather than left with a profile that looks the same and is not.
- **Lock before a scan.** The server refuses to scan on a camera that is
  not locked. *Lock focus + exposure* on the phone, or Lock in the server's
  camera panel, meters once and freezes exposure time, sensitivity, focus
  distance and white balance. It needs a camera with manual sensor control
  — of the exposure; nothing else is asked of it. A lens that does not move
  (closest focus 0 dpt: many ultra-wides) is locked by construction: no
  autofocus run, `focus_fixed: true` and `focus_diopters: 0` in the profile
  and in `/capabilities`, a `/profile` without a focus (one sent all the
  same sets nothing), and no still held against its focus. Refused are a
  camera without manual exposure and one that focuses by itself but takes
  no distance by hand. A lock meters for at least 0.8 s on frames of its
  own before it takes the exposure for settled: a camera calls itself
  converged on where it stood until it has seen the new light (the torch
  just lit).
  The white balance is kept as the gains that were measured and set by hand
  from then on (`wb_mode: "manual"`, `wb_gains` in the profile and in its
  fingerprint), so an unlock and a lock on the saved profile give the same
  colour; a camera that does not take gains by hand has it frozen where the
  metering left it (`auto_locked`). The lens's distortion correction is
  switched off, as in the app's own scans: the stills have the geometry the
  app's intrinsics describe. A still counts as shot on the profile
  (`verified`) within 3 % of its exposure time and sensitivity and 0.1 dpt
  (or 5 %) of its focus — a camera rounds what it is asked for to its own
  steps. A shot asked for while the camera is still moving to its profile
  (the torch just switched) waits up to 3 s for it before answering `503`.
  Unlocked, the torch is off.
- **Never one pose's photograph under another's name.** A still's JPEG and
  its result arrive on two paths; they are paired by the sensor timestamp
  both carry (`StillPairing.kt`), whatever their order and however many
  stills are on their way. On a camera that does not stamp its JPEGs they
  are paired by order only where nothing can be confused — one still on
  its way, one JPEG that arrived after it was asked for, no JPEG still owed
  to a shot that gave up; otherwise the shot fails (`500`, `failed`), which
  the server sees. A still the camera says nothing more about fails after
  10 s.
- **The code.** `CaptureNode.kt` (the contract), `NodeHttp.kt` (a small
  HTTP/1.1 server with keep-alive; the platform has none) and
  `StillPairing.kt` have no Android classes and are tested on the JVM, the
  first two over real HTTP with the request sequences the server sends: a
  shot from exposure to fetch to delete, a
  fetch before the file is there, the checksum, a lock that fails, two shots
  at once, a phone that is not ready or not locked, a shot that fails, a
  retried id, a camera that settles a moment late, a preview that has no
  new frames, `HEAD`, a malformed length, one connection too many, a request
  sent a byte at a time, a preview nobody reads; and the pairing of JPEGs
  to shots on its own. `Camera2Node.kt` is the camera,
  `CaptureNodeService.kt` the service; neither runs in a JVM test.

Where this differs from CameraStreamer: routes the server does not use are
not there (`/photo.jpg`, `/preview.jpg`, `/cameras`, `/settings`,
`/focus/sweep`, the H.264 stream); a shot goes from `queued` to `exposed`
without an `exposing` state; a lock that does not settle is an error (`503`)
rather than `200` with `"settled": false`; the profile has the five fields the
server reads plus `wb_gains`; shot records do not outlive the mode — stop
it during a scan and the stills the server has not fetched yet are gone
(`404`, which the server takes as final).

Not run on a phone or against the server. The server's tilt display assumes
the lens at right angles to the arm (`el = lens_pitch + 90` in its
`phone_sensor.py`), while rig mode's levelling assumes the camera looking
along the arm: on the rig, one of the two is 90° off — which one depends on
how the phone is clamped.

## Uploading sessions to a host

A host — the Orbiter server, later a service in front of a GPU farm — takes
in the sessions the phone recorded
([`docs/HOST_API.md`](https://github.com/RawMechatronicsOrg/Orbiter/blob/main/docs/HOST_API.md)
in Orbiter). Storage on the phone comes first and nothing about saving a scan
changed: a session is written, copied to Download and shown in Scans exactly
as before, and the upload only reads what was saved. It runs on its own
low-priority thread, never on the scan's.

- **Settings → Orbiter → Rig, server camera & host → Host.** *Host address*: the Orbiter server, like
  `192.168.1.10:8000` (port 8000 when none is given), or an `https://`
  address; empty sends nothing. Plain HTTP is taken only for an address on
  the local network — the token would otherwise cross the internet readable.
  *Host token* when the host asks for one. *Upload on Wi-Fi only*, on by
  default. *Read the address from a QR code* takes a picture with the
  phone's camera app and reads the code in it with OpenCV, which the app
  carries anyway — no scanner library and no Play services. The code holds
  the address (`http://192.168.1.10:8000`), or the address and the token as
  `{"host": "…", "token": "…"}`. Nothing is set before the address was shown
  and confirmed: a code is easy to put in front of a camera. A token is one
  host's — a code for another host without a token clears the one that was
  set. A token is printable ASCII without spaces, what a header can carry.
- **What is sent, and when.** A session goes to the host as it grows: the
  session (`session.json`, written with the first photograph), each
  photograph with its row as soon as the core has named it, the cloud
  snapshots (`laser.ply`, `scan.ply`) whenever they are written anew, and,
  once the scan is closed, the finish with the number of photographs — the
  host seals the session only if it holds exactly that many. A scan without
  photographs has no `session.json` and is nothing a host takes.
- **Which sessions.** The ones recorded since the host was set go by
  themselves; older ones wait for *Upload* in the scan's view, so naming a
  host does not send every scan ever made.
- **Resuming.** Every pass starts by asking the host what it holds
  (`GET /host/sessions/{id}`) and sends only what is missing, so nothing is
  uploaded twice — not after a dropped connection, a lost answer, the app
  being closed, or days later. What the host refuses for good (another
  session under the same id, a sealed session the phone has more
  photographs for, a bad file) is marked failed and not retried by itself.
  What passes is waited out: a host that is down or busy (`5xx`, `408`,
  `429`), a network that is gone, a sign-in page answering in the host's
  place. A token that is refused (`401`, `403`) waits for the setting.
- **One session never holds up the others.** A pass ends early for one
  thing only: a host that does not answer at all, which is the same for
  every session. When a request got no answer the host is asked once more,
  for nothing in particular; silence again ends the pass. As long as the
  host is there, whatever does not go through holds up that session alone —
  the next one is asked for in its turn, and the pass comes back later.
- **What is given up, and what never is.** What the host says of itself —
  unwell, busy, its disk full — and an answer that takes too long pass with
  time: such a session waits, however often. Only a connection that broke
  on a file while the host answers before it and after it counts against a
  session; with nothing new arriving in five such passes in a row it is
  marked failed and waits for *Retry upload*. That is what a host looks
  like that closes the connection on a file too large for it, and no number
  of tries would change it. A scan that is closed is tried at once, also
  while the job is waiting out a delay. While a session is in such trouble
  the job comes back by its delay: a scan still being recorded is followed
  less closely meanwhile, and goes at once when it is closed.
- **In the background.** The work is a `JobScheduler` job
  (`UploadJobService`, the platform's own; no dependency). It runs with the
  app closed, waits for the network the settings ask for — one without
  internet counts, the host may be on the LAN — and comes back with a
  growing delay after a failure. A host at a plain-HTTP address is on the
  local network: it is reached over the Wi-Fi (or a cable) also when that
  has no internet and the phone's default network is the mobile one; a VPN
  the job was given is used only when it has a route of its own to the
  host's address.
  Android may stop a job after some minutes; it stops between two files and
  is rescheduled, and one pass runs at a time. The job is not kept across
  a restart of the phone (that would need the boot permission): the next
  start of the app picks the uploads up again.
- **In Scans.** Each session shows where it stands: not uploaded, upload
  queued, uploading n of m, uploaded n so far (the scan is still open),
  upload waiting with the reason, uploaded, or upload failed with the
  reason. The scan's own view has the same line and a button: *Upload*,
  *Retry upload*, *Upload again*. The state is kept next to the session in
  `.upload.json`, a dot-file that neither the copy to Download nor the
  upload takes along.
- **The code.** `HostClient.kt` (the routes), `SessionUpload.kt` (one
  session, one pass), `UploadQueue.kt` (which sessions, and what is written
  down about each) have no Android classes and are tested against
  `FakeHost`, a host on the loopback interface with the real one's rules:
  the whole way, a break at every request, a lost answer, a stop, conflicts,
  a refused token, a host that is down, busy, slow or cannot store, a
  session it keeps failing on, a sign-in page, a file that never goes
  through, a network that goes away in the middle of a file, a cloud not
  sent twice. `Uploads.kt` is the Android side:
  settings, the job, and what `MainActivity` tells it — a session opened, a
  photograph added, the clouds written, the session closed by the core.

Not checked against the real Orbiter server, and not run on a phone. Limits:
a scan that is discarded after some of it was sent stays on the host as an
unfinished session (the host has no route to delete one); the stripe
sidecars the desktop workbench writes do not exist on the phone and are not
sent; reconstruction on the host is not part of its API yet.

## Rig mode: the phone drives an Orbiter rig

Settings → Orbiter → **Rig control** opens a screen that finds an
[Orbiter](https://github.com/RawMechatronicsOrg/Orbiter) rig on the local
network and drives it by hand over the rig's own HTTP API, with no computer
in between: live azimuth and elevation, jog buttons (1°, 5° or 15° a press),
motors on and off, the three flash LEDs (cross-polarised, parallel-polarised,
neutral; one at a time), the line laser, a Stop button that is always on
screen, and levelling the arm from the phone's tilt. The rig can be driven
from the Orbiter server's browser UI at the same time
([Sharing the rig](#sharing-the-rig)). It is the first step of the phone
becoming the rig's camera head and master; the guided scan and the four
expert modes do not know it exists. There is no automatic capture plan yet.

**Finding the rig.** The firmware advertises the mDNS service
`_orbiter._tcp`; the screen searches for it with Android's `NsdManager`
(`RigDiscovery.kt`) and connects to what it finds — first to the address
typed in Settings → Orbiter → Rig, server camera & host → *Rig address* when there is one, then to the rig of last
time, then to whatever the search shows; other rigs in view are listed to
tap. Before anything is sent, `GET /health` must show an Orbiter rig with an
API version the app knows. Rigs whose firmware predates `api_version` and
`capabilities` work: the elevation travel then defaults to −25…+90°.

**Permissions**, all granted at install, none with a prompt:

| permission | why |
|------------|-----|
| `INTERNET` | Any socket at all: HTTP to the rig, `NsdManager`'s search, and the upload of sessions to a host. While the app targets API 36 it also covers local-network access; targeting API 37 will need `ACCESS_LOCAL_NETWORK`, a runtime permission. |
| `ACCESS_NETWORK_STATE` | To send the requests over the Wi-Fi network by name. On the rig's own access point there is no internet, and Android would otherwise route them to mobile data. Also for the upload job to wait for a network. |
| `CHANGE_WIFI_MULTICAST_STATE` | The multicast lock without which Android 12 and older do not hand mDNS answers to `NsdManager`. |

The rig has no TLS, so cleartext HTTP is permitted
(`res/xml/network_security_config.xml`). Android can limit cleartext to named
hosts but not to private address ranges, and the rig's address comes from
DHCP, so the limit is kept in code: `RigClient` only gets addresses that
`RigAddress` accepts — private, link-local and loopback IPv4, and `*.local`
names — and the uploader's `HostClient` takes plain HTTP only for such an
address and `https://` for any other. The client is the platform's
`HttpURLConnection`, with no added dependency: a few small JSON requests to
one host need nothing more. Each request closes its connection, so a
connection the rig's small server already dropped is never reused.

**The client** (`RigClient.kt`, `RigProtocol.kt`; no Android classes) is what
the capture plan will reuse: read the state; move to an azimuth and elevation
and return when the move is really over; motors, light, laser; stop. A move
is followed through `runner` in `GET /state` by the `task_id` the `202`
named, and ends as done, failed, timed out (the rig's verdict, or the app's
own clock when the rig never reports an end), busy (`409`, nothing started),
stopped (here, or by another client's stop), or out of range (elevation
outside the travel is never sent). A rig
that drops off the network during a move is an error, not an outcome: it may
still be moving. Errors say which of five things happened: unreachable,
timeout, refused (with the rig's own message), held (another client has the
control lease), bad reply.

### Levelling the arm from the phone

The rig's elevation zero used to be set with a spirit level on the arm. The
phone on the arm knows where down is, so it can do it: with the phone in its
clamp, camera looking along the arm at the platform, the screen shows the
arm's elevation as the phone measures it next to the rig's encoder reading
and their difference, and **Set the rig's elevation zero from the phone**
rewrites the encoder zero so that the two agree. The arm does not move.

- *Geometry.* Orbiter defines elevation 0° as the arm horizontal and +90° as
  the arm vertical with the camera looking straight down (its
  `docs/ARCHITECTURE.md`). So the arm's elevation is the angle of the
  camera's optical axis **below** the horizontal. The gravity sensor reports
  the upward direction in the phone's frame; the back camera looks along
  the phone's −z; the elevation is `atan2(g_z, |g_xy|)` — +90° lying flat
  with the screen up, 0° upright. A turn about the optical axis (portrait or
  landscape in the clamp) changes nothing.
- *The zero.* The firmware reports `wrap180(el_sign · (raw − zero))`
  (`el_user_from_raw`), so the new zero is `zero + el_sign · (reading −
  target)`, wrapped to [0°, 360°), sent as `POST /calibrate
  {"axis":"el","mode":"explicit","el_raw_deg":…}`. It is computed from
  `GET /state` alone: `raw` there is the encoder angle after the firmware's
  motor-calibration correction, the frame the zero lives in, while
  `GET /test/encoder` gives the uncorrected sensor angle. `/test/encoder` is
  read only to see that the sensor answers at all, right before and right
  after the state is taken — when it does not, `/state` repeats the last
  good angle.
- *Measuring.* The gravity sensor (the accelerometer where there is none),
  averaged as a vector over the last 1.5 s, and used only while the phone is
  still: samples within 0.3° RMS of their mean, the two halves of the window
  within 0.1° of each other, the mean as long as gravity (`TiltAverager`).
- *Refusals.* Not while anything moves or spins, not while the phone is not
  steady, not when the elevation encoder does not answer, not when the
  firmware does not report `el_sign`. It asks before writing, showing the old
  and the new zero, and works the zero out again at the moment of writing: if
  the phone or the rig moved since the question, nothing is written. After
  writing it reads the state back and shows what difference is left.
- *Settings → Orbiter → Rig, server camera & host → Camera pitch in the clamp*: how many degrees the clamp tips the
  camera below the direction the arm points (default 0; its nominal value
  comes from the clamp's CAD model, a machine calibration will refine it). It
  is taken off the phone's angle.
- *Expected accuracy.* The average is quiet — about 0.01° of noise — and
  repeats to about 0.1°. What limits it is the accelerometer's own zero
  offset, which no averaging removes: a few tenths of a degree on a phone
  whose sensor was trimmed at the factory, up to 1–2° on one that was not,
  and not the same at every tilt, so the pitch setting can absorb it at one
  elevation only. To see what a phone does: flat on a level table, screen up,
  it should show +90°. For comparison, the encoder resolves 0.088° and a
  `/move` arrives within ±1°. Other limits: the measurement is against
  gravity, so a rig standing on a slope gets a zero that is level to the
  world, not to its own base (as with a spirit level); and gravity says
  nothing about azimuth.

### Sharing the rig

The rig can be driven from this screen and from the Orbiter server's browser
UI at the same time. Newer firmware has a control lease and a universal stop
for that; the app reads `capabilities` in `GET /health` and works without
either on a rig that predates them.

- **Who drives.** While somebody holds the lease (`control` in
  `GET /state`), the screen says "Controlled by …" with the time left on the
  lease. The rig then refuses what this phone sends — a move, motors on,
  light or laser on, a new zero — and the app says that the holder is
  driving, not that something failed. Reading, Stop, laser off, light off
  and motors off always go through.
- **Driving by hand claims nothing.** With no lease held, the phone and the
  browser both drive. *Take over control* is an explicit step behind a
  confirmation: a forced claim, after which the rig refuses the other side.
  The phone then keeps the lease alive while the screen is shown (15 s,
  renewed every 5 s) and gives it back with *Release control* or on leaving
  the screen; giving back a lease the other side has taken meanwhile is not
  an error. If the lease runs out instead, the firmware switches the laser
  and the lights off.
- **In the client**, for the capture plan to come: `claim(ttlS, force)`,
  `renew()`, `release()`, `holdsLease`, with an owner id made once per
  install (`es-xxxxxxxx`) and the label `EasyScanner <model>`. The header
  `X-Orbiter-Owner` goes out with every request, lease or not: a lease the
  rig still holds for this install — a release that got lost, the app
  restarted — would otherwise lock the phone out of its own rig, and without
  a lease the header means nothing. A refusal by a held rig is
  `RigException.Kind.HELD` and names the holder.

### Safety

- **Leaving switches off what is the phone's to switch off.** When the
  screen stops being shown — back, home, another app, the screen switching
  off — and when another rig is taken, the app switches the laser and the
  light off, whoever switched them on, and stops a move this phone started.
  A move or a spin started from the browser is left running: the phone
  walking away must not kill somebody else's capture, and Stop is there for
  that. Each step is tried even when another fails. From that moment the
  client refuses to switch anything on or start a move, and the switch-offs
  wait for a switch-on that is still on its way, so a "laser on" tapped just
  before cannot land after them; a jog whose `/move` is still on its way is
  halted as soon as the rig has taken it. A failure is shown at once in a
  toast (after Back there is no screen to return to) and on the screen on
  return. A process that crashes or a phone that runs out of battery cannot
  do any of this.
- **Which move is the phone's.** The task the rig named in its `202`, for as
  long as the rig could still be running it: past the move's timeout the
  firmware has ended it, and what runs then is somebody else's. A later task
  in the rig's one slot is another client's. A rig that restarted counts its
  tasks from 1 again, so the same number may be somebody else's move: its
  `uptime_ms` in `/health` is compared with what it was when the move was
  taken. On leaving, a move that cannot be seen — the state unreadable — is
  reported and not stopped blind, because by then it may not be the phone's;
  the move then ends as failed, not as "stopped". Stop, which the user asks
  for, halts what it cannot see.
- **Stop** stops everything, whoever started it. It has its own thread and
  never waits for a running command; laser off, light off and motors off do
  not wait for one either.
  - *A rig with `POST /stop`*: that one request. The firmware aborts a move
    — also one it has accepted and not yet started — both spins and a motor
    calibration, and the drivers stay as they were, holding the axes.
  - *A rig without it*: a spinning axis is stopped with `POST /spin/stop`,
    sent only for an axis that spins — with nothing spinning that firmware's
    handler releases the motion mutex whoever holds it, and during a `/move`
    that is the runner task: an assert, a reboot of the rig in the middle of
    a move. A `/move` cannot be aborted there, so it is halted the only way
    there is: the motor drivers are switched off, which leaves both axes
    free — an arm with a phone on it can then sink. Inside the firmware the
    halted move keeps stepping until its timeout (15 s at most), and motors
    on in that time would let the arm drive on to its old target: the
    client refuses motors on while the rig still shows a task running, and
    the button is disabled. When the state cannot be read, the motors are
    cut all the same. With nothing moving the motors are left as they are,
    so an arm that is being held stays held. The message says which of the
    two happened: held by the rig, or cut and free.
  - *A stop in the moment a move is being sent* is not lost. The runner
    starts a move a moment after it answered `202` — first the state says
    "running", then the motors are switched on — so on that firmware a cut
    that lands before is undone. The move therefore halts its own task: it
    waits for the task to show, cuts, and counts it as halted only when it
    saw it twice in a row with the motors off. A Stop pressed between the
    tap on a jog and the jog being sent stops it before it is sent. When the
    answer to the `/move` itself is lost on a weak network, the rig is asked
    what it runs. Only the task numbered right after the one in the slot
    when the move was sent can be the phone's, and only if the slot was free
    then (a task running there means the phone's move was refused as busy):
    that one is halted before the error is shown, and anything else is left,
    with a note to press STOP should the rig move. The firmware does not say
    who started a task: two clients sending a move in the same instant, with
    the phone's answer lost, cannot be told apart — a client that must be
    sure holds the lease.
  - Stop never waits long behind a halt that leaving has under way: a
    moment, and then it halts on its own; doing it twice does no harm.
- **A jog is its step and no more.** An elevation jog is cut short at the
  end of the travel, never moves against its button and never further than
  its step. A rig whose zero is not set reads anything; from a reading far
  outside the travel no jog is made at all (level the arm first), instead of
  a "5° up" that becomes 80° down to the nearest limit.
- **The laser is never on unseen**: while the rig reports it on, a red bar
  across the top says so and the button is red — also when the rig has
  stopped answering, from its last word.
- **One rig, one network.** Commands go only to an address where `/health`
  showed an Orbiter rig, over the Wi-Fi network it was seen on. When the
  phone changes network the rig is asked who it is again before anything is
  sent there: the same address may be another device. Until the answer is
  in, the rig as it was known stays in use, so Stop is never waiting. If the
  board's MAC address is the same, the same client carries on over the new
  network, with the move it started and a lease it holds; if another rig
  answers there (two rigs on their own access points share one address), the
  first is left and nothing known of it is carried over.
- A move switches the motors on by itself (the firmware does). Jog targets
  are absolute angles worked out from the last state, and every command is a
  state or a target, so one sent twice does no harm. A move is not started
  on firmware whose `/state` has no task runner to follow it by.
- The tests never talk to a rig: `FakeRig` is a small HTTP server on the
  loopback interface that answers like the firmware — with and without the
  lease and `/stop` — starts a move a moment after its `202`, shows it
  running before it switches the motors on and moves it only with the motors
  on, as the firmware does, and records as a violation any request the real
  firmware accepts and then misbehaves on (a `/spin/stop` during a move,
  motors on over a halted move).

Not checked on hardware yet: nothing here has been run against a real rig or
on a real phone, and the screen itself has not been seen on a device. The
lease and `/stop` were written from their contract and then compared with
the firmware source that implements them, which had not been flashed or
committed at the time. The first run should go in this order — state only;
lights; levelling with the arm clear; one small move; then the browser
alongside.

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
  `HIGH_SAMPLING_RATE_SENSORS` for the capture node's recordings, which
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
  offset remains (the timestamp marks the start of the exposure, the board
  is seen around mid-exposure and mid-readout, the sensor pipeline adds its
  delay), and the calibration estimates it. It moves by half an exposure
  time when auto-exposure changes — a few ms, ≈ 0.1° at 20 °/s, far below
  what the uses need.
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
  with `v_cam = R_ci·v_imu` and `t_imu = t_cam + base + offset`. An entry
  solved with another timestamp source, or implausible, is ignored.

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
           schema, units, frame, clock, camera_id, camera_timestamp_source,
           camera_to_imu_base_ns, boot_minus_mono_ns, calibration, sensors
then       24-byte records, little-endian: i64 t_ns | u32 kind (1 gyro rad/s, 2 accel m/s²) | f32 x y z
```

Each kind is in time order, the two come interleaved in batches (sort by
`t_ns`). `imu.record` turns it off. **HUD**: the `gyro` line (rate,
calibration progress or fit, this frame's disagreement); event bit 16 when a
calibration is saved. Config keys (`imu` section): `enabled`, `smooth`,
`smooth_tau_s`, `disagree_deg`, `record`, `boot_minus_mono_ns`, `sensors`,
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
gradlew testDebugUnitTest    # Kotlin tests: governor, wizard, PLY reader, rig client, levelling, uploads, capture node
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
- v0.5.0 (2026-12-21) joins the two lines of work after v0.3.1: the guided
  flow, the RWM screens, the scan gates, voxel consensus, the gyroscope and
  ring markers (`feat/marker-pose`), and the Orbiter rig, its sweeps, the
  server's camera and the uploads (`feat/normal-node`). The merged app has
  not run on a phone yet; each part's own state is in its section.
