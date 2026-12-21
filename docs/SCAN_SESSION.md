# The scan session: `easyscanner.scan.v1`

What EasyScanner writes for every guided scan: the photographs with their
poses, the laser cloud, the scan gates' log and the inertial samples, in one
folder. It is the app's own output and depends on no other program. It is
meant for photogrammetry tools that import it, each through an adapter of
its own.

**Status.** This is version 1, as the app writes it from version 0.6.0.
Versions before wrote the same files under another schema name, with
another IMU header ([Changes](#changes)). Keys kept from the layout the
format began as are marked *compat* below: they stay in version 1 and may go
in a later version.

Paths: `app/` is `android/app/src/main/java/com/rawmechatronics/easyscanner/`,
`core/` is `android/core/`. What the phone serves to a host is another format:
[HOSTED.md](HOSTED.md).

## Where

- On the phone: `/sdcard/Android/data/com.rawmechatronics.easyscanner/files/sessions/<session_id>/`.
- On Finish the folder is copied to `Download/EasyScanner/<session_id>/`
  through MediaStore, where a computer sees it over USB. The copy leaves out
  dot-files, `*.tmp` and `exported.json`.
- `session_id` is the local time the session opened, `yyyyMMdd-HHmmss`, with
  `-2`, `-3`, … when that name is taken. A folder that exists is never
  written into.

A session opens with a scan and closes on Finish, on Discard (the folder is
deleted), when the board, the camera or its calibration changes, or when five
stills in a row fail. Leaving the screen keeps it open. A session in which
nothing was captured is deleted.

Code: `MainActivity.startPhotos`, `app/SessionExport.kt`,
`core/engine/src/engine.rs` (`open_photos`, `checkpoint`),
`core/algo/src/photo_session.rs` (`PhotoSession::open`).

## Layout

```
<session_id>/
  session.json          what the session is: board, frame, volume, the camera and its K at the photo size
  photos.jsonl          one row per photograph
  photos/left_0001.jpg  the camera's JPEGs, sensor-native
  laser.ply             the laser cloud's confirmed points, board-centred
  scan.ply              the same points over the board's corner, Z up
  frames.jsonl          one row per posed analysis frame: what the scan gates saw and kept
  imu.bin               gyroscope and accelerometer while the session was open
  imu_calib.json        the camera↔IMU calibration in use at the close
  exported.json         marker: the folder was copied to Download
```

| File | Written | For |
|---|---|---|
| `session.json` | With the first photograph, once | Everything that holds for the whole session |
| `photos.jsonl` | One row appended per photograph, after its JPEG is in place | Where each photograph was taken from |
| `photos/left_NNNN.jpg` | As each still lands; numbered from 0001 | Texture and dense reconstruction |
| `laser.ply`, `scan.ply` | Whole, at every pause, when the app leaves the screen and on Finish, when the cloud has points the files lack | The scan's result |
| `frames.jsonl` | Buffered; written every 30 rows (about a second) and at the same moments as the clouds | Diagnosis of a scan |
| `imu.bin` | From the open to the close; flushed at least every second of sensor time | Later visual-inertial refinement, rolling shutter |
| `imu_calib.json` | At the close, when a calibration is in use | The calibration `imu.bin` needs |
| `exported.json` | After the copy to Download | The app's own marker |

A session without photographs (Settings → Photos → *Take photos during every
scan* off, or no photograph taken yet) has no `session.json`,
no `photos.jsonl` and no `photos/` files: only the clouds, `frames.jsonl` and
`imu.bin`.

Not part of the session, and skipped by readers: names that begin with `.`
(`photos/.pending_<ts>.jpg`, a still before it is named; `.export_progress`;
`.upload.json`) and names that end in `.tmp` (a cloud being written).

## Units and frames

| | |
|---|---|
| Length | Millimetres |
| Time | `sensor_timestamp_ns`: integer ns on the camera clock (the camera's `SENSOR_TIMESTAMP`); `capture_mono`: the same in seconds |
| Rotation | Unit quaternion `q_wxyz`, scalar first |
| Pixels | Pixel-centre convention: the centre of the top-left pixel is (0, 0) |

**The board frame** is the world. Origin at the board's centre; +Z out of the
printed face, toward the camera and the object; +Y up the board. It is the
ChArUco board's OpenCV frame turned 180° about its x axis and moved to the
centre: with `W = squares_x · square_mm` and `H = squares_y · square_mm`, an
OpenCV board point `(x, y, z)` is `(x − W/2, H/2 − y, −z)` here. A pose from
the ring markers is in the same frame (their map is learned in it).

**The camera frame** is OpenCV's: x right, y down, z forward along the
optical axis, in the photograph's pixels as stored (sensor-native, not
turned).

**A pose** is board→camera: `X_cam = R · X_board + t`, `R` from `q_wxyz`,
`t` = `t_mm`. The camera centre in the board frame is `−Rᵀ · t`.

**`scan.ply`'s frame** has its origin at the board's corner, the board
covering `[0, W] × [0, H]` and the object standing on +Z over it:
`p_scan = p_board + (W/2, H/2, 0)`.

Code: `core/algo/src/geom.rs` (`FaceOutFrame::centred`,
`FaceOutFrame::cornered`, `Pose`, `Intrinsics`), `core/algo/src/config.rs`
(`BoardSpec::width_mm`, `height_mm`).

## `session.json`

```json
{
  "schema": "easyscanner.scan.v1",
  "session_id": "20261221-130500",
  "started_utc": "2026-12-21T12:05:00Z",
  "board": {"squares_x": 8, "squares_y": 8, "square_mm": 36.0, "marker_mm": 26.64, "dictionary": "DICT_5X5_100"},
  "frame": "board — origin at the board centre, +z out of the printed face, y up; millimetres",
  "volume": {"height_mm": 288.0, "radius_mm": 164.0, "floor_mm": 5.0},
  "eyes": {
    "left": {
      "camera_id": "0",
      "wh": [4000, 3000],
      "intrinsics": {"fx": 3125.0, "fy": 3125.0, "cx": 1999.5, "cy": 1499.5,
                     "dist": [0.0812, -0.2141, 0.0003, -0.0001, 0.1520], "rms_px": 0.31},
      "note": "raw sensor frame; quarter_turns_cw/flip are display-only and NOT applied here"
    }
  },
  "extrinsics": null,
  "params": {"source": "easyscanner", "capture": {"...": "..."}, "gate": {"...": "..."}, "max_interpolation_ms": 140.0}
}
```

| Key | Meaning | |
|---|---|---|
| `schema` | `easyscanner.scan.v1` | |
| `session_id` | The folder's name | |
| `started_utc` | When the session opened, `yyyy-MM-ddTHH:mm:ssZ` | |
| `board` | The ChArUco board: squares, their size and the markers' (mm, to 0.0001), the ArUco dictionary by OpenCV's name | |
| `frame` | The board frame in words. The frame is fixed by this document | compat |
| `volume` | The working volume, a cylinder standing on the board's centre: `height_mm` above the board, `radius_mm`, and `floor_mm`: laser points closer to the board than this are its surface | |
| `eyes` | One entry, `left`: the phone is one eye of a two-eye layout. It is the session's camera | compat (the name and the nesting) |
| `eyes.left.camera_id` | The Camera2 id | |
| `eyes.left.wh` | `[w, h]` of the photographs; all of a session's have it | |
| `eyes.left.intrinsics` | K at `wh`: `fx`, `fy`, `cx`, `cy` in pixels, `dist` `[k1, k2, p1, p2, k3]` (OpenCV's order and model), `rms_px` when it comes from a calibration (absent, not `null`, otherwise) | |
| `eyes.left.note` | Sentence | compat |
| `extrinsics` | `null`: one eye has none | compat |
| `params` | The settings verbatim, for the record: `source` (`easyscanner`), `capture` (the photo trigger), `gate` (the thresholds that decided which laser points went into the clouds), `max_interpolation_ms`. Not a stable interface | |

With a calibration the K is the app's, rescaled from the calibration's size
(pixel-centre convention), and every photograph has exactly its aspect.
Without one it is the camera's own estimate (`LENS_INTRINSIC_CALIBRATION`,
else focal length over sensor width), the photographs need its aspect only
within 0.5 %, and there is no `rms_px`.

The camera clock's source (`realtime` or `unknown`) is not in `session.json`:
it is `camera_timestamp_source` in `imu.bin`'s header.

Code: `PhotoSession::write_session_json`, `PhotoSession::add` (the aspect
rule), `SessionInfo`, `engine.rs` `open_photos` (volume, params),
`dictionary_name`.

## `photos.jsonl`

One JSON object per line, one line per photograph, appended in the order they
were taken. A measurement that is not a finite number is `null`.

```json
{"n": 2, "side": "left", "camera_id": "0", "file": "photos/left_0002.jpg", "stripe": "stripe/left_0002.npz",
 "wh": [4000, 3000], "capture_mono": 218388.412345678, "pair_capture_mono": 218388.412345678,
 "pose": {"q_wxyz": [0.0123, 0.9871, -0.1532, 0.0411], "t_mm": [-12.4, 30.1, 412.7], "convention": "board->camera, world=board"},
 "pose_frame": "left", "pose_source": "easyscanner:frame", "pose_composed": false,
 "pose_rms_px": 0.25, "pose_gap_deg": null, "pose_gap_mm": null, "pose_corners": 49,
 "pose_sigma_mm": 0.21, "pose_from_markers": false, "pose_smooth_mm": 0.0,
 "sharpness": 812.4, "pass_id": 1, "laser_on": true, "stripe_pixels": 120, "stripe_shifted": false,
 "kept_points": 87, "sensor_timestamp_ns": 218388412345678, "pose_interpolated_ms": 0.0, "pose_margin": 6.3}
```

| Key | Meaning | |
|---|---|---|
| `n` | The photograph's number, from 1 | |
| `side` | `left` | compat |
| `camera_id` | The Camera2 id | |
| `file` | `photos/left_NNNN.jpg`, relative to the session | |
| `stripe` | `stripe/left_NNNN.npz`: never written. A reader that wants the stripe masked finds it in the pixels | compat |
| `wh` | `[w, h]` of the photograph | |
| `capture_mono` | `sensor_timestamp_ns` in seconds | compat |
| `pair_capture_mono` | The same | compat |
| `pose` | `q_wxyz`, `t_mm`: the pose at the exposure, board→camera; `convention`: `board->camera, world=board` | |
| `pose_frame` | `left` | compat |
| `pose_source` | `easyscanner:frame`: the pose of the analysis frame of the same exposure. `easyscanner:interpolated`: that frame was skipped, and the pose is interpolated between its neighbours (no more than `max_interpolation_ms` apart; slerp and a straight line for the centre) | |
| `pose_composed` | `false` | compat |
| `pose_rms_px` | The pose's reprojection error, px | |
| `pose_gap_deg`, `pose_gap_mm` | `null`: two eyes' disagreement, which one eye has not | compat |
| `pose_corners` | Board corners the pose rests on | |
| `pose_sigma_mm` | The pose's expected error where the object stands, mm; `null` when unknown | |
| `pose_from_markers` | The pose came from the ring markers' map | |
| `pose_smooth_mm` | `0.0`: the pose is not smoothed | compat |
| `sharpness` | Variance of the Laplacian over the board corners' box in the analysis frame (the lower of the two for an interpolated pose); `null` when not measured. Compares photographs of one session only | |
| `pass_id` | From 0; one more each time `laser_on` changes | |
| `laser_on` | `false` only when the stripe detector is on and saw no stripe within 1 s either side of the exposure | |
| `stripe_pixels` | Stripe pixels in that analysis frame | |
| `stripe_shifted` | `false` | compat |
| `kept_points` | Laser points of that frame that went into the cloud | |
| `sensor_timestamp_ns` | The exposure's `SENSOR_TIMESTAMP`, camera clock | |
| `pose_interpolated_ms` | 0 for `easyscanner:frame`; otherwise the span interpolated across | |
| `pose_margin` | The runner-up pose's error over the chosen one's (≫ 1 unambiguous, ≈ 1 near-frontal); `null` when there was no alternative | |

A still with no pose at its exposure is not kept.

Code: `PhotoSession::add`, `PhotoSession::row`, `POSE_CONVENTION`,
`core/algo/src/keyframe.rs` (`TrackedPose`, `PoseAt`), `engine.rs`
(`laser_near`, `LASER_NEAR_NS`, `MAX_INTERP_GAP_NS`).

## `photos/left_NNNN.jpg`

The camera's own JPEG, untouched: sensor-native (no rotation), at `wh`,
taken in the same request as the analysis frame of its exposure, with that
stream's focus and exposure and with stabilisation and distortion correction
off where the camera allows, so the K above applies.

## `laser.ply`, `scan.ply`

Binary little-endian PLY: `element vertex N`, then `float x`, `float y`,
`float z` (mm) and `uchar red`, `uchar green`, `uchar blue`, 15 bytes a point,
no faces. Only points whose voxel the consensus has confirmed. `laser.ply` is
in the board frame, `scan.ply` in its [corner frame](#units-and-frames).
Each is written as `<name>.tmp` and renamed, so a reader never finds half of
one.

Code: `core/algo/src/cloud.rs` (`write_ply_in`), `PhotoSession::write_laser`,
`engine.rs` `write_scan_ply`.

## `frames.jsonl`

One row per analysis frame that had a pose, about 30 a second: what the scan
gates saw and decided. For diagnosis; rows may gain keys.

| Key | Meaning |
|---|---|
| `ts_ns` | The frame's sensor timestamp (the photographs' clock) |
| `corners`, `rms_px`, `margin`, `sigma_mm`, `from_markers` | The pose, as in a photograph's row |
| `speed_mm_s`, `turn_deg_s` | The camera's motion |
| `jump_mm`, `jump_deg` | How far the pose is from the one predicted from the frames before |
| `imu_disagree_deg` | The gyroscope against the pose's rotation |
| `tilt_error_deg` | The pose's board against gravity |
| `blur_px` | Motion blur over the exposure, in pixels of a frame 1280 wide (a frame of another width: its own pixels × 1280 / its width): the longest path the board's corners and the working volume draw on the image while the shutter is open, where the image shows them. Present only where the frame's exposure was known, and its pose and the camera's motion too: the gyroscope's turn once it is calibrated, else the pose track's, which needs a frame posed within 100 ms before |
| `verdict` | `accept`, or why not: `no_pose`, `few_corners`, `pose_rms`, `ambiguous`, `imu_disagree`, `settling`, `moving`, `turning`, `unpredictable`, `jump`, `recovering`, `imprecise`, `tilted`, `blurred` |
| `good_run` | Frames in a row that passed, this one included; one or two `blurred` frames between them neither count nor break the run |
| `stripe_px`, `in_volume` | Stripe pixels found, and of those triangulated into the working volume |
| `points` | Where those went: `kept`, `frame_gated`, `too_near`, `too_far`, `grazing`, `faint` |
| `scanning` | The scan was running: `points.kept` went into the cloud |

`null` means not measured.

Code: `core/algo/src/gate.rs` (`FrameRow`, `PointCounts`, `Reject::name`),
`PhotoSession::log_frame`.

## `imu.bin`, `imu_calib.json`

`imu.bin` is an `easyscanner.imu.v1` file, defined in
[HOSTED.md](HOSTED.md#imu-files-easyscannerimuv1): kinds 1 (gyroscope) and 2
(accelerometer), at 200 Hz, from the session's open to its close, one file.
Its header has the keys of the `imu.bin` column there: `camera_id`,
`camera_timestamp_source`, `camera_to_imu_base_ns` and `calibration` relate
it to the photographs' clock (`t_imu = t_cam + camera_to_imu_base_ns +
offset`). Settings `imu.record` off: no file.

`imu_calib.json` is the calibration in use at the close:
`{"cameras": {"<camera_id>": {"q_ci_wxyz", "offset_ms", "gyro_bias_rad_s",
"rms_deg", "pairs", "spread_deg", "timestamp_source", "saved_unix_s"}}}`,
with `v_cam = R_ci · v_imu` and the offset in the formula above, for
`t_cam` the photographs' clock (the sensor timestamps). A calibration solved
while the frames' exposure was known also has `mid_exposure_offset_ms`: the
offset for `t_cam` at the middle of the board's exposure
(`ts + exposure/2 + skew·(y + ½)/H`, android/README.md → Frame metadata);
`offset_ms` is then its translation to sensor timestamps. A reader of the
timestamps uses `offset_ms` and may ignore the other key.

Code: `core/algo/src/imu_record.rs`, `core/algo/src/imu.rs`
(`start_recording`, `stop_recording`, `ImuCalib`, `save_imu_calib`).

## `exported.json`

`{"downloads": "Download/EasyScanner/<session_id>", "files": 57, "utc":
"2026-12-21T12:31:07Z"}`: the folder was copied to Download, so the app does
not offer it again. The app's own; a reader ignores it.

Code: `SessionExport.copyToDownloads`.

## Changes

What app versions before 0.6.0 wrote differs from version 1 in three places:

| Where | Before | Version 1 |
|---|---|---|
| `session.json` `schema` | Another program's schema name, which the format first followed | `easyscanner.scan.v1` |
| `imu.bin` header `clock` | A sentence | `boottime` |
| `imu.bin` header `sensors` | An object by sensor name: `{"period_us", "gyroscope": {…}, "accelerometer": {…}}` | An array by kind, as a recording's IMU files have it, and `requested_hz` (200) |

Nothing else changed: the file names, the rows' keys and values, the frames.
Sessions written before keep the old schema name, and their files are the
same: a reader that accepts the old name as well reads both.

Kept from the layout the format began as, and free to go in a later
version: `eyes` with its one `left` (the camera's block would move to the top
level), `eyes.left.note`, `extrinsics`, `frame`; in each row `side`, `stripe`,
`capture_mono`, `pair_capture_mono`, `pose_frame`, `pose_composed`,
`pose_gap_deg`, `pose_gap_mm`, `pose_smooth_mm`, `stripe_shifted`; the
`left_` of the photographs' names.
