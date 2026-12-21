# What the Android and the iOS app share

Both apps link one Rust crate, `scan-algo` (`android/core/algo`): plain Rust,
no OpenCV, no JNI. A rule about what a scan may trust belongs there, with its
tests. An app keeps what its platform forces on it: the camera, the board
detection and PnP through its OpenCV, the sensors' delivery, the screen.

On Android the board detection and PnP are in two more crates of
`android/core`. `easyscanner-engine` (`engine/`) is the board detection, PnP,
camera calibration and the per-frame pipeline over OpenCV, with no JNI and
nothing Android-only, so a desktop host can run the same engine.
`easyscanner-jni` (`android/`) is the app's JNI bridge to it, built as
`libeasyscanner_core.so`. The iOS app links neither.

The iOS app lives in a repository of its own, not public yet. Its
`ios/native/Cargo.toml` names a commit of this repository, so a change here
reaches it when that commit is published and the `rev` is moved.

## Rules in the core

| Rule | Where | Android | iOS |
|---|---|---|---|
| The laser plane is accepted on lines outside its fit, by the error along the ray | `plane.rs` | yes | yes |
| A pose's expected error in mm where the part stands | `precision.rs` | yes | yes |
| Board pose or ring markers' pose, and the markers' map | `frame_pose.rs`, `marker_map.rs`, `ring.rs` | yes | yes |
| Jump against the pose predicted from the frames before | `gate.rs` (`predict`) | over 3 mm is refused | only logged (`jump_mm`) |
| Fastest camera while measuring: 10 °/s, 50 mm/s | `gate.rs` (`GateCfg`), `keyframe.rs` (`speed`) | yes | yes |
| A pose to scan by: ≥ 12 corners (2/3 of a small board's), ≤ 1.2 px, no second tilt that fits nearly as well, ring markers' error ≤ 1.2 mm | `gate.rs` (`check_support`) | yes | yes |
| Largest tilt against gravity: 5° | `gate.rs` | yes | yes |
| When recording resumes after a pause | `gate.rs` (`FrameGate`) | yes | own, `LaserRecordingGate` |
| Learning where down is, and the gyroscope against the pose | `gravity.rs`, `imu.rs` | yes | own, `BoardMotionSupport` |
| Points are exported when independent looks agree | `voxel.rs` | yes | own, `LaserViewConsensus` |
| Points a surface is seen through are removed | `voxel.rs` (`carve`) | yes | own, `LaserVisibilityEvidence` |
| Laser stripe, triangulation, photo trigger | `laser.rs`, `stripe.rs`, `keyframe.rs` | yes | yes |
| A frame's moment is the middle of its board's exposure (`ts + exposure/2 + skew·(y + ½)/H`), and the gyroscope is joined there: one kind of time per session, a calibration keeping its offset on sensor timestamps and, where known, on mid-exposure times | `rolling.rs` (`FrameMeta`), `imu.rs` (`FrameTime`, `Inertial::frame_time`) | with the frame's metadata | not yet |
| Through a rolling shutter: the board's pose solved with each corner from its own row's pose, each stripe point mapped from its own row's pose, on frames where that fits the corners clearly better than the planar pose | `rolling.rs` (`refine_pose`, `Shutter`), `stripe.rs` (`on_board_at_rows`), the engine's guard | with the frame's skew | not yet |
| Most motion blur over the exposure: 8 px of a 1280-px-wide frame, where the image shows the board and the volume; a blurred frame alone does not close the gate | `gate.rs` (`max_blur_px`, `BLUR_CLOSES_AFTER`), `rolling.rs` (`blur_px`) | with the frame's exposure | own, turn × exposure |

Four of them came from the iOS app: the plane's check, the expected error, the
gravity check and the removal of points seen through. Ring markers went the
other way.

## Where the apps still differ, and why

Where the two disagree on a number, the Android one holds (the owner's rule,
2026-12-19). iOS keeps its own only where the iPhone is the reason: its
sensors, its camera, its frame rate, its screen.

- **Speed.** iOS allowed about 140 °/s and now has the shared 10 °/s and
  50 mm/s. At 100 °/s a rolling shutter that reads a frame in 10 ms moves a
  point 300 mm away by up to 5 mm between its first row and its last. The
  limits hold while measuring, not while the laser is being calibrated, as on
  Android. iOS keeps its blur limit (turn × exposure) and its limit on jolts
  on top, in both. Android's blur limit (`max_blur_px`) counts the camera's
  speed too, at the board and the working volume where the image shows
  them, and with the frame's skew it corrects for the rolling shutter, where
  that explains the board's image, rather than only limiting it
  (`rolling.rs`); the iOS app can take both up from the shared crate, its
  camera's exposure and readout given as numbers.
- **Jump.** At 15 fps a hand that speeds up by 1 m/s² is already several
  millimetres from a straight line through the frames before, so a limit that
  catches flips also pauses honest scans (in simulation, 10 pauses a minute).
  iOS logs the number in the PLY's pose trace; real scans will say if a limit
  is possible there.
- **The cloud.** Android keeps every point and exports those in voxels that
  independent viewpoints confirm. iOS keeps one refined point per 2.5 mm cell,
  which suits its live preview. The removal of points seen through uses the
  same numbers in both (three places, 20 mm apart).
- **Gyroscope.** Android calibrates the camera to the gyroscope, time offset
  included, because phones differ. On iOS the axes and the clocks are known,
  so it needs no calibration.

The order to merge them in: the scan gate first, the cloud last.

## Why an ambiguous view is refused and not settled by gravity

Seen from nearly straight above, or with a part of the board in view, two
tilts of the board can fit alike (margin under 3). iOS used to pick one by
gravity, the gyroscope or the last pose and go on; now both apps refuse it.
In 4000 simulated views (12 to 35 corners, up to 15° off the vertical, 0.2 to
0.8 px of noise) 321 were such ties. The better-fitting tilt put a point more
than 3 mm off in 141 of them. Gravity, read to 1.5°, let through errors up to
5 mm with the old limit of 1.15° between the tilts; with a limit that keeps
the error under 3 mm, 3 views of the 321 were left. Both apps still use
gravity and the gyroscope to choose what to show and follow meanwhile.

## Changing a shared rule

1. Change it in `scan-algo`, with a test there.
2. Run `cargo test -p scan-algo` in `android/core`, and the iOS crate's tests
   against this checkout, from `ios/native`:

   ```
   cargo test --config 'patch."https://github.com/RawMechatronicsOrg/EasyScanner.git".scan-algo.path="<checkout>/android/core/algo"'
   ```

3. Publish the commit, then move `rev` in `ios/native/Cargo.toml`.
