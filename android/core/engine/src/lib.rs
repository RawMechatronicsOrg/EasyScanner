//! EasyScanner's engine: the board pose and camera calibration over OpenCV
//! (ChArUco, PnP, calibrateCamera) and the per-frame pipeline that turns a
//! camera stream into the scan, the laser-plane calibration and posed photo
//! keyframes. It has no JNI and nothing Android-only: the app drives it
//! through `easyscanner-jni`, and a desktop host can link it directly.
//!
//! A host owns one [`Engine`] and calls it from one thread:
//!
//! - [`Engine::new`] with the directory the calibrations and exports live in;
//! - [`Engine::configure`] with the configuration as JSON
//!   (`scan_algo::config::Config`);
//! - [`Engine::imu_samples`] with each batch of one kind of inertial samples
//!   ([`KIND_GYRO`] rad/s, [`KIND_ACCEL`] m/s²): `n` timestamps in ns and `3n`
//!   floats x, y, z, before the frame they precede;
//! - [`Engine::process`] with each camera frame, a [`YuvFrame`] (YUV 4:2:0
//!   planes as slices, their strides and the size) and its sensor timestamp
//!   in ns. It returns the frame's result as one flat `f32` slice, a header
//!   ([`h`]) and drawable layers ([`layer`]); [`Engine::clear_events`] once
//!   the result's one-shot events ([`ev`]) have been acted on;
//! - [`Engine::command`] with a [`cmd`] code and its argument, which answers
//!   a line for the user, and [`Engine::messages`] for the status lines as
//!   JSON.
//!
//! The engine keeps its own control log on request: [`cmd::LOG_OPEN`] opens
//! it (a capture's `engine.jsonl`, `docs/CAPTURE.md`), and from then on every
//! configuration, command and processed frame is a line in it, until
//! [`cmd::LOG_CLOSE`]. [`Engine::command_from`] and [`Engine::process_from`]
//! say who sent a command and where a frame came from, for the log.
//!
//! [`Engine::process_with`] takes a frame with what the camera reported of
//! it, a [`FrameMeta`] (exposure, rolling-shutter skew, frame duration):
//! the frame's moment is then the middle of its board's exposure, the
//! board's pose and each stripe point follow the rolling shutter where it
//! explains the board's image, and its motion blur is judged
//! (`scan_algo::rolling`). Without it a frame is processed as before.
//!
//! Errors come back as text. Logging goes through the `log` crate: the host
//! installs the logger.

mod board;
mod calib;
mod control_log;
mod engine;
mod frame_out;

#[cfg(any(test, feature = "synth"))]
pub mod synth;

#[cfg(test)]
mod e2e_tests;
#[cfg(test)]
mod rolling_tests;

pub use engine::{Engine, PhotoAddArg, PhotosStartArg, cmd};
pub use frame_out::{ev, h, layer, photo_state};
pub use scan_algo::imu::{KIND_ACCEL, KIND_GYRO};
pub use scan_algo::laser::YuvFrame;
pub use scan_algo::rolling::FrameMeta;
