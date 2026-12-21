//! EasyScanner on a PC (`easyscanner-host`): reading captures
//! (`docs/CAPTURE.md`) and replaying them through the engine the phone runs
//! (`easyscanner-engine`, over the PC's OpenCV), the film decoded by FFmpeg.
//!
//! - [`capture`]: a capture's files, read by the format's rules;
//! - [`yuv`]: frames as the engine takes them, the colour conversion a
//!   decoded film needs, and the raw frame files;
//! - [`film`]: the MP4 chunks through `ffprobe` and `ffmpeg`, each frame
//!   matched to its sidecar record;
//! - [`replay`]: a capture through a new engine, by its log or by a script.

pub mod capture;
pub mod film;
pub mod replay;
pub mod yuv;
