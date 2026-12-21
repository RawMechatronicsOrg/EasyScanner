//! EasyScanner on a PC (`easyscanner-host`): reading captures
//! (`docs/CAPTURE.md`) and replaying them through the engine the phone runs
//! (`easyscanner-engine`, over the PC's OpenCV), the film decoded by FFmpeg;
//! and driving a phone in hosted mode (`docs/HOSTED.md`) to record a capture.
//!
//! - [`capture`]: a capture's files, read by the format's rules;
//! - [`yuv`]: frames as the engine takes them, the colour conversion a
//!   decoded film needs, and the raw frame files;
//! - [`film`]: the MP4 chunks through `ffprobe` and `ffmpeg`, each frame
//!   matched to its sidecar record;
//! - [`replay`]: a capture through a new engine, by its log or by a script;
//! - [`http`]: the small HTTP/1.1 client and server the rest talks through;
//! - [`sha256`]: the hash every fetched file is checked by;
//! - [`clock`]: the PC as a recording's clock reference;
//! - [`hosted`]: a phone in hosted mode, protocol `easyscanner.hosted` 1;
//! - [`record`]: `easyscanner-host record`, a hosted recording made a capture;
//! - [`writer`]: writing a capture, the counterpart of [`capture`].

pub mod capture;
pub mod clock;
pub mod film;
pub mod hosted;
pub mod http;
pub mod record;
pub mod replay;
pub mod sha256;
pub mod writer;
pub mod yuv;
