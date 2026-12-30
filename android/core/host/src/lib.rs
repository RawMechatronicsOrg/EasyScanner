//! EasyScanner on a PC (`easyscanner-host`): reading captures
//! (`docs/CAPTURE.md`) and replaying them through the engine the phone runs
//! (`easyscanner-engine`, over the PC's OpenCV), the film decoded by FFmpeg;
//! driving a phone in hosted mode (`docs/HOSTED.md`) to record a capture; and
//! the host of a phone's live stream (`docs/STREAM.md`).
//!
//! - [`adjust`]: a scan's frames fitted to each other by the laser's lines,
//!   on a PC only;
//! - [`refine`]: that fit kept up beside the engine, from the engine's results;
//! - [`boardless`]: the scan carried on where the board is out of sight, on a
//!   PC only;
//! - [`rig`], [`joint`]: two phones on one mount, and what both saw of one
//!   flash joined (docs/TWO_PHONES.md);
//! - [`pair`]: their two streams in one run, `easyscanner-host pair` and
//!   `replay-pair`; [`pair_strobe`]: one strobe board for the shutters of both;
//! - [`flash`]: how long the strobe board's LEDs flash, by what the pictures show;
//! - [`readout`]: a camera's readout measured with the strobe board;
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
//! - [`writer`]: writing a capture, the counterpart of [`capture`];
//! - [`annexb`], [`mp4`]: a stream's H.264 and HEVC access units, and the
//!   MP4 a host writes them into without re-encoding;
//! - [`decode`]: the live decoder, FFmpeg fed the access units as they come;
//! - [`stream_capture`]: the capture a host writes of a stream;
//! - [`live`]: `easyscanner-host live` and `serve`, the host of a live
//!   stream (`docs/STREAM.md`);
//! - [`net`]: who may connect to `serve`;
//! - [`control`]: a port of this PC on which other programs drive a running
//!   `live`.

pub mod adjust;
pub mod annexb;
pub mod boardless;
pub mod capture;
pub mod clock;
pub mod control;
pub mod decode;
pub mod film;
pub mod flash;
pub mod hosted;
pub mod http;
pub mod joint;
pub mod live;
pub mod mp4;
pub mod net;
pub mod pair;
pub mod pair_strobe;
pub mod readout;
pub mod record;
pub mod refine;
pub mod replay;
pub mod rig;
pub mod sha256;
pub mod stereo;
pub mod stream_capture;
pub mod strobe;
pub mod view;
pub mod watch;
pub mod writer;
pub mod yuv;
