//! EasyScanner's live stream, `easyscanner.stream.v1` (docs/STREAM.md): a
//! phone streams its encoded frames with their capture results, its motion
//! sensors and its clock exchanges to a host over one TCP connection, and the
//! host sends each frame's result back. This crate is the protocol, for the
//! host program and for tests; the phone's side is the app's Kotlin
//! (`StreamProtocol.kt`, `StreamQueue.kt`, `StreamSession.kt`). Both read the
//! same golden messages (`app/src/test/resources/stream/`).
//!
//! - [`message`]: every message of both directions and its payload, the codec
//!   and its refusals.
//! - [`framing`]: `u32` length and `u8` type, the size limits, a [`Reader`]
//!   that skips the types it does not know and a [`Writer`], over `std::io`.
//! - [`hello`]: the `HELLO`s, who speaks first, the refusals, `accepts`.
//! - [`clock`]: the exchange (`CLOCK_PING`, `CLOCK_PONG`, `CLOCK_DONE`), its
//!   `clock_NNNN.jsonl` line and the lower-envelope fit, the host's one fit.
//! - [`records`]: a frame's record (a sidecar's line, a `FRAME`'s record)
//!   and a still's line of `stills.jsonl`, as a capture files them.
//! - [`queue`]: the host's send queue: pongs first, one `RESULT`, one `CLOUD`
//!   and one `POSE` waiting at most, the room's pieces last.
//! - [`room`]: the pieces of a room for the phone's screen, and which of them
//!   go next; how fast the camera goes, from its last poses.
//! - [`film`]: the film of the room as an engine draws it for the phone.
//! - [`life`]: the times (silence, takeover, giving up, the pings) and the
//!   rules made with them.
//! - [`link`]: the host's reading and writing threads of one connection.
//! - [`echo`]: a host without an engine, to check a phone's side.
//!
//! No camera, no decoder and no engine here: the host program joins them.

pub mod clock;
pub mod echo;
pub mod film;
pub mod framing;
pub mod hello;
pub mod life;
pub mod link;
pub mod message;
pub mod queue;
pub mod records;
pub mod room;

pub use framing::{Error, Reader, Writer};
pub use hello::{Accepts, Hello, SCHEMA};
pub use message::{Json, Message, ProtocolError, Side};
