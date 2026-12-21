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
//!
//! No camera, no decoder and no engine here: the host program joins them.

pub mod framing;
pub mod hello;
pub mod message;

pub use framing::{Error, Reader, Writer};
pub use hello::{Accepts, Hello, SCHEMA};
pub use message::{Json, Message, ProtocolError, Side};
