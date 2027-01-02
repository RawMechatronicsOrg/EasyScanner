//! `easyscanner-probe`: measures a phone's live stream (`easyscanner.stream.v1`,
//! docs/STREAM.md) on the PC's own clock, without decoding it. It plays the
//! host's part of the protocol (the `HELLO`s, the clock exchange's pongs),
//! takes every `FRAME`, `IMU` and `STATUS`, and maps the phone's camera clock
//! onto the PC's through the lower-envelope fit of the clock exchanges, so
//! each frame's latency from its exposure to its arrival is in ms of one
//! trustworthy clock.
//!
//! - [`http`]: the few hosted routes it calls (`/lock`, `/stream/open`, `/stream/close`).
//! - [`stats`]: quantiles, and the camera-to-PC clock mapping.
//! - [`record`]: what it keeps of a stream and the numbers it makes of it.
//! - [`eye`]: where the phone is in a trial, and the pictures drawn for it, for a program of this PC.
//! - [`trial`]: a room and a way through it for the phone to draw, made up or recorded.
//! - [`run`]: hosted (the PC connects to the phone) and phone-led (the phone connects).

pub mod eye;
pub mod http;
pub mod record;
pub mod run;
pub mod stats;
pub mod trial;

pub use run::{Hosted, Options, hosted, serve, serve_on};
