//! The camera's pose from the scene's own texture, in the board's
//! millimetres, once the board has given the scale.
//!
//! While the board gives poses, pieces of the picture are followed and their
//! places in space found: a map in the board's frame. Without the board the
//! next pose is expected from the gyroscope and the accelerometer, each
//! mapped point is looked for only where that puts it, and the pose is
//! fitted to where they are found. The way it works, what it was measured to
//! do and what is still wrong with it are in `research/boardless/README.md`,
//! where the same tracker stands in Python: `judge.py --tracker native` runs
//! this one on the same films.
//!
//! For the host on a PC only; nothing here needs OpenCV or an operating
//! system.
//!
//! - [`tracker`]: the map and the pose of each picture;
//! - [`board`]: the real shape of the print, which gives the first poses;
//! - [`patches`], [`image`]: finding pieces of kept pictures in a new one;
//! - [`gyro`], [`inertia`]: what the phone's sensors tell between pictures;
//! - [`adjust`]: the kept pictures and the points adjusted together;
//! - [`meet`]: two maps of one scene laid on each other;
//! - [`twin`]: what the camera should see, by a model of the room, beside what it does;
//! - [`geom`], [`mat`]: the camera, poses, small matrices.

pub mod adjust;
pub mod board;
pub mod geom;
pub mod gyro;
pub mod image;
pub mod inertia;
pub mod mat;
pub mod meet;
pub mod patches;
pub mod rng;
pub mod tracker;
pub mod twin;
