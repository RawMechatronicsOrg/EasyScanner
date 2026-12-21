//! EasyScanner's pure-Rust core: the laser stripe detector, camera geometry,
//! laser-plane fit, the gates on what enters the point cloud, point cloud,
//! overlay geometry, the ring markers and the pose from them, the gyroscope (camera↔IMU calibration, rotation check,
//! IMU recording), the rolling shutter and motion blur from a frame's capture metadata, and the config and
//! calibration file formats.
//!
//! Everything here is independent of OpenCV and of Android so it can be unit
//! tested on the host. The OpenCV-backed parts (ChArUco detection, PnP,
//! intrinsics calibration, the per-frame engine) live in `easyscanner-engine`,
//! the JNI bridge in `easyscanner-jni`.
//!
//! Units: millimetres for 3-D geometry, pixels for image coordinates. The
//! camera frame is OpenCV's (x right, y down, z forward).

pub mod cloud;
pub mod config;
pub mod focus;
pub mod frame_pose;
pub mod gate;
pub mod geom;
pub mod gravity;
pub mod imu;
pub mod imu_record;
pub mod keyframe;
pub mod laser;
pub mod marker_map;
pub mod overlay;
pub mod photo_session;
pub mod plane;
pub mod precision;
pub mod ring;
pub mod rolling;
pub mod stripe;
pub mod volume;
pub mod voxel;
