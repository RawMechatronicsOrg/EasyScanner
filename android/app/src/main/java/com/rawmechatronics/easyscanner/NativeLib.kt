package com.rawmechatronics.easyscanner

import java.nio.ByteBuffer

/**
 * JNI surface of the Rust core (`core/android/src/lib.rs`). Every call for one
 * handle must come from the same thread — [FrameProcessor]'s processing thread.
 */
internal object NativeLib {
    init {
        System.loadLibrary("easyscanner_core")
    }

    @JvmStatic external fun nativeCreate(filesDir: String): Long
    @JvmStatic external fun nativeDestroy(handle: Long)
    @JvmStatic external fun nativeConfigure(handle: Long, json: String)
    @JvmStatic external fun nativeCommand(handle: Long, code: Int, arg: String?): String
    @JvmStatic external fun nativeMessages(handle: Long): String

    /**
     * Inertial samples of one [kind] ([ImuSource.KIND_GYRO] rad/s,
     * [ImuSource.KIND_ACCEL] m/s²): [n] timestamps (`SensorEvent.timestamp`,
     * ns) and x/y/z interleaved in [xyz]. Called before the frame they precede.
     */
    @JvmStatic external fun nativeImu(handle: Long, kind: Int, n: Int, ts: LongArray, xyz: FloatArray)

    /**
     * Process one YUV_420_888 frame in place ([timestampNs]: its sensor
     * timestamp) with what its capture result reported (the engine's
     * `FrameMeta::from_ns`):
     * [exposureNs], [skewNs] and [durationNs], each −1 when not reported;
     * three −1s run the frame on its timestamp alone. Returns the number of
     * floats written to [out], or `-needed` when [out] is too small.
     */
    @JvmStatic external fun nativeProcess(
        handle: Long,
        y: ByteBuffer, yStride: Int,
        u: ByteBuffer, v: ByteBuffer, uvStride: Int, uvPixelStride: Int,
        width: Int, height: Int, timestampNs: Long,
        exposureNs: Long, skewNs: Long, durationNs: Long,
        out: FloatArray,
    ): Int
}

/**
 * Engine commands; codes mirror `engine::cmd`. [LOG_OPEN] and [LOG_CLOSE]
 * open and close the engine's own log of its inputs (`docs/CAPTURE.md`,
 * `engine.jsonl`); an engine that does not have them yet answers
 * `unknown command`.
 */
enum class Cmd(val code: Int) {
    CALIB_START(1), CALIB_STOP(2), CALIB_CAPTURE(3), CALIB_RESET(4),
    PLANE_START(5), PLANE_STOP(6), PLANE_FORCE(7),
    SCAN_START(8), SCAN_STOP(9), CLOUD_CLEAR(10), EXPORT_PLY(11),
    FORGET_INTRINSICS(12), FORGET_PLANE(13),
    PHOTOS_START(14), PHOTOS_STOP(15), PHOTO_SNAP(16), PHOTO_ADD(17), PHOTO_FAILED(18),
    CHECKPOINT(19), PHOTOS_OFF(20), CALIB_CHECK(21),
    LOG_OPEN(22), LOG_CLOSE(23),
}
