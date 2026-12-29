package com.rawmechatronics.easyscanner

import org.json.JSONObject
import java.util.concurrent.atomic.AtomicInteger

/**
 * One frame's result as the core writes it (`core/engine/src/frame_out.rs`):
 * a fixed header of numbers, then layers `[kind, stride, count, data…]` in
 * analysis-frame pixel coordinates.
 */
class FrameResult(capacity: Int = 32 * 1024) {
    var data = FloatArray(capacity)
    var length = 0

    /** Wall time of the JNI call, measured by [FrameProcessor]. */
    var procMs = 0.0
    var timestampNs = 0L

    operator fun get(slot: Int): Float = data[slot]
    fun flag(slot: Int) = data[slot] > 0.5f
    fun events() = data[H.EVENTS].toInt()

    /** The header by name (`n_corners`, `reproj_rms`, …), for a PC; null where the core gave no number. */
    fun numbers(): JSONObject = JSONObject().apply {
        for ((name, slot) in SLOTS) put(name, data[slot].takeIf { it.isFinite() }?.toDouble() ?: JSONObject.NULL)
    }

    /** Visit each layer: kind, floats per item, item count, offset of the first float. */
    inline fun forEachLayer(visit: (kind: Int, stride: Int, count: Int, offset: Int) -> Unit) {
        var i = H.LEN
        while (i + 3 <= length) {
            val kind = data[i].toInt()
            val stride = data[i + 1].toInt()
            val count = data[i + 2].toInt()
            visit(kind, stride, count, i + 3)
            i += 3 + stride * count
        }
    }

    companion object {
        /** Every slot of [H] by its name in lower case, in order. */
        val SLOTS: Map<String, Int> = H::class.java.declaredFields
            .filter { it.type == Int::class.javaPrimitiveType && it.name != "LEN" }
            .associate { it.name.lowercase() to it.getInt(null) }
            .toList().sortedBy { it.second }.toMap()
    }

    /** Header slots, mirroring `frame_out::h`. */
    object H {
        const val FRAME_W = 0
        const val FRAME_H = 1
        const val DETECTED = 2
        const val N_CORNERS = 3
        const val CAM_X = 4
        const val CAM_Y = 5
        const val CAM_Z = 6
        const val ROLL = 7
        const val PITCH = 8
        const val YAW = 9
        const val DISTANCE = 10
        const val REPROJ_RMS = 11
        const val POSE_MARGIN = 12
        const val FOCUS_PCT = 13
        const val T_TOTAL_MS = 14
        const val T_BOARD_MS = 15
        const val T_LASER_MS = 16
        const val LASER_STATE = 17
        const val LASER_POINTS = 18
        const val LASER_PEAK = 19
        const val LASER_MEAN_X = 20
        const val LASER_MEAN_Y = 21
        const val LASER_ANGLE = 22
        const val LASER_LENGTH = 23
        const val LASER_PLANE_RMS = 24
        const val CALIB_STATE = 25
        const val CALIB_COUNT = 26
        const val CALIB_TARGET = 27
        const val CALIB_RMS = 28
        const val PLANE_ACTIVE = 29
        const val PLANE_LINES = 30
        const val PLANE_TARGET = 31
        const val PLANE_SPREAD = 32
        const val PLANE_RMS = 33
        const val PLANE_OK = 34
        const val SCAN_ON = 35
        /** Points an export writes: those of confirmed voxels (see [CLOUD_RAW]). */
        const val CLOUD_POINTS = 36
        /** Memory the cloud holds (points + voxel grid), MB. */
        const val CLOUD_MB = 37
        const val IN_VOLUME = 38
        const val K_CALIBRATED = 39
        const val FX = 40
        const val FY = 41
        const val CX = 42
        const val CY = 43
        const val EVENTS = 44
        const val LASER_ROI_FRAC = 45
        const val CALIB_ACTIVE = 46
        const val PHOTO_STATE = 47
        const val PHOTO_COUNT = 48
        const val CAM_SPEED = 49
        const val CAM_TURN = 50
        const val PHOTO_SERIAL = 51
        const val K_OK = 52
        const val PLANE_STALE = 53
        const val N_MARKERS = 54
        /** The scan gate on this frame: [Gate.ACCEPT] or why not. */
        const val GATE_REASON = 55
        /** Pose vs its constant-velocity prediction, mm at the working volume's corners. */
        const val GATE_JUMP_MM = 56
        /** Frames in a row that passed every check. */
        const val GATE_GOOD_RUN = 57
        /** In-volume stripe points the gates held back this frame. */
        const val GATE_GATED = 58
        /** Share of the last 30 frames the gate accepted, %. */
        const val GATE_ACCEPT_PCT = 59
        /** All points held, pending ones included. */
        const val CLOUD_RAW = 60
        const val VOXELS = 61
        /** Voxels at levels 1–3: their points are exported. */
        const val VOXELS_CONFIRMED = 62
        /** Voxels seen from enough viewpoints whose points disagree. */
        const val VOXELS_CONFLICT = 63
        /** Points are being refused: the cloud or the voxel grid is full. */
        const val CLOUD_FULL = 64
        const val IMU_RATE_HZ = 65
        const val IMU_STATE = 66
        const val IMU_PROGRESS = 67
        const val GYRO_DISAGREE_DEG = 68
        const val IMU_RMS_DEG = 69
        /** Ring markers found in the last frame searched (not every one is). */
        const val RINGS_SEEN = 70
        /** Ring markers whose places are known. */
        const val RINGS_MAPPED = 71
        /** The pose's expected error where objects stand, mm (1 sigma). */
        const val POSE_SIGMA_MM = 72
        const val POSE_FROM_MARKERS = 73
        /** The pose's tilt against gravity, degrees; NaN unchecked. */
        const val TILT_ERROR_DEG = 74
        /** Laser plane calibration: nearest to farthest line, mm. */
        const val PLANE_DEPTH_MM = 75
        /** New lines that agreed with the plane found. */
        const val PLANE_CHECKS = 76
        /** Voxels removed because surfaces were seen through them. */
        const val VOXELS_CARVED = 77
        const val LEN = 78
    }

    /** Scan gate verdicts in [H.GATE_REASON], mirroring `scan_algo::gate::Reject`. */
    object Gate {
        const val ACCEPT = 0
        const val NO_POSE = 1
        const val FEW_CORNERS = 2
        const val POSE_RMS = 3
        const val AMBIGUOUS = 4
        const val IMU_DISAGREE = 5
        const val SETTLING = 6
        const val MOVING = 7
        const val TURNING = 8
        const val UNPREDICTABLE = 9
        const val JUMP = 10
        const val RECOVERING = 11
        const val IMPRECISE = 12
        const val TILTED = 13
        const val BLURRED = 14
    }

    /** Event bits in [H.EVENTS], mirroring `frame_out::ev`. */
    object Ev {
        const val MESSAGES = 1
        const val INTRINSICS_SAVED = 2
        const val PLANE_SAVED = 4
        const val PHOTO_DUE = 8
        const val IMU_CALIB_SAVED = 16
        const val INTRINSICS_VERIFIED = 32
    }

    /** Photo keyframe states in [H.PHOTO_STATE], mirroring `frame_out::photo_state`. */
    object Photo {
        const val OFF = 0
        const val WAITING = 1
        const val IN_FLIGHT = 2
        const val HOLD_NO_BOARD = 3
        const val HOLD_POSE_RMS = 4
        const val HOLD_SETTLING = 5
        const val HOLD_MOVING = 6
        const val HOLD_FEW_CORNERS = 7
        const val NO_PHOTOS = 8
    }

    /** Layer kinds, mirroring `frame_out::layer`. */
    object Layer {
        const val CORNERS = 1
        const val GRID = 2
        const val OUTLINE = 3
        const val AXIS_X = 4
        const val AXIS_Y = 5
        const val AXIS_Z = 6
        const val VOLUME = 7
        const val CLOUD = 8
        const val LASER_RAW = 9
        const val LASER_IN = 10
        const val LASER_OUT = 11
        const val LASER_FIT = 12
        /** Cloud preview by confirmation level, one dot per voxel: pending (not exported). */
        const val CLOUD_L0 = 13
        /** Confirmed: independent viewpoints agree (exported). */
        const val CLOUD_L1 = 14
        /** One viewpoint more. */
        const val CLOUD_L2 = 15
        /** Two or more viewpoints more: strongly confirmed. */
        const val CLOUD_L3 = 16
        /** Points of a frame the scan gate rejected. */
        const val LASER_FRAME_GATED = 17
        /** Points the point gate rejected (grazing, faint, out of range). */
        const val LASER_POINT_GATED = 18
        /** The mapped ring markers. */
        const val RINGS = 19
    }

    /** Gyroscope states in [H.IMU_STATE], mirroring `imu::ImuState`. */
    object Imu {
        const val OFF = 0
        const val COLLECTING = 1
        const val CALIBRATED = 2
        const val REJECTED = 3
        const val NO_CLOCK = 4
    }

    /** Calibration states in [H.CALIB_STATE], mirroring `calib::CalibState`. */
    object Calib {
        const val IDLE = 0
        const val COLLECTING = 1
        const val SOLVING = 2
        const val SAVED = 3
        const val REJECTED = 4
        /** Collecting views to check the saved calibration. */
        const val CHECKING = 5
        /** The saved calibration held its check. */
        const val VERIFIED = 6
    }
}

/**
 * Lock-free triple buffer: the producer always has a buffer to write, the
 * consumer always reads the newest complete one, neither ever waits or
 * allocates.
 */
class TripleBuffer<T>(make: () -> T) {
    private val buffers = List(3) { make() }
    private val middle = AtomicInteger(1)
    private var back = 0
    private var front = 2

    /** The buffer the producer fills next. */
    fun writeBuffer(): T = buffers[back]

    /** Publish the filled write buffer. */
    fun publish() {
        back = middle.getAndSet(back or DIRTY) and MASK
    }

    /** The newest published buffer, or null before the first publish. */
    fun latest(): T? {
        if (middle.get() and DIRTY != 0) {
            front = middle.getAndSet(front) and MASK
            seen = true
        }
        return if (seen) buffers[front] else null
    }

    private var seen = false

    private companion object {
        const val DIRTY = 4
        const val MASK = 3
    }
}
