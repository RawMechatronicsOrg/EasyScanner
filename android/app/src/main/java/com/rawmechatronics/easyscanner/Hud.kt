package com.rawmechatronics.easyscanner

import com.rawmechatronics.easyscanner.FrameResult.Gate
import com.rawmechatronics.easyscanner.FrameResult.H
import com.rawmechatronics.easyscanner.FrameResult.Imu
import com.rawmechatronics.easyscanner.FrameResult.Photo

/**
 * The scanner's read-outs from one frame result: the status chips over the
 * camera picture (what a person scanning needs at a glance) and the full
 * engineering HUD (expert mode, or a tap on the picture). Formatting only, no
 * views, so the rules for what a chip says are unit-tested.
 */
object Hud {

    sealed interface Board {
        /** [goodFit]: the pose fits within the scan gate's reprojection limit. */
        data class Seen(val corners: Int, val goodFit: Boolean) : Board
        /** Markers but no ChArUco corners: the settings name another board. */
        data class Wrong(val markers: Int) : Board
        data object None : Board
    }

    sealed interface Gyro {
        data class Calibrating(val percent: Int, val lastFitRejected: Boolean) : Gyro
        data object Calibrated : Gyro
        data object NoClock : Gyro
    }

    fun board(r: FrameResult, maxRmsPx: Double): Board = when {
        r.flag(H.DETECTED) -> Board.Seen(r[H.N_CORNERS].toInt(), r[H.REPROJ_RMS] <= maxRmsPx)
        r[H.N_MARKERS] >= 4f -> Board.Wrong(r[H.N_MARKERS].toInt())
        else -> Board.None
    }

    /** The gyroscope's state, null when it is off. */
    fun gyro(r: FrameResult): Gyro? {
        val pct = (100 * r[H.IMU_PROGRESS]).let { if (it.isNaN()) 0 else it.toInt().coerceIn(0, 100) }
        return when (r[H.IMU_STATE].toInt()) {
            Imu.COLLECTING -> Gyro.Calibrating(pct, lastFitRejected = false)
            Imu.REJECTED -> Gyro.Calibrating(pct, lastFitRejected = true)
            Imu.CALIBRATED -> Gyro.Calibrated
            Imu.NO_CLOCK -> Gyro.NoClock
            else -> null
        }
    }

    /** The confirmed points, or null while the cloud holds nothing at all. */
    fun cloud(r: FrameResult): Float? = if (r[H.CLOUD_RAW] > 0f) r[H.CLOUD_POINTS] else null

    /** Why the gate holds this frame's points back while scanning; null when it takes them (or is off). */
    fun hold(r: FrameResult, gateOn: Boolean, scanning: Boolean): Int? {
        if (!gateOn || !scanning) return null
        return r[H.GATE_REASON].toInt().takeIf { it != Gate.ACCEPT }
    }

    /** Why the scan gate holds the frame's points back ([goodRun]: frames in a row that passed). */
    fun gateLabel(reason: Int, goodRun: Int, recoverFrames: Int) = when (reason) {
        Gate.ACCEPT -> "ok"
        Gate.NO_POSE -> "no board"
        Gate.FEW_CORNERS -> "too few board corners"
        Gate.POSE_RMS -> "board pose fits badly"
        Gate.AMBIGUOUS -> "pose ambiguous, tilt the phone"
        Gate.IMU_DISAGREE -> "gyro disagrees with the board"
        Gate.SETTLING -> "measuring motion"
        Gate.MOVING -> "moving too fast"
        Gate.TURNING -> "turning too fast"
        Gate.UNPREDICTABLE -> "pose unsteady"
        Gate.JUMP -> "pose jumped"
        Gate.IMPRECISE -> "too few ring markers for a tight pose"
        Gate.TILTED -> "pose disagrees with gravity (was the board moved?)"
        Gate.BLURRED -> "moved while the shutter was open"
        Gate.RECOVERING -> "steadying %d/%d".format(goodRun, recoverFrames)
        else -> "?"
    }

    fun photoStateLabel(state: Int) = when (state) {
        Photo.WAITING -> "waiting"
        Photo.IN_FLIGHT -> "taking..."
        Photo.HOLD_NO_BOARD -> "due: no board"
        Photo.HOLD_POSE_RMS -> "due: pose rms high"
        Photo.HOLD_FEW_CORNERS -> "due: too few board corners"
        Photo.HOLD_SETTLING -> "due: measuring motion"
        Photo.HOLD_MOVING -> "due: hold steady"
        Photo.NO_PHOTOS -> "scan only"
        else -> "?"
    }

    fun pointsText(n: Float) = when {
        n.isNaN() -> "0"
        n >= 1e6f -> "%.1f M".format(n / 1e6f)
        n >= 1e3f -> "%.0f k".format(n / 1e3f)
        else -> n.toInt().toString()
    }

    /** What the full HUD needs besides the frame. */
    data class Context(
        val fps: Double,
        /** The resolution governor's status, null at a fixed resolution. */
        val governor: String?,
        /** The core's word on the intrinsics in use ("calibrated", "camera estimate"…). */
        val intrinsics: String,
        val gateOn: Boolean,
        val recoverFrames: Int,
        val modeLine: ModeLine,
    )

    /** An expert mode's own last line. */
    enum class ModeLine { NONE, CAMERA, LASER }

    /** The gyroscope's HUD line: rate, calibration, this frame's check against the board. */
    fun imuLine(r: FrameResult): String {
        val rms = r[H.IMU_RMS_DEG].let { if (it.isNaN()) "-" else "%.2f°".format(it) }
        val state = when (val g = gyro(r)) {
            is Gyro.Calibrating ->
                if (g.lastFitRejected) "calibrating %d%%, last fit %s".format(g.percent, rms)
                else "calibrating %d%% (turn it about two axes)".format(g.percent)
            Gyro.Calibrated -> "calibrated rms %s".format(rms)
            Gyro.NoClock -> "no clock shared with the camera"
            null -> return "gyro: off"
        }
        val d = r[H.GYRO_DISAGREE_DEG]
        val tilt = r[H.TILT_ERROR_DEG]
        val check = (if (d.isNaN()) "" else "  vs board %.1f°".format(d)) +
            if (tilt.isNaN()) "" else "  vs gravity %.1f°".format(tilt)
        return "gyro %.0f Hz  %s%s".format(r[H.IMU_RATE_HZ], state, check)
    }

    /** The engineering HUD: every number the core reports, a line per subsystem. */
    fun full(r: FrameResult, c: Context): String {
        fun f(slot: Int) = r[slot]
        fun has(slot: Int) = !f(slot).isNaN()
        val sb = StringBuilder()
        sb.append("%.0fx%.0f  %.1f fps  proc %.1f ms (board %.1f, laser %.1f)\n".format(
            f(H.FRAME_W), f(H.FRAME_H), c.fps, r.procMs, f(H.T_BOARD_MS), f(H.T_LASER_MS)))
        sb.append(c.governor?.let { "auto: $it" } ?: "fixed resolution").append('\n')
        if (r.flag(H.DETECTED)) {
            sb.append("board %d pts  rms %.2f px  margin %s  focus %s\n".format(
                f(H.N_CORNERS).toInt(), f(H.REPROJ_RMS),
                if (has(H.POSE_MARGIN)) "%.1fx".format(f(H.POSE_MARGIN)) else "-",
                if (has(H.FOCUS_PCT)) "%.0f%%".format(f(H.FOCUS_PCT)) else "-"))
            sb.append("cam X %.1f  Y %.1f  Z %.1f mm  d %.0f%s\n".format(f(H.CAM_X), f(H.CAM_Y), f(H.CAM_Z), f(H.DISTANCE),
                if (has(H.POSE_SIGMA_MM)) "  ±%.2f mm".format(f(H.POSE_SIGMA_MM)) else ""))
            sb.append("    roll %.1f  pitch %.1f  yaw %.1f deg\n".format(f(H.ROLL), f(H.PITCH), f(H.YAW)))
        } else {
            sb.append("board: not found (%d corners, %d markers)\n".format(f(H.N_CORNERS).toInt(), f(H.N_MARKERS).toInt()))
        }
        if (f(H.RINGS_SEEN) > 0f || f(H.RINGS_MAPPED) > 0f) {
            sb.append("rings %d seen, %d mapped".format(f(H.RINGS_SEEN).toInt(), f(H.RINGS_MAPPED).toInt()))
            if (r.flag(H.POSE_FROM_MARKERS)) sb.append("  pose from them")
            sb.append('\n')
        }
        sb.append("K: %s  fx %.0f cx %.0f cy %.0f\n".format(c.intrinsics, f(H.FX), f(H.CX), f(H.CY)))
        when (f(H.LASER_STATE).toInt()) {
            0 -> sb.append("laser: off")
            1 -> sb.append("laser: none (peak %.0f)".format(f(H.LASER_PEAK)))
            else -> {
                sb.append("laser: %d pts  peak %.0f".format(f(H.LASER_POINTS).toInt(), f(H.LASER_PEAK)))
                if (has(H.LASER_LENGTH)) sb.append("  on board %.0f mm @ %.0f deg".format(f(H.LASER_LENGTH), f(H.LASER_ANGLE)))
                if (f(H.IN_VOLUME) > 0f) sb.append("  in volume %d".format(f(H.IN_VOLUME).toInt()))
            }
        }
        sb.append('\n')
        val plane = when {
            r.flag(H.PLANE_OK) -> "ok"
            r.flag(H.PLANE_STALE) -> "STALE (camera re-calibrated)"
            else -> "none"
        }
        // the cloud: what an export writes (confirmed by independent viewpoints) of all it holds
        sb.append("plane: %s  cloud %d of %d pts confirmed  %.1f MB%s".format(plane, f(H.CLOUD_POINTS).toInt(),
            f(H.CLOUD_RAW).toInt(), f(H.CLOUD_MB), if (r.flag(H.CLOUD_FULL)) "  FULL" else ""))
        if (f(H.VOXELS) > 0f) sb.append("\nvoxels %d  confirmed %d  conflicting %d".format(
            f(H.VOXELS).toInt(), f(H.VOXELS_CONFIRMED).toInt(), f(H.VOXELS_CONFLICT).toInt()))
        if (f(H.VOXELS_CARVED) > 0f) sb.append("  seen through %d".format(f(H.VOXELS_CARVED).toInt()))
        if (!c.gateOn) sb.append("\ngate: off")
        else {
            sb.append("\ngate: %s".format(gateLabel(f(H.GATE_REASON).toInt(), f(H.GATE_GOOD_RUN).toInt(), c.recoverFrames)))
            if (has(H.GATE_ACCEPT_PCT)) sb.append("  %.0f%% of frames".format(f(H.GATE_ACCEPT_PCT)))
            if (has(H.GATE_JUMP_MM)) sb.append("  jump %.1f mm".format(f(H.GATE_JUMP_MM)))
            if (f(H.GATE_GATED) > 0f) sb.append("  held %d pts".format(f(H.GATE_GATED).toInt()))
        }
        sb.append('\n').append(imuLine(r))
        val photoState = f(H.PHOTO_STATE).toInt()
        if (photoState != Photo.OFF) {
            sb.append("\nphotos %d  %s".format(f(H.PHOTO_COUNT).toInt(), photoStateLabel(photoState)))
            if (has(H.CAM_SPEED)) sb.append("  moving %.0f mm/s %.1f deg/s".format(f(H.CAM_SPEED), f(H.CAM_TURN)))
        }
        when (c.modeLine) {
            ModeLine.CAMERA -> sb.append("\ncalib %d/%d views  last rms %s".format(
                f(H.CALIB_COUNT).toInt(), f(H.CALIB_TARGET).toInt(),
                if (has(H.CALIB_RMS)) "%.2f px".format(f(H.CALIB_RMS)) else "-"))
            ModeLine.LASER -> sb.append("\nlines %d/%d  depth %.0f mm  spread %.2f  checks %d  last fit %s".format(
                f(H.PLANE_LINES).toInt(), f(H.PLANE_TARGET).toInt(), f(H.PLANE_DEPTH_MM), f(H.PLANE_SPREAD),
                f(H.PLANE_CHECKS).toInt(),
                if (has(H.PLANE_RMS)) "%.2f mm".format(f(H.PLANE_RMS)) else "-"))
            ModeLine.NONE -> {}
        }
        return sb.toString()
    }
}
