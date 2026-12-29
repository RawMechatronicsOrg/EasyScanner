package com.rawmechatronics.easyscanner

import android.app.job.JobScheduler
import android.content.Context
import androidx.preference.PreferenceManager
import org.json.JSONArray
import org.json.JSONObject

/** Everything the Settings screen controls (keys in `res/xml/preferences.xml` and the `prefs_*.xml` screens it opens). */
data class AppSettings(
    val targetFps: Int,
    val autoResolution: Boolean,
    /** Longest side of the analysis stream; 0 = the largest the camera offers. */
    val maxLongSide: Int,
    val cameraId: String,
    val manualFocus: Boolean,
    val focusDiopters: Float,
    val manualExposure: Boolean,
    val exposureUs: Int,
    val iso: Int,
    val exposureComp: Int,
    val board: Board,
    val laserEnabled: Boolean,
    val laserColor: String,
    val laserThresh: Int,
    val laserMinSat: Int,
    val laserWithoutBoard: Boolean,
    val volumeHeightMm: Double,
    val volumeMarginMm: Double,
    val calibViews: Int,
    val planeViews: Int,
    val aruco3: Boolean,
    /** Map ring markers and take the pose from them where the board is hidden. */
    val ringMarkers: Boolean,
    val roiTracking: Boolean,
    val draw: Draw,
    val photos: Photos,
    val gate: Gate,
    val imu: Imu,
    /** The four tool modes instead of the guided steps. */
    val expertMode: Boolean,
    /**
     * Beside every scan session, a device capture of what the sensors gave
     * (`docs/CAPTURE.md`, [DeviceCapture]), to replay the scan on a computer.
     */
    val keepRaw: Boolean,
    /** [board] as last confirmed in the guided Board step, or null. */
    val boardConfirmed: String?,
    /**
     * The scan screen's engine runs on a PC at [enginePc] (Settings →
     * Advanced → Engine, `docs/STREAM.md` "Phone-led"), not on this phone.
     */
    val engineOnPc: Boolean = false,
    /** The PC's address as typed, `<ip>[:<port>]` ([StreamClient.parse]); empty when none was given. */
    val enginePc: String = "",
    /** The phone's number among several, large on its screen and in what it tells a PC; null: it has none. */
    val phoneNumber: Int? = null,
) {
    /** Where the engine runs: null on this phone, else the PC's host and port; a PC with no good address is ("", 0). */
    val engineAt: Pair<String, Int>? get() = if (!engineOnPc) null else StreamClient.parse(enginePc) ?: ("" to 0)

    data class Board(val squaresX: Int, val squaresY: Int, val squareMm: Double, val markerMm: Double, val dict: Int) {
        /** Identifies the board, so changing any number un-confirms it. */
        val key get() = "${squaresX}x$squaresY/$squareMm/$markerMm/$dict"
    }

    /** A printable board from `charuco/boards/boards.json`. */
    data class BoardPreset(val paper: String, val board: Board) {
        val label get() = "$paper · ${board.squaresX}×${board.squaresY} · ${board.squareMm.fmt()} mm"
    }
    data class Draw(val grid: Boolean, val axes: Boolean, val corners: Boolean, val volume: Boolean, val cloud: Boolean)

    /**
     * The motion sensors: [enabled] uses the gyroscope (calibration, checks,
     * branch choice), [smooth] also fuses it into the triangulation pose
     * (experimental), [record] writes them into scan sessions.
     */
    data class Imu(val enabled: Boolean, val smooth: Boolean, val record: Boolean) {
        /** Whether the sensors need to run at all. */
        val wanted get() = enabled || record
    }

    /** Photo keyframes: [trigger] is "both", "interval" or "motion". */
    data class Photos(
        val trigger: String,
        val intervalS: Double,
        val moveMm: Double,
        val turnDeg: Double,
        val maxSpeedMmS: Double,
        val maxTurnDegS: Double,
        /** Take photo keyframes during every scan. */
        val withScan: Boolean,
    )

    /**
     * What may enter the scan cloud (`core/algo/src/gate.rs`, whose doc
     * comments give the reasons for the defaults, mirrored here).
     */
    data class Gate(
        val enabled: Boolean,
        val minCorners: Int,
        val maxReprojPx: Double,
        val minMargin: Double,
        val maxSpeedMmS: Double,
        val maxTurnDegS: Double,
        val maxJumpMm: Double,
        val recoverFrames: Int,
        val minIncidenceDeg: Double,
        val minMass: Double,
        val minRangeMm: Double,
        val maxRangeMm: Double,
    )

    /** The core's `Config` JSON (`core/algo/src/config.rs`). */
    fun nativeConfig(camera: CameraInfo?, sensors: ImuSource? = null): String = JSONObject().apply {
        put("board", JSONObject().apply {
            put("squares_x", board.squaresX)
            put("squares_y", board.squaresY)
            put("square_mm", board.squareMm)
            put("marker_mm", board.markerMm)
            put("dict", board.dict)
        })
        put("laser", JSONObject().apply {
            put("enabled", laserEnabled)
            put("color", laserColor)
            put("thresh", laserThresh)
            put("min_sat", laserMinSat)
            put("without_board", laserWithoutBoard)
        })
        put("volume", JSONObject().apply {
            put("height_mm", volumeHeightMm)
            put("margin_mm", volumeMarginMm)
        })
        put("detector", JSONObject().apply {
            put("aruco3", aruco3)
            put("roi_tracking", roiTracking)
        })
        put("markers", JSONObject().apply { put("enabled", ringMarkers) })
        put("draw", JSONObject().apply {
            put("grid", draw.grid)
            put("axes", draw.axes)
            put("corners", draw.corners)
            put("volume", draw.volume)
            put("cloud", draw.cloud)
        })
        put("camera", JSONObject().apply {
            put("id", camera?.id ?: cameraId)
            camera?.guess?.let { g ->
                put("guess", JSONObject().apply {
                    put("fx", g.fx); put("fy", g.fy); put("cx", g.cx); put("cy", g.cy)
                    put("dist", JSONArray(g.dist.toList()))
                    put("width", g.width); put("height", g.height)
                })
            }
            if (manualFocus && camera?.manualFocus == true) put("focus_diopters", focusDiopters.toDouble())
            camera?.let { put("timestamp_source", SensorClock.timestampSource(it.timestampRealtime)) }
        })
        put("imu", JSONObject().apply {
            put("enabled", imu.enabled)
            put("smooth", imu.smooth)
            put("record", imu.record)
            // the second clock guess for a camera that does not stamp REALTIME
            put("boot_minus_mono_ns", SensorClock.phone.bootMinusMono())
            put("requested_hz", ImuSource.REQUESTED_HZ)
            sensors?.let { put("sensors", it.describe()) }
        })
        put("keyframes", JSONObject().apply {
            // a trigger that is not selected is sent as 0 = off
            val interval = photos.trigger != "motion"
            val motion = photos.trigger != "interval"
            put("interval_s", if (interval) photos.intervalS else 0.0)
            put("move_mm", if (motion) photos.moveMm else 0.0)
            put("turn_deg", if (motion) photos.turnDeg else 0.0)
            put("max_speed_mm_s", photos.maxSpeedMmS)
            put("max_turn_deg_s", photos.maxTurnDegS)
        })
        put("gate", JSONObject().apply {
            put("enabled", gate.enabled)
            put("min_corners", gate.minCorners)
            put("max_reproj_px", gate.maxReprojPx)
            put("min_margin", gate.minMargin)
            put("max_speed_mm_s", gate.maxSpeedMmS)
            put("max_turn_deg_s", gate.maxTurnDegS)
            put("max_jump_mm", gate.maxJumpMm)
            put("recover_frames", gate.recoverFrames)
            put("min_incidence_deg", gate.minIncidenceDeg)
            put("min_mass", gate.minMass)
            put("min_range_mm", gate.minRangeMm)
            put("max_range_mm", gate.maxRangeMm)
        })
        put("calib_views", calibViews)
        put("plane_views", planeViews)
    }.toString()

    companion object {
        /**
         * Settings of features this app no longer has (the uploads to a host, the rig control and the
         * laser sweep, removed after v0.5.0) and the upload job they may have left pending: a host's token
         * among them, which no screen shows any more. Cheap, so run at every start.
         */
        fun dropRemoved(ctx: Context) {
            val p = PreferenceManager.getDefaultSharedPreferences(ctx)
            val gone = p.all.keys.filter { k -> REMOVED_PREFIXES.any { k.startsWith(it) } }
            if (gone.isNotEmpty()) p.edit().apply { gone.forEach(::remove) }.apply()
            ctx.getSystemService(JobScheduler::class.java)?.cancel(REMOVED_UPLOAD_JOB)
        }

        /**
         * Every setting of the uploads (`host_`), the rig control (`rig_`, among them the last rig's
         * name and address and the phone's owner id with it) and the sweeps (`sweep_`); no setting the
         * app has now starts so.
         */
        private val REMOVED_PREFIXES = listOf("host_", "rig_", "sweep_")
        private const val REMOVED_UPLOAD_JOB = 7101

        fun load(ctx: Context): AppSettings {
            val p = PreferenceManager.getDefaultSharedPreferences(ctx)
            fun str(k: String, d: String) = p.getString(k, d) ?: d
            fun int(k: String, d: Int) = str(k, d.toString()).trim().toIntOrNull() ?: d
            fun dbl(k: String, d: Double) = str(k, d.toString()).trim().replace(',', '.').toDoubleOrNull() ?: d
            return AppSettings(
                targetFps = int("target_fps", 30).coerceIn(5, 120),
                autoResolution = p.getBoolean("auto_resolution", true),
                maxLongSide = int("max_long_side", 1920),
                cameraId = str("camera_id", ""),
                manualFocus = p.getBoolean("manual_focus", false),
                focusDiopters = p.getInt("focus_tenths", 30) / 10f,
                manualExposure = p.getBoolean("manual_exposure", false),
                exposureUs = p.getInt("exposure_us", 8000),
                iso = p.getInt("iso", 400),
                exposureComp = p.getInt("exposure_comp", 0),
                board = Board(
                    squaresX = int("board_squares_x", 8),
                    squaresY = int("board_squares_y", 8),
                    squareMm = dbl("board_square_mm", 45.0),
                    markerMm = dbl("board_marker_mm", 33.3),
                    dict = int("board_dict", 5),
                ),
                laserEnabled = p.getBoolean("laser_enabled", true),
                laserColor = str("laser_color", "red"),
                laserThresh = p.getInt("laser_thresh", 12),
                laserMinSat = p.getInt("laser_min_sat", 40),
                laserWithoutBoard = p.getBoolean("laser_without_board", true),
                volumeHeightMm = dbl("volume_height_mm", 0.0),
                volumeMarginMm = dbl("volume_margin_mm", 20.0),
                calibViews = p.getInt("calib_views", 64),
                planeViews = p.getInt("plane_views", 10),
                aruco3 = p.getBoolean("aruco3", false),
                ringMarkers = p.getBoolean("ring_markers", false),
                roiTracking = p.getBoolean("roi_tracking", true),
                draw = Draw(
                    grid = p.getBoolean("draw_grid", true),
                    axes = p.getBoolean("draw_axes", true),
                    corners = p.getBoolean("draw_corners", true),
                    volume = p.getBoolean("draw_volume", true),
                    cloud = p.getBoolean("draw_cloud", true),
                ),
                photos = Photos(
                    trigger = str("photo_trigger", "both"),
                    intervalS = dbl("photo_interval_s", 5.0),
                    moveMm = dbl("photo_move_mm", 50.0),
                    turnDeg = dbl("photo_turn_deg", 10.0),
                    maxSpeedMmS = dbl("photo_max_speed", 40.0),
                    maxTurnDegS = dbl("photo_max_turn", 8.0),
                    withScan = p.getBoolean("photos_with_scan", true),
                ),
                gate = Gate(
                    enabled = p.getBoolean("gate_enabled", true),
                    minCorners = int("gate_min_corners", 12).coerceAtLeast(4),
                    maxReprojPx = dbl("gate_max_reproj_px", 1.2),
                    minMargin = dbl("gate_min_margin", 3.0),
                    maxSpeedMmS = dbl("gate_max_speed", 50.0),
                    maxTurnDegS = dbl("gate_max_turn", 10.0),
                    maxJumpMm = dbl("gate_max_jump_mm", 3.0),
                    recoverFrames = int("gate_recover_frames", 5).coerceAtLeast(0),
                    minIncidenceDeg = dbl("gate_min_incidence_deg", 15.0),
                    minMass = dbl("gate_min_mass", 100.0),
                    minRangeMm = dbl("gate_min_range_mm", 120.0),
                    maxRangeMm = dbl("gate_max_range_mm", 600.0),
                ),
                imu = Imu(
                    enabled = p.getBoolean("imu_enabled", true),
                    smooth = p.getBoolean("imu_smooth", false),
                    record = p.getBoolean("imu_record", true),
                ),
                expertMode = p.getBoolean("expert_mode", false),
                keepRaw = p.getBoolean("keep_raw", false),
                boardConfirmed = p.getString("board_confirmed", null),
                engineOnPc = p.getBoolean("engine_on_pc", false),
                enginePc = str("engine_pc", "").trim(),
                phoneNumber = phoneNumber(ctx),
            )
        }

        const val MAX_PHONE_NUMBER = 99

        /** [AppSettings.phoneNumber] alone. */
        fun phoneNumber(ctx: Context): Int? = PreferenceManager.getDefaultSharedPreferences(ctx)
            .getString("phone_number", null)?.trim()?.toIntOrNull()?.takeIf { it in 1..MAX_PHONE_NUMBER }

        val BOARD_PRESETS = listOf(
            BoardPreset("A4", Board(4, 6, 45.0, 33.3, 5)),
            BoardPreset("A3", Board(6, 8, 45.0, 33.3, 5)),
            BoardPreset("A2", Board(8, 10, 45.0, 33.3, 5)),
            BoardPreset("A1", Board(9, 13, 60.0, 44.4, 5)),
            BoardPreset("A0", Board(10, 14, 80.0, 59.2, 5)),
        )

        /** Make [b] the board in the settings. */
        fun saveBoard(ctx: Context, b: Board) {
            PreferenceManager.getDefaultSharedPreferences(ctx).edit()
                .putString("board_squares_x", b.squaresX.toString())
                .putString("board_squares_y", b.squaresY.toString())
                .putString("board_square_mm", b.squareMm.fmt())
                .putString("board_marker_mm", b.markerMm.fmt())
                .putString("board_dict", b.dict.toString())
                .apply()
        }
    }
}

/** 45.0 → "45", 33.3 → "33.3": the way the board sheets print the numbers. */
private fun Double.fmt() = if (this == Math.floor(this)) toInt().toString() else toString()
