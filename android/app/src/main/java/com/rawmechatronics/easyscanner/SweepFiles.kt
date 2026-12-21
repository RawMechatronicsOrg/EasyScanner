package com.rawmechatronics.easyscanner

import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone

/*
 * A laser sweep as the phone writes it (Orbiter `docs/SWEEP.md`): the table
 * turns without stopping while the line laser is on and the phone films; the
 * film is cut into chunks of a few seconds and the rig's encoder samples are
 * logged beside it, all in a phone session's `sweep/` directory, and the
 * upload sends each file as soon as it has its final name. Nothing here
 * touches Android, so it runs in JVM tests.
 */

/** What a sweep is set to do: the rings, the turn, the camera's fixed profile and the film. */
data class SweepSettings(
    /** The arm's elevation for each ring, in the order they are run. */
    val ringsElDeg: List<Double> = DEFAULT_RINGS,
    val speedDegS: Double = 3.0,
    /** How far the table turns per ring: a little more than a turn, so the ends overlap. */
    val turnDeg: Double = 380.0,
    val exposureNs: Long = 4_000_000L,
    val iso: Int = 200,
    /** Held for the whole sweep; the focus the rig was calibrated at, since the intrinsics change with focus. */
    val focusDiopters: Double = 2.22,
    val fps: Int = 30,
    val bitrate: Int = 80_000_000,
    /** `vbr`, or `cq` where the encoder has a constant-quality mode. */
    val bitrateMode: String = SweepFiles.MODE_VBR,
    val chunkS: Double = 5.0,
    /** The rig's light during the sweep: with the cross LED on, the platform tiles stay visible next to the laser line. */
    val light: RigLight = RigLight.OFF,
) {
    /**
     * The step rate for [speedDegS] on the azimuth: 525 step/s turn the v2
     * table at about 8.4 °/s. Rounded down, as the contract's example has it
     * (3 °/s → 187). The table's real speed is what the encoder logs.
     */
    val stepHz get() = (speedDegS * STEP_HZ_PER_DEG_S).toInt()

    val chunkNs get() = (chunkS * 1e9).toLong()

    /** What is wrong with these settings on a rig that moves its arm within [limits]; empty when nothing is. */
    fun problems(limits: ElevationLimits): List<String> {
        val out = ArrayList<String>()
        if (ringsElDeg.isEmpty()) out += "no rings"
        ringsElDeg.filter { !limits.contains(it) }.forEach { out += "ring at $it° is outside the arm's travel (${limits.minDeg}…${limits.maxDeg}°)" }
        if (!(speedDegS > 0) || stepHz !in 1..10_000) out += "speed $speedDegS °/s cannot be turned"
        if (!(turnDeg > 0 && turnDeg <= 3600)) out += "turn $turnDeg°"
        if (fps !in 1..120) out += "$fps fps"
        if (exposureNs <= 0) out += "exposure"
        else if (exposureNs > 1_000_000_000L / fps.coerceAtLeast(1)) out += "an exposure of ${exposureNs / 1e6} ms does not fit a frame at $fps fps"
        if (iso <= 0) out += "ISO $iso"
        if (!(focusDiopters >= 0)) out += "focus $focusDiopters dpt"
        if (bitrate !in 1_000_000..1_000_000_000) out += "bitrate"
        if (!(chunkS >= 1 && chunkS <= 60)) out += "chunk $chunkS s"
        return out
    }

    companion object {
        val DEFAULT_RINGS = listOf(25.0, 35.0, 45.0, 55.0, 65.0)
        const val STEP_HZ_PER_DEG_S = 525.0 / 8.4

        /** "25, 35,45" → the rings; null when it is not a list of numbers. */
        fun parseRings(text: String): List<Double>? {
            val parts = text.split(',', ';', ' ').map { it.trim() }.filter { it.isNotEmpty() }
            if (parts.isEmpty()) return null
            return parts.map { it.toDoubleOrNull()?.takeIf { v -> !v.isNaN() && !v.isInfinite() } ?: return null }
        }

        fun ringsText(rings: List<Double>) = rings.joinToString(", ") { num(it) }

        /** 25.0 → "25", 2.22 → "2.22". */
        fun num(v: Double) = if (v == Math.floor(v) && Math.abs(v) < 1e15) v.toLong().toString() else v.toString()
    }
}

/** The film as the camera and the encoder were set up for it: the `camera` block of `session.json`. */
data class SweepVideoSpec(
    val cameraId: String,
    /** `realtime` or `unknown`: what the camera stamps its frames with ([SweepFiles.timestampSource]). */
    val timestampSource: String,
    val activeArray: Pair<Int, Int>,
    val size: Pair<Int, Int>,
    val fps: Int,
    /** The MIME type: `video/hevc` or `video/avc`. */
    val codec: String,
    /** The encoder's own name, for the screen. */
    val encoder: String,
    val bitrate: Int,
    /** `vbr`, `cbr` or `cq`: what the encoder was given, not what was asked for. */
    val bitrateMode: String,
    /** With `cq`: the quality the encoder was given. */
    val quality: Int?,
    val keyFrameIntervalS: Int,
    val chunkS: Double,
    val sensorOrientation: Int,
    val exposureNs: Long,
    val iso: Int,
    val focusDiopters: Double,
    /** Optical stabilisation stays on: the camera cannot switch it off. */
    val ois: Boolean,
    val zoom: Double = 1.0,
    /** A capture node's recording: the camera's geometry as the phone reports it ([SweepFiles.intrinsicsJson]). */
    val intrinsics: CameraIntrinsics? = null,
)

/**
 * The camera's geometry as the phone reports it, for the `intrinsics` of a
 * capture node's record answer (Normal Scanner `docs/CAPTURE.md`, "Camera
 * geometry"): a starting point, the host calibrates its own. Each value is
 * the characteristics', or the first capture result's where they lack it;
 * null where the phone reports nothing. Rectangles are `[left, top, right,
 * bottom]`, as Android's `Rect` has them.
 */
data class CameraIntrinsics(
    /** `LENS_INTRINSIC_CALIBRATION`: `[fx, fy, cx, cy, s]` in pixels of the pre-correction active array. */
    val calibration: List<Float>?,
    /** `LENS_DISTORTION`: `[k1, k2, k3, p1, p2]`. */
    val distortion: List<Float>?,
    /** `LENS_POSE_ROTATION`: the quaternion x, y, z, w. */
    val poseRotation: List<Float>?,
    /** `LENS_POSE_TRANSLATION`, in metres. */
    val poseTranslation: List<Float>?,
    /** `LENS_POSE_REFERENCE`: `primary_camera`, `gyroscope`, `undefined` or `automotive`. */
    val poseReference: String?,
    val pixelArray: Pair<Int, Int>?,
    val preCorrectionActiveArray: List<Int>?,
    val activeArrayRect: List<Int>?,
    val physicalSizeMm: Pair<Float, Float>?,
    /** `SCALER_CROP_REGION` of the video stream's requests. */
    val cropRegion: List<Int>?,
    /** `DISTORTION_CORRECTION_MODE` in force: `off`, `fast` or `high_quality` ([SweepFiles.modeInForce]). */
    val distortionCorrection: String?,
    /** `CONTROL_VIDEO_STABILIZATION_MODE` in force: `off`, `on` or `preview_stabilization` ([SweepFiles.modeInForce]). */
    val videoStabilization: String?,
)

/** One frame's record in a chunk's sidecar; null where the camera reported nothing. */
data class SweepFrame(
    val tsNs: Long,
    val frameNumber: Long?,
    val exposureNs: Long?,
    val iso: Int?,
    val skewNs: Long?,
    val durationNs: Long?,
    val focusDiopters: Float?,
    /**
     * `LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID`: which of a logical camera's
     * lenses took the frame; null on a camera of one lens, or when the result
     * does not say. A lens that changes changes the intrinsics.
     */
    val physicalId: String? = null,
    /** `LENS_FOCAL_LENGTH` of this frame, mm. */
    val focalLengthMm: Float? = null,
    /** `LENS_STATE`: `stationary` or `moving`. */
    val lensState: String? = null,
    /** `LENS_INTRINSIC_CALIBRATION` of this frame's result: `[fx, fy, cx, cy, s]`. */
    val intrinsic: List<Float>? = null,
)

/** One ring as it went: `rings` of `run.json`. */
data class SweepRing(
    val elDeg: Double,
    val azStartDeg: Double?,
    val azTurnedDeg: Double,
    val tStartNs: Long,
    val tEndNs: Long,
)

object SweepFiles {
    const val RUN_JSON = "run.json"
    const val VERSION = 1
    /** The phone session's format, as the core writes it (`core/algo/src/photo_session.rs`). */
    const val SESSION_SCHEMA = "orbiter.native.photo_session.v1"
    /** `bitrate_mode`: variable bitrate, or constant quality where the encoder has it. */
    const val MODE_VBR = "vbr"
    const val MODE_CQ = "cq"

    /** The names of a film's finished files: the video chunks and their sidecars, the rig log, `run.json`; numbered with four to six digits. */
    val FINAL_NAME = Regex("""video_\d{4,6}\.(mp4|json)|rig_\d{4,6}\.jsonl|run\.json""")

    /** `2026-11-18T17:31:02Z`: a time as `run.json` and `session.json` carry it. */
    fun utc(d: Date): String =
        SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss'Z'", Locale.US).apply { timeZone = TimeZone.getTimeZone("UTC") }.format(d)

    /** `video_0001.mp4`: numbered from 1, at least four digits. */
    fun name(prefix: String, n: Int, ext: String): String {
        require(n in 1..999_999) { "file number $n" }
        return String.format(Locale.ROOT, "%s_%04d.%s", prefix, n, ext)
    }

    /** Where [name] is written until it is complete: `.video_0001.mp4.part`. */
    fun partName(name: String) = ".$name.part"

    /** The file under its temporary name, renamed to [name] once complete: a file with its final name never changes. */
    fun publish(part: File, name: String): File {
        val done = File(part.parentFile, name)
        if (!part.renameTo(done)) throw IOException("${part.name} cannot be renamed to $name")
        return done
    }

    /** [text] into [dir]/[name], through its temporary name. */
    fun writeAtomically(dir: File, name: String, text: String): File {
        val part = File(dir, partName(name))
        part.writeText(text, Charsets.UTF_8)
        return publish(part, name)
    }

    fun timestampSource(realtime: Boolean) = if (realtime) "realtime" else "unknown"

    /**
     * `session.json` of a sweep: the fields every phone session has, the
     * phone it was recorded on, and the `sweep` block — what the phone set
     * out to do and how the film is made.
     */
    fun sessionJson(
        sessionId: String, startedUtc: String, device: JSONObject, video: SweepVideoSpec,
        rigAddress: String, poseHz: Int?, s: SweepSettings,
    ): String {
        val sweep = JSONObject()
            .put("version", VERSION)
            .put("camera", cameraJson(video))
            .put("rig", JSONObject().put("address", rigAddress).put("pose_hz", poseHz ?: JSONObject.NULL))
            .put(
                "plan", JSONObject()
                    .put("rings_el_deg", JSONArray(s.ringsElDeg))
                    .put("az_speed_deg_s", s.speedDegS)
                    .put("step_hz", s.stepHz)
                    .put("turn_deg", s.turnDeg)
                    .put("laser", true)
                    .put("light", s.light.wire),
            )
        return JSONObject()
            .put("schema", SESSION_SCHEMA)
            .put("session_id", sessionId)
            .put("started_utc", startedUtc)
            .put("device", device)
            .put("sweep", sweep)
            .toString(2)
    }

    /** The `camera` block of a sweep: how the film is made. A capture node answers it to `POST /record/open`. */
    fun cameraJson(video: SweepVideoSpec): JSONObject {
        val camera = JSONObject()
            .put("camera_id", video.cameraId)
            .put("timestamp_source", video.timestampSource)
            .put("active_array", JSONArray(listOf(video.activeArray.first, video.activeArray.second)))
            .put("video_size", JSONArray(listOf(video.size.first, video.size.second)))
            .put("fps", video.fps)
            .put("codec", video.codec)
            .put("bitrate", video.bitrate)
            .put("bitrate_mode", video.bitrateMode)
        if (video.quality != null) camera.put("quality", video.quality)
        camera.put("key_frame_interval_s", video.keyFrameIntervalS)
            .put("chunk_s", video.chunkS)
            .put("sensor_orientation", video.sensorOrientation)
            .put("exposure_ns", video.exposureNs)
            .put("iso", video.iso)
            .put("focus_diopters", video.focusDiopters)
            .put("ois", video.ois)
            .put("zoom", video.zoom)
        if (video.intrinsics != null) camera.put("intrinsics", intrinsicsJson(video.intrinsics))
        return camera
    }

    /** The `intrinsics` of a capture node's `camera` block; a key the phone does not report is null. */
    fun intrinsicsJson(i: CameraIntrinsics): JSONObject {
        fun floats(v: List<Float>?): Any = v?.let { JSONArray(it.map { x -> number(x) }) } ?: JSONObject.NULL
        fun ints(v: List<Int>?): Any = v?.let { JSONArray(it) } ?: JSONObject.NULL
        return JSONObject()
            .put("calibration", floats(i.calibration))
            .put("distortion", floats(i.distortion))
            .put("pose_rotation", floats(i.poseRotation))
            .put("pose_translation", floats(i.poseTranslation))
            .put("pose_reference", i.poseReference ?: JSONObject.NULL)
            .put("pixel_array", ints(i.pixelArray?.toList()))
            .put("pre_correction_active_array", ints(i.preCorrectionActiveArray))
            .put("active_array_rect", ints(i.activeArrayRect))
            .put("physical_size_mm", floats(i.physicalSizeMm?.toList()))
            .put("crop_region", ints(i.cropRegion))
            .put("distortion_correction", i.distortionCorrection ?: JSONObject.NULL)
            .put("video_stabilization", i.videoStabilization ?: JSONObject.NULL)
    }

    /** A float as JSON has it: its shortest decimal, as a double; not a number is null. */
    private fun number(x: Float): Any = if (x.isNaN() || x.isInfinite()) JSONObject.NULL else x.toString().toDouble()

    /** `LENS_STATE` in words (0 stationary, 1 moving); null for nothing or a value Android does not define. */
    fun lensState(state: Int?): String? = when (state) {
        0 -> "stationary"
        1 -> "moving"
        else -> null
    }

    /** `DISTORTION_CORRECTION_MODE` values (OFF, FAST, HIGH_QUALITY) in words. */
    val DISTORTION_CORRECTION_MODES = mapOf(0 to "off", 1 to "fast", 2 to "high_quality")

    /** `CONTROL_VIDEO_STABILIZATION_MODE` values (OFF, ON, PREVIEW_STABILIZATION of Android 13) in words. */
    val VIDEO_STABILIZATION_MODES = mapOf(0 to "off", 1 to "on", 2 to "preview_stabilization")

    /**
     * A mode in force, in words ([names]; 0 is OFF in both controls): `off`
     * on a camera whose characteristics do not offer the control ([available]
     * absent, empty or only OFF), since nothing there can be on; otherwise
     * the mode of the film session's capture result ([inForce]), and null
     * when there is no such result or it carries no value Android defines —
     * unknown, not off.
     */
    fun modeInForce(available: IntArray?, inForce: Int?, names: Map<Int, String>): String? {
        if (available == null || available.all { it == 0 }) return names[0]
        return inForce?.let { names[it] }
    }

    /**
     * `run.json`: what the sweep came to, however it ended. [outcome] is
     * `done`, `stopped` or `failed`; [physicalIds] the lenses of a logical
     * camera the film's frames were taken with — more than one, and not every
     * frame has the intrinsics of the calibration. [film]: for a recording
     * that is filmed in stretches (a capture node's, between the stops of a
     * scan), each stretch from start to stop on the camera's clock; a stretch
     * still running when the recording closed ends where it closed. [imu]: a
     * recording with `imu_hz`, its IMU files, samples written and samples
     * dropped in all (drops after the last file began are in no header).
     */
    fun runJson(
        endedUtc: String, outcome: String, reason: String, videoChunks: Int, rigSegments: Int, rings: List<SweepRing>,
        physicalIds: List<String> = emptyList(), film: List<Pair<Long, Long>>? = null, imu: Triple<Int, Long, Long>? = null,
    ): String =
        JSONObject()
            .put("ended_utc", endedUtc)
            .put("outcome", outcome)
            .put("reason", reason)
            .put("video_chunks", videoChunks)
            .put("rig_segments", rigSegments)
            .put("physical_ids", JSONArray(physicalIds))
            .put("rings", JSONArray(rings.map {
                JSONObject().put("el_deg", it.elDeg).put("az_start_deg", it.azStartDeg ?: JSONObject.NULL)
                    .put("az_turned_deg", Math.round(it.azTurnedDeg * 1000) / 1000.0)
                    .put("t_start_ns", it.tStartNs).put("t_end_ns", it.tEndNs)
            }))
            .apply {
                if (film != null) put("film", JSONArray(film.map { (a, b) -> JSONObject().put("t_start_ns", a).put("t_end_ns", b) }))
                if (imu != null) put("imu_chunks", imu.first).put("imu_samples", imu.second).put("imu_dropped", imu.third)
            }
            .toString(2)

    /**
     * `video_NNNN.json`: the frames of one chunk in the MP4's order, one
     * record each, one per line.
     */
    fun sidecarJson(chunk: Int, file: String, codec: String, size: Pair<Int, Int>, frames: List<SweepFrame>): String {
        // a float that is not a number would not be JSON: it is written as nothing reported
        fun v(x: Any?) = when {
            x == null -> "null"
            x is Float && !x.isFinite() -> "null"
            x is Double && !x.isFinite() -> "null"
            else -> x.toString()
        }
        val sb = StringBuilder()
        sb.append("{\"chunk\":").append(chunk)
            .append(",\"file\":").append(JSONObject.quote(file))
            .append(",\"codec\":").append(JSONObject.quote(codec))
            .append(",\"size\":[").append(size.first).append(',').append(size.second).append("]")
            .append(",\"frames\":[")
        frames.forEachIndexed { i, f ->
            sb.append(if (i == 0) "\n" else ",\n")
            sb.append("{\"ts_ns\":").append(f.tsNs)
                .append(",\"frame_number\":").append(v(f.frameNumber))
                .append(",\"exposure_ns\":").append(v(f.exposureNs))
                .append(",\"iso\":").append(v(f.iso))
                .append(",\"skew_ns\":").append(v(f.skewNs))
                .append(",\"duration_ns\":").append(v(f.durationNs))
                .append(",\"focus_diopters\":").append(v(f.focusDiopters))
                .append(",\"physical_id\":").append(f.physicalId?.let { JSONObject.quote(it) } ?: "null")
                .append(",\"focal_length_mm\":").append(v(f.focalLengthMm))
                .append(",\"lens_state\":").append(f.lensState?.let { JSONObject.quote(it) } ?: "null")
                .append(",\"intrinsic\":").append(f.intrinsic?.takeIf { it.all { x -> x.isFinite() } }?.joinToString(",", "[", "]") ?: "null")
                .append('}')
        }
        sb.append("\n]}\n")
        return sb.toString()
    }
}
