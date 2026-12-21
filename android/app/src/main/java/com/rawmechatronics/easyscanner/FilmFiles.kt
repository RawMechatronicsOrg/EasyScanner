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
 * A recording's film as the phone writes it (`docs/HOSTED.md`, "Film
 * format"): the film is cut into chunks of a few seconds, each with a sidecar
 * of its frames, and every file gets its final name only once it is complete.
 * Nothing here touches Android, so it runs in JVM tests.
 */

/** The film as the camera and the encoder were set up for it: the `camera` block of a recording ([FilmFiles.cameraJson]). */
data class FilmSpec(
    val cameraId: String,
    /** `realtime` or `unknown`: what the camera stamps its frames with ([FilmFiles.timestampSource]). */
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
    /** The camera's geometry as the phone reports it ([FilmFiles.geometryJson]). */
    val geometry: CameraGeometry? = null,
)

/**
 * The camera's geometry as the phone reports it, the `geometry` of a
 * recording's camera block (`docs/HOSTED.md`, "Camera block"): a starting
 * point, the host calibrates its own. Each value is the characteristics', or
 * the first capture result's where they lack it; null where the phone
 * reports nothing. Rectangles are `[left, top, right, bottom]`, as Android's
 * `Rect` has them.
 */
data class CameraGeometry(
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
    /** `DISTORTION_CORRECTION_MODE` in force: `off`, `fast` or `high_quality` ([FilmFiles.modeInForce]). */
    val distortionCorrection: String?,
    /** `CONTROL_VIDEO_STABILIZATION_MODE` in force: `off`, `on` or `preview_stabilization` ([FilmFiles.modeInForce]). */
    val videoStabilization: String?,
)

/** One frame's record in a chunk's sidecar; null where the camera reported nothing. */
data class FilmFrame(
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

object FilmFiles {
    const val RUN_JSON = "run.json"
    /** `bitrate_mode`: variable bitrate, or constant quality where the encoder has it. */
    const val MODE_VBR = "vbr"
    const val MODE_CQ = "cq"

    /**
     * The names of a recording's finished files beside the IMU's: the video
     * chunks and their sidecars, the clock log, `run.json`; numbered with four
     * to six digits. `rig_NNNN.jsonl` is the clock log of a version before
     * record version 3, still served from a recording such a version left.
     */
    val FINAL_NAME = Regex("""video_\d{4,6}\.(mp4|json)|clock_\d{4,6}\.jsonl|rig_\d{4,6}\.jsonl|run\.json""")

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

    /** [SensorClock.timestampSource]. */
    fun timestampSource(realtime: Boolean) = SensorClock.timestampSource(realtime)

    /**
     * The `camera` block: how the film is made, as a recording answers it.
     * [intrinsics] is the app's calibration where it holds at the film's
     * focus ([HostedCalibration.at]), else null.
     */
    fun cameraJson(video: FilmSpec, intrinsics: JSONObject? = null): JSONObject {
        val camera = JSONObject()
            .put("camera_id", video.cameraId)
            .put("timestamp_source", video.timestampSource)
            // a frame's MP4 presentation time is its sensor timestamp in µs
            .put("video_pts", "sensor_timestamp_us")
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
            .put("intrinsics", intrinsics ?: JSONObject.NULL)
            .put("geometry", video.geometry?.let { geometryJson(it) } ?: JSONObject.NULL)
        return camera
    }

    /** The `geometry` of a camera block; a key the phone does not report is null. */
    fun geometryJson(i: CameraGeometry): JSONObject {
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
     * `run.json`: what the recording came to, however it ended. [outcome] is
     * `done` or `failed`; [clockChunks] the clock log's files; [physicalIds]
     * the lenses of a logical camera the film's frames were taken with — more
     * than one, and not every frame has the intrinsics of the calibration.
     * [film]: each stretch filmed, from start to stop on the camera's clock;
     * a stretch still running when the recording closed ends where it closed.
     * [imu]: a recording with `imu_hz`, its IMU files, samples written and
     * samples dropped in all (drops after the last file began are in no
     * header).
     */
    fun runJson(
        endedUtc: String, outcome: String, reason: String, videoChunks: Int, clockChunks: Int,
        physicalIds: List<String> = emptyList(), film: List<Pair<Long, Long>>? = null, imu: Triple<Int, Long, Long>? = null,
    ): String =
        JSONObject()
            .put("ended_utc", endedUtc)
            .put("outcome", outcome)
            .put("reason", reason)
            .put("video_chunks", videoChunks)
            .put("clock_chunks", clockChunks)
            .put("physical_ids", JSONArray(physicalIds))
            .apply {
                if (film != null) put("film", JSONArray(film.map { (a, b) -> JSONObject().put("t_start_ns", a).put("t_end_ns", b) }))
                if (imu != null) put("imu_chunks", imu.first).put("imu_samples", imu.second).put("imu_dropped", imu.third)
            }
            .toString(2)

    /**
     * `video_NNNN.json`: the frames of one chunk in the MP4's order, one
     * record each, one per line.
     */
    fun sidecarJson(chunk: Int, file: String, codec: String, size: Pair<Int, Int>, frames: List<FilmFrame>): String {
        val sb = StringBuilder()
        sb.append("{\"chunk\":").append(chunk)
            .append(",\"file\":").append(JSONObject.quote(file))
            .append(",\"codec\":").append(JSONObject.quote(codec))
            .append(",\"size\":[").append(size.first).append(',').append(size.second).append("]")
            .append(",\"frames\":[")
        frames.forEachIndexed { i, f ->
            sb.append(if (i == 0) "\n" else ",\n")
            frameJson(f, sb)
        }
        sb.append("\n]}\n")
        return sb.toString()
    }

    /**
     * One frame's record, `ts_ns` first, as a sidecar lists it: a stream's
     * `FRAME` carries the same text (`docs/STREAM.md`, "FRAME").
     */
    fun frameJson(f: FilmFrame): String = frameJson(f, StringBuilder()).toString()

    private fun frameJson(f: FilmFrame, sb: StringBuilder): StringBuilder {
        // a float that is not a number would not be JSON: it is written as nothing reported
        fun v(x: Any?) = when {
            x == null -> "null"
            x is Float && !x.isFinite() -> "null"
            x is Double && !x.isFinite() -> "null"
            else -> x.toString()
        }
        return sb.append("{\"ts_ns\":").append(f.tsNs)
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
}
