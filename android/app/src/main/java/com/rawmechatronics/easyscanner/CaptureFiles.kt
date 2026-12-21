package com.rawmechatronics.easyscanner

import org.json.JSONArray
import org.json.JSONException
import org.json.JSONObject
import java.io.File
import java.io.IOException

/*
 * A capture as the phone writes it on its own (`docs/CAPTURE.md`,
 * `easyscanner.capture.v1`, mode `device`): `capture.json`, a
 * `stills.jsonl` line, `run.json`, the folder's name, the calibration
 * snapshot. The film, its sidecars and the IMU files are a hosted
 * recording's ([FilmFiles], [ImuFiles]). Nothing here touches Android, so it
 * runs in JVM tests; [DeviceCapture] drives it.
 */

/** How a capture was recorded: `capture.json`'s `record`. */
data class CaptureRecord(
    val writerVersion: String,
    val chunkS: Double,
    val fps: Int,
    /** 0 without IMU files. */
    val imuHz: Int,
    val film: Boolean,
    val stills: Boolean,
    val engineLog: Boolean,
    val yuv: Boolean,
    /** The frames the engine got at the open. */
    val analysisSize: Pair<Int, Int>?,
    /** The scan session made beside it. */
    val sessionId: String?,
    /** What the writer had to give up, for a person. */
    val notes: List<String>,
)

/** The phone: `capture.json`'s `device`; null where it is not known. */
data class CaptureDevice(val manufacturer: String?, val model: String?, val sdk: Int?, val appVersion: String?)

/** `capture.json`'s `clocks`, without a clock reference. */
data class CaptureClocks(
    /** `realtime` or `unknown`. */
    val timestampSource: String,
    /** `sensor` or `monotonic`; null without a film. */
    val videoTimebase: String?,
    val bootMinusMonoNs: Long?,
)

/** One still, a line of `stills.jsonl`; null where the capture result reported nothing. */
data class CaptureStill(
    val n: Int,
    val tsNs: Long,
    val w: Int,
    val h: Int,
    val bytes: Long,
    val sha256: String,
    val exposureNs: Long?,
    val iso: Int?,
    val focusDiopters: Float?,
    val physicalId: String?,
    /** `timestamp` or `order`: how the JPEG was paired with its capture result; null when none came. */
    val paired: String?,
    /** Taken in one request with the film's and the analysis stream's frame of the same time. */
    val sameRequest: Boolean,
    /** The name the still was asked for under; null when none. */
    val id: String?,
    /** The app's calibration where it holds at the still's focus; absent otherwise. */
    val intrinsics: JSONObject? = null,
) {
    val file: String get() = FilmFiles.name("still", n, "jpg")
}

object CaptureFiles {
    const val SCHEMA = "easyscanner.capture.v1"
    /** The captures' folder in the app's external files, beside `sessions/`. */
    const val DIR = "captures"
    const val CAPTURE_JSON = "capture.json"
    const val STILLS = "stills.jsonl"
    const val ENGINE_LOG = "engine.jsonl"
    const val CALIBRATION = "calibration"
    /** In [CALIBRATION]: the files whose contents differ at the close. */
    const val CLOSE = "close"
    /**
     * The calibration files the engine loads at its start, from the app's
     * files directory: `core/algo/src/config.rs` (`IntrinsicsFile`,
     * `PlaneFile`) and `imu_calib.json` (`docs/SCAN_SESSION.md`).
     */
    val CALIBRATION_FILES = listOf("live_intrinsics.json", "laser_plane.json", "imu_calib.json")

    /** A capture's name: a letter or digit, then up to 79 of `A-Z a-z 0-9 _ -`. */
    val ID = Regex("[A-Za-z0-9][A-Za-z0-9_-]{0,79}")

    /** A new capture's folder under [root]: [stamp], or `stamp-2`, `-3`, … when that is taken; a folder that exists is never written into. */
    fun folder(root: File, stamp: String): File {
        require(ID.matches(stamp)) { "capture id $stamp" }
        return generateSequence(1) { it + 1 }.map { File(root, if (it == 1) stamp else "$stamp-$it") }.first { !it.exists() }
    }

    /**
     * `capture.json`, written once at the open: one key a line, each value
     * compact, in the specification's order. [camera]: the camera block
     * ([camera]), null without a film. [imu]: the rate asked for and the
     * sensors, null without IMU files. [calibration]: the files in
     * `calibration/`; [complete]: the writer knew every one the phone held.
     */
    fun captureJson(
        id: String, startedUtc: String, record: CaptureRecord, device: CaptureDevice, clocks: CaptureClocks,
        camera: JSONObject?, imu: Pair<Int, List<ImuSensor>>?, calibration: List<String>, complete: Boolean,
    ): String {
        fun q(s: String?) = s?.let(JSONObject::quote) ?: "null"
        val r = StringBuilder()
            .append("{\"mode\":\"device\"")
            .append(",\"writer\":{\"app\":\"easyscanner\",\"version\":").append(q(record.writerVersion)).append('}')
            .append(",\"chunk_s\":").append(number(record.chunkS))
            .append(",\"fps\":").append(record.fps)
            .append(",\"imu_hz\":").append(record.imuHz)
            .append(",\"film\":").append(record.film)
            .append(",\"stills\":").append(record.stills)
            .append(",\"engine_log\":").append(record.engineLog)
            .append(",\"yuv\":").append(record.yuv)
            .append(",\"analysis_size\":").append(record.analysisSize?.let { "[${it.first},${it.second}]" } ?: "null")
            .append(",\"rec_id\":null,\"stream_id\":null,\"address\":null")
            .append(",\"session_id\":").append(q(record.sessionId))
            .append(",\"notes\":").append(JSONArray(record.notes).toString())
            .append('}')
        val d = StringBuilder()
            .append("{\"platform\":\"android\"")
            .append(",\"manufacturer\":").append(q(device.manufacturer))
            .append(",\"model\":").append(q(device.model))
            .append(",\"sdk\":").append(device.sdk?.toString() ?: "null")
            .append(",\"app_version\":").append(q(device.appVersion))
            .append('}')
        val c = StringBuilder()
            .append("{\"timestamp_source\":").append(q(clocks.timestampSource))
            .append(",\"video_timebase\":").append(q(clocks.videoTimebase))
            .append(",\"boot_minus_mono_ns\":").append(clocks.bootMinusMonoNs?.toString() ?: "null")
            .append(",\"reference\":null}")
        val i = imu?.let { (hz, sensors) -> "{\"requested_hz\":$hz,\"sensors\":${ImuFiles.sensorsJson(sensors)}}" } ?: "null"
        val k = "{\"files\":${JSONArray(calibration)},\"complete\":$complete}"
        return "{\n" +
            "  \"schema\": \"$SCHEMA\",\n" +
            "  \"capture_id\": ${q(id)},\n" +
            "  \"started_utc\": ${q(startedUtc)},\n" +
            "  \"record\": $r,\n" +
            "  \"device\": $d,\n" +
            "  \"clocks\": $c,\n" +
            "  \"camera\": ${camera?.toString() ?: "null"},\n" +
            "  \"imu\": $i,\n" +
            "  \"calibration\": $k\n" +
            "}\n"
    }

    /**
     * A device capture's camera block (`docs/CAPTURE.md`, `capture.json`):
     * the hosted one ([FilmFiles.cameraJson]) with what a device capture may
     * hold beside it: `video_pts` `monotonic_us` with a [monotonic] film,
     * `exposure_ns` and `iso` null on auto exposure, `focus_diopters` null
     * while autofocus runs, and `video_color` as the encoder said it.
     */
    fun camera(
        spec: FilmSpec, intrinsics: JSONObject?, monotonic: Boolean, autoExposure: Boolean, focusLocked: Boolean,
        videoColor: JSONObject?,
    ): JSONObject {
        val c = FilmFiles.cameraJson(spec, intrinsics)
        if (monotonic) c.put("video_pts", "monotonic_us")
        if (autoExposure) c.put("exposure_ns", JSONObject.NULL).put("iso", JSONObject.NULL)
        if (!focusLocked) c.put("focus_diopters", JSONObject.NULL)
        if (videoColor != null) c.put("video_color", videoColor)
        return c
    }

    /**
     * `video_color` from the encoder's output format: `KEY_COLOR_RANGE`
     * (1 full, 2 limited) and `KEY_COLOR_STANDARD` (1 BT.709, 2 and 4
     * BT.601, 6 BT.2020); a value it does not give is null.
     */
    fun videoColor(range: Int?, standard: Int?): JSONObject = JSONObject()
        .put("range", when (range) {
            1 -> "full"
            2 -> "limited"
            else -> JSONObject.NULL
        })
        .put("standard", when (standard) {
            1 -> "bt709"
            2, 4 -> "bt601"
            6 -> "bt2020"
            else -> JSONObject.NULL
        })

    /** One line of `stills.jsonl`, with its `\n`, in the specification's order. */
    fun stillLine(s: CaptureStill): String {
        fun v(x: Any?) = when {
            x == null -> "null"
            x is Float && !x.isFinite() -> "null"
            else -> x.toString()
        }
        val sb = StringBuilder()
            .append("{\"n\":").append(s.n)
            .append(",\"file\":").append(JSONObject.quote(s.file))
            .append(",\"ts_ns\":").append(s.tsNs)
            .append(",\"w\":").append(s.w)
            .append(",\"h\":").append(s.h)
            .append(",\"bytes\":").append(s.bytes)
            .append(",\"sha256\":").append(JSONObject.quote(s.sha256))
            .append(",\"exposure_ns\":").append(v(s.exposureNs))
            .append(",\"iso\":").append(v(s.iso))
            .append(",\"focus_diopters\":").append(v(s.focusDiopters))
            .append(",\"physical_id\":").append(s.physicalId?.let(JSONObject::quote) ?: "null")
            .append(",\"paired\":").append(s.paired?.let(JSONObject::quote) ?: "null")
            .append(",\"same_request\":").append(s.sameRequest)
            .append(",\"id\":").append(s.id?.let(JSONObject::quote) ?: "null")
        if (s.intrinsics != null) sb.append(",\"intrinsics\":").append(s.intrinsics.toString())
        return sb.append("}\n").toString()
    }

    /**
     * `run.json`: a hosted recording's ([hosted], [FilmFiles.runJson]) and
     * what a capture adds: the stills written, the frame lines of
     * `engine.jsonl` (absent without a log), `boot_minus_mono_ns_end`, and
     * the [notes] gathered since the open.
     */
    fun runJson(hosted: String, stills: Int, engineFrames: Int?, bootMinusMonoNsEnd: Long?, notes: List<String>): String {
        val o = JSONObject(hosted).put("stills", stills)
        if (engineFrames != null) o.put("engine_frames", engineFrames)
        o.put("boot_minus_mono_ns_end", bootMinusMonoNsEnd ?: JSONObject.NULL)
        if (notes.isNotEmpty()) o.put("notes", JSONArray(notes))
        return o.toString(2)
    }

    /**
     * `elapsedRealtimeNanos − System.nanoTime()`: [reads] reads of [boot],
     * each bracketed between two of [mono], and the tightest kept, so a
     * preemption between the reads is not taken for a sleep.
     */
    fun bootMinusMono(boot: () -> Long, mono: () -> Long, reads: Int = 3): Long {
        var best = Long.MAX_VALUE
        var value = 0L
        repeat(reads) {
            val m0 = mono()
            val b = boot()
            val m1 = mono()
            if (m1 - m0 < best) {
                best = m1 - m0
                value = b - (m0 + (m1 - m0) / 2)
            }
        }
        return value
    }

    /** 5.0 → `5`, 2.5 → `2.5`: a JSON number as a person writes it. */
    private fun number(d: Double): String = if (d == Math.rint(d) && Math.abs(d) < 1e15) d.toLong().toString() else d.toString()

    /** The app's calibration files in [files], copied byte for byte into [capture]'s `calibration/`; the names copied. */
    fun snapshot(files: File, capture: File): List<String> {
        val present = CALIBRATION_FILES.filter { File(files, it).isFile }
        if (present.isEmpty()) return present
        val dir = File(capture, CALIBRATION).apply { mkdirs() }
        return present.filter { copy(File(files, it), dir, it) }
    }

    /**
     * At the close: the calibration files whose contents differ from the
     * open's snapshot (or that appeared since), copied into
     * `calibration/close/`; the names copied.
     */
    fun changedAtClose(files: File, capture: File): List<String> {
        val snap = File(capture, CALIBRATION)
        val changed = CALIBRATION_FILES.filter { name ->
            val now = File(files, name)
            val then = File(snap, name)
            now.isFile && (!then.isFile || !now.readBytes().contentEquals(then.readBytes()))
        }
        if (changed.isEmpty()) return changed
        val dir = File(snap, CLOSE).apply { mkdirs() }
        return changed.filter { copy(File(files, it), dir, it) }
    }

    /** [from] into [dir]/[name] through its temporary name; false when it went while being read. */
    private fun copy(from: File, dir: File, name: String): Boolean {
        val bytes = try {
            from.readBytes()
        } catch (e: IOException) {
            return false
        }
        val part = File(dir, FilmFiles.partName(name))
        part.writeBytes(bytes)
        FilmFiles.publish(part, name)
        return true
    }

    /**
     * The `frame` lines of an engine log (complete lines only); null without
     * the file. Read as a stream: an hour's log is tens of MB.
     */
    fun engineFrames(log: File): Int? {
        if (!log.isFile) return null
        // a string argument is escaped (\"k\"), so only a line's own key matches
        fun frame(line: String) = line.contains("\"k\":\"frame\"")
        var count = 0
        var last = false
        log.bufferedReader(Charsets.UTF_8).useLines { lines ->
            for (line in lines) {
                last = frame(line)
                if (last) count++
            }
        }
        // the writer may have died while writing the last line: one without its \n is not a line
        val complete = java.io.RandomAccessFile(log, "r").use { f -> f.length() == 0L || f.run { seek(length() - 1); read() } == '\n'.code }
        if (!complete && last) count--
        return count
    }

    /** Where the captures beside a scan session's folder are: `<files>/sessions/<id>` → `<files>/captures`. */
    fun rootFor(session: File): File? = session.parentFile?.parentFile?.let { File(it, DIR) }

    /** The captures made beside the scan session in [session]'s folder ([forSession]). */
    fun of(session: File): List<File> = rootFor(session)?.let { forSession(it, session.name) } ?: emptyList()

    /**
     * The captures under [root] made beside scan session [sessionId]: those
     * whose `capture.json` names it, and a folder of the session's own name
     * that never got its `capture.json` (an open that did not finish).
     */
    fun forSession(root: File, sessionId: String): List<File> =
        (root.listFiles() ?: emptyArray()).filter { dir ->
            if (!dir.isDirectory) return@filter false
            val json = File(dir, CAPTURE_JSON)
            if (!json.isFile) return@filter dir.name == sessionId
            try {
                JSONObject(json.readText(Charsets.UTF_8)).optJSONObject("record")?.optString("session_id") == sessionId
            } catch (e: JSONException) {
                false
            } catch (e: IOException) {
                false
            }
        }.sortedBy { it.name }
}
