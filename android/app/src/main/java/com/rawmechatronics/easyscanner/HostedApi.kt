package com.rawmechatronics.easyscanner

import org.json.JSONArray
import org.json.JSONException
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.io.OutputStream
import java.security.MessageDigest
import java.util.Locale
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock

/*
 * The phone as a host's camera: the `easyscanner.hosted` protocol, version 1
 * (`docs/HOSTED.md`). The host is the master here: it locks the camera, asks
 * for one still at a time, films the stretches it chooses and pulls every
 * file.
 *
 *   GET  /status                 who answers and whether it can shoot
 *   GET  /capabilities           the open camera and what it can do
 *   POST /lock /profile /unlock  freeze, patch, release focus and exposure
 *   POST /shots                  {id, meta, wait}: take one still
 *   GET  /shots/{id}.jpg?wait_ms the JPEG, with its SHA-256 in X-Sha256
 *   GET  /shots/{id}             the shot's record
 *   DELETE /shots/{id}           free the phone's copy
 *   GET  /shots[?state=]         what the phone still holds
 *   GET  /preview                the preview, MJPEG
 *   GET  /tilt                   how the phone lies
 *   GET  /healthz                "ok"
 *   POST /record/open /start /stop /close, GET /record/{id}[/files/{name}],
 *   DELETE /record/{id}/files/{name}
 *                                a recording of film, IMU and clock exchanges
 *                                ([HostedRecorder]; `capabilities.record`)
 *   POST /stream/open /close     the live stream to the host (`docs/STREAM.md`;
 *                                [HostedStreamer]; `capabilities.stream`)
 *
 * Errors are `{"error": "..."}`. No Android classes: the camera is behind
 * [HostedCamera], and the whole of this runs in JVM tests.
 */

/** A profile the camera is locked on: what every still is shot with. */
data class HostedProfile(
    val exposureNs: Long,
    val iso: Int,
    val focusDiopters: Float,
    /** `manual`: the gains in [wbGains] are set by hand; `auto_locked`: frozen where the metering left it. */
    val wbMode: String,
    val torch: Boolean,
    /** The white balance gains (R, G even, G odd, B) of a `manual` profile. */
    val wbGains: List<Float> = emptyList(),
    /** The lens does not move: [focusDiopters] is 0 and says nothing, and no still is held against it. */
    val focusFixed: Boolean = false,
    /** `manual`: set by hand; `auto_locked`: [exposureNs] and [iso] are what auto exposure came to when it was frozen, on a camera that takes neither. */
    val exposureMode: String = "manual",
) {
    val exposureFrozen: Boolean get() = exposureMode != "manual"
    /** Something of it is only frozen where the metering left it: it does not outlive the camera's session, and is metered anew in the next. */
    val frozen: Boolean get() = exposureFrozen || wbMode != "manual"

    /** The same for the same settings: the host keeps it with each capture to tell profiles apart. */
    val fingerprint: String
        get() {
            val gains = wbGains.joinToString(",") { String.format(Locale.ROOT, "%.4f", it) }
            val text = String.format(Locale.ROOT, "%d/%d/%.3f/%s/%s/%s", exposureNs, iso, focusDiopters, wbMode, torch, gains) + if (exposureFrozen) "/$exposureMode" else ""
            return MessageDigest.getInstance("SHA-256").digest(text.toByteArray()).take(6).joinToString("") { "%02x".format(it) }
        }

    fun toJson(): JSONObject = JSONObject()
        .put("exposure_ns", exposureNs).put("iso", iso).put("exposure_mode", exposureMode).put("focus_diopters", focusDiopters.toDouble())
        .put("focus_fixed", focusFixed)
        .put("wb_mode", wbMode).put("wb_gains", if (wbGains.isEmpty()) JSONObject.NULL else JSONArray(wbGains.map { it.toDouble() }))
        .put("torch", torch)

    companion object {
        /**
         * How far the sensor may be off the profile and still be on it: a
         * camera rounds an exposure and a sensitivity to its own steps and
         * reports where its lens really stands.
         */
        const val EXPOSURE_TOLERANCE = 0.03
        const val ISO_TOLERANCE = 0.03
        const val FOCUS_TOLERANCE = 0.05
        const val FOCUS_SLACK_DIOPTERS = 0.1

        /** [actual] is [want] within [relative] of it, or within [slack]; an [actual] the camera did not report passes. */
        fun near(want: Double, actual: Double?, relative: Double, slack: Double): Boolean =
            actual == null || Math.abs(actual - want) <= Math.max(Math.abs(want) * relative, slack)
    }
}

/**
 * What of a camera a lock sets by hand, as its capabilities say. Only the
 * exposure has to be settable. A lens whose closest focus is 0 diopters does
 * not move: it is locked by construction — nothing to focus, nothing to hold —
 * and its profile says so (`focus_fixed`, with `focus_diopters` 0).
 */
class HostedControls(
    val cameraId: String,
    /** The exposure time and the sensitivity can be set (`manual_sensor`). */
    val manualSensor: Boolean,
    /** The closest focus, diopters (`focus_min_diopters`): 0 for a lens that does not move. */
    val focusMinDiopters: Float,
    val isoRange: IntRange? = null,
    val exposureRangeNs: LongRange? = null,
    /** The lens does not move. A camera that gives no closest focus may focus by itself all the same: then this is false. */
    val focusFixed: Boolean = focusMinDiopters <= 0f,
    /**
     * The camera promises no exposure by hand and may take one all the same (`exposure_by_trial`): the first lock makes a
     * [trial] of it and looks at the pictures. Where it does not take it, what auto exposure comes to is frozen.
     */
    val byTrial: Boolean = false,
) {
    /** Why this camera cannot be locked on a profile; null when it can, or may. */
    fun refusal(): String? = when {
        !manualSensor && !byTrial -> "camera $cameraId has no manual exposure control"
        // it focuses by itself and takes no distance by hand: nothing would hold its lens between stills
        !focusFixed && focusMinDiopters <= 0f -> "camera $cameraId has autofocus but no manual focus control"
        else -> null
    }

    /** A preview picture: the means of its Y, U and V, 0 to 255, and the share of it that is burnt out. */
    data class Look(val y: Double, val u: Double, val v: Double, val burnt: Double)

    /** What a camera on trial has shown to take by hand: the exposure with the sensitivity, and the white balance. */
    data class ByHand(val exposure: Boolean, val gains: Boolean) {
        /** As it is kept, for as long as the system on the phone is [build]. */
        fun kept(build: String) = "$build|$exposure|$gains"

        companion object {
            fun of(kept: String?, build: String): ByHand? =
                kept?.split('|')?.takeIf { it.size == 3 && it[0] == build }?.let { ByHand(it[1] == "true", it[2] == "true") }
        }
    }

    /** What a camera on trial is asked for ([trial]): two pictures that must come out darker than the first. */
    class Trial(val bright: HostedProfile, val lessIso: HostedProfile, val lessTime: HostedProfile)

    /**
     * What it metered, [p], by hand; then a quarter of that sensitivity; then a quarter of that exposure. Where the sensitivity is too low
     * for a quarter of it, it is raised and the exposure shortened for it. What the camera
     * reports is not enough: one was met (Galaxy M31) that repeats the sensitivity it is asked for and leaves it where it was.
     */
    fun trial(p: HostedProfile): Trial {
        val iso = isoRange!!
        val time = exposureRangeNs!!
        val high = clampIso(maxOf(p.iso, iso.first * 4))
        val e = clampExposure(maxOf(p.exposureNs * p.iso / high, time.first * 4))
        return Trial(p.copy(exposureNs = e, iso = high), p.copy(exposureNs = e, iso = high / 4), p.copy(exposureNs = e / 4, iso = high))
    }

    /** Where [frame] is not on [p]'s exposure and sensitivity. A camera on trial has to report both: what it does not say it does not do. */
    fun exposureIssues(p: HostedProfile, frame: HostedFrame): List<String> = listOfNotNull(
        "exposure".takeIf { byTrial && frame.exposureNs == null || !HostedProfile.near(p.exposureNs.toDouble(), frame.exposureNs?.toDouble(), HostedProfile.EXPOSURE_TOLERANCE, 0.0) },
        "iso".takeIf { byTrial && frame.iso == null || !HostedProfile.near(p.iso.toDouble(), frame.iso?.toDouble(), HostedProfile.ISO_TOLERANCE, 1.0) },
    )

    /**
     * Where the lens stands: as the camera reports it; a lens that does not move stands at 0, whatever is reported. Beyond infinity,
     * where a Galaxy A12 says it is when it finds nothing to focus on (-1.12), no lens can be asked to stand.
     */
    fun focus(reported: Float?): Float? = if (focusFixed) 0f else reported?.coerceAtLeast(0f)

    fun clampIso(v: Int): Int = isoRange?.let { v.coerceIn(it.first, it.last) } ?: v
    fun clampExposure(v: Long): Long = exposureRangeNs?.let { v.coerceIn(it.first, it.last) } ?: v

    /**
     * The profile a lock freezes: what the metering came to. The [hint] may
     * fix the sensitivity or the exposure time beforehand; the other follows
     * so that the picture is as bright.
     */
    fun metered(
        exposureNs: Long, iso: Int, focusReported: Float?, hint: JSONObject,
        wbMode: String, torch: Boolean, wbGains: List<Float> = emptyList(),
    ): HostedProfile {
        checkHint(hint)
        val at = focus(focusReported) ?: throw HostedCameraException("the camera reports no focus distance")
        var e = exposureNs
        var i = iso
        if (hint.has("iso")) {
            val want = clampIso(hint.optInt("iso", i))
            e = clampExposure(e * i / want)
            i = want
        } else if (hint.has("exposure_ns")) {
            val want = clampExposure(hint.optLong("exposure_ns", e))
            i = clampIso((e * i / want).toInt())
            e = want
        }
        return HostedProfile(e, i, at, wbMode, torch, wbGains, focusFixed)
    }

    /**
     * The profile [patch] makes of [base] (`exposure_ns`, `iso`,
     * `focus_diopters`, `torch`), within what the camera can do. Without a
     * profile to start from the patch has to carry all of it — for a lens that
     * does not move that is the exposure and the sensitivity, and a focus sent
     * all the same is taken for what it is: nothing to set.
     */
    fun patched(base: HostedProfile?, patch: JSONObject): HostedProfile {
        checkPatch(patch)
        if (base?.exposureFrozen == true && (patch.has("exposure_ns") || patch.has("iso"))) throw HostedCameraException(FROZEN.format(cameraId))
        val whole = patch.has("exposure_ns") && patch.has("iso") && (focusFixed || patch.has("focus_diopters"))
        val from = base
            ?: if (whole) HostedProfile(0, 0, 0f, "auto_locked", false)
            else throw HostedRequestException("no profile yet: send exposure_ns" + (if (focusFixed) " and iso" else ", iso and focus_diopters") + ", or POST /lock")
        return from.copy(
            exposureNs = clampExposure(patch.optLong("exposure_ns", from.exposureNs)),
            iso = clampIso(patch.optInt("iso", from.iso)),
            focusDiopters = if (focusFixed) 0f else patch.optDouble("focus_diopters", from.focusDiopters.toDouble()).toFloat().coerceIn(0f, focusMinDiopters),
            torch = patch.optBoolean("torch", from.torch),
            focusFixed = focusFixed,
        )
    }

    companion object {
        val PROFILE_KEYS = setOf("exposure_ns", "iso", "focus_diopters", "torch")
        /** Why a camera whose exposure is only frozen takes none; `%s`: its id. */
        const val FROZEN = "camera %s takes no exposure_ns and no iso: it holds what it metered; POST /lock without them, in the light it is to film in"

        /**
         * What the pictures of a [Trial] say a camera takes by hand: [bright], [lessIso], [lessTime], one with more red and blue, and
         * the first [again]. Null where they cannot tell: one is missing, it is too dark, much is burnt out, or the light changed meanwhile.
         * A quarter of the light is about half as bright in a picture; a camera that does nothing stays within a few hundredths. More
         * red and blue lift U and V by some 0.08 of the brightness.
         */
        fun byHand(bright: Look?, lessIso: Look?, lessTime: Look?, redder: Look?, again: Look?): ByHand? {
            if (bright == null || lessIso == null || lessTime == null || again == null) return null
            if (bright.y < TOO_DARK || bright.burnt > 0.1 || Math.abs(again.y / bright.y - 1) > 0.1) return null
            return ByHand(
                exposure = lessIso.y < 0.8 * bright.y && lessTime.y < 0.8 * bright.y,
                gains = redder != null && redder.u + redder.v - bright.u - bright.v > 0.025 * bright.y,
            )
        }

        const val TOO_DARK = 24.0

        /** A lock's body: `iso` or `exposure_ns`, not both, a positive number; else a [HostedRequestException]. */
        fun checkHint(hint: JSONObject) {
            if (hint.has("iso") && hint.has("exposure_ns")) throw HostedRequestException("give iso or exposure_ns, not both")
            for (key in listOf("iso", "exposure_ns")) {
                if (hint.has(key) && !positive(hint.opt(key))) throw HostedRequestException("$key must be a positive number")
            }
        }

        /** A profile patch: only [PROFILE_KEYS], each of its kind; else a [HostedRequestException]. */
        fun checkPatch(patch: JSONObject) {
            val unknown = patch.keys().asSequence().filter { it !in PROFILE_KEYS }.toList()
            if (unknown.isNotEmpty()) throw HostedRequestException("unknown profile keys: $unknown")
            for (key in listOf("iso", "exposure_ns")) {
                if (patch.has(key) && !positive(patch.opt(key))) throw HostedRequestException("$key must be a positive number")
            }
            if (patch.has("focus_diopters") && (patch.opt("focus_diopters") as? Number)?.toDouble()?.isFinite() != true) {
                throw HostedRequestException("focus_diopters must be a number")
            }
            if (patch.has("torch") && patch.opt("torch") !is Boolean) throw HostedRequestException("torch must be true or false")
        }

        private fun positive(v: Any?) = v is Number && v.toDouble().isFinite() && v.toLong() > 0
    }
}

/**
 * One back camera of the phone, as the mode's screen and `/capabilities`
 * name it: which lens it is, in words, by its angle of view.
 */
data class HostedLens(
    val id: String,
    /** The focal length as it would be on a 35 mm frame; null when the camera does not say enough to tell. */
    val equivalentFocalMm: Double?,
    val stillSize: Pair<Int, Int>?,
    val focusFixed: Boolean,
    val manualSensor: Boolean,
    /** Several lenses behind one camera, which the phone switches between: it opens on its main one. */
    val logical: Boolean = false,
    /** [HostedControls.byTrial]. */
    val byTrial: Boolean = false,
) {
    /** `main`, `ultra_wide` or `tele`; `unknown` for a camera that does not say. */
    val kind: String
        get() = when {
            logical -> "main"
            equivalentFocalMm == null -> "unknown"
            equivalentFocalMm < ULTRA_WIDE_BELOW_MM -> "ultra_wide"
            equivalentFocalMm > TELE_ABOVE_MM -> "tele"
            else -> "main"
        }

    companion object {
        /** A phone's main camera is 22–28 mm; its ultra-wide 12–18 mm; its tele 48 mm and up. */
        const val ULTRA_WIDE_BELOW_MM = 20.0
        const val TELE_ABOVE_MM = 40.0
        /** The diagonal of the 35 mm frame, mm. */
        private const val FULL_FRAME_DIAGONAL_MM = 43.2666

        fun equivalentFocalMm(focalMm: Float?, sensorWidthMm: Float?, sensorHeightMm: Float?): Double? {
            if (focalMm == null || sensorWidthMm == null || sensorHeightMm == null) return null
            val diagonal = Math.hypot(sensorWidthMm.toDouble(), sensorHeightMm.toDouble())
            if (focalMm <= 0f || diagonal <= 0.0) return null
            return focalMm * FULL_FRAME_DIAGONAL_MM / diagonal
        }

        /**
         * The camera the mode uses when none was chosen: the main rear camera.
         * One that cannot be locked is of no use to a host, so a main
         * camera without manual exposure gives way to one that has it, and
         * one that cannot be tried to one that can.
         */
        fun default(lenses: List<HostedLens>): HostedLens? =
            lenses.firstOrNull { it.kind == "main" && it.manualSensor }
                ?: lenses.firstOrNull { it.manualSensor }
                ?: lenses.firstOrNull { it.kind == "main" && it.byTrial }
                ?: lenses.firstOrNull { it.byTrial }
                ?: lenses.firstOrNull { it.kind == "main" }
                ?: lenses.firstOrNull()

        /** The chosen camera while the phone still has it, else the default. */
        fun choose(saved: String?, lenses: List<HostedLens>): HostedLens? = lenses.firstOrNull { it.id == saved } ?: default(lenses)
    }
}

/** What the camera says of itself, for `/status`. */
data class HostedCameraState(
    /** `ready` when stills can be taken; else `opening`, `closed` or `error`. */
    val state: String,
    /** `locked` on a profile, or `metering` (auto exposure and focus). */
    val mode: String,
    /** Locked, and the lens and the exposure are where the profile says. */
    val settled: Boolean,
    val settleIssues: List<String> = emptyList(),
    val lastError: String? = null,
    val cameraId: String = "",
    val stillSize: Pair<Int, Int>? = null,
    val profile: HostedProfile? = null,
    /** A lock, a profile change or an unlock in progress. */
    val controlOp: String? = null,
)

/** What the sensor reported for one frame. */
data class HostedFrame(
    val sensorTimestampNs: Long,
    val exposureNs: Long?,
    val iso: Int?,
    val focusDiopters: Float?,
    val physicalCameraId: String? = null,
) {
    fun toJson(): JSONObject = JSONObject()
        .put("sensor_timestamp_ns", sensorTimestampNs)
        .put("exposure_ns", exposureNs ?: JSONObject.NULL)
        .put("iso", iso ?: JSONObject.NULL)
        .put("focus_diopters", focusDiopters?.toDouble() ?: JSONObject.NULL)
        .put("physical_camera_id", physicalCameraId ?: JSONObject.NULL)
}

/** A camera operation that did not work; [message] goes to the host as it is, with a `503`. */
class HostedCameraException(message: String) : Exception(message)

/** A request the node cannot take as it is; [message] goes to the host as it is, with a `400`. */
class HostedRequestException(message: String) : Exception(message)

/**
 * The app's own calibration of a camera (`docs/HOSTED.md`, "intrinsics"):
 * `live_intrinsics.json` as the calibration screen wrote it.
 */
object HostedCalibration {
    /** The keys of the block; the file holds these and nothing else. */
    val KEYS = listOf("fx", "fy", "cx", "cy", "width", "height", "dist", "rms_px", "focus_diopters", "calibrated", "camera_id")

    /** Keys that are absent, not null, when unknown. */
    private val OPTIONAL = setOf("rms_px", "focus_diopters")

    /** The values hold within this many diopters of the focus they were solved at. */
    const val FOCUS_TOLERANCE_DIOPTERS = 0.1

    /** The block of the file's [text] for camera [cameraId]: null when it is not JSON or is another camera's. */
    fun block(text: String, cameraId: String): JSONObject? {
        val k = try {
            JSONObject(text)
        } catch (e: JSONException) {
            return null
        }
        // a file from before the id was kept is this camera's: there was no other then
        if (k.optString("camera_id", cameraId) != cameraId) return null
        val o = JSONObject()
        // what the core could not solve is written as null; the block leaves it out
        for (key in KEYS) if (k.has(key) && !(k.isNull(key) && key in OPTIONAL)) o.put(key, k.get(key))
        return o.put("camera_id", cameraId)
    }

    /** [k] when it holds at [focusDiopters]: both known and within [FOCUS_TOLERANCE_DIOPTERS]; else null. */
    fun at(k: JSONObject?, focusDiopters: Double?): JSONObject? {
        if (k == null || focusDiopters == null) return null
        val solved = k.optDouble("focus_diopters", Double.NaN)
        if (solved.isNaN() || Math.abs(solved - focusDiopters) > FOCUS_TOLERANCE_DIOPTERS) return null
        return k
    }
}

/**
 * `GET /tilt` (`docs/HOSTED.md`, "Tilt"): the latest rotation vector and
 * accelerometer readings, each with its `SensorEvent.timestamp`
 * (`CLOCK_BOOTTIME`) and when it arrived on the same clock.
 */
object HostedTilt {
    class Reading(val values: FloatArray, val tNs: Long, val arrivedNs: Long)

    fun json(rotation: Reading?, accel: Reading?, nowNs: Long): JSONObject {
        fun d(v: Float): Any = if (v.isFinite()) v.toString().toDouble() else JSONObject.NULL
        val rv = rotation?.takeIf { it.values.size >= 3 }?.let { r ->
            val (x, y, z) = Triple(r.values[0], r.values[1], r.values[2])
            // phones that give three values leave the scalar part to be worked out
            val w = if (r.values.size >= 4) r.values[3] else Math.sqrt((1f - x * x - y * y - z * z).coerceAtLeast(0f).toDouble()).toFloat()
            // Android's -1: no estimate
            val accuracy = r.values.getOrNull(4)?.takeIf { it.isFinite() && it >= 0f }
            JSONObject()
                .put("q_wxyz", JSONArray(listOf(d(w), d(x), d(y), d(z))))
                .put("heading_accuracy_rad", accuracy?.let { d(it) } ?: JSONObject.NULL)
                .put("t_ns", r.tNs).put("age_ms", (nowNs - r.arrivedNs) / 1_000_000L)
        }
        val g = accel?.takeIf { it.values.size >= 3 }?.let { a ->
            JSONObject()
                .put("xyz", JSONArray(listOf(d(a.values[0]), d(a.values[1]), d(a.values[2]))))
                .put("source", "accelerometer")
                .put("t_ns", a.tNs).put("age_ms", (nowNs - a.arrivedNs) / 1_000_000L)
        }
        return JSONObject().put("rotation", rv ?: JSONObject.NULL).put("gravity", g ?: JSONObject.NULL)
    }
}

/** The camera behind the node: Camera2 in the app, a fake in the tests. */
interface HostedCamera {
    fun state(): HostedCameraState

    /** The camera's part of `GET /capabilities`: at least `camera_id` and `sensor_orientation`. */
    fun capabilities(): JSONObject

    /**
     * Meters focus, exposure and white balance once and freezes them as the
     * profile; [hint] may fix `iso` or `exposure_ns` beforehand. Blocks until
     * settled; throws when it does not.
     */
    fun lock(hint: JSONObject): HostedProfile

    /** Patches the profile (`exposure_ns`, `iso`, `focus_diopters`, `torch`); `{}` locks on the saved one again. Blocks until applied. */
    fun profile(patch: JSONObject): HostedProfile

    /** Back to auto; the saved profile stays. */
    fun unlock()

    /**
     * Takes one still on the locked profile. [onExposed] hears the frame as
     * the sensor reported it, as soon as the exposure is over; then exactly
     * one of [onJpeg] and [onFailed]. Stills asked for while one is in
     * progress are taken one after the other, in order.
     */
    fun shoot(onExposed: (HostedFrame) -> Unit, onJpeg: (jpeg: ByteArray, width: Int, height: Int) -> Unit, onFailed: (String) -> Unit)

    /** The newest preview frame as a JPEG, with a number that grows with every frame; null before the first. */
    fun preview(): Pair<Long, ByteArray>?

    /** `GET /tilt` ([HostedTilt]). */
    fun tilt(): JSONObject

    /** The app's own calibration of this camera ([HostedCalibration.block]); null when it holds none. */
    fun calibration(): JSONObject? = null

    /** Battery, charging, temperature, thermal status and free storage for `/status`; what the phone does not give is left out. */
    fun device(): JSONObject = JSONObject()

    /** The video side, for a recording ([HostedRecorder]); null on a camera that cannot record. */
    fun video(): HostedVideo? = null

    /** Why a camera with a video side cannot record on this phone; null when it can, or has none. */
    fun videoRefusal(): String? = null

    /** The phone's inertial sensors, for a recording's `imu_NNNN.bin` files; null where there are none. */
    fun imu(): HostedImu? = null

    /** The stream side, for a live stream ([HostedStreamer]); null on a camera that cannot stream. */
    fun stream(): HostedStreamVideo? = null

    /** Why this camera cannot stream; null when it can. */
    fun streamRefusal(): String? = null

    /**
     * [shoot], told how the JPEG was paired with its capture result (`timestamp`
     * or `order`; null where the camera does not say). A camera that knows
     * overrides it; the default does not say.
     */
    fun shootPaired(onExposed: (HostedFrame) -> Unit, onJpeg: (jpeg: ByteArray, width: Int, height: Int, paired: String?) -> Unit, onFailed: (String) -> Unit) =
        shoot(onExposed, { jpeg, w, h -> onJpeg(jpeg, w, h, null) }, onFailed)
}

/**
 * The phone's side of the protocol over a [HostedCamera]. [handle] takes
 * a request and answers it; plug it into [HostedHttpServer]. Stills are kept as
 * files in [store] until the host deletes them, and all of them when the
 * node is [close]d. [appVersion] is `/status`'s `app_version`.
 */
class HostedApi(
    private val camera: HostedCamera,
    private val store: File,
    private val appVersion: String,
    private val nowMs: () -> Long = System::currentTimeMillis,
    /** How long a shot waits for a camera that is still moving to its profile before it is refused. */
    private val settleWaitMs: Long = 3000L,
    /** A preview stream with no new frame for this long ends: its viewer asks again if it is still there. */
    private val previewStallMs: Long = 5000L,
    /** Where recordings are kept; null: the node does not record. */
    recordings: File? = null,
    /** The clock reference a recording or a stream makes its exchanges with, at its URL. */
    clockClient: (String) -> ClockClient = { ClockClient(it) },
    /** No request for this long closes an open recording. */
    recordIdleMs: Long = HostedRecorder.IDLE_MS,
    clockPeriodMs: Long = ClockLogger.PERIOD_MS,
    /** The port a host connects to for a stream: Settings' *Stream port*. */
    streamPort: Int = DEFAULT_STREAM_PORT,
    /** A socket listening on a port for a stream's host, on the address the node listens on. */
    streamSocket: (Int) -> java.net.ServerSocket = { java.net.ServerSocket(it) },
    streamTiming: StreamTiming = StreamTiming(),
    /** A scan of the app's own is open: no stream is opened beside it. */
    private val appScanOpen: () -> Boolean = { false },
    /** The app's files directory: where `live_intrinsics.json`, `laser_plane.json` and `imu_calib.json` are kept; null: the node serves no calibration files. */
    private val calibrationDir: File? = null,
    /** `/status`'s `device` additions: what the phone is. */
    private val deviceInfo: () -> JSONObject = { buildInfo() },
) {
    private class Shot(val id: String, val meta: Any?, val createdMs: Long, val profile: HostedProfile) {
        @Volatile var state = QUEUED
        var error: String? = null
        var frame: HostedFrame? = null
        var exposedMs: Long? = null
        var storedMs: Long? = null
        var file: File? = null
        var sha256: String? = null
        var size = 0L
        var width = 0
        var height = 0
        /** How the JPEG was paired with its capture result: `timestamp`, `order`, or null when not known. */
        var paired: String? = null
        /** The app's calibration where it holds at the still's focus. */
        var intrinsics: JSONObject? = null
    }

    private val lock = ReentrantLock()
    private val changed = lock.newCondition()
    /**
     * A recording's open and a stream's open, each with its check that the
     * other is not open, one at a time: both take the camera's one encoder.
     */
    private val videoOpen = ReentrantLock()
    /** Writes and hashes the stills: not on the camera's thread, and not under [lock]. */
    private val writer = java.util.concurrent.Executors.newSingleThreadExecutor { r -> Thread(r, "node-store").apply { isDaemon = true } }
    private val shots = LinkedHashMap<String, Shot>()
    private var generated = 0
    @Volatile private var closed = false

    /** The recordings, where the camera can record and the node keeps them. */
    private val recorder = recordings?.takeIf { camera.video() != null }?.let { HostedRecorder(it, camera, clockClient, nowMs, recordIdleMs, clockPeriodMs) }
    /** The live streams. */
    private val streamer = HostedStreamer(camera, appVersion, streamPort, streamSocket, streamTiming, clockClient = clockClient, clockPeriodMs = clockPeriodMs)
    /** What the hosted screen shows of the stream that is open. */
    val streamScreen: StreamScreen get() = streamer.screen
    /** Looks now and then for a recording whose host has gone quiet. */
    private val watchdog = recorder?.let { r ->
        java.util.concurrent.Executors.newSingleThreadScheduledExecutor { t -> Thread(t, "node-record-watchdog").apply { isDaemon = true } }.also {
            val every = (recordIdleMs / 4).coerceIn(10L, 1000L)
            it.scheduleWithFixedDelay({
                try {
                    r.tick()
                } catch (_: Exception) {
                    // the next look tries again
                }
            }, every, every, java.util.concurrent.TimeUnit.MILLISECONDS)
        }
    }

    init {
        store.mkdirs()
        // what a run before this one left behind is nobody's any more
        store.listFiles()?.forEach { it.delete() }
    }

    /**
     * The phone's Wi-Fi address is [next] now ([HostedStreamer.addressChanged]):
     * the stream that is open ends only when it listens on another. May wait
     * for the stream to close: not on the main thread.
     */
    fun addressChanged(next: String) = streamer.addressChanged(next)

    /** Frees every still and ends every wait; a recording that is open is closed, and its files stay. */
    fun close() {
        closed = true
        try {
            streamer.shutdown()
        } catch (_: Exception) {
        }
        watchdog?.shutdownNow()
        try {
            recorder?.shutdown()
        } catch (_: Exception) {
        }
        writer.shutdown()
        lock.withLock {
            for (s in shots.values) s.file?.delete()
            shots.clear()
            changed.signalAll()
        }
        store.listFiles()?.forEach { it.delete() }
    }

    fun handle(request: HostedRequest): HostedResponse {
        val path = request.path.trimEnd('/').ifEmpty { "/" }
        // a host asks about its recording and its stills; its monitor polls /status whether a recording runs or not
        if (path.startsWith("/record") || path.startsWith("/shots")) recorder?.touch()
        val get = request.method == "GET"
        val post = request.method == "POST"
        val camOps = path == "/lock" || path == "/profile" || path == "/unlock"
        return try {
            when {
                path == "/status" && get -> json(200, status())
                path == "/capabilities" && get -> json(200, capabilities())
                path == "/healthz" && get -> HostedResponse.Bytes(200, "text/plain", "ok".toByteArray())
                // the film is on the profile: it is not changed under it
                camOps && post && recorder?.filming == true -> error(409, "filming: the profile cannot change until POST /record/stop")
                camOps && post && streamer.isOpen -> error(409, "a stream is open: the profile cannot change until POST /stream/close")
                path == "/lock" && post -> {
                    // a hint the lock could not take is refused before the camera meters: it is left as it was
                    val hint = body(request).also { HostedControls.checkHint(it) }
                    control { camera.lock(hint) }
                }
                path == "/profile" && post -> {
                    val patch = body(request).also { HostedControls.checkPatch(it) }
                    control { camera.profile(patch) }
                }
                path == "/unlock" && post -> {
                    camera.unlock()
                    val c = camera.state()
                    json(200, JSONObject().put("mode", c.mode).put("settled", c.settled)
                        .put("profile", c.profile?.toJson() ?: JSONObject.NULL)
                        .put("profile_fingerprint", c.profile?.fingerprint ?: JSONObject.NULL))
                }
                path == "/shots" && post -> shoot(body(request))
                path == "/shots" && get -> json(200, list(request.query["state"]))
                path.startsWith("/shots/") -> shot(request.method, path.substring("/shots/".length), request.query)
                path == "/calibration" && get -> json(200, calibrationList())
                path.startsWith("/calibration/") && get -> calibrationFile(path.substring("/calibration/".length))
                path == "/calibration" || path.startsWith("/calibration/") -> error(405, "${request.method} is not for $path")
                path == "/preview" && get -> HostedResponse.Stream("multipart/x-mixed-replace; boundary=$BOUNDARY", ::preview)
                path == "/tilt" && get -> json(200, camera.tilt())
                path.startsWith("/record") -> record(request.method, path, request)
                path == "/stream/open" && post -> videoOpen.withLock { json(200, streamer.open(body(request), streamBusy())) }
                path == "/stream/close" && post -> json(200, streamer.close(body(request)))
                path in ROUTES -> error(405, "${request.method} is not for $path")
                else -> error(404, "no route $path")
            }
        } catch (e: HostedRequestException) {
            error(400, e.message ?: "bad request")
        } catch (e: RecordException) {
            error(e.status, e.message ?: "recording failure")
        } catch (e: StreamException) {
            error(e.status, e.message ?: "stream failure")
        } catch (e: HostedCameraException) {
            // the camera could not do it: not this request's fault, and the same request later may work
            error(503, e.message ?: "camera failure")
        }
    }

    private fun body(request: HostedRequest): JSONObject {
        if (request.body.isEmpty()) return JSONObject()
        return try {
            JSONObject(request.text())
        } catch (e: JSONException) {
            throw HostedRequestException("the body is not a JSON object")
        }
    }

    private fun json(status: Int, o: JSONObject) = HostedResponse.json(status, o.toString())
    private fun json(status: Int, a: JSONArray) = HostedResponse.json(status, a.toString())
    private fun error(status: Int, message: String) = HostedResponse.json(status, HostedHttpServer.errorJson(message))

    // ── recording ───────────────────────────────────────────────────────────

    private fun record(method: String, path: String, request: HostedRequest): HostedResponse {
        val r = recorder ?: return camera.videoRefusal()?.let { error(503, it) } ?: error(404, "this phone does not record")
        val post = method == "POST"
        if (path == "/record/open" && post) {
            return videoOpen.withLock {
                if (streamer.isOpen) error(409, "a stream is open: a recording waits for POST /stream/close")
                else json(200, r.open(body(request)))
            }
        }
        return when (path) {
            "/record/open" -> if (post) json(200, r.open(body(request))) else error(405, "$method is not for $path")
            "/record/start" -> if (post) json(200, r.start(body(request))) else error(405, "$method is not for $path")
            "/record/stop" -> if (post) json(200, r.stop(body(request))) else error(405, "$method is not for $path")
            "/record/close" -> if (post) json(200, r.close(body(request))) else error(405, "$method is not for $path")
            else -> {
                val parts = path.removePrefix("/record/").split('/')
                when {
                    parts.size == 1 && method == "GET" -> json(200, r.status(parts[0]))
                    parts.size == 3 && parts[1] == "files" && method == "GET" -> {
                        val (file, sha) = r.file(parts[0], parts[2])
                        HostedResponse.FileBody(200, if (file.name.endsWith(".mp4")) "video/mp4" else "application/octet-stream", file, mapOf("X-Sha256" to sha, "Cache-Control" to "no-store"))
                    }
                    parts.size == 3 && parts[1] == "files" && method == "DELETE" -> json(200, r.delete(parts[0], parts[2]))
                    parts.size == 1 || (parts.size == 3 && parts[1] == "files") -> error(405, "$method is not for $path")
                    else -> error(404, "no route $path")
                }
            }
        }
    }

    /** The camera's, the app's calibration of it, and what the node can do with it beyond stills. */
    private fun capabilities(): JSONObject {
        val o = camera.capabilities()
        o.put("intrinsics", camera.calibration() ?: JSONObject.NULL)
        val record = recorder?.let { r ->
            // what a recording's imu_hz can have: the kinds of sensor the phone has, and how fast they go
            val imu = camera.imu()?.takeIf { it.sensors.isNotEmpty() }?.let { i ->
                JSONObject().put("kinds", JSONArray(i.sensors.map { it.kind })).put("max_hz", i.maxHz)
            }
            JSONObject()
                .put("version", HostedRecorder.VERSION)
                .put("routes", JSONArray(HostedRecorder.ROUTES))
                .put("idle_close_s", r.idleS)
                .put("files", JSONArray(listOf("video_NNNN.mp4", "video_NNNN.json", "imu_NNNN.bin", "clock_NNNN.jsonl", "run.json")))
                .put("imu", imu ?: JSONObject.NULL)
        }
        o.put("calibration", calibrationDir?.let { JSONObject().put("routes", JSONArray(CALIBRATION_ROUTES)).put("names", JSONArray(CaptureFiles.CALIBRATION_FILES)) } ?: JSONObject.NULL)
        o.put("record", record ?: JSONObject.NULL)
        // why not, where the phone has a video side it cannot time; every /record route says the same
        o.put("record_refusal", if (record == null) camera.videoRefusal() ?: JSONObject.NULL else JSONObject.NULL)
        o.put("stream", streamer.capabilities() ?: JSONObject.NULL)
        o.put("stream_refusal", streamer.refusal() ?: JSONObject.NULL)
        return o
    }

    // ── calibration ─────────────────────────────────────────────────────────

    /** The calibration files the app holds, read-only: `[{name, size, sha256}]` for the names of [CaptureFiles.CALIBRATION_FILES] that exist. */
    private fun calibrationList(): JSONArray {
        val out = JSONArray()
        for (name in CaptureFiles.CALIBRATION_FILES) {
            val bytes = calibrationBytes(name) ?: continue
            out.put(JSONObject().put("name", name).put("size", bytes.size).put("sha256", sha256(bytes)))
        }
        return out
    }

    private fun calibrationFile(name: String): HostedResponse {
        // only the three names: nothing else is looked up on the disk
        if (name !in CaptureFiles.CALIBRATION_FILES) return error(404, "no calibration file $name")
        val bytes = calibrationBytes(name) ?: return error(404, "the phone holds no $name")
        return HostedResponse.Bytes(200, "application/json", bytes, mapOf("X-Sha256" to sha256(bytes), "Cache-Control" to "no-store"))
    }

    private fun calibrationBytes(name: String): ByteArray? {
        val f = File(calibrationDir ?: return null, name)
        return try {
            if (f.isFile) f.readBytes() else null
        } catch (e: IOException) {
            null
        }
    }

    private fun sha256(bytes: ByteArray) = MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }

    /** Why no stream can be opened beside what the node does now; null when one can. */
    private fun streamBusy(): String? = when {
        recorder?.isOpen == true -> "recording ${recorder.summary()?.optString("rec_id")} is open; close it first"
        appScanOpen() -> "a scan of the app's own is open on the phone"
        else -> null
    }

    // ── status ──────────────────────────────────────────────────────────────

    private fun status(): JSONObject {
        val c = camera.state()
        val counts = lock.withLock { shots.values.groupingBy { it.state }.eachCount() }
        val o = JSONObject()
            // what a host recognises the phone by
            .put("app", APP).put("protocol", PROTOCOL).put("protocol_version", PROTOCOL_VERSION).put("app_version", appVersion)
            .put("state", c.state).put("mode", c.mode).put("settled", c.settled)
            .put("settle_issues", JSONArray(c.settleIssues))
            .put("control_op", c.controlOp ?: JSONObject.NULL)
            .put("last_error", c.lastError ?: JSONObject.NULL)
            .put("camera_id", c.cameraId)
            .put("still_size", c.stillSize?.let { JSONArray(listOf(it.first, it.second)) } ?: JSONObject.NULL)
            .put("profile", c.profile?.toJson() ?: JSONObject.NULL)
            .put("profile_fingerprint", c.profile?.fingerprint ?: JSONObject.NULL)
            .put("shots", JSONObject().apply {
                for (s in STATES) put(s, counts[s] ?: 0)
                put("stored_bytes", lock.withLock { shots.values.sumOf { it.size } })
            })
            .put("recording", recorder?.summary() ?: JSONObject.NULL)
            .put("stream", streamer.status() ?: JSONObject.NULL)
        val device = camera.device()
        if (device.has("storage_free_bytes")) o.put("storage_free_bytes", device.remove("storage_free_bytes"))
        // what the phone is, next to what it reports of its state
        val info = deviceInfo()
        for (k in info.keys()) device.put(k, info.get(k))
        return o.put("device", device)
    }

    /** A lock or a profile change: `200` with the profile it settled on. */
    private fun control(op: () -> HostedProfile): HostedResponse {
        val started = nowMs()
        val profile = op()
        return json(200, JSONObject()
            .put("mode", "locked").put("settled", true).put("settle_ms", nowMs() - started)
            .put("profile", profile.toJson()).put("profile_fingerprint", profile.fingerprint))
    }

    // ── shots ───────────────────────────────────────────────────────────────

    private fun shoot(body: JSONObject): HostedResponse {
        // an id is the caller's; without one the node names the shot itself
        val id = if (body.has("id") && !body.isNull("id")) body.optString("id") else "s${nowMs()}-${lock.withLock { ++generated }}"
        if (!ID.matches(id)) throw HostedRequestException("bad shot id: a letter or digit, then up to 79 of A-Z a-z 0-9 _ -")
        val wait = if (body.has("wait") && !body.isNull("wait")) body.optString("wait") else "exposed"
        if (wait != "none" && wait != "exposed" && wait != "stored") throw HostedRequestException("wait must be none, exposed or stored")
        val timeoutMs = body.optLong("timeout_ms", SHOT_WAIT_MS)
        if (timeoutMs !in 0..MAX_FETCH_WAIT_MS) throw HostedRequestException("timeout_ms must be 0..$MAX_FETCH_WAIT_MS")

        val known = lock.withLock { shots[id] }
        // a known id is never shot twice: asking again is asking how it went
        val shot = known ?: run {
            // the stills are taken between the stretches, not while one is filmed
            if (recorder?.filming == true) return error(409, "filming: a still is taken between the stretches, after POST /record/stop")
            if (streamer.isOpen) return error(409, "a stream is open: its stills go through STILL_REQUEST")
            var c = camera.state()
            // nothing is recorded for a refusal: the same id may be sent again
            if (c.state != "ready") return error(503, "camera is ${c.state}" + (c.lastError?.let { ": $it" } ?: ""))
            if (c.mode != "locked" || c.profile == null) return error(409, "no locked profile")
            // a camera still moving to its profile (the torch just switched, the lens arriving) is
            // waited for a moment; the host would otherwise spend its retries on it
            val giveUp = System.nanoTime() + settleWaitMs * 1_000_000L
            while (!c.settled && c.state == "ready" && c.mode == "locked" && System.nanoTime() < giveUp && !closed) {
                try {
                    Thread.sleep(SETTLE_POLL_MS)
                } catch (_: InterruptedException) {
                    break
                }
                c = camera.state()
            }
            val profile = c.profile
            if (c.state != "ready") return error(503, "camera is ${c.state}" + (c.lastError?.let { ": $it" } ?: ""))
            if (c.mode != "locked" || profile == null) return error(409, "no locked profile")
            if (!c.settled) return error(503, "not settled: " + c.settleIssues.joinToString(", ").ifEmpty { "the camera is still moving to the profile" })
            val free = store.usableSpace
            if (free in 1 until MIN_FREE_BYTES) return error(507, "storage almost full: $free bytes free")
            val fresh = lock.withLock {
                shots[id]?.let { return@withLock it to false }
                if (shots.values.count { it.state == QUEUED } >= MAX_QUEUED) return error(503, "too many shots waiting")
                val s = Shot(id, body.opt("meta")?.takeIf { it != JSONObject.NULL }, nowMs(), profile)
                shots[id] = s
                s to true
            }
            if (fresh.second) start(fresh.first)
            fresh.first
        }

        val reached = { shot.state != QUEUED && (wait == "exposed" || shot.state != EXPOSED) }
        if (wait != "none") await(timeoutMs, reached)
        val (state, record) = lock.withLock { shot.state to record(shot) }
        val status = when {
            // a shot that failed is said with an error status, and stays failed for this id
            state == FAILED -> 500
            wait == "none" -> if (known == null) 202 else 200
            // not that far in time: the record so far; asking again with the same id waits on
            !reached() -> 504
            known == null -> 201
            else -> 200
        }
        return json(status, record)
    }

    private fun start(shot: Shot) {
        try {
            camera.shootPaired(
                onExposed = { frame ->
                    val intrinsics = try {
                        HostedCalibration.at(camera.calibration(), frame.focusDiopters?.toDouble())
                    } catch (e: RuntimeException) {
                        null
                    }
                    lock.withLock {
                        if (shot.state == QUEUED) {
                            shot.frame = frame
                            shot.intrinsics = intrinsics
                            shot.exposedMs = nowMs()
                            shot.state = EXPOSED
                            changed.signalAll()
                        }
                    }
                },
                onJpeg = { jpeg, width, height, paired ->
                    val task = Runnable {
                        // written before it is announced: a shot that says "stored" has its file
                        val file = File(store, "${shot.id}.jpg")
                        var sha: String? = null
                        var written = false
                        val failure = try {
                            if (closed) throw IOException("the node was stopped")
                            written = true
                            file.writeBytes(jpeg)
                            sha = MessageDigest.getInstance("SHA-256").digest(jpeg).joinToString("") { "%02x".format(it) }
                            null
                        } catch (e: IOException) {
                            "the photograph could not be written: ${e.message}"
                        }
                        lock.withLock {
                            if (failure != null || closed || shots[shot.id] !== shot) {
                                // only what this task wrote: the file of that name may by now be another node's
                                if (written) file.delete()
                                shot.error = failure ?: "deleted before it was stored"
                                shot.state = FAILED
                            } else {
                                shot.file = file
                                shot.size = jpeg.size.toLong()
                                shot.sha256 = sha
                                shot.width = width
                                shot.height = height
                                shot.paired = paired
                                shot.storedMs = nowMs()
                                shot.state = STORED
                            }
                            changed.signalAll()
                        }
                    }
                    try {
                        writer.execute(task)
                    } catch (e: java.util.concurrent.RejectedExecutionException) {
                        // the node was stopped while the still was on its way
                        lock.withLock {
                            shot.error = "the node was stopped"
                            shot.state = FAILED
                            changed.signalAll()
                        }
                    }
                },
                onFailed = { why ->
                    lock.withLock {
                        shot.error = why
                        shot.state = FAILED
                        changed.signalAll()
                    }
                },
            )
        } catch (e: HostedCameraException) {
            lock.withLock {
                shot.error = e.message
                shot.state = FAILED
                changed.signalAll()
            }
        }
    }

    /** Waits until [done] holds, the node closes or [maxMs] have passed. */
    private fun await(maxMs: Long, done: () -> Boolean) {
        val deadline = System.nanoTime() + maxMs * 1_000_000L
        lock.withLock {
            while (!done() && !closed) {
                val left = deadline - System.nanoTime()
                if (left <= 0) break
                changed.awaitNanos(left)
            }
        }
    }

    private fun shot(method: String, name: String, query: Map<String, String>): HostedResponse {
        val wantsJpeg = name.endsWith(".jpg")
        val id = name.removeSuffix(".jpg")
        val shot = lock.withLock { shots[id] } ?: return error(404, "no shot $id")
        return when {
            method == "DELETE" && !wantsJpeg -> {
                val unfinished = lock.withLock {
                    if (shot.state == QUEUED || shot.state == EXPOSED) return@withLock shot.state
                    shots.remove(id)
                    shot.file?.delete()
                    changed.signalAll()
                    null
                }
                // a still on its way is not there to free yet
                if (unfinished != null) error(409, "shot $id is still $unfinished") else json(200, JSONObject().put("deleted", id))
            }
            method == "GET" && wantsJpeg -> {
                val waitMs = (query["wait_ms"]?.toLongOrNull() ?: 0L).coerceIn(0L, MAX_FETCH_WAIT_MS)
                await(waitMs) { shot.state == STORED || shot.state == FAILED }
                val (state, file, sha, why) = lock.withLock { Quad(shot.state, shot.file, shot.sha256, shot.error) }
                when {
                    // the shot itself failed: asking again will not change it
                    state == FAILED -> error(409, "shot $id failed: $why")
                    // not there yet: the same request later will find it
                    state != STORED || file == null || sha == null -> error(504, "shot $id is not stored yet (state $state)")
                    else -> try {
                        HostedResponse.Bytes(
                            200, "image/jpeg", file.readBytes(),
                            mapOf("X-Sha256" to sha, "Cache-Control" to "no-store"),
                        )
                    } catch (e: IOException) {
                        error(404, "shot $id is gone")
                    }
                }
            }
            method == "GET" -> json(200, lock.withLock { record(shot) })
            else -> error(405, "$method is not for a shot")
        }
    }

    private data class Quad(val state: String, val file: File?, val sha: String?, val error: String?)

    private fun list(state: String?): JSONArray {
        val out = JSONArray()
        lock.withLock { for (s in shots.values) if (state == null || s.state == state) out.put(record(s)) }
        return out
    }

    /** The record of a shot as the host reads it; under [lock]. */
    private fun record(s: Shot): JSONObject {
        val frame = s.frame
        val deviations = if (frame == null) emptyList() else deviations(s.profile, frame)
        val o = JSONObject()
            .put("id", s.id).put("state", s.state).put("meta", s.meta ?: JSONObject.NULL)
            .put("error", s.error ?: JSONObject.NULL)
            .put("created_at_ms", s.createdMs)
            .put("profile", s.profile.toJson())
            .put("profile_fingerprint", s.profile.fingerprint)
            // whether the sensor reports having shot exactly the profile; null until it has reported
            .put("verified", if (frame == null) JSONObject.NULL else deviations.isEmpty())
            .put("deviations", JSONArray(deviations))
            .put("frame", frame?.toJson() ?: JSONObject.NULL)
            .put("latency_ms", JSONObject()
                .put("to_exposed", s.exposedMs?.let { it - s.createdMs } ?: JSONObject.NULL)
                .put("to_stored", s.storedMs?.let { it - s.createdMs } ?: JSONObject.NULL))
            .put("width", s.width).put("height", s.height).put("bytes", s.size)
            .put("sha256", s.sha256 ?: JSONObject.NULL)
            // how the JPEG met its capture result; null until stored, or where the camera does not say
            .put("paired", s.paired ?: JSONObject.NULL)
        // the app's calibration, only where it holds for this still
        s.intrinsics?.let { o.put("intrinsics", it) }
        return o
    }

    // ── preview ─────────────────────────────────────────────────────────────

    /** The preview as MJPEG: each new frame as a part, until the client goes away or the node stops. */
    private fun preview(out: OutputStream, open: () -> Boolean) {
        var last = -1L
        var lastAt = System.nanoTime()
        while (open() && !closed) {
            val frame = camera.preview()
            if (frame == null || frame.first == last) {
                // A viewer that left is only noticed by writing to it. With no frames to write —
                // the camera lost — the stream ends instead of waiting on nobody; a viewer that is
                // still there asks again.
                if (System.nanoTime() - lastAt > previewStallMs * 1_000_000L) return
                try {
                    Thread.sleep(PREVIEW_POLL_MS)
                } catch (_: InterruptedException) {
                    return
                }
                continue
            }
            last = frame.first
            lastAt = System.nanoTime()
            out.write(("--$BOUNDARY\r\nContent-Type: image/jpeg\r\nContent-Length: ${frame.second.size}\r\n\r\n").toByteArray(Charsets.US_ASCII))
            out.write(frame.second)
            out.write("\r\n".toByteArray(Charsets.US_ASCII))
            out.flush()
        }
    }

    companion object {
        /** What a host recognises the phone by: `/status`'s `app`, `protocol` and `protocol_version`. */
        const val APP = "easyscanner"
        const val PROTOCOL = "easyscanner.hosted"
        const val PROTOCOL_VERSION = 1
        /** The port unless Settings say another. */
        const val DEFAULT_PORT = 8080
        /** The port a stream's host connects to unless Settings say another; never [DEFAULT_PORT]'s. */
        const val DEFAULT_STREAM_PORT = 8081

        const val QUEUED = "queued"
        const val EXPOSED = "exposed"
        const val STORED = "stored"
        const val FAILED = "failed"
        private val STATES = listOf(QUEUED, EXPOSED, STORED, FAILED)
        private val ROUTES = setOf("/status", "/capabilities", "/lock", "/profile", "/unlock", "/shots", "/preview", "/tilt", "/healthz", "/stream/open", "/stream/close", "/calibration")
        private val CALIBRATION_ROUTES = listOf("GET /calibration", "GET /calibration/{name}")

        /** `/status`'s `device.manufacturer`, `model` and `sdk_int`. */
        fun buildInfo(): JSONObject = JSONObject()
            .put("manufacturer", android.os.Build.MANUFACTURER ?: JSONObject.NULL)
            .put("model", android.os.Build.MODEL ?: JSONObject.NULL)
            .put("sdk_int", android.os.Build.VERSION.SDK_INT)
        private val ID = Regex("[A-Za-z0-9][A-Za-z0-9_-]{0,79}")
        /** Below this much free storage no new still is taken. */
        const val MIN_FREE_BYTES = 200L * 1024 * 1024
        private const val BOUNDARY = "frame"

        /** How long `POST /shots` waits for what `wait` names unless `timeout_ms` says otherwise. */
        const val SHOT_WAIT_MS = 10_000L
        /** The longest wait honoured, for a shot and for a fetch. */
        const val MAX_FETCH_WAIT_MS = 60_000L
        /** Stills that may wait for the camera at once. */
        const val MAX_QUEUED = 8
        private const val PREVIEW_POLL_MS = 20L
        private const val SETTLE_POLL_MS = 50L

        /** Where the sensor says it did not shoot the profile; empty when it did. */
        fun deviations(profile: HostedProfile, frame: HostedFrame): List<String> {
            val out = ArrayList<String>()
            if (!HostedProfile.near(profile.exposureNs.toDouble(), frame.exposureNs?.toDouble(), HostedProfile.EXPOSURE_TOLERANCE, 0.0)) {
                out += "exposure_ns ${profile.exposureNs} -> ${frame.exposureNs}"
            }
            if (!HostedProfile.near(profile.iso.toDouble(), frame.iso?.toDouble(), HostedProfile.ISO_TOLERANCE, 1.0)) {
                out += "iso ${profile.iso} -> ${frame.iso}"
            }
            // a lens that does not move cannot be anywhere else, whatever number its camera gives for it
            if (!profile.focusFixed && !HostedProfile.near(
                    profile.focusDiopters.toDouble(), frame.focusDiopters?.toDouble(), HostedProfile.FOCUS_TOLERANCE, HostedProfile.FOCUS_SLACK_DIOPTERS,
                )
            ) {
                out += String.format(Locale.ROOT, "focus_diopters %.3f -> %.3f", profile.focusDiopters, frame.focusDiopters)
            }
            return out
        }
    }
}
