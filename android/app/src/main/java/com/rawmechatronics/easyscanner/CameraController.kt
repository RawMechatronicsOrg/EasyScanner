package com.rawmechatronics.easyscanner

import android.annotation.SuppressLint
import android.graphics.ImageFormat
import android.graphics.SurfaceTexture
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CaptureFailure
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.camera2.params.SessionConfiguration
import android.media.ImageReader
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import android.util.Log
import android.util.Range
import android.util.Size
import android.view.Surface
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.Executor
import kotlin.math.abs

/** Factory intrinsics estimate, at the active-array resolution. */
data class IntrinsicsGuess(
    val fx: Double, val fy: Double, val cx: Double, val cy: Double,
    val dist: DoubleArray, val width: Double, val height: Double,
)

/** What the app needs to know about one back camera. */
data class CameraInfo(
    val id: String,
    val label: String,
    val sensorOrientation: Int,
    /** YUV sizes with the sensor's aspect that reach the target fps, largest first. */
    val analysisSizes: List<Size>,
    /** JPEG sizes with exactly the analysis stream's aspect, largest first: photo keyframes. */
    val stillSizes: List<Size>,
    /** Largest preview with the sensor's aspect: the viewfinder's shape. */
    val previewSize: Size,
    /** SurfaceTexture sizes the camera can stream. */
    val textureSizes: List<Size>,
    val guess: IntrinsicsGuess?,
    val manualFocus: Boolean,
    /** Closest focus, diopters. */
    val maxDiopters: Float,
    val manualSensor: Boolean,
    /**
     * The camera does not promise an exposure by hand (`MANUAL_SENSOR`), and yet lists auto exposure as something that can be
     * off, and the ranges of the exposure and the sensitivity: whether it takes them is found by asking ([HostedControls.byTrial]).
     * Its auto exposure can be frozen, for the case that it does not.
     */
    val exposureByTrial: Boolean,
    val exposureRangeNs: Range<Long>?,
    val isoRange: Range<Int>?,
    val aeCompRange: Range<Int>,
    val fpsRanges: Array<Range<Int>>,
    val hasOisOff: Boolean,
    val hasDistortionOff: Boolean,
    val hasStabilizationOff: Boolean,
    /**
     * `SENSOR_INFO_TIMESTAMP_SOURCE` is REALTIME: frames are stamped with
     * `elapsedRealtimeNanos`, the clock of the sensor events, so the gyro
     * lines up with them up to a small calibrated offset.
     */
    val timestampRealtime: Boolean,
    /** A logical camera of several lenses: its results name the lens a frame came from. */
    val logical: Boolean = false,
) {
    /**
     * The preview stream next to an [analysis] stream: the same size when the
     * camera can stream it. Some HALs scale only to the largest stream and cut
     * the smaller ones from its top-left corner (Galaxy A23: a 640x480 YUV next
     * to a 1440x1080 preview held 640x480 pixels of the preview), so a larger
     * preview would leave the analysis with a corner of the view.
     */
    fun previewFor(analysis: Size): Size = if (analysis in textureSizes) analysis else previewSize

    companion object {
        fun backCameraIds(mgr: CameraManager): List<String> = mgr.cameraIdList.filter {
            mgr.getCameraCharacteristics(it).get(CameraCharacteristics.LENS_FACING) == CameraMetadata.LENS_FACING_BACK
        }

        fun query(mgr: CameraManager, id: String, targetFps: Int, maxLongSide: Int): CameraInfo {
            val c = mgr.getCameraCharacteristics(id)
            val map = c.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)!!
            val active = c.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)!!
            val aspect = active.width().toDouble() / active.height()
            val frameNs = 1e9 / targetFps
            // same tolerance as Intrinsics::for_frame, which scales K exactly within it
            fun sameAspect(s: Size) = abs(s.width.toDouble() / s.height - aspect) < 0.005 * aspect

            val yuv = map.getOutputSizes(ImageFormat.YUV_420_888).toList()
            // a target fps no size can reach leaves every size in play (the HUD shows the real fps)
            val reachable = yuv.filter {
                it.width * it.height >= 320 * 240 &&
                    map.getOutputMinFrameDuration(ImageFormat.YUV_420_888, it) <= frameNs * 1.02
            }.ifEmpty { yuv }
            val capped = reachable.filter { maxLongSide <= 0 || maxOf(it.width, it.height) <= maxLongSide }
                .ifEmpty { reachable.sortedBy { it.width * it.height }.take(1) }
            // same aspect as the sensor → every stream is the same crop and K scales exactly
            val analysis = capped.filter(::sameAspect).ifEmpty { capped }
                .sortedByDescending { it.width * it.height }

            // exactly the analysis aspect: Camera2 crops every stream to its own
            // aspect, so only an equal one is the same crop and K scales exactly
            val ref = analysis.first()
            // A size slower than 20 fps is listed only among the high-resolution
            // ones (Galaxy A23: its full 4080x3060 takes 66 ms a frame); a still
            // needs no frame rate. A camera that refuses one in its session gets
            // the next size down.
            val jpegSizes = map.getOutputSizes(ImageFormat.JPEG).toList() +
                map.getHighResolutionOutputSizes(ImageFormat.JPEG).orEmpty()
            val stills = jpegSizes.distinct()
                .filter { it.width.toLong() * ref.height == it.height.toLong() * ref.width }
                .sortedByDescending { it.width * it.height }

            val texture = map.getOutputSizes(SurfaceTexture::class.java).toList()
            val preview = texture.filter { sameAspect(it) && maxOf(it.width, it.height) <= 1920 }
                .maxByOrNull { it.width * it.height }
                ?: analysis.first()

            val caps = c.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES) ?: IntArray(0)
            val manual = CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR in caps
            val minFocus = c.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE) ?: 0f
            val focal = c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull()
            val label = buildString {
                append("camera ").append(id)
                focal?.let { append(" · f %.2f mm".format(it)) }
                append(" · ").append(active.width()).append('x').append(active.height())
            }
            return CameraInfo(
                id = id,
                label = label,
                sensorOrientation = c.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90,
                analysisSizes = analysis,
                stillSizes = stills,
                previewSize = preview,
                textureSizes = texture,
                guess = guess(c),
                manualFocus = minFocus > 0f,
                maxDiopters = minFocus,
                manualSensor = manual,
                exposureByTrial = !manual &&
                    c.get(CameraCharacteristics.CONTROL_AE_LOCK_AVAILABLE) == true &&
                    CameraMetadata.CONTROL_AE_MODE_OFF in (c.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_MODES) ?: IntArray(0)) &&
                    c.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE) != null &&
                    c.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE) != null,
                exposureRangeNs = c.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE),
                isoRange = c.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE),
                aeCompRange = c.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_RANGE) ?: Range(0, 0),
                fpsRanges = c.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES) ?: emptyArray(),
                hasOisOff = CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_OFF in
                    (c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION) ?: IntArray(0)),
                hasDistortionOff = CameraMetadata.DISTORTION_CORRECTION_MODE_OFF in
                    (c.get(CameraCharacteristics.DISTORTION_CORRECTION_AVAILABLE_MODES) ?: IntArray(0)),
                hasStabilizationOff = CameraMetadata.CONTROL_VIDEO_STABILIZATION_MODE_OFF in
                    (c.get(CameraCharacteristics.CONTROL_AVAILABLE_VIDEO_STABILIZATION_MODES) ?: IntArray(0)),
                timestampRealtime = c.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE) ==
                    CameraMetadata.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME,
                logical = CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_LOGICAL_MULTI_CAMERA in caps,
            )
        }

        /**
         * The lens calibration the vendor ships, when there is one; otherwise
         * the focal length over the sensor's physical width. Expressed at the
         * active-array resolution (the streams are scaled from it).
         */
        private fun guess(c: CameraCharacteristics): IntrinsicsGuess? {
            val active = c.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE) ?: return null
            val w = active.width().toDouble()
            val h = active.height().toDouble()
            val k = c.get(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION)
            if (k != null && k[0] > 0f && k[1] > 0f) {
                val pre = c.get(CameraCharacteristics.SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE) ?: active
                val d = c.get(CameraCharacteristics.LENS_DISTORTION)
                // Android orders (k1, k2, k3, p1, p2); keep the radial terms only
                val dist = if (d != null && d.size >= 3) doubleArrayOf(d[0].toDouble(), d[1].toDouble(), 0.0, 0.0, d[2].toDouble())
                else DoubleArray(5)
                val cx = k[2].toDouble() - (active.left - pre.left)
                val cy = k[3].toDouble() - (active.top - pre.top)
                // some HALs fill only the focal length and leave the principal point
                // at 0, 0 (Samsung Galaxy A23): far off-centre means unset, take the centre
                val centred = abs(cx - w / 2) <= 0.08 * w && abs(cy - h / 2) <= 0.08 * h
                return IntrinsicsGuess(
                    k[0].toDouble(), k[1].toDouble(),
                    if (centred) cx else w / 2, if (centred) cy else h / 2,
                    dist, w, h,
                )
            }
            val f = c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull() ?: return null
            val phys = c.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE) ?: return null
            val pixels = c.get(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE) ?: return null
            val fpx = f / phys.width * pixels.width
            return IntrinsicsGuess(fpx.toDouble(), fpx.toDouble(), w / 2, h / 2, DoubleArray(5), w, h)
        }
    }
}

/**
 * A JPEG still, the sensor timestamp of its exposure (its capture result's)
 * and that result's record ([result]; null when the result had none). [tag]:
 * the request it answers, as [CameraController.captureStill] was given it;
 * null for an untagged one. [paired]: how the JPEG found its result
 * ([StillShots]), `timestamp` or `order`; null when not known.
 */
class Still(
    val jpeg: ByteArray, val timestampNs: Long, val width: Int, val height: Int,
    val result: FilmFrame? = null, val tag: String? = null, val paired: String? = null,
)

/**
 * A device capture's film (`docs/CAPTURE.md`, "What feeds the encoder in a
 * device capture"): [encoder]'s [surface] is a fourth output beside the
 * preview, the analysis stream and the stills, fed by the same requests as
 * the analysis stream, at its size, so every frame the engine gets has a
 * twin in the film with the same timestamp. [ptsClock] is the clock of the
 * encoder's presentation times, [cameraClock] the camera's (they differ on
 * Android 12 with a REALTIME camera: the monotonic clock and the boot one).
 * The scan screen's stream to a PC ([PhoneLed]) films the same way, its
 * frames' capture results going to the stream ([results]).
 */
class CaptureFilm(
    val encoder: FilmEncoder,
    val surface: Surface,
    /** The camera it films: another camera's frames are not its. */
    val cameraId: String,
    val width: Int,
    val height: Int,
    val ptsClock: () -> Long,
    val cameraClock: () -> Long,
    /**
     * On the monotonic clock (Android 12, a REALTIME camera): the
     * `boot_minus_mono_ns` its frames are joined to their results by. A
     * phone that slept since has another, and the film cannot go on.
     */
    val monotonicOffsetNs: Long? = null,
    /** A stream's film: each frame's capture result goes here, not to the encoder's sidecars. */
    val results: ((FilmFrame) -> Unit)? = null,
) {
    /** Why the camera does not film it any more; null while it does or may. */
    @Volatile var refusal: String? = null
        internal set
    /** Why the stills gave way to it (the camera refused four outputs); null when they did not. */
    @Volatile var stillsRefused: String? = null
        internal set
    /** The newest capture result of a request that fed it: the camera block's geometry. */
    @Volatile var latest: CaptureResult? = null
        internal set
    /** Each stretch filmed, start and end on the camera clock; [OPEN] while it runs. */
    val stretches = CopyOnWriteArrayList<LongArray>()
    /** The film takes the camera's frames now (camera thread). */
    internal var filming = false

    companion object {
        const val OPEN = Long.MIN_VALUE
    }
}

/**
 * Camera2 pipeline: a hardware-composited preview plus a YUV ImageReader at
 * the analysis size, both in one session, and, while photo keyframes are on,
 * a JPEG reader for stills. Runs on its own thread; the reader's frames are
 * delivered on the processor's thread. Changing the analysis size or turning
 * stills on/off rebuilds the session, nothing else.
 *
 * A still is captured in one request together with the preview and the
 * analysis stream, so the analysis frame of the same exposure (same sensor
 * timestamp) carries its board pose.
 *
 * Each still's JPEG is paired with its capture result by [StillShots] (by
 * time, or by order on a camera whose JPEGs carry no sensor timestamp), and
 * every capture result goes through one [ResultTap].
 *
 * While a device capture is open its film ([setFilm]) is part of the session
 * and of every request, stills' included. Where the camera refuses the session
 * with four outputs the stills give way; where it refuses the film beside
 * the analysis stream alone, the film does (`docs/CAPTURE.md`).
 */
class CameraController(
    private val mgr: CameraManager,
    private val imageHandler: Handler,
    private val imageListener: ImageReader.OnImageAvailableListener,
    private val onError: (String) -> Unit,
    /** The camera could not stream this analysis size (called on the camera thread). */
    private val onSizeFailed: (Size) -> Unit,
    /** A still arrived (called on the still thread). */
    private val onStill: (Still) -> Unit,
    /**
     * A still could not be taken (camera thread); `fatal` = no still stream
     * can be had at all, so asking again is pointless. `tag`: the request
     * that failed ([captureStill]); null for an untagged one, and for a fatal
     * failure, which fails each tagged request waiting on its own.
     */
    private val onStillFailed: (msg: String, fatal: Boolean, tag: String?) -> Unit,
    /**
     * The phone's engine pairs each analysis frame with its capture result
     * here ([FrameProcessor.frameMeta]): every request that feeds the
     * analysis stream adds its result (camera thread). Null: the frames go
     * to a PC's engine, whose stream carries their results.
     */
    private val frameMeta: FrameMetaStore? = null,
) {
    private val thread = HandlerThread("es-camera").apply { start() }
    private val handler = Handler(thread.looper)
    private val stillThread = HandlerThread("es-still").apply { start() }
    private val stillHandler = Handler(stillThread.looper)
    // after quit() the looper is gone; run late callbacks inline so a device
    // that opens after close still gets closed
    private val executor = Executor { if (!handler.post(it)) it.run() }

    /** Bumped by every open/close; callbacks of an older open are stale. */
    @Volatile private var generation = 0

    /** Opens asked of the camera service whose answer is still to come; on the camera thread. */
    private var opensPending = 0
    /** What [close] runs once the last pending open has been answered and closed (camera thread). */
    private var closedThen: (() -> Unit)? = null

    private var device: CameraDevice? = null
    private var session: CameraCaptureSession? = null
    private var reader: ImageReader? = null
    private var stillReader: ImageReader? = null
    /** Still sizes to try, largest first; empty = no stills. */
    private var stillSizes: List<Size> = emptyList()
    /**
     * Stills asked for while the session was being rebuilt, taken once it is
     * configured: each tagged request, and an untagged one once (camera thread).
     */
    private val stillsWanted = ArrayList<String?>()
    private var texture: SurfaceTexture? = null
    private var preview: Surface? = null
    private var info: CameraInfo? = null
    private var settings: AppSettings? = null
    @Volatile private var analysisSize: Size? = null
    /** A device capture's film, while one is open (camera thread). */
    private var film: CaptureFilm? = null
    /** The film the session in place was built with. */
    private var sessionFilm: CaptureFilm? = null
    /** The film of a session asked for and not yet configured. */
    private var pendingFilm: CaptureFilm? = null
    /** A session rebuild is posted and has not run. */
    private var rebuildPosted = false
    /** A device capture is setting up its film: the rebuild waits for it, so the stills and the film come in one. */
    private var filmExpected = false
    private val filmLate = Runnable {
        if (filmExpected) {
            filmExpected = false
            rebuild()
        }
    }
    /**
     * The still sizes, put aside while the camera is asked to take the film
     * without them (it refused four outputs); back when it refuses the film too.
     */
    private var heldStills: List<Size>? = null
    /** What waits for that rebuild. */
    private val afterRebuild = ArrayList<() -> Unit>()
    /** The stills on their way (camera thread): each answered on the still thread, or failed on the camera's. */
    private val shots = StillShots(
        STILL_STRAY_NS,
        onStill = { s -> stillHandler.post { onStill(s) } },
        onFailed = { tag, why -> onStillFailed(why, false, tag) },
    )
    /** Every capture result: its record to the engine, the film and a still's pairing (camera thread). */
    private val tap = ResultTap<CaptureResult>(::frameRecord, frameMeta?.let { m -> m::add }, shots)

    /** The analysis stream's size, as last asked for. */
    val analysis: Size? get() = analysisSize

    /** Lens focus of the last frame (diopters), for locking it where autofocus settled. */
    @Volatile var focusDiopters: Float? = null
        private set
    /** Autofocus had settled (or the focus is manual) at [focusDiopters]. */
    @Volatile var focusSettled = false
        private set

    private val frameCallback = object : CameraCaptureSession.CaptureCallback() {
        override fun onCaptureCompleted(session: CameraCaptureSession, request: CaptureRequest, result: TotalCaptureResult) {
            // one record for the film and the engine's frame: filmFrame reads the keys
            tap.result(result, filmSink(request, result))
            val af = result.get(CaptureResult.CONTROL_AF_STATE)
            focusDiopters = result.get(CaptureResult.LENS_FOCUS_DISTANCE)
            focusSettled = request.get(CaptureRequest.CONTROL_AF_MODE) == CameraMetadata.CONTROL_AF_MODE_OFF ||
                af == CaptureResult.CONTROL_AF_STATE_PASSIVE_FOCUSED || af == CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED
        }
    }

    @SuppressLint("MissingPermission") // the activity checks CAMERA before opening
    fun open(info: CameraInfo, texture: SurfaceTexture, analysis: Size, settings: AppSettings) = handler.post {
        closeNow()
        val gen = generation
        this.info = info
        this.settings = settings
        this.analysisSize = analysis
        this.texture = texture
        preview = Surface(texture)
        opensPending++
        try {
            mgr.openCamera(info.id, executor, object : CameraDevice.StateCallback() {
                private var answered = false

                /** The first answer of this open: when it is a late one (closed or reopened meanwhile), the device it gave goes, and a [close] waiting for it is done. */
                private fun late(d: CameraDevice): Boolean {
                    if (answered) return false
                    answered = true
                    opensPending--
                    if (gen == generation) return false
                    d.close()
                    if (opensPending == 0) {
                        val then = closedThen
                        closedThen = null
                        then?.invoke()
                    }
                    return true
                }

                override fun onOpened(d: CameraDevice) {
                    if (late(d)) return
                    device = d
                    startSession()
                }

                override fun onDisconnected(d: CameraDevice) {
                    if (late(d)) return
                    d.close()
                    if (device === d) gone()
                }

                override fun onError(d: CameraDevice, error: Int) {
                    if (late(d)) return
                    d.close()
                    if (device === d) gone()
                    onError("camera error $error")
                }

                /** The device went under the session: a film's stretch ends here, and the next session takes it up again. */
                private fun gone() {
                    device = null
                    session = null
                    pauseFilm()
                }
            })
        } catch (e: Exception) {
            opensPending--
            onError("cannot open camera: ${e.message}")
        }
    }

    /** Switch the analysis stream to [size] (rebuilds the session). */
    fun setAnalysisSize(size: Size) = handler.post {
        if (size == analysisSize) return@post
        analysisSize = size
        startSession()
    }

    /**
     * Stream stills at the first of [sizes] the camera accepts next to the
     * analysis stream (largest first), or none for an empty list. Rebuilds
     * the session.
     */
    fun setStills(sizes: List<Size>) = handler.post {
        if (sizes == stillSizes && heldStills == null) return@post
        stillSizes = sizes
        heldStills = null
        dropWanted("the photo stream changed before the photograph was taken")
        // with a capture about, one rebuild for the stills and the film; without, at once as always
        if (film != null || filmExpected) rebuild() else startSession()
    }

    /**
     * A device capture is setting up its film ([setFilm] follows): a rebuild
     * asked for meanwhile (the stills') waits for it, at most [FILM_WAIT_MS].
     */
    fun expectFilm() = handler.post {
        filmExpected = true
        handler.removeCallbacks(filmLate)
        handler.postDelayed(filmLate, FILM_WAIT_MS)
    }

    /**
     * A device capture's film joins the session (rebuilt once with the
     * stills asked for beside it): from its first frame on, the requests
     * feed it as they feed the analysis stream. Null: the capture has no
     * film after all, and what waited for it goes ahead.
     */
    fun setFilm(f: CaptureFilm?) = handler.post {
        val waited = filmExpected
        filmExpected = false
        handler.removeCallbacks(filmLate)
        if (f != null && f !== film) {
            film = f
            rebuild()
        } else if (waited) {
            rebuild()
        }
    }

    /**
     * The film [f] leaves the session: its stretch ends, and the session is
     * rebuilt without it (with the stills asked for meanwhile) before [done]
     * runs, on the camera's thread, or at once when that is gone; then the
     * encoder can be ended.
     */
    fun dropFilm(f: CaptureFilm, done: () -> Unit) {
        val posted = handler.post {
            if (film === f) film = null
            // a session that has it, or is being made with it, is made again without it, even when another
            // film was asked for since: until then the camera still feeds f's surface, which done may release
            if (sessionFilm === f || pendingFilm === f) {
                if (sessionFilm === f) pauseFilm()
                rebuild(done)
            } else {
                done()
            }
        }
        if (!posted) done()
    }

    /**
     * One rebuild for the changes posted before it runs (the stills and the
     * film asked for together, or given back together); [then] runs after it.
     */
    private fun rebuild(then: (() -> Unit)? = null) {
        then?.let { afterRebuild += it }
        if (rebuildPosted || filmExpected) return
        rebuildPosted = true
        val run = Runnable {
            rebuildPosted = false
            startSession()
            val waiting = afterRebuild.toList()
            afterRebuild.clear()
            waiting.forEach { it() }
        }
        // the camera's thread is going (quit): nothing more is filmed, the callers hear so at once
        if (!handler.post(run)) run.run()
    }

    /**
     * Take one still with the current focus and exposure. [tag] names the
     * request: the still carries it ([Still.tag]), and so does its failure,
     * whichever comes first; a tagged request is never merged with another.
     */
    fun captureStill(tag: String? = null) {
        if (!handler.post { takeStill(tag) } && tag != null) onStillFailed("the camera is closed", false, tag)
    }

    private fun takeStill(tag: String?) {
        if (stillSizes.isEmpty() && heldStills == null) {
            onStillFailed("no still stream", false, tag)
            return
        }
        val s = session
        val sr = stillReader
        if (s == null || sr == null) {
            // the session is being (re)built with the still stream
            if (tag != null || null !in stillsWanted) stillsWanted += tag
            return
        }
        var shot: StillShots.Shot? = null
        try {
            // R9 (docs/SENSOR_HEAD.md): a still inside a film pins the film's frame rate, but a JPEG size slower than it
            // (the A23's 4080x3060 takes 66 ms) lengthens this frame; the film's record of it says so (duration_ns)
            val b = request(CameraDevice.TEMPLATE_STILL_CAPTURE)
            if (b == null) {
                onStillFailed("camera not ready", false, tag)
                return
            }
            b.addTarget(sr.surface)
            // raw sensor orientation: the intrinsics are in it
            RequestPolicy.jpeg(CaptureRequestSink(b))
            val sh = shots.submitted(tag, System.nanoTime())
            shot = sh
            s.capture(b.build(), object : CameraCaptureSession.CaptureCallback() {
                override fun onCaptureCompleted(session: CameraCaptureSession, request: CaptureRequest, result: TotalCaptureResult) {
                    // the request feeds the analysis stream and the film too: its frame is theirs like any other's
                    tap.result(result, filmSink(request, result), sh, System.nanoTime())
                }

                override fun onCaptureFailed(session: CameraCaptureSession, request: CaptureRequest, failure: CaptureFailure) {
                    // the picture may have been taken all the same: its JPEG is then still to come, and is nobody's
                    shots.ended(sh, "still capture failed (reason ${failure.reason})", failure.wasImageCaptured(), System.nanoTime())
                }

                override fun onCaptureBufferLost(session: CameraCaptureSession, request: CaptureRequest, target: Surface, frameNumber: Long) {
                    if (target === sr.surface) shots.ended(sh, "the camera lost the photograph's buffer", false, System.nanoTime())
                }
            }, handler)
            // a still the camera says nothing more about, or whose JPEG never comes, must not wait for ever
            val st = settings
            val exposureMs = if (st != null && st.manualExposure && info?.manualSensor == true) st.exposureUs / 1000L else 0L
            val waitMs = STILL_WAIT_MS + 2 * exposureMs
            handler.postDelayed({
                shots.ended(sh, "the camera delivered no photograph within $waitMs ms", imageMayCome = true, nowNs = System.nanoTime())
            }, waitMs)
        } catch (e: Exception) {
            Log.w(TAG, "still capture failed", e)
            val why = "still capture failed: ${e.message}"
            val sh = shot
            if (sh != null) shots.ended(sh, why, imageMayCome = false, nowNs = System.nanoTime()) else onStillFailed(why, false, tag)
        }
    }

    /** What a result of [request] gives the film it fed, if any ([filmed]); null when it fed none. */
    private fun filmSink(request: CaptureRequest, result: CaptureResult): ((FilmFrame?) -> Unit)? {
        val f = request.tag as? CaptureFilm ?: return null
        return { frame -> filmed(f, frame, result) }
    }

    /** The stills asked for while the session was rebuilt will not be taken: each tagged request hears [why]. */
    private fun dropWanted(why: String) {
        val dropped = stillsWanted.filterNotNull()
        stillsWanted.clear()
        for (t in dropped) onStillFailed(why, false, t)
    }

    /** New focus / exposure / fps settings on the running session. */
    fun applySettings(s: AppSettings) = handler.post {
        settings = s
        session?.let { repeat(it) }
    }

    /**
     * Closes the camera. [closed] runs once no device of this controller is
     * open: on the camera thread after the close, or, when an open is still to
     * be answered, after that late open's device is closed; at once when the
     * camera's thread is gone.
     */
    fun close(closed: (() -> Unit)? = null) {
        val posted = handler.post {
            closeNow()
            if (closed == null) return@post
            if (opensPending == 0) {
                closed()
            } else {
                val before = closedThen
                closedThen = { before?.invoke(); closed() }
            }
        }
        if (!posted) closed?.invoke()
    }

    fun quit() {
        close()
        thread.quitSafely()
        stillThread.quitSafely()
    }

    private fun startSession() {
        val d = device ?: return
        val size = analysisSize ?: return
        val surface = preview ?: return
        val inf = info ?: return
        session?.close()
        session = null
        retireReader()
        // the old still reader takes no more JPEGs: the stills on their way get none
        shots.clear("the photo stream was rebuilt before the photograph came")
        // the film goes into the session while the camera takes it, at the analysis stream's size
        var f = film?.takeIf { it.refusal == null }
        if (f != null && f.cameraId != inf.id) {
            refuse(f, "the camera changed to ${inf.id}, the film is camera ${f.cameraId}'s")
            f = null
        }
        if (f != null && (f.width != size.width || f.height != size.height)) {
            refuse(f, "the analysis stream went to ${size.width}x${size.height}, the film is ${f.width}x${f.height}")
            f = null
        }
        f?.monotonicOffsetNs?.let { then ->
            val now = CaptureFiles.bootMinusMono({ SystemClock.elapsedRealtimeNanos() }, { System.nanoTime() })
            // more than the reads' few µs: the phone slept, and the encoder's monotonic times moved against the results'
            if (abs(now - then) > SLEPT_NS) {
                refuse(f!!, "the phone slept: a film on the monotonic clock cannot be joined to its capture results across it")
                f = null
            }
        }
        if (sessionFilm !== f) pauseFilm()
        inf.previewFor(size).let { texture?.setDefaultBufferSize(it.width, it.height) }
        val r = ImageReader.newInstance(size.width, size.height, ImageFormat.YUV_420_888, 3)
        r.setOnImageAvailableListener(imageListener, imageHandler)
        reader = r
        val stillSize = stillSizes.firstOrNull()
        val sr = stillSize?.let { ImageReader.newInstance(it.width, it.height, ImageFormat.JPEG, 2) }
        sr?.setOnImageAvailableListener(::deliverStill, stillHandler)
        stillReader = sr
        val filmOutput = f?.let {
            try {
                OutputConfiguration(it.surface).apply {
                    // the encoder's frames carry the sensor timestamp, as the analysis frames do; before
                    // Android 13 a REALTIME camera hands them the monotonic clock (CaptureFilm.ptsClock)
                    if (Build.VERSION.SDK_INT >= 33) setTimestampBase(OutputConfiguration.TIMESTAMP_BASE_SENSOR)
                }
            } catch (e: IllegalArgumentException) {
                // the encoder's surface is gone
                refuse(it, "the encoder's surface is gone: ${e.message}")
                null
            }
        }
        if (filmOutput == null) f = null
        val outputs = listOfNotNull(OutputConfiguration(surface), OutputConfiguration(r.surface),
            sr?.let { OutputConfiguration(it.surface) }, filmOutput)
        val cfg = SessionConfiguration(SessionConfiguration.SESSION_REGULAR, outputs, executor,
            object : CameraCaptureSession.StateCallback() {
                override fun onConfigured(s: CameraCaptureSession) {
                    if (reader !== r) {
                        s.close()
                        return
                    }
                    pendingFilm = null
                    session = s
                    sessionFilm = f
                    if (heldStills != null && f != null) {
                        // the camera takes the film without the stills: they give way for good (docs/CAPTURE.md)
                        heldStills = null
                        val why = "the camera cannot add photos to a ${size.width}x${size.height} analysis stream and its film"
                        dropWanted(why)
                        f.stillsRefused = why
                        onStillFailed(why, true, null)
                    }
                    // the stretch begins before the first request that feeds it
                    if (f != null && !f.filming) resumeFilm(f)
                    repeat(s)
                    if (stillsWanted.isNotEmpty() && sr != null) {
                        val wanted = stillsWanted.toList()
                        stillsWanted.clear()
                        wanted.forEach(::takeStill)
                    }
                }

                override fun onConfigureFailed(s: CameraCaptureSession) {
                    if (reader !== r) return
                    pendingFilm = null
                    if (stillSize != null && f != null) {
                        // four outputs refused: the film is tried without the stills, which give way only
                        // once the camera takes it so (onConfigured); a still asked for meanwhile waits
                        heldStills = stillSizes
                        stillSizes = emptyList()
                        startSession()
                        return
                    }
                    if (stillSize == null) {
                        if (f != null) {
                            // three refused with the film too: no film, and the stills back where they were;
                            // the scan goes on as it would without a capture
                            refuse(f, "the camera refused the film beside a ${size.width}x${size.height} analysis stream")
                            heldStills?.let { stillSizes = it }
                            heldStills = null
                            startSession()
                            return
                        }
                        onSizeFailed(size)
                        return
                    }
                    // the stills are what the camera refused: one size smaller, else none
                    stillSizes = stillSizes.drop(1)
                    if (stillSizes.isEmpty()) {
                        val why = "the camera cannot add photos to a ${size.width}x${size.height} analysis stream"
                        dropWanted(why)
                        onStillFailed(why, true, null)
                    }
                    startSession()
                }
            })
        pendingFilm = f
        try {
            d.createCaptureSession(cfg)
        } catch (e: Exception) {
            pendingFilm = null
            onError("cannot configure camera: ${e.message}")
        }
    }

    private fun repeat(s: CameraCaptureSession) {
        try {
            val b = request(CameraDevice.TEMPLATE_RECORD) ?: return
            s.setRepeatingRequest(b.build(), frameCallback, handler)
        } catch (e: Exception) {
            Log.w(TAG, "repeating request failed", e)
            onError("camera request failed: ${e.message}")
        }
    }

    /** A request to the preview and the analysis stream with the current focus / exposure / fps. */
    private fun request(template: Int): CaptureRequest.Builder? {
        val d = device ?: return null
        val r = reader ?: return null
        val inf = info ?: return null
        val st = settings ?: return null
        return d.createCaptureRequest(template).also { b ->
            preview?.let { b.addTarget(it) }
            b.addTarget(r.surface)
            // a capture's film, in the same request as the analysis stream: the same exposures
            sessionFilm?.let {
                b.addTarget(it.surface)
                b.setTag(it)
            }
            // the frame rate pinned at the settings' rate; the geometry fixed for the calibration to hold
            RequestPolicy.of(inf).frame(CaptureRequestSink(b), st.targetFps)
            if (st.manualFocus && inf.manualFocus) {
                b.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_OFF)
                b.set(CaptureRequest.LENS_FOCUS_DISTANCE, st.focusDiopters.coerceIn(0f, inf.maxDiopters))
            } else {
                b.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_VIDEO)
            }
            if (st.manualExposure && inf.manualSensor) {
                val exp = (st.exposureUs * 1000L).let { e -> inf.exposureRangeNs?.clamp(e) ?: e }
                b.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF)
                b.set(CaptureRequest.SENSOR_EXPOSURE_TIME, exp)
                b.set(CaptureRequest.SENSOR_SENSITIVITY, inf.isoRange?.clamp(st.iso) ?: st.iso)
                b.set(CaptureRequest.SENSOR_FRAME_DURATION, maxOf(exp, 1_000_000_000L / st.targetFps))
            } else {
                b.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_ON)
                b.set(CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION, inf.aeCompRange.clamp(st.exposureComp))
            }
        }
    }

    private fun deliverStill(r: ImageReader) {
        val img = try {
            r.acquireNextImage()
        } catch (e: IllegalStateException) {
            null // reader closed by a session rebuild
        } ?: return
        val arrivedNs = System.nanoTime()
        val ts = img.timestamp
        val w = img.width
        val h = img.height
        val bytes = try {
            val buf = img.planes[0].buffer
            ByteArray(buf.remaining()).also { buf.get(it) }
        } finally {
            img.close()
        }
        // paired on the camera's thread, which holds the stills on their way; the still comes back here
        handler.post { shots.jpeg(bytes, w, h, ts, arrivedNs) }
    }

    /** A frame's sidecar record ([filmFrame]); a lens that does not move is at 0 dpt. */
    private fun frameRecord(result: CaptureResult): FilmFrame? {
        val inf = info ?: return null
        return filmFrame(result, inf.logical) { d -> if (inf.manualFocus) d else 0f }
    }

    /** A request that fed [f] completed (camera thread). */
    private fun filmed(f: CaptureFilm, frame: FilmFrame?, result: CaptureResult) {
        f.latest = result
        if (frame != null) {
            val toStream = f.results
            if (toStream != null) toStream(frame) else f.encoder.result(frame)
        }
        // an encoder that broke may stop taking frames, and its stream shares every request with the analysis
        val broke = f.encoder.failure
        if (broke != null && f.refusal == null) {
            refuse(f, "the encoder failed: $broke")
            rebuild()
        }
    }

    /** The film goes on with the frames from now on, in a new chunk (camera thread). */
    private fun resumeFilm(f: CaptureFilm) {
        try {
            f.encoder.resume(f.ptsClock() / 1000)
            f.filming = true
            f.stretches += longArrayOf(f.cameraClock(), CaptureFilm.OPEN)
        } catch (e: FilmException) {
            refuse(f, "the encoder does not answer: ${e.message}")
        }
    }

    /** The session's film stops: its chunk under way gets its final name (camera thread). */
    private fun pauseFilm() {
        val f = sessionFilm ?: return
        sessionFilm = null
        if (!f.filming) return
        f.filming = false
        f.stretches.lastOrNull()?.let { if (it[1] == CaptureFilm.OPEN) it[1] = f.cameraClock() }
        try {
            f.encoder.pause()
        } catch (e: FilmException) {
            refuse(f, "the film could not be paused: ${e.message}")
        }
    }

    /** The camera will not film [f] any more; the capture goes on without it. */
    private fun refuse(f: CaptureFilm, why: String) {
        if (f.refusal == null) f.refusal = why
        Log.w(TAG, "film: $why")
    }

    /**
     * Close the old readers on their threads, after any image they are still
     * handling. A thread that has already quit (the screen's frame thread goes
     * before the camera does) takes no more work and handles no image either,
     * so its reader is closed here.
     */
    private fun retireReader() {
        stillReader?.let { old ->
            stillReader = null
            old.setOnImageAvailableListener(null, null)
            if (!stillHandler.post { old.close() }) old.close()
        }
        val old = reader ?: return
        reader = null
        old.setOnImageAvailableListener(null, null)
        if (!imageHandler.post { old.close() }) old.close()
    }

    private fun closeNow() {
        generation++
        session?.close()
        session = null
        // a film under way ends its stretch; the next open's session takes it up again
        pauseFilm()
        pendingFilm = null
        device?.close()
        device = null
        retireReader()
        shots.clear("the camera closed before the photograph came")
        preview?.release()
        preview = null
        texture = null
    }

    companion object {
        private const val TAG = "EasyScanner"
        /** How long the stills' rebuild waits for a capture's film to be set up. */
        private const val FILM_WAIT_MS = 3000L
        /** boot_minus_mono_ns moved by more than this: the phone slept (docs/CAPTURE.md, "A sleep"). */
        private const val SLEPT_NS = 1_000_000L
        /** A still the camera says nothing more about fails after this plus twice its exposure, as a stream's does (docs/STREAM.md). */
        private const val STILL_WAIT_MS = 10_000L
        /** How long after a still failed its JPEG may still turn up: no JPEG is paired by order meanwhile ([StillPairing]). */
        private const val STILL_STRAY_NS = 3 * STILL_WAIT_MS * 1_000_000L
    }
}
