package com.rawmechatronics.easyscanner

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Rect
import android.graphics.SurfaceTexture
import android.hardware.camera2.CameraAccessException
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.params.ColorSpaceTransform
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.camera2.params.RggbChannelVector
import android.hardware.camera2.params.SessionConfiguration
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import android.util.Size
import android.view.Surface
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executor
import java.util.concurrent.TimeUnit
import kotlin.math.abs

/**
 * The camera of the phone's own laser sweep: one Camera2 session on the
 * sweep's fixed profile — exposure time, sensitivity and focus by hand, the
 * white balance frozen while filming, optical and video stabilisation off, no
 * zoom — with a small preview and, while filming, the input surface of a
 * [SweepEncoder], which cuts the film into chunks with their sidecars.
 *
 * Before a sweep the camera shows the preview on its profile, so the laser
 * line and the exposure can be judged ([open], [apply]). A sweep then
 * [prepare]s the encoder (and the session that feeds it), [record]s and
 * [finish]es; after it the preview goes on alone.
 *
 * Camera callbacks run on this class's camera thread; [prepare], [record] and
 * [finish] are called from the sweep's thread and wait for it.
 */
class SweepRecorder(context: Context, val cameraId: String) : SweepCamera {
    private val mgr = context.getSystemService(CameraManager::class.java)
    private val chars = mgr.getCameraCharacteristics(cameraId)
    private val info = CameraInfo.query(mgr, cameraId, 30, 0)
    private val active = chars.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)!!
    /** What can be set by hand on this camera, and what it does not take. */
    val controls = NodeControls(
        cameraId, info.manualSensor, info.maxDiopters,
        info.isoRange?.let { it.lower..it.upper }, info.exposureRangeNs?.let { it.lower..it.upper }, NodeCameras.focusFixed(chars),
    )
    private val realtime = chars.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE) == CameraMetadata.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME
    override val clock: () -> Long = if (realtime) ({ SystemClock.elapsedRealtimeNanos() }) else ({ System.nanoTime() })
    private val manualWb = chars.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES)
        ?.contains(CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_POST_PROCESSING) == true
    private val oisModes = chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION) ?: IntArray(0)
    /** A camera of several lenses behind one id: the phone may switch among them, and its results say which one took a frame. */
    private val logical = chars.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES)
        ?.contains(CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_LOGICAL_MULTI_CAMERA) == true
    private val zoomRatio = Build.VERSION.SDK_INT >= 30 && chars.get(CameraCharacteristics.CONTROL_ZOOM_RATIO_RANGE) != null

    /**
     * Why this phone cannot film a sweep, or null. Before Android 13 a camera
     * that stamps its frames with the boot-time clock hands an encoder surface
     * the monotonic one, which can be told otherwise only from Android 13 on
     * ([OutputConfiguration.TIMESTAMP_BASE_SENSOR]): the frames could not be
     * joined to their capture results or to the rig's clock.
     */
    val filmRefusal: String? = if (Build.VERSION.SDK_INT >= 33 || !realtime) null
        else "this phone cannot film a sweep: before Android 13 the camera stamps an encoder's frames on another clock than its capture results"
    val sensorOrientation = info.sensorOrientation

    /** The preview: the smallest size of the sensor's aspect at least [PREVIEW_WIDTH] wide. */
    val previewSize: Size = info.textureSizes
        .filter { abs(it.width.toDouble() / it.height - active.width().toDouble() / active.height()) < 0.005 * active.width() / active.height() }
        .filter { it.width >= PREVIEW_WIDTH }.minByOrNull { it.width } ?: info.previewSize

    private val thread = HandlerThread("sweep-camera").apply { start() }
    private val handler = Handler(thread.looper)
    private val executor = Executor { if (!handler.post(it)) it.run() }
    private val encoder = SweepEncoder()

    // ── on the camera thread ───────────────────────────────────────────────
    private var device: CameraDevice? = null
    private var session: CameraCaptureSession? = null
    private var preview: Surface? = null
    /** The encoder's surface is fed: the frames go into the film. */
    private var filming = false
    /** The white balance frozen for the film, where the camera takes it by hand; else [awbLocked]. */
    private var wb: Pair<RggbChannelVector, ColorSpaceTransform>? = null
    private var awbLocked = false

    @Volatile private var profile = SweepSettings()
    @Volatile private var latest: TotalCaptureResult? = null
    /** Why the camera dropped out of a film; the encoder's own failure is the encoder's. */
    @Volatile private var lostWhy: String? = null
    /** `opening`, `preview`, `error` or `closed`. */
    @Volatile var state = "closed"
        private set
    /** Why the camera is not showing anything. */
    @Volatile var problem: String? = null
        private set

    override val failure: String? get() = lostWhy ?: encoder.failure
    override val frames get() = encoder.frames
    override val chunks get() = encoder.chunks
    override val physicalIds get() = encoder.physicalIds
    /** Frames listed in a sidecar without a capture result. */
    val unmatched get() = encoder.unmatched

    /** What the camera reports for the latest frame: exposure (ns), ISO, focus (dpt). */
    fun reported(): Triple<Long?, Int?, Float?>? = latest?.let {
        Triple(it.get(CaptureResult.SENSOR_EXPOSURE_TIME), it.get(CaptureResult.SENSOR_SENSITIVITY), it.get(CaptureResult.LENS_FOCUS_DISTANCE))
    }

    // ── preview ─────────────────────────────────────────────────────────────

    /** Opens the camera and shows [texture] on [s]'s profile. */
    @SuppressLint("MissingPermission") // the screen asked for the camera before
    fun open(texture: SurfaceTexture, s: SweepSettings) = handler.post {
        profile = s
        texture.setDefaultBufferSize(previewSize.width, previewSize.height)
        preview = Surface(texture)
        state = "opening"
        problem = controls.refusal() ?: filmRefusal
        try {
            mgr.openCamera(cameraId, executor, object : CameraDevice.StateCallback() {
                override fun onOpened(d: CameraDevice) {
                    if (state == "closed") {
                        d.close()
                        return
                    }
                    device = d
                    previewSession()
                }

                override fun onDisconnected(d: CameraDevice) {
                    d.close()
                    lost(d, "the camera was taken by another app")
                }

                override fun onError(d: CameraDevice, error: Int) {
                    d.close()
                    lost(d, "camera device error $error")
                }
            })
        } catch (e: CameraAccessException) {
            fail("the camera cannot be opened: ${e.message}")
        } catch (e: SecurityException) {
            fail("no camera permission")
        }
    }

    /** A new profile for the preview; while filming the profile stays as it was. */
    fun apply(s: SweepSettings) = handler.post {
        if (filming) return@post
        profile = s
        session?.let { repeat(it) }
    }

    private fun fail(why: String) {
        state = "error"
        problem = why
    }

    /** The device is gone: a film under way breaks off. On the camera thread. */
    private fun lost(d: CameraDevice, why: String) {
        if (device !== d) return
        device = null
        session = null
        latest = null
        if (filming) lostWhy = lostWhy ?: why
        if (state != "closed") fail(why)
    }

    private fun previewSession() {
        val d = device ?: return
        val p = preview ?: return
        session(d, listOf(OutputConfiguration(p)), onReady = { s ->
            session = s
            repeat(s)
            if (state == "opening") state = "preview"
        }, onFailed = { fail("the camera refused the preview") })
    }

    private fun session(d: CameraDevice, outputs: List<OutputConfiguration>, onReady: (CameraCaptureSession) -> Unit, onFailed: () -> Unit) {
        try {
            d.createCaptureSession(SessionConfiguration(SessionConfiguration.SESSION_REGULAR, outputs, executor,
                object : CameraCaptureSession.StateCallback() {
                    override fun onConfigured(s: CameraCaptureSession) {
                        if (device !== d) {
                            s.close()
                            return
                        }
                        onReady(s)
                    }

                    override fun onConfigureFailed(s: CameraCaptureSession) {
                        if (device === d) onFailed()
                    }
                }))
        } catch (e: CameraAccessException) {
            onFailed()
        } catch (e: IllegalStateException) {
            onFailed()
        } catch (e: IllegalArgumentException) {
            onFailed()
        }
    }

    /** The profile on a request: everything by hand, nothing that moves or crops the picture. */
    private fun configure(b: CaptureRequest.Builder) {
        val p = profile
        b.set(CaptureRequest.CONTROL_MODE, CameraMetadata.CONTROL_MODE_AUTO)
        b.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF)
        b.set(CaptureRequest.SENSOR_EXPOSURE_TIME, controls.clampExposure(p.exposureNs))
        b.set(CaptureRequest.SENSOR_SENSITIVITY, controls.clampIso(p.iso))
        b.set(CaptureRequest.SENSOR_FRAME_DURATION, 1_000_000_000L / p.fps)
        b.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_OFF)
        // a lens that does not move has no distance to be set to
        if (!controls.focusFixed) b.set(CaptureRequest.LENS_FOCUS_DISTANCE, p.focusDiopters.toFloat().coerceIn(0f, info.maxDiopters))
        if (info.hasOisOff) b.set(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE, CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_OFF)
        if (info.hasStabilizationOff) b.set(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE, CameraMetadata.CONTROL_VIDEO_STABILIZATION_MODE_OFF)
        // as the app's own camera has it: the lens's geometry, which the intrinsics describe
        if (info.hasDistortionOff) b.set(CaptureRequest.DISTORTION_CORRECTION_MODE, CameraMetadata.DISTORTION_CORRECTION_MODE_OFF)
        // the whole active array: zoom 1.0
        if (zoomRatio) b.set(CaptureRequest.CONTROL_ZOOM_RATIO, 1.0f)
        else b.set(CaptureRequest.SCALER_CROP_REGION, Rect(0, 0, active.width(), active.height()))
        b.set(CaptureRequest.FLASH_MODE, CameraMetadata.FLASH_MODE_OFF)
        val balance = wb
        if (balance != null) {
            b.set(CaptureRequest.CONTROL_AWB_MODE, CameraMetadata.CONTROL_AWB_MODE_OFF)
            b.set(CaptureRequest.COLOR_CORRECTION_MODE, CameraMetadata.COLOR_CORRECTION_MODE_TRANSFORM_MATRIX)
            b.set(CaptureRequest.COLOR_CORRECTION_GAINS, balance.first)
            b.set(CaptureRequest.COLOR_CORRECTION_TRANSFORM, balance.second)
        } else {
            b.set(CaptureRequest.CONTROL_AWB_MODE, CameraMetadata.CONTROL_AWB_MODE_AUTO)
            b.set(CaptureRequest.CONTROL_AWB_LOCK, awbLocked)
        }
    }

    /** (Re)starts the repeating request: the preview, and the encoder while filming. On the camera thread. */
    private fun repeat(s: CameraCaptureSession) {
        val d = device ?: return
        val p = preview ?: return
        try {
            val b = d.createCaptureRequest(CameraDevice.TEMPLATE_RECORD)
            b.addTarget(p)
            val enc = encoder.surface
            if (filming && enc != null) {
                b.addTarget(enc)
                b.setTag(FILM)
            }
            configure(b)
            s.setRepeatingRequest(b.build(), results, handler)
        } catch (e: CameraAccessException) {
            if (filming) lostWhy = lostWhy ?: "the camera stopped: ${e.message}"
            fail("the camera stopped: ${e.message}")
        } catch (e: IllegalStateException) {
            if (filming) lostWhy = lostWhy ?: "the camera session is gone"
            fail("the camera session is gone")
        }
    }

    private val results = object : CameraCaptureSession.CaptureCallback() {
        override fun onCaptureCompleted(s: CameraCaptureSession, request: CaptureRequest, result: TotalCaptureResult) {
            latest = result
            if (request.tag !== FILM) return
            val ts = result.get(CaptureResult.SENSOR_TIMESTAMP) ?: return
            encoder.result(
                SweepFrame(
                    tsNs = ts,
                    frameNumber = result.frameNumber,
                    exposureNs = result.get(CaptureResult.SENSOR_EXPOSURE_TIME),
                    iso = result.get(CaptureResult.SENSOR_SENSITIVITY),
                    skewNs = result.get(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW),
                    durationNs = result.get(CaptureResult.SENSOR_FRAME_DURATION),
                    focusDiopters = controls.focus(result.get(CaptureResult.LENS_FOCUS_DISTANCE)),
                    physicalId = if (logical) result.get(CaptureResult.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID) else null,
                    focalLengthMm = result.get(CaptureResult.LENS_FOCAL_LENGTH),
                    lensState = SweepFiles.lensState(result.get(CaptureResult.LENS_STATE)),
                    intrinsic = result.get(CaptureResult.LENS_INTRINSIC_CALIBRATION)?.toList(),
                )
            )
        }
    }

    // ── the encoder ─────────────────────────────────────────────────────────

    /** The encoder this phone would film at [fps] has a constant-quality mode. */
    fun cqAvailable(fps: Int): Boolean = try {
        SweepEncoder.choose(chars, fps)?.cq == true
    } catch (e: Exception) {
        false
    }

    /** The size and codec a sweep at [fps] would be filmed at, for the screen; null when none. */
    fun planned(fps: Int): Pair<String, Pair<Int, Int>>? = try {
        SweepEncoder.choose(chars, fps)?.let { it.mime to it.sizes.first() }
    } catch (e: Exception) {
        null
    }

    /** Runs [block] on the camera thread and waits for it. */
    private fun <T> onCamera(block: () -> T): T {
        var out: Result<T>? = null
        val done = CountDownLatch(1)
        if (!handler.post {
                out = runCatching(block)
                done.countDown()
            }) throw SweepException("the camera is closed")
        if (!done.await(WAIT_MS, TimeUnit.MILLISECONDS)) throw SweepException("the camera's thread does not answer")
        return out!!.getOrThrow()
    }

    // ── SweepCamera ─────────────────────────────────────────────────────────

    override fun prepare(s: SweepSettings): SweepVideoSpec {
        controls.refusal()?.let { throw SweepException(it) }
        filmRefusal?.let { throw SweepException(it) }
        lostWhy = null
        val choice = SweepEncoder.choose(chars, s.fps) ?: throw SweepException("no encoder on this phone takes a video of the sensor's aspect at ${s.fps} fps")
        var why = "the camera refused every video size"
        for (size in choice.sizes) {
            val setup = try {
                encoder.start(choice, size, s.fps, s.bitrate, s.bitrateMode)
            } catch (e: Exception) {
                why = "the encoder cannot be set up for ${size.first}x${size.second}: ${e.message}"
                continue
            }
            // the session: the encoder's surface next to the preview, the film not yet fed
            val configured = CountDownLatch(1)
            var ok = false
            try {
                onCamera {
                    profile = s
                    val d = device ?: throw SweepException(problem ?: "the camera is not open")
                    val p = preview ?: throw SweepException("no preview")
                    val e = OutputConfiguration(setup.surface)
                    // the encoder's frames carry the sensor timestamp, as the capture results do
                    if (Build.VERSION.SDK_INT >= 33) e.setTimestampBase(OutputConfiguration.TIMESTAMP_BASE_SENSOR)
                    session(d, listOf(e, OutputConfiguration(p)), onReady = { session ->
                        this.session = session
                        repeat(session)
                        ok = true
                        configured.countDown()
                    }, onFailed = { configured.countDown() })
                }
            } catch (e: Exception) {
                encoder.release()
                throw e
            }
            configured.await(WAIT_MS, TimeUnit.MILLISECONDS)
            if (ok) return spec(setup, s)
            why = "the camera refused a ${size.first}x${size.second} video next to the preview"
            encoder.release()
            onCamera { previewSession() }
        }
        throw SweepException(why)
    }

    private fun spec(setup: SweepEncoder.Setup, s: SweepSettings) = SweepVideoSpec(
        cameraId = cameraId,
        timestampSource = SweepFiles.timestampSource(realtime),
        activeArray = active.width() to active.height(),
        size = setup.size,
        fps = s.fps,
        codec = setup.codec,
        encoder = setup.encoder,
        bitrate = setup.bitrate,
        bitrateMode = setup.bitrateMode,
        quality = setup.quality,
        keyFrameIntervalS = SweepEncoder.KEY_FRAME_INTERVAL_S,
        chunkS = s.chunkS,
        sensorOrientation = sensorOrientation,
        exposureNs = controls.clampExposure(s.exposureNs),
        iso = controls.clampIso(s.iso),
        focusDiopters = if (controls.focusFixed) 0.0 else s.focusDiopters.coerceIn(0.0, info.maxDiopters.toDouble()),
        // on unless the camera can switch it off, where the camera has it at all
        ois = !info.hasOisOff && oisModes.any { it == CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_ON },
    )

    override fun record(dir: File, closed: (File) -> Unit) {
        encoder.begin(dir, profile.chunkS, closed)
        // the whole film, from its first key frame
        val latch = encoder.resume(Long.MIN_VALUE)
        onCamera {
            val s = session ?: throw SweepException(problem ?: "the camera is not open")
            // the white balance as it stands, frozen for the film
            val r = latest
            val gains = r?.get(CaptureResult.COLOR_CORRECTION_GAINS)
            val transform = r?.get(CaptureResult.COLOR_CORRECTION_TRANSFORM)
            if (manualWb && gains != null && transform != null) wb = gains to transform else awbLocked = true
            filming = true
            repeat(s)
        }
        if (!latch.await(FIRST_FRAME_MS, TimeUnit.MILLISECONDS)) {
            throw SweepException("no frame reached the encoder within ${FIRST_FRAME_MS / 1000} s")
        }
        failure?.let { throw SweepException(it) }
    }

    override fun finish() {
        // no more frames for the film; the preview goes on
        try {
            onCamera {
                filming = false
                wb = null
                awbLocked = false
                session?.let { repeat(it) }
            }
        } catch (e: SweepException) {
            // the camera is gone: the film ends all the same
        }
        // the encoder finishes what it has; after the camera was lost too, the frames before are good
        encoder.end()
        // a session without the encoder's surface before the encoder goes
        try {
            onCamera { previewSession() }
        } catch (e: SweepException) {
        }
        encoder.release()
        failure?.let { throw SweepException(it) }
    }

    /** Closes the camera and the encoder; nothing runs on their threads after this. */
    fun close() {
        handler.post {
            state = "closed"
            filming = false
            try {
                session?.close()
                device?.close()
            } catch (e: Exception) {
            }
            session = null
            device = null
            preview?.release()
            preview = null
            thread.quitSafely()
        }
        encoder.quit()
    }

    private companion object {
        const val PREVIEW_WIDTH = 640
        const val WAIT_MS = 10_000L
        const val FIRST_FRAME_MS = 5_000L
        /** The tag of the requests whose frames go into the film. */
        val FILM = Any()
    }
}
