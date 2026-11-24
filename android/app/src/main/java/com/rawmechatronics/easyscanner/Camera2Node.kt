package com.rawmechatronics.easyscanner

import android.annotation.SuppressLint
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.hardware.camera2.CameraAccessException
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureFailure
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.params.ColorSpaceTransform
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.camera2.params.RggbChannelVector
import android.hardware.camera2.params.SessionConfiguration
import android.media.Image
import android.media.ImageReader
import android.os.BatteryManager
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import android.util.Size
import android.view.Surface
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.math.abs

/**
 * The phone's camera behind the capture node ([NodeCamera]): one Camera2
 * session with a small YUV stream for the preview and a full-resolution JPEG
 * stream for the stills, both in sensor-native orientation — the server turns
 * them by `sensor_orientation` from `/capabilities`.
 *
 * Two modes, as the contract has them. *Metering*: auto focus, exposure and
 * white balance. *Locked*: exposure time, sensitivity and focus distance held
 * at the profile's values and the white balance frozen, so every still of a
 * scan is shot the same; the server refuses to scan otherwise.
 *
 * Camera callbacks run on this class's own thread; [lock], [profile] and
 * [shoot] are called from the node's request threads and wait for it.
 *
 * A recording ([video], [NodeRecorder]) adds the input surface of a
 * [SweepEncoder] to the session, next to the preview and the full-size JPEG
 * stream: the stills stay as they are, and while filming the repeating
 * request feeds the encoder too, on the locked profile (its exposure and
 * sensitivity may be the recording's own). A camera that cannot take the
 * encoder next to full-size stills does not record: the stills are not made
 * smaller for it.
 */
/** The phone's back cameras, for the choice of the one the server gets. */
object NodeCameras {
    /** The setting the choice is kept in; the app's own scans have theirs (`camera_id`). */
    const val PREF = "node_camera_id"

    fun lens(c: CameraCharacteristics, info: CameraInfo): NodeLens {
        val sensor = c.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
        val caps = c.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES) ?: IntArray(0)
        // a camera of several lenses lists the focal lengths of all of them: no one angle of view to name it by
        val logical = CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_LOGICAL_MULTI_CAMERA in caps
        val focal = c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull().takeIf { !logical }
        return NodeLens(
            info.id, NodeLens.equivalentFocalMm(focal, sensor?.width, sensor?.height),
            info.stillSizes.firstOrNull()?.let { it.width to it.height }, focusFixed(c), info.manualSensor, logical,
        )
    }

    /**
     * The lens does not move: its closest focus is given as 0. A camera that
     * gives none is taken by whether it has an autofocus at all.
     */
    fun focusFixed(c: CameraCharacteristics): Boolean {
        val closest = c.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE)
        if (closest != null) return closest <= 0f
        return (c.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES) ?: IntArray(0)).all { it == CameraMetadata.CONTROL_AF_MODE_OFF }
    }

    /** Every back camera the system describes, in its own order. */
    fun lenses(mgr: CameraManager): List<NodeLens> = CameraInfo.backCameraIds(mgr).mapNotNull { id ->
        try {
            lens(mgr.getCameraCharacteristics(id), CameraInfo.query(mgr, id, 30, 0))
        } catch (e: Exception) {
            // switched off by a policy, or of a shape the app cannot stream: not one to choose
            null
        }
    }

    /** The camera the mode uses: the one chosen on its screen, else the main rear camera. */
    fun chosen(context: Context): NodeLens? {
        val saved = androidx.preference.PreferenceManager.getDefaultSharedPreferences(context).getString(PREF, null)
        return NodeLens.choose(saved, lenses(context.getSystemService(CameraManager::class.java)))
    }
}

class Camera2Node(private val context: Context, private val cameraId: String) : NodeCamera, SensorEventListener {
    private val mgr = context.getSystemService(CameraManager::class.java)
    private val chars = mgr.getCameraCharacteristics(cameraId)
    private val info = CameraInfo.query(mgr, cameraId, 30, 0)
    private val lens = NodeCameras.lens(chars, info)
    /** What a lock sets by hand on this camera, and what it leaves alone. */
    private val controls = NodeControls(
        cameraId, info.manualSensor, info.maxDiopters,
        info.isoRange?.let { it.lower..it.upper }, info.exposureRangeNs?.let { it.lower..it.upper }, lens.focusFixed,
    )

    /** The preview stream: the smallest size of the sensor's aspect that is at least [PREVIEW_WIDTH] wide. */
    private val analysisSize: Size = info.analysisSizes.filter { it.width >= PREVIEW_WIDTH }.minByOrNull { it.width }
        ?: info.analysisSizes.firstOrNull() ?: Size(640, 480)
    /** The stills' sizes, largest first; the first goes when the camera refuses a session with it. */
    private var stillSizes: List<Size> = info.stillSizes
    @Volatile private var stillSize: Size? = stillSizes.firstOrNull()
    private val yuv = ImageReader.newInstance(analysisSize.width, analysisSize.height, ImageFormat.YUV_420_888, 2)
    private var jpeg: ImageReader? = stillSize?.let { ImageReader.newInstance(it.width, it.height, ImageFormat.JPEG, 3) }
    // started last of what can fail: a camera that cannot be set up leaves no thread behind
    private val thread = HandlerThread("node-camera").apply { start() }
    private val handler = Handler(thread.looper)

    @Volatile private var state = "opening"
    @Volatile private var lastError: String? = null
    @Volatile private var mode = "metering"
    @Volatile private var profile: NodeProfile? = null
    @Volatile private var controlOp: String? = null
    @Volatile private var latest: TotalCaptureResult? = null
    /** Bumped with every result of the repeating request: [await] wakes on it. */
    private val results = Object()

    private var device: CameraDevice? = null
    private var session: CameraCaptureSession? = null

    private class Pending(val onJpeg: (ByteArray, Int, Int) -> Unit, val onFailed: (String) -> Unit) {
        /** It has its photograph or its failure: nothing more is said of it. */
        var done = false
    }

    private class Jpeg(val bytes: ByteArray, val width: Int, val height: Int)

    /** The stills on their way and the JPEGs that are theirs; on the camera thread. */
    private val pairing = StillPairing<Pending, Jpeg>(3 * JPEG_WAIT_MS * 1_000_000L)

    /** How often the device was lost: a lock or profile change that fails across a loss does not put back what the loss took. */
    @Volatile private var losses = 0

    /** An open of the device is under way: its answer is still to come; on the camera thread. */
    private var openPending = false
    private var reopenDelayMs = REOPEN_DELAY_MS
    private var reopenScheduled = false
    private val reopen = Runnable {
        reopenScheduled = false
        if (state == "error" && device == null) openDevice()
    }

    /** The white balance the lock froze, where the camera lets it be set by hand; with [profile]. */
    @Volatile private var wb: Pair<RggbChannelVector, ColorSpaceTransform>? = null
    private val manualWb = chars.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES)
        ?.contains(CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_POST_PROCESSING) == true

    private val realtime = chars.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE) == CameraMetadata.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME
    /** The clock of the camera's timestamps: every frame's, every still's. */
    private val clock: () -> Long = if (realtime) ({ SystemClock.elapsedRealtimeNanos() }) else ({ System.nanoTime() })
    private val logical = chars.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES)
        ?.contains(CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_LOGICAL_MULTI_CAMERA) == true
    private val oisModes = chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION) ?: IntArray(0)
    private val active = chars.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)!!

    // ── a recording ────────────────────────────────────────────────────────
    /** The film's encoder, made with the first recording and kept for the next. */
    @Volatile private var encoder: SweepEncoder? = null
    /** Its surface, part of the session while a recording is open. */
    @Volatile private var encoderSurface: Surface? = null
    /** The repeating request feeds the encoder. */
    @Volatile private var filming = false
    /** What the recording films with: its exposure and sensitivity where it has its own. */
    @Volatile private var film: NodeFilm? = null
    /** Why the film can no longer go on, the camera's side of it. */
    @Volatile private var videoLost: String? = null

    @Volatile private var previewJpeg: Pair<Long, ByteArray>? = null
    private var previewSeq = 0L
    private var lastPreviewNs = 0L

    private val sensors = context.getSystemService(SensorManager::class.java)
    /** A recording's gyroscope and accelerometer, the uncalibrated ones too where the phone has them. */
    private val imuSource = ImuSource(sensors, uncalibrated = true)
    @Volatile private var rotation: FloatArray? = null
    @Volatile private var rotationMs = 0L
    @Volatile private var accel: FloatArray? = null
    @Volatile private var accelMs = 0L

    // ── life ────────────────────────────────────────────────────────────────

    /** Opens the camera; [state] says `ready` once stills can be taken, or `error` with [lastError]. */
    @SuppressLint("MissingPermission") // the screen that starts the node has asked for the camera
    fun open() {
        sensors.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR)?.let { sensors.registerListener(this, it, SensorManager.SENSOR_DELAY_UI) }
        sensors.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)?.let { sensors.registerListener(this, it, SensorManager.SENSOR_DELAY_UI) }
        val stills = jpeg
        if (stills == null) {
            fail("this camera offers no photo size with the preview's aspect")
            return
        }
        yuv.setOnImageAvailableListener({ onPreviewImage(it) }, handler)
        stills.setOnImageAvailableListener({ onStillImage(it) }, handler)
        // another app that takes the camera gives it back sooner or later: it is opened again then
        mgr.registerAvailabilityCallback(available, handler)
        handler.post { openDevice() }
    }

    private val available = object : CameraManager.AvailabilityCallback() {
        override fun onCameraAvailable(id: String) {
            // closing the device oneself makes it available too: one try is on its way already then
            if (id == cameraId && state == "error" && device == null && !reopenScheduled) scheduleReopen()
        }
    }

    /**
     * Tries the camera again a moment later, and a longer moment each time it
     * fails: a camera that fails as soon as it is opened is not opened in a
     * tight circle. On the camera thread.
     */
    private fun scheduleReopen() {
        handler.removeCallbacks(reopen)
        reopenScheduled = true
        handler.postDelayed(reopen, reopenDelayMs)
        reopenDelayMs = (reopenDelayMs * 2).coerceAtMost(MAX_REOPEN_DELAY_MS)
    }

    /** Opens the camera device, the first time and again after it was lost; on the camera thread. */
    @SuppressLint("MissingPermission")
    private fun openDevice() {
        if (state == "closed" || device != null || openPending) return
        state = "opening"
        openPending = true
        try {
            mgr.openCamera(cameraId, object : CameraDevice.StateCallback() {
                /** The open has its answer. True when the node was closed meanwhile: the device goes, and the thread with it. */
                private fun answered(d: CameraDevice): Boolean {
                    openPending = false
                    if (state != "closed") return false
                    d.close()
                    shutdown()
                    return true
                }

                override fun onOpened(d: CameraDevice) {
                    if (answered(d)) return
                    device = d
                    startSession(d)
                }

                override fun onDisconnected(d: CameraDevice) {
                    if (answered(d)) return
                    d.close()
                    // whoever took it gives it back: the availability callback opens it again then
                    lost("the camera was taken by another app")
                }

                override fun onError(d: CameraDevice, error: Int) {
                    if (answered(d)) return
                    d.close()
                    lost("camera device error $error")
                }
            }, handler)
        } catch (e: CameraAccessException) {
            openPending = false
            fail("the camera cannot be opened: ${e.message}")
        } catch (e: SecurityException) {
            openPending = false
            fail("no camera permission")
        } catch (e: IllegalArgumentException) {
            openPending = false
            fail("camera $cameraId is not there")
        }
    }

    /**
     * The device is gone: every still on its way fails now, and the state says
     * why until it is back. What the camera reported before counts for nothing
     * afterwards — the first frames of the new session say whether it is on
     * its profile.
     */
    private fun lost(why: String) {
        device = null
        session = null
        latest = null
        losses++
        // a film under way ends with the frames it had; the recording says why
        if (filming) {
            filming = false
            videoLost = videoLost ?: "the camera was lost while filming: $why"
            encoder?.let { e ->
                Thread({
                    try {
                        e.pause()
                    } catch (_: Exception) {
                        // the encoder's own failure is said by the encoder
                    }
                }, "node-film-lost").start()
            }
        }
        // A white balance that was only frozen where the metering left it cannot be put back
        // without metering again: the profile would look the same and the colour would not be.
        // So that lock is gone, and the server is told to lock again (409).
        if (mode == "locked" && wb == null) mode = "metering"
        failInFlight(why)
        if (state != "closed") fail(why)
    }

    private fun failInFlight(why: String) {
        for (p in pairing.clear()) {
            if (!p.done) {
                p.done = true
                p.onFailed(why)
            }
        }
    }

    /** The readers and the thread go; nothing runs on it after this. On the camera thread. */
    private fun shutdown() {
        yuv.close()
        jpeg?.close()
        thread.quitSafely()
    }

    /** Closes the camera; stills on their way fail. */
    fun close() {
        sensors.unregisterListener(this)
        imuSource.quit()
        mgr.unregisterAvailabilityCallback(available)
        encoder?.quit()
        handler.post {
            state = "closed"
            handler.removeCallbacks(reopen)
            reopenScheduled = false
            failInFlight("the camera was closed")
            try {
                session?.close()
                device?.close()
            } catch (_: Exception) {
            }
            session = null
            device = null
            // an open that is still to be answered is answered on this thread: it closes what it opened, then the thread goes
            if (!openPending) shutdown()
        }
        synchronized(results) { results.notifyAll() }
    }

    /**
     * The next still size down, for a camera that refused the session with the
     * current one (a size slower than 20 fps is outside the stream combinations
     * a camera guarantees). False when there is none. On the camera thread.
     */
    private fun smallerStill(): Boolean {
        val next = stillSizes.drop(1)
        val size = next.firstOrNull() ?: return false
        stillSizes = next
        jpeg?.close()
        jpeg = ImageReader.newInstance(size.width, size.height, ImageFormat.JPEG, 3).apply {
            setOnImageAvailableListener({ onStillImage(it) }, handler)
        }
        stillSize = size
        return true
    }

    private fun fail(why: String) {
        state = "error"
        lastError = why
        synchronized(results) { results.notifyAll() }
    }

    /** The streams of the session: the preview, the full-size stills, and the encoder while a recording is open. */
    private fun outputs(enc: Surface?): List<OutputConfiguration> = listOfNotNull(
        OutputConfiguration(yuv.surface), OutputConfiguration(jpeg!!.surface),
        enc?.let {
            OutputConfiguration(it).apply {
                // the encoder's frames carry the sensor timestamp, as the capture results and the stills do
                if (Build.VERSION.SDK_INT >= 33) setTimestampBase(OutputConfiguration.TIMESTAMP_BASE_SENSOR)
            }
        },
    )

    private fun startSession(d: CameraDevice) {
        try {
            d.createCaptureSession(SessionConfiguration(SessionConfiguration.SESSION_REGULAR, outputs(encoderSurface), { handler.post(it) },
                object : CameraCaptureSession.StateCallback() {
                    override fun onConfigured(s: CameraCaptureSession) {
                        if (device !== d) return
                        session = s
                        if (repeat()) {
                            lastError = null
                            state = "ready"
                            reopenDelayMs = REOPEN_DELAY_MS
                        }
                    }

                    override fun onConfigureFailed(s: CameraCaptureSession) {
                        if (encoderSurface != null) {
                            // opened again, the camera will not take the encoder any more: the stills come first
                            videoLost = videoLost ?: "the camera refused the video next to the stills when it was opened again"
                            encoderSurface = null
                            if (device === d) startSession(d)
                            return
                        }
                        // the stills are what the camera refused: one size smaller, else the camera again
                        if (device === d && smallerStill()) {
                            startSession(d)
                            return
                        }
                        retry(d, "the camera refused the stream configuration")
                    }
                }))
        } catch (e: CameraAccessException) {
            retry(d, "the camera session cannot be created: ${e.message}")
        }
    }

    /** The device is open and of no use: it is closed, and opened again a moment later. */
    private fun retry(d: CameraDevice, why: String) {
        if (device !== d) return
        try {
            d.close()
        } catch (_: Exception) {
        }
        lost(why)
        if (state != "closed") scheduleReopen()
    }

    // ── requests ────────────────────────────────────────────────────────────

    /**
     * What both the repeating request and a still carry: the mode's focus,
     * exposure and white balance. [forLock] marks the requests a lock meters
     * with: one autofocus run, in the light the profile will be shot in.
     */
    private fun configure(b: CaptureRequest.Builder, forLock: Boolean = false, forFilm: Boolean = false) {
        b.set(CaptureRequest.CONTROL_MODE, CameraMetadata.CONTROL_MODE_AUTO)
        if (info.hasOisOff) b.set(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE, CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_OFF)
        if (info.hasStabilizationOff) b.set(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE, CameraMetadata.CONTROL_VIDEO_STABILIZATION_MODE_OFF)
        // as the app's own camera has it: the stills keep the lens's geometry, which the intrinsics describe
        if (info.hasDistortionOff) b.set(CaptureRequest.DISTORTION_CORRECTION_MODE, CameraMetadata.DISTORTION_CORRECTION_MODE_OFF)
        val p = profile
        if (mode == "locked" && p != null) {
            b.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF)
            // the film's own exposure and sensitivity where the recording has them, at its frame rate
            val f = film.takeIf { forFilm }
            b.set(CaptureRequest.SENSOR_EXPOSURE_TIME, f?.exposureNs?.let { controls.clampExposure(it) } ?: p.exposureNs)
            b.set(CaptureRequest.SENSOR_SENSITIVITY, f?.iso?.let { controls.clampIso(it) } ?: p.iso)
            if (f != null) b.set(CaptureRequest.SENSOR_FRAME_DURATION, 1_000_000_000L / f.fps)
            b.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_OFF)
            // a lens that does not move has no distance to be set to
            if (!p.focusFixed) b.set(CaptureRequest.LENS_FOCUS_DISTANCE, p.focusDiopters)
            val balance = wb
            if (balance != null) {
                // the white balance the lock measured, set by hand: the same after an unlock and a re-lock
                b.set(CaptureRequest.CONTROL_AWB_MODE, CameraMetadata.CONTROL_AWB_MODE_OFF)
                b.set(CaptureRequest.COLOR_CORRECTION_MODE, CameraMetadata.COLOR_CORRECTION_MODE_TRANSFORM_MATRIX)
                b.set(CaptureRequest.COLOR_CORRECTION_GAINS, balance.first)
                b.set(CaptureRequest.COLOR_CORRECTION_TRANSFORM, balance.second)
            } else {
                // a camera that does not take it by hand: frozen where the metering left it
                b.set(CaptureRequest.CONTROL_AWB_MODE, CameraMetadata.CONTROL_AWB_MODE_AUTO)
                b.set(CaptureRequest.CONTROL_AWB_LOCK, true)
            }
            b.set(CaptureRequest.FLASH_MODE, if (p.torch) CameraMetadata.FLASH_MODE_TORCH else CameraMetadata.FLASH_MODE_OFF)
        } else {
            b.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_ON)
            b.set(
                CaptureRequest.CONTROL_AF_MODE,
                if (controls.focusFixed) CameraMetadata.CONTROL_AF_MODE_OFF
                else if (forLock) CameraMetadata.CONTROL_AF_MODE_AUTO
                else CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_PICTURE,
            )
            b.set(CaptureRequest.CONTROL_AWB_MODE, CameraMetadata.CONTROL_AWB_MODE_AUTO)
            b.set(CaptureRequest.CONTROL_AWB_LOCK, false)
            // a lock meters in the light it will be shot in, the torch as the profile has it;
            // unlocked, and after a lock that failed, the torch is off
            val lit = p?.torch == true && forLock
            b.set(CaptureRequest.FLASH_MODE, if (lit) CameraMetadata.FLASH_MODE_TORCH else CameraMetadata.FLASH_MODE_OFF)
        }
    }

    private val onRepeating = object : CameraCaptureSession.CaptureCallback() {
        override fun onCaptureCompleted(s: CameraCaptureSession, request: CaptureRequest, result: TotalCaptureResult) {
            latest = result
            synchronized(results) { results.notifyAll() }
            if (request.tag !== FILM) return
            val ts = result.get(CaptureResult.SENSOR_TIMESTAMP) ?: return
            encoder?.result(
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

    /**
     * (Re)starts the repeating preview request with the current mode; on the
     * camera thread. False when it could not. A lock gives its requests a
     * [tag], to tell their frames from the ones still on their way.
     */
    private fun repeat(forLock: Boolean = false, tag: Any? = null): Boolean {
        val d = device ?: return false
        val s = session ?: return false
        return try {
            // while filming the request is a recording's, and feeds the encoder as well as the preview
            val enc = encoderSurface?.takeIf { filming && !forLock }
            val b = d.createCaptureRequest(if (enc != null) CameraDevice.TEMPLATE_RECORD else CameraDevice.TEMPLATE_PREVIEW)
            b.addTarget(yuv.surface)
            configure(b, forLock, forFilm = enc != null)
            if (enc != null) {
                b.addTarget(enc)
                b.setTag(FILM)
            } else if (tag != null) {
                b.setTag(tag)
            }
            s.setRepeatingRequest(b.build(), onRepeating, handler)
            true
        } catch (e: CameraAccessException) {
            fail("the camera stopped: ${e.message}")
            false
        } catch (e: IllegalStateException) {
            fail("the camera session is gone")
            false
        }
    }

    /** Runs [block] on the camera thread and waits for it. */
    private fun <T> onCamera(block: () -> T): T {
        var out: Result<T>? = null
        val done = Object()
        handler.post {
            val r = runCatching(block)
            synchronized(done) {
                out = r
                done.notifyAll()
            }
        }
        synchronized(done) {
            val deadline = System.nanoTime() + 5_000_000_000L
            while (out == null && System.nanoTime() < deadline) done.wait(100)
        }
        return (out ?: throw NodeCameraException("the camera thread does not answer")).getOrThrow()
    }

    /** Waits until a result of the repeating request satisfies [test]; false after [ms]. */
    private fun await(ms: Long, test: (TotalCaptureResult) -> Boolean): Boolean {
        val deadline = System.nanoTime() + ms * 1_000_000L
        synchronized(results) {
            while (true) {
                if (state != "ready") return false
                latest?.let { if (test(it)) return true }
                val left = (deadline - System.nanoTime()) / 1_000_000L
                if (left <= 0) return false
                results.wait(left)
            }
        }
    }

    // ── NodeCamera ──────────────────────────────────────────────────────────

    override fun state(): NodeCameraState {
        val p = profile.takeIf { mode == "locked" }
        val issues = if (p != null) settleIssues(p, latest) else emptyList()
        return NodeCameraState(
            state = state, mode = mode, settled = p != null && issues.isEmpty() && state == "ready",
            settleIssues = issues, lastError = lastError, cameraId = cameraId,
            stillSize = stillSize?.let { it.width to it.height }, profile = p, controlOp = controlOp,
        )
    }

    /** Where the latest frame is not on the profile yet. */
    private fun settleIssues(p: NodeProfile, r: TotalCaptureResult?): List<String> {
        if (r == null) return listOf("no frame yet")
        val out = ArrayList<String>()
        val frame = NodeFrame(
            0, r.get(CaptureResult.SENSOR_EXPOSURE_TIME), r.get(CaptureResult.SENSOR_SENSITIVITY), r.get(CaptureResult.LENS_FOCUS_DISTANCE),
        )
        // the same tolerances a still is verified with: a camera rounds what it is asked for to its own steps
        if (!NodeProfile.near(p.exposureNs.toDouble(), frame.exposureNs?.toDouble(), NodeProfile.EXPOSURE_TOLERANCE, 0.0)) out += "exposure"
        if (!NodeProfile.near(p.iso.toDouble(), frame.iso?.toDouble(), NodeProfile.ISO_TOLERANCE, 1.0)) out += "iso"
        // a lens that does not move is where it is: nothing to wait for
        if (!p.focusFixed) {
            if (!NodeProfile.near(p.focusDiopters.toDouble(), frame.focusDiopters?.toDouble(), NodeProfile.FOCUS_TOLERANCE, NodeProfile.FOCUS_SLACK_DIOPTERS)) out += "focus"
            if (r.get(CaptureResult.LENS_STATE) == CameraMetadata.LENS_STATE_MOVING) out += "lens moving"
        }
        return out
    }

    override fun capabilities(): JSONObject = JSONObject()
        .put("camera_id", cameraId)
        .put("vendor", CaptureNode.VENDOR)
        .put("sensor_orientation", info.sensorOrientation)
        .put("lens_facing", "back")
        // which of the phone's cameras this is, in words: the mode's screen names it the same
        .put("lens", lens.kind)
        .put("equivalent_focal_mm", lens.equivalentFocalMm?.let { Math.round(it * 10) / 10.0 } ?: JSONObject.NULL)
        .put("manual_sensor", info.manualSensor)
        .put("still_size", stillSize?.let { JSONArray(listOf(it.width, it.height)) } ?: JSONObject.NULL)
        .put("analysis_size", JSONArray(listOf(analysisSize.width, analysisSize.height)))
        .put("jpeg_sizes", JSONArray(info.stillSizes.map { "${it.width}x${it.height}" }))
        .put("iso_range", info.isoRange?.let { JSONArray(listOf(it.lower, it.upper)) } ?: JSONObject.NULL)
        .put("exposure_range_ns", info.exposureRangeNs?.let { JSONArray(listOf(it.lower, it.upper)) } ?: JSONObject.NULL)
        .put("focus_min_diopters", info.maxDiopters.toDouble())
        .put("focus_fixed", controls.focusFixed)

    private fun requireManual() {
        if (state != "ready") throw NodeCameraException("camera is $state" + (lastError?.let { ": $it" } ?: ""))
        controls.refusal()?.let { throw NodeCameraException(it) }
    }

    private inline fun <T> control(name: String, block: () -> T): T {
        synchronized(this) {
            if (controlOp != null) throw NodeCameraException("busy: $controlOp in progress")
            controlOp = name
        }
        try {
            return block()
        } finally {
            controlOp = null
        }
    }

    override fun lock(hint: JSONObject): NodeProfile = control("lock") {
        requireManual()
        val before = profile to mode
        val lossesBefore = losses
        // meter: auto exposure and white balance, and one autofocus run where there is a lens to move
        mode = "metering"
        val metering = Any()
        try {
            onCamera {
                repeat(forLock = true, tag = metering)
                val d = device ?: throw NodeCameraException("camera is closed")
                if (!controls.focusFixed) {
                    val b = d.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW)
                    b.addTarget(yuv.surface)
                    configure(b, forLock = true)
                    b.setTag(metering)
                    b.set(CaptureRequest.CONTROL_AF_TRIGGER, CameraMetadata.CONTROL_AF_TRIGGER_START)
                    session?.capture(b.build(), onRepeating, handler)
                }
            }
        } catch (e: Exception) {
            // whatever the camera threw: back to where it was, and said in the node's words
            mode = modeAsBefore(before.second, lossesBefore)
            runCatching { onCamera { repeat() } }
            throw NodeCameraException("the camera could not meter: ${e.message}")
        }
        val meteringSince = System.nanoTime()
        val balanceBefore = wb
        fun restore(why: String): Nothing {
            profile = before.first
            wb = balanceBefore
            mode = modeAsBefore(before.second, lossesBefore)
            runCatching { onCamera { repeat() } }
            throw NodeCameraException(why)
        }
        if (!controls.focusFixed) {
            val focused = await(AF_WAIT_MS) {
                val af = it.get(CaptureResult.CONTROL_AF_STATE)
                af == CameraMetadata.CONTROL_AF_STATE_FOCUSED_LOCKED || af == CameraMetadata.CONTROL_AF_STATE_NOT_FOCUSED_LOCKED
            }
            if (!focused) restore("autofocus did not finish within $AF_WAIT_MS ms")
        }
        // exposure and white balance are given a moment to converge, on frames of the metering itself (the
        // ones before it were exposed otherwise) and not on its very first: a camera says "converged" of
        // where it stood until it has seen the new light — the torch just lit, the exposure just let go.
        // A scene that never converges is locked as it is.
        await(AE_WAIT_MS) {
            val ae = it.get(CaptureResult.CONTROL_AE_STATE)
            val awb = it.get(CaptureResult.CONTROL_AWB_STATE)
            it.request.tag === metering && System.nanoTime() - meteringSince >= AE_MIN_MS * 1_000_000L &&
                (ae == CameraMetadata.CONTROL_AE_STATE_CONVERGED || ae == CameraMetadata.CONTROL_AE_STATE_FLASH_REQUIRED) &&
                awb == CameraMetadata.CONTROL_AWB_STATE_CONVERGED
        }
        val r = latest?.takeIf { it.request.tag === metering } ?: restore("the camera reports no frame")
        val exposure = r.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: restore("the camera reports no exposure time")
        val iso = r.get(CaptureResult.SENSOR_SENSITIVITY) ?: restore("the camera reports no sensitivity")
        // the white balance as measured, to be set by hand from now on where the camera takes it
        val gains = r.get(CaptureResult.COLOR_CORRECTION_GAINS)
        val transform = r.get(CaptureResult.COLOR_CORRECTION_TRANSFORM)
        val balance = if (manualWb && gains != null && transform != null) gains to transform else null
        val p = try {
            controls.metered(
                exposure, iso, r.get(CaptureResult.LENS_FOCUS_DISTANCE), hint,
                if (balance != null) "manual" else "auto_locked", before.first?.torch ?: false,
                balance?.first?.let { listOf(it.red, it.greenEven, it.greenOdd, it.blue) } ?: emptyList(),
            )
        } catch (e: Exception) {
            restore(e.message ?: "the camera's metering cannot be used")
        }
        wb = balance
        apply(p) { restore(it) }
    }

    override fun profile(patch: JSONObject): NodeProfile = control("profile change") {
        requireManual()
        val next = controls.patched(profile, patch)
        val before = profile to mode
        val lossesBefore = losses
        apply(next) { why ->
            profile = before.first
            mode = modeAsBefore(before.second, lossesBefore)
            runCatching { onCamera { repeat() } }
            throw NodeCameraException(why)
        }
    }

    /**
     * The mode to go back to when a lock or a profile change failed. A lock
     * whose white balance was only frozen does not survive the loss of the
     * camera ([lost]); a change that failed because of that loss must not
     * bring it back.
     */
    private fun modeAsBefore(mode: String, lossesBefore: Int) =
        if (mode == "locked" && wb == null && losses != lossesBefore) "metering" else mode

    /** Makes [p] the profile and waits until the camera is on it. */
    private inline fun apply(p: NodeProfile, restore: (String) -> Nothing): NodeProfile {
        profile = p
        mode = "locked"
        val repeating = try {
            onCamera { repeat() }
        } catch (e: Exception) {
            restore("the camera did not take the profile: ${e.message}")
        }
        if (!repeating) restore("camera is $state" + (lastError?.let { ": $it" } ?: ""))
        if (!await(SETTLE_WAIT_MS) { settleIssues(p, it).isEmpty() }) {
            restore("the camera did not settle on the profile within $SETTLE_WAIT_MS ms: " + settleIssues(p, latest).joinToString(", "))
        }
        return p
    }

    override fun unlock() = control("unlock") {
        mode = "metering"
        if (state == "ready") onCamera { repeat() }
        Unit
    }

    override fun shoot(onExposed: (NodeFrame) -> Unit, onJpeg: (ByteArray, Int, Int) -> Unit, onFailed: (String) -> Unit) {
        val posted = handler.post {
            val d = device
            val s = session
            if (d == null || s == null || state != "ready") {
                onFailed("camera is $state")
                return@post
            }
            val shot = Pending(onJpeg, onFailed)
            pairing.submitted(shot, System.nanoTime())
            // a still the camera says nothing more about, or whose JPEG never comes, must not wait for ever
            val waitMs = JPEG_WAIT_MS + 2 * (profile?.exposureNs ?: 0L) / 1_000_000L
            handler.postDelayed({ end(shot, "the camera delivered no photograph within $waitMs ms", imageMayCome = true) }, waitMs)
            try {
                val b = d.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE)
                b.addTarget(jpeg!!.surface)
                configure(b)
                // sensor-native pixels, no rotation tag: the server turns them by sensor_orientation
                b.set(CaptureRequest.JPEG_ORIENTATION, 0)
                b.set(CaptureRequest.JPEG_QUALITY, JPEG_QUALITY.toByte())
                s.capture(b.build(), object : CameraCaptureSession.CaptureCallback() {
                    override fun onCaptureCompleted(session: CameraCaptureSession, request: CaptureRequest, result: TotalCaptureResult) {
                        // a result that comes after the shot ended (the camera was lost, the node closed) says nothing
                        if (shot.done) return
                        val timestampNs = result.get(CaptureResult.SENSOR_TIMESTAMP) ?: 0L
                        onExposed(
                            NodeFrame(
                                sensorTimestampNs = timestampNs,
                                exposureNs = result.get(CaptureResult.SENSOR_EXPOSURE_TIME),
                                iso = result.get(CaptureResult.SENSOR_SENSITIVITY),
                                focusDiopters = controls.focus(result.get(CaptureResult.LENS_FOCUS_DISTANCE)),
                                physicalCameraId = result.get(CaptureResult.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID),
                            )
                        )
                        deliver(pairing.exposed(shot, timestampNs, System.nanoTime()))
                    }

                    override fun onCaptureFailed(session: CameraCaptureSession, request: CaptureRequest, failure: CaptureFailure) {
                        // the picture may have been taken all the same: its JPEG is then still to come, and is nobody's
                        end(shot, "capture failed (reason ${failure.reason})", imageMayCome = failure.wasImageCaptured())
                    }

                    override fun onCaptureBufferLost(session: CameraCaptureSession, request: CaptureRequest, target: android.view.Surface, frame: Long) {
                        end(shot, "the camera lost the photograph's buffer", imageMayCome = false)
                    }
                }, handler)
            } catch (e: CameraAccessException) {
                end(shot, "capture failed: ${e.message}", imageMayCome = false)
            } catch (e: IllegalStateException) {
                end(shot, "capture failed: the camera session is gone", imageMayCome = false)
            }
        }
        // the camera's thread is gone (the node was closed): the shot still gets its answer
        if (!posted) onFailed("camera is closed")
    }

    /** A still's JPEG arrived: it belongs to the shot whose exposure carries its timestamp. */
    private fun onStillImage(reader: ImageReader) {
        val image = try {
            reader.acquireNextImage()
        } catch (e: IllegalStateException) {
            null
        } ?: return
        val bytes: ByteArray
        val ts = image.timestamp
        val w = image.width
        val h = image.height
        try {
            val buf = image.planes[0].buffer
            bytes = ByteArray(buf.remaining())
            buf.get(bytes)
        } finally {
            image.close()
        }
        deliver(pairing.jpeg(Jpeg(bytes, w, h), ts, System.nanoTime()))
    }

    /** Each shot that now has its JPEG ([StillPairing]) gets it; on the camera thread. */
    private fun deliver(pairs: List<Pair<Pending, Jpeg>>) {
        for ((shot, j) in pairs) {
            if (!shot.done) {
                shot.done = true
                shot.onJpeg(j.bytes, j.width, j.height)
            }
        }
    }

    /** The shot ends without a photograph; on the camera thread. */
    private fun end(shot: Pending, why: String, imageMayCome: Boolean) {
        if (shot.done) return
        pairing.ended(shot, imageMayCome, System.nanoTime())
        shot.done = true
        shot.onFailed(why)
    }

    // ── preview ─────────────────────────────────────────────────────────────

    private fun onPreviewImage(reader: ImageReader) {
        val image = try {
            reader.acquireLatestImage()
        } catch (e: IllegalStateException) {
            null
        } ?: return
        try {
            val now = System.nanoTime()
            if (now - lastPreviewNs < PREVIEW_PERIOD_NS) return
            lastPreviewNs = now
            val out = ByteArrayOutputStream(64 * 1024)
            YuvImage(nv21(image), ImageFormat.NV21, image.width, image.height, null)
                .compressToJpeg(Rect(0, 0, image.width, image.height), PREVIEW_QUALITY, out)
            previewJpeg = ++previewSeq to out.toByteArray()
        } finally {
            image.close()
        }
    }

    /** YUV_420_888 as NV21 (Y, then V and U interleaved), whatever the planes' strides. */
    private fun nv21(image: Image): ByteArray {
        val w = image.width
        val h = image.height
        val out = ByteArray(w * h + 2 * (w / 2) * (h / 2))
        val y = image.planes[0]
        val yBuf = y.buffer
        var pos = 0
        for (row in 0 until h) {
            yBuf.position(row * y.rowStride)
            yBuf.get(out, pos, w)
            pos += w
        }
        val u = image.planes[1]
        val v = image.planes[2]
        val uBuf = u.buffer
        val vBuf = v.buffer
        for (row in 0 until h / 2) {
            for (col in 0 until w / 2) {
                out[pos++] = vBuf.get(row * v.rowStride + col * v.pixelStride)
                out[pos++] = uBuf.get(row * u.rowStride + col * u.pixelStride)
            }
        }
        return out
    }

    override fun preview(): Pair<Long, ByteArray>? = previewJpeg

    // ── a recording ─────────────────────────────────────────────────────────

    /**
     * The encoder's frames carry the sensor's own time only where the camera
     * can be told so (Android 13); before it, a camera that stamps its frames
     * with the boot-time clock hands an encoder surface the monotonic one, and
     * the film could not be joined to the capture results, nor to the rig's
     * clock. Such a phone does not record.
     */
    private val filmable = Build.VERSION.SDK_INT >= 33 || !realtime

    override fun video(): NodeVideo? = if (filmable) videoSide else null

    override fun videoRefusal(): String? = if (filmable) null else TIMEBASE_REFUSAL

    override fun imu(): NodeImu? = imuSource.takeIf { it.sensors.isNotEmpty() }

    private val videoSide = object : NodeVideo {
        override val clock: () -> Long = this@Camera2Node.clock
        override val failure: String? get() = videoLost ?: encoder?.failure
        override val frames: Int get() = encoder?.frames ?: 0
        override val chunks: Int get() = encoder?.chunks ?: 0
        override val physicalIds: List<String> get() = encoder?.physicalIds ?: emptyList()

        override fun open(film: NodeFilm, dir: File, closed: (File) -> Unit): SweepVideoSpec = control("record") {
            requireManual()
            val p = profile?.takeIf { mode == "locked" } ?: throw NodeCameraException("no locked profile")
            val still = stillSize ?: throw NodeCameraException("no still size")
            val choice = try {
                SweepEncoder.choose(chars, film.fps)
            } catch (e: Exception) {
                null
            } ?: throw NodeCameraException("no encoder on this phone takes a video of the sensor's aspect at ${film.fps} fps")
            val enc = encoder ?: SweepEncoder().also { encoder = it }
            videoLost = null
            var why = "it refused every video size"
            for (size in choice.sizes) {
                val setup = try {
                    enc.start(choice, size, film.fps, film.bitrate, film.bitrateMode)
                } catch (e: Exception) {
                    why = "the encoder cannot be set up for ${size.first}x${size.second}: ${e.message}"
                    continue
                }
                if (attach(setup.surface)) {
                    this@Camera2Node.film = film
                    try {
                        enc.begin(dir, film.chunkS, closed)
                    } catch (e: SweepException) {
                        detach()
                        enc.release()
                        throw NodeCameraException(e.message ?: "the encoder cannot film")
                    }
                    return@control spec(setup, film, p, intrinsics())
                }
                why = "it refused a ${size.first}x${size.second} video next to them"
                enc.release()
            }
            throw NodeCameraException("the camera cannot film next to full-size ${still.width}x${still.height} stills: $why")
        }

        override fun start() {
            val enc = encoder ?: throw NodeCameraException("no recording is open")
            if (encoderSurface == null) throw NodeCameraException(failure ?: "the video is not part of the camera's session")
            // the frames from now on, in a new chunk that begins with a key frame asked for now
            val latch = try {
                enc.resume(clock() / 1000)
            } catch (e: SweepException) {
                throw NodeCameraException(e.message ?: "the encoder does not answer")
            }
            val fed = onCamera {
                filming = true
                repeat()
            }
            if (!fed) {
                filming = false
                throw NodeCameraException("camera is $state" + (lastError?.let { ": $it" } ?: ""))
            }
            if (!latch.await(FIRST_FRAME_MS, TimeUnit.MILLISECONDS)) {
                stop()
                throw NodeCameraException("no frame reached the encoder within ${FIRST_FRAME_MS / 1000} s")
            }
            failure?.let { why ->
                // the encoder broke as it began: it is fed no more, and the recording is back where it was
                try {
                    stop()
                } catch (_: NodeCameraException) {
                }
                throw NodeCameraException(why)
            }
        }

        override fun stop() {
            try {
                onCamera {
                    filming = false
                    repeat()
                }
            } finally {
                try {
                    encoder?.pause()
                } catch (e: SweepException) {
                    throw NodeCameraException(e.message ?: "the encoder does not answer")
                }
            }
        }

        override fun close() {
            if (filming) stop()
            try {
                encoder?.end()
            } catch (e: SweepException) {
                throw NodeCameraException(e.message ?: "the encoder does not answer")
            } finally {
                detach()
                film = null
                encoder?.release()
            }
        }
    }

    /**
     * The session again with [enc] next to the preview and the full-size
     * stills; true when the camera took it. Asked first where the camera
     * answers the question without a session. When it does not take it, the
     * session is the stills' alone again.
     */
    private fun attach(enc: Surface): Boolean {
        val configured = CountDownLatch(1)
        var ok = false
        val asked = onCamera {
            val d = device ?: throw NodeCameraException("camera is $state")
            val config = SessionConfiguration(SessionConfiguration.SESSION_REGULAR, outputs(enc), { handler.post(it) },
                object : CameraCaptureSession.StateCallback() {
                    override fun onConfigured(s: CameraCaptureSession) {
                        if (device === d) {
                            session = s
                            encoderSurface = enc
                            ok = repeat()
                        }
                        configured.countDown()
                    }

                    override fun onConfigureFailed(s: CameraCaptureSession) {
                        // the stills' own session again
                        if (device === d) startSession(d)
                        configured.countDown()
                    }
                })
            val supported = try {
                d.isSessionConfigurationSupported(config)
            } catch (e: UnsupportedOperationException) {
                // the camera cannot tell beforehand: the session itself says
                true
            } catch (e: IllegalArgumentException) {
                false
            } catch (e: CameraAccessException) {
                true
            }
            if (supported) d.createCaptureSession(config)
            supported
        }
        if (!asked) return false
        configured.await(SESSION_WAIT_MS, TimeUnit.MILLISECONDS)
        return ok
    }

    /** The session without the encoder: the stills' alone. */
    private fun detach() {
        filming = false
        if (encoderSurface == null) return
        encoderSurface = null
        try {
            onCamera { device?.let { startSession(it) } }
        } catch (e: NodeCameraException) {
            // the camera's thread is gone: the node is closing
        }
    }

    /**
     * The camera's geometry as the phone reports it, for the record answer:
     * the characteristics', and where they lack a value, the first capture
     * result's of the session the film is part of; that result also gives the
     * crop and the modes in force. Called once the session has the encoder.
     * No new result within [RESULT_WAIT_MS]: what only a result gives is null
     * — the newest one there is belongs to the stills' session before.
     */
    private fun intrinsics(): CameraIntrinsics {
        val before = latest
        var fresh: TotalCaptureResult? = null
        val r = if (await(RESULT_WAIT_MS) { (it !== before).also { new -> if (new) fresh = it } }) fresh else null
        fun floats(key: CameraCharacteristics.Key<FloatArray>, res: CaptureResult.Key<FloatArray>) =
            (chars.get(key) ?: r?.get(res))?.toList()
        fun rect(v: Rect?) = v?.let { listOf(it.left, it.top, it.right, it.bottom) }
        val pixels = chars.get(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE)
        val physical = chars.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
        return CameraIntrinsics(
            calibration = floats(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION, CaptureResult.LENS_INTRINSIC_CALIBRATION),
            distortion = floats(CameraCharacteristics.LENS_DISTORTION, CaptureResult.LENS_DISTORTION),
            poseRotation = floats(CameraCharacteristics.LENS_POSE_ROTATION, CaptureResult.LENS_POSE_ROTATION),
            poseTranslation = floats(CameraCharacteristics.LENS_POSE_TRANSLATION, CaptureResult.LENS_POSE_TRANSLATION),
            poseReference = when (chars.get(CameraCharacteristics.LENS_POSE_REFERENCE)) {
                CameraMetadata.LENS_POSE_REFERENCE_PRIMARY_CAMERA -> "primary_camera"
                CameraMetadata.LENS_POSE_REFERENCE_GYROSCOPE -> "gyroscope"
                // LENS_POSE_REFERENCE_UNDEFINED, Android 11
                2 -> "undefined"
                // LENS_POSE_REFERENCE_AUTOMOTIVE, Android 14
                3 -> "automotive"
                else -> null
            },
            pixelArray = pixels?.let { it.width to it.height },
            preCorrectionActiveArray = rect(chars.get(CameraCharacteristics.SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE)),
            activeArrayRect = rect(active),
            physicalSizeMm = physical?.let { it.width to it.height },
            cropRegion = rect(r?.get(CaptureResult.SCALER_CROP_REGION)),
            distortionCorrection = when (r?.get(CaptureResult.DISTORTION_CORRECTION_MODE)) {
                CameraMetadata.DISTORTION_CORRECTION_MODE_OFF -> "off"
                CameraMetadata.DISTORTION_CORRECTION_MODE_FAST -> "fast"
                CameraMetadata.DISTORTION_CORRECTION_MODE_HIGH_QUALITY -> "high_quality"
                else -> null
            },
            videoStabilization = when (r?.get(CaptureResult.CONTROL_VIDEO_STABILIZATION_MODE)) {
                CameraMetadata.CONTROL_VIDEO_STABILIZATION_MODE_OFF -> "off"
                CameraMetadata.CONTROL_VIDEO_STABILIZATION_MODE_ON -> "on"
                // CONTROL_VIDEO_STABILIZATION_MODE_PREVIEW_STABILIZATION, Android 13
                2 -> "preview_stabilization"
                else -> null
            },
        )
    }

    private fun spec(setup: SweepEncoder.Setup, film: NodeFilm, p: NodeProfile, intrinsics: CameraIntrinsics) = SweepVideoSpec(
        cameraId = cameraId,
        timestampSource = SweepFiles.timestampSource(realtime),
        activeArray = active.width() to active.height(),
        size = setup.size,
        fps = film.fps,
        codec = setup.codec,
        encoder = setup.encoder,
        bitrate = setup.bitrate,
        bitrateMode = setup.bitrateMode,
        quality = setup.quality,
        keyFrameIntervalS = SweepEncoder.KEY_FRAME_INTERVAL_S,
        chunkS = film.chunkS,
        sensorOrientation = info.sensorOrientation,
        exposureNs = film.exposureNs?.let { controls.clampExposure(it) } ?: p.exposureNs,
        iso = film.iso?.let { controls.clampIso(it) } ?: p.iso,
        focusDiopters = p.focusDiopters.toDouble(),
        // on unless the camera can switch it off, where the camera has it at all
        ois = !info.hasOisOff && oisModes.any { it == CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_ON },
        intrinsics = intrinsics,
    )

    // ── sensors, extras, device ─────────────────────────────────────────────

    override fun onSensorChanged(event: SensorEvent) {
        if (event.sensor.type == Sensor.TYPE_ROTATION_VECTOR) {
            rotation = event.values.clone()
            rotationMs = System.currentTimeMillis()
        } else if (event.sensor.type == Sensor.TYPE_ACCELEROMETER) {
            accel = event.values.clone()
            accelMs = System.currentTimeMillis()
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}

    /**
     * IP Webcam's layout, as the server's `phone_sensor.py` reads it: the
     * latest rotation vector as `[qx, qy, qz, qw, accuracy]` (device frame to
     * world frame) and the latest accelerometer vector, each with its time.
     */
    override fun sensors(): JSONObject {
        val rv = JSONArray()
        rotation?.let { v ->
            if (v.size >= 3) {
                // phones that give three values leave the fourth to be worked out
                val qw = if (v.size >= 4) v[3] else Math.sqrt((1f - v[0] * v[0] - v[1] * v[1] - v[2] * v[2]).coerceAtLeast(0f).toDouble()).toFloat()
                val accuracy = if (v.size >= 5) v[4] else -1f
                rv.put(JSONArray().put(rotationMs).put(JSONArray(listOf(v[0].toDouble(), v[1].toDouble(), v[2].toDouble(), qw.toDouble(), accuracy.toDouble()))))
            }
        }
        val acc = JSONArray()
        accel?.let { v -> acc.put(JSONArray().put(accelMs).put(JSONArray(listOf(v[0].toDouble(), v[1].toDouble(), v[2].toDouble())))) }
        return JSONObject()
            .put("rot_vector", JSONObject().put("unit", "").put("data", rv))
            .put("accel", JSONObject().put("unit", "m/s²").put("data", acc))
    }

    /**
     * The camera model the app holds, when it was calibrated with this camera
     * at the focus the still was shot at: `live_intrinsics.json` as the core
     * wrote it (fx, fy, cx, cy, dist at `width` x `height`; the still has the
     * same aspect, so it scales). Nothing the server reads today.
     */
    override fun extras(frame: NodeFrame): JSONObject? {
        val file = File(context.filesDir, "live_intrinsics.json")
        if (!file.isFile) return null
        val k = try {
            JSONObject(file.readText())
        } catch (e: Exception) {
            return null
        }
        if (k.optString("camera_id", cameraId) != cameraId) return null
        val at = k.optDouble("focus_diopters", Double.NaN)
        val focus = frame.focusDiopters ?: return null
        if (at.isNaN() || abs(at - focus) > INTRINSICS_FOCUS_TOLERANCE) return null
        return JSONObject().put("intrinsics", k)
    }

    override fun device(): JSONObject {
        val o = JSONObject()
        val battery = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        if (battery != null) {
            val level = battery.getIntExtra(BatteryManager.EXTRA_LEVEL, -1)
            val scale = battery.getIntExtra(BatteryManager.EXTRA_SCALE, -1)
            if (level >= 0 && scale > 0) o.put("battery_pct", level * 100 / scale)
            val status = battery.getIntExtra(BatteryManager.EXTRA_STATUS, -1)
            o.put("charging", status == BatteryManager.BATTERY_STATUS_CHARGING || status == BatteryManager.BATTERY_STATUS_FULL)
            val temp = battery.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE)
            if (temp != Int.MIN_VALUE) o.put("battery_temp_c", temp / 10.0)
        }
        o.put("storage_free_bytes", context.cacheDir.usableSpace)
        return o
    }

    private companion object {
        const val PREVIEW_WIDTH = 640
        const val PREVIEW_QUALITY = 75
        /** At most ten preview frames a second. */
        const val PREVIEW_PERIOD_NS = 100_000_000L
        const val JPEG_QUALITY = 95
        const val AF_WAIT_MS = 4000L
        const val AE_WAIT_MS = 3000L
        /** The least a lock meters for before it takes the exposure for settled. */
        const val AE_MIN_MS = 800L
        const val SETTLE_WAIT_MS = 3000L
        const val REOPEN_DELAY_MS = 1000L
        const val MAX_REOPEN_DELAY_MS = 30_000L
        const val JPEG_WAIT_MS = 10_000L
        /** The intrinsics hold at the focus they were taken at, within this many diopters. */
        const val INTRINSICS_FOCUS_TOLERANCE = 0.1
        const val FIRST_FRAME_MS = 3000L
        const val SESSION_WAIT_MS = 5000L
        /** How long the record answer waits for a result of the session with the encoder, for the camera's geometry. */
        const val RESULT_WAIT_MS = 1000L
        /** The tag of the repeating requests whose frames go into the film. */
        val FILM = Any()
        const val TIMEBASE_REFUSAL = "this phone cannot record: before Android 13 the camera stamps an encoder's frames on another clock than its capture results, and the film could not be timed"

    }
}
