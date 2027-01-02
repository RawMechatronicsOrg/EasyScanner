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
import android.media.MediaFormat
import android.os.BatteryManager
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.PowerManager
import android.util.Log
import android.util.Size
import android.view.Surface
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

/**
 * The phone's camera behind the hosted mode ([HostedCamera]): one Camera2
 * session with a small YUV stream for the preview and a full-resolution JPEG
 * stream for the stills, both in sensor-native orientation — the host turns
 * them by `sensor_orientation` from `/capabilities`.
 *
 * Two modes, as the contract has them. *Metering*: auto focus, exposure and
 * white balance. *Locked*: exposure time, sensitivity and focus distance held
 * at the profile's values and the white balance frozen, so every still of a
 * scan is shot the same; a host locks before it shoots anything it measures.
 *
 * Camera callbacks run on this class's own thread; [lock], [profile] and
 * [shoot] are called from the node's request threads and wait for it.
 *
 * A recording ([video], [HostedRecorder]) adds the input surface of a
 * [FilmEncoder] to the session, next to the preview and the full-size JPEG
 * stream: the stills stay as they are, and while filming the repeating
 * request feeds the encoder too, on the locked profile (its exposure and
 * sensitivity may be the recording's own). A camera that cannot take the
 * encoder next to full-size stills does not record: the stills are not made
 * smaller for it.
 *
 * A live stream ([stream], [HostedStreamer], `docs/STREAM.md`) adds the
 * encoder the same way, set up for a stream, and the camera feeds it only
 * while a host is connected; each frame's capture result and each encoder
 * output go to the stream, and a still the host asks for is taken in one
 * request with the next frame that goes to the encoder. Unlike a recording,
 * a stream runs on Android 12 with a camera that stamps `REALTIME`: the
 * encoder's frames are then on the monotonic clock (`video_timebase`
 * `monotonic`), and the stream pairs them by the offset.
 */
/** The phone's back cameras, for the choice of the one the host gets. */
object HostedCameras {
    /** The setting the choice is kept in; the app's own scans have theirs (`camera_id`). */
    const val PREF = "node_camera_id"

    fun lens(c: CameraCharacteristics, info: CameraInfo): HostedLens {
        val sensor = c.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
        val caps = c.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES) ?: IntArray(0)
        // a camera of several lenses lists the focal lengths of all of them: no one angle of view to name it by
        val logical = CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_LOGICAL_MULTI_CAMERA in caps
        val focal = c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull().takeIf { !logical }
        return HostedLens(
            info.id, HostedLens.equivalentFocalMm(focal, sensor?.width, sensor?.height),
            info.stillSizes.firstOrNull()?.let { it.width to it.height }, focusFixed(c), info.manualSensor, logical, info.exposureByTrial,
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
    fun lenses(mgr: CameraManager): List<HostedLens> = CameraInfo.backCameraIds(mgr).mapNotNull { id ->
        try {
            lens(mgr.getCameraCharacteristics(id), CameraInfo.query(mgr, id, 30, 0))
        } catch (e: Exception) {
            // switched off by a policy, or of a shape the app cannot stream: not one to choose
            null
        }
    }

    /**
     * Why a lock failed when its autofocus run did not end within [waitMs]:
     * the AF state of the lock's latest frame in Camera2's words
     * (`CONTROL_AF_STATE_*`), and how many of its frames came meanwhile.
     */
    fun afTimeout(waitMs: Long, aFrame: Boolean, afState: Int?, frames: Long?): String {
        val state = when (afState) {
            CameraMetadata.CONTROL_AF_STATE_INACTIVE -> "inactive"
            CameraMetadata.CONTROL_AF_STATE_PASSIVE_SCAN -> "passive_scan"
            CameraMetadata.CONTROL_AF_STATE_PASSIVE_FOCUSED -> "passive_focused"
            CameraMetadata.CONTROL_AF_STATE_PASSIVE_UNFOCUSED -> "passive_unfocused"
            CameraMetadata.CONTROL_AF_STATE_ACTIVE_SCAN -> "active_scan"
            CameraMetadata.CONTROL_AF_STATE_FOCUSED_LOCKED -> "focused_locked"
            CameraMetadata.CONTROL_AF_STATE_NOT_FOCUSED_LOCKED -> "not_focused_locked"
            null -> "not reported"
            else -> "$afState"
        }
        val what = if (!aFrame) "no frame of the lock came" else "AF state $state" + (frames?.let { " after $it frames" } ?: "")
        return "autofocus did not finish within $waitMs ms: $what"
    }

    /** The camera the mode uses: the one chosen on its screen, else the main rear camera. */
    fun chosen(context: Context): HostedLens? {
        val saved = androidx.preference.PreferenceManager.getDefaultSharedPreferences(context).getString(PREF, null)
        return HostedLens.choose(saved, lenses(context.getSystemService(CameraManager::class.java)))
    }
}

class HostedCamera2(private val context: Context, private val cameraId: String) : HostedCamera, SensorEventListener {
    private val mgr = context.getSystemService(CameraManager::class.java)
    private val chars = mgr.getCameraCharacteristics(cameraId)
    private val info = CameraInfo.query(mgr, cameraId, 30, 0)
    private val lens = HostedCameras.lens(chars, info)
    /** What a lock sets by hand on this camera, and what it leaves alone. */
    private val controls = HostedControls(
        cameraId, info.manualSensor, info.maxDiopters,
        info.isoRange?.let { it.lower..it.upper }, info.exposureRangeNs?.let { it.lower..it.upper }, lens.focusFixed, info.exposureByTrial,
    )
    private val prefs = androidx.preference.PreferenceManager.getDefaultSharedPreferences(context)
    /**
     * What a camera on trial ([HostedControls.byTrial]) has shown to take by hand; null until it has. Kept beyond this mode, for a
     * camera does not change that, and in the dark it could not be found out; an update of the system asks anew.
     */
    @Volatile private var byHand: HostedControls.ByHand? = HostedControls.ByHand.of(prefs.getString("$BY_HAND$cameraId", null), Build.FINGERPRINT)
    /** While a camera is on trial ([onTrial]): what it stands on is nobody's profile. */
    @Volatile private var trying = false
    /** While a profile that is only frozen is metered anew ([refreeze]): nothing is held then but the lens. */
    @Volatile private var remetering = false
    /** Gets each preview image as it is, on the preview's own thread, while the hosted screen lays the room over it; it is not to be kept. */
    @Volatile var pictures: RoomPictures? = null
    /** Gets each preview image's brightness and colour, while somebody looks ([look]). */
    @Volatile private var looking: ((HostedControls.Look) -> Unit)? = null
    /** What every request carries, as the scan screen's camera has it. */
    private val policy = RequestPolicy.of(info)

    /** The preview stream: the smallest size of the sensor's aspect that is at least [PREVIEW_WIDTH] wide. */
    private val previewSize: Size = info.analysisSizes.filter { it.width >= PREVIEW_WIDTH }.minByOrNull { it.width }
        ?: info.analysisSizes.firstOrNull() ?: Size(640, 480)
    /** The stills' sizes, largest first; the first goes when the camera refuses a session with it. */
    private var stillSizes: List<Size> = info.stillSizes
    @Volatile private var stillSize: Size? = stillSizes.firstOrNull()
    private val yuv = ImageReader.newInstance(previewSize.width, previewSize.height, ImageFormat.YUV_420_888, 2)
    private var jpeg: ImageReader? = stillSize?.let { ImageReader.newInstance(it.width, it.height, ImageFormat.JPEG, 3) }
    // started last of what can fail: a camera that cannot be set up leaves no thread behind
    private val thread = HandlerThread("node-camera").apply { start() }
    private val handler = Handler(thread.looper)
    /**
     * The preview's images are taken and copied here, not on the camera's
     * thread: a copy there held up every capture result behind it, and a
     * stream's frames waited for their results (`docs/LATENCY.md`).
     */
    private val previewImages = HandlerThread("node-preview-yuv").apply { start() }
    /** When the preview was last asked for: with nobody asking, its images are not copied. */
    @Volatile private var previewAskedNs = System.nanoTime()

    @Volatile private var state = "opening"
    @Volatile private var lastError: String? = null
    @Volatile private var mode = "metering"
    @Volatile private var profile: HostedProfile? = null
    @Volatile private var controlOp: String? = null
    @Volatile private var latest: TotalCaptureResult? = null
    /** Bumped with every result of the repeating request: [await] wakes on it. */
    private val results = Object()

    private var device: CameraDevice? = null
    private var session: CameraCaptureSession? = null

    private class Pending(val onJpeg: (ByteArray, Int, Int, String) -> Unit, val onFailed: (String) -> Unit) {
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
    /** What [close] runs once the device is closed, when an open was still to be answered then: the late open runs it; on the camera thread. */
    private var closedThen: (() -> Unit)? = null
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
    /** A camera on trial lists the white balance as something that can be set by hand. */
    private val gainsByTrial = controls.byTrial &&
        chars.get(CameraCharacteristics.CONTROL_AWB_AVAILABLE_MODES)?.contains(CameraMetadata.CONTROL_AWB_MODE_OFF) == true

    private val realtime = chars.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE) == CameraMetadata.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME
    /** The film's place in the session ([FilmSlot]): the one encoder, made with the first film and kept for the next; its set-up; its clocks. */
    private val slot = FilmSlot(SensorHead.clock, realtime) { FilmEncoder() }
    /** The clock of the camera's timestamps: every frame's, every still's. */
    private val clock: () -> Long = slot.cameraClock
    /** The camera's clock, for who shows its pictures, and what the sensors' clock is ahead of it, ns. */
    val pictureClock: () -> Long get() = clock
    val sensorsAheadNs: Long get() = if (realtime) 0L else SensorHead.clock.bootMinusMono()
    private val logical = chars.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES)
        ?.contains(CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_LOGICAL_MULTI_CAMERA) == true

    // ── a recording ────────────────────────────────────────────────────────
    /** The film's encoder ([slot]); null before the first film. */
    private val encoder: FilmEncoder? get() = slot.encoder
    /** Its surface, part of the session while a recording is open. */
    @Volatile private var encoderSurface: Surface? = null
    /** The repeating request feeds the encoder. */
    @Volatile private var filming = false
    /** What the recording films with: its exposure and sensitivity where it has its own. */
    @Volatile private var film: HostedFilm? = null
    /** Why the film can no longer go on, the camera's side of it. */
    @Volatile private var videoLost: String? = null

    // ── a stream ───────────────────────────────────────────────────────────
    /** The open stream's: the film's capture results go to it, and the encoder's outputs. */
    @Volatile private var streamSink: StreamVideoSink? = null
    /** The stream asked to be fed (a host is connected): a camera that comes back feeds it again. */
    @Volatile private var streamFed = false

    /** The preview's JPEGs are compressed on a thread of their own: this one delivers the capture results a lock waits for. */
    private val previewThread = Executors.newSingleThreadExecutor { Thread(it, "node-preview") }
    private val previewJpegs = HostedPreview(PREVIEW_PERIOD_NS, previewThread) { f ->
        val out = ByteArrayOutputStream(64 * 1024)
        YuvImage(f.nv21, ImageFormat.NV21, f.width, f.height, null).compressToJpeg(Rect(0, 0, f.width, f.height), PREVIEW_QUALITY, out)
        out.toByteArray()
    }

    private val sensors = context.getSystemService(SensorManager::class.java)
    /** The process's gyroscope and accelerometer: each recording and each stream reads them through a cursor of its own ([imu]). */
    private val imuSource = SensorHead.imu(context)
    /** The latest readings for `/tilt`. */
    @Volatile private var rotation: HostedTilt.Reading? = null
    @Volatile private var accel: HostedTilt.Reading? = null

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
        yuv.setOnImageAvailableListener({ onPreviewImage(it) }, Handler(previewImages.looper))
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
                    closedThen?.invoke()
                    closedThen = null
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
        // So that lock is gone, and the host is told to lock again (409). A frozen exposure is no better.
        if (mode == "locked" && profile?.frozen != false) mode = "metering"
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
        yuv.setOnImageAvailableListener(null, null)
        // an image may be being copied on the preview's thread: the reader closes there, after it
        if (!Handler(previewImages.looper).post { yuv.close() }) yuv.close()
        previewImages.quitSafely()
        jpeg?.close()
        previewThread.shutdown()
        thread.quitSafely()
    }

    /**
     * Closes the camera; stills on their way fail. [closed] runs once the
     * device's close has run — on the camera thread, at once when that thread
     * is gone — so the camera may pass to another holder then
     * ([SensorHead.lease]); with an open still to be answered, once that open
     * has closed what it opened.
     */
    fun close(closed: (() -> Unit)? = null) {
        sensors.unregisterListener(this)
        // the source is the process's: only this mode's cursors stop
        imuSource.stopAll(this)
        mgr.unregisterAvailabilityCallback(available)
        encoder?.quit()
        val posted = handler.post {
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
            if (openPending) {
                // an open that is still to be answered is answered on this thread: it closes what it opened, says so, then the thread goes
                closedThen = closed
            } else {
                closed?.invoke()
                shutdown()
            }
        }
        // the camera's thread is gone: no device of this camera is open
        if (!posted) closed?.invoke()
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
        enc?.let { FilmSlot.output(it) },
    )

    private fun startSession(d: CameraDevice) {
        try {
            d.createCaptureSession(SessionConfiguration(SessionConfiguration.SESSION_REGULAR, outputs(encoderSurface), { handler.post(it) },
                object : CameraCaptureSession.StateCallback() {
                    override fun onConfigured(s: CameraCaptureSession) {
                        if (device !== d) return
                        session = s
                        // a stream whose host is still connected is fed again by the camera that came back
                        // unless what it films with was only frozen, and went with the session
                        val refeed = streamSink != null && streamFed && encoderSurface != null && mode == "locked"
                        if (refeed) filming = true
                        if (repeat()) {
                            lastError = null
                            state = "ready"
                            reopenDelayMs = REOPEN_DELAY_MS
                            if (refeed) {
                                videoLost = null
                                // the host decodes again from a key frame
                                encoder?.requestSyncFrame()
                            }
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
        val f = film.takeIf { forFilm }
        // the stills keep the lens's geometry, which the intrinsics describe; metering, auto exposure
        // keeps the frames at the pinned rate, so an autofocus run gets as many as in good light
        policy.frame(CaptureRequestSink(b), f?.fps ?: PINNED_FPS)
        val p = profile
        if (mode == "locked" && p != null) {
            if (p.exposureFrozen) {
                b.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_ON)
                b.set(CaptureRequest.CONTROL_AE_LOCK, !remetering)
            } else {
                b.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF)
                // the film's own exposure and sensitivity where the recording has them, at its frame rate
                b.set(CaptureRequest.SENSOR_EXPOSURE_TIME, f?.exposureNs?.let { controls.clampExposure(it) } ?: p.exposureNs)
                b.set(CaptureRequest.SENSOR_SENSITIVITY, f?.iso?.let { controls.clampIso(it) } ?: p.iso)
                if (f != null) b.set(CaptureRequest.SENSOR_FRAME_DURATION, 1_000_000_000L / f.fps)
            }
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
                b.set(CaptureRequest.CONTROL_AWB_LOCK, !remetering)
            }
            b.set(CaptureRequest.FLASH_MODE, if (p.torch) CameraMetadata.FLASH_MODE_TORCH else CameraMetadata.FLASH_MODE_OFF)
        } else {
            b.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_ON)
            b.set(CaptureRequest.CONTROL_AE_LOCK, false)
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
            val f = filmFrame(result, logical, controls::focus) ?: return
            val stream = streamSink
            if (stream != null) stream.result(f) else encoder?.result(f)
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
        val posted = handler.post {
            val r = runCatching(block)
            synchronized(done) {
                out = r
                done.notifyAll()
            }
        }
        if (!posted) throw HostedCameraException("the camera is closed")
        synchronized(done) {
            val deadline = System.nanoTime() + 5_000_000_000L
            while (out == null && System.nanoTime() < deadline) done.wait(100)
        }
        return (out ?: throw HostedCameraException("the camera thread does not answer")).getOrThrow()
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

    // ── HostedCamera ──────────────────────────────────────────────────────────

    override fun state(): HostedCameraState {
        // on trial, or metered anew: not on any profile yet, whatever the requests say
        val said = if (trying || remetering) "metering" else mode
        val p = profile.takeIf { said == "locked" }
        val issues = if (p != null) settleIssues(p, latest) else emptyList()
        return HostedCameraState(
            state = state, mode = said, settled = p != null && issues.isEmpty() && state == "ready",
            settleIssues = issues, lastError = lastError, cameraId = cameraId,
            stillSize = stillSize?.let { it.width to it.height }, profile = p, controlOp = controlOp,
        )
    }

    /** Where the latest frame is not on the profile yet. */
    private fun settleIssues(p: HostedProfile, r: TotalCaptureResult?): List<String> {
        if (r == null) return listOf("no frame yet")
        val out = ArrayList<String>()
        val frame = HostedFrame(
            0, r.get(CaptureResult.SENSOR_EXPOSURE_TIME), r.get(CaptureResult.SENSOR_SENSITIVITY), r.get(CaptureResult.LENS_FOCUS_DISTANCE),
        )
        // the same tolerances a still is verified with: a camera rounds what it is asked for to its own steps
        out += controls.exposureIssues(p, frame)
        if (p.exposureFrozen && r.get(CaptureResult.CONTROL_AE_STATE) != CameraMetadata.CONTROL_AE_STATE_LOCKED) out += "exposure not frozen yet"
        // a lens that does not move is where it is: nothing to wait for
        if (!p.focusFixed) {
            if (!HostedProfile.near(p.focusDiopters.toDouble(), frame.focusDiopters?.toDouble(), HostedProfile.FOCUS_TOLERANCE, HostedProfile.FOCUS_SLACK_DIOPTERS)) out += "focus"
            if (r.get(CaptureResult.LENS_STATE) == CameraMetadata.LENS_STATE_MOVING) out += "lens moving"
        }
        return out
    }

    override fun capabilities(): JSONObject = JSONObject()
        .put("camera_id", cameraId)
        .put("sensor_orientation", info.sensorOrientation)
        .put("lens_facing", "back")
        // which of the phone's cameras this is, in words: the mode's screen names it the same
        .put("lens", lens.kind)
        .put("equivalent_focal_mm", lens.equivalentFocalMm?.let { Math.round(it * 10) / 10.0 } ?: JSONObject.NULL)
        .put("manual_sensor", info.manualSensor)
        .put("exposure_by_trial", controls.byTrial)
        .put("exposure_by_hand", if (controls.byTrial) byHand?.exposure ?: JSONObject.NULL else info.manualSensor)
        .put("still_size", stillSize?.let { JSONArray(listOf(it.width, it.height)) } ?: JSONObject.NULL)
        .put("still_sizes", JSONArray(info.stillSizes.map { JSONArray(listOf(it.width, it.height)) }))
        .put("preview_size", JSONArray(listOf(previewSize.width, previewSize.height)))
        .put("iso_range", info.isoRange?.let { JSONArray(listOf(it.lower, it.upper)) } ?: JSONObject.NULL)
        .put("exposure_range_ns", info.exposureRangeNs?.let { JSONArray(listOf(it.lower, it.upper)) } ?: JSONObject.NULL)
        .put("focus_min_diopters", info.maxDiopters.toDouble())
        .put("focus_fixed", controls.focusFixed)

    private fun requireManual() {
        if (state != "ready") throw HostedCameraException("camera is $state" + (lastError?.let { ": $it" } ?: ""))
        controls.refusal()?.let { throw HostedCameraException(it) }
    }

    private inline fun <T> control(name: String, block: () -> T): T {
        synchronized(this) {
            if (controlOp != null) throw HostedCameraException("busy: $controlOp in progress")
            controlOp = name
        }
        try {
            return block()
        } finally {
            controlOp = null
        }
    }

    /** The phone's own screen does not change the profile under a stream either ([HostedApi] refuses the host). */
    private fun notStreaming() {
        if (streamSink != null) throw HostedCameraException("a stream is open: the profile cannot change until it is closed")
    }

    override fun lock(hint: JSONObject): HostedProfile = control("lock") {
        notStreaming()
        requireManual()
        // refused before it meters: a frozen exposure let go would not come back
        if (controls.byTrial && byHand?.exposure == false && wantsExposure(hint)) throw HostedCameraException(HostedControls.FROZEN.format(cameraId))
        lockOnce(hint)
    }

    private fun wantsExposure(o: JSONObject) = o.has("exposure_ns") || o.has("iso")

    private fun lockOnce(hint: JSONObject): HostedProfile {
        val before = profile to mode
        val lossesBefore = losses
        // meter: auto exposure and white balance, and one autofocus run where there is a lens to move
        mode = "metering"
        val metering = Any()
        try {
            onCamera {
                repeat(forLock = true, tag = metering)
                val d = device ?: throw HostedCameraException("camera is closed")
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
            throw HostedCameraException("the camera could not meter: ${e.message}")
        }
        val meteringSince = System.nanoTime()
        val balanceBefore = wb
        fun restore(why: String): Nothing {
            profile = before.first
            wb = balanceBefore
            mode = modeAsBefore(before.second, lossesBefore)
            runCatching { onCamera { repeat() } }
            throw HostedCameraException(why)
        }
        if (!controls.focusFixed) {
            // the first frame of the metering, for how many came while the autofocus ran
            var firstFrame: Long? = null
            val focused = await(AF_WAIT_MS) {
                if (it.request.tag === metering && firstFrame == null) firstFrame = it.frameNumber
                val af = it.get(CaptureResult.CONTROL_AF_STATE)
                af == CameraMetadata.CONTROL_AF_STATE_FOCUSED_LOCKED || af == CameraMetadata.CONTROL_AF_STATE_NOT_FOCUSED_LOCKED
            }
            if (!focused) {
                val r = latest?.takeIf { it.request.tag === metering }
                val frames = firstFrame?.let { first -> r?.let { it.frameNumber - first + 1 } }
                restore(HostedCameras.afTimeout(AF_WAIT_MS, r != null, r?.get(CaptureResult.CONTROL_AF_STATE), frames))
            }
        }
        converge(metering, meteringSince)
        val r = latest?.takeIf { it.request.tag === metering } ?: restore("the camera reports no frame")
        val exposure = r.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: restore("the camera reports no exposure time")
        val iso = r.get(CaptureResult.SENSOR_SENSITIVITY) ?: restore("the camera reports no sensitivity")
        // the white balance as measured, to be set by hand from now on where the camera takes it
        val gains = r.get(CaptureResult.COLOR_CORRECTION_GAINS)
        val transform = r.get(CaptureResult.COLOR_CORRECTION_TRANSFORM)
        val balance = if ((manualWb || gainsByTrial && byHand?.gains != false) && gains != null && transform != null) gains to transform else null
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
        if (!controls.byTrial) return apply(p) { restore(it) }
        val hand = byHand ?: onTrial(p)
        if (state != "ready" || losses != lossesBefore) restore("the camera was lost while it was tried")
        if (hand?.gains != true) wb = null
        // by hand only what the pictures have borne out; the rest is metered once more, for the trial has moved it, and frozen
        val held = p.copy(
            exposureMode = if (hand?.exposure == true) "manual" else "auto_locked",
            wbMode = if (wb != null) "manual" else "auto_locked", wbGains = if (wb != null) p.wbGains else emptyList(),
        )
        if (held.exposureFrozen && wantsExposure(hint)) restore(HostedControls.FROZEN.format(cameraId))
        return if (held.frozen) refreeze(held) { restore(it) } else apply(held) { restore(it) }
    }

    /**
     * Exposure and white balance are given a moment to converge, on frames of the metering itself ([tag]; the
     * ones before it were exposed otherwise) and not on its very first: a camera says "converged" of
     * where it stood until it has seen the new light — the torch just lit, the exposure just let go.
     * A scene that never converges is locked as it is. What is set by hand ([exposure], [colour] false) does not converge.
     */
    private fun converge(tag: Any, since: Long, exposure: Boolean = true, colour: Boolean = true) = await(AE_WAIT_MS) {
        val ae = it.get(CaptureResult.CONTROL_AE_STATE)
        val awb = it.get(CaptureResult.CONTROL_AWB_STATE)
        it.request.tag === tag && System.nanoTime() - since >= AE_MIN_MS * 1_000_000L &&
            (!exposure || ae == CameraMetadata.CONTROL_AE_STATE_CONVERGED || ae == CameraMetadata.CONTROL_AE_STATE_FLASH_REQUIRED) &&
            (!colour || awb == CameraMetadata.CONTROL_AWB_STATE_CONVERGED)
    }

    /**
     * What a camera on trial ([HostedControls.byTrial]) takes by hand, seen in its own preview: [HostedControls.Trial], the first of
     * it once more, and a picture with more red and blue. Null where the pictures cannot tell, or did not come: it is tried again at the next lock.
     */
    private fun onTrial(p: HostedProfile): HostedControls.ByHand? {
        val t = controls.trial(p)
        val balance = wb
        // it says itself that it did not do it: that is believed, but not kept
        var admits = false
        fun seen(q: HostedProfile): HostedControls.Look? {
            if (admits || state != "ready") return null
            apply(q) {
                val open = settleIssues(q, latest)
                admits = state == "ready" && open.isNotEmpty() && open.all { it == "exposure" || it == "iso" }
                return null
            }
            return look()
        }
        trying = true
        val found = try {
            val bright = seen(t.bright)
            val lessIso = seen(t.lessIso)
            val again = seen(t.bright)
            // the colours last and together with another exposure: the Galaxy M31 lets them alone while nothing else changes
            val lessTime = seen(t.lessTime)
            val redder = balance?.let {
                wb = it.first.let { g -> RggbChannelVector(g.red * TRIAL_GAIN, g.greenEven, g.greenOdd, g.blue * TRIAL_GAIN) } to it.second
                seen(t.bright)
            }
            HostedControls.byHand(bright, lessIso, lessTime, redder, again).also {
                Log.i(TAG, "camera $cameraId on trial: $bright; ISO/4 $lessIso; again $again; time/4 $lessTime; redder $redder: $it")
            }
        } finally {
            wb = balance
            trying = false
        }
        if (admits) return HostedControls.ByHand(exposure = false, gains = false)
        if (found != null) {
            byHand = found
            prefs.edit().putString("$BY_HAND$cameraId", found.kept(Build.FINGERPRINT)).apply()
        }
        return found
    }

    /** The preview as it is now, over some images; null when none come. */
    private fun look(): HostedControls.Look? {
        val got = ArrayList<HostedControls.Look>()
        val enough = CountDownLatch(LOOK_SKIPS + LOOK_FRAMES)
        looking = { synchronized(got) { got += it }; enough.countDown() }
        try {
            if (!enough.await(LOOK_WAIT_MS, TimeUnit.MILLISECONDS)) return null
        } finally {
            looking = null
        }
        // the first ones were on their way already
        val some = synchronized(got) { got.drop(LOOK_SKIPS) }
        return HostedControls.Look(some.map { it.y }.average(), some.map { it.u }.average(), some.map { it.v }.average(), some.map { it.burnt }.average())
    }

    /**
     * Makes [p] the profile where something of it is only frozen: metered anew in this session, the lens where [p] has it, then
     * frozen. The profile says what the metering came to.
     */
    private inline fun refreeze(p: HostedProfile, restore: (String) -> Nothing): HostedProfile {
        val metering = Any()
        val frozen = Any()
        var result: TotalCaptureResult? = null
        profile = p
        mode = "locked"
        remetering = true
        try {
            val since = System.nanoTime()
            if (onCamera { repeat(tag = metering) }) {
                converge(metering, since, exposure = p.exposureFrozen, colour = wb == null)
                remetering = false
                // frozen first, then read: the light may have moved on between the last metering and the lock
                if (onCamera { repeat(tag = frozen) }) await(SETTLE_WAIT_MS) {
                    val there = it.request.tag === frozen && (!p.exposureFrozen || it.get(CaptureResult.CONTROL_AE_STATE) == CameraMetadata.CONTROL_AE_STATE_LOCKED)
                    if (there) result = it
                    there
                }
            }
        } catch (e: HostedCameraException) {
            // said below
        } finally {
            remetering = false
        }
        val r = result
        if (r == null) restore("the camera could not meter")
        val now = if (!p.exposureFrozen) p else p.copy(
            exposureNs = r.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: p.exposureNs, iso = r.get(CaptureResult.SENSOR_SENSITIVITY) ?: p.iso,
        )
        return apply(now) { restore(it) }
    }

    override fun profile(patch: JSONObject): HostedProfile = control("profile change") {
        notStreaming()
        requireManual()
        val next = controls.patched(profile, patch)
        val before = profile to mode
        val lossesBefore = losses
        fun restore(why: String): Nothing {
            profile = before.first
            mode = modeAsBefore(before.second, lossesBefore)
            runCatching { onCamera { repeat() } }
            throw HostedCameraException(why)
        }
        if (controls.byTrial && byHand?.exposure != true && !next.exposureFrozen) {
            restore(if (byHand == null) "camera $cameraId promises no manual exposure: POST /lock first, in the light, to find out" else HostedControls.FROZEN.format(cameraId))
        }
        // a white balance that is frozen stays so under another exposure
        if (next.exposureFrozen) refreeze(next) { restore(it) } else apply(next) { restore(it) }
    }

    /**
     * The mode to go back to when a lock or a profile change failed. A lock
     * whose white balance was only frozen does not survive the loss of the
     * camera ([lost]); a change that failed because of that loss must not
     * bring it back. A frozen exposure is let go by the metering of the lock that failed.
     */
    private fun modeAsBefore(mode: String, lossesBefore: Int) =
        if (mode == "locked" && (profile?.exposureFrozen == true || profile?.frozen != false && losses != lossesBefore)) "metering" else mode

    /** Back to metering, from a profile that was only frozen and whose session is gone. */
    private fun unfreeze() {
        mode = "metering"
        runCatching { onCamera { repeat() } }
    }

    /** Makes [p] the profile and waits until the camera is on it. */
    private inline fun apply(p: HostedProfile, restore: (String) -> Nothing): HostedProfile {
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
        notStreaming()
        mode = "metering"
        if (state == "ready") onCamera { repeat() }
        Unit
    }

    override fun shoot(onExposed: (HostedFrame) -> Unit, onJpeg: (ByteArray, Int, Int) -> Unit, onFailed: (String) -> Unit) =
        still(forStream = false, onExposed, { bytes, w, h, _ -> onJpeg(bytes, w, h) }, onFailed)

    override fun shootPaired(onExposed: (HostedFrame) -> Unit, onJpeg: (ByteArray, Int, Int, String?) -> Unit, onFailed: (String) -> Unit) =
        still(forStream = false, onExposed, { bytes, w, h, paired -> onJpeg(bytes, w, h, paired) }, onFailed)

    /**
     * One still on the locked profile: a hosted shot on its own, or
     * ([forStream]) a stream's, in one request with the next frame that goes
     * to the encoder, so the still and that frame have the same time; that
     * frame's result goes to the stream like every film frame's.
     */
    private fun still(
        forStream: Boolean, onExposed: (HostedFrame) -> Unit, onJpeg: (ByteArray, Int, Int, String) -> Unit, onFailed: (String) -> Unit,
    ) {
        val posted = handler.post {
            val d = device
            val s = session
            if (d == null || s == null || state != "ready") {
                onFailed("camera is $state")
                return@post
            }
            val enc = encoderSurface?.takeIf { forStream && filming }
            if (forStream && enc == null) {
                onFailed(videoLost ?: "the camera does not feed the stream")
                return@post
            }
            val shot = Pending(onJpeg, onFailed)
            pairing.submitted(shot, System.nanoTime())
            // a still the camera says nothing more about, or whose JPEG never comes, must not wait for ever
            val waitMs = JPEG_WAIT_MS + 2 * (profile?.exposureNs ?: 0L) / 1_000_000L
            handler.postDelayed({ end(shot, "the camera delivered no photograph within $waitMs ms", imageMayCome = true) }, waitMs)
            try {
                val b = d.createCaptureRequest(if (enc != null) CameraDevice.TEMPLATE_VIDEO_SNAPSHOT else CameraDevice.TEMPLATE_STILL_CAPTURE)
                if (enc != null) {
                    // the frame the encoder gets with it, as the repeating request's: the preview's too
                    b.addTarget(yuv.surface)
                    b.addTarget(enc)
                    b.setTag(FILM)
                }
                b.addTarget(jpeg!!.surface)
                configure(b, forFilm = enc != null)
                // sensor-native pixels, no rotation tag: the host turns them by sensor_orientation
                RequestPolicy.jpeg(CaptureRequestSink(b))
                s.capture(b.build(), object : CameraCaptureSession.CaptureCallback() {
                    override fun onCaptureCompleted(session: CameraCaptureSession, request: CaptureRequest, result: TotalCaptureResult) {
                        // the frame's result, for the stream's pairing, whatever became of the still
                        if (enc != null) filmFrame(result, logical, controls::focus)?.let { streamSink?.result(it) }
                        // a result that comes after the shot ended (the camera was lost, the node closed) says nothing
                        if (shot.done) return
                        val timestampNs = result.get(CaptureResult.SENSOR_TIMESTAMP) ?: 0L
                        onExposed(
                            HostedFrame(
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
                // a camera that stamps its JPEGs is paired by time from the first one on; else only by order
                shot.onJpeg(j.bytes, j.width, j.height, if (pairing.sameClock) "timestamp" else "order")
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

    /** On the preview's own thread ([previewImages]). */
    private fun onPreviewImage(reader: ImageReader) {
        val image = try {
            reader.acquireLatestImage()
        } catch (e: IllegalStateException) {
            null
        } ?: return
        try {
            looking?.invoke(means(image))
            pictures?.offer(image)
            val now = System.nanoTime()
            // nobody looks (no /preview, the hosted screen not shown): the image goes back uncopied
            if (now - previewAskedNs > PREVIEW_IDLE_NS) return
            // copied here when a JPEG is wanted, compressed on the JPEG's thread
            previewJpegs.offer(now) { HostedPreview.Frame(nv21(image), image.width, image.height) }
        } finally {
            image.close()
        }
    }

    /** The image's brightness and colour, by every eighth pixel both ways. */
    private fun means(image: Image): HostedControls.Look {
        var burnt = 0
        val m = DoubleArray(3) { i ->
            val p = image.planes[i]
            val w = if (i == 0) image.width else image.width / 2
            val h = if (i == 0) image.height else image.height / 2
            var sum = 0L
            var n = 0
            for (row in 0 until h step 8) for (col in 0 until w step 8) {
                val v = p.buffer.get(row * p.rowStride + col * p.pixelStride).toInt() and 0xff
                sum += v
                if (i == 0 && v >= BURNT) burnt++
                n++
            }
            sum.toDouble() / n
        }
        val n = ((image.width + 7) / 8) * ((image.height + 7) / 8)
        return HostedControls.Look(m[0], m[1], m[2], burnt.toDouble() / n)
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

    override fun preview(): Pair<Long, ByteArray>? {
        val now = System.nanoTime()
        val idle = now - previewAskedNs > PREVIEW_IDLE_NS
        previewAskedNs = now
        // nobody looked for a while: the JPEG kept is old, and a new one is on its way
        if (idle) previewJpegs.forget()
        return previewJpegs.latest
    }

    // ── a recording ─────────────────────────────────────────────────────────

    /**
     * The encoder's frames carry the sensor's own time only where the camera
     * can be told so (Android 13); before it, a camera that stamps its frames
     * with the boot-time clock hands an encoder surface the monotonic one, and
     * the film could not be joined to the capture results, nor to the host's
     * clock. Such a phone does not record.
     */
    private val filmable = !slot.monotonic

    override fun video(): HostedVideo? = if (filmable) videoSide else null

    override fun videoRefusal(): String? = if (filmable) null else TIMEBASE_REFUSAL

    /**
     * A cursor of its own for each caller, over the calibrated and the
     * uncalibrated sensors where the phone has them: a recording and a
     * stream each get every sample, whoever else drains (R6).
     */
    override fun imu(): HostedImu? = imuSource.cursor(ImuSource.ALL_KINDS, owner = this).takeIf { it.sensors.isNotEmpty() }

    /**
     * Why this camera cannot stream: it cannot be locked, or no encoder takes
     * a video of the sensor's aspect. Worked out once.
     */
    private val streamRefusalText: String? by lazy {
        controls.refusal() ?: try {
            if (FilmEncoder.choose(chars, 30) == null) "no encoder on this phone takes a video of the sensor's aspect" else null
        } catch (e: Exception) {
            "the phone's encoders cannot be listed: ${e.message ?: e.javaClass.simpleName}"
        }
    }

    override fun stream(): HostedStreamVideo? = if (streamRefusalText == null) streamSide else null

    override fun streamRefusal(): String? = streamRefusalText

    private val videoSide = object : HostedVideo {
        override val clock: () -> Long = this@HostedCamera2.clock
        override val failure: String? get() = videoLost ?: encoder?.failure
        override val frames: Int get() = encoder?.frames ?: 0
        override val chunks: Int get() = encoder?.chunks ?: 0
        override val physicalIds: List<String> get() = encoder?.physicalIds ?: emptyList()

        override fun bootMinusMonoNs(): Long = SensorHead.clock.bootMinusMono()

        override fun open(film: HostedFilm, dir: File, closed: (File) -> Unit): FilmSpec = control("record") {
            requireManual()
            encoderFree()
            val p = profile?.takeIf { mode == "locked" } ?: throw HostedCameraException("no locked profile")
            val still = stillSize ?: throw HostedCameraException("no still size")
            val choice = try {
                FilmEncoder.choose(chars, film.fps)
            } catch (e: Exception) {
                null
            } ?: throw HostedCameraException("no encoder on this phone takes a video of the sensor's aspect at ${film.fps} fps")
            videoLost = null
            val setup = try {
                slot.start(choice.sizes, { enc, size -> enc.start(choice, size, film.fps, film.bitrate, film.bitrateMode) }, { attach(it.surface) }, FilmEncoder::release)
            } catch (e: FilmSlot.Refused) {
                throw HostedCameraException("the camera cannot film next to full-size ${still.width}x${still.height} stills: ${e.why}")
            }
            val enc = slot.encoder!!
            this@HostedCamera2.film = film
            try {
                enc.begin(dir, film.chunkS, closed)
            } catch (e: FilmException) {
                this@HostedCamera2.film = null
                detach()
                enc.release()
                throw HostedCameraException(e.message ?: "the encoder cannot film")
            }
            spec(setup, film, p, geometry())
        }

        override fun start() {
            val enc = encoder ?: throw HostedCameraException("no recording is open")
            if (encoderSurface == null) throw HostedCameraException(failure ?: "the video is not part of the camera's session")
            // the frames from now on, in a new chunk that begins with a key frame asked for now
            val latch = try {
                enc.resume(clock() / 1000)
            } catch (e: FilmException) {
                throw HostedCameraException(e.message ?: "the encoder does not answer")
            }
            val fed = onCamera {
                filming = true
                repeat()
            }
            if (!fed) {
                filming = false
                throw HostedCameraException("camera is $state" + (lastError?.let { ": $it" } ?: ""))
            }
            if (!latch.await(FIRST_FRAME_MS, TimeUnit.MILLISECONDS)) {
                stop()
                throw HostedCameraException("no frame reached the encoder within ${FIRST_FRAME_MS / 1000} s")
            }
            failure?.let { why ->
                // the encoder broke as it began: it is fed no more, and the recording is back where it was
                try {
                    stop()
                } catch (_: HostedCameraException) {
                }
                throw HostedCameraException(why)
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
                } catch (e: FilmException) {
                    throw HostedCameraException(e.message ?: "the encoder does not answer")
                }
            }
        }

        override fun close() {
            if (filming) stop()
            try {
                encoder?.end()
            } catch (e: FilmException) {
                throw HostedCameraException(e.message ?: "the encoder does not answer")
            } finally {
                detach()
                film = null
                encoder?.release()
            }
        }
    }

    /**
     * The camera has one encoder: a recording and a stream never share it.
     * Starting it for one would release it under the other ([FilmEncoder.start]).
     */
    private fun encoderFree() {
        if (streamSink != null || film != null || encoderSurface != null) {
            throw HostedCameraException("the encoder is taken: a recording or a stream is open; close it first")
        }
    }

    private val streamSide = object : HostedStreamVideo {
        override val clock: () -> Long = this@HostedCamera2.clock
        override val videoTimebase: String = slot.videoTimebase
        override val failure: String? get() = videoLost ?: encoder?.failure
        override val device get() = CaptureDevice(Build.MANUFACTURER, Build.MODEL, Build.VERSION.SDK_INT, null, AppSettings.phoneNumber(context))

        override fun bootMinusMonoNs(): Long = SensorHead.clock.bootMinusMono()

        override fun open(film: StreamFilm, sink: StreamVideoSink): StreamVideoSpec = control("stream") {
            requireManual()
            val p = profile?.takeIf { mode == "locked" } ?: throw HostedCameraException("no locked profile")
            val still = stillSize ?: throw HostedCameraException("no still size")
            val mimes = when (film.codec) {
                "hevc" -> listOf(MediaFormat.MIMETYPE_VIDEO_HEVC)
                "avc" -> listOf(MediaFormat.MIMETYPE_VIDEO_AVC)
                else -> listOf(MediaFormat.MIMETYPE_VIDEO_HEVC, MediaFormat.MIMETYPE_VIDEO_AVC)
            }
            val choice = try {
                FilmEncoder.choose(chars, film.fps, maxLongSide = film.maxLongSide, mimes = mimes)
            } catch (e: Exception) {
                null
            } ?: throw HostedCameraException("no ${film.codec?.let { "$it " } ?: ""}encoder on this phone takes a video of the sensor's aspect at ${film.fps} fps and at most ${film.maxLongSide} px long")
            encoderFree()
            videoLost = null
            val live = FilmEncoder.Live(film.keyFrameS, film.lowLatency, film.encoderKeys)
            val setup = try {
                slot.start(choice.sizes, { enc, size -> enc.start(choice, size, film.fps, film.bitrate ?: FilmVideo.streamBitrate(size, film.fps), film.bitrateMode, live) }, { attach(it.surface) }, FilmEncoder::release)
            } catch (e: FilmSlot.Refused) {
                // the stills' session is a new one too
                if (p.frozen) unfreeze()
                throw HostedCameraException("the camera cannot stream next to full-size ${still.width}x${still.height} stills: ${e.why}")
            }
            val enc = slot.encoder!!
            // the session is a new one: what was only frozen in the last is metered and frozen again
            val held = if (!p.frozen) p else refreeze(p) { why ->
                detach()
                enc.release()
                unfreeze()
                throw HostedCameraException("the exposure could not be held for the stream: $why")
            }
            if (held.exposureFrozen && held.exposureNs > 1_000_000_000L / film.fps) {
                detach()
                enc.release()
                unfreeze()
                throw HostedCameraException("the camera meters ${held.exposureNs / 1_000_000} ms, which does not fit a frame at ${film.fps} fps: more light, or fewer frames")
            }
            val asFilm = HostedFilm(film.fps, setup.bitrate, film.bitrateMode, 0.0, film.exposureNs, film.iso)
            this@HostedCamera2.film = asFilm
            streamSink = sink
            try {
                enc.stream(sink)
            } catch (e: FilmException) {
                streamSink = null
                this@HostedCamera2.film = null
                detach()
                enc.release()
                throw HostedCameraException(e.message ?: "the encoder cannot stream")
            }
            val spec = spec(setup, asFilm, held, geometry()).copy(keyFrameIntervalS = film.keyFrameS)
            StreamVideoSpec(spec, setup.prependHeader, setup.lowLatency, engineCamera(held))
        }

        override fun color(): JSONObject? = encoder?.outputFormat?.let(CameraBlock::color)

        override fun feed(on: Boolean) {
            streamFed = on
            if (on && encoderSurface == null) throw HostedCameraException(failure ?: "the video is not part of the camera's session")
            // the camera went, and what was only frozen with it: fed now it would film with whatever it meters
            if (on && mode != "locked") throw HostedCameraException("the camera was lost, and its lock with it: close the stream, lock again and open another")
            val fed = onCamera {
                filming = on
                repeat()
            }
            if (on && !fed) {
                filming = false
                throw HostedCameraException("camera is $state" + (lastError?.let { ": $it" } ?: ""))
            }
            // fed again: a camera lost before is not why the video stops any more
            if (on) videoLost = null
        }

        override fun keyFrame() {
            encoder?.requestSyncFrame()
        }

        override fun still(onExposed: (HostedFrame) -> Unit, onJpeg: (ByteArray, Int, Int, String) -> Unit, onFailed: (String) -> Unit) {
            this@HostedCamera2.still(forStream = true, onExposed, onJpeg, onFailed)
        }

        override fun close() {
            try {
                feed(false)
            } catch (_: HostedCameraException) {
                // the camera is gone: nothing feeds the encoder
            }
            streamSink = null
            try {
                encoder?.unstream()
            } catch (_: FilmException) {
            } finally {
                detach()
                film = null
                encoder?.release()
            }
        }

        override fun calibrationFiles(): JSONObject {
            val o = JSONObject()
            for (name in CaptureFiles.CALIBRATION_FILES) {
                val f = File(context.filesDir, name)
                if (!f.isFile) continue
                try {
                    o.put(name, JSONObject(f.readText()))
                } catch (e: Exception) {
                    // a file that is not a JSON object is not sent
                }
            }
            return o
        }

        override fun keepCalibration(name: String, content: JSONObject?) {
            if (name !in CaptureFiles.CALIBRATION_FILES) return
            if (content == null) File(context.filesDir, name).delete()
            else FilmFiles.writeAtomically(context.filesDir, name, content.toString())
        }
    }

    /** The `camera` section of the engine configuration the app's own engine would get for this camera ([AppSettings.nativeConfig]), on [p]. */
    private fun engineCamera(p: HostedProfile): JSONObject = JSONObject().apply {
        put("id", cameraId)
        info.guess?.let { g ->
            put("guess", JSONObject().apply {
                put("fx", g.fx); put("fy", g.fy); put("cx", g.cx); put("cy", g.cy)
                put("dist", JSONArray(g.dist.toList()))
                put("width", g.width); put("height", g.height)
            })
        }
        // locked: the lens stands where the profile has it
        put("focus_diopters", p.focusDiopters.toDouble())
        put("timestamp_source", SensorClock.timestampSource(realtime))
    }

    /**
     * The session again with [enc] next to the preview and the full-size
     * stills; true when the camera took it. Asked first where the camera
     * answers the question without a session. When it does not take it, or
     * does not answer within [SESSION_WAIT_MS], the session is the stills'
     * alone again: a session the camera configures after the wait gave up is
     * closed, so it never holds the encoder the caller lets go (which would
     * leave [encoderFree] refusing for good).
     */
    private fun attach(enc: Surface): Boolean {
        val configured = CountDownLatch(1)
        var ok = false
        /** The camera's answer or the wait's end, whichever comes first, decides. */
        val decided = AtomicBoolean(false)
        val asked = onCamera {
            val d = device ?: throw HostedCameraException("camera is $state")
            val config = SessionConfiguration(SessionConfiguration.SESSION_REGULAR, outputs(enc), { handler.post(it) },
                object : CameraCaptureSession.StateCallback() {
                    override fun onConfigured(s: CameraCaptureSession) {
                        if (!decided.compareAndSet(false, true)) {
                            // too late: the caller has let the encoder go; the stills' own session again
                            s.close()
                            if (device === d) startSession(d)
                            return
                        }
                        if (device === d) {
                            session = s
                            encoderSurface = enc
                            ok = repeat()
                        }
                        configured.countDown()
                    }

                    override fun onConfigureFailed(s: CameraCaptureSession) {
                        decided.set(true)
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
        if (!configured.await(SESSION_WAIT_MS, TimeUnit.MILLISECONDS)) {
            // given up: a session configured from now on is closed
            if (decided.compareAndSet(false, true)) return false
            // the camera answered just now: its answer stands
            configured.await(SESSION_WAIT_MS, TimeUnit.MILLISECONDS)
        }
        return ok
    }

    /** The session without the encoder: the stills' alone. */
    private fun detach() {
        filming = false
        if (encoderSurface == null) return
        encoderSurface = null
        // what was only frozen goes with the session
        if (mode == "locked" && profile?.frozen == true) mode = "metering"
        try {
            onCamera { device?.let { startSession(it) } }
        } catch (e: HostedCameraException) {
            // the camera's thread is gone: the node is closing
        }
    }

    /**
     * The camera's geometry as the phone reports it, for the camera block:
     * the characteristics', and where they lack a value, the first capture
     * result's of the session the film is part of; that result also gives the
     * crop and the modes in force. Called once the session has the encoder.
     * No new result within [RESULT_WAIT_MS]: what only a result gives is null
     * — the newest one there is belongs to the stills' session before.
     */
    private fun geometry(): CameraGeometry {
        val before = latest
        var fresh: TotalCaptureResult? = null
        val r = if (await(RESULT_WAIT_MS) { (it !== before).also { new -> if (new) fresh = it } }) fresh else null
        // the film's requests ask for distortion correction and stabilisation off where the camera offers it ([configure])
        return cameraGeometry(chars, r)
    }

    /** The film's part of the camera block ([CameraBlock.spec]), on the locked profile [p]: the film's own exposure and sensitivity where it has them. */
    private fun spec(setup: FilmEncoder.Setup, film: HostedFilm, p: HostedProfile, geometry: CameraGeometry) = CameraBlock.spec(
        info, chars, setup, film.fps, FilmEncoder.KEY_FRAME_INTERVAL_S, film.chunkS,
        exposureNs = film.exposureNs?.let { controls.clampExposure(it) } ?: p.exposureNs,
        iso = film.iso?.let { controls.clampIso(it) } ?: p.iso,
        focusDiopters = p.focusDiopters.toDouble(),
        geometry = geometry,
    )

    // ── tilt, calibration, device ──────────────────────────────────────────

    override fun onSensorChanged(event: SensorEvent) {
        // the event's own time is CLOCK_BOOTTIME, the IMU files' clock; when it arrived, on the same clock
        val reading = HostedTilt.Reading(event.values.clone(), event.timestamp, SensorHead.clock.boot())
        if (event.sensor.type == Sensor.TYPE_ROTATION_VECTOR) rotation = reading
        else if (event.sensor.type == Sensor.TYPE_ACCELEROMETER) accel = reading
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}

    override fun tilt(): JSONObject = HostedTilt.json(rotation, accel, SensorHead.clock.boot())

    /**
     * The camera model the app holds for this camera: `live_intrinsics.json`
     * as the calibration screen wrote it (fx, fy, cx, cy, dist at `width` x
     * `height`; a still has the same aspect, so it scales).
     */
    override fun calibration(): JSONObject? {
        val file = File(context.filesDir, INTRINSICS_FILE)
        if (!file.isFile) return null
        return try {
            HostedCalibration.block(file.readText(), cameraId)
        } catch (e: java.io.IOException) {
            null
        }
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
        thermal()?.let { o.put("thermal", it) }
        o.put("storage_free_bytes", context.cacheDir.usableSpace)
        return o
    }

    /** Android's thermal status in words; null where the phone does not give it. */
    private fun thermal(): String? = when (context.getSystemService(PowerManager::class.java)?.currentThermalStatus) {
        PowerManager.THERMAL_STATUS_NONE -> "none"
        PowerManager.THERMAL_STATUS_LIGHT -> "light"
        PowerManager.THERMAL_STATUS_MODERATE -> "moderate"
        PowerManager.THERMAL_STATUS_SEVERE -> "severe"
        PowerManager.THERMAL_STATUS_CRITICAL -> "critical"
        PowerManager.THERMAL_STATUS_EMERGENCY -> "emergency"
        PowerManager.THERMAL_STATUS_SHUTDOWN -> "shutdown"
        else -> null
    }

    private companion object {
        /** The calibration screen's camera model (the core's `INTRINSICS_FILE`). */
        const val INTRINSICS_FILE = "live_intrinsics.json"
        const val PREVIEW_WIDTH = 640
        const val PREVIEW_QUALITY = 75
        /** At most ten preview frames a second. */
        const val PREVIEW_PERIOD_NS = 100_000_000L
        /** No preview asked for in this long: its images are not copied until it is again. */
        const val PREVIEW_IDLE_NS = 2_000_000_000L
        /**
         * The frame rate auto exposure is held to where no film sets one: a
         * recording's and a stream's default, so a lock meters an exposure a
         * film at that rate can take.
         */
        const val PINNED_FPS = 30
        const val AF_WAIT_MS = 4000L
        const val AE_WAIT_MS = 3000L
        /** The least a lock meters for before it takes the exposure for settled. */
        const val AE_MIN_MS = 800L
        const val SETTLE_WAIT_MS = 3000L
        /** By how much the red and the blue of a white balance on trial are off the metered one: more than a metering wavers. */
        const val TRIAL_GAIN = 1.25f
        /** A pixel of the preview that is as bright as it gets. */
        const val BURNT = 250
        const val TAG = "EasyScanner"
        /** How many previews a look at the picture passes over, and how many it takes, and how long it waits for them. */
        const val LOOK_SKIPS = 4
        const val LOOK_FRAMES = 4
        const val LOOK_WAIT_MS = 2000L
        /** The setting that keeps what a camera on trial has shown, with its id. */
        const val BY_HAND = "exposure_by_hand_"
        const val REOPEN_DELAY_MS = 1000L
        const val MAX_REOPEN_DELAY_MS = 30_000L
        const val JPEG_WAIT_MS = 10_000L
        const val FIRST_FRAME_MS = 3000L
        const val SESSION_WAIT_MS = 5000L
        /** How long the record answer waits for a result of the session with the encoder, for the camera's geometry. */
        const val RESULT_WAIT_MS = 1000L
        /** The tag of the repeating requests whose frames go into the film. */
        val FILM = Any()
        const val TIMEBASE_REFUSAL = "this phone cannot record: before Android 13 the camera stamps an encoder's frames on another clock than its capture results, and the film could not be timed"

    }
}
