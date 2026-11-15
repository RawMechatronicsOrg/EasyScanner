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
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.camera2.params.SessionConfiguration
import android.media.Image
import android.media.ImageReader
import android.os.BatteryManager
import android.os.Handler
import android.os.HandlerThread
import android.util.Size
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.File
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
 */
class Camera2Node(private val context: Context, private val cameraId: String) : NodeCamera, SensorEventListener {
    private val mgr = context.getSystemService(CameraManager::class.java)
    private val chars = mgr.getCameraCharacteristics(cameraId)
    private val info = CameraInfo.query(mgr, cameraId, 30, 0)
    private val thread = HandlerThread("node-camera").apply { start() }
    private val handler = Handler(thread.looper)

    /** The preview stream: the smallest size of the sensor's aspect that is at least [PREVIEW_WIDTH] wide. */
    private val analysisSize: Size = info.analysisSizes.filter { it.width >= PREVIEW_WIDTH }.minByOrNull { it.width }
        ?: info.analysisSizes.firstOrNull() ?: Size(640, 480)
    private val stillSize: Size? = info.stillSizes.firstOrNull()
    private val yuv = ImageReader.newInstance(analysisSize.width, analysisSize.height, ImageFormat.YUV_420_888, 2)
    private val jpeg = stillSize?.let { ImageReader.newInstance(it.width, it.height, ImageFormat.JPEG, 3) }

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
        var timestampNs = 0L
        var done = false
    }

    /** Stills that were exposed and whose JPEG has not arrived, oldest first; on the camera thread. */
    private val pending = ArrayList<Pending>()

    private class Jpeg(val timestampNs: Long, val bytes: ByteArray, val width: Int, val height: Int)

    /** JPEGs that arrived before their still's result did, oldest first; on the camera thread. */
    private val early = ArrayList<Jpeg>()
    /** This camera's JPEGs carry their still's sensor timestamp (seen once, it holds). */
    private var sameClock = false

    @Volatile private var previewJpeg: Pair<Long, ByteArray>? = null
    private var previewSeq = 0L
    private var lastPreviewNs = 0L

    private val sensors = context.getSystemService(SensorManager::class.java)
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
        if (jpeg == null) {
            fail("this camera offers no photo size with the preview's aspect")
            return
        }
        yuv.setOnImageAvailableListener({ onPreviewImage(it) }, handler)
        jpeg.setOnImageAvailableListener({ onStillImage(it) }, handler)
        handler.post {
            try {
                mgr.openCamera(cameraId, object : CameraDevice.StateCallback() {
                    override fun onOpened(d: CameraDevice) {
                        device = d
                        startSession(d)
                    }

                    override fun onDisconnected(d: CameraDevice) {
                        d.close()
                        device = null
                        fail("the camera was taken by another app")
                    }

                    override fun onError(d: CameraDevice, error: Int) {
                        d.close()
                        device = null
                        fail("camera device error $error")
                    }
                }, handler)
            } catch (e: CameraAccessException) {
                fail("the camera cannot be opened: ${e.message}")
            } catch (e: SecurityException) {
                fail("no camera permission")
            }
        }
    }

    /** Closes the camera; stills on their way fail. */
    fun close() {
        sensors.unregisterListener(this)
        handler.post {
            state = "closed"
            for (p in pending) if (!p.done) p.onFailed("the camera was closed")
            pending.clear()
            try {
                session?.close()
                device?.close()
            } catch (_: Exception) {
            }
            session = null
            device = null
            yuv.close()
            jpeg?.close()
            thread.quitSafely()
        }
        synchronized(results) { results.notifyAll() }
    }

    private fun fail(why: String) {
        state = "error"
        lastError = why
        synchronized(results) { results.notifyAll() }
    }

    private fun startSession(d: CameraDevice) {
        val outputs = listOf(OutputConfiguration(yuv.surface), OutputConfiguration(jpeg!!.surface))
        try {
            d.createCaptureSession(SessionConfiguration(SessionConfiguration.SESSION_REGULAR, outputs, { handler.post(it) },
                object : CameraCaptureSession.StateCallback() {
                    override fun onConfigured(s: CameraCaptureSession) {
                        session = s
                        if (repeat()) {
                            lastError = null
                            state = "ready"
                        }
                    }

                    override fun onConfigureFailed(s: CameraCaptureSession) = fail("the camera refused the stream configuration")
                }))
        } catch (e: CameraAccessException) {
            fail("the camera session cannot be created: ${e.message}")
        }
    }

    // ── requests ────────────────────────────────────────────────────────────

    /** What both the repeating request and a still carry: the mode's focus, exposure and white balance. */
    private fun configure(b: CaptureRequest.Builder, autoFocus: Boolean = false) {
        b.set(CaptureRequest.CONTROL_MODE, CameraMetadata.CONTROL_MODE_AUTO)
        if (info.hasOisOff) b.set(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE, CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_OFF)
        if (info.hasStabilizationOff) b.set(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE, CameraMetadata.CONTROL_VIDEO_STABILIZATION_MODE_OFF)
        val p = profile
        if (mode == "locked" && p != null) {
            b.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF)
            b.set(CaptureRequest.SENSOR_EXPOSURE_TIME, p.exposureNs)
            b.set(CaptureRequest.SENSOR_SENSITIVITY, p.iso)
            b.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_OFF)
            b.set(CaptureRequest.LENS_FOCUS_DISTANCE, p.focusDiopters)
            // the white balance stays where the metering left it
            b.set(CaptureRequest.CONTROL_AWB_MODE, CameraMetadata.CONTROL_AWB_MODE_AUTO)
            b.set(CaptureRequest.CONTROL_AWB_LOCK, true)
            b.set(CaptureRequest.FLASH_MODE, if (p.torch) CameraMetadata.FLASH_MODE_TORCH else CameraMetadata.FLASH_MODE_OFF)
        } else {
            b.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_ON)
            b.set(
                CaptureRequest.CONTROL_AF_MODE,
                if (autoFocus) CameraMetadata.CONTROL_AF_MODE_AUTO else CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_PICTURE,
            )
            b.set(CaptureRequest.CONTROL_AWB_MODE, CameraMetadata.CONTROL_AWB_MODE_AUTO)
            b.set(CaptureRequest.CONTROL_AWB_LOCK, false)
            b.set(CaptureRequest.FLASH_MODE, CameraMetadata.FLASH_MODE_OFF)
        }
    }

    private val onRepeating = object : CameraCaptureSession.CaptureCallback() {
        override fun onCaptureCompleted(s: CameraCaptureSession, request: CaptureRequest, result: TotalCaptureResult) {
            latest = result
            synchronized(results) { results.notifyAll() }
        }
    }

    /** (Re)starts the repeating preview request with the current mode; on the camera thread. False when it could not. */
    private fun repeat(autoFocus: Boolean = false): Boolean {
        val d = device ?: return false
        val s = session ?: return false
        return try {
            val b = d.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW)
            b.addTarget(yuv.surface)
            configure(b, autoFocus)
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
        r.get(CaptureResult.SENSOR_EXPOSURE_TIME)?.let { if (abs(it - p.exposureNs) > p.exposureNs * 0.02) out += "exposure" }
        r.get(CaptureResult.SENSOR_SENSITIVITY)?.let { if (it != p.iso) out += "iso" }
        r.get(CaptureResult.LENS_FOCUS_DISTANCE)?.let { if (abs(it - p.focusDiopters) > 0.05f) out += "focus" }
        if (r.get(CaptureResult.LENS_STATE) == CameraMetadata.LENS_STATE_MOVING) out += "lens moving"
        return out
    }

    override fun capabilities(): JSONObject = JSONObject()
        .put("camera_id", cameraId)
        .put("vendor", CaptureNode.VENDOR)
        .put("sensor_orientation", info.sensorOrientation)
        .put("lens_facing", "back")
        .put("manual_sensor", info.manualSensor)
        .put("still_size", stillSize?.let { JSONArray(listOf(it.width, it.height)) } ?: JSONObject.NULL)
        .put("analysis_size", JSONArray(listOf(analysisSize.width, analysisSize.height)))
        .put("jpeg_sizes", JSONArray(info.stillSizes.map { "${it.width}x${it.height}" }))
        .put("iso_range", info.isoRange?.let { JSONArray(listOf(it.lower, it.upper)) } ?: JSONObject.NULL)
        .put("exposure_range_ns", info.exposureRangeNs?.let { JSONArray(listOf(it.lower, it.upper)) } ?: JSONObject.NULL)
        .put("focus_min_diopters", info.maxDiopters.toDouble())

    private fun requireManual() {
        if (state != "ready") throw NodeCameraException("camera is $state" + (lastError?.let { ": $it" } ?: ""))
        if (!info.manualSensor || !info.manualFocus) throw NodeCameraException("camera $cameraId has no manual exposure and focus control")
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
        // meter: auto exposure and white balance, one autofocus run
        mode = "metering"
        onCamera {
            repeat(autoFocus = true)
            val d = device ?: throw NodeCameraException("camera is closed")
            val b = d.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW)
            b.addTarget(yuv.surface)
            configure(b, autoFocus = true)
            b.set(CaptureRequest.CONTROL_AF_TRIGGER, CameraMetadata.CONTROL_AF_TRIGGER_START)
            session?.capture(b.build(), onRepeating, handler)
        }
        fun restore(why: String): Nothing {
            profile = before.first
            mode = before.second
            runCatching { onCamera { repeat() } }
            throw NodeCameraException(why)
        }
        val focused = await(AF_WAIT_MS) {
            val af = it.get(CaptureResult.CONTROL_AF_STATE)
            af == CameraMetadata.CONTROL_AF_STATE_FOCUSED_LOCKED || af == CameraMetadata.CONTROL_AF_STATE_NOT_FOCUSED_LOCKED
        }
        if (!focused) restore("autofocus did not finish within $AF_WAIT_MS ms")
        // exposure and white balance are given a moment to converge; a scene that never does is locked as it is
        await(AE_WAIT_MS) {
            val ae = it.get(CaptureResult.CONTROL_AE_STATE)
            val awb = it.get(CaptureResult.CONTROL_AWB_STATE)
            (ae == CameraMetadata.CONTROL_AE_STATE_CONVERGED || ae == CameraMetadata.CONTROL_AE_STATE_FLASH_REQUIRED) &&
                awb == CameraMetadata.CONTROL_AWB_STATE_CONVERGED
        }
        val r = latest ?: restore("the camera reports no frame")
        var exposure = r.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: restore("the camera reports no exposure time")
        var iso = r.get(CaptureResult.SENSOR_SENSITIVITY) ?: restore("the camera reports no sensitivity")
        val focus = r.get(CaptureResult.LENS_FOCUS_DISTANCE) ?: restore("the camera reports no focus distance")
        // one of the two may be fixed beforehand; the other follows so that the picture is as bright
        if (hint.has("iso") && hint.has("exposure_ns")) restore("give iso or exposure_ns, not both")
        if (hint.has("iso")) {
            val want = clampIso(hint.optInt("iso", iso))
            exposure = clampExposure(exposure * iso / want)
            iso = want
        } else if (hint.has("exposure_ns")) {
            val want = clampExposure(hint.optLong("exposure_ns", exposure))
            iso = clampIso((exposure * iso / want).toInt())
            exposure = want
        }
        apply(NodeProfile(exposure, iso, focus, "auto_locked", before.first?.torch ?: false)) { restore(it) }
    }

    override fun profile(patch: JSONObject): NodeProfile = control("profile change") {
        requireManual()
        val unknown = patch.keys().asSequence().filter { it !in PROFILE_KEYS }.toList()
        if (unknown.isNotEmpty()) throw NodeCameraException("unknown profile keys: $unknown")
        val base = profile
            ?: if (patch.has("exposure_ns") && patch.has("iso") && patch.has("focus_diopters")) NodeProfile(0, 0, 0f, "auto_locked", false)
            else throw NodeCameraException("no profile yet: send exposure_ns, iso and focus_diopters, or POST /lock")
        val next = base.copy(
            exposureNs = clampExposure(patch.optLong("exposure_ns", base.exposureNs)),
            iso = clampIso(patch.optInt("iso", base.iso)),
            focusDiopters = patch.optDouble("focus_diopters", base.focusDiopters.toDouble()).toFloat().coerceIn(0f, info.maxDiopters),
            torch = patch.optBoolean("torch", base.torch),
        )
        val before = profile to mode
        apply(next) { why ->
            profile = before.first
            mode = before.second
            runCatching { onCamera { repeat() } }
            throw NodeCameraException(why)
        }
    }

    /** Makes [p] the profile and waits until the camera is on it. */
    private inline fun apply(p: NodeProfile, restore: (String) -> Nothing): NodeProfile {
        profile = p
        mode = "locked"
        if (!onCamera { repeat() }) restore("camera is $state" + (lastError?.let { ": $it" } ?: ""))
        if (!await(SETTLE_WAIT_MS) { settleIssues(p, it).isEmpty() }) {
            restore("the camera did not settle on the profile within $SETTLE_WAIT_MS ms: " + settleIssues(p, latest).joinToString(", "))
        }
        return p
    }

    private fun clampIso(v: Int) = info.isoRange?.let { v.coerceIn(it.lower, it.upper) } ?: v
    private fun clampExposure(v: Long) = info.exposureRangeNs?.let { v.coerceIn(it.lower, it.upper) } ?: v

    override fun unlock() = control("unlock") {
        mode = "metering"
        if (state == "ready") onCamera { repeat() }
        Unit
    }

    override fun shoot(onExposed: (NodeFrame) -> Unit, onJpeg: (ByteArray, Int, Int) -> Unit, onFailed: (String) -> Unit) {
        handler.post {
            val d = device
            val s = session
            if (d == null || s == null || state != "ready") {
                onFailed("camera is $state")
                return@post
            }
            val shot = Pending(onJpeg, onFailed)
            try {
                val b = d.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE)
                b.addTarget(jpeg!!.surface)
                configure(b)
                // sensor-native pixels, no rotation tag: the server turns them by sensor_orientation
                b.set(CaptureRequest.JPEG_ORIENTATION, 0)
                b.set(CaptureRequest.JPEG_QUALITY, JPEG_QUALITY.toByte())
                s.capture(b.build(), object : CameraCaptureSession.CaptureCallback() {
                    override fun onCaptureCompleted(session: CameraCaptureSession, request: CaptureRequest, result: TotalCaptureResult) {
                        shot.timestampNs = result.get(CaptureResult.SENSOR_TIMESTAMP) ?: 0L
                        pending += shot
                        onExposed(
                            NodeFrame(
                                sensorTimestampNs = shot.timestampNs,
                                exposureNs = result.get(CaptureResult.SENSOR_EXPOSURE_TIME),
                                iso = result.get(CaptureResult.SENSOR_SENSITIVITY),
                                focusDiopters = result.get(CaptureResult.LENS_FOCUS_DISTANCE),
                                physicalCameraId = result.get(CaptureResult.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID),
                            )
                        )
                        pair()
                        // a JPEG that never comes must not leave the shot waiting for ever
                        handler.postDelayed({
                            if (!shot.done) {
                                shot.done = true
                                pending -= shot
                                shot.onFailed("the camera delivered no JPEG within $JPEG_WAIT_MS ms")
                            }
                        }, JPEG_WAIT_MS)
                    }

                    override fun onCaptureFailed(session: CameraCaptureSession, request: CaptureRequest, failure: CaptureFailure) {
                        if (!shot.done) {
                            shot.done = true
                            pending -= shot
                            onFailed("capture failed (reason ${failure.reason})")
                        }
                    }
                }, handler)
            } catch (e: CameraAccessException) {
                onFailed("capture failed: ${e.message}")
            } catch (e: IllegalStateException) {
                onFailed("capture failed: the camera session is gone")
            }
        }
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
        early += Jpeg(ts, bytes, w, h)
        // a camera cannot have more stills on their way than this; older ones belong to shots that gave up
        while (early.size > 4) early.removeAt(0)
        pair()
    }

    /**
     * Gives each JPEG to its shot: the one whose exposure carries the JPEG's
     * timestamp. A JPEG may arrive before its still's result or after it, so
     * this runs on both. A camera whose JPEGs carry another clock than its
     * results delivers them in the order the stills were taken: oldest to
     * oldest then.
     */
    private fun pair() {
        val byTime = early.iterator()
        while (byTime.hasNext()) {
            val j = byTime.next()
            val shot = pending.firstOrNull { it.timestampNs == j.timestampNs } ?: continue
            byTime.remove()
            sameClock = true
            deliver(shot, j)
        }
        // only on a camera that has never matched by time: there, a JPEG without its shot is a late one of a shot that gave up
        while (!sameClock && early.isNotEmpty() && pending.isNotEmpty()) {
            deliver(pending[0], early.removeAt(0))
        }
    }

    private fun deliver(shot: Pending, j: Jpeg) {
        pending -= shot
        if (!shot.done) {
            shot.done = true
            shot.onJpeg(j.bytes, j.width, j.height)
        }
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
        const val SETTLE_WAIT_MS = 3000L
        const val JPEG_WAIT_MS = 10_000L
        /** The intrinsics hold at the focus they were taken at, within this many diopters. */
        const val INTRINSICS_FOCUS_TOLERANCE = 0.1
        val PROFILE_KEYS = setOf("exposure_ns", "iso", "focus_diopters", "torch")
    }
}
