package com.rawmechatronics.easyscanner

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.hardware.camera2.CameraCharacteristics
import android.media.ImageReader
import android.net.wifi.WifiManager
import android.os.BatteryManager
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.os.PowerManager
import android.util.Log
import android.util.Size
import org.json.JSONObject
import java.io.File
import java.io.IOException

/**
 * The scan screen with its engine on a PC (`docs/STREAM.md`, "Phone-led";
 * Settings → Advanced → Engine). The camera's frames go to a hardware
 * encoder that films the analysis stream beside it, in the same requests (a
 * device capture's film path, [CaptureFilm]), and from it, each paired
 * with its capture result, to the PC at [host]:[port] ([StreamClient]); the
 * engine there is [engine], which the screen drives as it drives its own.
 * No engine runs on the phone: the analysis frames are only taken and let
 * go ([frames], [dropFrames]), the camera needs them at the film's size.
 * The PC writes the capture of the stream; the phone writes none.
 *
 * Opened once per screen, on the camera and size it first opens with
 * ([key]); the encoder is set up off the main thread. Closed with the
 * screen: the stream ends with `END`.
 */
class PhoneLed(
    private val ctx: Context,
    val host: String,
    val port: Int,
    listener: FrameProcessor.Listener,
    private val imu: ImuSource,
) {
    private val main = Handler(Looper.getMainLooper())
    /**
     * The stream's own IMU cursor (gyroscope and accelerometer, 200 Hz): the
     * uplink drains it, so a local engine's scan cursor on the same source
     * keeps its samples ([ImuSource]).
     */
    private val imuCursor = imu.cursor(listOf(ImuSource.KIND_GYRO, ImuSource.KIND_ACCEL), owner = this)
    /** The stream is open and wants the sensors: [resumeImu] listens again only then. */
    @Volatile private var imuOpen = false
    val engine = RemoteEngine(listener, { main.post(it) }, imuCursor, keep = ::keep, device = ::device)
    private val frameThread = HandlerThread("es-frames").apply { start() }
    /** The analysis frames' thread. */
    val frames = Handler(frameThread.looper)
    /** The analysis frames, let go as they come: the engine is the PC's. */
    val dropFrames = ImageReader.OnImageAvailableListener { r ->
        try {
            r.acquireLatestImage()?.close()
        } catch (_: IllegalStateException) {
            // the reader closed with a session rebuild
        }
    }

    /** What the stream films: another camera, size or frame rate needs another stream (a new screen). */
    data class Key(val cameraId: String, val size: Size, val fps: Int)

    /** What the open stream films; null before [open]. */
    var key: Key? = null
        private set
    private val lock = Any()
    @Volatile private var encoder: FilmEncoder? = null
    @Volatile private var film: CaptureFilm? = null
    private var closed = false
    /** The Wi-Fi kept awake and quick while the stream runs, as the hosted mode keeps it (the screen may dim, the radio must not doze). */
    private val wifiLock = ctx.applicationContext.getSystemService(WifiManager::class.java)
        ?.createWifiLock(WifiManager.WIFI_MODE_FULL_LOW_LATENCY, "easyscanner:phone-led")?.apply { setReferenceCounted(false) }

    /** The first of [info]'s analysis sizes an encoder of this phone films at [fps]; null when none does. */
    fun size(info: CameraInfo, chars: CameraCharacteristics, fps: Int): Size? = info.analysisSizes.firstOrNull { s ->
        try {
            FilmEncoder.choose(chars, fps, s.width to s.height) != null
        } catch (e: Exception) {
            false
        }
    }

    /**
     * The stream opens on [camera], filming [info]'s camera at [size]: the
     * encoder is set up and joins the camera's session, then the phone's
     * `HELLO` and the connection. A `STILL` has the app's calibration where
     * it holds at the still's focus, as a device capture's line has. A
     * stream that cannot be set up is closed for the screen
     * ([RemoteEngine.link]) with why.
     */
    fun open(camera: CameraController, info: CameraInfo, chars: CameraCharacteristics, size: Size, st: AppSettings) {
        if (key != null) return
        key = Key(info.id, size, st.targetFps)
        try {
            wifiLock?.acquire()
        } catch (e: RuntimeException) {
            Log.w(TAG, "no Wi-Fi lock", e)
        }
        val version = installedVersion(ctx)
        Thread({
            try {
                start(camera, info, chars, size, st, version)
            } catch (e: Exception) {
                Log.w(TAG, "the stream to the PC cannot be set up", e)
                engine.cannotOpen("the stream cannot be set up: ${e.message ?: e.javaClass.simpleName}")
            }
        }, "phone-led-open").start()
    }

    private fun start(camera: CameraController, info: CameraInfo, chars: CameraCharacteristics, size: Size, st: AppSettings, version: String) {
        // no PC to connect to: nothing is set up for it
        StreamClient.refusal(host, port)?.let { throw IOException(it) }
        val fps = st.targetFps
        val wh = size.width to size.height
        val choice = FilmEncoder.choose(chars, fps, wh) ?: throw IOException("no encoder on this phone takes ${size.width}x${size.height} at $fps fps")
        val enc = FilmEncoder()
        // the encoder, its codec and its input surface go with whatever below fails: only once the camera has its film is it the film's
        try {
            val setup = enc.start(choice, wh, fps, FilmVideo.streamBitrate(wh, fps), FilmFiles.MODE_VBR, FilmEncoder.Live(KEY_FRAME_S, lowLatency = true))
            // before Android 13 a REALTIME camera hands an encoder the monotonic clock (docs/STREAM.md, "Android 12")
            val clock = SensorClock.phone
            val monotonic = clock.monotonicFilm(info.timestampRealtime)
            val cameraClock = clock.cameraClock(info.timestampRealtime)
            val bootMinusMono = clock.bootMinusMono()
            val streamId = StreamProtocol.newStreamId()
            // made for each connection: a PC that started again gets the calibrations kept since
            val hello = { StreamProtocol.phoneHello(streamId, version, RemoteEngine.ACCEPTS, hello(info, chars, setup, st, version, monotonic, bootMinusMono)) }
            val video = RemoteEngine.Video(
                cameraClock, fps, setup.codec, if (monotonic) bootMinusMono else null,
                keyFrame = { enc.requestSyncFrame() },
                bootMinusMono = clock::bootMinusMono,
                failure = { film?.refusal ?: enc.failure },
                exposureNs = {
                    val now = AppSettings.load(ctx)
                    if (now.manualExposure && info.manualSensor) now.exposureUs * 1000L else 0L
                },
                // read at each still: the PC's engine may have saved another since (CALIBRATION, keep)
                calibration = {
                    File(ctx.filesDir, CaptureFiles.CALIBRATION_FILES[0]).takeIf { it.isFile }?.let { HostedCalibration.block(it.readText(), info.id) }
                },
            )
            if (st.imu.wanted) {
                imuOpen = true
                if (!closed) imuCursor.listen(ImuSource.REQUESTED_HZ)
            }
            val session = engine.open(streamId, hello, video)
            // the address was checked above: from here on a failure closes the open stream (RemoteEngine.cannotOpen)
            val client = StreamClient(session, host, port)
            enc.stream(engine)
            // the stream goes on across a sleep with the new offset (docs/STREAM.md, "Clocks"): no monotonic offset for the camera to refuse it by
            val f = CaptureFilm(
                enc, setup.surface, info.id, size.width, size.height,
                ptsClock = clock.filmClock(info.timestampRealtime), cameraClock = cameraClock,
                results = engine::result,
            )
            synchronized(lock) {
                if (closed) {
                    // the screen went meanwhile: its release has ended the stream
                    enc.quit()
                    return
                }
                encoder = enc
                film = f
                camera.setFilm(f)
                client.start()
            }
        } catch (e: Exception) {
            enc.quit()
            throw e
        }
    }

    /**
     * The phone's `HELLO` beyond the keys every one has (`docs/STREAM.md`,
     * "HELLO"): the device, the encoder, the clocks, the camera block as at
     * the open (the focus the screen locks later goes in its `CONFIG`s), the
     * IMU header, the engine's camera and the calibration files as they are
     * now (it is made again for each connection).
     */
    private fun hello(info: CameraInfo, chars: CameraCharacteristics, setup: FilmEncoder.Setup, st: AppSettings, version: String, monotonic: Boolean, bootMinusMono: Long): JSONObject {
        val ts = FilmFiles.timestampSource(info.timestampRealtime)
        val device = JSONObject().put("platform", "android").put("manufacturer", Build.MANUFACTURER).put("model", Build.MODEL)
            .put("sdk", Build.VERSION.SDK_INT).put("app_version", version)
            .apply { st.phoneNumber?.let { put("phone_number", it) } }
        val video = JSONObject().put("encoder", setup.encoder).put("prepend_header_requested", setup.prependHeader).put("low_latency", setup.lowLatency)
        val clocks = JSONObject().put("timestamp_source", ts).put("video_timebase", if (monotonic) "monotonic" else "sensor")
            .put("boot_minus_mono_ns", bootMinusMono)
        val imuHeader = imu.sensors.takeIf { st.imu.wanted && it.isNotEmpty() }?.let { sensors ->
            JSONObject(ImuFiles.header(1, ImuSource.REQUESTED_HZ, ts, bootMinusMono, sensors, 0)).apply {
                remove("chunk")
                remove("dropped")
            }
        }
        val calibration = JSONObject()
        for (name in CaptureFiles.CALIBRATION_FILES) {
            val f = File(ctx.filesDir, name)
            if (!f.isFile) continue
            try {
                calibration.put(name, JSONObject(f.readText()))
            } catch (e: Exception) {
                // a file that is not a JSON object is not sent
            }
        }
        return JSONObject().put("device", device).put("video", video).put("clocks", clocks)
            .put("camera", camera(info, chars, setup, st, monotonic))
            .put("imu", imuHeader ?: JSONObject.NULL)
            .put("engine_camera", JSONObject(st.nativeConfig(info, imu)).getJSONObject("camera"))
            .put("calibration", calibration)
    }

    /**
     * The camera block with the capture's additions, as a device capture's
     * ([CameraBlock]; `docs/CAPTURE.md`); `chunk_s` null: the host cuts the
     * chunks. The film's first capture result gives the crop and the modes
     * in force, its encoder `video_color`: the first `HELLO` waits up to
     * [CameraBlock.HELLO_WAIT_MS] for them, and goes without them after.
     */
    private fun camera(info: CameraInfo, chars: CameraCharacteristics, setup: FilmEncoder.Setup, st: AppSettings, monotonic: Boolean): JSONObject {
        val intrinsics = try {
            File(ctx.filesDir, CaptureFiles.CALIBRATION_FILES[0]).takeIf { it.isFile }?.let { HostedCalibration.block(it.readText(), info.id) }
        } catch (e: IOException) {
            null
        }
        val f = film
        if (f != null && !CameraBlock.awaitFilm(f, CameraBlock.HELLO_WAIT_MS)) {
            Log.w(TAG, "HELLO before the film's first result or its encoder's format: what is missing goes without")
        }
        return CameraBlock.scan(info, chars, st, setup, KEY_FRAME_S, null, monotonic, intrinsics).json(chars, f)
    }

    /** A calibration the PC's engine saved or deleted, kept as the phone's own engine would have kept it: its next scan starts from it. */
    private fun keep(name: String, content: JSONObject?) {
        if (name !in CaptureFiles.CALIBRATION_FILES) return
        if (content == null) File(ctx.filesDir, name).delete()
        else FilmFiles.writeAtomically(ctx.filesDir, name, content.toString())
    }

    /** `STATUS`'s `device`, as `/status` has it: the battery and the thermal state. */
    private fun device(): JSONObject {
        val o = JSONObject()
        val battery = ctx.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        if (battery != null) {
            val level = battery.getIntExtra(BatteryManager.EXTRA_LEVEL, -1)
            val scale = battery.getIntExtra(BatteryManager.EXTRA_SCALE, -1)
            if (level >= 0 && scale > 0) o.put("battery_pct", level * 100 / scale)
            val status = battery.getIntExtra(BatteryManager.EXTRA_STATUS, -1)
            o.put("charging", status == BatteryManager.BATTERY_STATUS_CHARGING || status == BatteryManager.BATTERY_STATUS_FULL)
            val temp = battery.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE)
            if (temp != Int.MIN_VALUE) o.put("battery_temp_c", temp / 10.0)
        }
        when (ctx.getSystemService(PowerManager::class.java)?.currentThermalStatus) {
            PowerManager.THERMAL_STATUS_NONE -> "none"
            PowerManager.THERMAL_STATUS_LIGHT -> "light"
            PowerManager.THERMAL_STATUS_MODERATE -> "moderate"
            PowerManager.THERMAL_STATUS_SEVERE -> "severe"
            PowerManager.THERMAL_STATUS_CRITICAL -> "critical"
            PowerManager.THERMAL_STATUS_EMERGENCY -> "emergency"
            PowerManager.THERMAL_STATUS_SHUTDOWN -> "shutdown"
            else -> null
        }?.let { o.put("thermal", it) }
        return o
    }

    /** The screen pauses: the cursor stops listening (the process's sensors go on for others). */
    fun pauseImu() {
        if (imuOpen) imuCursor.stopListening()
    }

    /** The screen resumes with the stream still open: the cursor listens again. */
    fun resumeImu() {
        if (imuOpen && !closed) imuCursor.listen(ImuSource.REQUESTED_HZ)
    }

    /**
     * The screen goes: the film leaves the camera's session, the stream ends
     * (`END`, then [ScanEngine.release]'s [released] on the main thread), and
     * the encoder goes once the camera no longer feeds it.
     */
    fun close(camera: CameraController, released: (() -> Unit)? = null) {
        val (enc, f) = synchronized(lock) {
            closed = true
            encoder to film
        }
        imuOpen = false
        imuCursor.stopListening()
        engine.release(released)
        if (f != null) camera.dropFilm(f) { enc?.quit() } else enc?.quit()
        frameThread.quitSafely()
        wifiLock?.let { if (it.isHeld) it.release() }
    }

    private companion object {
        const val TAG = "EasyScanner"
        /** `/stream/open`'s default (docs/STREAM.md): a key frame a second. */
        const val KEY_FRAME_S = 1
    }
}
