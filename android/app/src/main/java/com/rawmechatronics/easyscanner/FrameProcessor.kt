package com.rawmechatronics.easyscanner

import android.media.ImageReader
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.os.Process
import android.util.Log
import org.json.JSONObject

/**
 * The processing thread. Owns the native engine handle; camera frames,
 * configuration and commands all run here, in order, so the engine needs no
 * locks. Results go to the UI through a [TripleBuffer]: the camera never
 * waits for drawing and drawing never waits for the camera. The [imu]'s
 * samples are handed over here too, right before each frame, and each frame
 * goes with what its capture result reported ([frameMeta]); while a device
 * capture is open its IMU files get a copy of each batch ([ImuFanOut]), and
 * the engine logs its inputs into it ([openLog], [closeLog]). The scan
 * screen's engine when it runs on this phone ([ScanEngine]).
 */
class FrameProcessor(
    filesDir: String,
    private val listener: Listener,
    private val imu: ImuSource? = null,
) : ImageReader.OnImageAvailableListener, ScanEngine {

    interface Listener {
        /** A new result is in [results] (called on the processing thread). */
        fun onResult(r: FrameResult)

        /** Status lines changed (JSON from the core), on the main thread. */
        fun onMessages(json: String)

        /** Status lines changed, parsed already off the main thread (a PC's engine, [RemoteEngine]); on the main thread. */
        fun onMessages(json: JSONObject) = onMessages(json.toString())

        /** The core wants a photo keyframe now (called on the processing thread). */
        fun onPhotoDue()

        /**
         * A PC's engine wants a photo keyframe for its request [tag]
         * ([RemoteEngine], called on a stream thread): the still taken for it
         * carries [tag] ([CameraController.captureStill], [Still.tag]), and so
         * does its failure.
         */
        fun onStillAsked(tag: String) = onPhotoDue()

        fun onError(msg: String)
    }

    private val thread = HandlerThread("es-proc", Process.THREAD_PRIORITY_URGENT_DISPLAY).apply { start() }
    val handler = Handler(thread.looper)
    private val main = Handler(Looper.getMainLooper())
    override val results = TripleBuffer { FrameResult() }
    /**
     * The analysis frames' capture results, which the camera adds
     * ([CameraController]): each frame goes to the engine with its own, or
     * the newest when its own has not come yet.
     */
    val frameMeta = FrameMetaStore()
    private var handle = 0L
    private var loggedW = 0
    private var loggedH = 0
    private val imuOut = ImuFanOut { kind, n, ts, xyz -> NativeLib.nativeImu(handle, kind, n, ts, xyz) }
    /** The engine was told LOG_OPEN, knows it, and has not been told LOG_CLOSE. */
    private var logOpen = false

    init {
        handler.post {
            try {
                handle = NativeLib.nativeCreate(filesDir)
            } catch (e: RuntimeException) {
                report("native core failed to start: ${e.message}")
            }
        }
    }

    override fun configure(json: String) {
        handler.post {
            if (handle == 0L) return@post
            try {
                NativeLib.nativeConfigure(handle, json)
                pullMessages()
            } catch (e: RuntimeException) {
                report(e.message ?: "configure failed")
            }
        }
    }

    override fun command(cmd: Cmd, arg: String?, done: (String) -> Unit) {
        handler.post {
            if (handle == 0L) return@post
            val msg = try {
                NativeLib.nativeCommand(handle, cmd.code, arg)
            } catch (e: RuntimeException) {
                e.message ?: "command failed"
            }
            pullMessages()
            main.post { done(msg) }
        }
    }

    override fun onImageAvailable(reader: ImageReader) {
        val img = try {
            reader.acquireLatestImage()
        } catch (e: IllegalStateException) {
            null // reader closed by a resolution switch
        } ?: return
        try {
            if (handle == 0L) return
            val p = img.planes
            if (img.width != loggedW || img.height != loggedH) {
                loggedW = img.width
                loggedH = img.height
                Log.i(TAG, "frames ${img.width}x${img.height}: y stride ${p[0].rowStride}, " +
                    "uv stride ${p[1].rowStride} pixel stride ${p[1].pixelStride}")
            }
            // the gyro up to now: the frame's rotation is checked against it
            imu?.let(imuOut::drain)
            // the image's timestamp is its request's SENSOR_TIMESTAMP: its exposure, skew and duration
            val meta = frameMeta.forFrame(img.timestamp)
            val out = results.writeBuffer()
            val t0 = System.nanoTime()
            var n = NativeLib.nativeProcess(
                handle,
                p[0].buffer, p[0].rowStride,
                p[1].buffer, p[2].buffer, p[1].rowStride, p[1].pixelStride,
                img.width, img.height, img.timestamp,
                meta.exposureNs, meta.skewNs, meta.durationNs,
                out.data,
            )
            out.procMs = (System.nanoTime() - t0) / 1e6
            if (n < 0) {
                // the frame was processed but its layers did not fit: grow for next time
                out.data = FloatArray(-n * 2)
                n = 0
            }
            out.length = n
            out.timestampNs = img.timestamp
            if (n == 0) return
            val ev = out.events()
            results.publish()
            if (ev and FrameResult.Ev.PHOTO_DUE != 0) listener.onPhotoDue()
            listener.onResult(out)
            if (ev and FrameResult.Ev.MESSAGES != 0) pullMessages()
        } catch (e: RuntimeException) {
            Log.e(TAG, "frame failed", e)
            report(e.message ?: "frame failed")
        } finally {
            img.close()
        }
    }

    /**
     * A device capture opens (`docs/CAPTURE.md`): the engine is told
     * LOG_OPEN with [arg] (`{"path", "app_version"}`) ahead of whatever is
     * posted after this, and from then on [tap] gets a copy of every IMU
     * batch the engine gets, whatever the engine answered. [done] hears the
     * answer on this thread: `ok`, or why not (`unknown command 22` from an
     * engine without the log).
     */
    fun openLog(arg: String, tap: ImuFanOut.Tap?, done: (String) -> Unit) {
        val posted = handler.post {
            if (handle == 0L) {
                done("the engine is not running")
                return@post
            }
            val msg = try {
                NativeLib.nativeCommand(handle, Cmd.LOG_OPEN.code, arg)
            } catch (e: RuntimeException) {
                e.message ?: "LOG_OPEN failed"
            }
            // an engine that knows the command is told LOG_CLOSE in the end, whatever it answered
            logOpen = !msg.startsWith("unknown command")
            imuOut.tap = tap
            done(msg)
        }
        if (!posted) done("the engine is gone")
    }

    /**
     * The capture closes: no more IMU copies, and the engine is told
     * LOG_CLOSE after whatever was posted before this. [done] hears its
     * answer on this thread, null when no log was open or the engine is gone.
     */
    fun closeLog(done: (String?) -> Unit) {
        val posted = handler.post {
            imuOut.tap = null
            done(closeLogNow())
        }
        if (!posted) done(null)
    }

    private fun closeLogNow(): String? {
        if (!logOpen || handle == 0L) return null
        logOpen = false
        return try {
            NativeLib.nativeCommand(handle, Cmd.LOG_CLOSE.code, null)
        } catch (e: RuntimeException) {
            e.message ?: "LOG_CLOSE failed"
        }
    }

    private fun pullMessages() {
        val json = try {
            NativeLib.nativeMessages(handle)
        } catch (e: RuntimeException) {
            return
        }
        main.post { listener.onMessages(json) }
    }

    private fun report(msg: String) = main.post { listener.onError(msg) }

    /**
     * The engine goes — after the frames and commands already waiting for
     * it, which may still write files. [released] hears, on the main thread,
     * when it is gone and nothing more is written.
     */
    override fun release(released: (() -> Unit)?) {
        handler.post {
            // a log still open is closed before its engine goes
            imuOut.tap = null
            closeLogNow()
            if (handle != 0L) NativeLib.nativeDestroy(handle)
            handle = 0L
            released?.let { main.post(it) }
        }
        thread.quitSafely()
    }

    private companion object {
        const val TAG = "EasyScanner"
    }
}
