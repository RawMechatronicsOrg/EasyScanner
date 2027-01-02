package com.rawmechatronics.highspeedprobe

import android.annotation.SuppressLint
import android.content.Context
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraConstrainedHighSpeedCaptureSession
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureFailure
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.camera2.params.SessionConfiguration
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.PowerManager
import android.os.SystemClock
import android.util.Range
import android.view.Surface
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

private const val CAMERA = "0"
private const val TRIGGER_AFTER = 30

/**
 * One run: the camera opened, filmed into `<name>.mp4`, and every capture
 * result a line of JSON in `<name>.jsonl`. That file appears when the run is
 * over, also when it failed: its last line, `end`, says why.
 */
class Probe(private val context: Context, private val ask: Ask, screen: Surface, private val done: () -> Unit) {
    private val thread = HandlerThread("camera").apply { start() }
    private val handler = Handler(thread.looper)
    private val folder = context.getExternalFilesDir(null)!!
    private val part = File(folder, "${ask.name}.part")
    private val log = part.bufferedWriter()
    private var device: CameraDevice? = null
    private var session: CameraCaptureSession? = null
    private var film: Film? = null
    private val targets: MutableList<Surface> = if (ask.into == "film") mutableListOf() else mutableListOf(screen)
    private var results = 0
    private var over = false

    fun start() = handler.post { attempt { open() } }

    fun end(why: String?) = handler.post { finish(why) }

    @Synchronized
    private fun write(line: JSONObject) {
        log.write(line.toString())
        log.newLine()
    }

    private fun attempt(what: () -> Unit) {
        try {
            what()
        } catch (e: Exception) {
            finish(e.toString())
        }
    }

    private fun thermal() = context.getSystemService(PowerManager::class.java).currentThermalStatus

    @SuppressLint("MissingPermission") // adb install -g grants it; without it the run says so
    private fun open() {
        val cameras = context.getSystemService(CameraManager::class.java)
        val c = cameras.getCameraCharacteristics(CAMERA)
        val map = c.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)!!
        val modes = map.highSpeedVideoSizes.flatMap { s -> map.getHighSpeedVideoFpsRangesFor(s).map { "$s $it" } }
        write(
            JSONObject().put("k", "open").put("asked", ask.json()).put("model", Build.MODEL)
                .put("timestamp_source", if (c.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE) == CameraMetadata.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME) "realtime" else "unknown")
                .put("boot_minus_mono_ns", SystemClock.elapsedRealtimeNanos() - System.nanoTime())
                .put("high_speed_modes", JSONArray(modes)).put("thermal", thermal()),
        )
        if (ask.into != "screen") film = Film(File(folder, "${ask.name}.mp4"), ask, this::write).also { targets += it.surface }
        cameras.openCamera(CAMERA, object : CameraDevice.StateCallback() {
            override fun onOpened(d: CameraDevice) {
                device = d
                attempt { configure(d) }
            }

            override fun onDisconnected(d: CameraDevice) = finish("the camera was taken away")

            override fun onError(d: CameraDevice, error: Int) = finish("the camera's error $error")
        }, handler)
    }

    private fun configure(d: CameraDevice) {
        val kind = if (ask.ordinary) SessionConfiguration.SESSION_REGULAR else SessionConfiguration.SESSION_HIGH_SPEED
        val config = SessionConfiguration(kind, targets.map { OutputConfiguration(it) }, { handler.post(it) }, object : CameraCaptureSession.StateCallback() {
            override fun onConfigured(s: CameraCaptureSession) {
                session = s
                attempt { repeat(request(d)) }
                handler.postDelayed({ finish(null) }, ask.seconds * 1000L)
            }

            override fun onConfigureFailed(s: CameraCaptureSession) = finish("the session was refused")
        })
        if (!ask.bare) config.sessionParameters = request(d).build()
        d.createCaptureSession(config)
    }

    private fun request(d: CameraDevice, locked: Boolean = false): CaptureRequest.Builder {
        val b = d.createCaptureRequest(CameraDevice.TEMPLATE_RECORD)
        targets.forEach { b.addTarget(it) }
        b.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, Range(ask.fpsMin, ask.fps))
        if (ask.bare) return b
        b.set(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE, CameraMetadata.CONTROL_VIDEO_STABILIZATION_MODE_OFF)
        if (ask.exposureNs > 0) {
            // the reference says a high-speed session overrides this; the results show whether this phone does
            b.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF)
            b.set(CaptureRequest.SENSOR_EXPOSURE_TIME, ask.exposureNs)
            b.set(CaptureRequest.SENSOR_SENSITIVITY, ask.iso)
            b.set(CaptureRequest.SENSOR_FRAME_DURATION, 1_000_000_000L / ask.fps)
        } else {
            b.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_ON)
            b.set(CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION, ask.aeCompensation)
            b.set(CaptureRequest.CONTROL_AE_LOCK, locked)
        }
        b.set(CaptureRequest.CONTROL_AWB_LOCK, locked)
        when (ask.af) {
            "hand" -> {
                b.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_OFF)
                b.set(CaptureRequest.LENS_FOCUS_DISTANCE, ask.focusDiopters)
            }
            "trigger" -> b.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_AUTO)
            else -> b.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_VIDEO)
        }
        return b
    }

    private fun repeat(b: CaptureRequest.Builder) {
        val s = session!!
        if (s is CameraConstrainedHighSpeedCaptureSession) s.setRepeatingBurst(s.createHighSpeedRequestList(b.build()), each, handler)
        else s.setRepeatingRequest(b.build(), each, handler)
    }

    private fun once(b: CaptureRequest.Builder) {
        val s = session!!
        if (s is CameraConstrainedHighSpeedCaptureSession) s.captureBurst(s.createHighSpeedRequestList(b.build()), each, handler)
        else s.capture(b.build(), each, handler)
    }

    private val each = object : CameraCaptureSession.CaptureCallback() {
        override fun onCaptureCompleted(s: CameraCaptureSession, q: CaptureRequest, r: TotalCaptureResult) {
            if (over) return
            val now = SystemClock.elapsedRealtimeNanos()
            val ts = r.get(CaptureResult.SENSOR_TIMESTAMP)
            write(
                JSONObject().put("k", "result").put("n", r.frameNumber).put("ts_ns", ts)
                    .put("lag_ns", ts?.let { now - it })
                    .put("exposure_ns", r.get(CaptureResult.SENSOR_EXPOSURE_TIME)).put("iso", r.get(CaptureResult.SENSOR_SENSITIVITY))
                    .put("duration_ns", r.get(CaptureResult.SENSOR_FRAME_DURATION)).put("skew_ns", r.get(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW))
                    .put("ae_mode", r.get(CaptureResult.CONTROL_AE_MODE)).put("ae_state", r.get(CaptureResult.CONTROL_AE_STATE))
                    .put("ae_lock", r.get(CaptureResult.CONTROL_AE_LOCK)).put("asked_lock", q.get(CaptureRequest.CONTROL_AE_LOCK))
                    .put("af_mode", r.get(CaptureResult.CONTROL_AF_MODE)).put("af_state", r.get(CaptureResult.CONTROL_AF_STATE))
                    .put("focus_diopters", r.get(CaptureResult.LENS_FOCUS_DISTANCE)?.toDouble())
                    .put("crop", r.get(CaptureResult.SCALER_CROP_REGION)?.flattenToString()),
            )
            results++
            attempt {
                if (results == TRIGGER_AFTER && ask.af == "trigger") {
                    once(request(s.device).apply { set(CaptureRequest.CONTROL_AF_TRIGGER, CameraMetadata.CONTROL_AF_TRIGGER_START) })
                }
                if (results == ask.lockAfter) repeat(request(s.device, locked = true))
            }
        }

        // what the closing session cuts off is no failure
        override fun onCaptureFailed(s: CameraCaptureSession, q: CaptureRequest, f: CaptureFailure) {
            if (!over) write(JSONObject().put("k", "failed").put("n", f.frameNumber).put("reason", f.reason))
        }

        override fun onCaptureBufferLost(s: CameraCaptureSession, q: CaptureRequest, target: Surface, frameNumber: Long) {
            if (!over) write(JSONObject().put("k", "lost").put("n", frameNumber))
        }
    }

    /** On the camera's thread, whatever ends the run; the first reason counts. */
    private fun finish(why: String?) {
        if (over) return
        over = true
        var problem = why
        fun step(what: () -> Unit) {
            try {
                what()
            } catch (e: Exception) {
                problem = problem ?: e.toString()
            }
        }
        step { session?.close() }
        step { device?.close() }
        step { if (film?.close() == false) problem = problem ?: "no picture came" }
        write(JSONObject().put("k", "end").put("problem", problem ?: JSONObject.NULL).put("thermal", thermal()))
        synchronized(this) { log.close() }
        part.renameTo(File(folder, "${ask.name}.jsonl"))
        thread.quitSafely()
        done()
    }
}
