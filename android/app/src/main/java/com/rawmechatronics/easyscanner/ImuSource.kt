package com.rawmechatronics.easyscanner

import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.Handler
import android.os.HandlerThread
import android.os.Process
import org.json.JSONObject

/**
 * The gyroscope and the accelerometer for the core (`core/algo/src/imu.rs`;
 * plain SensorManager, not ARCore). Events arrive on their own thread and are
 * appended to a batch per sensor; the processing thread takes the batches
 * with [drain] right before each frame and hands them to the engine, so the
 * engine is only ever touched on its own thread and neither thread waits for
 * the other beyond swapping two references under a lock.
 *
 * Rate: 200 Hz ([PERIOD_US]), no batching in the sensor hub. Android 12+
 * caps listeners at 200 Hz without the HIGH_SAMPLING_RATE_SENSORS
 * permission, and a debuggable build that asks for more without it gets a
 * SecurityException; 200 Hz is what visual-inertial pipelines use, and hand
 * motion carries nothing above a few tens of Hz, so the permission would buy
 * data volume, not accuracy.
 */
class ImuSource(private val mgr: SensorManager) : SensorEventListener {

    private val thread = HandlerThread("es-imu", Process.THREAD_PRIORITY_URGENT_DISPLAY).apply { start() }
    private val handler = Handler(thread.looper)
    private val gyro: Sensor? = mgr.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
    private val accel: Sensor? = mgr.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)

    /** Samples of one sensor: written on the sensor thread, read on the processing thread. */
    private class Batch {
        var ts = LongArray(256)
        var xyz = FloatArray(256 * 3)
        var n = 0

        /** False when the batch is full (nobody drained it for [MAX_SAMPLES] samples). */
        fun add(t: Long, v: FloatArray): Boolean {
            if (n == ts.size) {
                if (n >= MAX_SAMPLES) return false
                ts = ts.copyOf(n * 2)
                xyz = xyz.copyOf(n * 6)
            }
            ts[n] = t
            xyz[3 * n] = v[0]
            xyz[3 * n + 1] = v[1]
            xyz[3 * n + 2] = v[2]
            n++
            return true
        }
    }

    private val lock = Any()
    private var gyroIn = Batch()
    private var gyroOut = Batch()
    private var accelIn = Batch()
    private var accelOut = Batch()
    private var running = false

    /** Samples lost because the batches were not drained (the processing thread stalled). */
    @Volatile var dropped = 0L
        private set

    /** Start delivering (with the camera). */
    fun start() = handler.post {
        if (running) return@post
        running = true
        for (s in listOfNotNull(gyro, accel)) mgr.registerListener(this, s, PERIOD_US, 0, handler)
    }

    /** Stop delivering (the camera closed). What was collected stays for the next [drain]. */
    fun stop() = handler.post {
        if (!running) return@post
        running = false
        mgr.unregisterListener(this)
    }

    fun quit() {
        stop()
        thread.quitSafely()
    }

    override fun onSensorChanged(e: SensorEvent) {
        val ok = synchronized(lock) {
            when (e.sensor.type) {
                Sensor.TYPE_GYROSCOPE -> gyroIn.add(e.timestamp, e.values)
                Sensor.TYPE_ACCELEROMETER -> accelIn.add(e.timestamp, e.values)
                else -> true
            }
        }
        if (!ok) dropped++
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}

    /**
     * Everything collected since the last call, gyroscope first, to [sink]
     * (kind, count, timestamps, x/y/z interleaved). Called on the processing
     * thread only: the batch read here is not touched by the sensor thread
     * until the next swap, which is this thread's too.
     */
    fun drain(sink: (kind: Int, n: Int, ts: LongArray, xyz: FloatArray) -> Unit) {
        val g: Batch
        val a: Batch
        synchronized(lock) {
            g = gyroIn; gyroIn = gyroOut; gyroOut = g
            a = accelIn; accelIn = accelOut; accelOut = a
        }
        try {
            if (g.n > 0) sink(KIND_GYRO, g.n, g.ts, g.xyz)
            if (a.n > 0) sink(KIND_ACCEL, a.n, a.ts, a.xyz)
        } finally {
            g.n = 0
            a.n = 0
        }
    }

    /** The sensors, for the recording's header (`imu.sensors` in the core's config). */
    fun describe(): JSONObject = JSONObject().apply {
        put("period_us", PERIOD_US)
        for ((key, s) in listOf("gyroscope" to gyro, "accelerometer" to accel)) {
            if (s == null) continue
            put(key, JSONObject().apply {
                put("name", s.name)
                put("vendor", s.vendor)
                put("version", s.version)
                put("resolution", s.resolution.toDouble())
                put("max_range", s.maximumRange.toDouble())
                put("min_delay_us", s.minDelay)
            })
        }
    }

    companion object {
        /** `nativeImu` kinds, mirroring `imu::KIND_GYRO` / `KIND_ACCEL`. */
        const val KIND_GYRO = 1
        const val KIND_ACCEL = 2
        /** 200 Hz: the rate Android allows without HIGH_SAMPLING_RATE_SENSORS. */
        const val PERIOD_US = 5000
        /** ~40 s at 200 Hz: past that, a stalled processing thread drops samples instead of growing. */
        const val MAX_SAMPLES = 8192
    }
}
