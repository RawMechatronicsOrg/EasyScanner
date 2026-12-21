package com.rawmechatronics.easyscanner

import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.Handler
import android.os.HandlerThread
import android.os.Process
import org.json.JSONArray
import org.json.JSONObject

/**
 * The gyroscope and the accelerometer for the core (`core/algo/src/imu.rs`;
 * plain SensorManager, not ARCore), and for a hosted recording
 * ([HostedImu]). Events arrive on their own thread and are appended to a batch
 * per sensor; the consumer takes the batches with [drain] (the processing
 * thread right before each frame, or the recording's IMU writer), so the
 * engine is only ever touched on its own thread and neither thread waits for
 * the other beyond swapping references under a lock.
 *
 * Rate: the app's own scan asks for 200 Hz ([PERIOD_US]), no batching in the
 * sensor hub: visual-inertial pipelines use 200 Hz, and hand motion carries
 * nothing above a few tens of Hz. A hosted recording asks for the
 * rate the host wants ([listen]); above 200 Hz Android 12+ needs the
 * HIGH_SAMPLING_RATE_SENSORS permission, which the app declares.
 *
 * With [uncalibrated] the uncalibrated gyroscope and accelerometer are
 * listened to as well, where the phone has them (kinds 3 and 4: the raw
 * values, without the system's bias correction); the app's own scan leaves
 * them out and gets kinds 1 and 2 as before.
 */
class ImuSource(private val mgr: SensorManager, uncalibrated: Boolean = false) : SensorEventListener, HostedImu {

    private val thread = HandlerThread("es-imu", Process.THREAD_PRIORITY_URGENT_DISPLAY).apply { start() }
    private val handler = Handler(thread.looper)
    private val gyro: Sensor? = mgr.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
    private val accel: Sensor? = mgr.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
    /** The sensors listened to, by kind. */
    private val byKind: Map<Int, Sensor> = listOfNotNull(
        gyro?.let { KIND_GYRO to it },
        accel?.let { KIND_ACCEL to it },
        mgr.getDefaultSensor(Sensor.TYPE_GYROSCOPE_UNCALIBRATED)?.takeIf { uncalibrated }?.let { KIND_GYRO_UNCAL to it },
        mgr.getDefaultSensor(Sensor.TYPE_ACCELEROMETER_UNCALIBRATED)?.takeIf { uncalibrated }?.let { KIND_ACCEL_UNCAL to it },
    ).toMap()

    /** Samples of one sensor: written on the sensor thread, read by the consumer. */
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
    /** Indexed by kind (1..4); index 0 is not used. */
    private val ins = Array(KINDS + 1) { Batch() }
    private val outs = Array(KINDS + 1) { Batch() }
    private var running = false

    /** Samples lost because the batches were not drained (the consumer stalled). */
    @Volatile override var dropped = 0L
        private set

    /** Start delivering at 200 Hz (with the camera). */
    fun start() {
        handler.post {
            if (running) return@post
            running = true
            for (s in byKind.values) mgr.registerListener(this, s, PERIOD_US, 0, handler)
        }
    }

    /** Stop delivering (the camera closed). What was collected stays for the next [drain]. */
    fun stop() {
        handler.post {
            if (!running) return@post
            running = false
            mgr.unregisterListener(this)
        }
    }

    /**
     * Stop delivering, for a recording's close: returns once the listener is
     * off — events are delivered on this source's own thread, so none comes
     * after the unregister has run there — or after [HostedImu.STOP_WAIT_MS].
     */
    override fun stopListening() {
        val off = java.util.concurrent.CountDownLatch(1)
        stop()
        if (!handler.post { off.countDown() }) return
        off.await(HostedImu.STOP_WAIT_MS, java.util.concurrent.TimeUnit.MILLISECONDS)
    }

    /**
     * Start delivering at about [hz] (1..1000; the phone may give less), for a
     * recording: what a recording before it left undrained is dropped, and
     * [dropped] counts from zero again.
     */
    override fun listen(hz: Int) {
        val period = 1_000_000 / hz.coerceIn(1, 1000)
        handler.post {
            if (running) mgr.unregisterListener(this)
            synchronized(lock) {
                for (b in ins) b.n = 0
            }
            dropped = 0
            running = true
            for (s in byKind.values) mgr.registerListener(this, s, period, 0, handler)
        }
    }

    fun quit() {
        stop()
        thread.quitSafely()
    }

    override fun onSensorChanged(e: SensorEvent) {
        val kind = when (e.sensor.type) {
            Sensor.TYPE_GYROSCOPE -> KIND_GYRO
            Sensor.TYPE_ACCELEROMETER -> KIND_ACCEL
            Sensor.TYPE_GYROSCOPE_UNCALIBRATED -> KIND_GYRO_UNCAL
            Sensor.TYPE_ACCELEROMETER_UNCALIBRATED -> KIND_ACCEL_UNCAL
            else -> return
        }
        // an uncalibrated sensor's values 3..5 are its bias estimate: only the raw x, y, z are kept
        val ok = synchronized(lock) { ins[kind].add(e.timestamp, e.values) }
        if (!ok) dropped++
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}

    /**
     * Everything collected since the last call, kind by kind (gyroscope
     * first), to [sink] (kind, count, timestamps, x/y/z interleaved). Called
     * by one consumer thread at a time: the batch read here is not touched by
     * the sensor thread until the next swap, which is the consumer's too.
     */
    override fun drain(sink: (kind: Int, n: Int, ts: LongArray, xyz: FloatArray) -> Unit) {
        synchronized(lock) {
            for (k in 1..KINDS) {
                val b = ins[k]
                ins[k] = outs[k]
                outs[k] = b
            }
        }
        try {
            for (k in 1..KINDS) {
                val b = outs[k]
                if (b.n > 0) sink(k, b.n, b.ts, b.xyz)
            }
        } finally {
            for (k in 1..KINDS) outs[k].n = 0
        }
    }

    /**
     * The sensors, for the header of a scan's `imu.bin` (`imu.sensors` in the
     * core's config): one object per kind, as a recording's IMU files list
     * them (`docs/HOSTED.md`, "IMU files"), with the sensor's version.
     */
    fun describe(): JSONArray = JSONArray().apply {
        for ((kind, s) in byKind.entries.sortedBy { it.key }) {
            put(JSONObject().apply {
                put("kind", kind)
                put("name", s.name)
                put("vendor", s.vendor)
                put("version", s.version)
                put("resolution", s.resolution.toDouble())
                put("max_range", s.maximumRange.toDouble())
                put("min_delay_us", s.minDelay)
            })
        }
    }

    override val sensors: List<ImuSensor> = byKind.entries.sortedBy { it.key }.map { (kind, s) ->
        ImuSensor(kind, s.name ?: "", s.vendor ?: "", s.resolution, s.maximumRange, s.minDelay)
    }

    /** The fastest rate every sensor can stream at (from its minimum delay), at most 1000 Hz; 0 when none says. */
    override val maxHz: Int = sensors.filter { it.minDelayUs > 0 }.minOfOrNull { 1_000_000 / it.minDelayUs }?.coerceAtMost(1000) ?: 0

    /** The bracketed read ([SensorClock.bootMinusMono]), as a capture's and a stream's `boot_minus_mono_ns`. */
    override fun bootMinusMonoNs(): Long = SensorClock.phone.bootMinusMono()

    companion object {
        /** Record kinds, mirroring `imu::KIND_GYRO` / `KIND_ACCEL` and the `easyscanner.imu.v1` file. */
        const val KIND_GYRO = 1
        const val KIND_ACCEL = 2
        const val KIND_GYRO_UNCAL = 3
        const val KIND_ACCEL_UNCAL = 4
        private const val KINDS = 4
        /** 200 Hz: the app's own scan. */
        const val PERIOD_US = 5000
        /** The same as a rate, for the header of a scan's `imu.bin`. */
        const val REQUESTED_HZ = 1_000_000 / PERIOD_US
        /** ~8 s at 1000 Hz, ~40 s at 200 Hz: past that, a stalled consumer drops samples instead of growing. */
        const val MAX_SAMPLES = 8192
    }
}
