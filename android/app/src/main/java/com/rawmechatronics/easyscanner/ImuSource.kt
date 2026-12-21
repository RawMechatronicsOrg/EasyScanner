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
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

/**
 * The gyroscope and the accelerometer, once per process ([SensorHead.imu];
 * `docs/SENSOR_HEAD.md`, "What SensorHead owns", R6): plain SensorManager,
 * not ARCore. The samples go into one [ImuRing], and each consumer reads it
 * through its own [Cursor]: the app's own scan (the engine, a device
 * capture's copy, a phone-led stream: [start], [stop] and [drain] on this
 * object), and in hosted mode each recording and each stream ([cursor]). Two
 * consumers never split the samples between them, and one's [Cursor.listen]
 * leaves the other's undrained samples and [Cursor.dropped] alone.
 *
 * Rate: each sensor runs at the fastest rate a listening cursor asked for,
 * so a consumer may get more than it asked. The app's own scan asks for
 * 200 Hz ([PERIOD_US]), no batching in the sensor hub: visual-inertial
 * pipelines use 200 Hz, and hand motion carries nothing above a few tens of
 * Hz. A hosted recording or stream asks for the rate the host wants; above
 * 200 Hz Android 12+ needs the HIGH_SAMPLING_RATE_SENSORS permission, which
 * the app declares. A rate that changes is moved to without a gap: the
 * sensor is listened to at the new rate before the old one is let go, and
 * the ring drops the samples that come twice.
 *
 * Kinds: the scan gets kinds 1 and 2; hosted mode's cursors also the
 * uncalibrated gyroscope and accelerometer where the phone has them (kinds 3
 * and 4: the raw values, without the system's bias correction).
 *
 * The sensors are behind [ImuSensors], so all of this runs in JVM tests.
 */
class ImuSource(private val hw: ImuSensors) : HostedImu {
    private val ring = ImuRing()
    /** The sensors there are, by kind. */
    private val all: List<ImuSensor> = hw.sensors.sortedBy { it.kind }

    /** The cursors listening now; on the sensors' thread. */
    private val listening = LinkedHashSet<Cursor>()
    /** Each sensor as it is listened to now: its handle and period; on the sensors' thread. */
    private val feeds = HashMap<Int, Pair<Any, Int>>()

    /**
     * One consumer's samples ([HostedImu]): its own place in the ring, its
     * own rate and [dropped]. Listens from [listen] to [stopListening]; one
     * that is not listening keeps no sensor running.
     */
    inner class Cursor internal constructor(kinds: Collection<Int>, internal val owner: Any?) : HostedImu {
        internal val at = ring.cursor(kinds).apply { end() }
        /** The period this cursor asked for; on the sensors' thread. */
        internal var periodUs = PERIOD_US

        override val sensors: List<ImuSensor> = all.filter { it.kind in at.kinds }
        override val maxHz: Int = maxHz(sensors)
        override val dropped: Long get() = at.dropped

        override fun bootMinusMonoNs(): Long = SensorClock.phone.bootMinusMono()

        override fun listen(hz: Int) = listen(hz, null)

        /**
         * Listens at about [hz] (1..1000; the phone may give less, or more
         * when another cursor asked for more): the samples from [startAt] on
         * ([ImuRing.Cursor.restart]; null: from now). What an earlier listen
         * left undrained is dropped, and [dropped] counts from zero again.
         */
        fun listen(hz: Int, startAt: Long?) {
            val period = 1_000_000 / hz.coerceIn(1, 1000)
            hw.post {
                at.restart(startAt)
                periodUs = period
                listening += this
                update()
            }
        }

        /**
         * Stops listening: returns once no more samples are this cursor's —
         * samples are written on the sensors' thread, so none after the stop
         * has run there — or after [HostedImu.STOP_WAIT_MS]. What it
         * collected stays for the next [drain].
         */
        override fun stopListening() {
            val off = CountDownLatch(1)
            if (!hw.post { stopNow(); off.countDown() }) return
            off.await(HostedImu.STOP_WAIT_MS, TimeUnit.MILLISECONDS)
        }

        /** On the sensors' thread. */
        internal fun stopNow() {
            at.end()
            if (listening.remove(this)) update()
        }

        /** Everything this cursor collected since its last drain, kind by kind: one consumer thread at a time. */
        override fun drain(sink: (kind: Int, n: Int, ts: LongArray, xyz: FloatArray) -> Unit) = at.drain(sink)
    }

    /** The app's own scan's cursor: kinds 1 and 2, at [PERIOD_US], between [start] and [stop]. */
    private val scan = Cursor(listOf(KIND_GYRO, KIND_ACCEL), null)

    /**
     * A cursor over [kinds] (all four by default: hosted mode's), not
     * listening yet. [owner]: whose it is, for [stopAll].
     */
    fun cursor(kinds: Collection<Int> = ALL_KINDS, owner: Any? = null): Cursor = Cursor(kinds, owner)

    /** Stops every cursor of [owner] that still listens (hosted mode closing). */
    fun stopAll(owner: Any) {
        hw.post { listening.filter { it.owner === owner }.forEach { it.stopNow() } }
    }

    /**
     * Each sensor at the fastest period its listening cursors asked for, and
     * off when none listens to it; on the sensors' thread. A new rate is
     * listened to before the old one is let go: no gap, and the ring drops
     * the samples both deliver.
     */
    private fun update() {
        for (s in all) {
            val kind = s.kind
            val period = listening.filter { kind in it.at.kinds }.minOfOrNull { it.periodUs }
            val now = feeds[kind]
            if (now?.second == period) continue
            if (period != null) feeds[kind] = hw.listen(kind, period) { ts, x, y, z -> ring.add(kind, ts, x, y, z) } to period
            else feeds.remove(kind)
            now?.let { hw.unlisten(it.first) }
        }
    }

    // ── the app's own scan ──────────────────────────────────────────────────

    /** Start delivering at 200 Hz (with the camera); what was left from before a [stop] is not delivered. */
    fun start() {
        hw.post {
            if (scan !in listening) {
                scan.at.restart(keepDropped = true)
                scan.periodUs = PERIOD_US
                listening += scan
                update()
            }
        }
    }

    /** Stop delivering (the camera closed). What was collected stays for the next [drain]. */
    fun stop() {
        hw.post { scan.stopNow() }
    }

    override val sensors: List<ImuSensor> get() = scan.sensors
    override val maxHz: Int get() = scan.maxHz
    /** Samples the scan lost because it did not drain them in time (the consumer stalled). */
    override val dropped: Long get() = scan.dropped

    override fun bootMinusMonoNs(): Long = scan.bootMinusMonoNs()

    override fun listen(hz: Int) = scan.listen(hz)

    override fun stopListening() = scan.stopListening()

    /**
     * Everything the scan collected since the last call, kind by kind
     * (gyroscope first), to [sink] (kind, count, timestamps, x/y/z
     * interleaved). Called by one consumer thread at a time.
     */
    override fun drain(sink: (kind: Int, n: Int, ts: LongArray, xyz: FloatArray) -> Unit) = scan.drain(sink)

    /**
     * The scan's sensors, for the header of a scan's `imu.bin` (`imu.sensors`
     * in the core's config): one object per kind, as a recording's IMU files
     * list them (`docs/HOSTED.md`, "IMU files"), with the sensor's version.
     */
    fun describe(): JSONArray = JSONArray().apply {
        for (s in scan.sensors) {
            put(JSONObject().apply {
                put("kind", s.kind)
                put("name", s.name)
                put("vendor", s.vendor)
                put("version", s.version)
                put("resolution", s.resolution.toDouble())
                put("max_range", s.maxRange.toDouble())
                put("min_delay_us", s.minDelayUs)
            })
        }
    }

    companion object {
        /** Record kinds, mirroring `imu::KIND_GYRO` / `KIND_ACCEL` and the `easyscanner.imu.v1` file. */
        const val KIND_GYRO = 1
        const val KIND_ACCEL = 2
        const val KIND_GYRO_UNCAL = 3
        const val KIND_ACCEL_UNCAL = 4
        /** Hosted mode's kinds: the calibrated and the uncalibrated sensors. */
        val ALL_KINDS = listOf(KIND_GYRO, KIND_ACCEL, KIND_GYRO_UNCAL, KIND_ACCEL_UNCAL)
        /** 200 Hz: the app's own scan. */
        const val PERIOD_US = 5000
        /** The same as a rate, for the header of a scan's `imu.bin`. */
        const val REQUESTED_HZ = 1_000_000 / PERIOD_US

        /** The fastest rate every one of [sensors] can stream at (from its minimum delay), at most 1000 Hz; 0 when none says. */
        fun maxHz(sensors: List<ImuSensor>): Int =
            sensors.filter { it.minDelayUs > 0 }.minOfOrNull { 1_000_000 / it.minDelayUs }?.coerceAtMost(1000) ?: 0

        /** The phone's sensors through [mgr], on a thread of their own. */
        fun of(mgr: SensorManager): ImuSource = ImuSource(AndroidImuSensors(mgr))
    }
}

/** The sensors behind an [ImuSource]: SensorManager on the phone, a fake in the tests. */
interface ImuSensors {
    /** The sensors there are, kinds 1..4. */
    val sensors: List<ImuSensor>

    /**
     * Delivers [kind]'s samples at about [periodUs] to [sample], on the
     * sensors' thread, until [unlisten] with the handle this returns. One
     * kind may be listened to twice for a moment.
     */
    fun listen(kind: Int, periodUs: Int, sample: (ts: Long, x: Float, y: Float, z: Float) -> Unit): Any

    fun unlisten(handle: Any)

    /** Runs [block] on the sensors' thread, where every sample is delivered; false when that thread is gone. */
    fun post(block: () -> Unit): Boolean
}

/** [ImuSensors] of the phone: one thread of their own, where SensorManager delivers. */
private class AndroidImuSensors(private val mgr: SensorManager) : ImuSensors {
    private val thread = HandlerThread("es-imu", Process.THREAD_PRIORITY_URGENT_DISPLAY).apply { start() }
    private val handler = Handler(thread.looper)

    private val byKind: Map<Int, Sensor> = listOfNotNull(
        mgr.getDefaultSensor(Sensor.TYPE_GYROSCOPE)?.let { ImuSource.KIND_GYRO to it },
        mgr.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)?.let { ImuSource.KIND_ACCEL to it },
        mgr.getDefaultSensor(Sensor.TYPE_GYROSCOPE_UNCALIBRATED)?.let { ImuSource.KIND_GYRO_UNCAL to it },
        mgr.getDefaultSensor(Sensor.TYPE_ACCELEROMETER_UNCALIBRATED)?.let { ImuSource.KIND_ACCEL_UNCAL to it },
    ).toMap()

    override val sensors: List<ImuSensor> = byKind.entries.map { (kind, s) ->
        ImuSensor(kind, s.name ?: "", s.vendor ?: "", s.resolution, s.maximumRange, s.minDelay, s.version)
    }

    override fun listen(kind: Int, periodUs: Int, sample: (ts: Long, x: Float, y: Float, z: Float) -> Unit): Any {
        val l = object : SensorEventListener {
            // an uncalibrated sensor's values 3..5 are its bias estimate: only the raw x, y, z are kept
            override fun onSensorChanged(e: SensorEvent) = sample(e.timestamp, e.values[0], e.values[1], e.values[2])

            override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}
        }
        byKind[kind]?.let { mgr.registerListener(l, it, periodUs, 0, handler) }
        return l
    }

    override fun unlisten(handle: Any) = mgr.unregisterListener(handle as SensorEventListener)

    override fun post(block: () -> Unit): Boolean = handler.post(block)
}
