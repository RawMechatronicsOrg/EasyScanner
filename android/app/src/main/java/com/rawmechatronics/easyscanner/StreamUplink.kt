package com.rawmechatronics.easyscanner

import org.json.JSONObject
import java.nio.ByteBuffer
import java.util.concurrent.Executors
import java.util.concurrent.ScheduledExecutorService
import java.util.concurrent.TimeUnit

/**
 * The phone's half of a stream (`docs/STREAM.md`), written once for both
 * ways of connecting (`docs/SENSOR_HEAD.md`, "StreamUplink"): the hosted
 * stream ([HostedStreamer]) and the phone-led one ([RemoteEngine]) keep only
 * their own parts (the routes and the stream's life; the engine's control)
 * and hand the rest to one of these.
 *
 * - The [StreamSession] ([open]): its `HELLO`s, queue and writer, and its
 *   clock pings and `CLOCK_DONE`s on the camera [clock].
 * - The encoder's side, as a [StreamVideoSink]: each output paired with its
 *   frame's capture result into a `FRAME` ([StreamPairing]) whose record
 *   carries the phone's times ([StreamProtocol.phoneTimes]: when the result
 *   came, when the output came, when they were paired; the writer stamps
 *   when it went); on the `monotonic` timebase the pairing's offset is set
 *   anew when the phone slept ([SensorClock.slept]); the codec configuration
 *   once per change; whether a key frame begins with its parameter sets.
 *   Outputs while no host is connected go nowhere: the next connection
 *   starts at a key frame.
 * - `STILL`s, each after the `FRAME` of its exposure ([still]).
 * - The sensors, drained every tick into one `IMU` message for the host that
 *   is connected while [imuAnnounced]; nothing is kept for one that is not.
 * - `STATUS`'s app keys ([status]).
 *
 * No Android classes: all of this runs in JVM tests.
 */
class StreamUplink(
    /** The camera clock: the frames', the stills', the pings', and the phone's times in each `FRAME`'s record. */
    val clock: () -> Long,
    fps: Int,
    /** The encoder's MIME type once it is set up (`video/hevc` or `video/avc`): whether a key frame begins with its parameter sets is read by it. */
    private val codec: () -> String,
    /** Android 12 with a REALTIME camera: the encoder's times are monotonic, `boot_minus_mono_ns` read at the open. Null: they are the camera clock's. */
    monotonicOffsetNs: Long?,
    /** `elapsedRealtimeNanos − System.nanoTime()`, read now. */
    private val bootMinusMono: () -> Long,
    /** The sensors, drained by this alone; null: none. */
    private val imu: HostedImu?,
) : StreamVideoSink {
    private class Waiting(val tsNs: Long, val still: StreamMessage.Still, val sinceNs: Long)

    /** `STILL`s that wait for the `FRAME` of their exposure. */
    private val stills = ArrayList<Waiting>()
    private val monotonic = monotonicOffsetNs != null
    private val pairing = StreamPairing(fps, monotonicOffsetNs ?: 0L, ::sendFrame, phoneTimes = true)
    private var ticker: ScheduledExecutorService? = null
    private var config: ByteArray? = null
    @Volatile private var prependSeen = false

    /** The stream, once [open]. */
    @Volatile var session: StreamSession? = null
        private set

    /** The last `HELLO` told the host of the sensors: `IMU` goes only then. */
    @Volatile var imuAnnounced = true

    /**
     * The stream opens: [hello] makes the phone's `HELLO` for each
     * connection, [listener] hears the stream ([StreamSession]); every
     * [tickMs] the outputs that waited too long for their results go, then
     * the stills whose `FRAME` went, then the sensors, after [each] (the
     * owner's own, on the same thread).
     */
    fun open(streamId: String, hello: () -> String, listener: StreamListener, timing: StreamTiming, tickMs: Long, tickName: String, each: () -> Unit = {}): StreamSession {
        check(session == null) { "the stream is open already" }
        val s = StreamSession(streamId, hello, clock, listener, timing)
        session = s
        ticker = Executors.newSingleThreadScheduledExecutor { r -> Thread(r, tickName).apply { isDaemon = true } }.also {
            it.scheduleWithFixedDelay({ tick(each) }, tickMs, tickMs, TimeUnit.MILLISECONDS)
        }
        return s
    }

    /** The ticks stop: the stream is over, or could not be set up. */
    fun stop() {
        ticker?.shutdownNow()
    }

    // ── the encoder's side ──────────────────────────────────────────────────

    override fun output(ptsUs: Long, key: Boolean, accessUnit: ByteBuffer) {
        val now = clock()
        // frames while no host is connected go nowhere: the next connection starts at a key frame
        if (session?.connected != true) return
        if (key && !prependSeen && StreamPairing.beginsWithParameterSets(accessUnit, codec())) prependSeen = true
        pairing.output(ptsUs, if (key) StreamProtocol.FLAG_KEY else 0, accessUnit, now)
    }

    override fun codecConfig(data: ByteArray) {
        synchronized(this) {
            if (config?.contentEquals(data) == true) return
            config = data.copyOf()
        }
        session?.codecConfig(data)
    }

    override fun result(frame: FilmFrame) {
        pairing.result(frame, clock())
    }

    /** The pairing's frame, under its lock: to the queue, and the stills that waited for it after it. */
    private fun sendFrame(ptsUs: Long, flags: Int, record: String, accessUnit: ByteBuffer) {
        session?.frame(ptsUs, flags, record, accessUnit)
        releaseStills()
    }

    // ── stills ──────────────────────────────────────────────────────────────

    /** A `STILL` goes after the `FRAME` of its exposure ([tsNs]; null: none happened), and is never dropped. */
    fun still(tsNs: Long?, m: StreamMessage.Still) {
        synchronized(stills) {
            if (tsNs == null || pairing.lastSentNs >= tsNs) session?.send(m)
            else stills += Waiting(tsNs, m, System.nanoTime())
        }
    }

    /** The stills whose `FRAME` has gone, or that waited [STILL_FRAME_WAIT_NS] for one that will not come, or have no host to wait for. */
    private fun releaseStills() {
        synchronized(stills) {
            if (stills.isEmpty()) return
            val now = System.nanoTime()
            val sent = pairing.lastSentNs
            val it = stills.iterator()
            while (it.hasNext()) {
                val w = it.next()
                if (sent >= w.tsNs || now - w.sinceNs >= STILL_FRAME_WAIT_NS || session?.connected != true) {
                    it.remove()
                    session?.send(w.still)
                }
            }
        }
    }

    /** Every still that waits goes now, to the host connected if any: none of them waits on the stream any more ([StreamSession.send]). */
    fun forgetStills() {
        synchronized(stills) {
            for (w in stills) session?.send(w.still)
            stills.clear()
        }
    }

    // ── the beat ────────────────────────────────────────────────────────────

    private fun tick(each: () -> Unit) {
        try {
            each()
            pairing.expire(clock())
            releaseStills()
            drainImu()
        } catch (_: Exception) {
            // the next tick tries again
        }
    }

    /** What the sensors gave since the last tick, as one `IMU` message to the host that is connected; nothing is kept for one that is not. */
    private fun drainImu() {
        val i = imu ?: return
        val t = ArrayList<LongArray>()
        val k = ArrayList<Int>()
        val v = ArrayList<FloatArray>()
        var n = 0
        i.drain { kind, count, ts, xyz ->
            t += ts.copyOf(count)
            k += kind
            v += xyz.copyOf(3 * count)
            n += count
        }
        if (n == 0) return
        val s = session ?: return
        if (!s.connected || !imuAnnounced) return
        val times = LongArray(n)
        val kinds = IntArray(n)
        val values = FloatArray(3 * n)
        var at = 0
        for (b in t.indices) {
            val c = t[b].size
            System.arraycopy(t[b], 0, times, at, c)
            kinds.fill(k[b], at, at + c)
            System.arraycopy(v[b], 0, values, 3 * at, 3 * c)
            at += c
        }
        s.send(StreamMessage.Imu(times, kinds, values))
    }

    /**
     * The `STATUS` to send: the stream's [counters] with the app's keys
     * (`docs/STREAM.md`, "STATUS"), the owner's [resultLatencyMs],
     * [encoderFailure] and [device] among them. `boot_minus_mono_ns` is read
     * now; when it moved, the phone slept, and `monotonic` outputs pair with
     * the new value from now on.
     */
    fun status(counters: JSONObject, resultLatencyMs: Double?, encoderFailure: String?, device: JSONObject): JSONObject {
        val b = bootMinusMono()
        // the phone slept: the encoder's monotonic times moved against the results' boot time
        if (monotonic && SensorClock.slept(pairing.offsetNs, b)) pairing.offsetNs = b
        return counters
            .put("imu_dropped", imu?.dropped ?: 0L)
            .put("prepend_header_seen", prependSeen)
            .put("boot_minus_mono_ns", b)
            .put("result_latency_ms", resultLatencyMs ?: JSONObject.NULL)
            .put("encoder_failure", encoderFailure ?: JSONObject.NULL)
            .put("device", device)
    }

    companion object {
        /** The IMU is drained, and outputs that waited too long go, this often. */
        const val TICK_MS = 20L
        /** A still waits this long at most for the `FRAME` of its exposure. */
        const val STILL_FRAME_WAIT_NS = 1_000_000_000L
    }
}
