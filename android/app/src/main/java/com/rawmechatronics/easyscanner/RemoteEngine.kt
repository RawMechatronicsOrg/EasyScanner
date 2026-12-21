package com.rawmechatronics.easyscanner

import com.rawmechatronics.easyscanner.FrameResult.Calib
import com.rawmechatronics.easyscanner.FrameResult.Ev
import com.rawmechatronics.easyscanner.FrameResult.H
import org.json.JSONObject
import java.nio.ByteBuffer
import java.security.MessageDigest
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors
import java.util.concurrent.ScheduledExecutorService
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

/**
 * The engine the scan screen drives: the phone's own ([FrameProcessor]) or
 * one on a PC ([RemoteEngine]). Each frame's result is in [results] and is
 * handed to the screen's [FrameProcessor.Listener]; each command's answer
 * comes back on the main thread.
 */
interface ScanEngine {
    val results: TripleBuffer<FrameResult>

    /** The engine's configuration ([AppSettings.nativeConfig]), applied in order with the frames and commands. */
    fun configure(json: String)

    /** [cmd] with [arg]; [done] hears the engine's answer, on the main thread. */
    fun command(cmd: Cmd, arg: String? = null, done: (String) -> Unit = {})

    /** The engine goes, after what waits for it; [released] runs on the main thread once nothing more is written. */
    fun release(released: (() -> Unit)? = null)
}

/**
 * Phone-led (`docs/STREAM.md`, "Phone-led"): the scan screen's engine runs
 * on a PC, and the screen drives it as it drives its own. Its configuration
 * goes as `CONFIG`, at once and again at every connection; each command as
 * a `COMMAND` whose `COMMAND_ANSWER` reaches the command's `done`; the
 * host's `RESULT`s go into [results] and to
 * [FrameProcessor.Listener.onResult] as the phone's own engine's do,
 * `MESSAGES` to [FrameProcessor.Listener.onMessages], and a
 * `STILL_REQUEST` to [FrameProcessor.Listener.onStillAsked] with a tag of
 * its own: the still the screen then takes with that tag goes back as the
 * request's `STILL` ([still], [stillFailed]), in whatever order the camera
 * answers; one it has not answered within [stillWaitMs] and twice the
 * exposure fails, and so does each one a lost connection leaves. What
 * the camera gives comes in as a [StreamVideoSink], each encoder output
 * paired with its frame's capture result ([StreamPairing]) into a `FRAME`;
 * the sensors are drained into `IMU` messages every [tickMs].
 *
 * The phone acts on no `EVENTS` of a host's result: on the host a newer
 * result may replace one waiting to be sent. The events the guided flow
 * moves on are made here from what is never dropped and go out with the
 * next result: `INTRINSICS_SAVED`, `PLANE_SAVED` and `IMU_CALIB_SAVED`
 * from the `CALIBRATION` the host sends for each (the file kept in the
 * phone's files, [keep], as its own engine would have saved it), and
 * `INTRINSICS_VERIFIED` from the calibration state turning to verified
 * (`CALIB_STATE`, which the engine holds until its next command).
 * `PHOTO_DUE` and `MESSAGES` are the host's: it sends `STILL_REQUEST` and
 * `MESSAGES` for them.
 *
 * A command that cannot be sent (no connection, a host that takes none) is
 * answered at once with `refused: …`, and so is one whose connection is
 * lost before its answer came. No Android classes: [main] posts to the main
 * thread, and all of this runs in JVM tests.
 */
class RemoteEngine(
    private val listener: FrameProcessor.Listener,
    private val main: (Runnable) -> Unit,
    private val imu: HostedImu? = null,
    /** Keeps a calibration the host's engine saved ([content]) or deleted (null) in the phone's files. */
    private val keep: (name: String, content: JSONObject?) -> Unit = { _, _ -> },
    /** `STATUS`'s `device`: battery and thermal, as `/status` has them. */
    private val device: () -> JSONObject = { JSONObject() },
    private val tickMs: Long = HostedStreamer.TICK_MS,
    /** A still the camera says nothing more about fails after this plus twice its exposure (`docs/STREAM.md`, "STILL"). */
    private val stillWaitMs: Long = STILL_WAIT_MS,
) : ScanEngine, StreamListener, StreamVideoSink {

    /** The encoder's side of the stream, as the scan camera films it. */
    class Video(
        /** The camera clock: the frames', the stills', the pings'. */
        val clock: () -> Long,
        val fps: Int,
        /** The encoder's MIME type: whether a key frame begins with its parameter sets is read by it. */
        val codec: String,
        /** Android 12 with a REALTIME camera: the encoder's times are monotonic, `boot_minus_mono_ns` at the open. Null: the sensor's. */
        val monotonicOffsetNs: Long?,
        /** Asks the encoder for a sync frame; returns at once. */
        val keyFrame: () -> Unit,
        /** `elapsedRealtimeNanos − System.nanoTime()`, read now. */
        val bootMinusMono: () -> Long,
        /** Why the video broke off for good (the film refused, the encoder failed); null while it goes on. Once it says why, the stream ends with it. */
        val failure: () -> String?,
        /** The exposure the stills are taken with now, ns; 0 when the camera's auto exposure picks it. */
        val exposureNs: () -> Long = { 0L },
    )

    /** The connection to the PC, for the screen. */
    sealed interface Link {
        /** The stream is not open yet, or the first connection is being made. */
        data object Connecting : Link

        /** A host is in; [engine] is its `HELLO`'s `engine`, null when it runs none. */
        data class Connected(val engine: JSONObject?) : Link

        /** The connection went; the stream connects again once a second. */
        data class Lost(val why: String) : Link

        /** The stream is over: given up, ended by the host, or stopped here. */
        data class Closed(val why: String) : Link
    }

    override val results = TripleBuffer { FrameResult() }

    /** The connection, for the screen. */
    @Volatile var link: Link = Link.Connecting
        private set
    /** The host's newest `HOST_STATUS`. */
    @Volatile var hostStatus: JSONObject? = null
        private set
    /** The header length of the host's last result: another than [H.LEN] is another engine version. */
    @Volatile var hostHeader: Int? = null
        private set
    /** Called on the main thread when [link] or [hostStatus] changes. */
    @Volatile var onChange: (() -> Unit)? = null
    /**
     * Called on the main thread when a connection's host is not the last
     * one's: its program started again, or it began another capture
     * (`HELLO`'s `clock.boot`, `capture_id`). Its engine is new, and knows
     * nothing of the screen's scan session or of the steps done with the old
     * one. Before the connection's [Link.Connected].
     */
    @Volatile var onNewHost: (() -> Unit)? = null

    @Volatile private var session: StreamSession? = null
    @Volatile private var video: Video? = null
    @Volatile private var pairing: StreamPairing? = null
    @Volatile private var ticker: ScheduledExecutorService? = null
    /** The last `HELLO` sent told the host of the sensors (its `imu` is not null): `IMU` goes only then. */
    @Volatile private var imuAnnounced = false
    /** The newest configuration: sent at once, and again at the start of every connection ([StreamSession.configure]). */
    private var config: String? = null
    /** One configuration at a time reaches the stream, the newest last. */
    private val configLock = Any()
    @Volatile private var codecConfig: ByteArray? = null
    @Volatile private var prependSeen = false
    @Volatile private var released = false
    /** The video broke off and the stream is ending for it. */
    private val videoFailed = AtomicBoolean(false)
    /** The last connection's host, as its `HELLO` names it (`clock.boot`/`capture_id`); null before the first (the stream's connecting thread). */
    private var hostInstance: String? = null

    private val commandLock = Any()
    private var nextSeq = 0L
    /** Commands sent and not answered yet: `seq` to its `done`. */
    private val answers = ConcurrentHashMap<Long, (String) -> Unit>()

    private val resultLock = Any()
    /** The events made here, for the next result. */
    private val events = AtomicInteger(0)
    private var calibState = Float.NaN
    private val latency = LatencyWindow()

    /** A host's `STILL_REQUEST` the camera has not answered: its [id], and when it fails unanswered (`System.nanoTime`). */
    private class Asked(val id: String, val untilNs: Long, val waitMs: Long)
    /** The requests waiting, by the tag the screen's still carries ([Still.tag]): one never answers another. */
    private val asked = HashMap<String, Asked>()
    private var nextTag = 0L
    private class Waiting(val tsNs: Long, val still: StreamMessage.Still, val sinceNs: Long)
    /** `STILL`s that wait for the `FRAME` of their exposure. */
    private val stills = ArrayList<Waiting>()

    /**
     * The stream opens: [hello] makes the phone's `HELLO` for each
     * connection, accepting [ACCEPTS] ([StreamProtocol.phoneHello]); [video]
     * is the scan camera's encoder. Returns the stream for a transport to
     * connect ([StreamClient]).
     */
    fun open(streamId: String, hello: () -> String, video: Video, timing: StreamTiming = StreamTiming()): StreamSession {
        check(session == null) { "the stream is open already" }
        this.video = video
        pairing = StreamPairing(video.fps, video.monotonicOffsetNs ?: 0L, ::sendFrame)
        val s = StreamSession(streamId, {
            hello().also { h ->
                imuAnnounced = try {
                    JSONObject(h).opt("imu") is JSONObject
                } catch (_: Exception) {
                    false
                }
            }
        }, video.clock, this, timing)
        synchronized(configLock) {
            session = s
            config?.let { s.configure(it) }
        }
        ticker = Executors.newSingleThreadScheduledExecutor { r -> Thread(r, "remote-tick").apply { isDaemon = true } }.also {
            it.scheduleWithFixedDelay({ tick() }, tickMs, tickMs, TimeUnit.MILLISECONDS)
        }
        if (released) s.end(END_REASON)
        return s
    }

    /**
     * The stream could not be set up (no encoder, the camera, no PC to
     * connect to), or cannot go on once open: closed for the screen with
     * [why], an open one given up.
     */
    fun cannotOpen(why: String) {
        val s = session
        if (s == null) closed(why) else s.abandon(why)
    }

    // ── the screen's engine ────────────────────────────────────────────────

    override fun configure(json: String) {
        synchronized(configLock) {
            config = json
            session?.configure(json)
        }
    }

    override fun command(cmd: Cmd, arg: String?, done: (String) -> Unit) {
        val refusal = synchronized(commandLock) {
            val s = session
            when {
                s == null || !s.connected -> "refused: no connection to the PC"
                else -> {
                    val seq = nextSeq
                    answers[seq] = done
                    val o = JSONObject().put("seq", seq).put("code", cmd.code).put("arg", arg ?: JSONObject.NULL)
                    if (s.send(StreamMessage.Json(StreamProtocol.COMMAND, o.toString()))) {
                        nextSeq++
                        null
                    } else {
                        answers.remove(seq)
                        // the connection may have gone since it was looked at
                        if (s.host?.mayReceive(StreamProtocol.COMMAND) == false) "refused: the PC takes no commands (it runs no engine)"
                        else "refused: no connection to the PC"
                    }
                }
            }
        }
        refusal?.let { main(Runnable { done(it) }) }
    }

    /** Ends the stream (`END`, the user stopped), off the caller's thread; [released] once it is closed. */
    override fun release(released: (() -> Unit)?) {
        this.released = true
        Thread({
            val s = session
            if (s != null) s.end(END_REASON) else closed("the screen closed")
            released?.let { main(Runnable(it)) }
        }, "remote-release").apply { isDaemon = true }.start()
    }

    /** The overlay drew [r]: how old it was then goes into `STATUS`'s `result_latency_ms`. */
    fun drawn(r: FrameResult) {
        val c = video?.clock ?: return
        latency.drawn(r.timestampNs, c(), System.nanoTime())
    }

    /** How old the drawn results were, the median over the last second; null without one. */
    fun latencyMs(): Double? = latency.median(System.nanoTime())

    /**
     * A still the screen took for the `STILL_REQUEST` its [Still.tag] names
     * (the still thread); it goes after the `FRAME` of its exposure. One
     * whose request is no longer waiting (answered, timed out, forgotten
     * with its connection) goes nowhere.
     */
    fun still(s: Still) {
        val id = s.tag?.let { t -> synchronized(asked) { asked.remove(t) } }?.id ?: return
        val r = s.result
        val o = JSONObject().put("id", id).put("ts_ns", s.timestampNs).put("w", s.width).put("h", s.height)
            .put("bytes", s.jpeg.size)
            .put("sha256", MessageDigest.getInstance("SHA-256").digest(s.jpeg).joinToString("") { "%02x".format(it) })
            .put("exposure_ns", r?.exposureNs ?: JSONObject.NULL)
            .put("iso", r?.iso ?: JSONObject.NULL)
            .put("focus_diopters", r?.focusDiopters?.takeIf { it.isFinite() }?.toDouble() ?: JSONObject.NULL)
            .put("physical_id", r?.physicalId ?: JSONObject.NULL)
            // the JPEG carries its exposure's timestamp, as its result does; no result in time: not paired
            .put("paired", if (r != null) "timestamp" else JSONObject.NULL)
            .put("same_request", true)
            .put("error", JSONObject.NULL)
        queueStill(s.timestampNs, StreamMessage.Still(o.toString(), s.jpeg))
    }

    /** The still for the `STILL_REQUEST` [tag] names failed: answered with why, and the host's engine is told (`PHOTO_FAILED`). */
    fun stillFailed(tag: String?, why: String) {
        val id = tag?.let { t -> synchronized(asked) { asked.remove(t) } }?.id ?: return
        failStill(id, why)
    }

    private fun failStill(id: String, why: String) {
        val o = JSONObject().put("id", id)
        for (k in listOf("ts_ns", "w", "h", "bytes", "sha256", "exposure_ns", "iso", "focus_diopters", "physical_id", "paired")) o.put(k, JSONObject.NULL)
        o.put("same_request", true).put("error", why)
        // with no host connected it goes nowhere, and the request no longer waits on the stream
        session?.send(StreamMessage.Still(o.toString(), ByteArray(0)))
    }

    // ── the stream's listener ───────────────────────────────────────────────

    override fun connected(host: StreamHello) {
        val o = try {
            host.obj()
        } catch (_: Exception) {
            null
        }
        val instance = o?.let { "${it.optJSONObject("clock")?.opt("boot")}/${it.opt("capture_id")}" }
        val before = hostInstance
        hostInstance = instance
        if (before != null && instance != before) onNewHost?.let { main(Runnable(it)) }
        changed(Link.Connected(o?.optJSONObject("engine")))
    }

    override fun keyFrame() {
        try {
            video?.keyFrame?.invoke()
        } catch (_: Exception) {
        }
    }

    override fun message(m: StreamMessage) {
        when {
            m is StreamMessage.Result -> drawResult(m)
            m !is StreamMessage.Json -> Unit
            m.type == StreamProtocol.COMMAND_ANSWER -> answered(m)
            m.type == StreamProtocol.MESSAGES -> messages(m)
            m.type == StreamProtocol.STILL_REQUEST -> stillAsked(m)
            m.type == StreamProtocol.CALIBRATION -> calibration(m)
            m.type == StreamProtocol.HOST_STATUS -> {
                hostStatus = try {
                    m.obj()
                } catch (_: Exception) {
                    return
                }
                onChange?.let { main(Runnable(it)) }
            }
        }
    }

    override fun lost(why: String) {
        forget("refused: the connection to the PC was lost ($why)")
        changed(Link.Lost(why))
    }

    override fun closed(why: String) {
        ticker?.shutdownNow()
        forget("refused: the stream to the PC is over ($why)")
        changed(Link.Closed(why))
    }

    override fun status(counters: JSONObject): JSONObject {
        val v = video
        val b = v?.bootMinusMono?.invoke() ?: 0L
        val p = pairing
        // the phone slept: the encoder's monotonic times moved against the results' boot time
        if (v?.monotonicOffsetNs != null && p != null && Math.abs(b - p.offsetNs) > HostedStreamer.SLEPT_NS) p.offsetNs = b
        val failure = try {
            v?.failure?.invoke()
        } catch (_: Exception) {
            null
        }
        val d = try {
            device()
        } catch (_: Exception) {
            JSONObject()
        }
        return counters
            .put("imu_dropped", imu?.dropped ?: 0L)
            .put("prepend_header_seen", prependSeen)
            .put("boot_minus_mono_ns", b)
            .put("result_latency_ms", latencyMs() ?: JSONObject.NULL)
            .put("encoder_failure", failure ?: JSONObject.NULL)
            .put("device", d)
    }

    // ── the encoder's side ──────────────────────────────────────────────────

    override fun output(ptsUs: Long, key: Boolean, accessUnit: ByteBuffer) {
        // frames while no host is connected go nowhere: the next connection starts at a key frame
        if (session?.connected != true) return
        val v = video ?: return
        if (key && !prependSeen && StreamPairing.beginsWithParameterSets(accessUnit, v.codec)) prependSeen = true
        pairing?.output(ptsUs, if (key) StreamProtocol.FLAG_KEY else 0, accessUnit, System.nanoTime())
    }

    override fun codecConfig(data: ByteArray) {
        synchronized(this) {
            if (codecConfig?.contentEquals(data) == true) return
            codecConfig = data.copyOf()
        }
        session?.codecConfig(data)
    }

    override fun result(frame: FilmFrame) {
        pairing?.result(frame, System.nanoTime())
    }

    // ── what the host sends ─────────────────────────────────────────────────

    /** A host's result, into [results] as the phone's own engine's would be, with the events made here. */
    private fun drawResult(m: StreamMessage.Result) {
        val out: FrameResult
        synchronized(resultLock) {
            out = results.writeBuffer()
            if (!StreamResults.fill(m, out)) return
            hostHeader = m.headerLen
            val state = out[H.CALIB_STATE]
            if (state == Calib.VERIFIED.toFloat() && calibState != state) events.updateAndGet { it or Ev.INTRINSICS_VERIFIED }
            calibState = state
            out.data[H.EVENTS] = events.getAndSet(0).toFloat()
            results.publish()
        }
        listener.onResult(out)
    }

    private fun answered(m: StreamMessage.Json) {
        val o = try {
            m.obj()
        } catch (_: Exception) {
            return
        }
        val seq = (o.opt("seq") as? Number)?.toLong() ?: return
        val done = answers.remove(seq) ?: return
        val answer = o.optString("answer", "")
        main(Runnable { done(answer) })
    }

    private fun stillAsked(m: StreamMessage.Json) {
        val id = try {
            m.obj().getString("id")
        } catch (_: Exception) {
            return
        }
        val exposureNs = try {
            video?.exposureNs?.invoke() ?: 0L
        } catch (_: Exception) {
            0L
        }
        val waitMs = stillWaitMs + 2 * exposureNs.coerceAtLeast(0L) / 1_000_000L
        val tag = synchronized(asked) {
            "s${nextTag++}".also { asked[it] = Asked(id, System.nanoTime() + waitMs * 1_000_000L, waitMs) }
        }
        listener.onStillAsked(tag)
    }

    /** The engine's status lines, parsed here, off the main thread; too long, or not an object, they are not shown. */
    private fun messages(m: StreamMessage.Json) {
        if (m.text.length > StreamProtocol.MAX_MESSAGES_LENGTH) return
        val o = try {
            m.obj()
        } catch (_: Exception) {
            return
        }
        main(Runnable { listener.onMessages(o) })
    }

    /**
     * A calibration the host's engine saved or deleted: kept, and the guided
     * flow's event for it goes with the next result. One longer than
     * [StreamProtocol.MAX_CALIBRATION_LENGTH] is not kept.
     */
    private fun calibration(m: StreamMessage.Json) {
        if (m.text.length > StreamProtocol.MAX_CALIBRATION_LENGTH) return
        val o = try {
            m.obj()
        } catch (_: Exception) {
            return
        }
        val name = o.opt("name") as? String ?: return
        if (name !in StreamProtocol.CALIBRATION_FILES || !o.has("content")) return
        val content = when (val c = o.opt("content")) {
            is JSONObject -> c
            JSONObject.NULL -> null
            else -> return
        }
        try {
            keep(name, content)
        } catch (_: Exception) {
            // not kept: the next scan starts from the file as it was
        }
        if (content == null) return
        val ev = when (name) {
            "live_intrinsics.json" -> Ev.INTRINSICS_SAVED
            "laser_plane.json" -> Ev.PLANE_SAVED
            else -> Ev.IMU_CALIB_SAVED
        }
        events.updateAndGet { it or ev }
    }

    // ── frames, stills, sensors ─────────────────────────────────────────────

    /** The pairing's frame, under its lock: to the queue, and the stills that waited for it after it. */
    private fun sendFrame(ptsUs: Long, flags: Int, record: String, accessUnit: ByteBuffer) {
        session?.frame(ptsUs, flags, record, accessUnit)
        releaseStills()
    }

    private fun queueStill(tsNs: Long, still: StreamMessage.Still) {
        synchronized(stills) {
            if ((pairing?.lastSentNs ?: Long.MAX_VALUE) >= tsNs) session?.send(still)
            else stills += Waiting(tsNs, still, System.nanoTime())
        }
    }

    /** The stills whose `FRAME` has gone, or that waited too long for one that will not come. */
    private fun releaseStills() {
        synchronized(stills) {
            if (stills.isEmpty()) return
            val now = System.nanoTime()
            val sent = pairing?.lastSentNs ?: Long.MAX_VALUE
            val it = stills.iterator()
            while (it.hasNext()) {
                val w = it.next()
                if (sent >= w.tsNs || now - w.sinceNs >= HostedStreamer.STILL_FRAME_WAIT_NS || session?.connected != true) {
                    it.remove()
                    session?.send(w.still)
                }
            }
        }
    }

    /** Every [tickMs]: the video, the outputs that waited too long for their results, the stills, the requests the camera left unanswered, the sensors. */
    private fun tick() {
        try {
            videoBroke()
            pairing?.expire(System.nanoTime())
            releaseStills()
            expireAsked()
            drainImu()
        } catch (_: Exception) {
            // the next tick tries again
        }
    }

    /**
     * The video broke off for good (the camera refused the film, the
     * encoder failed): the PC would get nothing more, so the stream ends
     * with why (`END`), and the screen hears it is over ([Link.Closed]).
     */
    private fun videoBroke() {
        val why = try {
            video?.failure?.invoke()
        } catch (_: Exception) {
            null
        } ?: return
        val s = session ?: return
        if (!videoFailed.compareAndSet(false, true)) return
        Thread({ s.end("the video to the PC broke off: $why") }, "remote-video-end").apply { isDaemon = true }.start()
    }

    /** A still the camera says nothing more about (its JPEG lost with a rebuilt session, the camera closed) fails. */
    private fun expireAsked() {
        val now = System.nanoTime()
        val late = synchronized(asked) {
            val l = asked.entries.filter { now - it.value.untilNs >= 0 }
            l.map { it.value }.also { l.map { it.key }.forEach(asked::remove) }
        }
        for (a in late) failStill(a.id, "the camera delivered no photograph within ${a.waitMs} ms")
    }

    /**
     * What the sensors gave since the last tick, as one `IMU` message to the
     * host that is connected, when the `HELLO` told it of them; nothing is
     * kept for one that is not.
     */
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

    // ── the connection's end ────────────────────────────────────────────────

    /**
     * The commands waiting for an answer get [why]. The host's still
     * requests are answered `connection lost`, and the stills that waited
     * for their `FRAME` go now: no host takes them, and none of them waits
     * on the stream any more ([StreamSession.send]); a still the camera
     * takes later for one of them goes nowhere.
     */
    private fun forget(why: String) {
        val waiting = synchronized(commandLock) {
            answers.values.toList().also { answers.clear() }
        }
        for (done in waiting) main(Runnable { done(why) })
        val dropped = synchronized(asked) { asked.values.toList().also { asked.clear() } }
        for (a in dropped) failStill(a.id, "connection lost")
        synchronized(stills) {
            for (w in stills) session?.send(w.still)
            stills.clear()
        }
    }

    private fun changed(l: Link) {
        link = l
        onChange?.let { main(Runnable(it)) }
    }

    companion object {
        /** What the phone reads when its engine is on a PC: everything but `CLOUD`, which the scan screen does not draw (its results carry the cloud's dots). */
        val ACCEPTS = StreamProtocol.PHONE_ACCEPTS - StreamProtocol.CLOUD
        /** The `END` reason when the screen stops the stream. */
        const val END_REASON = "stop"
        /** A still the camera says nothing more about fails after this plus twice its exposure, as a hosted stream's does. */
        const val STILL_WAIT_MS = 10_000L
    }
}
