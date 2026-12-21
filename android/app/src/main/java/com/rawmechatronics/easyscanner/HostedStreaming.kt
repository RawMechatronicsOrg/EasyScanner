package com.rawmechatronics.easyscanner

import org.json.JSONArray
import org.json.JSONObject
import java.io.IOException
import java.net.ServerSocket
import java.nio.ByteBuffer
import java.security.MessageDigest
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.ScheduledExecutorService
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock

/*
 * The hosted stream (`docs/STREAM.md`, "Hosted"): a host that has locked the
 * camera opens a stream with `POST /stream/open`, connects to the port the
 * answer names and receives every encoded frame with its capture result, the
 * IMU and the clock exchanges as they come, until `POST /stream/close` or its
 * `END`. One stream at a time, never beside a recording. No Android classes:
 * the camera's stream side is behind [HostedStreamVideo], the sensors behind
 * [HostedImu], and all of this runs in JVM tests.
 */

/** What a stream is filmed with: `POST /stream/open`'s body with its defaults. */
data class StreamFilm(
    val fps: Int = 30,
    val bitrate: Int = 20_000_000,
    val bitrateMode: String = FilmFiles.MODE_VBR,
    /** The film is the largest size of the sensor's aspect the encoder takes at [fps], no longer than this. */
    val maxLongSide: Int = 1920,
    val keyFrameS: Int = 1,
    /** 0: no IMU. */
    val imuHz: Int = 0,
    /** Ask for `KEY_LOW_LATENCY` where the encoder has `FEATURE_LowLatency`. */
    val lowLatency: Boolean = true,
    /** Null: the locked profile's. */
    val exposureNs: Long? = null,
    val iso: Int? = null,
    /** The phone draws the host's results: its `HELLO` accepts `RESULT` and `CLOUD`. */
    val results: Boolean = true,
    /** The phone keeps the calibrations the host's engine saves: its `HELLO` accepts `CALIBRATION`. */
    val calibration: Boolean = false,
)

/** What the encoder and the camera hand a stream, on their own threads; each call returns at once. */
interface StreamVideoSink {
    /** One encoded frame (not codec configuration): [accessUnit], Annex B, from its position to its limit, read before this returns. */
    fun output(ptsUs: Long, key: Boolean, accessUnit: ByteBuffer)

    /** The encoder's codec configuration, Annex B: VPS, SPS, PPS (HEVC) or SPS, PPS (AVC). */
    fun codecConfig(data: ByteArray)

    /** The capture result of a frame that went to the encoder. */
    fun result(frame: FilmFrame)
}

/** What [HostedStreamVideo.open] set up. */
class StreamVideoSpec(
    /** How the film is made, for the camera block ([FilmFiles.cameraJson]); its `chunk_s` says nothing: the host cuts the chunks. */
    val film: FilmSpec,
    /** The encoder was given `KEY_PREPEND_HEADER_TO_SYNC_FRAMES`. */
    val prependHeaderRequested: Boolean,
    /** The encoder was given `KEY_LOW_LATENCY`. */
    val lowLatency: Boolean,
    /**
     * The `camera` section of the engine configuration the phone would give
     * its own engine for this camera ([AppSettings.nativeConfig]): `id`,
     * `guess`, `focus_diopters`, `timestamp_source`.
     */
    val engineCamera: JSONObject,
)

/**
 * The stream side of the node's camera: an encoder next to the full-size
 * stills on the locked profile, fed only while a host is connected. Camera2
 * in the app ([HostedCamera2]), a fake in the tests. [HostedCameraException]
 * when the camera cannot.
 */
interface HostedStreamVideo {
    /** The camera clock: the frames', the stills', the pings'. */
    val clock: () -> Long

    /** `sensor` or `monotonic`: the clock of the encoder's presentation times (`docs/STREAM.md`, "Android 12"). */
    val videoTimebase: String

    /** Why the video broke off; null while it can go on. */
    val failure: String?

    /** The phone, for the `HELLO`'s `device`; its `appVersion` is the node's. */
    val device: CaptureDevice

    /** `elapsedRealtimeNanos − System.nanoTime()`, the tightest of three reads ([CaptureFiles.bootMinusMono]). */
    fun bootMinusMonoNs(): Long

    /** Sets the encoder up next to the stills for [film]; its outputs, its configuration and the frames' results go to [sink]. Blocks until done. */
    fun open(film: StreamFilm, sink: StreamVideoSink): StreamVideoSpec

    /** The camera feeds the encoder from now on ([on]: a host is connected), or no longer. Blocks until done. */
    fun feed(on: Boolean)

    /** The encoder is to give a sync frame next. Returns at once: it is called on the encoder's own thread too. */
    fun keyFrame()

    /**
     * A full-resolution still in one request with the next frame that goes to
     * the encoder, so the still and that frame have the same time. As
     * [HostedCamera.shoot]: [onExposed], then exactly one of [onJpeg] (with
     * how the JPEG was paired: `timestamp` or `order`) and [onFailed].
     */
    fun still(onExposed: (HostedFrame) -> Unit, onJpeg: (jpeg: ByteArray, width: Int, height: Int, paired: String) -> Unit, onFailed: (String) -> Unit)

    /** The encoder goes; the camera is the stills' alone again. */
    fun close()

    /** The phone's calibration files ([CaptureFiles.CALIBRATION_FILES]) it has, by name, each as its JSON object. */
    fun calibrationFiles(): JSONObject = JSONObject()

    /** A calibration the host's engine saved ([content]) or deleted (null), kept as the phone's own engine would keep it. */
    fun keepCalibration(name: String, content: JSONObject?) {}
}

/** A stream request that cannot be done: [status] is the HTTP answer. */
class StreamException(val status: Int, message: String) : Exception(message)

/**
 * The node's streams (`/stream/open`, `/stream/close`, `capabilities.stream`,
 * `status.stream`). A stream is open from its open until a close, the
 * host's `END`, or 60 s without a host ([HostedStream]); it runs on a
 * [StreamSession], listens on [port] through [listen], pairs the encoder's
 * outputs with their results ([StreamPairing]), sends the IMU about every
 * [tickMs] while a host is connected, takes the stills the host asks for, and
 * adds the app's keys to every `STATUS`.
 */
class HostedStreamer(
    private val camera: HostedCamera,
    private val appVersion: String,
    /** The port a host connects to: Settings' *Stream port*. */
    val port: Int,
    /** A socket listening on a port, on the address the node listens on. */
    private val listen: (Int) -> ServerSocket,
    private val timing: StreamTiming = StreamTiming(),
    private val tickMs: Long = TICK_MS,
) {
    private val ops = ReentrantLock()
    @Volatile private var current: Stream? = null
    /** The stream closed last and its close's answer: a close sent again is answered with it. */
    @Volatile private var last: Pair<String, JSONObject>? = null

    /** What the phone's screen shows of the stream that is open: the host's results, cloud and status ([StreamScreen]). */
    val screen = StreamScreen()

    /** A stream is open: the profile, the stills and recordings wait for its close. */
    val isOpen: Boolean get() = current != null

    /** `capabilities.stream`; null on a phone that cannot stream. */
    fun capabilities(): JSONObject? {
        val video = camera.stream() ?: return null
        val imu = camera.imu()?.takeIf { it.sensors.isNotEmpty() }?.let { i ->
            JSONObject().put("kinds", JSONArray(i.sensors.map { it.kind })).put("max_hz", i.maxHz)
        }
        return JSONObject().put("version", VERSION).put("schema", StreamProtocol.SCHEMA).put("routes", JSONArray(ROUTES))
            .put("port", port).put("video_timebase", video.videoTimebase).put("imu", imu ?: JSONObject.NULL)
    }

    /** `capabilities.stream_refusal`: why not, on a phone that cannot stream. */
    fun refusal(): String? = if (camera.stream() == null) camera.streamRefusal() ?: "this camera cannot stream" else null

    /** `status.stream`: the open stream, or null. */
    fun status(): JSONObject? = current?.let { JSONObject().put("stream_id", it.id).put("connected", it.session?.connected == true) }

    // ── open ────────────────────────────────────────────────────────────────

    /** `POST /stream/open`. [busy]: why the node cannot stream now for its own reasons (a recording is open); null when it can. */
    fun open(body: JSONObject, busy: String?): JSONObject = ops.withLock {
        val imu = camera.imu()?.takeIf { it.sensors.isNotEmpty() }
        val film = film(body, imu != null)
        val video = camera.stream() ?: throw StreamException(404, "this phone cannot stream: ${refusal()}")
        current?.let { throw StreamException(409, "stream ${it.id} is open; close it first") }
        busy?.let { throw StreamException(409, it) }
        if (film.imuHz > 0 && imu == null) throw StreamException(409, "this phone has no gyroscope or accelerometer: open without imu_hz")
        val c = camera.state()
        if (c.state != "ready") throw StreamException(503, "camera is ${c.state}" + (c.lastError?.let { ": $it" } ?: ""))
        val profile = c.profile
        if (c.mode != "locked" || profile == null) throw StreamException(409, "no locked profile: POST /lock first")
        // the encoder joins the camera's session: a white balance only frozen where the metering left it would not be kept
        if (profile.wbMode != "manual") throw StreamException(409, "the locked white balance is frozen, not set by hand: this camera cannot keep it across the stream")
        if (film.exposureNs == null && profile.exposureNs > 1_000_000_000L / film.fps) {
            throw StreamException(409, "the locked exposure of ${profile.exposureNs / 1e6} ms does not fit a frame at ${film.fps} fps: send exposure_ns (and iso) for the stream")
        }
        val server = try {
            listen(port)
        } catch (e: IOException) {
            throw StreamException(503, "the stream port $port cannot be opened: ${e.message}")
        }
        val s = Stream(StreamProtocol.newStreamId(), film, video, imu?.takeIf { film.imuHz > 0 })
        try {
            s.start(server)
        } catch (e: HostedCameraException) {
            close(server)
            throw StreamException(503, e.message ?: "the camera cannot stream")
        } catch (e: Exception) {
            close(server)
            throw StreamException(500, "the stream cannot be set up: ${e.message ?: e.javaClass.simpleName}")
        }
        current = s
        s.answer
    }

    private fun film(b: JSONObject, hasImu: Boolean): StreamFilm {
        fun given(key: String) = b.has(key) && !b.isNull(key)
        fun whole(key: String, range: IntRange, default: Int): Int {
            if (!given(key)) return default
            val v = (b.get(key) as? Number)?.toDouble()
            if (v == null || v.isNaN() || v != Math.floor(v) || v < range.first || v > range.last) {
                throw StreamException(400, "$key must be a whole number ${range.first}..${range.last}")
            }
            return v.toInt()
        }
        fun flag(key: String, default: Boolean): Boolean =
            if (!given(key)) default else b.get(key) as? Boolean ?: throw StreamException(400, "$key must be true or false")
        fun positive(key: String): Long? {
            if (!given(key)) return null
            val v = (b.get(key) as? Number)?.toDouble()
            if (v == null || v.isNaN() || v.isInfinite() || v < 1 || v != Math.floor(v)) throw StreamException(400, "$key must be a positive whole number or null")
            return v.toLong()
        }
        val fps = whole("fps", 1..120, 30)
        val bitrate = if (given("bitrate")) {
            val v = (b.get("bitrate") as? Number)?.toDouble()
            if (v == null || v.isNaN() || v < 1e6 || v > 1e9) throw StreamException(400, "bitrate must be 1000000..1000000000")
            v.toInt()
        } else DEFAULT_BITRATE
        val mode = if (given("bitrate_mode")) b.get("bitrate_mode") as? String else FilmFiles.MODE_VBR
        if (mode != FilmFiles.MODE_VBR && mode != FilmFiles.MODE_CQ) throw StreamException(400, "bitrate_mode must be vbr or cq")
        val exposure = positive("exposure_ns")
        if (exposure != null && exposure > 1_000_000_000L / fps) throw StreamException(400, "an exposure of $exposure ns does not fit a frame at $fps fps")
        val iso = positive("iso")
        if (iso != null && iso > Int.MAX_VALUE) throw StreamException(400, "iso must be a positive whole number or null")
        return StreamFilm(
            fps = fps, bitrate = bitrate, bitrateMode = mode,
            maxLongSide = whole("max_long_side", 160..4096, 1920),
            keyFrameS = whole("key_frame_s", 1..60, 1),
            imuHz = whole("imu_hz", 0..1000, if (hasImu) DEFAULT_IMU_HZ else 0),
            lowLatency = flag("low_latency", true),
            exposureNs = exposure, iso = iso?.toInt(),
            results = flag("results", true),
            calibration = flag("calibration", false),
        )
    }

    // ── close ───────────────────────────────────────────────────────────────

    /**
     * `POST /stream/close`: what waits goes, then `END`; answered once the
     * stream is closed, with the counters of its last `STATUS`. Idempotent.
     */
    fun close(body: JSONObject): JSONObject = ops.withLock {
        val want = if (body.has("stream_id") && !body.isNull("stream_id")) {
            body.get("stream_id") as? String ?: throw StreamException(400, "stream_id must be a string")
        } else null
        val s = current
        if (s == null) {
            val l = last
            return@withLock if (l != null && (want == null || want == l.first)) l.second
            else JSONObject().put("stream_id", JSONObject.NULL).put("state", CLOSED)
        }
        if (want != null && want != s.id) throw StreamException(409, "stream $want is not the one open (${s.id})")
        s.end(CLOSE_REASON)
    }

    /** Closes the stream that is open, as the node stops ([reason]: why, its `END`'s). */
    fun shutdown(reason: String = "the node was stopped") {
        ops.withLock { current?.end(reason) }
    }

    /**
     * The phone's Wi-Fi address is [next] now. The stream that is open
     * listens on the address it opened on: it ends (`END`, [ADDRESS_CHANGED])
     * only when that is another, and the PC opens one on [next]. With no
     * address for a while (a short Wi-Fi drop) the stream waits, and its host
     * connects again once the address is back; with none for 60 s it is
     * given up as any stream without a host is (`docs/STREAM.md`). Waits
     * for the stream to close.
     */
    fun addressChanged(next: String) {
        ops.withLock {
            val s = current ?: return
            val at = s.listensOn ?: return
            if (at != next) s.end(ADDRESS_CHANGED)
        }
    }

    private fun close(server: ServerSocket) {
        try {
            server.close()
        } catch (_: IOException) {
        }
    }

    // ── one stream ──────────────────────────────────────────────────────────

    private class Waiting(val tsNs: Long, val still: StreamMessage.Still, val sinceNs: Long)

    private inner class Stream(val id: String, val film: StreamFilm, val video: HostedStreamVideo, val imu: HostedImu?) : StreamListener, StreamVideoSink {
        @Volatile var session: StreamSession? = null
        /** The address its socket listens on; null on every address. */
        var listensOn: String? = null
            private set
        private var hosted: HostedStream? = null
        lateinit var answer: JSONObject
        private lateinit var spec: StreamVideoSpec
        private lateinit var pairing: StreamPairing
        private var ticker: ScheduledExecutorService? = null
        private val monotonic = video.videoTimebase == MONOTONIC
        /** Read at the open: the `HELLO`'s and the pairing's until the phone sleeps. */
        private var bootMinusMono = 0L
        @Volatile private var prependSeen = false
        @Volatile private var feedFailure: String? = null
        /** One change of the feed at a time ([feedAsConnected]). */
        private val feedLock = Any()
        private var config: ByteArray? = null
        /** `STILL`s that wait for the `FRAME` of their exposure. */
        private val stills = ArrayList<Waiting>()
        private val over = AtomicBoolean(false)
        private val done = CountDownLatch(1)
        @Volatile private var final: JSONObject? = null

        /** Sets the stream up; on failure nothing of it is left running. */
        fun start(server: ServerSocket) {
            listensOn = server.inetAddress?.takeIf { !it.isAnyLocalAddress }?.hostAddress
            bootMinusMono = video.bootMinusMonoNs()
            pairing = StreamPairing(film.fps, if (monotonic) bootMinusMono else 0L, ::sendFrame)
            spec = video.open(film, this)
            try {
                imu?.listen(film.imuHz)
                val accepts = StreamProtocol.PHONE_ACCEPTS.filter {
                    (film.results || (it != StreamProtocol.RESULT && it != StreamProtocol.CLOUD)) && (film.calibration || it != StreamProtocol.CALIBRATION)
                }
                val extra = JSONObject()
                    .put("device", deviceJson()).put("video", videoJson()).put("clocks", clocksJson())
                    .put("camera", cameraJson()).put("imu", imuJson() ?: JSONObject.NULL)
                    .put("engine_camera", spec.engineCamera).put("calibration", video.calibrationFiles())
                screen.begin(video.clock)
                val s = StreamSession(id, StreamProtocol.phoneHello(id, appVersion, accepts, extra), video.clock, this, timing)
                session = s
                ticker = Executors.newSingleThreadScheduledExecutor { r -> Thread(r, "stream-tick").apply { isDaemon = true } }.also {
                    it.scheduleWithFixedDelay({ tick() }, tickMs, tickMs, TimeUnit.MILLISECONDS)
                }
                hosted = HostedStream(s, server).start()
                answer = JSONObject().put("stream_id", id).put("port", server.localPort).put("state", "listening")
                    .put("video", videoJson()).put("clocks", clocksJson()).put("camera", cameraJson()).put("imu", imuJson() ?: JSONObject.NULL)
            } catch (e: Exception) {
                // never opened: its close is this, and leaves no answer behind
                over.set(true)
                ticker?.shutdownNow()
                session?.abandon("the stream could not be set up")
                screen.end()
                quietly { imu?.stopListening() }
                quietly { video.close() }
                throw e
            }
        }

        private fun deviceJson() = video.device.let { d ->
            JSONObject().put("platform", "android").put("manufacturer", d.manufacturer ?: JSONObject.NULL)
                .put("model", d.model ?: JSONObject.NULL).put("sdk", d.sdk ?: JSONObject.NULL).put("app_version", appVersion)
        }

        private fun videoJson() = JSONObject().put("encoder", spec.film.encoder)
            .put("prepend_header_requested", spec.prependHeaderRequested).put("low_latency", spec.lowLatency)

        private fun clocksJson() = JSONObject().put("timestamp_source", spec.film.timestampSource)
            .put("video_timebase", video.videoTimebase).put("boot_minus_mono_ns", bootMinusMono)

        /** The camera block with the capture's additions (`docs/CAPTURE.md`, `capture.json`); `chunk_s` null: the host cuts the chunks. */
        private fun cameraJson(): JSONObject {
            val intrinsics = try {
                HostedCalibration.at(camera.calibration(), spec.film.focusDiopters)
            } catch (_: RuntimeException) {
                null
            }
            return CaptureFiles.camera(spec.film, intrinsics, monotonic, autoExposure = false, focusLocked = true, videoColor = null)
                .put("chunk_s", JSONObject.NULL)
        }

        /** The `easyscanner.imu.v1` header the IMU files would have, without `chunk` and `dropped`; null without `imu_hz`. */
        private fun imuJson(): JSONObject? = imu?.let {
            JSONObject(ImuFiles.header(1, film.imuHz, spec.film.timestampSource, bootMinusMono, it.sensors, 0)).apply {
                remove("chunk")
                remove("dropped")
            }
        }

        // ── the session's listener ──────────────────────────────────────────

        override fun connected(host: StreamHello) = feedAsConnected()

        override fun lost(why: String) = feedAsConnected()

        /**
         * The camera feeds the encoder exactly while a host is connected, as
         * the session has it now. A connection that takes a silent one's place
         * begins before the old one's reader hears it is over, so the old one's
         * loss may come after the new one's start: each change applies what
         * holds when it runs, one at a time, and the last one is right.
         */
        private fun feedAsConnected() = synchronized(feedLock) {
            val on = session?.connected == true && !over.get()
            screen.connected = on
            try {
                video.feed(on)
                if (on) feedFailure = null
            } catch (e: Exception) {
                if (on) feedFailure = "the camera does not feed the encoder: ${e.message ?: e.javaClass.simpleName}"
            }
        }

        override fun keyFrame() {
            quietly { video.keyFrame() }
        }

        override fun message(m: StreamMessage) {
            // the results and the cloud to the screen, which draws them over its picture; how old they were then is in STATUS
            when {
                m is StreamMessage.Result -> screen.result(m)
                m is StreamMessage.Cloud -> screen.cloud(m)
                m is StreamMessage.Json && m.type == StreamProtocol.STILL_REQUEST -> still(m)
                m is StreamMessage.Json && m.type == StreamProtocol.CALIBRATION -> calibration(m)
                m is StreamMessage.Json && m.type == StreamProtocol.MESSAGES -> screen.messages(m.text)
                m is StreamMessage.Json && m.type == StreamProtocol.HOST_STATUS -> screen.hostStatus(m.text)
            }
        }

        override fun status(counters: JSONObject): JSONObject {
            val b = video.bootMinusMonoNs()
            // the phone slept: the encoder's monotonic times moved against the results' boot time
            if (monotonic && Math.abs(b - pairing.offsetNs) > SLEPT_NS) pairing.offsetNs = b
            val device = camera.device()
            device.remove("storage_free_bytes")
            return counters
                .put("imu_dropped", imu?.dropped ?: 0L)
                .put("prepend_header_seen", prependSeen)
                .put("boot_minus_mono_ns", b)
                .put("result_latency_ms", screen.latencyMs() ?: JSONObject.NULL)
                .put("encoder_failure", feedFailure ?: video.failure ?: JSONObject.NULL)
                .put("device", device)
        }

        override fun closed(why: String) {
            if (!over.compareAndSet(false, true)) return
            try {
                ticker?.shutdownNow()
                screen.end()
                synchronized(feedLock) { quietly { video.feed(false) } }
                quietly { video.close() }
                quietly { imu?.stopListening() }
                synchronized(stills) { stills.clear() }
                val s = session
                val o = if (s != null) status(s.counters()) else JSONObject()
                o.put("stream_id", id).put("state", CLOSED).put("reason", why)
                final = o
                last = id to o
            } finally {
                if (current === this) current = null
                done.countDown()
            }
        }

        /** Ends the stream on purpose and waits for it to be closed: the answer of the close. */
        fun end(reason: String): JSONObject {
            hosted?.close(reason)
            done.await(CLOSE_WAIT_MS, TimeUnit.MILLISECONDS)
            // not "closed" while it is not: the host asks again
            return final ?: throw StreamException(503, "stream $id is still closing; ask again")
        }

        // ── the encoder's side ─────────────────────────────────────────────

        override fun output(ptsUs: Long, key: Boolean, accessUnit: ByteBuffer) {
            // frames while no host is connected go nowhere: the next connection starts at a key frame
            if (session?.connected != true) return
            if (key && !prependSeen && StreamPairing.beginsWithParameterSets(accessUnit, spec.film.codec)) prependSeen = true
            pairing.output(ptsUs, if (key) StreamProtocol.FLAG_KEY else 0, accessUnit, System.nanoTime())
        }

        override fun codecConfig(data: ByteArray) {
            synchronized(this) {
                if (config?.contentEquals(data) == true) return
                config = data.copyOf()
            }
            session?.codecConfig(data)
        }

        override fun result(frame: FilmFrame) {
            pairing.result(frame, System.nanoTime())
        }

        /** The pairing's frame, under its lock: to the queue, and the stills that waited for it after it. */
        private fun sendFrame(ptsUs: Long, flags: Int, record: String, accessUnit: ByteBuffer) {
            session?.frame(ptsUs, flags, record, accessUnit)
            releaseStills()
        }

        /** Every [tickMs]: the outputs that waited too long for their results, the stills, the IMU. */
        private fun tick() {
            try {
                pairing.expire(System.nanoTime())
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
            if (!s.connected) return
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

        // ── stills ─────────────────────────────────────────────────────────

        private fun still(m: StreamMessage.Json) {
            val id = try {
                m.obj().getString("id")
            } catch (_: Exception) {
                return
            }
            val exposed = AtomicReference<HostedFrame?>()
            val answered = AtomicBoolean(false)
            fun failed(why: String) {
                if (!answered.compareAndSet(false, true)) return
                val f = exposed.get()
                queueStill(f?.sensorTimestampNs, stillJson(id, f, null, why), ByteArray(0))
            }
            if (over.get()) return failed("the stream is closing")
            try {
                video.still(
                    onExposed = { exposed.set(it) },
                    onJpeg = { jpeg, w, h, paired ->
                        if (answered.compareAndSet(false, true)) {
                            val f = exposed.get()
                            queueStill(f?.sensorTimestampNs, stillJson(id, f, Triple(jpeg, w to h, paired), null), jpeg)
                        }
                    },
                    onFailed = { failed(it) },
                )
            } catch (e: Exception) {
                failed(e.message ?: e.javaClass.simpleName)
            }
        }

        /** A `STILL`'s object (`docs/STREAM.md`, "STILL"): a `stills.jsonl` line without `n` and `file`, plus `error`. */
        private fun stillJson(id: String, f: HostedFrame?, jpeg: Triple<ByteArray, Pair<Int, Int>, String>?, error: String?): String {
            val o = JSONObject().put("id", id)
                .put("ts_ns", f?.sensorTimestampNs ?: JSONObject.NULL)
                .put("w", jpeg?.second?.first ?: JSONObject.NULL)
                .put("h", jpeg?.second?.second ?: JSONObject.NULL)
                .put("bytes", jpeg?.first?.size ?: JSONObject.NULL)
                .put("sha256", jpeg?.first?.let { b -> MessageDigest.getInstance("SHA-256").digest(b).joinToString("") { "%02x".format(it) } } ?: JSONObject.NULL)
                .put("exposure_ns", f?.exposureNs ?: JSONObject.NULL)
                .put("iso", f?.iso ?: JSONObject.NULL)
                .put("focus_diopters", f?.focusDiopters?.takeIf { it.isFinite() }?.toDouble() ?: JSONObject.NULL)
                .put("physical_id", f?.physicalCameraId ?: JSONObject.NULL)
                .put("paired", jpeg?.third ?: JSONObject.NULL)
                .put("same_request", true)
                .put("error", error ?: JSONObject.NULL)
            if (jpeg != null) {
                // the app's calibration, only where it holds at the still's focus
                val k = try {
                    HostedCalibration.at(camera.calibration(), f?.focusDiopters?.toDouble())
                } catch (_: RuntimeException) {
                    null
                }
                if (k != null) o.put("intrinsics", k)
            }
            return o.toString()
        }

        /** A `STILL` goes after the `FRAME` of its exposure ([tsNs]; null: none happened), and is never dropped. */
        private fun queueStill(tsNs: Long?, json: String, jpeg: ByteArray) {
            val m = StreamMessage.Still(json, jpeg)
            synchronized(stills) {
                if (tsNs == null || pairing.lastSentNs >= tsNs) session?.send(m)
                else stills += Waiting(tsNs, m, System.nanoTime())
            }
        }

        /** The stills whose `FRAME` has gone, or that waited [STILL_FRAME_WAIT_NS] for one that will not come. */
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

        // ── calibration ────────────────────────────────────────────────────

        /**
         * A calibration the host's engine saved (`content` an object) or
         * deleted (`null`), kept only when the open asked for it, only under
         * one of the three names, and only at most [StreamProtocol.MAX_CALIBRATION_LENGTH]
         * long; one without `content` is neither, as for [RemoteEngine].
         */
        private fun calibration(m: StreamMessage.Json) {
            if (!film.calibration || m.text.length > StreamProtocol.MAX_CALIBRATION_LENGTH) return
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
            quietly { video.keepCalibration(name, content) }
        }
    }

    private inline fun quietly(block: () -> Unit) {
        try {
            block()
        } catch (_: Exception) {
        }
    }

    companion object {
        /** `capabilities.stream.version`. */
        const val VERSION = 1
        val ROUTES = listOf("POST /stream/open", "POST /stream/close")
        const val CLOSED = "closed"
        const val MONOTONIC = "monotonic"
        const val SENSOR = "sensor"
        const val DEFAULT_BITRATE = 20_000_000
        /** `imu_hz` where the body gives none and the phone has the sensors. */
        const val DEFAULT_IMU_HZ = 200
        /** The `END` reason of `POST /stream/close`. */
        const val CLOSE_REASON = "close"
        /** The `END` reason when the phone's Wi-Fi address is not the one the stream listens on any more. */
        const val ADDRESS_CHANGED = "the phone's Wi-Fi address changed"
        /** The IMU is drained, and outputs that waited too long go, this often. */
        const val TICK_MS = 20L
        /** `boot_minus_mono_ns` moved by more than this: the phone slept. */
        const val SLEPT_NS = 1_000_000L
        /** A still waits this long at most for the `FRAME` of its exposure. */
        const val STILL_FRAME_WAIT_NS = 1_000_000_000L
        /** How long a close waits for the stream to be closed. */
        const val CLOSE_WAIT_MS = 10_000L
    }
}
