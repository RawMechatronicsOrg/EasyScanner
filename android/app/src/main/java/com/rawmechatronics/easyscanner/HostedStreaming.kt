package com.rawmechatronics.easyscanner

import org.json.JSONArray
import org.json.JSONObject
import java.io.IOException
import java.net.ServerSocket
import java.nio.ByteBuffer
import java.util.concurrent.CountDownLatch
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
    /** Null: what [FilmVideo.streamBitrate] gives the size the stream gets. */
    val bitrate: Int? = null,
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
    /** The phone draws what the host makes: its `HELLO` accepts `RESULT`, `CLOUD`, `POSE`, `ROOM` and `PICTURE`. */
    val results: Boolean = true,
    /** The phone keeps the calibrations the host's engine saves: its `HELLO` accepts `CALIBRATION`. */
    val calibration: Boolean = false,
    /** `hevc` or `avc`: only that codec; null: HEVC where an encoder takes the film, else AVC. */
    val codec: String? = null,
    /** For experiments: `MediaFormat` keys set on the encoder after the stream's own, each an integer, or null to take the key away. */
    val encoderKeys: Map<String, Int?> = emptyMap(),
    /** Another clock the phone exchanges times with while it streams, at this URL (a strobe's); null: none but the host's. */
    val clockUrl: String? = null,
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

    /** `video_color` from the encoder's output format ([CameraBlock.color]); null until the encoder has given its format, which it does once it is fed. */
    fun color(): JSONObject? = null

    /** A calibration the host's engine saved ([content]) or deleted (null), kept as the phone's own engine would keep it. */
    fun keepCalibration(name: String, content: JSONObject?) {}
}

/** A stream request that cannot be done: [status] is the HTTP answer. */
class StreamException(val status: Int, message: String) : Exception(message)

/**
 * The node's streams (`/stream/open`, `/stream/close`, `capabilities.stream`,
 * `status.stream`). A stream is open from its open until a close, the
 * host's `END`, or 60 s without a host ([HostedStream]); it listens on
 * [port] through [listen], feeds the camera's encoder only while a host is
 * connected, takes the stills the host asks for, and keeps the calibrations
 * it sends. The phone's half of the stream is a [StreamUplink], as the
 * phone-led one's is: the encoder's outputs paired with their results, the
 * IMU about every [tickMs] while a host is connected, the stills after their
 * `FRAME`, the app's keys in every `STATUS`.
 */
class HostedStreamer(
    private val camera: HostedCamera,
    private val appVersion: String,
    /** The port a host connects to: Settings' *Stream port*. */
    val port: Int,
    /** A socket listening on a port, on the address the node listens on. */
    private val listen: (Int) -> ServerSocket,
    private val timing: StreamTiming = StreamTiming(),
    private val tickMs: Long = StreamUplink.TICK_MS,
    /** The clock a stream exchanges times with besides its host's, at its URL. */
    private val clockClient: (String) -> ClockClient = { ClockClient(it) },
    private val clockPeriodMs: Long = ClockLogger.PERIOD_MS,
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
            .put("port", port).put("video_timebase", video.videoTimebase).put("imu", imu ?: JSONObject.NULL).put("clock", true)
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
        // what is only frozen the camera meters and freezes anew, for the encoder joins its session ([HostedStreamVideo.open]); by hand it takes none
        if (profile.exposureFrozen && (film.exposureNs != null || film.iso != null)) {
            throw StreamException(409, "this camera takes no exposure_ns and no iso: open the stream without them, it films with what it meters then")
        }
        if (!profile.exposureFrozen && film.exposureNs == null && profile.exposureNs > 1_000_000_000L / film.fps) {
            throw StreamException(409, "the locked exposure of ${profile.exposureNs / 1e6} ms does not fit a frame at ${film.fps} fps: send exposure_ns (and iso) for the stream")
        }
        val clock = film.clockUrl?.let(clockClient)
        try {
            // a strobe that does not answer lights no frame
            clock?.exchange(video.clock)
        } catch (e: ClockException) {
            throw StreamException(502, "the clock does not answer: ${e.message}")
        }
        val server = try {
            listen(port)
        } catch (e: IOException) {
            throw StreamException(503, "the stream port $port cannot be opened: ${e.message}")
        }
        val s = try {
            Stream(StreamProtocol.newStreamId(), film, video, imu?.takeIf { film.imuHz > 0 }, clock).also { it.start(server) }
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
        } else null
        val mode = if (given("bitrate_mode")) b.get("bitrate_mode") as? String else FilmFiles.MODE_VBR
        if (mode != FilmFiles.MODE_VBR && mode != FilmFiles.MODE_CQ) throw StreamException(400, "bitrate_mode must be vbr or cq")
        val exposure = positive("exposure_ns")
        if (exposure != null && exposure > 1_000_000_000L / fps) throw StreamException(400, "an exposure of $exposure ns does not fit a frame at $fps fps")
        val iso = positive("iso")
        if (iso != null && iso > Int.MAX_VALUE) throw StreamException(400, "iso must be a positive whole number or null")
        val codec = if (given("codec")) b.get("codec") as? String else null
        if (given("codec") && codec != "hevc" && codec != "avc") throw StreamException(400, "codec must be hevc, avc or null")
        val keys = LinkedHashMap<String, Int?>()
        if (given("encoder_keys")) {
            val o = b.get("encoder_keys") as? JSONObject ?: throw StreamException(400, "encoder_keys must be an object or null")
            for (k in o.keys()) {
                if (o.isNull(k)) {
                    keys[k] = null
                    continue
                }
                val v = (o.get(k) as? Number)?.toDouble()
                if (v == null || v != Math.floor(v) || v < Int.MIN_VALUE || v > Int.MAX_VALUE) {
                    throw StreamException(400, "encoder_keys.$k must be a whole number or null")
                }
                keys[k] = v.toInt()
            }
        }
        val clockUrl = if (given("clock")) {
            val text = b.get("clock") as? String ?: throw StreamException(400, "clock must be a URL")
            LocalAddress.httpUrl(text) ?: throw StreamException(400, "clock: \"$text\" is not an http:// URL of a host on the local network")
        } else null
        return StreamFilm(
            fps = fps, bitrate = bitrate, bitrateMode = mode,
            maxLongSide = whole("max_long_side", 160..4096, 1920),
            keyFrameS = whole("key_frame_s", 1..60, 1),
            imuHz = whole("imu_hz", 0..1000, if (hasImu) DEFAULT_IMU_HZ else 0),
            lowLatency = flag("low_latency", true),
            exposureNs = exposure, iso = iso?.toInt(),
            results = flag("results", true),
            calibration = flag("calibration", false),
            codec = codec,
            encoderKeys = keys,
            clockUrl = clockUrl,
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

    private inner class Stream(val id: String, val film: StreamFilm, val video: HostedStreamVideo, val imu: HostedImu?, clock: ClockClient?) : StreamListener {
        /** The address its socket listens on; null on every address. */
        var listensOn: String? = null
            private set
        private var hosted: HostedStream? = null
        lateinit var answer: JSONObject
        private lateinit var spec: StreamVideoSpec
        private val monotonic = video.videoTimebase == MONOTONIC
        /** Read at the open: the `HELLO`'s and the pairing's until the phone sleeps. */
        private val bootMinusMono = video.bootMinusMonoNs()
        /** The phone's half of the stream: the camera's encoder hands it its outputs and results; the codec is known once [start] set it up. */
        private val uplink = StreamUplink(video.clock, film.fps, { spec.film.codec }, if (monotonic) bootMinusMono else null, video::bootMinusMonoNs, imu)
        val session: StreamSession? get() = uplink.session
        /** The exchanges with the clock the open named, sent in every `STATUS`. */
        private val exchanges = ClockBatch()
        private val clockLogger = clock?.let { ClockLogger(exchanges, { it.exchange(video.clock) }, video.clock, clockPeriodMs) }
        @Volatile private var feedFailure: String? = null
        /** One change of the feed at a time ([feedAsConnected]). */
        private val feedLock = Any()
        private val over = AtomicBoolean(false)
        private val done = CountDownLatch(1)
        @Volatile private var final: JSONObject? = null

        /** Sets the stream up; on failure nothing of it is left running. */
        fun start(server: ServerSocket) {
            listensOn = server.inetAddress?.takeIf { !it.isAnyLocalAddress }?.hostAddress
            spec = video.open(film, uplink)
            try {
                imu?.listen(film.imuHz)
                val accepts = StreamProtocol.PHONE_ACCEPTS.filter {
                    (film.results || it !in DRAWN) && (film.calibration || it != StreamProtocol.CALIBRATION)
                }
                // made for each connection: from the second one the encoder has given its format, and `camera.video_color` is in it
                val hello = {
                    val extra = JSONObject()
                        .put("device", deviceJson()).put("video", videoJson()).put("clocks", clocksJson())
                        .put("camera", cameraJson()).put("imu", imuJson() ?: JSONObject.NULL)
                        .put("engine_camera", spec.engineCamera).put("calibration", video.calibrationFiles())
                    StreamProtocol.phoneHello(id, appVersion, accepts, extra)
                }
                screen.begin(video.clock)
                val s = uplink.open(id, hello, this, timing, tickMs, "stream-tick")
                clockLogger?.start(ClockLogger.BURST)
                hosted = HostedStream(s, server).start()
                answer = JSONObject().put("stream_id", id).put("port", server.localPort).put("state", "listening")
                    .put("video", videoJson()).put("clocks", clocksJson()).put("camera", cameraJson()).put("imu", imuJson() ?: JSONObject.NULL)
            } catch (e: Exception) {
                // never opened: its close is this, and leaves no answer behind
                over.set(true)
                clockLogger?.stop(last = false)
                uplink.stop()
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
                .apply { d.phoneNumber?.let { put("phone_number", it) } }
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
            return CaptureFiles.camera(spec.film, intrinsics, monotonic, autoExposure = false, focusLocked = true, videoColor = video.color())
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
                m is StreamMessage.Pose -> screen.pose(m)
                m is StreamMessage.Room -> screen.room(m)
                m is StreamMessage.Picture -> screen.picture(m)
                m is StreamMessage.Json && m.type == StreamProtocol.STILL_REQUEST -> still(m)
                m is StreamMessage.Json && m.type == StreamProtocol.CALIBRATION -> calibration(m)
                m is StreamMessage.Json && m.type == StreamProtocol.MESSAGES -> screen.messages(m.text)
                m is StreamMessage.Json && m.type == StreamProtocol.HOST_STATUS -> screen.hostStatus(m.text)
            }
        }

        override fun status(counters: JSONObject): JSONObject {
            val device = camera.device()
            device.remove("storage_free_bytes")
            return uplink.status(counters, screen.latencyMs(), feedFailure ?: video.failure, device)
                .put("layer", screen.layer.status(System.nanoTime()) ?: JSONObject.NULL)
                .also { s -> video.color()?.let { s.put("video_color", it) } }
                .also { s -> clockLogger?.let { s.put("clock", clockJson(it)) } }
        }

        /** `STATUS.clock`: the exchanges since the last one, each as a line of `clock_NNNN.jsonl`. */
        private fun clockJson(l: ClockLogger) = JSONObject()
            .put("exchanges", JSONArray(exchanges.take().map { JSONObject(it.line()) }))
            .put("failed", l.failed).put("last_error", l.lastError ?: JSONObject.NULL)

        override fun closed(why: String) {
            if (!over.compareAndSet(false, true)) return
            try {
                clockLogger?.stop(last = false)
                uplink.stop()
                screen.end()
                synchronized(feedLock) { quietly { video.feed(false) } }
                quietly { video.close() }
                quietly { imu?.stopListening() }
                // no host takes them now
                uplink.forgetStills()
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

        /** A `STILL`'s object ([StillRecord]): a `stills.jsonl` line without `n` and `file`, plus `error`. */
        private fun stillJson(id: String, f: HostedFrame?, jpeg: Triple<ByteArray, Pair<Int, Int>, String>?, error: String?): String {
            if (jpeg == null) return StillRecord.failed(id, error ?: "no photograph", f).json()
            // the app's calibration, kept only where it holds at the still's focus
            val k = try {
                camera.calibration()
            } catch (_: RuntimeException) {
                null
            }
            return StillRecord.of(id, f, jpeg.first, jpeg.second.first, jpeg.second.second, jpeg.third, k).json()
        }

        /** A `STILL` goes after the `FRAME` of its exposure ([tsNs]; null: none happened), and is never dropped ([StreamUplink.still]). */
        private fun queueStill(tsNs: Long?, json: String, jpeg: ByteArray) = uplink.still(tsNs, StreamMessage.Still(json, jpeg))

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
        /** What a phone that shows nothing of the host's does not ask for. */
        private val DRAWN = setOf(StreamProtocol.RESULT, StreamProtocol.CLOUD, StreamProtocol.POSE, StreamProtocol.ROOM, StreamProtocol.PICTURE)
        /** `video_timebase`, as [SensorClock] names it. */
        const val MONOTONIC = SensorClock.MONOTONIC
        const val SENSOR = SensorClock.SENSOR
        /** `imu_hz` where the body gives none and the phone has the sensors. */
        const val DEFAULT_IMU_HZ = 200
        /** The `END` reason of `POST /stream/close`. */
        const val CLOSE_REASON = "close"
        /** The `END` reason when the phone's Wi-Fi address is not the one the stream listens on any more. */
        const val ADDRESS_CHANGED = "the phone's Wi-Fi address changed"
        /** How long a close waits for the stream to be closed. */
        const val CLOSE_WAIT_MS = 10_000L
    }
}
