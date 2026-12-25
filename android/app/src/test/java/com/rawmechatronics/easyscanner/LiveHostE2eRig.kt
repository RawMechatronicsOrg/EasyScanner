package com.rawmechatronics.easyscanner

import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong

/*
 * The rig of the live end-to-end test (LiveHostE2eTest): the PC's own host
 * program, `easyscanner-host`, as a child process, and in place of what only
 * a phone has (the camera and its capture results, MediaCodec's encoder, the
 * sensors) the film that the host crate's example `live-e2e-film` renders
 * with the engine's synthetic camera and encodes with libx264, played at its
 * frame rate on a camera clock of the test's own.
 */

/**
 * Where the host and the film are, from the environment (or the system
 * properties of the same names in lower case, `_` as `.`):
 *
 * - `EASYSCANNER_E2E_HOST`: the command that runs `easyscanner-host`, its
 *   words separated by spaces (on Windows, through `wsl.exe -e`);
 * - `EASYSCANNER_E2E_FILM`: the folder `live-e2e-film` wrote;
 * - `EASYSCANNER_E2E_WSL`: `1` when the host runs in WSL: a path it is given
 *   is turned from `D:\a` into `/mnt/d/a`;
 * - `EASYSCANNER_E2E_PHONE_ADDR`: the address the host reaches this JVM at
 *   (hosted: the phone's HTTP and stream ports listen on it), default
 *   `127.0.0.1`; under WSL 2's NAT, Windows' side of WSL's network;
 * - `EASYSCANNER_E2E_PC_ADDR`: the address this JVM reaches `serve` at
 *   (phone-led), default `127.0.0.1`; `EASYSCANNER_E2E_SERVE_BIND` what
 *   `serve` listens on, default the same;
 * - `EASYSCANNER_E2E_OUT`: where the captures go, default
 *   `build/live-e2e/out`.
 *
 * `android/tools/live-e2e.ps1` sets them all.
 */
internal class E2eSetup(
    val command: List<String>,
    val film: File,
    val wsl: Boolean,
    val phoneAddress: String,
    val pcAddress: String,
    val serveBind: String,
    val out: File,
) {
    /** [f] as the host names it: under WSL `D:\a\b` is `/mnt/d/a/b`. */
    fun path(f: File): String {
        val p = f.absolutePath
        if (!wsl || p.length < 3 || p[1] != ':') return p
        return "/mnt/" + p[0].lowercaseChar() + p.substring(2).replace('\\', '/')
    }

    /** `easyscanner-host` with [args]; a [File] among them is given as the host names it. */
    fun host(vararg args: Any): E2eHost = E2eHost(command + args.map { if (it is File) path(it) else it.toString() })

    /** A new, empty folder for one test's captures. */
    fun dir(name: String): File = File(out, name).apply {
        deleteRecursively()
        mkdirs()
    }

    companion object {
        private fun setting(name: String): String? =
            (System.getenv(name) ?: System.getProperty(name.lowercase().replace('_', '.')))?.trim()?.takeIf { it.isNotEmpty() }

        /** The setup, or why there is none. */
        fun load(): Pair<E2eSetup?, String> {
            val command = setting("EASYSCANNER_E2E_HOST")
            val film = setting("EASYSCANNER_E2E_FILM")?.let { File(it) }
            if (command == null || film == null) {
                return null to "the live end-to-end test needs EASYSCANNER_E2E_HOST (the command that runs easyscanner-host) and " +
                    "EASYSCANNER_E2E_FILM (the folder the host crate's example live-e2e-film wrote): android/tools/live-e2e.ps1 sets both"
            }
            if (!File(film, "film.json").isFile) return null to "EASYSCANNER_E2E_FILM: no film.json in $film"
            val pc = setting("EASYSCANNER_E2E_PC_ADDR") ?: "127.0.0.1"
            return E2eSetup(
                command = command.split(Regex("\\s+")),
                film = film,
                wsl = setting("EASYSCANNER_E2E_WSL") == "1",
                phoneAddress = setting("EASYSCANNER_E2E_PHONE_ADDR") ?: "127.0.0.1",
                pcAddress = pc,
                serveBind = setting("EASYSCANNER_E2E_SERVE_BIND") ?: pc,
                out = File(setting("EASYSCANNER_E2E_OUT") ?: "build/live-e2e/out").absoluteFile,
            ) to ""
        }
    }
}

/** `easyscanner-host` running: its standard output line by line, its standard error kept. Closed: killed if it still runs. */
internal class E2eHost(val args: List<String>) : AutoCloseable {
    val process: Process = ProcessBuilder(args).start()
    private val lines = LinkedBlockingQueue<String>()
    private val out = StringBuffer()
    private val err = StringBuffer()
    private val readers = listOf(
        Thread {
            process.inputStream.bufferedReader().forEachLine {
                out.append(it).append('\n')
                lines.put(it)
            }
        },
        Thread { process.errorStream.bufferedReader().forEachLine { err.append(it).append('\n') } },
    ).onEach {
        it.isDaemon = true
        it.start()
    }

    init {
        // nothing typed: the host reads no commands
        process.outputStream.close()
    }

    val stdout: String get() = out.toString()
    val stderr: String get() = err.toString()

    /** The rest of the first line of its output that begins with [prefix]. */
    fun line(prefix: String, timeoutS: Long = 30): String {
        val until = System.nanoTime() + timeoutS * 1_000_000_000L
        while (true) {
            val left = (until - System.nanoTime()) / 1_000_000L
            val l = lines.poll(maxOf(left, 0L), TimeUnit.MILLISECONDS)
                ?: throw AssertionError("easyscanner-host said no \"$prefix\" within $timeoutS s (${if (process.isAlive) "running" else "exited ${process.exitValue()}"})\n$stderr")
            if (l.startsWith(prefix)) return l.removePrefix(prefix)
        }
    }

    /** Waits for it to end: its exit code, once its output is read to the end; its output and its log go into [log]. */
    fun finish(timeoutS: Long, log: File? = null): Int {
        if (!process.waitFor(timeoutS, TimeUnit.SECONDS)) {
            process.destroyForcibly()
            throw AssertionError("easyscanner-host did not end within $timeoutS s\n$stdout\n$stderr")
        }
        for (r in readers) r.join(5000)
        log?.writeText("$ ${args.joinToString(" ")}\n\n$stdout\n$stderr")
        return process.exitValue()
    }

    override fun close() {
        if (process.isAlive) process.destroyForcibly()
    }
}

/** The film `live-e2e-film` wrote: each frame's access unit, its key flag and the truth it shows. */
internal class E2eFilm(dir: File) {
    val json = JSONObject(File(dir, "film.json").readText())
    private val bytes = File(dir, "film.h264").readBytes()
    val width = json.getInt("width")
    val height = json.getInt("height")
    val fps = json.getInt("fps")
    val frameNs = json.getLong("frame_ns")
    val codec: String = json.getString("codec")
    val cameraId: String = json.getString("camera_id")
    /** The first frame with the block on the board. */
    val scanFrom = json.getInt("scan_from")
    val config: ByteArray = json.getJSONObject("config").let { bytes.copyOfRange(it.getInt("at"), it.getInt("at") + it.getInt("len")) }

    class Frame(val key: Boolean, val unit: ByteArray, val cameraMm: DoubleArray, val block: Boolean)

    val frames: List<Frame> = json.getJSONArray("frames").let { a ->
        (0 until a.length()).map { i ->
            val f = a.getJSONObject(i)
            val at = f.getInt("at")
            val c = f.getJSONArray("camera_mm")
            Frame(f.getBoolean("key"), bytes.copyOfRange(at, at + f.getInt("len")), DoubleArray(3) { c.getDouble(it) }, f.getBoolean("block"))
        }
    }

    /** `live_intrinsics.json` as the app holds it: the synthetic camera's model. */
    val intrinsics: JSONObject = json.getJSONObject("live_intrinsics.json")
    private val truth = json.getJSONObject("truth")
    val planeN: DoubleArray = truth.getJSONObject("plane").getJSONArray("n").let { n -> DoubleArray(3) { n.getDouble(it) } }
    val planeD: Double = truth.getJSONObject("plane").getDouble("d")
    val block: JSONObject = truth.getJSONObject("block")
}

/** What the film stands for. */
internal object E2eCamera {
    /** The camera clock at the start: a phone's boot time, ns. */
    const val CAM0 = 218_388_400_000_000L
    /** `elapsedRealtimeNanos − System.nanoTime()`: the time the phone has slept. */
    const val BOOT_MINUS_MONO_NS = 1_234_567_890_123L
    const val EXPOSURE_NS = 4_000_000L
    const val ISO = 200
    /** From a frame's exposure to its capture result, and to its encoder output. */
    const val RESULT_NS = 30_000_000L
    const val OUTPUT_NS = 40_000_000L
    /** From a still's exposure to its JPEG. */
    const val JPEG_MS = 150L
    const val STILL_W = 4080
    const val STILL_H = 3060
    const val ENCODER = "libx264 (live-e2e-film)"
    const val IMU_STEP_NS = 5_000_000L

    /** A stand-in for a still's JPEG: its markers around a line saying what it is. */
    fun jpeg(tsNs: Long): ByteArray =
        byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 0xFF.toByte(), 0xE0.toByte()) + "a still of the film at $tsNs".toByteArray() + byteArrayOf(0xFF.toByte(), 0xD9.toByte())

    /** A camera clock running with the machine's monotonic one from [CAM0]. */
    fun clock(): () -> Long {
        val origin = System.nanoTime()
        return { CAM0 + System.nanoTime() - origin }
    }
}

/**
 * The phone's camera and encoder as the film has them. Played, it gives one
 * frame per frame interval on [clock]: each frame's capture result to [sink]
 * [E2eCamera.RESULT_NS] after its exposure, its access unit
 * [E2eCamera.OUTPUT_NS] after it (as a camera and a hardware encoder hand
 * them over, on threads of their own), the codec configuration first; the
 * sensors' samples at 200 Hz into [imu] as their times come; a still asked
 * for ([captureStill]) with the next frame. A key frame asked of it comes
 * where the film has its next one (the film is encoded already):
 * [keyFramesAsked] counts them.
 */
internal class FilmCamera(private val film: E2eFilm, val clock: () -> Long, private val sink: StreamVideoSink, private val imu: FakeImu?) {
    /** Each frame given to the encoder: its exposure, by the film's index. */
    val given = ConcurrentHashMap<Long, Int>()
    val givenTimes = CopyOnWriteArrayList<Long>()
    val keyFramesAsked = AtomicInteger()
    val imuSamples = AtomicLong()
    /** The stills taken: their exposures. */
    val stills = CopyOnWriteArrayList<Long>()
    /** Stills asked for once the film was over: failed, as a camera that stopped filming fails them. */
    val stillsFailed = AtomicInteger()
    /** The film's next frame. */
    @Volatile var next = 0
        private set
    /** The whole film was played. */
    val over = CountDownLatch(1)
    @Volatile private var playing = false
    private var thread: Thread? = null
    private class Asked(val take: (FilmFrame) -> Unit, val fail: (String) -> Unit)
    /** The stills waiting for the next frame; null once the film is over. */
    private var asked: ArrayList<Asked>? = ArrayList()
    private val stillLock = Any()
    private var configured = false
    private var imuT = Long.MIN_VALUE

    /** Plays from the film's next frame on, until [pause] or its end. */
    @Synchronized
    fun play() {
        if (playing || next >= film.frames.size) return
        playing = true
        thread = Thread({ run() }, "film-camera").apply {
            isDaemon = true
            start()
        }
    }

    /** Stops after the frame under way; [play] goes on from the next. */
    fun pause() {
        val t = synchronized(this) {
            playing = false
            thread
        }
        if (t != null && t !== Thread.currentThread()) t.join(2000)
    }

    /**
     * A still with the next frame that goes to the encoder: [take] gets that
     * frame's capture result once its output went; once the film is over,
     * no frame comes, and [fail] hears why.
     */
    fun captureStill(take: (FilmFrame) -> Unit, fail: (String) -> Unit) {
        val waits = synchronized(stillLock) { asked?.add(Asked(take, fail)) != null }
        if (!waits) {
            stillsFailed.incrementAndGet()
            fail(FILM_OVER)
        }
    }

    /** The film's frame exposed at [tsNs]; null for none. */
    fun frameAt(tsNs: Long): Int? = given[tsNs]

    private fun run() {
        if (!configured) {
            sink.codecConfig(film.config)
            configured = true
        }
        val first = next
        val t0 = clock() + 20_000_000L
        if (imuT == Long.MIN_VALUE) imuT = t0 - 200_000_000L
        var i = first
        while (playing && i < film.frames.size) {
            val ts = t0 + (i - first) * film.frameNs
            val f = film.frames[i]
            until(ts + E2eCamera.RESULT_NS)
            // the synthetic camera's shutter is global: no skew, which the engine would correct for
            val result = FilmFrame(ts, 4000L + i, E2eCamera.EXPOSURE_NS, E2eCamera.ISO, 0L, film.frameNs, null, null, 5.43f, "stationary")
            sink.result(result)
            until(ts + E2eCamera.OUTPUT_NS)
            given[ts] = i
            givenTimes += ts
            sink.output(ts / 1000, f.key, ByteBuffer.wrap(f.unit))
            val taken = synchronized(stillLock) { asked?.toList().also { asked?.clear() } }.orEmpty()
            for (a in taken) {
                stills += ts
                a.take(result)
            }
            i++
            next = i
        }
        synchronized(this) { playing = false }
        if (i >= film.frames.size) {
            val left = synchronized(stillLock) { asked.orEmpty().also { asked = null } }
            for (a in left) {
                stillsFailed.incrementAndGet()
                a.fail(FILM_OVER)
            }
            over.countDown()
        }
    }

    companion object {
        const val FILM_OVER = "the camera stopped filming: the film is over"
    }

    /** Waits for the camera clock to reach [t], the sensors' samples going into [imu] as their times come. */
    private fun until(t: Long) {
        while (true) {
            val now = clock()
            imu?.let { s ->
                while (imuT <= now) {
                    s.push(ImuSource.KIND_GYRO, imuT, 0.001f, -0.002f, 0.0005f)
                    s.push(ImuSource.KIND_ACCEL, imuT + 1_000_000L, 0f, 9.81f, 0.3f)
                    imuSamples.addAndGet(2)
                    imuT += E2eCamera.IMU_STEP_NS
                }
            }
            if (now >= t) return
            Thread.sleep(minOf((t - now) / 1_000_000L + 1, 5L))
        }
    }
}

/**
 * The hosted node's stream side ([HostedStreamVideo]) with the film for its
 * camera and encoder: it plays while it is fed (a host is connected), the
 * stills come with the next frame, the calibrations the host's engine saves
 * are kept in [kept].
 */
internal class FilmStreamVideo(private val film: E2eFilm, private val imu: FakeImu) : HostedStreamVideo {
    override val clock: () -> Long = E2eCamera.clock()
    override val videoTimebase: String = HostedStreamer.SENSOR
    override val failure: String? = null
    override val device = CaptureDevice("JVM", "live-e2e", 34, null)
    @Volatile var camera: FilmCamera? = null
        private set
    val feeds = CopyOnWriteArrayList<Boolean>()
    val kept = ConcurrentHashMap<String, String>()
    val closes = AtomicInteger()

    override fun bootMinusMonoNs() = E2eCamera.BOOT_MINUS_MONO_NS

    override fun open(film: StreamFilm, sink: StreamVideoSink): StreamVideoSpec {
        camera = FilmCamera(this.film, clock, sink, imu)
        val spec = FilmSpec(
            this.film.cameraId, "realtime", this.film.width to this.film.height, this.film.width to this.film.height, film.fps, this.film.codec,
            E2eCamera.ENCODER, film.bitrate ?: FilmVideo.streamBitrate(this.film.width to this.film.height, film.fps), film.bitrateMode, null, film.keyFrameS, 0.0, 90,
            film.exposureNs ?: E2eCamera.EXPOSURE_NS, film.iso ?: E2eCamera.ISO, 0.0, false,
        )
        // the engine's camera as the app's settings give it: no guess, autofocus
        val engine = JSONObject().put("id", this.film.cameraId).put("timestamp_source", "realtime")
        return StreamVideoSpec(spec, prependHeaderRequested = true, lowLatency = film.lowLatency, engineCamera = engine)
    }

    override fun feed(on: Boolean) {
        feeds += on
        if (on) camera?.play() else camera?.pause()
    }

    override fun keyFrame() {
        camera?.keyFramesAsked?.incrementAndGet()
    }

    override fun still(onExposed: (HostedFrame) -> Unit, onJpeg: (ByteArray, Int, Int, String) -> Unit, onFailed: (String) -> Unit) {
        val c = camera ?: return onFailed("the stream is not open")
        c.captureStill({ f ->
            onExposed(HostedFrame(f.tsNs, f.exposureNs, f.iso, null))
            Thread {
                Thread.sleep(E2eCamera.JPEG_MS)
                onJpeg(E2eCamera.jpeg(f.tsNs), E2eCamera.STILL_W, E2eCamera.STILL_H, "timestamp")
            }.apply { isDaemon = true }.start()
        }, onFailed)
    }

    override fun close() {
        closes.incrementAndGet()
        camera?.pause()
    }

    override fun calibrationFiles(): JSONObject = JSONObject().put("live_intrinsics.json", film.intrinsics)

    override fun keepCalibration(name: String, content: JSONObject?) {
        kept[name] = content?.toString() ?: "null"
    }
}

/** The hosted node's camera: ready, locked on a profile with its white balance set by hand, its stream side the film. */
internal class FilmHostedCamera(private val video: FilmStreamVideo, private val imu: FakeImu, private val intrinsics: JSONObject) : HostedCamera {
    @Volatile var mode = "metering"
    private val profile = HostedProfile(E2eCamera.EXPOSURE_NS, E2eCamera.ISO, 0f, "manual", false, listOf(1.92f, 1f, 1f, 1.71f))

    override fun state() = HostedCameraState(
        "ready", mode, settled = mode == "locked", cameraId = "0", stillSize = E2eCamera.STILL_W to E2eCamera.STILL_H,
        profile = profile.takeIf { mode == "locked" },
    )

    override fun capabilities(): JSONObject = JSONObject().put("camera_id", "0").put("sensor_orientation", 90)

    override fun lock(hint: JSONObject): HostedProfile {
        mode = "locked"
        return profile
    }

    override fun profile(patch: JSONObject) = profile

    override fun unlock() {
        mode = "metering"
    }

    override fun shoot(onExposed: (HostedFrame) -> Unit, onJpeg: (ByteArray, Int, Int) -> Unit, onFailed: (String) -> Unit) =
        onFailed("this camera takes its stills through the stream")

    override fun preview(): Pair<Long, ByteArray>? = null
    override fun tilt() = JSONObject()
    override fun calibration(): JSONObject? = HostedCalibration.block(intrinsics.toString(), "0")
    override fun device(): JSONObject = JSONObject().put("battery_pct", 80).put("charging", true).put("storage_free_bytes", 52_000_000_000L)
    override fun imu(): HostedImu = imu
    override fun stream(): HostedStreamVideo = video
}

/** What `easyscanner-host` wrote for a stream: its capture and its engine's folder beside it. */
internal class E2eCapture(val dir: File) {
    val engine = File(dir.parentFile, "${dir.name}.engine")
    val meta = JSONObject(File(dir, "capture.json").readText())
    val run = JSONObject(File(dir, "run.json").readText())
    val stream: JSONObject = run.getJSONObject("stream")

    /** Every frame's record in the film's sidecars, in order: its `ts_ns`. */
    val records: List<Long> = (dir.listFiles { f -> f.name.matches(Regex("video_\\d+\\.json")) } ?: emptyArray()).sortedBy { it.name }.flatMap { f ->
        val a = JSONObject(f.readText()).getJSONArray("frames")
        (0 until a.length()).map { a.getJSONObject(it).getLong("ts_ns") }
    }

    /** `stills.jsonl`: each still written, its `ts_ns`. */
    val stills: List<Long> = File(dir, "stills.jsonl").takeIf { it.isFile }?.readLines()?.filter { it.isNotBlank() }?.map { JSONObject(it).getLong("ts_ns") } ?: emptyList()

    /** The `x` lines of the clock files: the exchanges written. */
    val exchanges: Int = (dir.listFiles { f -> f.name.matches(Regex("clock_\\d+\\.jsonl")) } ?: emptyArray()).sumOf { f -> f.readLines().count { it.contains("\"k\":\"x\"") } }

    /** The engine's log: the frames it processed. */
    val framesLogged: Int = File(dir, "engine.jsonl").takeIf { it.isFile }?.readLines()?.count { it.startsWith("{\"k\":\"frame\"") } ?: 0

    /** The one scan session the engine wrote, under `sessions/` of [root]. */
    fun session(root: File): File? = File(root, "sessions").listFiles()?.firstOrNull { it.isDirectory }

    companion object {
        /** The capture a host run wrote into [out]: the one folder with a `capture.json`. */
        fun of(out: File): E2eCapture =
            E2eCapture(out.listFiles()?.firstOrNull { File(it, "capture.json").isFile } ?: throw AssertionError("no capture in $out: ${out.list()?.toList()}"))
    }
}

/** What a run came to against the truth, and the numbers a report gives. */
internal object E2eChecks {
    /** The median and the 95th percentile of [v]; NaN for none. */
    fun spread(v: List<Double>): Pair<Double, Double> {
        if (v.isEmpty()) return Double.NaN to Double.NaN
        val s = v.sorted()
        return s[(s.size - 1) / 2] to s[minOf(s.size - 1, Math.ceil(0.95 * s.size).toInt() - 1)]
    }

    /** The replay's "as logged" counts: (equal, of) for events, the check and the answers. */
    fun asLogged(summary: String): List<Pair<Int, Int>> {
        val l = summary.lines().firstOrNull { it.trimStart().startsWith("as logged:") } ?: throw AssertionError("no as-logged line:\n$summary")
        val n = Regex("\\d+").findAll(l).map { it.value.toInt() }.toList()
        return listOf(n[0] to n[1], n[2] to n[3], n[4] to n[5])
    }

    /** A laser plane file against the truth: degrees, mm. */
    fun planeError(plane: JSONObject, film: E2eFilm): Pair<Double, Double> {
        val a = plane.getJSONArray("n")
        val n = DoubleArray(3) { a.getDouble(it) }
        val len = Math.sqrt(n.sumOf { it * it })
        val d = plane.getDouble("d") / len
        val cos = Math.abs((0..2).sumOf { n[it] / len * film.planeN[it] }).coerceAtMost(1.0)
        // the same plane either way round
        val dd = if ((0..2).sumOf { n[it] * film.planeN[it] } >= 0) Math.abs(d - film.planeD) else Math.abs(d + film.planeD)
        return Math.toDegrees(Math.acos(cos)) to dd
    }

    /** `laser.ply`'s points against the block's top: count, height worst (mm), share off the top. */
    fun cloudError(ply: File, film: E2eFilm): Triple<Int, Double, Double> {
        val b = ply.readBytes()
        val marker = "end_header\n".toByteArray()
        val end = (0..b.size - marker.size).first { i -> marker.indices.all { b[i + it] == marker[it] } } + marker.size
        val head = String(b, 0, end)
        val n = head.lines().first { it.startsWith("element vertex ") }.removePrefix("element vertex ").trim().toInt()
        val bx = film.block.getJSONArray("x")
        val by = film.block.getJSONArray("y")
        val h = film.block.getDouble("height_mm")
        val buf = ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN)
        var worst = 0.0
        var outside = 0
        for (i in 0 until n) {
            val at = end + 15 * i
            // the board's centre is the origin, its y down (live_e2e.rs, cloud_error)
            val x = buf.getFloat(at) + 144.0
            val y = 144.0 - buf.getFloat(at + 4)
            val z = buf.getFloat(at + 8).toDouble()
            worst = maxOf(worst, Math.abs(z - h))
            val off = maxOf(bx.getDouble(0) - x, x - bx.getDouble(1), by.getDouble(0) - y, y - by.getDouble(1))
            if (off > 1.5) outside++
        }
        return Triple(n, worst, outside.toDouble() / maxOf(n, 1))
    }

    /** The replay's `results.jsonl`: each frame's `cam_mm`, by `ts_ns`; null where it found no board. */
    fun replayed(results: File): Map<Long, DoubleArray?> = results.readLines().filter { it.isNotBlank() }.associate { l ->
        val o = JSONObject(l)
        val c = o.optJSONArray("cam_mm")
        o.getLong("ts_ns") to c?.let { a: JSONArray -> DoubleArray(3) { a.getDouble(it) } }
    }
}
