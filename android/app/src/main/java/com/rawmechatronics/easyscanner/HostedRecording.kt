package com.rawmechatronics.easyscanner

import org.json.JSONArray
import org.json.JSONException
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.security.MessageDigest
import java.util.Date
import java.util.concurrent.Executors
import java.util.concurrent.ScheduledExecutorService
import java.util.concurrent.TimeUnit
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock

/*
 * A hosted recording (`docs/HOSTED.md`, "Recording"): the host films the
 * stretches it chooses. One recording at a time: opened once, filmed in
 * stretches between `start` and `stop`, closed at the end; its files — the
 * chunks and their sidecars, the IMU files, the clock log, `run.json` — are
 * kept until the host has fetched and deleted them. No Android classes: the
 * camera is behind [HostedVideo], the sensors behind [HostedImu], and all of this
 * runs in JVM tests.
 */

/** What a recording is filmed with: `POST /record/open` less its id and the clock. */
data class HostedFilm(
    val fps: Int,
    val bitrate: Int,
    val bitrateMode: String,
    val chunkS: Double,
    /** Null: the locked still profile's. */
    val exposureNs: Long?,
    val iso: Int?,
)

/**
 * The video side of the node's camera: the encoder next to the stills, on
 * the locked profile. Camera2 in the app ([HostedCamera2]), a fake in the tests.
 * Every call blocks until done; [HostedCameraException] when the camera cannot.
 */
interface HostedVideo {
    /** The clock of the camera's timestamps, the stills' as the frames'. */
    val clock: () -> Long
    /** Why the film broke off; null while it can go on. */
    val failure: String?
    val frames: Int
    val chunks: Int
    val physicalIds: List<String>

    /** `elapsedRealtimeNanos − System.nanoTime()` now; null where the video side does not know. */
    fun bootMinusMonoNs(): Long? = null

    /** Sets the encoder up next to the full-size stills; the chunks go into [dir], and [closed] hears each file that got its final name. */
    fun open(film: HostedFilm, dir: File, closed: (File) -> Unit): FilmSpec

    /** Films from now on, in a new chunk that begins with a key frame; returns once the first frame is in. */
    fun start()

    /** Stops filming at the next frame; the chunk under way gets its final name. */
    fun stop()

    /** The film is over: the last chunk and every sidecar are complete, and the encoder goes. */
    fun close()
}

/** A recording request that cannot be done: [status] is the HTTP answer. */
class RecordException(val status: Int, message: String) : Exception(message)

/**
 * The recordings of the hosted mode, kept in [root] (one directory each).
 * The state machine: `open` (the encoder set up, the clock exchanges under
 * way), `filming` (frames go into chunks), back to `open` at a stop, `closed`
 * for good. The clock exchanges run from open to close whatever is filmed, so
 * the host's clock fit sees the whole recording.
 *
 * The host is the node's master: when no request about the recording or the
 * stills has come for [idleMs] — the host's monitor polling `/status` does
 * not count, it runs whether a recording does or not — an open recording is
 * closed, the film stopped, `run.json` written, as a lease running out would
 * stop a machine. A file is only ever deleted by the host's `DELETE`; a
 * closed recording whose last file is deleted goes with it. The recordings a
 * node before this one left behind are served as closed, without what it was
 * still writing.
 */
class HostedRecorder(
    private val root: File,
    private val camera: HostedCamera,
    /** The clock reference at a URL, over the network the node listens on. */
    private val clockClient: (String) -> ClockClient,
    private val nowMs: () -> Long = System::currentTimeMillis,
    private val idleMs: Long = IDLE_MS,
    private val clockPeriodMs: Long = ClockLogger.PERIOD_MS,
    /** How often the sensors' samples go into the IMU files. */
    private val imuDrainMs: Long = IMU_DRAIN_MS,
) {
    /** [clockUrl]: the `clock` of the open; null without one. */
    private class Recording(val id: String, val dir: File, val camera: JSONObject, val clockUrl: String?) {
        @Volatile var state = OPEN
        var log: ClockLog? = null
        var logger: ClockLogger? = null
        /** Each stretch filmed, from start to stop on the camera's clock; a stretch under way has no end yet. */
        val film = ArrayList<Pair<Long, Long?>>()
        var outcome = ""
        var reason = ""
        val sha = HashMap<String, String>()
        /** What the film and the clock exchanges came to, kept at the close: a closed recording answers with it. */
        var final: JSONObject? = null
        /** `imu_hz` as asked; 0: no IMU files. */
        var imuHz = 0
        var imu: HostedImu? = null
        /** The IMU files: written by [imuDrain] while open, by the close after it. */
        var imuFiles: ImuChunks? = null
        var imuDrain: ScheduledExecutorService? = null
        @Volatile var imuError: String? = null
    }

    /** One state change at a time: an open or a close takes seconds, and nothing may come between. */
    private val ops = ReentrantLock()
    // read by status, file and delete without [ops], while an open writes it under [ops]
    private val recordings = java.util.concurrent.ConcurrentHashMap<String, Recording>()
    /** The recording made last, for a close that names none. */
    @Volatile private var latest: Recording? = null
    @Volatile private var current: Recording? = null
    @Volatile private var lastCallMs = nowMs()

    init {
        root.mkdirs()
        // what a node before this one recorded and the host has not fetched yet: there to be fetched
        for (d in (root.listFiles() ?: emptyArray()).filter { it.isDirectory }.sortedBy { it.name }) {
            val o = try {
                JSONObject(File(d, META).readText())
            } catch (e: IOException) {
                continue
            } catch (e: JSONException) {
                continue
            }
            val clock = o.optJSONObject("clock")?.optString("url", "")?.ifEmpty { null }
            val r = Recording(d.name, d, v1Camera(o.optJSONObject("camera") ?: JSONObject()), clock)
            r.state = CLOSED
            r.outcome = o.optString("outcome", "")
            recordings[d.name] = r
            latest = r
            // what a node that was stopped in the middle was still writing will never be finished
            for (f in d.listFiles() ?: emptyArray()) if (f.isFile && f.name.startsWith(".") && f.name.endsWith(".part")) f.delete()
            // fetched and freed to the last file: nothing of it is kept any more
            if (finals(d).isEmpty()) d.deleteRecursively()
        }
    }

    /** No request for this long closes an open recording, in seconds. */
    val idleS get() = idleMs / 1000.0

    /** Frames go into the film: no still is taken meanwhile. */
    val filming get() = current?.state == FILMING

    /** A recording is open: filming or between its stretches. */
    val isOpen get() = current?.let { it.state != CLOSED } == true

    /** The recording that is open, or null: for `/status`. */
    fun summary(): JSONObject? = current?.let { JSONObject().put("rec_id", it.id).put("state", it.state) }

    /** The host has asked about the recording or the stills: it is still running its scan. */
    fun touch() {
        lastCallMs = nowMs()
    }

    /** Closes an open recording that the host has not been heard from for [idleMs]; called now and then. */
    fun tick() {
        val r = current ?: return
        if (r.state == CLOSED || nowMs() - lastCallMs <= idleMs) return
        ops.withLock {
            if (current === r && r.state != CLOSED && nowMs() - lastCallMs > idleMs) {
                close(r, "failed", "no request from the host for ${idleMs / 1000} s: the node stopped filming and closed the recording")
            }
        }
    }

    private fun video(): HostedVideo = camera.video() ?: throw RecordException(501, "this camera cannot record")

    // ── open ────────────────────────────────────────────────────────────────

    fun open(body: JSONObject): JSONObject = ops.withLock {
        val id = body.optString("rec_id", "")
        if (!ID.matches(id)) throw RecordException(400, "rec_id: a letter or digit, then up to 79 of A-Z a-z 0-9 _ -")
        // GET /record/open and the like are routes, not recordings
        if (id in RESERVED) throw RecordException(400, "rec_id: ${RESERVED.joinToString(", ")} are routes, not recording ids")
        val clockUrl = if (body.has("clock") && !body.isNull("clock")) {
            val text = body.get("clock") as? String ?: throw RecordException(400, "clock must be a URL")
            LocalAddress.httpUrl(text) ?: throw RecordException(400, "clock: \"$text\" is not an http:// URL of a host on the local network")
        } else null
        val film = film(body)
        val imuHz = imuHz(body)

        current?.let { r ->
            // the same open again (an answer that got lost): the recording as it is
            if (r.id == id && r.state != CLOSED) return@withLock answer(r)
            if (r.state != CLOSED) throw RecordException(409, "recording ${r.id} is open; close it first")
        }
        if (recordings.containsKey(id) || File(root, id).exists()) throw RecordException(409, "recording $id exists already")
        val video = video()
        val imu = if (imuHz > 0) {
            camera.imu()?.takeIf { it.sensors.isNotEmpty() } ?: throw RecordException(409, "this phone has no gyroscope or accelerometer: open without imu_hz")
        } else null
        val c = camera.state()
        if (c.state != "ready") throw RecordException(503, "camera is ${c.state}" + (c.lastError?.let { ": $it" } ?: ""))
        val profile = c.profile
        if (c.mode != "locked" || profile == null) throw RecordException(409, "no locked profile: POST /lock first")
        // a recording rebuilds the camera's session: what is only frozen where the metering left it would not be kept
        if (profile.exposureFrozen) throw RecordException(409, "the locked exposure is frozen, not set by hand: this camera cannot keep it across the recording")
        if (profile.wbMode != "manual") throw RecordException(409, "the locked white balance is frozen, not set by hand: this camera cannot keep it across the recording")
        // the still profile's exposure where the body gives none: it must fit a frame, or the film would be slower than it says
        if (film.exposureNs == null && profile.exposureNs > 1_000_000_000L / film.fps) {
            throw RecordException(409, "the locked exposure of ${profile.exposureNs / 1e6} ms does not fit a frame at ${film.fps} fps: send exposure_ns (and iso) for the film")
        }

        // nothing is filmed against a clock that does not answer
        val clock = clockUrl?.let(clockClient)
        val first = clock?.let {
            try {
                it.exchange(video.clock)
            } catch (e: ClockException) {
                throw RecordException(502, "the clock reference does not answer: ${e.message}")
            }
        }

        val dir = File(root, id)
        if (!dir.mkdirs()) throw RecordException(507, "cannot make ${dir.path}")
        val spec = try {
            video.open(film, dir) {}
        } catch (e: HostedCameraException) {
            dir.deleteRecursively()
            throw RecordException(503, e.message ?: "the camera cannot record")
        }
        // the app's calibration, where it holds at the film's focus
        val intrinsics = try {
            HostedCalibration.at(camera.calibration(), spec.focusDiopters)
        } catch (e: RuntimeException) {
            null
        }
        val cameraBlock = FilmFiles.cameraJson(spec, intrinsics)
        // read once, at the open, for the camera block and the IMU header alike: what takes the film's monotonic stamps to the sensors' clock
        val bootMinusMono = video.bootMinusMonoNs()
        bootMinusMono?.let { cameraBlock.put("boot_minus_mono_ns", it) }
        val r = Recording(id, dir, cameraBlock, clockUrl)
        val log = if (clock != null) ClockLog(dir, (film.chunkS * 1e9).toLong()) else null
        try {
            writeMeta(r)
            // the open's own exchange is the log's first line
            if (log != null && first != null) log.add(first)
        } catch (e: IOException) {
            video.close()
            dir.deleteRecursively()
            throw RecordException(507, "the recording cannot be written: ${e.message}")
        }
        try {
            if (imu != null) listen(r, imu, imuHz, film.chunkS, spec.timestampSource, bootMinusMono ?: imu.bootMinusMonoNs())
            // last: nothing after this can fail and leave the exchanges running
            if (clock != null && log != null) {
                r.log = log
                r.logger = ClockLogger(log, { clock.exchange(video.clock) }, video.clock, clockPeriodMs).also { it.start(ClockLogger.BURST) }
            }
        } catch (e: Exception) {
            r.imuDrain?.shutdownNow()
            try {
                r.imu?.stopListening()
            } catch (_: Exception) {
            }
            try {
                log?.close()
                video.close()
            } catch (_: Exception) {
            }
            dir.deleteRecursively()
            throw RecordException(500, "the recording cannot be set up: ${e.message ?: e.javaClass.simpleName}")
        }
        recordings[id] = r
        latest = r
        current = r
        answer(r)
    }

    /**
     * The sensors listen from now until the close, also between a stop and
     * the next start, and every [imuDrainMs] what they gave goes into the
     * recording's `imu_NNNN.bin` files. [bootMinusMono] is the open's, every
     * header's.
     */
    private fun listen(r: Recording, imu: HostedImu, hz: Int, chunkS: Double, timestampSource: String, bootMinusMono: Long) {
        r.imuHz = hz
        r.imu = imu
        r.imuFiles = ImuChunks(r.dir, (chunkS * 1e9).toLong(), { n -> ImuFiles.header(n, hz, timestampSource, bootMinusMono, imu.sensors, imu.dropped) })
        imu.listen(hz)
        r.imuDrain = Executors.newSingleThreadScheduledExecutor { t -> Thread(t, "node-imu").apply { isDaemon = true } }.also {
            it.scheduleWithFixedDelay({ drainImu(r) }, imuDrainMs, imuDrainMs, TimeUnit.MILLISECONDS)
        }
    }

    /**
     * What the sensors gave since the last time, into the files. Only ever
     * one drain at a time: the scheduled ones, then the close's own once the
     * scheduled ones have ended. Anything that goes wrong ends the IMU's part
     * of the recording ([imuFailed]); the drain is never left to die silently.
     */
    private fun drainImu(r: Recording) {
        val files = r.imuFiles ?: return
        if (r.imuError != null) return
        try {
            r.imu?.drain(files::add)
            // the close gave up waiting for this drain meanwhile: what it wrote is not kept
            if (r.imuError != null) {
                files.abandon()
                return
            }
            files.drained()
        } catch (e: Exception) {
            imuFailed(r, "the IMU file cannot be written: ${e.message ?: e.javaClass.simpleName}")
        }
    }

    /** The IMU's part of [r] ends: the reason kept, the half-written file gone, the sensors off. The recording itself goes on. */
    private fun imuFailed(r: Recording, why: String) {
        if (r.imuError == null) r.imuError = why
        r.imuFiles?.abandon()
        try {
            r.imu?.stopListening()
        } catch (_: Exception) {
            // the sensors are off at the latest when the recording closes
        }
    }

    /**
     * The IMU's part of a close: the scheduled drains ended, the sensors off,
     * the last samples drained and the last file finished. Never throws: what
     * goes wrong is [Recording.imuError], and the rest of the close runs.
     */
    private fun closeImu(r: Recording) {
        val d = r.imuDrain ?: return
        try {
            d.shutdown()
            if (!d.awaitTermination(IMU_CLOSE_WAIT_MS, TimeUnit.MILLISECONDS)) {
                // a drain still running: no second one beside it, and what it writes is not kept
                r.imuError = r.imuError ?: "the IMU drain did not end within ${IMU_CLOSE_WAIT_MS / 1000} s of the close: the last IMU file is not kept"
                try {
                    r.imu?.stopListening()
                } catch (_: Exception) {
                }
                return
            }
            r.imu?.stopListening()
            // the last samples, and the last file
            drainImu(r)
            if (r.imuError == null) r.imuFiles?.close()
        } catch (e: Exception) {
            imuFailed(r, "the IMU file cannot be written: ${e.message ?: e.javaClass.simpleName}")
        }
    }

    private fun imuHz(b: JSONObject): Int {
        if (!b.has("imu_hz") || b.isNull("imu_hz")) return 0
        val v = (b.get("imu_hz") as? Number)?.toDouble()
        if (v == null || v != Math.floor(v) || v < 0 || v > 1000) throw RecordException(400, "imu_hz must be a whole number 0..1000")
        return v.toInt()
    }

    private fun film(b: JSONObject): HostedFilm {
        fun need(key: String) = if (b.has(key) && !b.isNull(key)) b.get(key) else throw RecordException(400, "$key is needed")
        fun number(key: String): Double = (need(key) as? Number)?.toDouble()?.takeIf { !it.isNaN() && !it.isInfinite() }
            ?: throw RecordException(400, "$key must be a number")
        fun optional(key: String): Long? = if (b.has(key) && !b.isNull(key)) {
            (b.get(key) as? Number)?.toLong()?.takeIf { it > 0 } ?: throw RecordException(400, "$key must be a positive number or null")
        } else null
        val chunk = number("chunk_s")
        if (!(chunk >= 1 && chunk <= 60)) throw RecordException(400, "chunk_s must be 1..60")
        val fps = number("fps")
        if (fps != Math.floor(fps) || fps < 1 || fps > 120) throw RecordException(400, "fps must be a whole number 1..120")
        val bitrate = number("bitrate")
        if (bitrate < 1e6 || bitrate > 1e9) throw RecordException(400, "bitrate must be 1000000..1000000000")
        val mode = if (b.has("bitrate_mode") && !b.isNull("bitrate_mode")) b.optString("bitrate_mode") else FilmFiles.MODE_VBR
        if (mode != FilmFiles.MODE_VBR && mode != FilmFiles.MODE_CQ) throw RecordException(400, "bitrate_mode must be vbr or cq")
        val exposure = optional("exposure_ns")
        if (exposure != null && exposure > 1_000_000_000L / fps.toLong()) throw RecordException(400, "an exposure of $exposure ns does not fit a frame at ${fps.toInt()} fps")
        return HostedFilm(fps.toInt(), bitrate.toInt(), mode, chunk, exposure, optional("iso")?.toInt())
    }

    // ── start, stop, close ──────────────────────────────────────────────────

    /** The recording [body] names (`rec_id`, may be left out), when it is the one open. */
    private fun opened(body: JSONObject): Recording {
        val r = current?.takeIf { it.state != CLOSED } ?: throw RecordException(409, "no recording is open")
        val id = body.optString("rec_id", "")
        if (id.isNotEmpty() && id != r.id) throw RecordException(409, "recording $id is not the one open (${r.id})")
        return r
    }

    fun start(body: JSONObject): JSONObject = ops.withLock {
        val r = opened(body)
        if (r.state == FILMING) return@withLock answer(r)
        val video = video()
        video.failure?.let { throw RecordException(503, "the film cannot go on: $it") }
        val at = video.clock()
        try {
            video.start()
        } catch (e: HostedCameraException) {
            throw RecordException(503, e.message ?: "the camera cannot film")
        }
        r.film += at to null
        r.state = FILMING
        answer(r)
    }

    fun stop(body: JSONObject): JSONObject = ops.withLock {
        val r = opened(body)
        if (r.state == FILMING) end(r)
        answer(r)
    }

    /** The stretch under way ends: the film stopped, the chunk closed. */
    private fun end(r: Recording) {
        val video = video()
        try {
            video.stop()
        } finally {
            val (a, _) = r.film.last()
            r.film[r.film.size - 1] = a to video.clock()
            r.state = OPEN
        }
    }

    fun close(body: JSONObject): JSONObject = ops.withLock {
        val id = body.optString("rec_id", "")
        val r = if (id.isNotEmpty()) recordings[id] ?: throw RecordException(404, "no recording $id")
        else current ?: latest ?: throw RecordException(409, "no recording")
        if (r.state != CLOSED) close(r, "done", "")
        answer(r)
    }

    /** Ends [r] for good: the film stopped and closed, the last clock file, `run.json`. Under [ops]. */
    private fun close(r: Recording, outcome: String, reason: String) {
        val video = video()
        var result = outcome
        var why = reason
        fun failed(text: String) {
            if (result != "failed") {
                result = "failed"
                why = text
            }
        }
        try {
            if (r.state == FILMING) end(r)
        } catch (e: HostedCameraException) {
            failed("the film did not stop: ${e.message}")
        }
        try {
            video.close()
        } catch (e: HostedCameraException) {
            failed("the film could not be closed: ${e.message}")
        }
        video.failure?.let { failed("the film broke off: $it") }
        closeImu(r)
        r.imuError?.let { failed(it) }
        r.logger?.stop()
        r.logger?.fatal?.let { failed(it) }
        try {
            r.log?.close()
        } catch (e: IOException) {
            failed("the clock log cannot be closed: ${e.message}")
        }
        val film = r.film.map { (a, b) -> a to (b ?: video.clock()) }
        try {
            FilmFiles.writeAtomically(
                r.dir, FilmFiles.RUN_JSON,
                FilmFiles.runJson(
                    FilmFiles.utc(Date(nowMs())), result, why, video.chunks, r.log?.files ?: 0, video.physicalIds, film,
                    imu = r.imuFiles?.let { Triple(it.chunks, it.samples, r.imu?.dropped ?: 0L) },
                ),
            )
        } catch (e: IOException) {
            failed("run.json cannot be written: ${e.message}")
        }
        r.outcome = result
        r.reason = why
        r.final = live(r)
        r.state = CLOSED
        try {
            writeMeta(r)
        } catch (e: IOException) {
            // the files are there; only a later node would not find the recording
        }
        if (current === r) current = null
    }

    /** Closes what is open, as the node stops. */
    fun shutdown() {
        ops.withLock {
            current?.let { if (it.state != CLOSED) close(it, "failed", "the node was stopped") }
        }
    }

    // ── what the host fetches ───────────────────────────────────────────────

    fun status(id: String): JSONObject {
        val r = recordings[id] ?: throw RecordException(404, "no recording $id")
        return answer(r)
    }

    /** The file [name] of recording [id], once it has its final name. */
    fun file(id: String, name: String): Pair<File, String> {
        val r = recordings[id] ?: throw RecordException(404, "no recording $id")
        val f = File(r.dir, name)
        if (!isFinal(name) || !f.isFile) throw RecordException(404, "recording $id has no file $name")
        return f to sha(r, f)
    }

    /** The host has stored [name]: the node frees it. */
    fun delete(id: String, name: String): JSONObject {
        val (f, _) = file(id, name)
        val r = recordings.getValue(id)
        if (!f.delete()) throw RecordException(500, "$name cannot be deleted")
        synchronized(r) { r.sha.remove(name) }
        // closed, and the host holds all of it: its directory goes, the record of it stays for this node's life
        ops.withLock { if (r.state == CLOSED && finals(r.dir).isEmpty()) r.dir.deleteRecursively() }
        return JSONObject().put("deleted", name)
    }

    private fun answer(r: Recording): JSONObject {
        val files = JSONArray()
        for (f in finals(r.dir)) {
            files.put(JSONObject().put("name", f.name).put("size", f.length()).put("sha256", sha(r, f)))
        }
        val o = JSONObject().put("rec_id", r.id).put("state", r.state).put("files", files).put("camera", r.camera)
        // while it is open, as it stands; once closed, as it ended (nothing for one a node before this one left)
        val stats = if (r === current && r.state != CLOSED) live(r) else r.final
        // a recording a node before this one left: the clock's URL, without the figures (run.json has them)
        o.put("clock", stats?.opt("clock") ?: r.clockUrl?.let { JSONObject().put("url", it) } ?: JSONObject.NULL)
        if (stats != null) for (key in listOf("frames", "chunks", "physical_ids", "error", "imu")) if (stats.has(key)) o.put(key, stats.get(key))
        if (r.state == CLOSED) o.put("outcome", r.outcome).put("reason", r.reason)
        return o
    }

    /** The film and the clock exchanges of [r] as they stand. */
    private fun live(r: Recording): JSONObject {
        val video = camera.video()
        val log = r.log
        val logger = r.logger
        val clock = if (r.clockUrl != null && log != null && logger != null) {
            JSONObject().put("url", r.clockUrl).put("exchanges", log.exchanges).put("failed", logger.failed)
                .put("last_delay_ns", log.lastDelayNs ?: JSONObject.NULL).put("last_error", logger.lastError ?: JSONObject.NULL)
        } else null
        return JSONObject()
            .put("frames", video?.frames ?: 0).put("chunks", video?.chunks ?: 0)
            .put("physical_ids", JSONArray(video?.physicalIds ?: emptyList<String>()))
            .put("error", video?.failure ?: JSONObject.NULL)
            .put("clock", clock ?: JSONObject.NULL)
            .apply {
                val files = r.imuFiles
                if (files != null) {
                    put("imu", JSONObject().put("requested_hz", r.imuHz).put("chunks", files.chunks).put("samples", files.samples)
                        .put("dropped", r.imu?.dropped ?: 0).put("error", r.imuError ?: JSONObject.NULL))
                }
            }
    }

    /** The finished files of a recording, by name. */
    private fun finals(dir: File): List<File> =
        (dir.listFiles() ?: emptyArray()).filter { it.isFile && isFinal(it.name) }.sortedBy { it.name }

    /** A recording's file by its final name: the film's, the clock log's, `run.json`, the IMU's. */
    private fun isFinal(name: String) = FilmFiles.FINAL_NAME.matches(name) || IMU_NAME.matches(name)

    /** A file's SHA-256, worked out once: a file with its final name does not change. */
    private fun sha(r: Recording, f: File): String {
        synchronized(r) { r.sha[f.name]?.let { return it } }
        val md = MessageDigest.getInstance("SHA-256")
        f.inputStream().use { input ->
            val buf = ByteArray(256 * 1024)
            while (true) {
                val n = input.read(buf)
                if (n < 0) break
                md.update(buf, 0, n)
            }
        }
        val hex = md.digest().joinToString("") { "%02x".format(it) }
        synchronized(r) { r.sha[f.name] = hex }
        return hex
    }

    private fun writeMeta(r: Recording) {
        val o = JSONObject().put("rec_id", r.id).put("camera", r.camera)
            .put("clock", r.clockUrl?.let { JSONObject().put("url", it) } ?: JSONObject.NULL).put("outcome", r.outcome)
        val part = File(r.dir, "$META.part")
        part.writeText(o.toString())
        val meta = File(r.dir, META)
        if (!part.renameTo(meta)) {
            meta.delete()
            if (!part.renameTo(meta)) throw IOException("$META cannot be written")
        }
    }

    companion object {
        /** `capabilities.record.version`: 2 added `imu_hz`; 3 replaces the rig with the clock (`clock_NNNN.jsonl`). */
        const val VERSION = 3
        /** 100 ms: 400 samples at four sensors and 1000 Hz, far from what the sensors' batches hold. */
        const val IMU_DRAIN_MS = 100L
        /** How long a close waits for a drain under way before it gives the last IMU file up. */
        const val IMU_CLOSE_WAIT_MS = 2000L
        val IMU_NAME = Regex("""imu_\d{4,6}\.bin""")
        const val OPEN = "open"
        const val FILMING = "filming"
        const val CLOSED = "closed"
        /** No request for this long, and an open recording is closed. */
        const val IDLE_MS = 60_000L
        /** What the node keeps of a recording beside its files; a dot-file, never one of them. */
        const val META = ".recording.json"
        private val ID = Regex("[A-Za-z0-9][A-Za-z0-9_-]{0,79}")
        private val RESERVED = listOf("open", "start", "stop", "close")
        /**
         * The camera block as a version 1 host reads it. A block an app up to 0.5 wrote has no `geometry`:
         * its `intrinsics` was the phone's lens data, which is `geometry` now, and it knew no calibration
         * of the app's and no `video_pts`, so `intrinsics` is null and `video_pts` is left out.
         */
        fun v1Camera(c: JSONObject): JSONObject {
            if (c.has("geometry")) return c
            val o = JSONObject(c.toString())
            o.put("geometry", o.opt("intrinsics") ?: JSONObject.NULL)
            o.put("intrinsics", JSONObject.NULL)
            o.remove("video_pts")
            return o
        }
        val ROUTES = listOf(
            "POST /record/open", "POST /record/start", "POST /record/stop", "POST /record/close",
            "GET /record/{rec_id}", "GET /record/{rec_id}/files/{name}", "DELETE /record/{rec_id}/files/{name}",
        )
    }
}
