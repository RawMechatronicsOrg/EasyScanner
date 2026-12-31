package com.rawmechatronics.easyscanner

import org.json.JSONObject
import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.net.HttpURLConnection
import java.net.InetAddress
import java.net.URL
import java.nio.file.Files
import java.security.MessageDigest
import java.util.concurrent.CopyOnWriteArrayList

/**
 * The hosted recording (`/record/...`, `docs/HOSTED.md`, "Recording") over
 * real HTTP on the loopback interface, as a host drives it: open, film the
 * stretches it chooses, stills in between, close, fetch every file and
 * delete it. The camera's video side is a fake that writes stand-in chunks;
 * the clock reference is [FakeClock].
 */
class HostedRecordTest {
    /** The video side: a chunk for every stretch filmed, written when it stops. */
    private class FakeVideo : HostedVideo {
        override val clock: () -> Long = System::nanoTime
        @Volatile override var failure: String? = null
        @Volatile override var frames = 0
        @Volatile override var chunks = 0
        override val physicalIds = listOf("5")
        /** What the video side reads at the open; null: it knows none. */
        @Volatile var bootMinusMono: Long? = 7_654_321_000L
        override fun bootMinusMonoNs(): Long? = bootMinusMono
        @Volatile var filming = false
        @Volatile var opened: HostedFilm? = null
        @Volatile var openFails: String? = null
        @Volatile var closes = 0
        private var dir: File? = null
        private var closed: (File) -> Unit = {}

        override fun open(film: HostedFilm, dir: File, closed: (File) -> Unit): FilmSpec {
            openFails?.let { throw HostedCameraException(it) }
            // a film of its own, counted from its first chunk, as the encoder's
            frames = 0
            chunks = 0
            opened = film
            this.dir = dir
            this.closed = closed
            return FilmSpec(
                "0", "realtime", 4080 to 3060, 4000 to 3000, film.fps, "video/hevc", "fake.encoder", film.bitrate, film.bitrateMode, null, 1,
                film.chunkS, 90, film.exposureNs ?: 10_000_000, film.iso ?: 100, 3.0, false,
                geometry = GEOMETRY,
            )
        }

        override fun start() {
            filming = true
            frames += 30
        }

        override fun stop() {
            if (!filming) return
            filming = false
            chunks++
            val d = dir!!
            closed(FilmFiles.writeAtomically(d, FilmFiles.name("video", chunks, "mp4"), "mp4 of chunk $chunks " + "x".repeat(1000 * chunks)))
            closed(FilmFiles.writeAtomically(d, FilmFiles.name("video", chunks, "json"), """{"chunk":$chunks}"""))
        }

        override fun close() {
            stop()
            closes++
        }
    }

    /** The sensors: what a test pushes is what the next drain hands on. */
    private class FakeImu : HostedImu {
        override val sensors = listOf(
            ImuSensor(1, "Fake Gyro", "Test", 0.001f, 34.9f, 2000),
            ImuSensor(2, "Fake Accel", "Test", 0.002f, 78.4f, 2000),
            ImuSensor(3, "Fake Gyro Uncalibrated", "Test", 0.001f, 34.9f, 2000),
        )
        override val maxHz = 500
        @Volatile override var dropped = 0L
        @Volatile var hz = 0
        @Volatile var listening = false
        private val pending = ArrayList<Triple<Int, Long, FloatArray>>()
        /** The next drain throws this. */
        @Volatile var fault: RuntimeException? = null
        /** Set: the next drain blocks until it is counted down. */
        @Volatile var hold: java.util.concurrent.CountDownLatch? = null
        /** Drains under way now, and the most there ever were at once. */
        private val inDrain = java.util.concurrent.atomic.AtomicInteger()
        @Volatile var mostAtOnce = 0
        /** Counted down by the drain that took [hold]. */
        @Volatile var entered: java.util.concurrent.CountDownLatch? = null

        override fun bootMinusMonoNs() = 1_234_567L
        /** The next listen throws this. */
        @Volatile var listenFault: RuntimeException? = null
        override fun listen(hz: Int) {
            listenFault?.let { throw it }
            this.hz = hz
            listening = true
        }

        override fun stopListening() {
            listening = false
        }

        fun push(kind: Int, tNs: Long, x: Float, y: Float, z: Float) = synchronized(pending) { pending += Triple(kind, tNs, floatArrayOf(x, y, z)) }

        override fun drain(sink: (kind: Int, n: Int, ts: LongArray, xyz: FloatArray) -> Unit) {
            val now = inDrain.incrementAndGet()
            mostAtOnce = maxOf(mostAtOnce, now)
            try {
                fault?.let {
                    fault = null
                    throw it
                }
                hold?.let {
                    hold = null
                    entered?.countDown()
                    it.await(10, java.util.concurrent.TimeUnit.SECONDS)
                }
                val got = synchronized(pending) { pending.toList().also { pending.clear() } }
                for ((k, t, v) in got) sink(k, 1, longArrayOf(t), v)
            } finally {
                inDrain.decrementAndGet()
            }
        }
    }

    /** A camera locked on a profile whose white balance is set by hand, stills automatic. */
    private class FakeCamera(val video: FakeVideo?, val imu: HostedImu? = null) : HostedCamera {
        @Volatile var wbMode = "manual"
        @Volatile var exposureMode = "manual"
        @Volatile var profile = HostedProfile(10_000_000, 100, 3.0f, "manual", false, listOf(2.0f, 1.0f, 1.0f, 1.8f))
        @Volatile var taken = 0

        override fun state() = HostedCameraState("ready", "locked", settled = true, cameraId = "0", stillSize = 4080 to 3060, profile = profile.copy(wbMode = wbMode, exposureMode = exposureMode))
        override fun capabilities(): JSONObject = JSONObject().put("camera_id", "0").put("sensor_orientation", 90)
        override fun lock(hint: JSONObject) = profile
        override fun profile(patch: JSONObject) = profile.copy(torch = patch.optBoolean("torch", profile.torch)).also { profile = it }
        override fun unlock() {}

        override fun shoot(onExposed: (HostedFrame) -> Unit, onJpeg: (ByteArray, Int, Int) -> Unit, onFailed: (String) -> Unit) {
            taken++
            Thread {
                onExposed(HostedFrame(System.nanoTime(), profile.exposureNs, profile.iso, profile.focusDiopters, "5"))
                onJpeg(byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 1, 2, 3, 0xFF.toByte(), 0xD9.toByte()), 4080, 3060)
            }.start()
        }

        override fun preview(): Pair<Long, ByteArray>? = null
        override fun tilt() = JSONObject()
        /** The app's calibration of this camera; null: none. */
        @Volatile var calibration: JSONObject? = null
        override fun calibration(): JSONObject? = calibration
        override fun video(): HostedVideo? = video
        @Volatile var refusal: String? = null
        override fun videoRefusal(): String? = refusal
        override fun imu(): HostedImu? = imu
    }

    private val ref = FakeClock()
    private val video = FakeVideo()
    private val imu = FakeImu()
    private val camera = FakeCamera(video, imu)
    private val store: File = Files.createTempDirectory("easyscanner-node-shots").toFile()
    private val recordings: File = Files.createTempDirectory("easyscanner-node-recordings").toFile()
    private var node = node(camera)
    private val servers = CopyOnWriteArrayList<HostedHttpServer>()
    private var base = serve(node)

    private fun node(cam: HostedCamera, idleMs: Long = HostedRecorder.IDLE_MS) = HostedApi(
        cam, store, appVersion = "0.3.1", recordings = recordings, clockClient = { ClockClient(it, connectTimeoutMs = 2000, readTimeoutMs = 2000) },
        recordIdleMs = idleMs, clockPeriodMs = 5,
    )

    private fun serve(n: HostedApi): String {
        val s = HostedHttpServer(InetAddress.getLoopbackAddress(), 0) { n.handle(it) }
        servers += s
        return "http://127.0.0.1:${s.port}"
    }

    @After
    fun tearDown() {
        node.close()
        for (s in servers) s.close()
        ref.close()
        store.deleteRecursively()
        recordings.deleteRecursively()
    }

    private class Reply(val code: Int, val bytes: ByteArray, val headers: Map<String, String>) {
        val json: JSONObject get() = JSONObject(String(bytes, Charsets.UTF_8))
        val error: String get() = json.optString("error")
    }

    private fun call(method: String, path: String, body: String? = null): Reply {
        val c = URL(base + path).openConnection() as HttpURLConnection
        c.requestMethod = method
        c.connectTimeout = 2000
        c.readTimeout = 20_000
        if (body != null) {
            c.doOutput = true
            c.setRequestProperty("Content-Type", "application/json")
            c.outputStream.use { it.write(body.toByteArray()) }
        }
        val code = c.responseCode
        val bytes = (if (code >= 400) c.errorStream else c.inputStream)?.use { it.readBytes() } ?: ByteArray(0)
        val headers = c.headerFields.filterKeys { it != null }.map { (k, v) -> k.lowercase() to v.joinToString(",") }.toMap()
        return Reply(code, bytes, headers)
    }

    private fun openBody(id: String = "scan-1", extra: String = "") =
        """{"rec_id":"$id","clock":"${ref.url}","chunk_s":5,"fps":30,"bitrate":80000000$extra}"""

    private fun open(id: String = "scan-1", extra: String = "") = call("POST", "/record/open", openBody(id, extra))

    private fun sha256(bytes: ByteArray) = MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }

    private fun files(id: String = "scan-1") = call("GET", "/record/$id").json.getJSONArray("files").let { a -> (0 until a.length()).map { a.getJSONObject(it) } }

    private fun lines(id: String, name: String) =
        String(call("GET", "/record/$id/files/$name").bytes).lines().filter { it.isNotBlank() }.map { JSONObject(it) }

    // ── what the host detects ───────────────────────────────────────────────

    @Test
    fun theRecordAnswerGivesTheBootMinusMonotonicOffsetReadAtTheOpen() {
        val o = open()
        assertEquals(200, o.code)
        assertEquals(7_654_321_000L, o.json.getJSONObject("camera").getLong("boot_minus_mono_ns"))
        // the same on every later answer
        assertEquals(7_654_321_000L, call("GET", "/record/scan-1").json.getJSONObject("camera").getLong("boot_minus_mono_ns"))
        // what the camera block had stays
        assertEquals("realtime", o.json.getJSONObject("camera").getString("timestamp_source"))
    }

    /** The JSON header of a recording's IMU file. */
    private fun imuHeader(name: String, id: String = "scan-1"): JSONObject {
        val b = call("GET", "/record/$id/files/$name").bytes
        val n = java.nio.ByteBuffer.wrap(b, 8, 4).order(java.nio.ByteOrder.LITTLE_ENDIAN).int
        return JSONObject(String(b, 12, n, Charsets.UTF_8))
    }

    @Test
    fun theImuHeaderHasTheCameraBlocksBootMinusMonotonicOffsetFromOneRead() {
        // the video side and the sensors would each read another value (7_654_321_000, 1_234_567)
        val o = open(extra = ""","imu_hz":200""")
        assertEquals(o.error, 200, o.code)
        imu.push(1, 7_000_000_000L, 0f, 0f, 0f)
        assertEquals("done", call("POST", "/record/close", "{}").json.getString("outcome"))
        assertEquals(7_654_321_000L, o.json.getJSONObject("camera").getLong("boot_minus_mono_ns"))
        assertEquals(7_654_321_000L, imuHeader("imu_0001.bin").getLong("boot_minus_mono_ns"))
    }

    @Test
    fun aVideoSideThatReadsNoOffsetLeavesItToTheImuHeaderAlone() {
        video.bootMinusMono = null
        val o = open(extra = ""","imu_hz":200""")
        assertEquals(o.error, 200, o.code)
        imu.push(1, 7_000_000_000L, 0f, 0f, 0f)
        assertEquals("done", call("POST", "/record/close", "{}").json.getString("outcome"))
        assertFalse(o.json.getJSONObject("camera").has("boot_minus_mono_ns"))
        assertEquals(1_234_567L, imuHeader("imu_0001.bin").getLong("boot_minus_mono_ns"))
    }

    @Test
    fun aNodeThatRecordsSaysSoAndOneThatCannotDoesNot() {
        val caps = call("GET", "/capabilities").json
        val record = caps.getJSONObject("record")
        assertEquals(3, record.getInt("version"))
        // what the phone's sensors are, for imu_hz
        val imuCaps = record.getJSONObject("imu")
        assertEquals(listOf(1, 2, 3), (0 until 3).map { imuCaps.getJSONArray("kinds").getInt(it) })
        assertEquals(3, imuCaps.getJSONArray("kinds").length())
        assertEquals(500, imuCaps.getInt("max_hz"))
        assertTrue(record.getJSONArray("files").toString().contains("imu_NNNN.bin"))
        assertTrue(record.getJSONArray("files").toString().contains("clock_NNNN.jsonl"))
        assertFalse(record.getJSONArray("files").toString().contains("rig_"))
        assertEquals(60.0, record.getDouble("idle_close_s"), 0.0)
        assertTrue(record.getJSONArray("routes").toString().contains("POST /record/open"))
        assertTrue(call("GET", "/status").json.isNull("recording"))

        assertTrue(caps.isNull("record_refusal"))
        // a camera without a video side has no recording at all
        val plain = node(FakeCamera(null))
        val plainBase = serve(plain)
        val was = base
        base = plainBase
        try {
            val none = call("GET", "/capabilities").json
            assertTrue(none.isNull("record"))
            assertTrue(none.isNull("record_refusal"))
            assertEquals(404, call("POST", "/record/open", openBody()).code)
        } finally {
            base = was
            plain.close()
        }
    }

    // ── a recording filmed in stretches ─────────────────────────────────────

    @Test
    fun aRecordingOpensFilmsStretchesClosesAndFetchesEveryFile() {
        val o = open(extra = ""","exposure_ns":2000000,"iso":400,"bitrate_mode":"cq"""")
        assertEquals(o.error, 200, o.code)
        assertEquals("open", o.json.getString("state"))
        // the camera block the files will carry
        val cam = o.json.getJSONObject("camera")
        assertEquals("video/hevc", cam.getString("codec"))
        assertEquals(2_000_000L, cam.getLong("exposure_ns"))
        assertEquals(400, cam.getInt("iso"))
        assertEquals("realtime", cam.getString("timestamp_source"))
        assertEquals("sensor_timestamp_us", cam.getString("video_pts"))
        // no calibration of the app's
        assertTrue(cam.isNull("intrinsics"))
        // the camera's geometry as the phone reports it; what it does not report is null
        val k = cam.getJSONObject("geometry")
        assertEquals(listOf(3000.0, 3000.0, 2040.0, 1530.0, 0.0), (0 until 5).map { k.getJSONArray("calibration").getDouble(it) })
        assertTrue(k.isNull("distortion"))
        assertEquals("gyroscope", k.getString("pose_reference"))
        assertEquals(listOf(0, 0, 4080, 3060), (0 until 4).map { k.getJSONArray("crop_region").getInt(it) })
        assertEquals("off", k.getString("distortion_correction"))
        // no imu_hz: no sensors and no IMU files
        assertFalse(imu.listening)
        assertFalse(o.json.has("imu"))
        assertEquals(HostedFilm(30, 80_000_000, "cq", 5.0, 2_000_000, 400), video.opened)
        // the open's exchange is made and logged before it answers
        val clock = o.json.getJSONObject("clock")
        assertEquals(ref.url, clock.getString("url"))
        assertTrue(clock.getLong("exchanges") >= 1)
        assertEquals("GET /clock", ref.requests.first())
        assertFalse(o.json.has("rig"))
        assertEquals("open", call("GET", "/status").json.getJSONObject("recording").getString("state"))
        // the same open again (its answer lost): the same recording
        assertEquals(200, open().code)

        for (stop in 1..3) {
            // a still at the stop, as always, while the recording is open and not filming
            val shot = call("POST", "/shots", """{"id":"stop-$stop","meta":{},"wait":"exposed"}""")
            assertEquals(shot.error, 201, shot.code)
            // the stretch to the next stop
            assertEquals(200, call("POST", "/record/start", """{"rec_id":"scan-1"}""").code)
            assertEquals("filming", call("GET", "/record/scan-1").json.getString("state"))
            // no still while filming, and the profile stays as it is
            val refused = call("POST", "/shots", """{"id":"during-$stop","meta":{},"wait":"exposed"}""")
            assertEquals(409, refused.code)
            assertTrue(refused.error, refused.error.contains("filming"))
            assertEquals(409, call("POST", "/profile", """{"torch":true}""").code)
            // starting again is no harm
            assertEquals(200, call("POST", "/record/start", "{}").code)
            assertEquals(200, call("POST", "/record/stop", "{}").code)
            assertEquals("open", call("GET", "/record/scan-1").json.getString("state"))
        }
        // chunks numbered through the recording
        val names = files().map { it.getString("name") }.filter { it.startsWith("video_") }
        assertEquals((1..3).flatMap { listOf("video_%04d.json".format(it), "video_%04d.mp4".format(it)) }, names)

        // a real recording takes longer than the burst of clock exchanges the log begins with
        val until = System.nanoTime() + 5_000_000_000L
        while (call("GET", "/record/scan-1").json.getJSONObject("clock").getLong("exchanges") < ClockLogger.BURST + 2 && System.nanoTime() < until) Thread.sleep(20)
        val closed = call("POST", "/record/close", "{}")
        assertEquals(200, closed.code)
        assertEquals("closed", closed.json.getString("state"))
        assertEquals("done", closed.json.getString("outcome"))
        assertEquals(1, video.closes)
        // idempotent
        assertEquals("closed", call("POST", "/record/close", """{"rec_id":"scan-1"}""").json.getString("state"))
        assertEquals(1, video.closes)
        assertTrue(call("GET", "/status").json.isNull("recording"))
        assertEquals(409, call("POST", "/record/start", "{}").code)

        // every file: final names only, its size and SHA-256, byte for byte
        val list = files()
        val all = list.map { it.getString("name") }
        assertTrue(all.toString(), all.contains("run.json"))
        assertTrue(all.toString(), all.any { it.startsWith("clock_") && it.endsWith(".jsonl") })
        assertFalse(all.toString(), all.any { it.startsWith("rig_") })
        assertFalse(all.any { it.startsWith(".") })
        for (f in list) {
            val name = f.getString("name")
            val got = call("GET", "/record/scan-1/files/$name")
            assertEquals(200, got.code)
            assertEquals(f.getLong("size"), got.bytes.size.toLong())
            assertEquals(f.getString("sha256"), sha256(got.bytes))
            assertEquals(sha256(got.bytes), got.headers["x-sha256"])
            assertArrayEquals(File(recordings, "scan-1/$name").readBytes(), got.bytes)
        }

        val run = JSONObject(String(call("GET", "/record/scan-1/files/run.json").bytes))
        assertEquals("done", run.getString("outcome"))
        assertEquals(3, run.getInt("video_chunks"))
        assertEquals("5", run.getJSONArray("physical_ids").getString(0))
        val film = run.getJSONArray("film")
        assertEquals(3, film.length())
        for (i in 0 until 3) assertTrue(film.getJSONObject(i).getLong("t_end_ns") >= film.getJSONObject(i).getLong("t_start_ns"))
        assertFalse(run.has("rings"))
        assertFalse(run.has("rig_segments"))
        assertFalse(run.has("imu_chunks"))
        assertFalse(all.any { it.startsWith("imu_") })

        // the clock log ran from open to close: the open's exchange, the burst and the rest, one x line each
        val log = list.filter { it.getString("name").startsWith("clock_") }.flatMap { lines("scan-1", it.getString("name")) }
        assertTrue(log.all { it.getString("k") == "x" })
        assertTrue(log.size >= ClockLogger.BURST + 2)
        assertEquals(closed.json.getJSONObject("clock").getLong("exchanges"), log.size.toLong())
        assertEquals(ref.requests.size, log.size)
        assertTrue(log.all { it.getLong("boot") == ref.boot })
        assertTrue(log.all { it.getLong("t4_ns") >= it.getLong("t1_ns") && it.getLong("t3_us") > it.getLong("t2_us") })
        assertEquals(run.getInt("clock_chunks"), list.count { it.getString("name").startsWith("clock_") })

        // the host stored them: freed, and gone from the list
        for (f in list) assertEquals(200, call("DELETE", "/record/scan-1/files/${f.getString("name")}").code)
        assertTrue(files().isEmpty())
        assertEquals(404, call("GET", "/record/scan-1/files/run.json").code)
        assertEquals(404, call("DELETE", "/record/scan-1/files/run.json").code)
    }

    @Test
    fun aRecordingIsRefusedWhatItCannotBeOpenedWith() {
        // nothing that is not an address of the local network, and nothing without its numbers
        for (clock in listOf("\"http://example.com/clock\"", "\"https://127.0.0.1/clock\"", "\"127.0.0.1:8000\"", "42", "{}")) {
            val r = call("POST", "/record/open", """{"rec_id":"scan-1","clock":$clock,"chunk_s":5,"fps":30,"bitrate":80000000}""")
            assertEquals(clock, 400, r.code)
            assertTrue(r.error, r.error.contains("clock"))
        }
        assertEquals(400, call("POST", "/record/open", """{"rec_id":"scan-1","clock":"${ref.url}","fps":30,"bitrate":80000000}""").code)
        assertEquals(400, call("POST", "/record/open", """{"rec_id":"bad id","clock":"${ref.url}","chunk_s":5,"fps":30,"bitrate":80000000}""").code)
        // the names of the routes are not recordings: GET /record/open could not reach one
        for (id in listOf("open", "start", "stop", "close")) {
            val r = open(id)
            assertEquals(id, 400, r.code)
            assertTrue(r.error, r.error.contains("rec_id"))
        }
        // nothing was asked of the clock for a refused open
        assertTrue(ref.requests.isEmpty())
        assertEquals(400, open(extra = ""","exposure_ns":40000000""").code)
        assertEquals(400, open(extra = ""","bitrate_mode":"abr"""").code)
        // a white balance only frozen where the metering left it does not survive the session the recording builds
        camera.wbMode = "auto_locked"
        assertEquals(409, open().code)
        camera.wbMode = "manual"
        // nor does an exposure
        camera.exposureMode = "auto_locked"
        val frozen = open()
        assertEquals(409, frozen.code)
        assertTrue(frozen.error, frozen.error.contains("exposure is frozen"))
        camera.exposureMode = "manual"
        // the camera cannot film next to full-size stills
        video.openFails = "the camera cannot film next to full-size 4080x3060 stills"
        val camFails = open()
        assertEquals(503, camFails.code)
        assertTrue(camFails.error.contains("full-size"))
        assertFalse(File(recordings, "scan-1").exists())
        video.openFails = null
        // nothing was left behind by the refusals: the recording opens now
        assertEquals(200, open().code)
        // another one while it is open
        assertEquals(409, open("scan-2").code)
        assertEquals(409, call("POST", "/record/start", """{"rec_id":"scan-2"}""").code)
        call("POST", "/record/close", "{}")
        // a closed one is not opened again
        assertEquals(409, open().code)
        assertEquals(200, open("scan-2").code)
    }

    @Test
    fun aSetupThatFailsAfterTheClockProbeLeavesNothingRunning() {
        imu.listenFault = IllegalStateException("no sensors today")
        val r = open(extra = ""","imu_hz":200""")
        assertEquals(500, r.code)
        assertTrue(r.error, r.error.contains("no sensors today"))
        assertTrue(call("GET", "/status").json.isNull("recording"))
        assertFalse(File(recordings, "scan-1").exists())
        assertEquals(1, video.closes)
        // the exchanges are not going on: the reference sees no more requests
        Thread.sleep(100)
        val seen = ref.requests.size
        Thread.sleep(200)
        assertEquals(seen, ref.requests.size)
        imu.listenFault = null
        assertEquals(200, open(extra = ""","imu_hz":200""").code)
    }

    @Test
    fun aClockThatStreamsEndlesslyIsABadGatewayInTimeAndBlocksNothing() {
        ref.intercept = { _, _ -> FakeClock.Response(200, "", endless = true) }
        val began = System.nanoTime()
        val r = open()
        val tookMs = (System.nanoTime() - began) / 1_000_000
        assertEquals(502, r.code)
        assertTrue(r.error, r.error.contains("too large") || r.error.contains("within"))
        assertTrue("took $tookMs ms", tookMs < 6000)
        // nothing is kept, and the lock is free: another call answers at once
        val t = System.nanoTime()
        assertTrue(call("GET", "/status").json.isNull("recording"))
        assertTrue((System.nanoTime() - t) / 1_000_000 < 1000)
        ref.intercept = null
        assertEquals(200, open().code)
    }

    @Test
    fun aClockThatDoesNotAnswerIsABadGatewayAndNothingIsKept() {
        val gone = FakeClock()
        val url = gone.url
        gone.close()
        val r = call("POST", "/record/open", """{"rec_id":"scan-1","clock":"$url","chunk_s":5,"fps":30,"bitrate":80000000}""")
        assertEquals(502, r.code)
        assertTrue(r.error, r.error.contains("clock"))
        // one that answers, but not as a clock
        ref.intercept = { _, _ -> FakeClock.Response(200, """{"status":"ok"}""") }
        assertEquals(502, open().code)
        ref.intercept = { _, _ -> FakeClock.Response(404, "no") }
        assertEquals(502, open().code)
        assertTrue(call("GET", "/status").json.isNull("recording"))
        assertFalse(File(recordings, "scan-1").exists())
        assertEquals(null, video.opened)
        // and once it answers, the same id opens
        ref.intercept = null
        assertEquals(200, open().code)
    }

    @Test
    fun aRecordingWithoutAClockHasNoClockFiles() {
        val o = call("POST", "/record/open", """{"rec_id":"scan-1","chunk_s":5,"fps":30,"bitrate":80000000}""")
        assertEquals(o.error, 200, o.code)
        assertTrue(o.json.isNull("clock"))
        call("POST", "/record/start", "{}")
        call("POST", "/record/stop", "{}")
        Thread.sleep(100)
        val closed = call("POST", "/record/close", "{}").json
        assertEquals("done", closed.getString("outcome"))
        assertTrue(closed.isNull("clock"))
        assertTrue(files().none { it.getString("name").startsWith("clock_") })
        assertEquals(0, JSONObject(String(call("GET", "/record/scan-1/files/run.json").bytes)).getInt("clock_chunks"))
        assertTrue(ref.requests.isEmpty())
    }

    @Test
    fun aHostThatGoesQuietHasItsRecordingClosed() {
        node.close()
        node = node(camera, idleMs = 300)
        base = serve(node)
        assertEquals(200, open().code)
        assertEquals(200, call("POST", "/record/start", "{}").code)
        // nothing more from the host
        Thread.sleep(1200)
        assertFalse(video.filming)
        val s = call("GET", "/record/scan-1").json
        assertEquals("closed", s.getString("state"))
        assertEquals("failed", s.getString("outcome"))
        assertTrue(s.getString("reason"), s.getString("reason").contains("no request from the host"))
        val run = JSONObject(File(recordings, "scan-1/run.json").readText())
        assertEquals("failed", run.getString("outcome"))
        // the chunk under way was closed
        assertTrue(File(recordings, "scan-1/video_0001.mp4").isFile)
    }

    @Test
    fun theMonitorPollingStatusDoesNotKeepARecordingOpenTheHostAskingAboutItDoes() {
        node.close()
        node = node(camera, idleMs = 400)
        base = serve(node)
        assertEquals(200, open().code)
        assertEquals(200, call("POST", "/record/start", "{}").code)
        // the host asks about its recording now and then: it stays open
        repeat(12) {
            Thread.sleep(100)
            assertEquals(200, call("GET", "/record/scan-1").code)
        }
        assertEquals("filming", call("GET", "/record/scan-1").json.getString("state"))
        // the host's scan is gone; only its camera monitor polls /status
        repeat(12) {
            Thread.sleep(100)
            call("GET", "/status")
        }
        assertFalse(video.filming)
        assertEquals("closed", call("GET", "/record/scan-1").json.getString("state"))
        // and the next one can open its own
        assertEquals(200, open("scan-2").code)
    }

    @Test
    fun aCameraThatCannotTimeItsFilmSaysWhyAndIsNotOfferedForRecording() {
        val cam = FakeCamera(null).apply { refusal = "this phone cannot record: before Android 13 ..." }
        val n = node(cam)
        val was = base
        base = serve(n)
        try {
            val caps = call("GET", "/capabilities").json
            assertTrue(caps.isNull("record"))
            assertEquals(cam.refusal, caps.getString("record_refusal"))
            val r = open()
            assertEquals(503, r.code)
            assertEquals(cam.refusal, r.error)
        } finally {
            base = was
            n.close()
        }
    }

    @Test
    fun theCloseAnswersWithWhatTheFilmAndTheClockExchangesCameTo() {
        assertEquals(200, open().code)
        call("POST", "/record/start", "{}")
        call("POST", "/record/stop", "{}")
        val closed = call("POST", "/record/close", "{}").json
        assertEquals("closed", closed.getString("state"))
        assertEquals(1, closed.getInt("chunks"))
        assertEquals(30, closed.getInt("frames"))
        assertEquals("5", closed.getJSONArray("physical_ids").getString(0))
        assertTrue(closed.isNull("error"))
        val clock = closed.getJSONObject("clock")
        assertEquals(ref.url, clock.getString("url"))
        // the open's and the close's at least
        assertTrue(clock.getLong("exchanges") >= 2)
        assertEquals(0L, clock.getLong("failed"))
        assertFalse(clock.isNull("last_delay_ns"))
        assertTrue(clock.isNull("last_error"))
        // and so does the status afterwards
        assertEquals(1, call("GET", "/record/scan-1").json.getInt("chunks"))
    }

    @Test
    fun theCameraBlockCarriesTheAppsCalibrationWhereItHoldsAtTheFilmsFocus() {
        camera.calibration = JSONObject().put("fx", 3125.0).put("focus_diopters", 3.05).put("camera_id", "0")
        val o = open()
        assertEquals(o.error, 200, o.code)
        assertEquals(3125.0, o.json.getJSONObject("camera").getJSONObject("intrinsics").getDouble("fx"), 0.0)
        call("POST", "/record/close", "{}")
        // solved at another focus: it does not hold for this film
        camera.calibration = JSONObject().put("fx", 3125.0).put("focus_diopters", 2.5).put("camera_id", "0")
        assertTrue(open("scan-2").json.getJSONObject("camera").isNull("intrinsics"))
    }

    @Test
    fun aLockedExposureLongerThanAFrameIsRefusedForTheFilm() {
        camera.profile = camera.profile.copy(exposureNs = 40_000_000)
        val r = open()
        assertEquals(409, r.code)
        assertTrue(r.error, r.error.contains("exposure_ns"))
        // with the film's own exposure it opens
        assertEquals(200, open(extra = ",\"exposure_ns\":4000000,\"iso\":800").code)
    }

    @Test
    fun aRecordingFetchedToTheLastFileGoesAndWhatAStoppedNodeWasWritingIsCleared() {
        assertEquals(200, open().code)
        call("POST", "/record/start", "{}")
        call("POST", "/record/stop", "{}")
        call("POST", "/record/close", "{}")
        val names = files().map { it.getString("name") }
        for (n in names.dropLast(1)) assertEquals(200, call("DELETE", "/record/scan-1/files/$n").code)
        assertTrue(File(recordings, "scan-1").isDirectory)
        assertEquals(200, call("DELETE", "/record/scan-1/files/${names.last()}").code)
        assertFalse(File(recordings, "scan-1").exists())
        // what it was is still said, with nothing left to fetch
        val s = call("GET", "/record/scan-1").json
        assertEquals("closed", s.getString("state"))
        assertEquals(0, s.getJSONArray("files").length())

        // a node stopped in the middle of a recording: its temporary files go at the next start, its files stay
        assertEquals(200, open("scan-2").code)
        call("POST", "/record/start", "{}")
        call("POST", "/record/stop", "{}")
        File(recordings, "scan-2/.video_0002.mp4.part").writeText("half")
        node.close()
        File(recordings, "scan-2/.clock_0009.jsonl.part").writeText("half")
        node = node(camera)
        base = serve(node)
        assertFalse(File(recordings, "scan-2/.video_0002.mp4.part").exists())
        assertFalse(File(recordings, "scan-2/.clock_0009.jsonl.part").exists())
        assertTrue(File(recordings, "scan-2/video_0001.mp4").isFile)
        assertEquals("closed", call("GET", "/record/scan-2").json.getString("state"))
    }

    @Test
    fun aRecordingANodeBeforeLeftBehindIsStillThereToFetch() {
        assertEquals(200, open().code)
        call("POST", "/record/start", "{}")
        call("POST", "/record/stop", "{}")
        call("POST", "/record/close", "{}")
        val before = files().map { it.getString("name") to it.getString("sha256") }
        // the app is stopped and started again
        node.close()
        node = node(camera)
        base = serve(node)
        val s = call("GET", "/record/scan-1").json
        assertEquals("closed", s.getString("state"))
        assertEquals("done", s.getString("outcome"))
        // the clock as at the open, without the figures: run.json has them
        assertEquals(JSONObject().put("url", ref.url).toString(), s.getJSONObject("clock").toString())
        assertEquals(before, files().map { it.getString("name") to it.getString("sha256") })
        assertEquals(200, call("GET", "/record/scan-1/files/video_0001.mp4").code)
        // and its id is not taken again
        assertEquals(409, open().code)
    }

    @Test
    fun aRecordingAnEarlierVersionLeftIsServedWithItsRigLog() {
        node.close()
        // as a version before record version 3 left it: the rig in its note, the clock log as rig_NNNN.jsonl
        val dir = File(recordings, "old-1").apply { mkdirs() }
        File(dir, HostedRecorder.META).writeText("""{"rec_id":"old-1","camera":{"camera_id":"0"},"rig":{"address":"192.168.0.20","pose_hz":200},"outcome":"done"}""")
        File(dir, "video_0001.mp4").writeText("mp4")
        File(dir, "rig_0001.jsonl").writeText("""{"k":"x","t1_ns":1,"t2_us":2,"t3_us":3,"t4_ns":4}""" + "\n")
        File(dir, "run.json").writeText("""{"outcome":"done","rig_segments":1,"rings":[]}""")
        node = node(camera)
        base = serve(node)
        val s = call("GET", "/record/old-1").json
        assertEquals("closed", s.getString("state"))
        assertEquals("done", s.getString("outcome"))
        assertTrue(s.isNull("clock"))
        assertEquals(listOf("rig_0001.jsonl", "run.json", "video_0001.mp4"), files("old-1").map { it.getString("name") })
        val got = call("GET", "/record/old-1/files/rig_0001.jsonl")
        assertEquals(200, got.code)
        assertArrayEquals(File(dir, "rig_0001.jsonl").readBytes(), got.bytes)
        // fetched and freed like any other, and the recording goes with its last file
        for (n in listOf("rig_0001.jsonl", "run.json", "video_0001.mp4")) assertEquals(200, call("DELETE", "/record/old-1/files/$n").code)
        assertFalse(dir.exists())
    }

    @Test
    fun anOldRecordingsCameraBlockIsAnsweredInTheMeaningOfVersion1() {
        node.close()
        val dir = File(recordings, "old-2").apply { mkdirs() }
        File(dir, HostedRecorder.META).writeText(
            """{"rec_id":"old-2","camera":{"camera_id":"0","fps":30,"intrinsics":{"calibration":[1.0,2.0,3.0,4.0,0.0],"distortion":null}},"rig":{"address":"192.168.0.20"},"outcome":"done"}""",
        )
        File(dir, "rig_0001.jsonl").writeText("{}\n")
        node = node(camera)
        base = serve(node)
        val s = call("GET", "/record/old-2").json
        val c = s.getJSONObject("camera")
        assertEquals(30, c.getInt("fps"))
        assertEquals(1.0, c.getJSONObject("geometry").getJSONArray("calibration").getDouble(0), 0.0)
        assertTrue(c.has("intrinsics") && c.isNull("intrinsics"))
        assertFalse(c.has("video_pts"))
        assertTrue(s.isNull("clock"))
        assertEquals(200, call("GET", "/record/old-2/files/rig_0001.jsonl").code)
    }

    @Test
    fun aFileBeingWrittenIsNotListedAndUnknownNamesAreNotServed() {
        assertEquals(200, open().code)
        File(recordings, "scan-1/.video_0002.mp4.part").writeText("half")
        File(recordings, "scan-1/notes.txt").writeText("not a recording's file")
        val names = files().map { it.getString("name") }
        assertFalse(names.toString(), names.any { it.endsWith(".part") || it == "notes.txt" })
        assertEquals(404, call("GET", "/record/scan-1/files/.video_0002.mp4.part").code)
        assertEquals(404, call("GET", "/record/scan-1/files/notes.txt").code)
        assertEquals(404, call("GET", "/record/nope").code)
        assertEquals(405, call("PUT", "/record/scan-1").code)
    }

    // ── record version 2: the IMU ───────────────────────────────────────────

    @Test
    fun theSensorsListenWhileTheRecordingIsOpenAndTheirFilesAreServedLikeTheFilms() {
        val o = open(extra = ""","imu_hz":400""")
        assertEquals(o.error, 200, o.code)
        assertTrue(imu.listening)
        assertEquals(400, imu.hz)
        // chunk_s 5: the first file holds 5 s of sensor time
        val t0 = 7_000_000_000L
        for (i in 0 until 30) {
            imu.push(1, t0 + i * 200_000_000L, 0.01f * i, 0f, 0f)
            imu.push(2, t0 + i * 200_000_000L, 0f, 9.8f, 0f)
        }
        val until = System.nanoTime() + 5_000_000_000L
        while (files().none { it.getString("name") == "imu_0001.bin" } && System.nanoTime() < until) Thread.sleep(20)
        assertTrue(files().any { it.getString("name") == "imu_0001.bin" })
        // also between a stop and the next start
        call("POST", "/record/start", "{}")
        call("POST", "/record/stop", "{}")
        assertTrue(imu.listening)
        imu.push(3, t0 + 3_000_000_000L, 0.5f, 0f, 0f)
        Thread.sleep(250)
        // lost after the last file began: in no header, only in run.json
        imu.dropped = 5
        val closed = call("POST", "/record/close", "{}").json
        assertEquals("done", closed.getString("outcome"))
        assertFalse(imu.listening)
        val stats = closed.getJSONObject("imu")
        assertEquals(400, stats.getInt("requested_hz"))
        assertEquals(2, stats.getInt("chunks"))
        assertEquals(61L, stats.getLong("samples"))
        assertTrue(stats.isNull("error"))

        val list = files().filter { it.getString("name").startsWith("imu_") }
        assertEquals(listOf("imu_0001.bin", "imu_0002.bin"), list.map { it.getString("name") })
        var records = 0
        for ((i, f) in list.withIndex()) {
            val name = f.getString("name")
            val got = call("GET", "/record/scan-1/files/$name")
            assertEquals(200, got.code)
            assertEquals("application/octet-stream", got.headers["content-type"])
            assertEquals(f.getLong("size"), got.bytes.size.toLong())
            assertEquals(f.getString("sha256"), sha256(got.bytes))
            assertEquals(sha256(got.bytes), got.headers["x-sha256"])
            assertEquals("ESIMU01\n", String(got.bytes, 0, 8, Charsets.US_ASCII))
            val n = java.nio.ByteBuffer.wrap(got.bytes, 8, 4).order(java.nio.ByteOrder.LITTLE_ENDIAN).int
            assertEquals(0, (12 + n) % 8)
            assertEquals(0, (got.bytes.size - 12 - n) % 24)
            records += (got.bytes.size - 12 - n) / 24
            val h = JSONObject(String(got.bytes, 12, n, Charsets.UTF_8))
            assertEquals("easyscanner.imu.v1", h.getString("schema"))
            assertEquals(i + 1, h.getInt("chunk"))
            assertEquals("boottime", h.getString("clock"))
            assertEquals(400, h.getInt("requested_hz"))
            assertEquals("realtime", h.getString("camera_timestamp_source"))
            // the camera block's, one read at the open, not the sensors' own (1_234_567)
            assertEquals(o.json.getJSONObject("camera").getLong("boot_minus_mono_ns"), h.getLong("boot_minus_mono_ns"))
            assertEquals(3, h.getJSONArray("sensors").length())
            assertEquals("Fake Gyro", h.getJSONArray("sensors").getJSONObject(0).getString("name"))
            assertEquals(0L, h.getLong("dropped"))
        }
        assertEquals(61, records)
        val run = JSONObject(String(call("GET", "/record/scan-1/files/run.json").bytes))
        assertEquals(2, run.getInt("imu_chunks"))
        assertEquals(61L, run.getLong("imu_samples"))
        assertEquals(5L, run.getLong("imu_dropped"))
        // freed like the others
        for (f in list) assertEquals(200, call("DELETE", "/record/scan-1/files/${f.getString("name")}").code)
        assertTrue(files().none { it.getString("name").startsWith("imu_") })
    }

    @Test
    fun aRecordingTheHostLeavesHasItsSensorsStoppedAndItsLastImuFileFinished() {
        node.close()
        node = node(camera, idleMs = 300)
        base = serve(node)
        assertEquals(200, open(extra = ""","imu_hz":200""").code)
        imu.push(1, 1_000L, 1f, 2f, 3f)
        Thread.sleep(1200)
        assertFalse(imu.listening)
        assertEquals("failed", call("GET", "/record/scan-1").json.getString("outcome"))
        assertTrue(File(recordings, "scan-1/imu_0001.bin").isFile)
        assertFalse(File(recordings, "scan-1/.imu_0001.bin.part").exists())
    }

    @Test
    fun imuHzIsAWholeNumberUpToAThousandAndNeedsSensors() {
        for (bad in listOf("1001", "-1", "2.5", "\"fast\"")) {
            val r = open(extra = ""","imu_hz":$bad""")
            assertEquals(bad, 400, r.code)
            assertTrue(r.error, r.error.contains("imu_hz"))
        }
        assertFalse(imu.listening)
        assertFalse(File(recordings, "scan-1").exists())
        // 0 is the same as none
        assertEquals(200, open(extra = ""","imu_hz":0""").code)
        assertFalse(imu.listening)
        call("POST", "/record/close", "{}")

        // a phone without sensors records without them, and says so
        val bare = node(FakeCamera(video, null))
        val was = base
        base = serve(bare)
        try {
            assertTrue(call("GET", "/capabilities").json.getJSONObject("record").isNull("imu"))
            val r = open("scan-2", ""","imu_hz":100""")
            assertEquals(409, r.code)
            assertTrue(r.error, r.error.contains("imu_hz"))
            assertEquals(200, open("scan-2").code)
        } finally {
            base = was
            bare.close()
        }
    }

    @Test
    fun aDrainThatFailsEndsTheImuPartOfTheRecordingAndSaysWhyButTheRecordingCloses() {
        assertEquals(200, open(extra = ""","imu_hz":200""").code)
        imu.push(1, 1_000L, 1f, 2f, 3f)
        imu.fault = IllegalStateException("sensor batch went wrong")
        val until = System.nanoTime() + 5_000_000_000L
        while (call("GET", "/record/scan-1").json.getJSONObject("imu").isNull("error") && System.nanoTime() < until) Thread.sleep(20)
        val error = call("GET", "/record/scan-1").json.getJSONObject("imu").getString("error")
        assertTrue(error, error.contains("sensor batch went wrong"))
        // the sensors are off at once, not at the close
        assertFalse(imu.listening)
        val closed = call("POST", "/record/close", "{}")
        assertEquals(200, closed.code)
        assertEquals("closed", closed.json.getString("state"))
        assertEquals("failed", closed.json.getString("outcome"))
        assertTrue(closed.json.getString("reason"), closed.json.getString("reason").contains("IMU"))
        assertFalse(File(recordings, "scan-1").listFiles()!!.any { it.name.contains("imu_") })
        // the close ran to its end: nothing is left open, the next recording opens
        assertTrue(call("GET", "/status").json.isNull("recording"))
        assertEquals(200, open("scan-2").code)
    }

    @Test
    fun aCloseNeverDrainsBesideADrainStillUnderWayAndKeepsNothingOfIt() {
        assertEquals(200, open(extra = ""","imu_hz":200""").code)
        imu.push(1, 1_000L, 1f, 2f, 3f)
        val release = java.util.concurrent.CountDownLatch(1)
        val entered = java.util.concurrent.CountDownLatch(1)
        imu.entered = entered
        imu.hold = release
        assertTrue(entered.await(5, java.util.concurrent.TimeUnit.SECONDS))
        // the drain is stuck in the sensors: the close waits for it, then gives the IMU part up
        val closed = call("POST", "/record/close", "{}").json
        assertEquals("closed", closed.getString("state"))
        assertEquals("failed", closed.getString("outcome"))
        assertTrue(closed.getString("reason"), closed.getString("reason").contains("did not end"))
        assertFalse(imu.listening)
        release.countDown()
        Thread.sleep(300)
        // never two drains at once, and what the late one wrote is gone
        assertEquals(1, imu.mostAtOnce)
        assertFalse(File(recordings, "scan-1").listFiles()!!.any { it.name.contains("imu_") })
        assertTrue(files().none { it.getString("name").startsWith("imu_") })
    }

    private companion object {
        val GEOMETRY = CameraGeometry(
            calibration = listOf(3000f, 3000f, 2040f, 1530f, 0f), distortion = null,
            poseRotation = listOf(0f, 0f, 0f, 1f), poseTranslation = listOf(0f, 0f, 0f), poseReference = "gyroscope",
            pixelArray = 4080 to 3060, preCorrectionActiveArray = listOf(0, 0, 4080, 3060), activeArrayRect = listOf(0, 0, 4080, 3060),
            physicalSizeMm = 5.6f to 4.2f, cropRegion = listOf(0, 0, 4080, 3060), distortionCorrection = "off", videoStabilization = "off",
        )
    }
}
