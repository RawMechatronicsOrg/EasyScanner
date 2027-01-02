package com.rawmechatronics.easyscanner

import org.json.JSONArray
import org.json.JSONObject
import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.BufferedInputStream
import java.io.IOException
import java.net.HttpURLConnection
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.ServerSocket
import java.net.Socket
import java.net.URL
import java.nio.file.Files
import java.security.MessageDigest
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger

/**
 * The hosted stream (`docs/STREAM.md`, "Hosted") over real HTTP and a real
 * stream connection on the loopback interface, as a host drives it: the
 * capabilities, `/stream/open` and its refusals, the routes it closes while
 * it is open, a host that connects and gets the frames paired with their
 * results, the IMU, the clock exchanges, the stills it asks for and the
 * phone's `STATUS`, the drop rule asking the encoder for a key frame, the
 * host's `END`, and `/stream/close`. The camera's stream side is
 * [FakeStreamVideo]; the times are shortened.
 */
class HostedStreamTest {
    private val loopback: InetAddress = InetAddress.getLoopbackAddress()
    private val timing = StreamTiming(
        helloWaitMs = 2000, silentMs = 3000, takeoverMs = 300, giveUpMs = 60_000, closeWaitMs = 1000,
        pingBurst = 3, pingBurstMs = 10, pingPeriodMs = 50, statusPeriodMs = 100,
    )
    private val video = FakeStreamVideo()
    private val imu = FakeImu().also { video.imu = it }
    private val camera = FakeStreamCamera(video, imu, recording = IdleVideo())
    private val store = Files.createTempDirectory("easyscanner-stream-shots").toFile()
    private val recordings = Files.createTempDirectory("easyscanner-stream-recordings").toFile()
    private val toClose = CopyOnWriteArrayList<AutoCloseable>()
    /** Every socket the streams listened on, to ask whether they are closed. */
    private val listened = CopyOnWriteArrayList<ServerSocket>()
    @Volatile private var appScan = false
    private val streamPort = freePort()
    private var node = node(camera)
    private var base = serve(node)

    private fun freePort(): Int = ServerSocket(0, 1, loopback).use { it.localPort }

    private fun node(cam: HostedCamera, timing: StreamTiming = this.timing, port: Int = streamPort) = HostedApi(
        cam, store, appVersion = "0.7.0", recordings = recordings, streamPort = port,
        streamSocket = { ServerSocket(it, 4, loopback).also { s -> listened += s } }, streamTiming = timing, appScanOpen = { appScan },
    ).also { n -> toClose += AutoCloseable { n.close() } }

    private fun serve(n: HostedApi): String {
        val s = HostedHttpServer(loopback, 0) { n.handle(it) }
        toClose += AutoCloseable { s.close() }
        return "http://127.0.0.1:${s.port}"
    }

    @After
    fun tearDown() {
        for (c in toClose.reversed()) {
            try {
                c.close()
            } catch (_: Exception) {
            }
        }
        store.deleteRecursively()
        recordings.deleteRecursively()
    }

    private class Reply(val code: Int, val text: String) {
        val json: JSONObject get() = JSONObject(text)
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
        return Reply(code, String(bytes, Charsets.UTF_8))
    }

    private fun open(body: String = "{}"): JSONObject {
        val r = call("POST", "/stream/open", body)
        assertEquals(r.text, 200, r.code)
        return r.json
    }

    private fun until(what: String, timeoutMs: Long = 5000, test: () -> Boolean) {
        val end = System.nanoTime() + timeoutMs * 1_000_000L
        while (!test()) {
            if (System.nanoTime() > end) throw AssertionError("not within $timeoutMs ms: $what")
            Thread.sleep(5)
        }
    }

    /** A host of the tests: the host's side of the stream connection, made with the app's own codec. */
    private inner class Host(port: Int, receiveBuffer: Int? = null) : AutoCloseable {
        val socket = Socket().apply {
            receiveBuffer?.let { receiveBufferSize = it }
            connect(InetSocketAddress(loopback, port), 2000)
            soTimeout = 5000
            tcpNoDelay = true
        }
        val reader = StreamReader(BufferedInputStream(socket.getInputStream()), StreamSide.PHONE)
        private val out = socket.getOutputStream()
        val received = LinkedBlockingQueue<StreamMessage>()
        /** Every message read, in order. */
        val all = CopyOnWriteArrayList<StreamMessage>()
        private val start = System.nanoTime()
        /** It sent its END: it answers no more pings, and its side is shut. */
        @Volatile private var ended = false

        init {
            toClose += this
        }

        fun send(bytes: ByteArray) = synchronized(out) {
            out.write(bytes)
            out.flush()
        }

        fun send(m: StreamMessage) = send(StreamProtocol.encode(m))

        fun json(type: Int, o: JSONObject) = send(StreamProtocol.json(type, o.toString()))

        /** The host's HELLO, then the phone's, taken as the host takes it. */
        fun hello(streamId: String): StreamHello {
            json(
                StreamProtocol.HOST_HELLO,
                JSONObject().put("schema", StreamProtocol.SCHEMA).put("role", "host").put("stream_id", streamId)
                    .put("app", "test-host").put("accepts", JSONArray((1..11).toList())).put("engine", JSONObject.NULL)
                    .put("clock", JSONObject().put("boot", 7)),
            )
            val m = reader.next() as StreamMessage.Json
            assertEquals(StreamProtocol.HELLO, m.type)
            return StreamProtocol.checkHello(m.text, StreamSide.PHONE, streamId)
        }

        /** From now on a thread reads: pings answered, the rest kept. */
        fun startReading(): Host {
            Thread {
                try {
                    while (true) {
                        val m = reader.next() ?: break
                        val t2 = (System.nanoTime() - start) / 1000
                        if (m is StreamMessage.ClockPing) pong(StreamMessage.ClockPong(m.seq, m.t1Ns, t2, (System.nanoTime() - start) / 1000, 7))
                        all += m
                        received.put(m)
                    }
                } catch (_: IOException) {
                }
            }.apply { isDaemon = true }.start()
            return this
        }

        fun <T : StreamMessage> next(type: Int, timeoutMs: Long = 5000): T {
            val until = System.nanoTime() + timeoutMs * 1_000_000L
            while (true) {
                val left = (until - System.nanoTime()) / 1_000_000L
                val m = received.poll(maxOf(left, 0L), TimeUnit.MILLISECONDS) ?: throw AssertionError("no ${StreamProtocol.name(type)} came")
                @Suppress("UNCHECKED_CAST")
                if (m.type == type) return m as T
            }
        }

        /** A pong, while the host has not ended. */
        private fun pong(m: StreamMessage) = synchronized(out) {
            if (!ended) {
                out.write(StreamProtocol.encode(m))
                out.flush()
            }
        }

        /** The host is done: its END last, and its side shut down; it reads on to the phone's end. */
        fun end(reason: String) = synchronized(out) {
            ended = true
            json(StreamProtocol.HOST_END, JSONObject().put("reason", reason))
            socket.shutdownOutput()
        }

        override fun close() = socket.close()
    }

    // ── what the host detects ───────────────────────────────────────────────

    @Test
    fun aNodeThatStreamsSaysSoAndOneThatCannotSaysWhy() {
        val caps = call("GET", "/capabilities").json
        val stream = caps.getJSONObject("stream")
        assertEquals(1, stream.getInt("version"))
        assertEquals("easyscanner.stream.v1", stream.getString("schema"))
        assertEquals(listOf("POST /stream/open", "POST /stream/close"), stream.getJSONArray("routes").let { a -> (0 until a.length()).map { a.getString(it) } })
        assertEquals(streamPort, stream.getInt("port"))
        assertEquals("sensor", stream.getString("video_timebase"))
        assertTrue(stream.getBoolean("clock"))
        assertEquals("[1,2]", stream.getJSONObject("imu").getJSONArray("kinds").toString())
        assertEquals(500, stream.getJSONObject("imu").getInt("max_hz"))
        assertTrue(caps.isNull("stream_refusal"))
        assertTrue(call("GET", "/status").json.isNull("stream"))
        assertEquals(405, call("GET", "/stream/open").code)
        assertEquals(405, call("GET", "/stream/close").code)

        // a camera with no stream side: stream null and why, and the open is 404
        val plain = node(FakeStreamCamera(null, imu))
        base = serve(plain)
        val none = call("GET", "/capabilities").json
        assertTrue(none.isNull("stream"))
        assertEquals("no encoder on this phone takes a video of the sensor's aspect", none.getString("stream_refusal"))
        val refused = call("POST", "/stream/open", "{}")
        assertEquals(404, refused.code)
        assertTrue(refused.error, refused.error.contains("no encoder"))
    }

    // ── open and close ──────────────────────────────────────────────────────

    @Test
    fun aStreamOpensListeningClosesTheRoutesThatWouldChangeItAndClosesAgainAsItIs() {
        val o = open()
        val id = o.getString("stream_id")
        assertTrue(id, StreamProtocol.validStreamId(id))
        assertEquals(streamPort, o.getInt("port"))
        assertEquals("listening", o.getString("state"))
        assertEquals("fake.hevc.encoder", o.getJSONObject("video").getString("encoder"))
        assertTrue(o.getJSONObject("video").getBoolean("prepend_header_requested"))
        assertFalse(o.getJSONObject("video").getBoolean("low_latency"))
        val clocks = o.getJSONObject("clocks")
        assertEquals("realtime", clocks.getString("timestamp_source"))
        assertEquals("sensor", clocks.getString("video_timebase"))
        assertEquals(1_234_567_890_123L, clocks.getLong("boot_minus_mono_ns"))
        val cam = o.getJSONObject("camera")
        // the host cuts the chunks
        assertTrue(cam.has("chunk_s") && cam.isNull("chunk_s"))
        assertEquals("sensor_timestamp_us", cam.getString("video_pts"))
        assertEquals("[1920,1440]", cam.getJSONArray("video_size").toString())
        assertEquals(1, cam.getInt("key_frame_interval_s"))
        // the app's calibration holds at the film's focus
        assertEquals(1001.2, cam.getJSONObject("intrinsics").getDouble("fx"), 1e-9)
        val imuHeader = o.getJSONObject("imu")
        assertEquals("easyscanner.imu.v1", imuHeader.getString("schema"))
        assertEquals(200, imuHeader.getInt("requested_hz"))
        assertEquals("boottime", imuHeader.getString("clock"))
        assertFalse(imuHeader.has("chunk"))
        assertFalse(imuHeader.has("dropped"))

        // the defaults of the open
        assertEquals(StreamFilm(imuHz = 200), video.opened)
        assertEquals(200, imu.hz)
        assertTrue(imu.listening)
        // nothing feeds the encoder before a host is in
        assertTrue(video.feeds.isEmpty())

        val status = call("GET", "/status").json.getJSONObject("stream")
        assertEquals(id, status.getString("stream_id"))
        assertFalse(status.getBoolean("connected"))

        // while it is open the profile, the stills and recordings wait for its close
        for ((path, body) in listOf("/lock" to "{}", "/profile" to "{\"torch\":true}", "/unlock" to "{}", "/shots" to "{\"id\":\"s1\"}", "/record/open" to "{\"rec_id\":\"r1\",\"chunk_s\":5,\"fps\":30,\"bitrate\":20000000}")) {
            val r = call("POST", path, body)
            assertEquals(path, 409, r.code)
            assertTrue(r.error, r.error.contains("a stream is open"))
        }
        assertEquals(0, camera.locks.get())
        val again = call("POST", "/stream/open", "{}")
        assertEquals(409, again.code)
        assertTrue(again.error, again.error.contains(id))
        assertEquals(409, call("POST", "/stream/close", "{\"stream_id\":\"aaaaaaaaaaaa\"}").code)
        assertEquals(400, call("POST", "/stream/close", "{\"stream_id\":12}").code)

        val closed = call("POST", "/stream/close", "{}")
        assertEquals(closed.text, 200, closed.code)
        val c = closed.json
        assertEquals(id, c.getString("stream_id"))
        assertEquals("closed", c.getString("state"))
        for (k in listOf("frames_encoded", "frames_sent", "frames_dropped", "key_frames_asked", "queue_ms", "bytes_sent", "stills_sent", "results", "imu_dropped", "prepend_header_seen", "boot_minus_mono_ns", "encoder_failure", "device")) {
            assertTrue(k, c.has(k))
        }
        assertEquals(0L, c.getLong("frames_sent"))
        assertEquals(1, video.closes.get())
        assertFalse(imu.listening)
        assertTrue(call("GET", "/status").json.isNull("stream"))
        // idempotent: the close again, with or without its id
        assertEquals(c.toString(), call("POST", "/stream/close", "{}").json.toString())
        assertEquals(c.toString(), call("POST", "/stream/close", "{\"stream_id\":\"$id\"}").json.toString())
        // the port listens no more (asked of the sockets: a connection to the freed port may
        // reach another listener on Linux), and the camera is the stills' again
        assertTrue("still listening", listened.isNotEmpty() && listened.all { it.isClosed })
        assertEquals(200, call("POST", "/lock", "{}").code)
        assertEquals(1, video.closes.get())
    }

    @Test
    fun withNoStreamOpenTheCloseSaysSo() {
        val r = call("POST", "/stream/close", "")
        assertEquals(200, r.code)
        assertTrue(r.json.isNull("stream_id"))
        assertEquals("closed", r.json.getString("state"))
    }

    @Test
    fun aStreamIsRefusedWhatItCannotBeOpenedWithAndKeepsNothing() {
        for (bad in listOf(
            "[1]", """{"fps":0}""", """{"fps":121}""", """{"fps":29.5}""", """{"fps":"30"}""", """{"bitrate":5}""", """{"bitrate":2e9}""",
            """{"bitrate_mode":"cbr"}""", """{"max_long_side":100}""", """{"max_long_side":5000}""", """{"key_frame_s":0}""", """{"key_frame_s":61}""",
            """{"imu_hz":-1}""", """{"imu_hz":1001}""", """{"low_latency":"yes"}""", """{"results":1}""", """{"calibration":"no"}""",
            """{"exposure_ns":-5}""", """{"exposure_ns":40000000}""", """{"iso":0}""",
            """{"codec":"vp9"}""", """{"codec":1}""", """{"encoder_keys":[1]}""", """{"encoder_keys":{"latency":1.5}}""", """{"encoder_keys":{"latency":"1"}}""",
            """{"clock":5}""", """{"clock":"http://example.com/clock"}""", """{"clock":"https://192.168.0.5/clock"}""",
        )) {
            val r = call("POST", "/stream/open", bad)
            assertEquals(bad, 400, r.code)
        }
        // nulls are the defaults
        open("""{"fps":null,"bitrate":null,"exposure_ns":null,"iso":null,"imu_hz":null}""")
        // the camera gives the bit rate, by the size it streams at
        assertNull(video.opened!!.bitrate)
        call("POST", "/stream/close", "{}")
        open("""{"bitrate":5000000}""")
        assertEquals(5_000_000, video.opened!!.bitrate)
        call("POST", "/stream/close", "{}")

        fun refused(status: Int, contains: String, body: String = "{}") {
            val r = call("POST", "/stream/open", body)
            assertEquals(r.text, status, r.code)
            assertTrue(r.error, r.error.contains(contains))
            assertTrue(call("GET", "/status").json.isNull("stream"))
        }
        camera.mode = "metering"
        refused(409, "no locked profile")
        camera.mode = "locked"
        // a camera that holds only what it metered: it films with that, and takes nothing else
        camera.profile = camera.profile.copy(exposureMode = "auto_locked", wbMode = "auto_locked")
        refused(409, "takes no exposure_ns", """{"exposure_ns":20000000}""")
        refused(409, "takes no exposure_ns", """{"iso":400}""")
        open("{}")
        call("POST", "/stream/close", "{}")
        camera.profile = camera.profile.copy(exposureMode = "manual", wbMode = "manual", exposureNs = 50_000_000)
        refused(409, "does not fit a frame")
        // its own exposure fits: open
        open("""{"exposure_ns":20000000,"iso":400}""")
        assertEquals(20_000_000L, video.opened!!.exposureNs)
        assertEquals(400, video.opened!!.iso)
        call("POST", "/stream/close", "{}")
        // the codec and the experiments' encoder keys go to the camera as given
        open("""{"exposure_ns":20000000,"codec":"avc","encoder_keys":{"latency":1,"operating-rate":null}}""")
        assertEquals("avc", video.opened!!.codec)
        assertEquals(mapOf("latency" to 1, "operating-rate" to null), video.opened!!.encoderKeys)
        call("POST", "/stream/close", "{}")
        camera.profile = camera.profile.copy(exposureNs = 10_000_000)
        camera.state = "opening"
        refused(503, "camera is opening")
        camera.state = "ready"
        video.openFails = "the camera refused a video next to the stills"
        refused(503, "refused a video")
        video.openFails = null
        appScan = true
        refused(409, "a scan of the app's own")
        appScan = false
        // a recording is open: no stream beside it
        val rec = call("POST", "/record/open", """{"rec_id":"r1","chunk_s":5,"fps":30,"bitrate":20000000}""")
        assertEquals(rec.text, 200, rec.code)
        refused(409, "recording r1 is open")
        call("POST", "/record/close", "{}")
        // the port is taken
        val squatter = ServerSocket(streamPort, 1, loopback)
        refused(503, "stream port")
        squatter.close()
        // a phone without the sensors: no IMU unless asked, and then refused
        val noImu = FakeStreamVideo()
        base = serve(node(FakeStreamCamera(noImu, null), port = freePort()))
        refused(409, "no gyroscope or accelerometer", """{"imu_hz":100}""")
        val o = open()
        assertTrue(o.isNull("imu"))
        assertEquals(0, noImu.opened!!.imuHz)
        // a refused open left nothing open: only the five that went through were closed
        assertEquals(5, video.closes.get())
    }

    // ── a host on the stream ────────────────────────────────────────────────

    @Test
    fun theHelloHasTheEncodersColourOnceItHasOne() {
        val o = open("{}")
        val id = o.getString("stream_id")
        // the encoder is fed only after a host connects: the first HELLO has no format to take it from
        assertFalse(o.getJSONObject("camera").has("video_color"))
        assertFalse(Host(o.getInt("port")).hello(id).obj().getJSONObject("camera").has("video_color"))
        video.color = CaptureFiles.videoColor(2, 1)
        // the first host went silent: a new one takes its place after the takeover wait
        Thread.sleep(timing.takeoverMs + 100)
        val c = Host(o.getInt("port")).hello(id).obj().getJSONObject("camera").getJSONObject("video_color")
        assertEquals("limited", c.getString("range"))
        assertEquals("bt709", c.getString("standard"))
    }

    @Test
    fun aHostGetsTheFramesWithTheirRecordsTheImuTheClockAndItsStillsAndEndsTheStream() {
        val o = open("""{"imu_hz":400,"calibration":true,"fps":30}""")
        val id = o.getString("stream_id")
        val host = Host(o.getInt("port"))
        val hello = host.hello(id)
        val h = hello.obj()
        // what the phone reads: results drawn, calibrations kept, as the open asked
        assertEquals((64..77).toSet(), hello.accepts)
        assertEquals("0.7.0", h.getString("app_version"))
        val device = h.getJSONObject("device")
        assertEquals("android", device.getString("platform"))
        assertEquals("TestMaker", device.getString("manufacturer"))
        assertEquals("Phone-1", device.getString("model"))
        assertEquals(34, device.getInt("sdk"))
        assertEquals(3, device.getInt("phone_number"))
        assertEquals(o.getJSONObject("video").toString(), h.getJSONObject("video").toString())
        assertEquals(o.getJSONObject("clocks").toString(), h.getJSONObject("clocks").toString())
        assertTrue(h.getJSONObject("camera").isNull("chunk_s"))
        assertEquals(400, h.getJSONObject("imu").getInt("requested_hz"))
        assertEquals(3125.0, h.getJSONObject("engine_camera").getJSONObject("guess").getDouble("fx"), 0.0)
        assertEquals(1001.2, h.getJSONObject("calibration").getJSONObject("live_intrinsics.json").getDouble("fx"), 0.0)
        host.startReading()
        until("the camera feeds the encoder") { video.feeding }
        assertTrue("a connection begins with a key frame asked", video.keyFrames.get() >= 1)
        assertTrue(call("GET", "/status").json.getJSONObject("stream").getBoolean("connected"))

        val made = (0 until 6).map { i -> video.frame(outputFirst = i % 2 == 1) }
        assertEquals(FakeStreamVideo.CONFIG.size, host.next<StreamMessage.CodecConfig>(StreamProtocol.CODEC_CONFIG).data.size)
        val frames = (0 until 6).map { host.next<StreamMessage.Frame>(StreamProtocol.FRAME) }
        assertTrue(frames[0].key)
        assertEquals(made, frames.map { StreamProtocol.frameTime(it.record) })
        assertEquals(made.map { it / 1000 }, frames.map { it.ptsUs })
        // the record is the frame's sidecar record, paired whichever came first
        assertEquals((1000L until 1006L).toList(), frames.map { JSONObject(it.record).getLong("frame_number") })
        val sidecar = FilmFiles.frameJson(FilmFrame(made[0], 1000, 4_000_000, 200, 16_500_000, 33_333_333, 3.0f, null, 5.4f, "stationary"))
        assertTrue(frames[0].record, frames[0].record.startsWith(sidecar.dropLast(1) + ",\"result_ns\":"))
        // then the phone's times on the camera clock: paired as the later of the two came, stamped as it went
        for ((i, f) in frames.withIndex()) {
            val r = JSONObject(f.record)
            val queued = r.getLong("queued_ns")
            assertEquals(f.record, maxOf(r.getLong("result_ns"), r.getLong("encoded_ns")), queued)
            assertTrue(f.record, r.getLong("sent_ns") >= queued)
            assertTrue(f.record, r.getLong("result_ns") >= made[i])
        }
        var samples = 0
        while (samples < 12) samples += host.next<StreamMessage.Imu>(StreamProtocol.IMU).count
        assertEquals(12, samples)
        val done = host.next<StreamMessage.ClockDone>(StreamProtocol.CLOCK_DONE)
        assertTrue(done.t4Ns >= done.t1Ns)

        // a still: taken with the next frame, sent after that frame's FRAME even when its JPEG came first
        video.jpegFirst = true
        host.json(StreamProtocol.STILL_REQUEST, JSONObject().put("id", "p0007").put("meta", JSONObject().put("view", 3)))
        until("the still is asked of the camera") { video.stillsAsked > 0 }
        val stillTs = video.frame()
        val still = host.next<StreamMessage.Still>(StreamProtocol.STILL)
        val frameAt = host.all.indexOfFirst { it is StreamMessage.Frame && StreamProtocol.frameTime(it.record) == stillTs }
        val stillAt = host.all.indexOf(still)
        assertTrue("its FRAME first: $frameAt, then the STILL: $stillAt", frameAt in 0 until stillAt)
        val s = JSONObject(still.json)
        assertEquals("p0007", s.getString("id"))
        assertEquals(stillTs, s.getLong("ts_ns"))
        assertEquals(4080, s.getInt("w"))
        assertEquals(3060, s.getInt("h"))
        assertEquals(FakeStreamVideo.JPEG.size, s.getInt("bytes"))
        assertEquals(MessageDigest.getInstance("SHA-256").digest(FakeStreamVideo.JPEG).joinToString("") { "%02x".format(it) }, s.getString("sha256"))
        assertEquals(4_000_000L, s.getLong("exposure_ns"))
        assertEquals("timestamp", s.getString("paired"))
        assertTrue(s.getBoolean("same_request"))
        assertTrue(s.isNull("error"))
        assertFalse("the meta is the host's", s.has("meta"))
        assertEquals(1001.2, s.getJSONObject("intrinsics").getDouble("fx"), 0.0)
        assertArrayEquals(FakeStreamVideo.JPEG, still.jpeg)
        // one the camera cannot take is answered with why, without a JPEG
        video.stillFails = "capture failed (reason 0)"
        host.json(StreamProtocol.STILL_REQUEST, JSONObject().put("id", "p0008"))
        val failed = host.next<StreamMessage.Still>(StreamProtocol.STILL)
        val f = JSONObject(failed.json)
        assertEquals("p0008", f.getString("id"))
        assertEquals("capture failed (reason 0)", f.getString("error"))
        assertTrue(f.isNull("ts_ns"))
        assertEquals(0, failed.jpeg.size)

        // the host's results: counted, on the screen, and how old they were when the overlay drew them
        host.send(StreamMessage.Result(made[5], 2, floatArrayOf(1f, 2f)))
        host.send(StreamMessage.Cloud(made[5], floatArrayOf(1f, 2f, 3f), byteArrayOf(1)))
        val screen = node.streamScreen
        // the room to lie over the picture is kept whether it is shown or not; STATUS says when it is
        assertTrue(host.next<StreamMessage.Json>(StreamProtocol.STATUS).obj().isNull("layer"))
        host.send(StreamMessage.Room(9, .27f, .02f, listOf(StreamMessage.Piece(4, FloatArray(3), ByteArray(80)))))
        host.send(
            StreamMessage.Pose(
                made[5], StreamMessage.Pose.KNOWN, 9, 0, floatArrayOf(1f, 0f, 0f, 0f), FloatArray(3), FloatArray(3), FloatArray(3), 3f,
                1440, 1080, floatArrayOf(1100f, 1100f, 719.5f, 539.5f), FloatArray(5), FloatArray(4), 0f,
            ),
        )
        until("the room and the pose are there") { screen.layer.pieces.number == 9L && screen.layer.ahead.latest?.pose?.tsNs == made[5] }
        screen.layer.show(RoomLook.MISSING, 90) { 0L }
        assertEquals("what came before it was shown is not lost", made[5], screen.layer.ahead.latest!!.pose.tsNs)
        val shown = screen.layer.ahead.at(made[5] + 100_000_000, screen.layer.pieces.number)
        screen.layer.drawn(System.nanoTime(), 12.0, shown, 10, 90.0, 30.0)
        var layer: JSONObject?
        do {
            layer = host.next<StreamMessage.Json>(StreamProtocol.STATUS).obj().optJSONObject("layer")
        } while (layer == null)
        assertEquals(listOf("missing", "room", 10, 1), listOf(layer.getString("look"), layer.getString("shown"), layer.getInt("dots"), layer.getInt("pieces")))
        screen.layer.hide()
        until("the result and the cloud are on the screen") { screen.resultCount == 1L && screen.cloudCount == 1L }
        assertEquals(made[5], screen.results.latest()!!.timestampNs)
        assertTrue(screen.connected)
        screen.drawn(screen.results.latest()!!)
        var status: JSONObject
        do {
            status = host.next<StreamMessage.Json>(StreamProtocol.STATUS).obj()
        } while (status.getInt("results") == 0 || status.isNull("result_latency_ms"))
        assertTrue(status.getDouble("result_latency_ms") >= 0.0)
        assertTrue(status.getBoolean("prepend_header_seen"))
        assertEquals(1_234_567_890_123L, status.getLong("boot_minus_mono_ns"))
        assertEquals(0L, status.getLong("imu_dropped"))
        assertTrue(status.isNull("encoder_failure"))
        assertEquals(81, status.getJSONObject("device").getInt("battery_pct"))
        assertFalse(status.getJSONObject("device").has("storage_free_bytes"))
        assertEquals(7L, status.getLong("frames_sent"))

        // the host cannot decode: a key frame is asked of the encoder
        val asked = video.keyFrames.get()
        host.send(StreamMessage.KeyFrame)
        until("KEY_FRAME reaches the encoder") { video.keyFrames.get() == asked + 1 }

        // the calibrations its engine saved, under the three names only; one without content is neither saved nor deleted, one too long is not kept
        host.json(StreamProtocol.CALIBRATION, JSONObject().put("name", "imu_calib.json"))
        host.json(StreamProtocol.CALIBRATION, JSONObject().put("name", "imu_calib.json").put("content", JSONObject().put("pad", "x".repeat(StreamProtocol.MAX_CALIBRATION_LENGTH))))
        host.json(StreamProtocol.CALIBRATION, JSONObject().put("name", "live_intrinsics.json").put("content", JSONObject().put("fx", 999.5)))
        host.json(StreamProtocol.CALIBRATION, JSONObject().put("name", "laser_plane.json").put("content", JSONObject.NULL))
        host.json(StreamProtocol.CALIBRATION, JSONObject().put("name", "../evil.json").put("content", JSONObject()))
        until("the calibrations are kept") { video.kept.size == 2 }
        assertEquals(999.5, JSONObject(video.kept.getValue("live_intrinsics.json")).getDouble("fx"), 0.0)
        assertEquals("null", video.kept.getValue("laser_plane.json"))
        assertFalse(video.kept.containsKey("imu_calib.json"))

        // the host is done: the phone closes the stream as /stream/close would, its END last
        host.end("done")
        assertEquals("host", host.next<StreamMessage.Json>(StreamProtocol.END).obj().getString("reason"))
        until("the stream is closed") { call("GET", "/status").json.isNull("stream") }
        assertEquals(1, video.closes.get())
        assertFalse(video.feeding)
        assertFalse(imu.listening)
        val c = call("POST", "/stream/close", "{}").json
        assertEquals(id, c.getString("stream_id"))
        assertEquals("closed", c.getString("state"))
        assertEquals("the host ended the stream: done", c.getString("reason"))
        assertEquals(7L, c.getLong("frames_sent"))
        assertEquals(2L, c.getLong("stills_sent"))
    }

    @Test
    fun aHostThatTakesASilentConnectionsPlaceIsFedTheFrames() {
        val o = open()
        val id = o.getString("stream_id")
        val port = o.getInt("port")
        // a host says HELLO and then nothing: its connection goes silent, as one a Wi-Fi drop left
        var silent = Host(port).also { it.hello(id) }
        until("the camera feeds the encoder") { video.feeding }
        repeat(3) { attempt ->
            Thread.sleep(timing.takeoverMs + 100)
            val next = Host(port)
            next.hello(id)
            // the silent one is dropped; its loss comes after the new one began, and must not stop the feed
            silent.socket.soTimeout = 3000
            try {
                while (silent.reader.next() != null) Unit
            } catch (_: IOException) {
            }
            Thread.sleep(100)
            assertTrue("the camera feeds the encoder after takeover ${attempt + 1}", video.feeding)
            assertTrue(call("GET", "/status").json.getJSONObject("stream").getBoolean("connected"))
            assertTrue(node.streamScreen.connected)
            video.frame(key = true)
            // read without answering a ping: the new host goes silent in its turn
            var m: StreamMessage?
            do {
                m = next.reader.next()
            } while (m != null && m !is StreamMessage.Frame)
            assertTrue((m as StreamMessage.Frame).key)
            silent = next
        }
    }

    @Test
    fun aShortWifiDropLeavesTheStreamOpenAndAnotherAddressEndsIt() {
        val o = open()
        val id = o.getString("stream_id")
        val host = Host(o.getInt("port")).also { it.hello(id) }.startReading()
        until("connected") { call("GET", "/status").json.optJSONObject("stream")?.optBoolean("connected") == true }
        // the Wi-Fi comes back with the address the stream listens on: the stream goes on
        node.addressChanged("127.0.0.1")
        assertEquals(id, call("GET", "/status").json.getJSONObject("stream").getString("stream_id"))
        // another address: the stream ends, and the PC opens one there
        node.addressChanged("10.1.2.3")
        assertEquals(HostedStreamer.ADDRESS_CHANGED, host.next<StreamMessage.Json>(StreamProtocol.END).obj().getString("reason"))
        assertTrue(call("GET", "/status").json.isNull("stream"))
        assertEquals(HostedStreamer.ADDRESS_CHANGED, call("POST", "/stream/close", "{}").json.getString("reason"))
    }

    @Test
    fun aRecordingAndAStreamOpenedTogetherDoNotBothTakeTheEncoder() {
        // a recording whose camera takes its time to set the encoder up
        val entered = java.util.concurrent.CountDownLatch(1)
        val release = java.util.concurrent.CountDownLatch(1)
        val slow = object : HostedVideo by IdleVideo() {
            override fun open(film: HostedFilm, dir: java.io.File, closed: (java.io.File) -> Unit): FilmSpec {
                entered.countDown()
                release.await(5, TimeUnit.SECONDS)
                return IdleVideo().open(film, dir, closed)
            }
        }
        node.close()
        node = node(FakeStreamCamera(video, imu, recording = slow))
        base = serve(node)
        val recording = java.util.concurrent.Executors.newSingleThreadExecutor().submit<Reply> {
            call("POST", "/record/open", """{"rec_id":"r1","chunk_s":5,"fps":30,"bitrate":20000000}""")
        }
        assertTrue(entered.await(5, TimeUnit.SECONDS))
        // the stream is asked for while the recording is taking the encoder
        val streaming = java.util.concurrent.Executors.newSingleThreadExecutor().submit<Reply> { call("POST", "/stream/open", "{}") }
        Thread.sleep(200)
        release.countDown()
        val rec = recording.get(10, TimeUnit.SECONDS)
        val stream = streaming.get(10, TimeUnit.SECONDS)
        assertEquals(rec.text, 200, rec.code)
        assertEquals(stream.text, 409, stream.code)
        assertTrue(stream.error, stream.error.contains("recording r1 is open"))
        assertNull(video.opened)
        call("POST", "/record/close", "{}")
    }

    @Test
    fun aStreamExchangesTimesWithTheClockItWasGivenAndSendsThemInItsStatus() {
        // a strobe's clock: 7 s ahead, answering 200 us after it is asked
        val asked = AtomicInteger()
        val clock = HostedHttpServer(loopback, 0) {
            asked.incrementAndGet()
            val t = System.nanoTime() / 1000 + 7_000_000
            HostedResponse.json(200, JSONObject().put("t2_us", t).put("t3_us", t + 200).put("boot", 99).toString())
        }
        val url = "http://127.0.0.1:${clock.port}/clock"
        val o = open("""{"clock":"$url"}""")
        // the open asked it before it answered; the stream's own exchanges may have begun by now
        assertTrue(asked.get() >= 1)
        val host = Host(o.getInt("port"))
        host.hello(o.getString("stream_id"))
        host.startReading()
        val seen = ArrayList<JSONObject>()
        until("exchanges in the STATUS") {
            val c = host.next<StreamMessage.Json>(StreamProtocol.STATUS).obj().getJSONObject("clock")
            assertTrue(c.toString(), c.isNull("last_error"))
            val xs = c.getJSONArray("exchanges")
            for (i in 0 until xs.length()) seen += xs.getJSONObject(i)
            seen.size >= 10
        }
        // each once, in the order made, on the camera's clock and the strobe's
        assertEquals(seen.map { it.getLong("t1_ns") }.distinct().sorted(), seen.map { it.getLong("t1_ns") })
        for (x in seen) {
            assertEquals(99, x.getInt("boot"))
            assertEquals(200, x.getLong("t3_us") - x.getLong("t2_us"))
            assertTrue(x.getLong("t4_ns") > x.getLong("t1_ns"))
        }
        // the strobe goes: the stream does not, and its STATUS says why there are no more
        clock.close()
        until("the failure in the STATUS") {
            val c = host.next<StreamMessage.Json>(StreamProtocol.STATUS).obj().getJSONObject("clock")
            c.getLong("failed") > 0 && c.getString("last_error").contains(url)
        }
        assertEquals(200, call("POST", "/stream/close", "{}").code)
        val after = asked.get()
        Thread.sleep(300)
        assertEquals(after, asked.get())
        // one that does not answer opens nothing
        val r = call("POST", "/stream/open", """{"clock":"$url"}""")
        assertEquals(r.text, 502, r.code)
        assertTrue(call("GET", "/status").json.isNull("stream"))
        // and a stream without one says nothing of it
        val plain = open()
        val other = Host(plain.getInt("port"))
        other.hello(plain.getString("stream_id"))
        other.startReading()
        assertFalse(other.next<StreamMessage.Json>(StreamProtocol.STATUS).obj().has("clock"))
        call("POST", "/stream/close", "{}")
    }

    @Test
    fun withoutResultsThePhoneAcceptsNoResultNoCloudAndNoCalibration() {
        val o = open("""{"results":false}""")
        val hello = Host(o.getInt("port")).hello(o.getString("stream_id"))
        assertFalse(StreamProtocol.RESULT in hello.accepts)
        assertFalse(StreamProtocol.CLOUD in hello.accepts)
        assertFalse(StreamProtocol.POSE in hello.accepts || StreamProtocol.ROOM in hello.accepts)
        assertFalse(StreamProtocol.CALIBRATION in hello.accepts)
        assertTrue(StreamProtocol.STILL_REQUEST in hello.accepts)
        call("POST", "/stream/close", "{}")
    }

    @Test
    fun onTheMonotonicTimebaseTheFramesArePairedByTheOffsetAndSaySo() {
        val mono = FakeStreamVideo(videoTimebase = HostedStreamer.MONOTONIC)
        base = serve(node(FakeStreamCamera(mono, null), port = freePort()))
        val o = open()
        assertEquals("monotonic", o.getJSONObject("clocks").getString("video_timebase"))
        assertEquals("monotonic_us", o.getJSONObject("camera").getString("video_pts"))
        val host = Host(o.getInt("port"))
        host.hello(o.getString("stream_id"))
        host.startReading()
        until("the camera feeds the encoder") { mono.feeding }
        val ts = mono.frame()
        val frame = host.next<StreamMessage.Frame>(StreamProtocol.FRAME)
        assertEquals((ts - 1_234_567_890_123L) / 1000, frame.ptsUs)
        // the result's own time, paired across the two clocks
        assertEquals(ts, StreamProtocol.frameTime(frame.record))
        assertEquals(1000L, JSONObject(frame.record).getLong("frame_number"))
        call("POST", "/stream/close", "{}")
    }

    // ── the drop rule ───────────────────────────────────────────────────────

    @Test
    fun aHostThatFallsBehindHasFramesDroppedAndTheEncoderIsAskedForOneKeyFramePerDrop() {
        // a host that stays quiet longer than the test
        base = serve(node(camera, timing.copy(silentMs = 30_000), port = freePort()))
        val o = open("""{"imu_hz":0}""")
        // a host that takes the HELLO and then reads nothing: the phone's socket fills, then its queue
        val host = Host(o.getInt("port"), receiveBuffer = 8192)
        host.hello(o.getString("stream_id"))
        until("the connection asks for a key frame") { video.keyFrames.get() == 1 && video.feeding }
        // frames of 1 MiB, 33 ms apart on the camera clock
        val t0 = video.clock()
        var i = 0
        fun next(key: Boolean) = video.frame(key = key, bytes = 1 shl 20, at = t0 + 33_333_333L * i++)
        next(true)
        // more than 150 ms of video waits: dropped, and the encoder asked once, however many frames follow
        repeat(40) { next(false) }
        until("a drop asks for a key frame") { video.keyFrames.get() == 2 }
        Thread.sleep(50)
        assertEquals("once per drop", 2, video.keyFrames.get())
        // the key frame comes: video is queued again until the next drop
        next(true)
        repeat(12) { next(false) }
        until("the next drop asks again") { video.keyFrames.get() == 3 }
        val c = call("POST", "/stream/close", "{}").json
        assertTrue(c.toString(), c.getLong("frames_dropped") > 0)
        assertEquals(3L, c.getLong("key_frames_asked"))
        assertEquals(54L, c.getLong("frames_encoded"))
    }

    // ── no host ─────────────────────────────────────────────────────────────

    @Test
    fun aStreamNoHostConnectsToIsClosedAfterAWhileWithoutEnd() {
        base = serve(node(camera, timing.copy(giveUpMs = 400), port = freePort()))
        val o = open()
        until("the stream is given up") { call("GET", "/status").json.isNull("stream") }
        assertEquals(1, video.closes.get())
        val c = call("POST", "/stream/close", "{}").json
        assertEquals(o.getString("stream_id"), c.getString("stream_id"))
        assertEquals("no host for 0.4 s", c.getString("reason"))
        assertNotNull(c.opt("frames_sent"))
        assertNull(call("GET", "/status").json.optJSONObject("stream"))
    }
}
