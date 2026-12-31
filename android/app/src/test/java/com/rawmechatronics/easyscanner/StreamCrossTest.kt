package com.rawmechatronics.easyscanner

import org.json.JSONObject
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File
import java.net.InetAddress
import java.net.ServerSocket
import java.nio.ByteBuffer
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit

/**
 * The two implementations talk: the Rust crate's echo host
 * (`core/stream/src/echo.rs`, the example `stream-echo`, which `cargo test -p
 * easyscanner-stream` builds into `core/target/debug/examples/`) against
 * this side's [StreamClient] (phone-led) and [HostedStream] (hosted). The
 * echo host answers each `FRAME` with a `RESULT` of `[n, access unit
 * bytes]`, a `POSE` and a piece of a `ROOM`, and every third with a `CLOUD`, asks for one still, and prints
 * what it got as JSON. Skipped when the program is not built; the system
 * property `easyscanner.streamEcho` may name it.
 */
class StreamCrossTest {
    private val id = "c0ffee0a11ce"
    private val processes = CopyOnWriteArrayList<Process>()

    @After
    fun tearDown() {
        for (p in processes) p.destroyForcibly()
    }

    private fun echo(): File? {
        System.getProperty("easyscanner.streamEcho")?.let { return File(it).takeIf { f -> f.isFile } }
        val exe = if (System.getProperty("os.name").lowercase().contains("win")) "stream-echo.exe" else "stream-echo"
        // the tests run in app/
        return listOf("../core/target/debug/examples/$exe", "android/core/target/debug/examples/$exe").map { File(it) }.firstOrNull { it.isFile }
    }

    /** The echo host, its output read line by line. */
    private inner class Echo(vararg args: String) {
        val process: Process
        private val lines = LinkedBlockingQueue<String>()

        init {
            val bin = echo()
            assumeTrue("stream-echo is not built: cargo test -p easyscanner-stream in android/core", bin != null)
            process = ProcessBuilder(listOf(bin!!.path) + args).redirectErrorStream(true).start()
            processes += process
            Thread {
                process.inputStream.bufferedReader().forEachLine { lines.put(it) }
            }.apply { isDaemon = true }.start()
        }

        /** The rest of the first line that begins with [prefix]. */
        fun line(prefix: String, timeoutS: Long = 10): String {
            val until = System.nanoTime() + timeoutS * 1_000_000_000L
            while (true) {
                val left = (until - System.nanoTime()) / 1_000_000L
                val l = lines.poll(maxOf(left, 0L), TimeUnit.MILLISECONDS) ?: throw AssertionError("stream-echo said no \"$prefix\"")
                if (l.startsWith("error ")) throw AssertionError("stream-echo: $l")
                if (l.startsWith(prefix)) return l.removePrefix(prefix)
            }
        }
    }

    private class Phone : StreamListener {
        val connected = CountDownLatch(1)
        val results = LinkedBlockingQueue<StreamMessage.Result>()
        val clouds = LinkedBlockingQueue<StreamMessage.Cloud>()
        val poses = LinkedBlockingQueue<StreamMessage.Pose>()
        val rooms = LinkedBlockingQueue<StreamMessage.Room>()
        val pictures = LinkedBlockingQueue<StreamMessage.Picture>()
        val stills = LinkedBlockingQueue<String>()
        val closed = CountDownLatch(1)
        @Volatile var closedWhy: String? = null
        @Volatile lateinit var session: StreamSession

        override fun connected(host: StreamHello) = connected.countDown()

        override fun message(m: StreamMessage) {
            when {
                m is StreamMessage.Result -> results.put(m)
                m is StreamMessage.Cloud -> clouds.put(m)
                m is StreamMessage.Pose -> poses.put(m)
                m is StreamMessage.Room -> rooms.put(m)
                m is StreamMessage.Picture -> pictures.put(m)
                m is StreamMessage.Json && m.type == StreamProtocol.STILL_REQUEST -> {
                    val id = m.obj().getString("id")
                    stills.put(id)
                    val meta = JSONObject().put("id", id).put("ts_ns", 1).put("w", 2).put("h", 2).put("bytes", 4)
                        .put("same_request", true).put("error", JSONObject.NULL)
                    session.send(StreamMessage.Still(meta.toString(), byteArrayOf(-1, -40, -1, -39)))
                }
            }
        }

        override fun closed(why: String) {
            closedWhy = why
            closed.countDown()
        }
    }

    private val start = System.nanoTime()

    private fun camera(): Long = System.nanoTime() - start + 1_000_000_000_000L

    private fun session(phone: Phone) = StreamSession(id, StreamProtocol.phoneHello(id, "cross-test"), ::camera, phone, StreamTiming(closeWaitMs = 3000))
        .also { phone.session = it }

    /** [n] frames 20 ms apart, a key frame every sixth, two IMU samples each; their times. */
    private fun stream(s: StreamSession, n: Int, until: () -> Boolean = { false }): List<Long> {
        val sent = ArrayList<Long>()
        s.codecConfig(byteArrayOf(0, 0, 0, 1, 0x40, 1, 0x0C))
        for (i in 0 until n) {
            if (until()) break
            val ts = camera()
            val au = ByteBuffer.wrap(byteArrayOf(0, 0, 0, 1, if (i % 6 == 0) 0x26 else 0x02, 1, i.toByte()))
            s.frame(ts / 1000, if (i % 6 == 0) StreamProtocol.FLAG_KEY else 0, """{"ts_ns":$ts,"frame_number":$i}""", au)
            sent += ts
            s.send(StreamMessage.Imu(longArrayOf(ts, ts + 1), intArrayOf(1, 2), floatArrayOf(0f, 0f, 1f, 0f, 9.8f, 0f)))
            Thread.sleep(20)
        }
        return sent
    }

    @Test
    fun phoneLedTheKotlinPhoneAndTheRustHostTalk() {
        val echo = Echo("listen")
        val port = echo.line("listening ").trim().toInt()
        val phone = Phone()
        val s = session(phone)
        val client = StreamClient(s, "127.0.0.1", port).start()
        assertTrue(phone.connected.await(10, TimeUnit.SECONDS))
        val sent = stream(s, 12)
        assertEquals("p0001", phone.stills.poll(5, TimeUnit.SECONDS))
        // the last results and pongs come back
        Thread.sleep(300)
        client.stop("user")
        val summary = JSONObject(echo.line("summary "))
        assertTrue(echo.process.waitFor(10, TimeUnit.SECONDS))
        assertEquals(0, echo.process.exitValue())

        assertEquals(id, summary.getString("stream_id"))
        assertEquals(12, summary.getInt("frames"))
        assertEquals(2, summary.getInt("key_frames"))
        assertEquals(1, summary.getInt("codec_configs"))
        assertEquals(24, summary.getInt("imu_samples"))
        assertEquals("[1,2]", summary.getJSONArray("imu_kinds").toString())
        assertEquals(1, summary.getInt("stills"))
        assertEquals("user", summary.getString("end"))
        assertTrue(summary.isNull("lost"))
        assertTrue("pings answered", summary.getInt("pings") >= 10)
        assertTrue("CLOCK_DONEs", summary.getInt("clock_done") >= 10)
        assertTrue(summary.getInt("statuses") >= 1)
        assertTrue(summary.getJSONObject("clock").getDouble("min_rtt_us") < 100_000.0)
        val times = summary.getJSONArray("frame_ts_ns")
        assertEquals(sent, (0 until times.length()).map { times.getLong(it) })

        // every RESULT is its frame's; those that did not come were replaced by a newer one on the host
        val results = generateSequence { phone.results.poll() }.toList()
        val replaced = summary.getJSONArray("replaced")
        assertEquals(12, results.size + replaced.getInt(0))
        for (r in results) {
            val n = r.floats[0].toInt()
            assertEquals(sent[n - 1], r.tsNs)
            assertEquals(2, r.headerLen)
            assertEquals(7f, r.floats[1])
        }
        assertEquals(4, phone.clouds.size + replaced.getInt(1))
        // the poses of the frames, the newest where more waited, and every piece of the room
        val poses = phone.poses.toList()
        assertEquals(12, summary.getInt("poses"))
        assertTrue("${poses.size} poses", poses.isNotEmpty() && poses.size <= 12)
        for (p in poses) {
            assertEquals(sent[p.place[0].toInt() - 1], p.tsNs)
            assertTrue(p.known && p.room == 5L && p.turn[0] == 1f)
        }
        val pieces = phone.rooms.flatMap { it.pieces }
        assertEquals(12, summary.getInt("rooms"))
        assertEquals((1..12).toList(), pieces.map { it.number })
        for (p in pieces) assertTrue(p.count == p.number && p.low[0] == p.number.toFloat() && p.dots.all { it.toInt() == p.number })
        // a film: none of its pictures is left out
        assertEquals(12, summary.getInt("pictures"))
        assertEquals((1L..12L).toList(), phone.pictures.map { it.number })
        for (p in phone.pictures) assertTrue(p.key == (p.number == 1L) && p.tsNs == sent[p.number.toInt() - 1] && p.data.size.toLong() == p.number && p.data.all { it.toLong() == p.number })
        assertEquals("user", phone.closedWhy)
    }

    /**
     * The scan screen's engine on a PC, as the app drives it ([RemoteEngine],
     * `docs/STREAM.md`, "Phone-led"), against the echo host, which runs no
     * engine: the screen's CONFIG and COMMAND reach it and the command's
     * answer reaches the screen, the encoder's outputs go paired with their
     * capture results, its RESULTs are drawn (a frame of n × bytes, a header
     * of 2), the still it asks for goes back, and the screen's END closes it.
     */
    @Test
    fun phoneLedTheRemoteEngineDrivesTheRustHost() {
        val echo = Echo("listen")
        val port = echo.line("listening ").trim().toInt()
        val drawn = LinkedBlockingQueue<Long>()
        val due = LinkedBlockingQueue<String>()
        val screen = object : FrameProcessor.Listener {
            override fun onResult(r: FrameResult) = drawn.put(r.timestampNs)
            override fun onMessages(json: String) {}
            override fun onPhotoDue() {}
            override fun onStillAsked(tag: String) = due.put(tag)
            override fun onError(msg: String) {}
        }
        val e = RemoteEngine(screen, { it.run() }, tickMs = 10)
        e.configure("""{"board":{"squares_x":8}}""")
        val video = RemoteEngine.Video(::camera, 30, "video/hevc", null, {}, { 0L }, { null })
        val s = e.open(id, { StreamProtocol.phoneHello(id, "cross-test", RemoteEngine.ACCEPTS) }, video, StreamTiming(closeWaitMs = 3000))
        StreamClient(s, "127.0.0.1", port).start()
        val until = System.nanoTime() + 10_000_000_000L
        while (e.link !is RemoteEngine.Link.Connected && System.nanoTime() < until) Thread.sleep(5)
        assertTrue(e.link.toString(), e.link is RemoteEngine.Link.Connected)
        val answers = LinkedBlockingQueue<String>()
        e.command(Cmd.SCAN_START) { answers.put(it) }
        assertEquals("refused: the echo host runs no engine", answers.poll(10, TimeUnit.SECONDS))

        e.codecConfig(byteArrayOf(0, 0, 0, 1, 0x40, 1, 0x0C))
        val sent = ArrayList<Long>()
        for (i in 0 until 6) {
            val ts = camera()
            e.result(FilmFrame(ts, 2000L + i, 4_000_000, 200, 16_500_000, 33_333_333, 3.0f, null, 5.4f, "stationary"))
            e.output(ts / 1000, i == 0, ByteBuffer.wrap(byteArrayOf(0, 0, 0, 1, if (i == 0) 0x26 else 0x02, 1, i.toByte())))
            sent += ts
            if (i == 2) {
                // the echo host asks for a still after its second frame: the screen takes it
                val tag = due.poll(5, TimeUnit.SECONDS) ?: throw AssertionError("no still asked for")
                e.still(Still(byteArrayOf(-1, -40, -1, -39), sent[1], 2, 2, tag = tag))
            }
            Thread.sleep(20)
        }
        // the last results come back
        Thread.sleep(300)
        val released = CountDownLatch(1)
        e.release { released.countDown() }
        assertTrue(released.await(10, TimeUnit.SECONDS))
        val summary = JSONObject(echo.line("summary "))
        assertTrue(echo.process.waitFor(10, TimeUnit.SECONDS))
        assertEquals(0, echo.process.exitValue())

        assertEquals(id, summary.getString("stream_id"))
        assertEquals(1, summary.getInt("configs"))
        assertEquals(1, summary.getInt("commands"))
        assertEquals(6, summary.getInt("frames"))
        assertEquals(1, summary.getInt("still_requests"))
        assertEquals(1, summary.getInt("stills"))
        assertEquals(RemoteEngine.END_REASON, summary.getString("end"))
        assertTrue(summary.isNull("lost"))
        val times = summary.getJSONArray("frame_ts_ns")
        assertEquals(sent, (0 until times.length()).map { times.getLong(it) })
        // every result drawn is one of the frames sent; the ones not drawn were replaced by a newer one on the host
        val got = generateSequence { drawn.poll() }.toList()
        assertTrue(got.isNotEmpty())
        assertTrue(sent.containsAll(got))
        assertEquals(6, got.size + summary.getJSONArray("replaced").getInt(0))
        assertTrue(e.link is RemoteEngine.Link.Closed)
    }

    /**
     * The whole hosted way, as `easyscanner-host` will drive it: `POST
     * /stream/open` over HTTP to a node whose camera is [FakeStreamVideo]
     * (a frame every 20 ms while fed, its result paired with its output,
     * two IMU samples each), the echo host connecting to the port the answer
     * names, getting the frames, the IMU and the clock, asking for a still and
     * ending the stream after 10 frames; the node closes it as `/stream/close`
     * would.
     */
    @Test
    fun hostedTheRustHostStreamsFromANodeOpenedOverHttp() {
        assumeTrue("stream-echo is not built: cargo build -p easyscanner-stream --examples in android/core", echo() != null)
        val loopback = InetAddress.getLoopbackAddress()
        val video = FakeStreamVideo().apply { autoMs = 20 }
        val imu = FakeImu().also { video.imu = it }
        val store = java.nio.file.Files.createTempDirectory("easyscanner-cross-shots").toFile()
        val node = HostedApi(
            FakeStreamCamera(video, imu), store, appVersion = "cross-test", streamPort = 0,
            streamSocket = { ServerSocket(it, 4, loopback) }, streamTiming = StreamTiming(closeWaitMs = 3000),
        )
        val http = HostedHttpServer(loopback, 0) { node.handle(it) }
        fun call(path: String, body: String? = null): JSONObject {
            val c = java.net.URL("http://127.0.0.1:${http.port}$path").openConnection() as java.net.HttpURLConnection
            c.connectTimeout = 2000
            c.readTimeout = 20_000
            if (body != null) {
                c.requestMethod = "POST"
                c.doOutput = true
                c.outputStream.use { it.write(body.toByteArray()) }
            }
            val code = c.responseCode
            val text = (if (code >= 400) c.errorStream else c.inputStream).use { it.readBytes().toString(Charsets.UTF_8) }
            assertEquals(text, 200, code)
            return JSONObject(text)
        }
        try {
            val open = call("/stream/open", """{"imu_hz":200}""")
            val streamId = open.getString("stream_id")
            val echo = Echo("connect", "127.0.0.1:${open.getInt("port")}", streamId, "--end-after", "10")
            val summary = JSONObject(echo.line("summary "))
            assertTrue(echo.process.waitFor(10, TimeUnit.SECONDS))
            assertEquals(0, echo.process.exitValue())
            // the host's END: the node closed the stream as /stream/close would
            val until = System.nanoTime() + 10_000_000_000L
            while (!call("/status").isNull("stream") && System.nanoTime() < until) Thread.sleep(20)
            assertTrue(call("/status").isNull("stream"))

            assertEquals(streamId, summary.getString("stream_id"))
            assertTrue(summary.toString(), summary.getInt("frames") >= 10)
            assertTrue(summary.getInt("key_frames") >= 1)
            assertEquals(1, summary.getInt("codec_configs"))
            assertTrue(summary.getInt("imu_samples") > 0)
            assertEquals("[1,2]", summary.getJSONArray("imu_kinds").toString())
            assertEquals("the still the echo host asks for after its second frame", 1, summary.getInt("stills"))
            assertTrue(summary.getInt("clock_done") >= 1)
            assertTrue(summary.getInt("statuses") >= 0)
            assertTrue(summary.getBoolean("host_ended"))
            assertEquals("host", summary.getString("end"))
            assertTrue(summary.isNull("lost"))
            // every frame the host got is one the camera made, in order, with its own time
            val times = summary.getJSONArray("frame_ts_ns").let { a -> (0 until a.length()).map { a.getLong(it) } }
            assertTrue(video.made.containsAll(times))
            assertEquals(times.sorted(), times)

            val closed = call("/stream/close", "{}")
            assertEquals(streamId, closed.getString("stream_id"))
            assertEquals("the host ended the stream: done", closed.getString("reason"))
            assertEquals(1L, closed.getLong("stills_sent"))
            assertTrue(closed.getLong("frames_sent") >= 10)
            assertTrue(closed.getBoolean("prepend_header_seen"))
            assertEquals(1, video.closes.get())
            assertTrue(video.keyFrames.get() >= 1)
        } finally {
            node.close()
            http.close()
            store.deleteRecursively()
        }
    }

    @Test
    fun hostedTheRustHostConnectsToTheKotlinPhoneAndEnds() {
        val phone = Phone()
        val s = session(phone)
        val h = HostedStream(s, ServerSocket(0, 4, InetAddress.getLoopbackAddress())).start()
        val echo = Echo("connect", "127.0.0.1:${h.port}", id, "--end-after", "5")
        assertTrue(phone.connected.await(10, TimeUnit.SECONDS))
        val sent = stream(s, 40, until = { s.isClosed })
        assertTrue(phone.closed.await(10, TimeUnit.SECONDS))
        assertEquals("the host ended the stream: done", phone.closedWhy)
        val summary = JSONObject(echo.line("summary "))
        assertTrue(echo.process.waitFor(10, TimeUnit.SECONDS))
        assertTrue(summary.getBoolean("host_ended"))
        assertTrue(summary.isNull("lost"))
        assertTrue(summary.getInt("frames") >= 5)
        assertTrue("the phone stopped at the host's END", sent.size < 40)
        assertEquals("the phone's END after the host's", "host", summary.getString("end"))
    }
}
