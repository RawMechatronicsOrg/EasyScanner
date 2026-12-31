package com.rawmechatronics.easyscanner

import com.rawmechatronics.easyscanner.FrameResult.Calib
import com.rawmechatronics.easyscanner.FrameResult.Ev
import com.rawmechatronics.easyscanner.FrameResult.H
import org.json.JSONArray
import org.json.JSONObject
import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.BufferedInputStream
import java.io.IOException
import java.io.OutputStream
import java.net.InetAddress
import java.net.ServerSocket
import java.net.Socket
import java.nio.ByteBuffer
import java.security.MessageDigest
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

/**
 * The scan screen's engine on a PC (`docs/STREAM.md`, "Phone-led"): a
 * [RemoteEngine] connected by a [StreamClient] over the loopback interface
 * to a PC made here with the app's own codec, the screen a fake
 * [FrameProcessor.Listener]. The screen's configuration and commands go to
 * the PC instead of the phone's engine, and the PC's answers, results,
 * status lines and still requests come back to the screen as the phone's
 * own engine gives them; the guided flow's events come from what the PC
 * never drops. The times are shortened.
 */
class RemoteEngineTest {
    private val id = "0a1b2c3d4e5f"
    private val loopback: InetAddress = InetAddress.getLoopbackAddress()
    private val timing = StreamTiming(
        helloWaitMs = 1000, silentMs = 2000, takeoverMs = 300, giveUpMs = 3000, reconnectMs = 100, closeWaitMs = 1000,
        pingBurst = 3, pingBurstMs = 10, pingPeriodMs = 50, pongWaitMs = 1000, statusPeriodMs = 100,
    )
    private val toClose = CopyOnWriteArrayList<AutoCloseable>()
    private val start = System.nanoTime()
    private val camera: () -> Long = { System.nanoTime() - start + 500_000_000_000L }

    @After
    fun tearDown() {
        for (c in toClose.reversed()) {
            try {
                c.close()
            } catch (_: Exception) {
            }
        }
    }

    /** One result as the screen got it: the buffer itself is the engine's to fill again. */
    private class Drawn(val tsNs: Long, val events: Int, val header: FloatArray, val length: Int)

    /** The scan screen: what the engine handed it. */
    private class Screen : FrameProcessor.Listener {
        val results = LinkedBlockingQueue<Drawn>()
        val messages = LinkedBlockingQueue<String>()
        val photosDue = LinkedBlockingQueue<Int>()
        /** The tags of the stills the PC asked for, as the camera would be given them. */
        val stillTags = LinkedBlockingQueue<String>()
        private val due = AtomicInteger()

        override fun onResult(r: FrameResult) {
            results.put(Drawn(r.timestampNs, r.events(), r.data.copyOf(H.LEN), r.length))
        }

        override fun onMessages(json: String) = messages.put(json)
        override fun onPhotoDue() = photosDue.put(due.incrementAndGet())

        override fun onStillAsked(tag: String) {
            stillTags.put(tag)
            onPhotoDue()
        }

        override fun onError(msg: String) {}

        fun next(): Drawn = results.poll(5, TimeUnit.SECONDS) ?: throw AssertionError("no result")

        fun tag(): String = stillTags.poll(5, TimeUnit.SECONDS) ?: throw AssertionError("no still asked for")
    }

    /** A PC of the tests: the host's side, made with the app's own codec. Its engine answers each command with [answer]. */
    private inner class Pc : AutoCloseable {
        val server = ServerSocket(0, 4, loopback)
        val received = LinkedBlockingQueue<StreamMessage>()
        val hellos = LinkedBlockingQueue<JSONObject>()
        @Volatile private var socket: Socket? = null
        @Volatile private var out: OutputStream? = null
        /** The engine's answer to a command; null: none. */
        @Volatile var answer: (JSONObject) -> String? = { "ok ${it.getInt("code")}" }
        @Volatile var engine: JSONObject? = JSONObject().put("name", "easyscanner-core").put("version", "0.1.0").put("frame_out_header", H.LEN)
        /** What its HELLO names it by: another after a restart, or for another capture. */
        @Volatile var boot = 7L
        @Volatile var captureId = "test-capture"

        val port get() = server.localPort

        init {
            toClose += this
            Thread({
                try {
                    while (true) {
                        val s = server.accept()
                        Thread({ serve(s) }, "pc-conn").apply { isDaemon = true }.start()
                    }
                } catch (_: IOException) {
                }
            }, "pc-accept").apply { isDaemon = true }.start()
        }

        private fun serve(s: Socket) {
            try {
                s.tcpNoDelay = true
                val r = StreamReader(BufferedInputStream(s.getInputStream()), StreamSide.PHONE)
                val hello = r.next() as StreamMessage.Json
                hellos.put(JSONObject(hello.text))
                socket = s
                out = s.getOutputStream()
                json(
                    StreamProtocol.HOST_HELLO,
                    JSONObject().put("schema", StreamProtocol.SCHEMA).put("role", "host").put("stream_id", JSONObject(hello.text).getString("stream_id"))
                        .put("app", "test-pc").put("accepts", JSONArray((1..11).toList())).put("engine", engine ?: JSONObject.NULL)
                        .put("clock", JSONObject().put("boot", boot)).put("capture_id", captureId),
                )
                while (true) {
                    val m = r.next() ?: break
                    when {
                        m is StreamMessage.ClockPing -> send(StreamMessage.ClockPong(m.seq, m.t1Ns, 1, 2, 7))
                        m is StreamMessage.Json && m.type == StreamProtocol.COMMAND -> {
                            received.put(m)
                            val c = m.obj()
                            answer(c)?.let { a -> json(StreamProtocol.COMMAND_ANSWER, JSONObject().put("seq", c.getLong("seq")).put("code", c.getInt("code")).put("answer", a)) }
                        }
                        else -> received.put(m)
                    }
                }
            } catch (_: IOException) {
            } finally {
                try {
                    s.close()
                } catch (_: IOException) {
                }
            }
        }

        fun send(bytes: ByteArray) {
            val o = out ?: throw AssertionError("no phone connected")
            synchronized(o) {
                o.write(bytes)
                o.flush()
            }
        }

        fun send(m: StreamMessage) = send(StreamProtocol.encode(m))
        fun json(type: Int, o: JSONObject) = send(StreamProtocol.json(type, o.toString()))

        /** The connection breaks, as a Wi-Fi drop leaves it. */
        fun drop() {
            socket?.close()
        }

        fun <T : StreamMessage> next(type: Int, timeoutS: Long = 5): T {
            val until = System.nanoTime() + timeoutS * 1_000_000_000L
            while (true) {
                val left = (until - System.nanoTime()) / 1_000_000L
                val m = received.poll(maxOf(left, 0L), TimeUnit.MILLISECONDS) ?: throw AssertionError("no ${StreamProtocol.name(type)}")
                @Suppress("UNCHECKED_CAST")
                if (m.type == type) return m as T
            }
        }

        override fun close() {
            server.close()
            socket?.close()
        }
    }

    /** A result of [header] slots from the PC, for the frame at [ts], with one layer of corners. */
    private fun result(ts: Long, events: Int = 0, calib: Int = Calib.IDLE, header: Int = H.LEN): StreamMessage.Result {
        val f = FloatArray(header + 7)
        f[H.FRAME_W] = 1280f
        f[H.FRAME_H] = 960f
        if (header > H.EVENTS) f[H.EVENTS] = events.toFloat()
        if (header > H.CALIB_STATE) f[H.CALIB_STATE] = calib.toFloat()
        floatArrayOf(1f, 2f, 2f, 10f, 20f, 30f, 40f).copyInto(f, header)
        return StreamMessage.Result(ts, header, f)
    }

    private val kept = ConcurrentHashMap<String, String>()
    private val keyFrames = AtomicInteger()
    private val imu = FakeImu()

    private fun engine(screen: Screen, stillWaitMs: Long = RemoteEngine.STILL_WAIT_MS) = RemoteEngine(
        screen, { it.run() }, imu, keep = { n, c -> kept[n] = c?.toString() ?: "null" },
        device = { JSONObject().put("battery_pct", 64) }, tickMs = 10, stillWaitMs = stillWaitMs,
    )

    /** The app's calibration of the camera, solved at the focus the stills are taken at (2.5 dpt). */
    private val calibration = JSONObject().put("fx", 3125.0).put("focus_diopters", 2.5).put("camera_id", "0")

    private fun video(failure: () -> String? = { null }) = RemoteEngine.Video(
        camera, 30, "video/hevc", monotonicOffsetNs = null, keyFrame = { keyFrames.incrementAndGet() },
        bootMinusMono = { 1_234_567L }, failure = failure, calibration = { calibration },
    )

    /** The engine's stream open and connecting to [port]; its HELLO tells of the sensors. */
    private fun connect(e: RemoteEngine, port: Int, t: StreamTiming = timing): StreamClient {
        val imuHeader = JSONObject().put("schema", "easyscanner.imu.v1").put("sensors", JSONArray())
        val s = e.open(id, { StreamProtocol.phoneHello(id, "test", RemoteEngine.ACCEPTS, JSONObject().put("imu", imuHeader)) }, video(), t)
        toClose += AutoCloseable { s.abandon("the test ended") }
        return StreamClient(s, "127.0.0.1", port).start()
    }

    private fun until(what: String, timeoutMs: Long = 5000, test: () -> Boolean) {
        val end = System.nanoTime() + timeoutMs * 1_000_000L
        while (!test()) {
            if (System.nanoTime() > end) throw AssertionError("not within $timeoutMs ms: $what")
            Thread.sleep(5)
        }
    }

    private fun film(ts: Long, n: Long) = FilmFrame(ts, n, 5_000_000, 320, 16_500_000, 33_333_333, 2.5f, "2", 5.4f, "stationary")

    @Test
    fun theScreensConfigurationAndCommandsGoToThePcAndItsAnswersComeBack() {
        val screen = Screen()
        val e = engine(screen)
        val answers = LinkedBlockingQueue<String>()
        // before a connection nothing reaches a PC: the command is refused at once, the configuration waits
        e.command(Cmd.SCAN_START) { answers.put(it) }
        assertEquals("refused: no connection to the PC", answers.poll(1, TimeUnit.SECONDS))
        e.configure("""{"board":{"squares_x":8}}""")
        val pc = Pc()
        connect(e, pc.port)
        val hello = pc.hellos.poll(5, TimeUnit.SECONDS)!!
        // a phone whose engine is the PC's reads all but CLOUD, and what lies over a room: its results carry the cloud's dots
        val accepts = hello.getJSONArray("accepts")
        assertEquals((64..74).filter { it != StreamProtocol.CLOUD }, (0 until accepts.length()).map { accepts.getInt(it) })
        assertEquals("""{"board":{"squares_x":8}}""", pc.next<StreamMessage.Json>(StreamProtocol.CONFIG).text)
        until("connected") { e.link is RemoteEngine.Link.Connected }
        assertEquals(H.LEN, (e.link as RemoteEngine.Link.Connected).engine!!.getInt("frame_out_header"))

        e.command(Cmd.SCAN_START) { answers.put(it) }
        e.command(Cmd.PHOTOS_START, """{"dir":"/phone/sessions/x"}""") { answers.put(it) }
        val first = pc.next<StreamMessage.Json>(StreamProtocol.COMMAND).obj()
        assertEquals(0L, first.getLong("seq"))
        assertEquals(Cmd.SCAN_START.code, first.getInt("code"))
        assertTrue(first.isNull("arg"))
        val second = pc.next<StreamMessage.Json>(StreamProtocol.COMMAND).obj()
        assertEquals(1L, second.getLong("seq"))
        assertEquals("""{"dir":"/phone/sessions/x"}""", second.getString("arg"))
        assertEquals(listOf("ok 8", "ok 14"), listOf(answers.poll(5, TimeUnit.SECONDS), answers.poll(5, TimeUnit.SECONDS)))
        // a new configuration goes at once
        e.configure("""{"board":{"squares_x":9}}""")
        assertEquals("""{"board":{"squares_x":9}}""", pc.next<StreamMessage.Json>(StreamProtocol.CONFIG).text)

        // a command the PC has not answered when the connection goes is answered here
        pc.answer = { null }
        e.command(Cmd.CALIB_CHECK) { answers.put(it) }
        assertEquals(2L, pc.next<StreamMessage.Json>(StreamProtocol.COMMAND).obj().getLong("seq"))
        pc.drop()
        val lost = answers.poll(5, TimeUnit.SECONDS)!!
        assertTrue(lost, lost.startsWith("refused: the connection to the PC was lost"))
        // the phone connects again with the same stream, and the PC gets the newest configuration first
        assertEquals(id, pc.hellos.poll(5, TimeUnit.SECONDS)!!.getString("stream_id"))
        assertEquals("""{"board":{"squares_x":9}}""", pc.next<StreamMessage.Json>(StreamProtocol.CONFIG).text)
        until("connected again") { e.link is RemoteEngine.Link.Connected }
        pc.answer = { "again ${it.getLong("seq")}" }
        e.command(Cmd.SCAN_STOP) { answers.put(it) }
        assertEquals("again 3", answers.poll(5, TimeUnit.SECONDS))
    }

    @Test
    fun theHostsResultsAreDrawnAndTheGuidedFlowsEventsComeFromWhatIsNeverDropped() {
        val screen = Screen()
        val e = engine(screen)
        val pc = Pc()
        connect(e, pc.port)
        pc.next<StreamMessage.Json>(StreamProtocol.STATUS)

        // the host's own events are the host's: the screen acts on none of them
        pc.send(result(100, events = Ev.PHOTO_DUE or Ev.MESSAGES or Ev.INTRINSICS_SAVED, calib = Calib.COLLECTING))
        val r1 = screen.next()
        assertEquals(100L, r1.tsNs)
        assertEquals(0, r1.events)
        assertEquals(1280f, r1.header[H.FRAME_W], 0f)
        assertEquals(H.LEN + 7, r1.length)
        assertEquals(100L, e.results.latest()!!.timestampNs)

        // a calibration the host's engine saved is kept, and its event goes with the next result
        val k = JSONObject().put("fx", 1001.5).put("camera_id", "0")
        pc.json(StreamProtocol.CALIBRATION, JSONObject().put("name", "live_intrinsics.json").put("content", k))
        until("kept") { kept["live_intrinsics.json"] != null }
        assertEquals(k.toString(), kept["live_intrinsics.json"])
        pc.send(result(101, calib = Calib.SAVED))
        assertEquals(Ev.INTRINSICS_SAVED, screen.next().events)
        pc.send(result(102, calib = Calib.SAVED))
        assertEquals(0, screen.next().events)

        // a check that held: the state the engine keeps turns to verified, once
        pc.send(result(103, calib = Calib.CHECKING))
        assertEquals(0, screen.next().events)
        pc.send(result(104, calib = Calib.VERIFIED))
        assertEquals(Ev.INTRINSICS_VERIFIED, screen.next().events)
        pc.send(result(105, calib = Calib.VERIFIED))
        assertEquals(0, screen.next().events)

        // the plane and the gyroscope; a deletion is kept with no event; a name not among the three is not kept
        pc.json(StreamProtocol.CALIBRATION, JSONObject().put("name", "laser_plane.json").put("content", JSONObject().put("n", JSONArray(listOf(0, 0, 1)))))
        pc.json(StreamProtocol.CALIBRATION, JSONObject().put("name", "imu_calib.json").put("content", JSONObject().put("offset_ns", 1200)))
        pc.json(StreamProtocol.CALIBRATION, JSONObject().put("name", "live_intrinsics.json").put("content", JSONObject.NULL))
        // one longer than a calibration file ever is: not kept, and no event
        pc.json(StreamProtocol.CALIBRATION, JSONObject().put("name", "live_intrinsics.json").put("content", JSONObject().put("pad", "x".repeat(StreamProtocol.MAX_CALIBRATION_LENGTH))))
        pc.json(StreamProtocol.CALIBRATION, JSONObject().put("name", "../evil.json").put("content", JSONObject()))
        until("kept") { kept["imu_calib.json"] != null && kept["live_intrinsics.json"] == "null" }
        pc.send(result(106))
        assertEquals(Ev.PLANE_SAVED or Ev.IMU_CALIB_SAVED, screen.next().events)
        assertEquals(setOf("live_intrinsics.json", "laser_plane.json", "imu_calib.json"), kept.keys)

        // an engine of another version: what both know is drawn
        pc.send(result(107, header = 60))
        val r = screen.next()
        assertEquals(1280f, r.header[H.FRAME_W], 0f)
        assertTrue(r.header[H.VOXELS_CARVED].isNaN())
        assertEquals(60, e.hostHeader)

        // the engine's status lines, as the phone's own engine gives them; ones longer than the engine's ever are not shown
        pc.json(StreamProtocol.MESSAGES, JSONObject().put("calib", "x".repeat(StreamProtocol.MAX_MESSAGES_LENGTH)))
        pc.json(StreamProtocol.MESSAGES, JSONObject().put("calib", "SAVED | fx 1002").put("scan", ""))
        assertEquals("SAVED | fx 1002", JSONObject(screen.messages.poll(5, TimeUnit.SECONDS)!!).getString("calib"))
        pc.json(StreamProtocol.HOST_STATUS, JSONObject().put("frames_received", 40).put("frames_processed", 38))
        until("the host's status") { e.hostStatus != null }
        assertEquals("PC: 40 frames in, 38 processed", StreamResults.hostLine(e.hostStatus))
    }

    @Test
    fun theFramesGoPairedAndAStillAskedForGoesBackAfterTheFrameOfItsExposure() {
        val screen = Screen()
        val e = engine(screen)
        val pc = Pc()
        connect(e, pc.port)
        until("connected") { e.link is RemoteEngine.Link.Connected }
        assertTrue("a connection begins with a key frame asked", keyFrames.get() >= 1)
        e.codecConfig(byteArrayOf(0, 0, 0, 1, 0x40, 1, 0x0C))
        assertEquals(7, pc.next<StreamMessage.CodecConfig>(StreamProtocol.CODEC_CONFIG).data.size)
        val t0 = camera()
        e.result(film(t0, 1000))
        e.output(t0 / 1000, true, ByteBuffer.wrap(byteArrayOf(0, 0, 0, 1, 0x40, 1, 0x0C, 0, 0, 0, 1, 0x26, 1)))
        val f0 = pc.next<StreamMessage.Frame>(StreamProtocol.FRAME)
        assertTrue(f0.key)
        assertEquals(t0, StreamProtocol.frameTime(f0.record))
        assertEquals(1000L, JSONObject(f0.record).getLong("frame_number"))

        // the PC's engine wants a photo: the screen takes it, and it goes after the FRAME of its exposure
        pc.json(StreamProtocol.STILL_REQUEST, JSONObject().put("id", "p0001").put("meta", JSONObject().put("n", 1)))
        val tag1 = screen.tag()
        val jpeg = byteArrayOf(-1, -40, 7, 7, -1, -39)
        val t1 = t0 + 33_000_000
        e.still(Still(jpeg, t1, 4080, 3060, film(t1, 1001), tag1, "timestamp"))
        Thread.sleep(50)
        e.result(film(t1, 1001))
        e.output(t1 / 1000, false, ByteBuffer.wrap(byteArrayOf(0, 0, 0, 1, 0x02, 1, 1)))
        assertEquals(t1, StreamProtocol.frameTime(pc.next<StreamMessage.Frame>(StreamProtocol.FRAME).record))
        val still = pc.next<StreamMessage.Still>(StreamProtocol.STILL)
        val s = JSONObject(still.json)
        assertEquals("p0001", s.getString("id"))
        assertEquals(t1, s.getLong("ts_ns"))
        assertEquals(4080, s.getInt("w"))
        assertEquals(6, s.getInt("bytes"))
        assertEquals(MessageDigest.getInstance("SHA-256").digest(jpeg).joinToString("") { "%02x".format(it) }, s.getString("sha256"))
        assertEquals(5_000_000L, s.getLong("exposure_ns"))
        assertEquals(320, s.getInt("iso"))
        assertEquals(2.5, s.getDouble("focus_diopters"), 1e-6)
        assertEquals("2", s.getString("physical_id"))
        assertEquals("timestamp", s.getString("paired"))
        assertTrue(s.getBoolean("same_request"))
        assertTrue(s.isNull("error"))
        assertFalse("the meta is the host's", s.has("meta"))
        // the app's calibration where it holds at the still's focus, as a device capture's line has it
        assertEquals(3125.0, s.getJSONObject("intrinsics").getDouble("fx"), 0.0)
        assertArrayEquals(jpeg, still.jpeg)

        // one the camera cannot take is answered with why; a still nobody asked for goes nowhere
        pc.json(StreamProtocol.STILL_REQUEST, JSONObject().put("id", "p0002"))
        val tag2 = screen.tag()
        e.stillFailed(tag2, "no still stream")
        val failed = JSONObject(pc.next<StreamMessage.Still>(StreamProtocol.STILL).json)
        assertEquals("p0002", failed.getString("id"))
        assertEquals("no still stream", failed.getString("error"))
        assertTrue(failed.isNull("ts_ns"))
        // answered once: the camera's second word on a request, or a still of no request, goes nowhere
        e.stillFailed(tag2, "again")
        e.stillFailed(null, "nobody asked")
        e.still(Still(jpeg, t1 + 1, 4080, 3060, tag = tag1))
        e.still(Still(jpeg, t1 + 2, 4080, 3060))

        // the sensors, about every tick
        imu.push(1, t1, 0.01f, 0.02f, 0.03f)
        imu.push(2, t1 + 1, 0f, 9.8f, 0f)
        var samples = 0
        while (samples < 2) samples += pc.next<StreamMessage.Imu>(StreamProtocol.IMU).count

        // STATUS: the app's keys, and how old the drawn results were
        pc.send(result(camera() - 120_000_000))
        screen.next()
        e.drawn(e.results.latest()!!)
        var status: JSONObject
        do {
            status = pc.next<StreamMessage.Json>(StreamProtocol.STATUS).obj()
        } while (status.isNull("result_latency_ms"))
        assertTrue(status.getDouble("result_latency_ms") >= 120.0)
        assertTrue(status.getBoolean("prepend_header_seen"))
        assertEquals(1_234_567L, status.getLong("boot_minus_mono_ns"))
        assertEquals(0L, status.getLong("imu_dropped"))
        assertTrue(status.isNull("encoder_failure"))
        assertEquals(64, status.getJSONObject("device").getInt("battery_pct"))
        assertEquals(2L, status.getLong("frames_sent"))
        // only the still the PC asked for, and the one that failed, went
        assertEquals(2L, status.getLong("stills_sent"))
        Thread.sleep(100)
        assertNull(generateSequence { pc.received.poll() }.firstOrNull { it is StreamMessage.Still })
    }

    @Test
    fun stillRequestsALostConnectionLeftDoNotHoldUpTheNextOne() {
        val screen = Screen()
        val e = engine(screen)
        val pc = Pc()
        connect(e, pc.port)
        pc.hellos.poll(5, TimeUnit.SECONDS)!!
        until("connected") { e.link is RemoteEngine.Link.Connected }
        for (n in 1..4) pc.json(StreamProtocol.STILL_REQUEST, JSONObject().put("id", "a$n"))
        for (n in 1..4) assertEquals(n, screen.photosDue.poll(5, TimeUnit.SECONDS))
        // the connection goes before the camera took any of them
        pc.drop()
        pc.hellos.poll(5, TimeUnit.SECONDS)!!
        until("connected again") { e.link is RemoteEngine.Link.Connected }
        // the host asks again: none of the four the loss forgot is in the way
        for (n in 1..4) pc.json(StreamProtocol.STILL_REQUEST, JSONObject().put("id", "b$n"))
        for (n in 5..8) assertEquals(n, screen.photosDue.poll(5, TimeUnit.SECONDS))
        Thread.sleep(100)
        val busy = generateSequence { pc.received.poll() }.filterIsInstance<StreamMessage.Still>().map { JSONObject(it.json) }.firstOrNull { it.optString("error") == "busy" }
        assertNull("answered busy: $busy", busy)
    }

    @Test
    fun aStillTakenLateForALostConnectionAnswersNothingOfTheNext() {
        val screen = Screen()
        val e = engine(screen)
        val pc = Pc()
        connect(e, pc.port)
        pc.hellos.poll(5, TimeUnit.SECONDS)!!
        until("connected") { e.link is RemoteEngine.Link.Connected }
        pc.json(StreamProtocol.STILL_REQUEST, JSONObject().put("id", "p0001"))
        val old = screen.tag()
        pc.drop()
        pc.hellos.poll(5, TimeUnit.SECONDS)!!
        until("connected again") { e.link is RemoteEngine.Link.Connected }
        // a host that started again counts its requests from the start
        pc.json(StreamProtocol.STILL_REQUEST, JSONObject().put("id", "p0001"))
        val new = screen.tag()
        val jpeg = byteArrayOf(-1, -40, 1, -1, -39)
        // the camera answers the first request late, then the second
        e.still(Still(jpeg, 1_000L, 2, 2, tag = old))
        e.stillFailed(old, "late too")
        e.still(Still(jpeg, 2_000L, 2, 2, tag = new))
        val s = JSONObject(pc.next<StreamMessage.Still>(StreamProtocol.STILL).json)
        assertEquals("p0001", s.getString("id"))
        assertEquals("the second request's own still", 2_000L, s.getLong("ts_ns"))
        Thread.sleep(100)
        assertNull("one STILL", generateSequence { pc.received.poll() }.firstOrNull { it is StreamMessage.Still })
    }

    @Test
    fun eachStillAnswersItsOwnRequestWhateverTheOrderTheCameraAnswersIn() {
        val screen = Screen()
        val e = engine(screen)
        val pc = Pc()
        connect(e, pc.port)
        until("connected") { e.link is RemoteEngine.Link.Connected }
        for (id in listOf("p1", "p2", "p3")) pc.json(StreamProtocol.STILL_REQUEST, JSONObject().put("id", id))
        val (t1, t2, t3) = listOf(screen.tag(), screen.tag(), screen.tag())
        val jpeg = byteArrayOf(-1, -40, 2, -1, -39)
        // the camera took the third first; the first failed after the second was taken
        e.still(Still(jpeg, 3_000L, 2, 2, tag = t3))
        e.still(Still(jpeg, 2_000L, 2, 2, tag = t2))
        e.stillFailed(t1, "still capture failed (reason 0)")
        val got = (1..3).map { JSONObject(pc.next<StreamMessage.Still>(StreamProtocol.STILL).json) }.associateBy { it.getString("id") }
        assertEquals(3_000L, got.getValue("p3").getLong("ts_ns"))
        assertEquals(2_000L, got.getValue("p2").getLong("ts_ns"))
        assertTrue(got.getValue("p1").isNull("ts_ns"))
        assertEquals("still capture failed (reason 0)", got.getValue("p1").getString("error"))
    }

    @Test
    fun aStillTheCameraSaysNothingMoreAboutFailsInTime() {
        val screen = Screen()
        val e = engine(screen, stillWaitMs = 200)
        val pc = Pc()
        connect(e, pc.port)
        until("connected") { e.link is RemoteEngine.Link.Connected }
        pc.json(StreamProtocol.STILL_REQUEST, JSONObject().put("id", "p0009"))
        val tag = screen.tag()
        // its JPEG went with a rebuilt session: the request is answered all the same
        val failed = JSONObject(pc.next<StreamMessage.Still>(StreamProtocol.STILL, timeoutS = 3).json)
        assertEquals("p0009", failed.getString("id"))
        assertEquals("the camera delivered no photograph within 200 ms", failed.getString("error"))
        // and a JPEG that comes after it goes nowhere
        e.still(Still(byteArrayOf(-1, -40, -1, -39), 9_000L, 2, 2, tag = tag))
        Thread.sleep(100)
        assertNull(generateSequence { pc.received.poll() }.firstOrNull { it is StreamMessage.Still })
    }

    @Test
    fun aStreamThatCannotGoOnOnceOpenIsClosedForTheScreen() {
        val screen = Screen()
        val e = engine(screen)
        val s = e.open(id, { StreamProtocol.phoneHello(id, "test", RemoteEngine.ACCEPTS) }, video(), timing)
        toClose += AutoCloseable { s.abandon("the test ended") }
        // set up after the stream opened, the connection could not be (an address that is no PC's)
        e.cannotOpen("no PC address")
        until("closed") { e.link is RemoteEngine.Link.Closed }
        assertEquals("no PC address", (e.link as RemoteEngine.Link.Closed).why)
        assertTrue(s.isClosed)
        val answers = LinkedBlockingQueue<String>()
        e.command(Cmd.SCAN_START) { answers.put(it) }
        assertEquals("refused: no connection to the PC", answers.poll(1, TimeUnit.SECONDS))
    }

    @Test
    fun aFilmTheCameraRefusesEndsTheStreamAndTheScreenHearsWhy() {
        val screen = Screen()
        val e = engine(screen)
        val pc = Pc()
        val refusal = AtomicReference<String?>(null)
        val s = e.open(id, { StreamProtocol.phoneHello(id, "test", RemoteEngine.ACCEPTS) }, video { refusal.get() }, timing)
        toClose += AutoCloseable { s.abandon("the test ended") }
        StreamClient(s, "127.0.0.1", pc.port).start()
        until("connected") { e.link is RemoteEngine.Link.Connected }
        // the camera stops filming for good: the PC would get nothing more
        refusal.set("the camera refused the film beside a 1280x960 analysis stream")
        val reason = pc.next<StreamMessage.Json>(StreamProtocol.END).obj().getString("reason")
        assertEquals("the video to the PC broke off: the camera refused the film beside a 1280x960 analysis stream", reason)
        until("closed") { e.link is RemoteEngine.Link.Closed }
        assertEquals(reason, (e.link as RemoteEngine.Link.Closed).why)
    }

    @Test
    fun eachConnectionsHelloIsMadeAnewAndAHostThatStartedAgainIsToldApart() {
        val screen = Screen()
        val e = engine(screen)
        val newHosts = AtomicInteger()
        e.onNewHost = { newHosts.incrementAndGet() }
        val pc = Pc()
        val calibration = AtomicReference(JSONObject())
        val s = e.open(id, { StreamProtocol.phoneHello(id, "test", RemoteEngine.ACCEPTS, JSONObject().put("calibration", calibration.get())) }, video(), timing)
        toClose += AutoCloseable { s.abandon("the test ended") }
        StreamClient(s, "127.0.0.1", pc.port).start()
        assertEquals(0, pc.hellos.poll(5, TimeUnit.SECONDS)!!.getJSONObject("calibration").length())
        until("connected") { e.link is RemoteEngine.Link.Connected }

        // the PC's engine saved a calibration meanwhile: the next HELLO carries it
        calibration.set(JSONObject().put("live_intrinsics.json", JSONObject().put("fx", 1001.5)))
        pc.drop()
        val again = pc.hellos.poll(5, TimeUnit.SECONDS)!!
        assertEquals(1001.5, again.getJSONObject("calibration").getJSONObject("live_intrinsics.json").getDouble("fx"), 0.0)
        until("connected again") { s.connections == 2 && e.link is RemoteEngine.Link.Connected }
        Thread.sleep(50)
        assertEquals("the same program, back after a drop", 0, newHosts.get())

        // the PC's program started again: another boot
        pc.boot = 8
        pc.drop()
        pc.hellos.poll(5, TimeUnit.SECONDS)!!
        until("a new host told apart") { newHosts.get() == 1 }
        until("connected a third time") { s.connections == 3 && e.link is RemoteEngine.Link.Connected }
        // and another capture of the same program
        pc.captureId = "test-capture-2"
        pc.drop()
        pc.hellos.poll(5, TimeUnit.SECONDS)!!
        until("another capture told apart") { newHosts.get() == 2 }
    }

    @Test
    fun noImuGoesToAHostTheHelloToldOfNoSensors() {
        val e = engine(Screen())
        val pc = Pc()
        val s = e.open(id, { StreamProtocol.phoneHello(id, "test", RemoteEngine.ACCEPTS, JSONObject().put("imu", JSONObject.NULL)) }, video(), timing)
        toClose += AutoCloseable { s.abandon("the test ended") }
        StreamClient(s, "127.0.0.1", pc.port).start()
        until("connected") { e.link is RemoteEngine.Link.Connected }
        imu.push(1, camera(), 0.01f, 0.02f, 0.03f)
        imu.push(2, camera(), 0f, 9.8f, 0f)
        Thread.sleep(200)
        assertNull(generateSequence { pc.received.poll() }.firstOrNull { it.type == StreamProtocol.IMU })
    }

    @Test
    fun theScreenEndsTheStreamWhenItGoes() {
        val screen = Screen()
        val e = engine(screen)
        val pc = Pc()
        connect(e, pc.port)
        until("connected") { e.link is RemoteEngine.Link.Connected }
        val released = CountDownLatch(1)
        e.release { released.countDown() }
        assertEquals(RemoteEngine.END_REASON, pc.next<StreamMessage.Json>(StreamProtocol.END).obj().getString("reason"))
        assertTrue(released.await(5, TimeUnit.SECONDS))
        assertTrue(e.link is RemoteEngine.Link.Closed)
        val answers = LinkedBlockingQueue<String>()
        e.command(Cmd.SCAN_START) { answers.put(it) }
        assertEquals("refused: no connection to the PC", answers.poll(1, TimeUnit.SECONDS))
    }

    @Test
    fun aPcThatCannotBeReachedIsGivenUpAndTheScreenHearsWhy() {
        val screen = Screen()
        val e = engine(screen)
        val changes = AtomicInteger()
        e.onChange = { changes.incrementAndGet() }
        val nobody = ServerSocket(0, 1, loopback).use { it.localPort }
        connect(e, nobody, timing.copy(giveUpMs = 400))
        until("given up") { e.link is RemoteEngine.Link.Closed }
        val why = (e.link as RemoteEngine.Link.Closed).why
        assertTrue(why, why.startsWith("no connection to the host at 127.0.0.1:$nobody"))
        assertTrue(changes.get() >= 1)
    }
}
