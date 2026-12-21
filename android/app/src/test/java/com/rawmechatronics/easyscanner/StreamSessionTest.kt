package com.rawmechatronics.easyscanner

import org.json.JSONArray
import org.json.JSONObject
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.BufferedInputStream
import java.io.IOException
import java.net.InetAddress
import java.net.ServerSocket
import java.net.Socket
import java.nio.ByteBuffer
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit

/**
 * The phone's side of a stream over the loopback interface, against a host
 * made here with the app's own codec: the `HELLO`s both ways and their
 * refusals, the pings and their `CLOCK_DONE`s, frames from a key frame on,
 * the host's messages handed on, optional types only where accepted, the
 * takeover of a silent connection, a lost connection made again, giving up,
 * and the end from either side. The times are shortened.
 */
class StreamSessionTest {
    private val id = "5f1c2a9e0b7d"
    private val loopback: InetAddress = InetAddress.getLoopbackAddress()
    private val timing = StreamTiming(
        helloWaitMs = 1000, silentMs = 1000, takeoverMs = 300, giveUpMs = 2000, reconnectMs = 100, closeWaitMs = 1000,
        pingBurst = 3, pingBurstMs = 10, pingPeriodMs = 50, pongWaitMs = 1000, statusPeriodMs = 100,
    )
    private val toClose = CopyOnWriteArrayList<AutoCloseable>()

    @After
    fun tearDown() {
        for (c in toClose) {
            try {
                c.close()
            } catch (_: Exception) {
            }
        }
    }

    /** The phone's listener: what the stream handed the app. */
    private class Recorder : StreamListener {
        val connected = LinkedBlockingQueue<StreamHello>()
        val messages = LinkedBlockingQueue<StreamMessage>()
        val lost = LinkedBlockingQueue<String>()
        @Volatile var keyFrames = 0
        @Volatile var closedWhy: String? = null
        val closed = CountDownLatch(1)

        override fun connected(host: StreamHello) {
            connected.put(host)
        }

        override fun keyFrame() {
            keyFrames++
        }

        override fun message(m: StreamMessage) {
            messages.put(m)
        }

        override fun lost(why: String) {
            lost.put(why)
        }

        override fun closed(why: String) {
            closedWhy = why
            closed.countDown()
        }

        override fun status(counters: JSONObject): JSONObject = counters.put("device", JSONObject().put("battery_pct", 50))

        fun <T : StreamMessage> next(type: Int): T {
            while (true) {
                val m = messages.poll(5, TimeUnit.SECONDS) ?: throw AssertionError("no ${StreamProtocol.name(type)}")
                @Suppress("UNCHECKED_CAST")
                if (m.type == type) return m as T
            }
        }
    }

    /** A host of the tests: the host's side of one connection. */
    private class Host(val socket: Socket) : AutoCloseable {
        val reader = StreamReader(BufferedInputStream(socket.getInputStream()), StreamSide.PHONE)
        private val out = socket.getOutputStream()
        val received = LinkedBlockingQueue<StreamMessage>()
        @Volatile var pongs = true
        val ended = CountDownLatch(1)
        private val start = System.nanoTime()

        init {
            socket.soTimeout = 5000
            socket.tcpNoDelay = true
        }

        fun nowUs() = (System.nanoTime() - start) / 1000

        fun send(bytes: ByteArray) = synchronized(out) {
            out.write(bytes)
            out.flush()
        }

        fun send(m: StreamMessage) = send(StreamProtocol.encode(m))

        fun json(type: Int, o: JSONObject) = send(StreamProtocol.json(type, o.toString()))

        fun hello(streamId: String, accepts: List<Int> = (1..11).toList()) = json(
            StreamProtocol.HOST_HELLO,
            JSONObject().put("schema", StreamProtocol.SCHEMA).put("role", "host").put("stream_id", streamId)
                .put("app", "test-host").put("accepts", JSONArray(accepts)).put("engine", JSONObject.NULL)
                .put("clock", JSONObject().put("boot", 7)),
        )

        /** The phone's next message, read here: before [startReading]. */
        fun read(): StreamMessage? = reader.next()

        /** From now on a thread reads: pings answered (unless [pongs] is off), the rest kept. */
        fun startReading(): Host {
            Thread {
                try {
                    while (true) {
                        val m = reader.next() ?: break
                        val t2 = nowUs()
                        if (m is StreamMessage.ClockPing) {
                            if (pongs) send(StreamMessage.ClockPong(m.seq, m.t1Ns, t2, nowUs(), 7))
                            received.put(m)
                        } else {
                            received.put(m)
                        }
                    }
                } catch (_: IOException) {
                } finally {
                    ended.countDown()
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

        override fun close() = socket.close()
    }

    private fun session(rec: Recorder, accepts: List<Int> = StreamProtocol.PHONE_ACCEPTS) =
        StreamSession(id, StreamProtocol.phoneHello(id, "test", accepts), { System.nanoTime() }, rec, timing)

    private fun server(): ServerSocket = ServerSocket(0, 4, loopback).also { toClose += it }

    private fun accept(server: ServerSocket): Host {
        server.soTimeout = 5000
        return Host(server.accept()).also { toClose += it }
    }

    private fun connect(port: Int): Host = Host(Socket(loopback, port)).also { toClose += it }

    private fun au(vararg b: Int) = ByteBuffer.wrap(ByteArray(b.size) { b[it].toByte() })

    /** Phone-led: the phone connects to the host and its HELLO goes first. */
    private fun phoneLed(rec: Recorder, accepts: List<Int> = (1..11).toList()): Triple<StreamSession, StreamClient, Host> {
        val server = server()
        val s = session(rec)
        val client = StreamClient(s, "127.0.0.1", server.localPort).start()
        val host = accept(server)
        val hello = host.read() as StreamMessage.Json
        assertEquals(StreamProtocol.HELLO, hello.type)
        assertEquals(id, StreamProtocol.checkHello(hello.text, StreamSide.PHONE, null).streamId)
        host.hello(id, accepts)
        host.startReading()
        assertTrue(rec.connected.poll(5, TimeUnit.SECONDS) != null)
        return Triple(s, client, host)
    }

    @Test
    fun phoneLedTheStreamGoesBothWaysAndTheUserEndsIt() {
        val rec = Recorder()
        val (s, client, host) = phoneLed(rec)
        assertTrue(s.connected)

        s.codecConfig(byteArrayOf(0, 0, 0, 1, 0x40, 1))
        // not a key frame: nothing can be decoded from it yet
        s.frame(1_000, 0, """{"ts_ns":1000000}""", au(0, 0, 0, 1, 2))
        s.frame(34_000, StreamProtocol.FLAG_KEY, """{"ts_ns":34000000,"frame_number":2}""", au(0, 0, 0, 1, 0x26, 9))
        s.frame(67_000, 0, """{"ts_ns":67000000,"frame_number":3}""", au(0, 0, 0, 1, 2, 7))
        assertTrue(s.send(StreamMessage.Imu(longArrayOf(1, 2), intArrayOf(1, 2), floatArrayOf(0f, 1f, 2f, 3f, 4f, 5f))))
        assertTrue(s.send(StreamMessage.Json(StreamProtocol.COMMAND, """{"seq":0,"code":8,"arg":null}""")))

        assertEquals(6, host.next<StreamMessage.CodecConfig>(StreamProtocol.CODEC_CONFIG).data.size)
        assertTrue("a connection begins with a key frame asked", rec.keyFrames >= 1)
        val first = host.next<StreamMessage.Frame>(StreamProtocol.FRAME)
        assertTrue(first.key)
        assertEquals(34_000L, first.ptsUs)
        assertEquals(StreamProtocol.frameTime(first.record), 34_000_000L)
        assertEquals(67_000L, host.next<StreamMessage.Frame>(StreamProtocol.FRAME).ptsUs)
        assertEquals(2, host.next<StreamMessage.Imu>(StreamProtocol.IMU).count)
        assertEquals(8, host.next<StreamMessage.Json>(StreamProtocol.COMMAND).obj().getInt("code"))

        // every pong of its own ping comes back as a CLOCK_DONE, t4 after t1
        val done = host.next<StreamMessage.ClockDone>(StreamProtocol.CLOCK_DONE)
        assertTrue(done.t4Ns >= done.t1Ns)
        assertEquals(7L, done.boot)
        assertTrue(done.t3Us >= done.t2Us)
        val status = host.next<StreamMessage.Json>(StreamProtocol.STATUS).obj()
        assertEquals(1L, status.getLong("frames_dropped"))
        assertEquals(50, status.getJSONObject("device").getInt("battery_pct"))

        // the host's messages reach the app; KEY_FRAME asks the encoder
        val keyFrames = rec.keyFrames
        host.send(StreamMessage.Result(34_000_000L, 2, floatArrayOf(1f, 2f, 3f)))
        host.send(StreamMessage.Cloud(34_000_000L, floatArrayOf(1f, 2f, 3f), byteArrayOf(1)))
        host.json(StreamProtocol.MESSAGES, JSONObject().put("scan", "scanning"))
        host.send(StreamMessage.KeyFrame)
        assertEquals(3, rec.next<StreamMessage.Result>(StreamProtocol.RESULT).floats.size)
        assertEquals(1, rec.next<StreamMessage.Cloud>(StreamProtocol.CLOUD).count)
        assertEquals("scanning", rec.next<StreamMessage.Json>(StreamProtocol.MESSAGES).obj().getString("scan"))
        val until = System.nanoTime() + 5_000_000_000L
        while (rec.keyFrames == keyFrames && System.nanoTime() < until) Thread.sleep(5)
        assertEquals(keyFrames + 1, rec.keyFrames)

        // the user stops: a last STATUS, then END, then the phone's side shut down
        client.stop("user")
        assertEquals("user", rec.closedWhy)
        val last = host.next<StreamMessage.Json>(StreamProtocol.END).obj()
        assertEquals("user", last.getString("reason"))
        assertTrue(host.ended.await(5, TimeUnit.SECONDS))
        assertTrue(rec.lost.isEmpty())
        assertTrue(s.isClosed)
        assertFalse(s.send(StreamMessage.Json(StreamProtocol.STATUS, "{}")))
    }

    @Test
    fun theEnginesConfigurationGoesFirstAtEveryConnection() {
        val rec = Recorder()
        val server = server()
        val s = session(rec)
        s.configure("""{"n":1}""")
        val client = StreamClient(s, "127.0.0.1", server.localPort).start()
        val host = accept(server)
        host.read()
        host.hello(id)
        // queued as the connection begins, before the app can send anything on it
        val first = host.read() as StreamMessage.Json
        assertEquals(StreamProtocol.CONFIG, first.type)
        assertEquals("""{"n":1}""", first.text)
        host.startReading()
        assertTrue(rec.connected.poll(5, TimeUnit.SECONDS) != null)
        // while connected, the newest goes at once
        s.configure("""{"n":2}""")
        assertEquals("""{"n":2}""", host.next<StreamMessage.Json>(StreamProtocol.CONFIG).text)
        client.stop()
    }

    @Test
    fun optionalTypesGoOnlyToAHostThatAcceptsThem() {
        val rec = Recorder()
        val (s, client, host) = phoneLed(rec, accepts = listOf(1, 2, 3, 4, 5, 6, 7, 11))
        assertFalse(s.send(StreamMessage.Still("""{"id":"p1"}""", ByteArray(0))))
        assertFalse(s.send(StreamMessage.Json(StreamProtocol.CONFIG, "{}")))
        assertFalse(s.send(StreamMessage.Json(StreamProtocol.COMMAND, "{}")))
        s.configure("{}")
        assertTrue(s.send(StreamMessage.Json(StreamProtocol.STATUS, "{}")))
        host.next<StreamMessage.Json>(StreamProtocol.STATUS)
        assertNull(host.received.firstOrNull { it.type == StreamProtocol.CONFIG })
        client.stop()
    }

    @Test
    fun aPongThatAnswersNoPingOfThisPhoneIsNotDone() {
        val rec = Recorder()
        val (s, client, host) = phoneLed(rec)
        host.pongs = false
        // the pongs in flight are answered; from here on none
        Thread.sleep(200)
        host.received.clear()
        host.send(StreamMessage.ClockPong(123_456, 42, 1, 2, 7))
        // a pong for a ping that went, with a t1 it did not have
        val ping = host.next<StreamMessage.ClockPing>(StreamProtocol.CLOCK_PING)
        host.send(StreamMessage.ClockPong(ping.seq, ping.t1Ns + 1, 1, 2, 7))
        host.send(StreamMessage.ClockPong(ping.seq, ping.t1Ns, 1, 2, 7))
        val done = host.next<StreamMessage.ClockDone>(StreamProtocol.CLOCK_DONE)
        assertEquals(ping.seq, done.seq)
        assertEquals(ping.t1Ns, done.t1Ns)
        Thread.sleep(100)
        assertNull("one CLOCK_DONE for one ping", host.received.firstOrNull { it.type == StreamProtocol.CLOCK_DONE })
        assertTrue(s.connected)
        client.stop()
    }

    @Test
    fun stillRequestsWaitFourAtMostAndABadIdIsAnsweredAtOnce() {
        val rec = Recorder()
        val (s, client, host) = phoneLed(rec)
        for (n in 1..5) host.json(StreamProtocol.STILL_REQUEST, JSONObject().put("id", "p$n").put("meta", JSONObject()))
        for (n in 1..4) assertEquals("p$n", rec.next<StreamMessage.Json>(StreamProtocol.STILL_REQUEST).obj().getString("id"))
        val busy = JSONObject(host.next<StreamMessage.Still>(StreamProtocol.STILL).json)
        assertEquals("p5", busy.getString("id"))
        assertEquals("busy", busy.getString("error"))
        assertTrue(busy.isNull("ts_ns"))
        // one answered: there is room for one more
        assertTrue(s.send(StreamMessage.Still("""{"id":"p1","error":null}""", byteArrayOf(-1, -40, -1, -39))))
        assertEquals(4, host.next<StreamMessage.Still>(StreamProtocol.STILL).jpeg.size)
        host.json(StreamProtocol.STILL_REQUEST, JSONObject().put("id", "p6"))
        assertEquals("p6", rec.next<StreamMessage.Json>(StreamProtocol.STILL_REQUEST).obj().getString("id"))
        host.json(StreamProtocol.STILL_REQUEST, JSONObject().put("id", "_bad"))
        assertEquals("bad id", JSONObject(host.next<StreamMessage.Still>(StreamProtocol.STILL).json).getString("error"))
        client.stop()
    }

    @Test
    fun theHostEndsTheStream() {
        val rec = Recorder()
        val (s, _, host) = phoneLed(rec)
        host.json(StreamProtocol.HOST_END, JSONObject().put("reason", "done"))
        socketShutdownOutput(host)
        assertTrue(rec.closed.await(5, TimeUnit.SECONDS))
        assertEquals("the host ended the stream: done", rec.closedWhy)
        assertEquals("done", rec.next<StreamMessage.Json>(StreamProtocol.HOST_END).obj().getString("reason"))
        // the phone closes as /stream/close would: its END last
        assertEquals(StreamProtocol.END, host.next<StreamMessage.Json>(StreamProtocol.END).type)
        assertTrue(host.ended.await(5, TimeUnit.SECONDS))
        assertTrue(s.isClosed)
    }

    private fun socketShutdownOutput(host: Host) = host.socket.shutdownOutput()

    @Test
    fun phoneLedALostConnectionIsMadeAgainThenGivenUp() {
        val rec = Recorder()
        val server = server()
        val s = session(rec)
        StreamClient(s, "127.0.0.1", server.localPort).start()
        val first = accept(server)
        first.read()
        first.hello(id)
        assertTrue(rec.connected.poll(5, TimeUnit.SECONDS) != null)
        // the host goes away without END
        first.close()
        assertTrue(rec.lost.poll(5, TimeUnit.SECONDS) != null)
        // and the phone comes again, the same stream
        val second = accept(server)
        val hello = second.read() as StreamMessage.Json
        assertEquals(id, JSONObject(hello.text).getString("stream_id"))
        second.hello(id)
        second.startReading()
        assertTrue(rec.connected.poll(5, TimeUnit.SECONDS) != null)
        assertEquals(2, s.connections)
        // no host at all from now on: given up after giveUpMs
        server.close()
        second.close()
        val started = System.nanoTime()
        assertTrue(rec.closed.await(10, TimeUnit.SECONDS))
        assertTrue((System.nanoTime() - started) / 1_000_000 >= timing.giveUpMs - 200)
        assertTrue(rec.closedWhy!!, rec.closedWhy!!.startsWith("no connection to the host at 127.0.0.1"))
    }

    @Test
    fun phoneLedAHostThatSaysNothingIsLost() {
        val rec = Recorder()
        val (_, client, host) = phoneLed(rec)
        host.pongs = false
        val why = rec.lost.poll(5, TimeUnit.SECONDS)
        assertEquals("nothing came for 1.0 s", why)
        client.stop()
    }

    // ── hosted ─────────────────────────────────────────────────────────────

    private fun hosted(rec: Recorder): HostedStream {
        val h = HostedStream(session(rec), ServerSocket(0, 4, loopback)).start()
        toClose += AutoCloseable { h.close() }
        return h
    }

    @Test
    fun hostedTheHostSpeaksFirstAndAnotherStreamIsRefused() {
        val rec = Recorder()
        val h = hosted(rec)
        val stranger = connect(h.port)
        stranger.hello("aaaaaaaaaaaa")
        val refusal = stranger.read() as StreamMessage.Json
        assertEquals(StreamProtocol.HELLO, refusal.type)
        assertTrue(JSONObject(refusal.text).getString("refused").contains("another stream"))
        assertNull("and the phone closes", stranger.read())

        val host = connect(h.port)
        host.hello(id)
        val hello = host.read() as StreamMessage.Json
        val phone = StreamProtocol.checkHello(hello.text, StreamSide.PHONE, id)
        assertEquals((64..74).toSet(), phone.accepts)
        host.startReading()
        assertTrue(rec.connected.poll(5, TimeUnit.SECONDS) != null)
        host.next<StreamMessage.ClockPing>(StreamProtocol.CLOCK_PING)
        h.close("closed")
        assertEquals("closed", host.next<StreamMessage.Json>(StreamProtocol.END).obj().getString("reason"))
        assertTrue(h.session.isClosed)
    }

    @Test
    fun aHandshakeUnderWayWhenTheStreamEndsIsClosedWithIt() {
        val rec = Recorder()
        val h = hosted(rec)
        val peer = Socket(loopback, h.port).also { toClose += it }
        // a HELLO of 1000 bytes, a byte at a time: no read waits long enough to time out
        val out = peer.getOutputStream()
        out.write(byteArrayOf(0xE8.toByte(), 0x03, 0, 0, StreamProtocol.HOST_HELLO.toByte()))
        out.flush()
        Thread {
            try {
                repeat(990) {
                    out.write(' '.code)
                    out.flush()
                    Thread.sleep(50)
                }
            } catch (_: Exception) {
            }
        }.apply { isDaemon = true }.start()
        Thread.sleep(200)
        h.close("closed")
        // its connection goes with the stream, not once its HELLO is done
        peer.soTimeout = 1500
        val closed = try {
            peer.getInputStream().read() == -1
        } catch (_: java.net.SocketTimeoutException) {
            false
        } catch (_: IOException) {
            true
        }
        assertTrue("the handshake's connection is closed", closed)
    }

    @Test
    fun aStillAnsweredWhileNoHostIsConnectedNoLongerWaits() {
        val rec = Recorder()
        val h = hosted(rec)
        val first = connect(h.port)
        first.hello(id)
        first.read()
        first.startReading()
        assertTrue(rec.connected.poll(5, TimeUnit.SECONDS) != null)
        for (n in 1..4) first.json(StreamProtocol.STILL_REQUEST, JSONObject().put("id", "p$n"))
        for (n in 1..4) rec.next<StreamMessage.Json>(StreamProtocol.STILL_REQUEST)
        // the host goes before the stills are taken: they cannot be sent, and they answer their requests all the same
        first.close()
        assertTrue(rec.lost.poll(5, TimeUnit.SECONDS) != null)
        for (n in 1..4) assertFalse(h.session.send(StreamMessage.Still("""{"id":"p$n","error":"no host"}""", ByteArray(0))))
        val second = connect(h.port)
        second.hello(id)
        second.read()
        second.startReading()
        assertTrue(rec.connected.poll(5, TimeUnit.SECONDS) != null)
        for (n in 5..8) second.json(StreamProtocol.STILL_REQUEST, JSONObject().put("id", "p$n"))
        for (n in 5..8) assertEquals("p$n", rec.next<StreamMessage.Json>(StreamProtocol.STILL_REQUEST).obj().getString("id"))
        Thread.sleep(100)
        assertNull("none answered busy", second.received.firstOrNull { it.type == StreamProtocol.STILL })
    }

    @Test
    fun hostedASecondHostIsRefusedWhileTheFirstIsHeardAndTakesOverWhenItIsSilent() {
        val rec = Recorder()
        val h = hosted(rec)
        val first = connect(h.port)
        first.hello(id)
        first.read()
        first.startReading()
        assertTrue(rec.connected.poll(5, TimeUnit.SECONDS) != null)

        // the first answers every ping: it is heard
        val second = connect(h.port)
        second.hello(id)
        val refusal = second.read() as StreamMessage.Json
        assertTrue(JSONObject(refusal.text).getString("refused").contains("another host"))

        // the first goes quiet (a Wi-Fi drop leaves its connection half open): after takeoverMs the next takes its place
        first.pongs = false
        Thread.sleep(timing.takeoverMs + 150)
        val third = connect(h.port)
        third.hello(id)
        assertEquals(StreamProtocol.HELLO, third.read()!!.type)
        third.startReading()
        assertTrue(rec.connected.poll(5, TimeUnit.SECONDS) != null)
        assertTrue("the first is closed", first.ended.await(5, TimeUnit.SECONDS))
        assertEquals("a new connection took its place", rec.lost.poll(5, TimeUnit.SECONDS))
        assertEquals(2, h.session.connections)
        assertTrue(h.session.connected)
        third.next<StreamMessage.ClockPing>(StreamProtocol.CLOCK_PING)
    }

    @Test
    fun hostedAStreamWithNoHostIsGivenUpWithoutEnd() {
        val rec = Recorder()
        val listening = ServerSocket(0, 4, loopback)
        val h = HostedStream(session(rec), listening).start()
        toClose += AutoCloseable { h.close() }
        val host = connect(h.port)
        host.hello(id)
        host.read()
        host.pongs = false
        host.startReading()
        assertTrue(rec.connected.poll(5, TimeUnit.SECONDS) != null)
        // silent: lost after silentMs, then no host for giveUpMs
        assertTrue(rec.lost.poll(5, TimeUnit.SECONDS) != null)
        assertTrue(rec.closed.await(10, TimeUnit.SECONDS))
        assertEquals("no host for 2.0 s", rec.closedWhy)
        assertTrue(host.ended.await(5, TimeUnit.SECONDS))
        assertNull("given up: no END", host.received.firstOrNull { it.type == StreamProtocol.END })
        // and the port is closed: asked of the socket itself, since a connection to the
        // freed port may reach another test's listener or, on Linux, connect to itself
        assertTrue("still listening", listening.isClosed)
    }

    @Test
    fun theHostsAddressIsOnTheLocalNetwork() {
        assertEquals("192.168.0.215" to 8090, StreamClient.parse("192.168.0.215"))
        assertEquals("10.0.0.2" to 9000, StreamClient.parse(" 10.0.0.2:9000 "))
        assertEquals("scanner-pc.local" to 8090, StreamClient.parse("scanner-pc.local"))
        for (bad in listOf("8.8.8.8", "example.com:8090", "192.168.0.2:0", "192.168.0.2:65536", "192.168.0.2:", "192.168.0.2:x", "")) {
            assertNull(bad, StreamClient.parse(bad))
        }
        // the engine on a PC with no good address (AppSettings.engineAt's ("", 0)): refused before anything is set up for it
        assertEquals("no PC address is set", StreamClient.refusal("", 0))
        assertEquals("8.8.8.8 is not a host on the local network", StreamClient.refusal("8.8.8.8", 8090))
        assertNull(StreamClient.refusal("192.168.0.215", 8090))
        try {
            StreamClient(session(Recorder()).also { toClose += AutoCloseable { it.abandon("test") } }, "8.8.8.8", 8090)
            throw AssertionError("a public address taken")
        } catch (_: IllegalArgumentException) {
        }
    }

    @Test
    fun aLocalNameResolvesOnlyToALocalAddress() {
        val rec = Recorder()
        val s = session(rec)
        toClose += AutoCloseable { s.abandon("test") }
        val tried = LinkedBlockingQueue<String>()
        StreamClient(
            s, "scanner.local", 9,
            resolve = { arrayOf(InetAddress.getByName("8.8.8.8")) },
            connect = { a, _ -> tried.put(a.toString()); throw IOException("no") },
        ).start()
        Thread.sleep(300)
        assertTrue("a public answer is not connected to: $tried", tried.isEmpty())
    }
}
