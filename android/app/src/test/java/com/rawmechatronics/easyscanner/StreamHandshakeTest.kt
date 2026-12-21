package com.rawmechatronics.easyscanner

import org.json.JSONArray
import org.json.JSONObject
import org.junit.After
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.IOException
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.ServerSocket
import java.net.Socket
import java.net.SocketTimeoutException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.CopyOnWriteArrayList

/**
 * What a peer on the network can make the phone hold before it has said
 * who it is (`docs/STREAM.md`, "The connection"): a `HELLO` is read only up
 * to [StreamProtocol.MAX_HELLO_LENGTH], the `HELLO`s are over within
 * [StreamTiming.helloWaitMs] however slowly the bytes come, and at most
 * [HostedStream.MAX_HANDSHAKES] connections wait for theirs at once.
 */
class StreamHandshakeTest {
    private val loopback: InetAddress = InetAddress.getLoopbackAddress()
    private val id = "5f1c2a9e0b7d"
    private val toClose = CopyOnWriteArrayList<AutoCloseable>()

    @After
    fun tearDown() {
        for (c in toClose.reversed()) {
            try {
                c.close()
            } catch (_: Exception) {
            }
        }
    }

    private fun stream(helloWaitMs: Int): HostedStream {
        val timing = StreamTiming(helloWaitMs = helloWaitMs, silentMs = 5000, giveUpMs = 60_000, closeWaitMs = 500)
        val s = StreamSession(id, StreamProtocol.phoneHello(id, "test"), System::nanoTime, object : StreamListener {}, timing)
        toClose += AutoCloseable { s.abandon("the test ended") }
        return HostedStream(s, ServerSocket(0, 16, loopback)).start()
    }

    private fun connect(port: Int) = Socket().apply {
        connect(InetSocketAddress(loopback, port), 2000)
        soTimeout = 10_000
    }.also { toClose += it }

    /** How long, ms, until the phone closed [s]: its reads end. */
    private fun closedAfter(s: Socket): Long {
        s.soTimeout = 10_000
        val t0 = System.nanoTime()
        try {
            while (s.getInputStream().read() >= 0) Unit
        } catch (e: SocketTimeoutException) {
            fail("the phone did not close the connection")
        } catch (_: IOException) {
        }
        return (System.nanoTime() - t0) / 1_000_000L
    }

    /** [s] is still open: a read waits rather than ends. */
    private fun stillOpen(s: Socket) {
        s.soTimeout = 200
        try {
            val b = s.getInputStream().read()
            fail("the connection ended ($b)")
        } catch (_: SocketTimeoutException) {
        }
    }

    @Test
    fun aHelloAnnouncedLongerThanAHelloIsRefusedBeforeItsBytesCome() {
        val h = stream(helloWaitMs = 3000)
        val s = connect(h.port)
        // the head of a 1 MiB HELLO, and nothing of it
        s.getOutputStream().write(ByteBuffer.allocate(5).order(ByteOrder.LITTLE_ENDIAN).putInt(1 shl 20).put(StreamProtocol.HOST_HELLO.toByte()).array())
        s.getOutputStream().flush()
        val ms = closedAfter(s)
        assertTrue("closed after $ms ms", ms < 1500)
    }

    @Test
    fun aHelloThatComesAByteAtATimeIsClosedAtTheDeadline() {
        val h = stream(helloWaitMs = 600)
        val s = connect(h.port)
        val hello = StreamProtocol.json(
            StreamProtocol.HOST_HELLO,
            JSONObject().put("schema", StreamProtocol.SCHEMA).put("role", "host").put("stream_id", id)
                .put("accepts", JSONArray((1..11).toList())).toString(),
        )
        // each byte well within a read's own timeout: only the deadline over the whole HELLO stops it
        Thread {
            try {
                for (b in hello) {
                    s.getOutputStream().write(b.toInt())
                    s.getOutputStream().flush()
                    Thread.sleep(150)
                }
            } catch (_: Exception) {
            }
        }.apply { isDaemon = true }.start()
        val ms = closedAfter(s)
        assertTrue("closed after $ms ms", ms in 400..2500)
    }

    @Test
    fun atMostFourConnectionsWaitForTheirHello() {
        val h = stream(helloWaitMs = 1500)
        val waiting = (1..HostedStream.MAX_HANDSHAKES).map { connect(h.port) }
        Thread.sleep(150)
        // one more is closed as it comes
        val extra = connect(h.port)
        val ms = closedAfter(extra)
        assertTrue("closed after $ms ms", ms < 1000)
        for (w in waiting) stillOpen(w)
        // once theirs are over, a new one waits for its HELLO again
        for (w in waiting) closedAfter(w)
        Thread.sleep(100)
        stillOpen(connect(h.port))
    }
}
