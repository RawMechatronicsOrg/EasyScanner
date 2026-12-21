package com.rawmechatronics.easyscanner

import java.io.IOException
import java.net.ServerSocket
import java.net.SocketException
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

/**
 * The hosted side of a stream (`docs/STREAM.md`, "Hosted"): the phone
 * listens on [server], the port `POST /stream/open` names, and the host
 * connects and speaks first, with the `stream_id` the open gave. One host at
 * a time: a second connection is refused unless the first has been silent
 * for [StreamTiming.takeoverMs], and then takes its place, so a connection
 * left half-open by a Wi-Fi drop does not lock the stream. A host that lost
 * its connection connects again with the same `stream_id`. A stream with no
 * host connected for [StreamTiming.giveUpMs] is closed as `/stream/close`
 * closes it, without `END`. The socket closes with the stream. At most
 * [MAX_HANDSHAKES] connections wait for their `HELLO` at once (each for
 * [StreamTiming.helloWaitMs] at most); one more is closed as it comes, so
 * peers that connect and say nothing hold no more than that.
 */
class HostedStream(val session: StreamSession, private val server: ServerSocket) {
    @Volatile private var lastHostNs = System.nanoTime()
    /** Connections whose `HELLO`s are not over. */
    private val handshakes = AtomicInteger()

    /** The port the host connects to. */
    val port: Int get() = server.localPort

    /** Starts listening; returns this. */
    fun start(): HostedStream {
        session.closeHooks += { closeServer() }
        Thread({ accept() }, "stream-accept").apply { isDaemon = true }.start()
        Thread({ watch() }, "stream-idle").apply { isDaemon = true }.start()
        return this
    }

    /** `POST /stream/close`: what waits goes, then `END`; the stream is closed when this returns. */
    fun close(reason: String = "") {
        session.end(reason)
        closeServer()
    }

    private fun accept() {
        while (!session.isClosed) {
            val socket = try {
                server.accept()
            } catch (_: SocketException) {
                break
            } catch (_: IOException) {
                continue
            }
            if (handshakes.incrementAndGet() > MAX_HANDSHAKES) {
                handshakes.decrementAndGet()
                try {
                    socket.close()
                } catch (_: IOException) {
                }
                continue
            }
            val shaken = AtomicBoolean(false)
            val over = { if (shaken.compareAndSet(false, true)) handshakes.decrementAndGet() }
            // the HELLO and the connection on a thread of their own: a host that says nothing holds up no other
            Thread({
                try {
                    session.serve(socket, opener = false, shaken = over)
                } finally {
                    over()
                }
            }, "stream-read").apply { isDaemon = true }.start()
        }
    }

    /** The stream with no host for [StreamTiming.giveUpMs] is given up. */
    private fun watch() {
        val step = (session.timing.giveUpMs / 20).coerceIn(10L, 250L)
        while (!session.awaitClosed(step)) {
            val now = System.nanoTime()
            if (session.connected) {
                lastHostNs = now
            } else if (now - lastHostNs >= session.timing.giveUpMs * 1_000_000L) {
                session.abandon("no host for ${session.timing.giveUpMs / 1000.0} s")
                break
            }
        }
    }

    private fun closeServer() {
        try {
            server.close()
        } catch (_: IOException) {
        }
    }

    companion object {
        /** Connections that may wait for their `HELLO` at once: the host's, its next after a drop, and two to spare. */
        const val MAX_HANDSHAKES = 4
    }
}
