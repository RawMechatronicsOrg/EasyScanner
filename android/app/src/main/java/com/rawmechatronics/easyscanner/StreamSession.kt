package com.rawmechatronics.easyscanner

import org.json.JSONObject
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.EOFException
import java.io.IOException
import java.io.OutputStream
import java.net.Socket
import java.net.SocketTimeoutException
import java.nio.ByteBuffer
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.ScheduledExecutorService
import java.util.concurrent.TimeUnit

/*
 * The phone's side of one stream (`docs/STREAM.md`), across its
 * connections: the `HELLO`s either way, the send queue and its one writer,
 * the clock pings and `STATUS` beat, the pongs turned into `CLOCK_DONE`, the
 * host's messages handed on, the takeover of a silent connection, and the
 * end. The transports open the connections: [HostedStream] listens for the
 * host (hosted), [StreamClient] connects to it (phone-led). No camera, no
 * encoder and no engine here: the app feeds [StreamSession.frame] and the
 * rest, and draws what [StreamListener.message] gives. No Android classes:
 * all of this runs in JVM tests.
 */

/** The times of a stream's life (`docs/STREAM.md`); tests shorten them. */
data class StreamTiming(
    /** The opener's `HELLO` must come within this of the connection, and the answer at once. */
    val helloWaitMs: Int = 2000,
    /** A connection that brings nothing for this long is lost. */
    val silentMs: Int = 5000,
    /** A new connection takes the place of one silent this long; before, it is refused. */
    val takeoverMs: Long = 2000,
    /** No connection for this long and the stream ends. */
    val giveUpMs: Long = 60_000,
    /** Phone-led: the phone connects again this often. */
    val reconnectMs: Long = 1000,
    /** At the end: how long the writer may take to send what waits, and the host to close its side after it. */
    val closeWaitMs: Long = 2000,
    val connectTimeoutMs: Int = 2000,
    /** After both `HELLO`s, this many pings [pingBurstMs] apart, then one every [pingPeriodMs]. */
    val pingBurst: Int = 20,
    val pingBurstMs: Long = 25,
    val pingPeriodMs: Long = 100,
    /** A ping without its pong within this is forgotten. */
    val pongWaitMs: Long = 1000,
    val statusPeriodMs: Long = 1000,
    val maxQueuedVideoUs: Long = StreamQueue.MAX_QUEUED_VIDEO_US,
)

/** What a stream hands the app, on the stream's threads: each call returns at once. */
interface StreamListener {
    /** A host is in: both `HELLO`s done. */
    fun connected(host: StreamHello) {}

    /** The encoder is to give a key frame next: a connection began, frames were dropped, or the host asked. */
    fun keyFrame() {}

    /**
     * A host's message for the app: `RESULT`, `CLOUD`, `STILL_REQUEST` (at
     * most [StreamSession.MAX_STILL_REQUESTS] waiting: more are answered
     * `busy` here), `COMMAND_ANSWER`, `MESSAGES`, `CALIBRATION`,
     * `HOST_STATUS`, and the host's `END` before the stream closes.
     */
    fun message(m: StreamMessage) {}

    /** The connection is gone; the stream waits for the next one. */
    fun lost(why: String) {}

    /** The stream is over: ended by either side, or given up. The last call. */
    fun closed(why: String) {}

    /** The `STATUS` to send now: [counters] with the app's own keys added (`docs/STREAM.md`, "STATUS"). */
    fun status(counters: JSONObject): JSONObject = counters
}

/**
 * One stream of the phone. [hello] makes its `HELLO`
 * ([StreamProtocol.phoneHello]) for each connection, so what it says (the
 * calibration files) is as it is then; [clock] the camera clock (the pings'
 * `t1_ns`, the pongs' `t4_ns`). Its writer and its beat run from
 * construction until it is [end]ed or [abandon]ed.
 */
class StreamSession(
    val streamId: String,
    private val hello: () -> String,
    private val clock: () -> Long,
    private val listener: StreamListener,
    val timing: StreamTiming = StreamTiming(),
) {
    /** A stream whose `HELLO` is [hello] for every connection. */
    constructor(streamId: String, hello: String, clock: () -> Long, listener: StreamListener, timing: StreamTiming = StreamTiming()) :
        this(streamId, { hello }, clock, listener, timing)

    val queue = StreamQueue(timing.maxQueuedVideoUs)

    private val lock = Object()
    @Volatile private var current: Conn? = null
    @Volatile private var closing = false
    private val closedLatch = CountDownLatch(1)
    private val writerDone = CountDownLatch(1)
    /** The newest codec configuration, as a message: sent again at the start of every connection. */
    @Volatile private var config: ByteArray? = null
    /** The engine's newest configuration ([configure]); under [lock]. */
    private var engineConfig: StreamMessage.Json? = null
    /** Pings written and not yet answered: `seq` to `t1_ns`. */
    private val pending = ConcurrentHashMap<Long, Long>()
    /** `STILL_REQUEST` ids the app has not answered yet. */
    private val stillsAsked = LinkedHashSet<String>()
    /** When each `RESULT` of the last second came, `System.nanoTime`. */
    private val resultTimes = ArrayDeque<Long>()
    private var pingSeq = 0L
    private val beat: ScheduledExecutorService = Executors.newSingleThreadScheduledExecutor { r -> Thread(r, "stream-beat").apply { isDaemon = true } }
    /** Connections whose `HELLO`s are not over: the stream's end closes them, as their deadline goes with the beat. */
    private val shaking = ConcurrentHashMap.newKeySet<Conn>()
    internal val closeHooks = CopyOnWriteArrayList<() -> Unit>()

    /** Why the stream closed; null while it is open. */
    @Volatile var closedWhy: String? = null
        private set

    /** Connections that got as far as both `HELLO`s. */
    @Volatile var connections = 0
        private set

    init {
        Thread({ write() }, "stream-write").apply { isDaemon = true }.start()
        beat.scheduleAtFixedRate({ tick() }, timing.pingBurstMs, timing.pingBurstMs, TimeUnit.MILLISECONDS)
    }

    val connected: Boolean get() = current?.active == true

    val isClosed: Boolean get() = closedWhy != null

    /** The host of the connection now; null without one. */
    val host: StreamHello? get() = current?.takeIf { it.active }?.host

    /** Waits up to [timeoutMs] for the stream to close; true when it has. */
    fun awaitClosed(timeoutMs: Long): Boolean = closedLatch.await(timeoutMs, TimeUnit.MILLISECONDS)

    // ── what the app sends ──────────────────────────────────────────────────

    /**
     * One encoder output, [accessUnit] from its position to its limit (not
     * consumed), with its frame's [record]. Queued only while a host is
     * connected; the encoder is asked for a key frame ([StreamListener.keyFrame])
     * when the queue dropped video, or the frame is too large to send.
     */
    fun frame(ptsUs: Long, flags: Int, record: String, accessUnit: ByteBuffer) {
        if (!connected) return
        val message = try {
            StreamProtocol.frame(ptsUs, flags, record, accessUnit)
        } catch (_: IllegalArgumentException) {
            // more than a message holds: the host would end the connection over it
            if (queue.lost()) listener.keyFrame()
            return
        }
        if (queue.video(ptsUs, flags and StreamProtocol.FLAG_KEY != 0, message)) listener.keyFrame()
    }

    /** The encoder's codec configuration: sent now, and again at the start of every connection. */
    fun codecConfig(data: ByteArray) {
        val m = StreamProtocol.encode(StreamMessage.CodecConfig(data))
        config = m
        if (connected) queue.other(m)
    }

    /**
     * The engine's configuration (`CONFIG`, phone-led): queued now for the
     * host that is connected, and at the start of every connection before
     * anything the app sends, so the commands after it run on it. The newest
     * replaces the one before; a host that does not accept `CONFIG` gets none.
     */
    fun configure(json: String) {
        val m = StreamMessage.Json(StreamProtocol.CONFIG, json)
        synchronized(lock) {
            engineConfig = m
            // a connection that begins after this queues it itself, before it is active
            val c = current?.takeIf { it.active } ?: return
            if (c.host.mayReceive(StreamProtocol.CONFIG)) queue.other(StreamProtocol.encode(m))
        }
    }

    /**
     * One of the phone's other messages (`IMU`, `STATUS`, `STILL`,
     * `CONFIG`, `COMMAND`): queued for the host that is connected, never
     * dropped. False when there is none, or it does not accept the type. A
     * `STILL` answers its `STILL_REQUEST` either way: the request no longer
     * waits.
     */
    fun send(m: StreamMessage): Boolean {
        require(m.type in setOf(StreamProtocol.IMU, StreamProtocol.STATUS, StreamProtocol.STILL, StreamProtocol.CONFIG, StreamProtocol.COMMAND)) {
            "${StreamProtocol.name(m.type)} is the stream's own to send"
        }
        if (m is StreamMessage.Still) {
            val id = try {
                JSONObject(m.json).optString("id")
            } catch (_: Exception) {
                ""
            }
            synchronized(stillsAsked) { stillsAsked.remove(id) }
        }
        val h = host ?: return false
        if (!h.mayReceive(m.type)) return false
        queue.other(StreamProtocol.encode(m))
        return true
    }

    /** The counters of `STATUS` (`docs/STREAM.md`) the stream keeps; the app adds the rest in [StreamListener.status]. */
    fun counters(): JSONObject = JSONObject()
        .put("frames_encoded", queue.framesEncoded).put("frames_sent", queue.framesSent)
        .put("frames_dropped", queue.framesDropped).put("key_frames_asked", queue.keyFramesAsked)
        .put("queue_ms", queue.queueMs).put("bytes_sent", queue.bytesSent)
        .put("stills_sent", queue.stillsSent).put("results", resultsLastSecond())

    /**
     * The phone ends the stream on purpose (`/stream/close`, or the user
     * stopped): what waits goes, then a last `STATUS` and `END` with
     * [reason]; its side of the connection is shut down and, once the host
     * has closed its own or [StreamTiming.closeWaitMs] have passed, the
     * connection is closed. Returns when the stream is closed.
     */
    fun end(reason: String = "") = finish(reason, reason, sendEnd = true)

    /** The stream is given up: closed now, without `END`, and [why] is what [StreamListener.closed] says. */
    fun abandon(why: String) = finish(why, why, sendEnd = false)

    // ── one connection, run by a transport ─────────────────────────────────

    /** A connection of this stream. */
    private inner class Conn(val socket: Socket) {
        lateinit var host: StreamHello
        lateinit var out: OutputStream
        @Volatile var active = false
        /** It got as far as both `HELLO`s: its end is a loss the app hears of. */
        @Volatile var began = false
        @Volatile var over = false
        @Volatile var epoch = -1L
        @Volatile var heardNs = System.nanoTime()
        @Volatile var hostEnd: String? = null
        /** Why this side dropped it, when it did. */
        @Volatile var droppedWhy: String? = null
        /** Its `HELLO`s are over, either way: the deadline no longer closes it. */
        var helloOver = false
        /** The ping beat of this connection: pings of the burst left, when the next ping and status go. */
        var burstLeft = timing.pingBurst
        var nextPingNs = 0L
        var nextStatusNs = 0L
        val readerDone = CountDownLatch(1)

        /** Its host has not been heard for [StreamTiming.takeoverMs]: a new connection may take its place. */
        val stale: Boolean get() = active && System.nanoTime() - heardNs >= timing.takeoverMs * 1_000_000L
    }

    /**
     * Runs one connection on the calling thread until it ends: the `HELLO`s
     * ([opener]: this side's first, else the host's first, and then the
     * takeover rule: a connection whose host is still heard is not
     * replaced), then the host's messages. [shaken] hears once the `HELLO`s
     * are over, either way. Returns null when the stream ended on purpose,
     * else why the connection is over. Never throws.
     */
    internal fun serve(socket: Socket, opener: Boolean, shaken: () -> Unit = {}): String? {
        val c = Conn(socket)
        var why: String? = null
        try {
            val reader = try {
                handshake(c, opener)
            } finally {
                shaken()
            }
            begin(c)
            socket.soTimeout = timing.silentMs
            while (true) {
                val m = reader.next() ?: break
                c.heardNs = System.nanoTime()
                received(c, m)
            }
            if (c.hostEnd == null && !closing) why = "the host closed the connection without END"
        } catch (_: SocketTimeoutException) {
            why = if (c.began) "nothing came for ${timing.silentMs / 1000.0} s" else "no HELLO within ${timing.helloWaitMs} ms"
        } catch (e: StreamRefused) {
            why = "the host refused: ${e.message}"
        } catch (e: StreamRefusal) {
            why = "refused the host: ${e.message}"
        } catch (e: IOException) {
            why = e.message ?: e.javaClass.simpleName
        } catch (e: RuntimeException) {
            // never the end of the app: on Android a thread that throws takes the process with it
            why = "${e.javaClass.simpleName}: ${e.message}"
        }
        c.readerDone.countDown()
        val ended = c.hostEnd
        return when {
            ended != null -> {
                // the host is done: the phone ends the stream as /stream/close would
                finish("host", "the host ended the stream: $ended", sendEnd = true)
                null
            }
            closing -> {
                drop(c)
                null
            }
            else -> {
                drop(c)
                val lostWhy = c.droppedWhy ?: why ?: "lost"
                if (c.began) listener.lost(lostWhy)
                lostWhy
            }
        }
    }

    /**
     * The `HELLO`s, within [StreamTiming.helloWaitMs] in all: a host that
     * sends its `HELLO` a byte at a time is closed at the deadline as one
     * that sends nothing, and its first message is read only up to
     * [StreamProtocol.MAX_HELLO_LENGTH].
     */
    private fun handshake(c: Conn, opener: Boolean): StreamReader {
        // in the set before the deadline is asked for: an end after this closes it, whether or not the deadline was taken
        shaking += c
        val deadline = try {
            beat.schedule(Runnable {
                synchronized(c) {
                    if (!c.helloOver) {
                        c.droppedWhy = "no HELLO within ${timing.helloWaitMs} ms"
                        closeSocket(c)
                    }
                }
            }, timing.helloWaitMs.toLong(), TimeUnit.MILLISECONDS)
        } catch (_: RejectedExecutionException) {
            // the stream is closing: the connection goes with it
            closeSocket(c)
            null
        }
        try {
            return hello(c, opener)
        } finally {
            synchronized(c) { c.helloOver = true }
            deadline?.cancel(false)
            shaking -= c
        }
    }

    private fun hello(c: Conn, opener: Boolean): StreamReader {
        val s = c.socket
        s.tcpNoDelay = true
        s.sendBufferSize = SEND_BUFFER_BYTES
        s.soTimeout = timing.helloWaitMs
        val reader = StreamReader(BufferedInputStream(s.getInputStream()), StreamSide.HOST)
        val out = BufferedOutputStream(s.getOutputStream(), 64 * 1024)
        c.out = out
        fun say(text: String) {
            out.write(StreamProtocol.json(StreamProtocol.HELLO, text))
            out.flush()
        }
        if (opener) say(hello())
        val first = reader.next(StreamProtocol.MAX_HELLO_LENGTH) ?: throw EOFException("the connection ended before the host's HELLO")
        if (first !is StreamMessage.Json || first.type != StreamProtocol.HOST_HELLO) {
            throw StreamProtocolException("the host's first message is ${StreamProtocol.name(first.type)}, not HELLO")
        }
        if (opener) {
            c.host = StreamProtocol.checkHello(first.text, StreamSide.HOST, streamId)
            return reader
        }
        val refusal = try {
            c.host = StreamProtocol.checkHello(first.text, StreamSide.HOST, streamId)
            synchronized(lock) {
                val old = current
                when {
                    closing -> "the stream is closing"
                    old != null && old.active && !old.stale -> "another host is connected to this stream"
                    else -> null
                }
            }
        } catch (e: StreamRefusal) {
            e.message ?: "refused"
        }
        if (refusal != null) {
            try {
                say(StreamProtocol.refusal(StreamSide.PHONE, refusal))
            } catch (_: IOException) {
            }
            throw StreamRefusal(refusal)
        }
        say(hello())
        return reader
    }

    /** Both `HELLO`s are done: [c] is the stream's connection, from a key frame on. */
    private fun begin(c: Conn) {
        synchronized(lock) {
            if (closing) throw IOException("the stream is closing")
            current?.let {
                if (it !== c) {
                    it.droppedWhy = "a new connection took its place"
                    drop(it)
                }
            }
            current = c
            c.epoch = queue.reset()
            config?.let { queue.other(it) }
            // the engine's configuration before the connection is active: nothing of the app's goes ahead of it
            engineConfig?.takeIf { c.host.mayReceive(StreamProtocol.CONFIG) }?.let { queue.other(StreamProtocol.encode(it)) }
            pending.clear()
            val now = System.nanoTime()
            c.nextPingNs = now
            c.nextStatusNs = now + timing.statusPeriodMs * 1_000_000L
            c.active = true
            c.began = true
            connections++
        }
        listener.connected(c.host)
        queue.keyFrameAsked()
        listener.keyFrame()
    }

    private fun received(c: Conn, m: StreamMessage) {
        when (m) {
            is StreamMessage.ClockPong -> {
                val t4 = clock()
                // only an answer to a ping of this phone's, within its time
                if (pending.remove(m.seq, m.t1Ns)) {
                    queue.other(StreamProtocol.encode(StreamMessage.ClockDone(m.seq, m.t1Ns, m.t2Us, m.t3Us, t4, m.boot)))
                }
            }
            StreamMessage.KeyFrame -> {
                queue.keyFrameAsked()
                listener.keyFrame()
            }
            is StreamMessage.Json -> when (m.type) {
                // a second HELLO says nothing new
                StreamProtocol.HOST_HELLO -> Unit
                StreamProtocol.HOST_END -> {
                    c.hostEnd = try {
                        m.obj().optString("reason")
                    } catch (_: Exception) {
                        ""
                    }
                    listener.message(m)
                }
                StreamProtocol.STILL_REQUEST -> stillRequested(m)
                else -> listener.message(m)
            }
            is StreamMessage.Result -> {
                val now = System.nanoTime()
                synchronized(resultTimes) {
                    resultTimes.addLast(now)
                    while (resultTimes.isNotEmpty() && now - resultTimes.first() > 1_000_000_000L) resultTimes.removeFirst()
                }
                listener.message(m)
            }
            else -> listener.message(m)
        }
    }

    /**
     * At most [MAX_STILL_REQUESTS] wait, for the app or as a `STILL` not yet
     * written (a still is never dropped: a host asking faster than the link
     * carries them would grow the queue without end); one more, or one
     * without a good `id`, is answered at once.
     */
    private fun stillRequested(m: StreamMessage.Json) {
        val id = try {
            m.obj().opt("id") as? String
        } catch (_: Exception) {
            null
        }
        val error = when {
            id == null || !StreamProtocol.validId(id) -> "bad id"
            else -> synchronized(stillsAsked) {
                if (stillsAsked.size + queue.stillsWaiting >= MAX_STILL_REQUESTS) "busy" else null.also { stillsAsked += id }
            }
        }
        if (error == null) {
            listener.message(m)
            return
        }
        if (host?.mayReceive(StreamProtocol.STILL) != true) return
        val o = JSONObject().put("id", id ?: JSONObject.NULL)
        for (k in listOf("ts_ns", "w", "h", "bytes", "sha256", "exposure_ns", "iso", "focus_diopters", "physical_id", "paired")) o.put(k, JSONObject.NULL)
        o.put("same_request", true).put("error", error)
        queue.other(StreamProtocol.encode(StreamMessage.Still(o.toString(), ByteArray(0))))
    }

    /** [c] is over: its socket closed; what waits for it is lost. */
    private fun drop(c: Conn) {
        synchronized(lock) {
            if (c.over) return
            c.over = true
            c.active = false
            if (current === c) {
                current = null
                queue.reset()
            }
        }
        try {
            c.socket.close()
        } catch (_: IOException) {
        }
    }

    // ── the writer and the beat ────────────────────────────────────────────

    /**
     * The stream's one writer: the queue to the socket of the connection
     * that is in, flushed whenever the queue is empty and after each ping;
     * only what was queued for a connection goes to it. Each ping's `t1_ns`
     * is stamped just before it is written, and so is a `FRAME`'s `sent_ns`
     * where its record has the room ([StreamProtocol.stampSent]).
     */
    private fun write() {
        try {
            while (true) {
                val item = queue.take(WRITER_WAIT_MS)
                val c = current?.takeIf { it.active && !it.over }
                if (item == null) {
                    if (queue.drained) {
                        // the stream ends: what was queued is out; the host reads to the end of it
                        c?.let { lastWrite(it) }
                        break
                    }
                    if (closedLatch.count == 0L) break
                    c?.let { flush(it) }
                    continue
                }
                if (c == null || item.epoch != c.epoch) {
                    queue.discarded(item)
                    continue
                }
                try {
                    if (item.ping) {
                        val t1 = clock()
                        StreamProtocol.stampPing(item.bytes, t1)
                        pending[StreamProtocol.pingSeq(item.bytes)] = t1
                    } else if (item.frame) {
                        // a record with the phone's times says when it went (docs/STREAM.md, "FRAME")
                        StreamProtocol.stampSent(item.bytes, clock())
                    }
                    c.out.write(item.bytes)
                    if (item.ping || queue.size == 0) c.out.flush()
                    queue.sent(item)
                } catch (_: IOException) {
                    // the host went away: its reader finds out and reports it
                    closeSocket(c)
                }
            }
        } catch (_: RuntimeException) {
        } finally {
            writerDone.countDown()
        }
    }

    private fun flush(c: Conn) {
        try {
            c.out.flush()
        } catch (_: IOException) {
            closeSocket(c)
        }
    }

    private fun lastWrite(c: Conn) {
        try {
            c.out.flush()
            c.socket.shutdownOutput()
        } catch (_: IOException) {
            closeSocket(c)
        }
    }

    private fun closeSocket(c: Conn) {
        try {
            c.socket.close()
        } catch (_: IOException) {
        }
    }

    /** The beat: the pings (a burst after the `HELLO`s, then about ten a second), the status, the pings that went unanswered. */
    private fun tick() {
        try {
            val c = current?.takeIf { it.active } ?: return
            val now = System.nanoTime()
            if (now >= c.nextPingNs) {
                if (c.burstLeft > 0) c.burstLeft--
                c.nextPingNs = now + (if (c.burstLeft > 0) timing.pingBurstMs else timing.pingPeriodMs) * 1_000_000L
                queue.ping(StreamProtocol.clockPing(pingSeq++ and 0xFFFF_FFFFL))
            }
            if (now >= c.nextStatusNs) {
                c.nextStatusNs = now + timing.statusPeriodMs * 1_000_000L
                queue.other(StreamProtocol.json(StreamProtocol.STATUS, listener.status(counters()).toString()))
            }
            val t = clock()
            pending.entries.removeIf { t - it.value > timing.pongWaitMs * 1_000_000L }
        } catch (_: Exception) {
            // the next tick tries again
        }
    }

    private fun resultsLastSecond(): Int = synchronized(resultTimes) {
        val now = System.nanoTime()
        resultTimes.count { now - it <= 1_000_000_000L }
    }

    // ── the end ─────────────────────────────────────────────────────────────

    private fun finish(reason: String, why: String, sendEnd: Boolean) {
        synchronized(lock) {
            if (closing) return
            closing = true
        }
        beat.shutdownNow()
        // the HELLOs under way lost their deadline with the beat: their connections go now
        for (h in shaking) closeSocket(h)
        val c = current?.takeIf { it.active }
        if (c != null && sendEnd) {
            try {
                queue.other(StreamProtocol.json(StreamProtocol.STATUS, listener.status(counters()).toString()))
            } catch (_: Exception) {
            }
            queue.seal(StreamProtocol.json(StreamProtocol.END, JSONObject().put("reason", reason).toString()))
            try {
                // a host that does not read is not waited for long: its socket is closed under the writer
                writerDone.await(timing.closeWaitMs, TimeUnit.MILLISECONDS)
                c.readerDone.await(timing.closeWaitMs, TimeUnit.MILLISECONDS)
            } catch (_: InterruptedException) {
            }
        } else {
            queue.seal()
        }
        queue.close()
        current?.let { drop(it) }
        closedWhy = why
        closedLatch.countDown()
        for (h in closeHooks) {
            try {
                h()
            } catch (_: RuntimeException) {
            }
        }
        listener.closed(why)
    }

    companion object {
        /** The phone's socket send buffer: small, so its queue holds what waits and the drop is decided on it. */
        const val SEND_BUFFER_BYTES = 256 * 1024
        /** At most this many `STILL_REQUEST`s wait; one more is answered `busy`. */
        const val MAX_STILL_REQUESTS = 4
        const val WRITER_WAIT_MS = 200L
    }
}
