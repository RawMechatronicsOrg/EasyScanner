package com.rawmechatronics.easyscanner

/**
 * The phone's send queue of a stream (`docs/STREAM.md`, "Keeping the delay
 * down"): the encoder's thread and the others put whole messages in, one
 * writer thread takes them out to the socket, and the queue, not the
 * kernel, holds what waits.
 *
 * When the queue holds more than [maxVideoUs] of video by the frames' times,
 * the frames waiting that are not key frames are dropped, and so are the
 * oldest key frames while there is still more than that: a key frame
 * depends on nothing, but a link that stalls for seconds would otherwise
 * fill the queue with them. A frame that depends on a dropped one cannot be
 * decoded, so from then on no video is queued until a key frame: [video]
 * answers true when the encoder is to be asked for one, once per drop.
 * Codec configuration and every other message (`IMU`, the clock, `STATUS`,
 * `STILL`, `END`) are never dropped. A `CLOCK_PING` goes ahead of
 * everything waiting.
 *
 * The counters are the stream's, across connections; [reset] begins a
 * connection, whose items carry its epoch. Thread-safe.
 */
class StreamQueue(private val maxVideoUs: Long = MAX_QUEUED_VIDEO_US) {
    /**
     * One message to write. [frame]: a video frame (not codec
     * configuration); [ping]: its `t1_ns` is stamped as it goes; [epoch]: the
     * connection it was queued for.
     */
    class Item(
        val bytes: ByteArray,
        val frame: Boolean = false,
        val key: Boolean = false,
        val ptsUs: Long = 0L,
        val ping: Boolean = false,
        val type: Int = bytes[4].toInt() and 0xFF,
    ) {
        var epoch = 0L
            internal set
    }

    private val lock = Object()
    private val items = ArrayDeque<Item>()
    private var waitingForKey = true
    private var closed = false
    /** Nothing more goes in; what waits still goes out ([seal]). */
    private var sealed = false
    private var epoch = 0L

    /** Video frames offered while a host was connected. */
    var framesEncoded = 0L
        get() = synchronized(lock) { field }
        private set
    var framesSent = 0L
        get() = synchronized(lock) { field }
        private set
    /** Frames dropped from the queue, or lost with a connection. */
    var framesDropped = 0L
        get() = synchronized(lock) { field }
        private set
    /** Key frames asked of the encoder: for drops, and for connections and the host's `KEY_FRAME` ([keyFrameAsked]). */
    var keyFramesAsked = 0L
        get() = synchronized(lock) { field }
        private set
    var bytesSent = 0L
        get() = synchronized(lock) { field }
        private set
    /** `STILL`s waiting to be written. */
    val stillsWaiting: Int get() = synchronized(lock) { items.count { it.type == StreamProtocol.STILL } }

    /** `STILL`s written. */
    var stillsSent = 0L
        get() = synchronized(lock) { field }
        private set

    /** The video the queue holds, by the frames' times, in ms. */
    val queueMs: Double get() = synchronized(lock) { spanUs() / 1000.0 }

    /** Messages waiting. */
    val size: Int get() = synchronized(lock) { items.size }

    /** The epoch of the connection now: items queued from now on carry it. */
    val currentEpoch: Long get() = synchronized(lock) { epoch }

    /**
     * An encoder output as the whole `FRAME` [message], [ptsUs] its time.
     * True when the encoder is to be asked for a key frame now: frames were
     * dropped and the video waits for one.
     */
    fun video(ptsUs: Long, key: Boolean, message: ByteArray): Boolean = synchronized(lock) {
        if (closed || sealed) return false
        framesEncoded++
        if (waitingForKey && !key) {
            framesDropped++
            return false
        }
        waitingForKey = false
        val item = Item(message, frame = true, key = key, ptsUs = ptsUs)
        add(item)
        if (spanUs() <= maxVideoUs) return false
        drop { it.frame && !it.key }
        while (spanUs() > maxVideoUs) {
            val oldest = items.firstOrNull { it.frame } ?: break
            items.remove(oldest)
            framesDropped++
        }
        // the newest frame is still there when it is a key frame: what follows can be decoded from it
        if (items.lastOrNull { it.frame } === item) return false
        waitingForKey = true
        keyFramesAsked++
        true
    }

    /**
     * A frame that cannot be sent (more than a message holds): dropped as
     * one the queue had no room for. True when the encoder is to be asked
     * for a key frame now.
     */
    fun lost(): Boolean = synchronized(lock) {
        if (closed || sealed) return false
        framesEncoded++
        framesDropped++
        if (waitingForKey) return false
        waitingForKey = true
        keyFramesAsked++
        true
    }

    /** A message that is never dropped: codec configuration, IMU, a clock exchange, status, a still, the end. */
    fun other(message: ByteArray) = synchronized(lock) {
        if (!closed && !sealed) add(Item(message))
    }

    /** A `CLOCK_PING`: ahead of everything waiting but the pings before it. */
    fun ping(message: ByteArray): Unit = synchronized(lock) {
        if (closed || sealed) return
        val item = Item(message, ping = true)
        item.epoch = epoch
        val at = items.indexOfFirst { !it.ping }
        if (at < 0) items.addLast(item) else items.add(at, item)
        lock.notifyAll()
    }

    /** A key frame was asked of the encoder for another reason than a drop: counted. */
    fun keyFrameAsked() = synchronized(lock) { keyFramesAsked++ }

    /**
     * The stream is ending: [last] goes in as the last message, nothing more
     * goes in after it, and what waits still goes out. [drained] once the
     * writer has taken the last of it.
     */
    fun seal(last: ByteArray? = null): Unit = synchronized(lock) {
        if (closed || sealed) return
        last?.let { add(Item(it)) }
        sealed = true
        lock.notifyAll()
    }

    /** Sealed, and nothing left to write: the writer is done. */
    val drained: Boolean get() = synchronized(lock) { closed || (sealed && items.isEmpty()) }

    /** The next message to write, waiting up to [timeoutMs]; null when there was none, or the queue is closed or [drained]. */
    fun take(timeoutMs: Long): Item? = synchronized(lock) {
        val until = System.nanoTime() + timeoutMs * 1_000_000L
        while (items.isEmpty() && !closed && !sealed) {
            val left = (until - System.nanoTime()) / 1_000_000L
            if (left <= 0) return null
            lock.wait(left)
        }
        if (closed || items.isEmpty()) null else items.removeFirst()
    }

    /** [item] is written to the socket. */
    fun sent(item: Item) = synchronized(lock) {
        if (item.frame) framesSent++
        if (item.type == StreamProtocol.STILL) stillsSent++
        bytesSent += item.bytes.size
    }

    /** [item] was taken but its connection was gone: a frame in it counts as dropped. */
    fun discarded(item: Item) = synchronized(lock) {
        if (item.frame) framesDropped++
    }

    /**
     * A connection ends or begins: what waits is lost (its frames counted as
     * dropped), and no video is queued until a key frame. Returns the new
     * epoch: the items queued from now on carry it.
     */
    fun reset(): Long = synchronized(lock) {
        framesDropped += items.count { it.frame }
        items.clear()
        waitingForKey = true
        ++epoch
    }

    /** No more messages; a [take] that waits returns null. */
    fun close() = synchronized(lock) {
        closed = true
        items.clear()
        lock.notifyAll()
    }

    private fun add(item: Item) {
        item.epoch = epoch
        items.addLast(item)
        lock.notifyAll()
    }

    private inline fun drop(which: (Item) -> Boolean) {
        val it = items.iterator()
        while (it.hasNext()) {
            if (which(it.next())) {
                it.remove()
                framesDropped++
            }
        }
    }

    /** From the oldest video frame waiting to the newest, by their times; under [lock]. */
    private fun spanUs(): Long {
        var lo = Long.MAX_VALUE
        var hi = Long.MIN_VALUE
        for (i in items) {
            if (!i.frame) continue
            if (i.ptsUs < lo) lo = i.ptsUs
            if (i.ptsUs > hi) hi = i.ptsUs
        }
        return if (lo == Long.MAX_VALUE) 0L else hi - lo
    }

    companion object {
        /** More video than this waiting, by its frames' times, and frames are dropped. */
        const val MAX_QUEUED_VIDEO_US = 150_000L
    }
}
