package com.rawmechatronics.easyscanner

import com.rawmechatronics.easyscanner.FrameResult.H
import org.json.JSONObject
import java.util.Arrays
import java.util.Locale

/*
 * What the phone draws of a host's engine (`docs/STREAM.md`, "RESULT",
 * "CLOUD", "MESSAGES", "HOST_STATUS"): a RESULT's floats as a [FrameResult]
 * of this app's layout, a CLOUD's dots as a cloud to turn, how old the
 * drawn results were ([LatencyWindow]), and what the hosted screen shows of
 * its stream ([StreamScreen]). No Android classes: all of it runs in JVM
 * tests.
 */

object StreamResults {
    /** A kind, stride or count larger than this is not one: no result holds that many floats. */
    private const val MAX_WHOLE = 1e8f
    /** A buffer grows to at most this many floats (2 MiB): a result that needs more is not drawn. */
    const val MAX_FLOATS = 1 shl 19

    /**
     * [m]'s floats into [out], laid out as this app's own engine writes them
     * (`nativeProcess`): the header slot by slot, [H.LEN] of them, then the
     * host's layers as they came. A host engine of another version still
     * draws: slots its header does not have are NaN, slots past this app's
     * header are left out, and a layer of a kind this app does not know is
     * kept for the overlay to skip by its stride and count. The layers end
     * at the first that is not one (kind, stride and count whole numbers, its
     * data inside the result). False, and nothing to publish, when the
     * result names no frame size to draw it on.
     */
    fun fill(m: StreamMessage.Result, out: FrameResult): Boolean {
        val f = m.floats
        val header = m.headerLen.coerceIn(0, f.size)
        val w = if (header > H.FRAME_W) f[H.FRAME_W] else Float.NaN
        val h = if (header > H.FRAME_H) f[H.FRAME_H] else Float.NaN
        if (!(w > 0f && w.isFinite() && h > 0f && h.isFinite())) return false
        val layers = layersEnd(f, header) - header
        val need = H.LEN + layers
        // a host's result is not let grow the screen's three buffers without end
        if (need > MAX_FLOATS) return false
        if (out.data.size < need) out.data = FloatArray(minOf(maxOf(need, 2 * out.data.size), MAX_FLOATS))
        val known = minOf(header, H.LEN)
        System.arraycopy(f, 0, out.data, 0, known)
        Arrays.fill(out.data, known, H.LEN, Float.NaN)
        System.arraycopy(f, header, out.data, H.LEN, layers)
        out.length = need
        out.timestampNs = m.tsNs
        // the engine's own time is in the header (T_TOTAL_MS); no JNI call here
        out.procMs = 0.0
        return true
    }

    /** Where the whole layers that begin at [from] in [f] end. */
    internal fun layersEnd(f: FloatArray, from: Int): Int {
        var i = from
        while (i + 3 <= f.size) {
            if (!whole(f[i]) || !whole(f[i + 1]) || !whole(f[i + 2])) break
            val n = f[i + 1].toLong() * f[i + 2].toLong()
            if (n > f.size - (i + 3)) break
            i += 3 + n.toInt()
        }
        return i
    }

    private fun whole(v: Float) = v >= 0f && v <= MAX_WHOLE && v == Math.floor(v.toDouble()).toFloat()

    /**
     * [m]'s dots as a cloud to turn ([CloudView]): board frame, mm, each dot
     * in its level's colour of [levelColours] (ARGB, levels 0–3, the colours
     * of the overlay's cloud layers); a level past 3 takes 3's.
     */
    fun cloud(m: StreamMessage.Cloud, levelColours: IntArray): PlyCloud {
        require(levelColours.size >= 4) { "four level colours" }
        val rgb = ByteArray(3 * m.count)
        for (i in 0 until m.count) {
            val c = levelColours[(m.levels[i].toInt() and 0xFF).coerceAtMost(3)]
            rgb[3 * i] = (c shr 16).toByte()
            rgb[3 * i + 1] = (c shr 8).toByte()
            rgb[3 * i + 2] = c.toByte()
        }
        return PlyCloud(m.xyz, rgb, m.count)
    }

    /**
     * One line of a host's `HOST_STATUS` for a screen: frames in and
     * processed, the engine's time, how old its results are when sent, the
     * capture it writes. Null without a status; what the status leaves out
     * (null before the clock fit holds) is left out here.
     */
    fun hostLine(s: JSONObject?): String? {
        if (s == null) return null
        val parts = ArrayList<String>()
        val received = s.optLong("frames_received", -1)
        val processed = s.optLong("frames_processed", -1)
        if (received >= 0) parts += if (processed >= 0) "$received frames in, $processed processed" else "$received frames in"
        number(s, "engine_ms")?.let { parts += "engine %.0f ms".format(Locale.ROOT, it) }
        s.optJSONObject("latency_ms")?.optJSONObject("result")?.let { r ->
            number(r, "median")?.let { med ->
                parts += number(r, "p95")?.let { "result %.0f ms (p95 %.0f)".format(Locale.ROOT, med, it) } ?: "result %.0f ms".format(Locale.ROOT, med)
            }
        }
        s.optString("capture_id", "").takeIf { it.isNotEmpty() && s.optBoolean("writing", false) }?.let { parts += "writing $it" }
        return if (parts.isEmpty()) null else "PC: " + parts.joinToString(" · ")
    }

    private fun number(o: JSONObject, key: String): Double? =
        if (o.isNull(key)) null else (o.opt(key) as? Number)?.toDouble()?.takeIf { it.isFinite() }

    /**
     * The note when the host's engine writes another header than this
     * app's: what is drawn is the slots both know. Null when they agree.
     */
    fun versionNote(headerLen: Int?): String? = headerLen?.takeIf { it != H.LEN }?.let {
        "the PC's engine is another version (a header of $it values, this app's ${H.LEN}): what both know is shown"
    }
}

/**
 * How old the drawn results were when the overlay drew them, on the camera
 * clock: `STATUS`'s `result_latency_ms`, the median over the last second.
 * Each result counts once, however often it is drawn again. Thread-safe.
 */
class LatencyWindow(private val spanNs: Long = 1_000_000_000L) {
    private val samples = ArrayDeque<Pair<Long, Double>>()
    private var lastTs = Long.MIN_VALUE

    /** The result of the frame at [tsNs] was drawn when the camera clock read [clockNs], at [atNs] (`System.nanoTime`). */
    @Synchronized
    fun drawn(tsNs: Long, clockNs: Long, atNs: Long) {
        if (tsNs == lastTs) return
        lastTs = tsNs
        samples.addLast(atNs to (clockNs - tsNs) / 1e6)
        trim(atNs)
    }

    /** The median of the last second at [nowNs]; null without a result drawn in it. */
    @Synchronized
    fun median(nowNs: Long): Double? {
        trim(nowNs)
        if (samples.isEmpty()) return null
        val sorted = samples.map { it.second }.sorted()
        return sorted[sorted.size / 2]
    }

    @Synchronized
    fun clear() {
        samples.clear()
        lastTs = Long.MIN_VALUE
    }

    private fun trim(nowNs: Long) {
        while (samples.isNotEmpty() && nowNs - samples.first().first > spanNs) samples.removeFirst()
    }
}

/**
 * What the hosted screen shows of the stream that is open (`docs/STREAM.md`,
 * "Hosted"): the host's newest result over the picture ([results]), its
 * newest cloud, the engine's status lines and the host's `HOST_STATUS`, and
 * how old the results were when drawn, for the phone's `STATUS`. The
 * stream fills it on its reading thread, the screen reads it on the main
 * thread.
 */
class StreamScreen {
    /** The host's results, in this app's layout ([StreamResults.fill]). */
    val results = TripleBuffer { FrameResult() }
    private val latency = LatencyWindow()
    @Volatile private var clock: (() -> Long)? = null

    /** A stream is open. */
    @Volatile var open = false
        private set
    /** A host is connected to it. */
    @Volatile var connected = false
    /** Results of the stream that is open: none yet, and the overlay shows nothing of an earlier stream. */
    @Volatile var resultCount = 0L
        private set
    /** The host's newest cloud, and how many came: a screen redraws when the count moves. */
    @Volatile var cloud: StreamMessage.Cloud? = null
        private set
    @Volatile var cloudCount = 0L
        private set
    @Volatile var messages: JSONObject? = null
        private set
    @Volatile var hostStatus: JSONObject? = null
        private set
    /** The header length of the host's last result. */
    @Volatile var hostHeader: Int? = null
        private set
    /** The room the PC builds, to be laid over the picture. */
    val layer = RoomLayer()
    /** Called on the stream's thread once a result is in [results]: the overlay redraws. */
    @Volatile var onResult: (() -> Unit)? = null

    /** A stream opens; [clock] is the camera's. */
    @Synchronized
    fun begin(clock: () -> Long) {
        this.clock = clock
        resultCount = 0
        cloud = null
        cloudCount = 0
        messages = null
        hostStatus = null
        hostHeader = null
        connected = false
        latency.clear()
        layer.begin()
        open = true
    }

    /** The stream closed. */
    fun end() {
        open = false
        connected = false
    }

    fun result(m: StreamMessage.Result) {
        synchronized(this) {
            if (!StreamResults.fill(m, results.writeBuffer())) return
            results.publish()
            resultCount++
            hostHeader = m.headerLen
        }
        onResult?.invoke()
    }

    /** A cloud of more dots than a `CLOUD` has is not drawn. */
    fun cloud(m: StreamMessage.Cloud) {
        if (m.count > StreamProtocol.MAX_CLOUD_DOTS) return
        cloud = m
        cloudCount++
    }

    fun pose(m: StreamMessage.Pose) = layer.pose(m, System.nanoTime())

    fun room(m: StreamMessage.Room) = layer.room(m, System.nanoTime())

    fun picture(m: StreamMessage.Picture) = layer.picture(m, System.nanoTime())

    /** The engine's status lines, parsed here on the stream's thread; too long, or not an object, they are not shown. */
    fun messages(text: String) {
        if (text.length > StreamProtocol.MAX_MESSAGES_LENGTH) return
        messages = try {
            JSONObject(text)
        } catch (_: Exception) {
            return
        }
    }

    fun hostStatus(text: String) {
        hostStatus = try {
            JSONObject(text)
        } catch (_: Exception) {
            return
        }
    }

    /** The overlay drew [r]: how old it was then goes into [latencyMs]. */
    fun drawn(r: FrameResult) {
        val c = clock ?: return
        latency.drawn(r.timestampNs, c(), System.nanoTime())
    }

    /** `STATUS`'s `result_latency_ms`: null without a result drawn in the last second. */
    fun latencyMs(): Double? = latency.median(System.nanoTime())

    /**
     * The screen's lines about the stream: the connection, how old the
     * drawn results were, the host's status, a note when its engine is
     * another version, then the engine's status lines. Null with no stream.
     */
    fun lines(): String? {
        if (!open) return null
        val head = ArrayList<String>()
        head += if (connected) "Stream: the PC is connected" else "Stream: waiting for the PC"
        latencyMs()?.let { head += "drawn %.0f ms after the exposure".format(Locale.ROOT, it) }
        val out = arrayListOf(head.joinToString(" · "))
        StreamResults.hostLine(hostStatus)?.let { out += it }
        StreamResults.versionNote(hostHeader)?.let { out += it }
        messages?.let { m ->
            for (k in MESSAGE_KEYS) m.optString(k, "").takeIf { it.isNotEmpty() }?.let { out += it }
        }
        return out.joinToString("\n")
    }

    companion object {
        /** The engine's status lines a screen shows, in this order (`Engine::messages`). */
        val MESSAGE_KEYS = listOf("intrinsics", "calib", "plane", "scan", "photos", "imu")
    }
}
