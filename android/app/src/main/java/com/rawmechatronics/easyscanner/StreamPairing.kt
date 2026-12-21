package com.rawmechatronics.easyscanner

import java.nio.ByteBuffer
import java.util.TreeMap

/**
 * A stream's encoder outputs paired with their frames' capture results
 * (`docs/STREAM.md`, "FRAME"). They reach the app on two threads, the
 * outputs on the encoder's and the results on the camera's, in either order;
 * each output goes on as a `FRAME` with its result's record
 * ([FilmFiles.frameJson], the sidecar's text), in the encoder's order, which
 * is the order of exposure (no B-frames).
 *
 * They pair by time, within a quarter of a frame interval ([toleranceNs]):
 * an output's time on the camera clock is `pts_us · 1000 + offsetNs`,
 * [offsetNs] 0 on the `sensor` timebase and `boot_minus_mono_ns` on
 * `monotonic` (`docs/STREAM.md`, "Android 12"), set anew when the phone
 * slept. An output whose result has not come within [waitNs], or whose
 * result will not come (a newer result came, and results come in time
 * order), goes with a record of its time alone and `null` for the rest, as a
 * sidecar lists such a frame. The record's `ts_ns` is the result's, else the
 * output's time on the camera clock.
 *
 * [send] gets each `FRAME`'s parts: `pts_us`, the flags, the record and the
 * access unit, from its position to its limit, to be read before [send]
 * returns. It is called under this pairing's lock, so the frames keep their
 * order, and must not wait. An output that has to wait for its result is
 * copied: the encoder has its buffer back at once. Thread-safe; no Android
 * classes.
 *
 * With [phoneTimes] each record also says when its result and its output
 * came and when it was paired ([StreamProtocol.phoneTimes]): the `nowNs`
 * every call gives is then the camera clock.
 */
class StreamPairing(
    fps: Int,
    offsetNs: Long,
    private val send: (ptsUs: Long, flags: Int, record: String, accessUnit: ByteBuffer) -> Unit,
    private val waitNs: Long = WAIT_NS,
    private val phoneTimes: Boolean = false,
) {
    private class Waiting(val ptsUs: Long, val flags: Int, val bytes: ByteArray, val sinceNs: Long)

    private val lock = Any()
    private val results = FrameResults()
    /** When each result in [results] came ([phoneTimes]), by its `ts_ns`. */
    private val arrived = TreeMap<Long, Long>()
    private val waiting = ArrayDeque<Waiting>()

    /** A quarter of a frame interval, ns: how far apart an output and its result may be. */
    val toleranceNs = 250_000_000L / fps.coerceAtLeast(1)

    /** The camera clock less the encoder's: 0 on `sensor`, `boot_minus_mono_ns` on `monotonic`. */
    @Volatile var offsetNs = offsetNs

    /** Frames sent with their result, and without one. */
    var paired = 0L
        get() = synchronized(lock) { field }
        private set
    var unmatched = 0L
        get() = synchronized(lock) { field }
        private set

    /** The `ts_ns` of the last frame sent; [Long.MIN_VALUE] before the first. */
    @Volatile var lastSentNs = Long.MIN_VALUE
        private set

    /** One encoder output (not codec configuration), [accessUnit] from its position to its limit, not consumed. */
    fun output(ptsUs: Long, flags: Int, accessUnit: ByteBuffer, nowNs: Long): Unit = synchronized(lock) {
        if (waiting.isEmpty()) {
            val r = find(ptsUs)
            if (r != null) {
                emit(ptsUs, flags, r, accessUnit, nowNs, nowNs)
                return
            }
        }
        val d = accessUnit.duplicate()
        val bytes = ByteArray(d.remaining())
        d.get(bytes)
        waiting.addLast(Waiting(ptsUs, flags, bytes, nowNs))
        // a camera whose results stopped: the outputs do not pile up
        while (waiting.size > MAX_WAITING) {
            val w = waiting.removeFirst()
            emit(w.ptsUs, w.flags, find(w.ptsUs), ByteBuffer.wrap(w.bytes), w.sinceNs, nowNs)
        }
        drain(nowNs)
    }

    /** One frame's capture result, from the camera's thread. */
    fun result(f: FilmFrame, nowNs: Long): Unit = synchronized(lock) {
        results.add(f.tsNs, f)
        if (phoneTimes) arrived[f.tsNs] = nowNs
        drain(nowNs)
        // results no output claimed (frames the encoder dropped): kept for a while only
        forgetBefore(results.newest - KEEP_NS)
    }

    /** The outputs that have waited [waitNs] go without their result; called now and then. */
    fun expire(nowNs: Long): Unit = synchronized(lock) { drain(nowNs) }

    /** Outputs waiting for their result. */
    val pending: Int get() = synchronized(lock) { waiting.size }

    /** From the oldest output waiting on, each that can go now; under [lock]. */
    private fun drain(nowNs: Long) {
        while (true) {
            val w = waiting.firstOrNull() ?: return
            val r = find(w.ptsUs)
            if (r == null) {
                val newest = results.newest
                val past = newest != Long.MIN_VALUE && newest > camera(w.ptsUs) + toleranceNs
                if (!past && nowNs - w.sinceNs < waitNs) return
            }
            waiting.removeFirst()
            emit(w.ptsUs, w.flags, r, ByteBuffer.wrap(w.bytes), w.sinceNs, nowNs)
        }
    }

    private fun camera(ptsUs: Long) = ptsUs * 1000 + offsetNs

    private fun find(ptsUs: Long): FilmFrame? = results.nearest(camera(ptsUs), toleranceNs)

    private fun forgetBefore(tsNs: Long) {
        results.forgetBefore(tsNs)
        arrived.headMap(tsNs).clear()
    }

    /** [outputNs]: when the output came; [nowNs]: now, as it goes. */
    private fun emit(ptsUs: Long, flags: Int, r: FilmFrame?, accessUnit: ByteBuffer, outputNs: Long, nowNs: Long) {
        val f = r ?: FilmFrame(camera(ptsUs), null, null, null, null, null, null)
        if (r != null) paired++ else unmatched++
        val record = FilmFiles.frameJson(f).let { if (phoneTimes) StreamProtocol.phoneTimes(it, r?.let { x -> arrived[x.tsNs] }, outputNs, nowNs) else it }
        // the outputs come in order: this frame's result, and any before it, are no later frame's
        forgetBefore(f.tsNs + 1)
        lastSentNs = f.tsNs
        send(ptsUs, flags, record, accessUnit)
    }

    companion object {
        /** An output whose result has not come within this goes without it. */
        const val WAIT_NS = 100_000_000L
        /** At most this many outputs wait for their results. */
        const val MAX_WAITING = 32
        /** Results are kept this long behind the newest. */
        const val KEEP_NS = 2_000_000_000L

        /**
         * The access unit begins with a parameter set (HEVC: VPS, SPS or PPS;
         * AVC: SPS or PPS), after its Annex B start code: the encoder put
         * the parameter sets in front of a key frame itself
         * (`KEY_PREPEND_HEADER_TO_SYNC_FRAMES`). [mime]: `video/hevc` or `video/avc`.
         */
        fun beginsWithParameterSets(accessUnit: ByteBuffer, mime: String): Boolean {
            val b = accessUnit.duplicate()
            var zeros = 0
            while (true) {
                if (!b.hasRemaining()) return false
                val x = b.get().toInt() and 0xFF
                if (x == 0) {
                    zeros++
                    continue
                }
                if (x == 1 && zeros >= 2) break
                return false
            }
            if (!b.hasRemaining()) return false
            val head = b.get().toInt() and 0xFF
            return if (mime.equals("video/hevc", ignoreCase = true)) ((head shr 1) and 0x3F) in 32..34 else (head and 0x1F) in 7..8
        }
    }
}
