package com.rawmechatronics.easyscanner

import java.util.TreeMap
import kotlin.math.abs

/*
 * The parts of filming that are arithmetic, not Camera2 or
 * MediaCodec: which video size, where a chunk ends, and which capture result
 * belongs to which frame of the MP4. [FilmEncoder] does the rest.
 */
object FilmVideo {
    /** The longest side a film is made at. */
    const val MAX_LONG_SIDE = 4096

    /** A stream's bit rate where none is asked for, at 1440x1080 and 30 frames a second, and the most it is at any size. */
    const val STREAM_BITRATE = 20_000_000
    private const val STREAM_PIXELS_PER_S = 1440L * 1080 * 30
    private const val MIN_STREAM_BITRATE = 1_000_000

    /**
     * The bit rate of a stream of [size] at [fps] that asks for none: as many
     * bits a pixel as [STREAM_BITRATE] gives 1440x1080 at 30 fps, and never
     * more than it. An encoder in vbr spends the whole rate whatever the
     * size, and at 960x720 half of it brought fewer late and fewer dropped
     * frames on a busy Wi-Fi (`docs/LATENCY.md`, experiment 8).
     */
    fun streamBitrate(size: Pair<Int, Int>, fps: Int): Int =
        (STREAM_BITRATE * (size.first.toLong() * size.second * fps) / STREAM_PIXELS_PER_S)
            .coerceIn(MIN_STREAM_BITRATE.toLong(), STREAM_BITRATE.toLong()).toInt()

    /**
     * The video sizes to try, largest first: those of [offered] (what the
     * camera streams to an encoder) with the aspect of the sensor's active
     * array — the same rule as the app's own camera ([CameraInfo.query]), so
     * that the still calibration's intrinsics scale to the video exactly —
     * that the camera can deliver at the frame rate ([streams]), the encoder
     * can take at it ([encodes]), and whose long side is at most
     * [maxLongSide]. The first is the one to use; the others are for a camera
     * that refuses it next to the preview.
     */
    fun sizes(
        activeW: Int, activeH: Int, offered: List<Pair<Int, Int>>,
        streams: (Int, Int) -> Boolean, encodes: (Int, Int) -> Boolean, maxLongSide: Int = MAX_LONG_SIDE,
    ): List<Pair<Int, Int>> {
        val aspect = activeW.toDouble() / activeH
        return offered.distinct()
            .filter { (w, h) -> abs(w.toDouble() / h - aspect) < 0.005 * aspect }
            .filter { (w, h) -> maxOf(w, h) <= maxLongSide }
            .filter { (w, h) -> streams(w, h) && encodes(w, h) }
            .sortedByDescending { (w, h) -> w.toLong() * h }
    }
}

/**
 * Where the film is cut. A chunk begins with a key frame; it is closed at the
 * first key frame at or after [chunkUs] of film, which begins the next one —
 * so every chunk decodes on its own, and no frame is lost or repeated between
 * two. Frames before the first key frame are not filmed at all.
 *
 * A film may [pause]: the chunk under way is over, and nothing goes into the
 * film until it is [resume]d, from a time on — the next chunk begins with the
 * first key frame of that time or later, so a frame still in the encoder from
 * before is not taken for one of the new stretch. The chunks are numbered
 * through the whole film.
 */
class ChunkCutter(private val chunkUs: Long) {
    enum class Place {
        /** Before the first key frame: not part of the film. */
        DROP,
        /** Into the chunk the frame before went into. */
        SAME,
        /** Into a new chunk ([chunk] has its number now): the one before is complete. */
        NEW,
    }

    /** The chunk the last frame went into; 0 before the first. */
    var chunk = 0
        private set
    private var startUs = 0L
    /** A chunk is under way: the next frame goes into it unless it is a key frame that ends it. */
    private var open = false
    /** Frames before this time are not filmed. */
    private var fromUs = Long.MIN_VALUE

    fun place(ptsUs: Long, key: Boolean): Place {
        if (!open) {
            if (!key || ptsUs < fromUs) return Place.DROP
        } else if (!key || ptsUs - startUs < chunkUs) {
            return Place.SAME
        }
        chunk++
        startUs = ptsUs
        open = true
        return Place.NEW
    }

    /** The film stops: the chunk under way is complete, and no frame goes into the film until [resume]. */
    fun pause() {
        open = false
        fromUs = Long.MAX_VALUE
    }

    /** The film goes on with the first key frame at or after [fromUs], in a new chunk. */
    fun resume(fromUs: Long) {
        open = false
        this.fromUs = fromUs
    }
}

/**
 * Joins the frames that went into the MP4 to the capture results that
 * describe them, chunk by chunk, for the sidecars ([FilmFiles.sidecarJson]).
 *
 * The camera gives each frame's buffer its sensor timestamp, and the encoder
 * keeps it in microseconds: a frame's presentation time is its
 * `SENSOR_TIMESTAMP / 1000`. The results come on the camera's thread, the
 * frames on the encoder's, in either order. A chunk's sidecar is ready once
 * it is closed and each of its frames has its result — or when results a good
 * while later have arrived and its own never did (results come in time
 * order), or at the end ([ready] with `flush`). A frame without a result is
 * listed all the same, with its time from the MP4 and nothing else: the
 * sidecar has one record for every frame of the MP4.
 *
 * A film on another clock than the results' (a device capture on Android 12:
 * the encoder's frames on the monotonic clock, the results on the boot-time
 * one, `docs/CAPTURE.md`) gives [ptsOffsetNs], the results' clock less the
 * film's, and [matchUs], how far apart a frame and its result may be once
 * that is taken off (the offset is known to a few µs): a frame then takes the
 * nearest result within it, and a frame without one is listed at its time on
 * the results' clock. The defaults are a film on the results' own clock.
 *
 * Every method may be called from any thread.
 */
class FilmSidecars(
    private val waitUs: Long = 1_000_000L,
    private val ptsOffsetNs: Long = 0L,
    private val matchUs: Long = 1L,
) {
    private class Chunk(val n: Int) {
        val pts = ArrayList<Long>()
        var closed = false
    }

    /** By `SENSOR_TIMESTAMP / 1000`. */
    private val results = FrameResults()
    private val chunks = ArrayList<Chunk>()

    /** Frames listed without a result. */
    @get:Synchronized var unmatched = 0
        private set

    @Synchronized
    fun result(f: FilmFrame) {
        results.add((f.tsNs - ptsOffsetNs) / 1000, f)
    }

    /** A frame went into chunk [n] of the MP4; frames come in the MP4's order. */
    @Synchronized
    fun frame(n: Int, ptsUs: Long) {
        val c = chunks.lastOrNull()?.takeIf { it.n == n } ?: Chunk(n).also { chunks += it }
        c.pts += ptsUs
    }

    /** A complete chunk waits for the result of one of its frames: a result that comes may finish its sidecar. */
    @Synchronized
    fun waiting(): Boolean = chunks.any { it.closed }

    /** Chunk [n] is complete: no frame goes into it any more. */
    @Synchronized
    fun closed(n: Int) {
        chunks.firstOrNull { it.n == n }?.closed = true
    }

    /** The sidecars that can be written now, in chunk order: the chunk's number and its records. [flush]: everything closed, whatever is missing. */
    @Synchronized
    fun ready(flush: Boolean = false): List<Pair<Int, List<FilmFrame>>> {
        val out = ArrayList<Pair<Int, List<FilmFrame>>>()
        while (chunks.isNotEmpty()) {
            val c = chunks.first()
            if (!c.closed) break
            val last = c.pts.maxOrNull()
            val complete = c.pts.all { find(it) != null }
            // results a good while after the chunk's last frame: the missing ones are not coming
            val newest = results.newest
            val overdue = last != null && newest != Long.MIN_VALUE && newest - last >= waitUs
            if (!(complete || flush || overdue)) break
            chunks.removeAt(0)
            // the MP4's order is the order of presentation: no B-frames, so also the order they came in
            out += c.n to c.pts.sorted().map { pts ->
                find(pts) ?: FilmFrame(pts * 1000 + ptsOffsetNs, null, null, null, null, null, null).also { unmatched++ }
            }
            // the results of frames before this chunk's last are not needed any more
            if (last != null) results.forgetBefore(last - waitUs)
        }
        return out
    }

    /** The result for a frame at [ptsUs]: its timestamp, or one microsecond off for a rounding on the way; the nearest within [matchUs] when that is wider. */
    private fun find(ptsUs: Long): FilmFrame? = results.nearest(ptsUs, maxOf(matchUs, 1L))
}

/**
 * Capture results by a time key, to join frames to them: an encoder's
 * outputs for a film's sidecars ([FilmSidecars], by microseconds of the
 * film's clock) and a stream's frames ([StreamPairing], by nanoseconds of the
 * camera clock), and the analysis frames for the phone's engine
 * ([FrameMetaStore], the same). Not thread-safe: its owner locks.
 */
class FrameResults {
    private val byTime = TreeMap<Long, FilmFrame>()

    /** The newest key added; [Long.MIN_VALUE] before the first. */
    var newest = Long.MIN_VALUE
        private set

    val size: Int get() = byTime.size

    fun add(key: Long, f: FilmFrame) {
        byTime[key] = f
        if (key > newest) newest = key
    }

    /** The result nearest [key], at most [within] from it; of two as near, the earlier. Null when none is that near. */
    fun nearest(key: Long, within: Long): FilmFrame? {
        val below = byTime.floorEntry(key)?.takeIf { key - it.key <= within }
        val above = byTime.ceilingEntry(key)?.takeIf { it.key - key <= within }
        return when {
            below == null -> above?.value
            above == null -> below.value
            key - below.key <= above.key - key -> below.value
            else -> above.value
        }
    }

    /** The results before [key] are not needed any more. */
    fun forgetBefore(key: Long) {
        byTime.headMap(key).clear()
    }
}
