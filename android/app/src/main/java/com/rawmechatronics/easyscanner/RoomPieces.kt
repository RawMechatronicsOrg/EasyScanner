package com.rawmechatronics.easyscanner

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.Executor
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

/**
 * The room as the PC sends it (`docs/STREAM.md`, "ROOM"), kept for drawing: the newest of
 * every piece, and the pieces that lie together in one block of [BLOCK_M]
 * m, so that a picture takes some dozen draws and not a thousand. A block
 * whose pieces changed is packed anew and lies [ready] for who draws.
 *
 * Each dot has the time it was first seen at: it comes in softly, once. A piece is sent again and again as the room gets better, and a
 * dot that lies where one lay before is no new one; nor is any while the whole room is moved a little, for it was mended ([mending]), but in a piece that is new and has none beside it that was
 * there before: that is a part of the room nobody has seen yet.
 *
 * All the work is done on [worker], a thread of its own: neither the stream's thread, which answers the PC's clock, nor the one that draws waits for it.
 * No Android classes: `RoomPiecesTest`.
 */
class RoomPieces(private val worker: Executor = Executor { it.run() }, private val mostDots: Int = MOST_DOTS) {
    /** One piece: where it lies, its dots as they came, and when each was first seen, in ticks of [TICK_MS] from 1; 0: long ago. */
    private class Kept(val low: FloatArray, val side: Float, val dots: ByteArray, val born: IntArray, val block: Long, val sinceNs: Long) {
        val count: Int get() = born.size
    }

    private class Block(val key: Long) {
        val low = corner(key)
        val pieces = HashMap<Int, Kept>()
        var changed = true
        /** The youngest dot when it was last packed: once that is old, the block is packed once more, with dots that are old for good. */
        var youngest = 0
        var packedNs = Long.MIN_VALUE / 2
    }

    /**
     * A block for who draws, which goes by [key]: it takes the place of the one before. [low]: the corner its places are counted from; [from], [to]: the box its dots
     * lie in, m. [bytes]: [count] dots of [DOT_BYTES] each: `u16 x, y, z` over [SPAN_M] m from half a metre below [low]; the two bytes of the direction; how old it is, in
     * ticks modulo 255 from 1, 0 for long; how well it was seen; two bytes of nothing. They lie in no order: the first half of them is the whole block, half as dense.
     */
    class Packed(val key: Long, val low: FloatArray, val from: FloatArray, val to: FloatArray, val count: Int, val bytes: ByteBuffer)

    // the worker's
    private val pieces = HashMap<Int, Kept>()
    private val blocks = HashMap<Long, Block>()
    private val old = IntArray(CELLS * CELLS * CELLS)

    private val packed = LinkedHashMap<Long, Packed>()
    private val spare = ArrayDeque<ByteBuffer>()
    private val asked = AtomicBoolean(false)
    @Volatile private var room: Long? = null
    @Volatile private var startNs = 0L
    @Volatile private var mendedNs = Long.MIN_VALUE / 2

    /** The room there are pieces of; null without any. */
    val number: Long? get() = room?.takeIf { dots > 0 }

    @Volatile var dots = 0
        private set
    @Volatile var count = 0
        private set
    /** The pieces that did not find room: the PC does not send them again, and what they show is drawn as missing. */
    @Volatile var leftOut = 0
        private set
    private val out = HashSet<Int>()

    /** How far apart the dots are, m. */
    @Volatile var apart = 0.02f
        private set

    fun clear() = work { forget() }

    private fun work(what: () -> Unit) {
        try {
            worker.execute(what)
        } catch (_: RejectedExecutionException) {
            // the worker is gone, and so is who would draw
        }
    }

    private fun forget() {
        pieces.clear()
        // who draws hears of each block that it is empty now
        for (b in blocks.values) {
            b.pieces.clear()
            b.changed = true
            b.packedNs = Long.MIN_VALUE / 2
        }
        dots = 0
        count = 0
        out.clear()
        leftOut = 0
        room = null
    }

    /** Who draws has lost all it had: every block is packed anew. */
    fun again() = work {
        for (b in blocks.values) {
            b.changed = true
            b.packedNs = Long.MIN_VALUE / 2
        }
    }

    /** The way was mended at [atNs]: what comes in the next seconds is the same room, a little elsewhere. */
    fun mending(atNs: Long) {
        mendedNs = atNs
    }

    /** What came at [atNs] (`System.nanoTime`). */
    fun put(m: StreamMessage.Room, atNs: Long) = work { take(m, atNs) }

    private fun take(m: StreamMessage.Room, atNs: Long) {
        if (!(m.side > 0f && m.side < BLOCK_M && m.apart > 0f && m.apart.isFinite())) return
        if (m.room != room) {
            forget()
            room = m.room
            startNs = atNs
        }
        apart = m.apart
        val now = tick(atNs)
        for (p in m.pieces) {
            val was = pieces[p.number]
            if (p.low.any { !it.isFinite() || it < -FARTHEST_M || it > FARTHEST_M }) continue
            // a room that is too large for the phone: what is there stays, and is kept up to date
            if (dots - (was?.count ?: 0) + p.count > mostDots) {
                if (was == null) out += p.number
                continue
            }
            out -= p.number
            if (was != null) {
                blocks[was.block]?.let { it.pieces.remove(p.number); it.changed = true }
                dots -= was.count
            }
            if (p.count == 0) {
                pieces.remove(p.number)
                continue
            }
            val key = key(p.low, m.side)
            val k = Kept(p.low, m.side, p.dots, born(p, m.side, was, now, atNs), key, was?.sinceNs ?: atNs)
            pieces[p.number] = k
            dots += k.count
            blocks.getOrPut(key) { Block(key) }.let { it.pieces[p.number] = k; it.changed = true }
        }
        count = pieces.size
        leftOut = out.size
    }

    private fun tick(atNs: Long): Int = ((atNs - startNs) / (TICK_MS * 1_000_000L)).toInt() + 1

    private fun born(p: StreamMessage.Piece, side: Float, was: Kept?, now: Int, atNs: Long): IntArray {
        // a room that moves a little moves into the pieces beside those it was in
        if (atNs - mendedNs < MENDING_NS && (was != null || pieces.values.any { k -> k.sinceNs <= mendedNs && (0..2).all { abs(k.low[it] - p.low[it]) < 1.2f * side } })) return IntArray(p.count)
        val out = IntArray(p.count) { now }
        if (was == null) return out
        // the cells of some 2 cm that had a dot, and since when; a dot in one of them, or beside one, is that one
        old.fill(-1)
        for (i in 0 until was.count) old[cell(was.dots, i)] = was.born[i]
        for (i in 0 until p.count) {
            val c = cell(p.dots, i)
            if (old[c] >= 0) {
                out[i] = old[c]
                continue
            }
            val x = c / (CELLS * CELLS)
            val y = c / CELLS % CELLS
            val z = c % CELLS
            for (a in max(0, x - 1)..min(CELLS - 1, x + 1)) for (b in max(0, y - 1)..min(CELLS - 1, y + 1)) for (d in max(0, z - 1)..min(CELLS - 1, z + 1)) {
                val t = old[(a * CELLS + b) * CELLS + d]
                if (t in 0 until out[i]) out[i] = t
            }
        }
        return out
    }

    private fun cell(dots: ByteArray, i: Int): Int {
        fun at(k: Int) = (dots[StreamProtocol.ROOM_DOT * i + k].toInt() and 0xFF) * CELLS / 256
        return (at(0) * CELLS + at(1)) * CELLS + at(2)
    }

    /** Called with every picture: what has changed is packed anew, a little at a time, that which has waited longest first, and no block more often than every [AGAIN_NS]. Returns at once. */
    fun pack(nowNs: Long, most: Int = PACKED_AT_ONCE) {
        if (!asked.compareAndSet(false, true)) return
        work {
            asked.set(false)
            val now = tick(nowNs)
            // its youngest dots are old by now: before their age goes round it is said for good
            for (b in blocks.values) if (!b.changed && b.youngest > 0 && now - b.youngest > OLD_TICKS) b.changed = true
            for (b in blocks.values.filter { it.changed && nowNs - it.packedNs >= AGAIN_NS }.sortedBy { it.packedNs }.take(most)) {
                b.packedNs = nowNs
                val p = pack(b, now)
                synchronized(packed) { packed.put(b.key, p)?.let { spare.addLast(it.bytes) } }
                if (b.pieces.isEmpty()) blocks.remove(b.key)
            }
        }
    }

    /** The next block that lies ready, or null; [done] with it gives its bytes back. */
    fun ready(): Packed? = synchronized(packed) {
        val first = packed.values.firstOrNull() ?: return null
        packed.remove(first.key)
        first
    }

    fun done(p: Packed) = synchronized(packed) {
        if (spare.size < 8) spare.addLast(p.bytes)
    }

    private fun pack(b: Block, now: Int): Packed {
        val n = b.pieces.values.sumOf { it.count }
        val need = n * DOT_BYTES
        val given = synchronized(packed) { spare.firstOrNull { it.capacity() >= need }?.also { spare.remove(it) } }
        val out = given ?: ByteBuffer.allocateDirect(max(need + need / 4, 1 shl 14)).order(ByteOrder.nativeOrder())
        b.changed = false
        b.youngest = 0
        val from = FloatArray(3) { Float.MAX_VALUE }
        val to = FloatArray(3) { -Float.MAX_VALUE }
        // every so-many-th place from the one before: together all of them, for the step has no factor in common with n
        var step = max(1, (n * 0.618).toInt())
        while (common(step, n) > 1) step++
        var at = 0
        val scale = 65535f / SPAN_M
        out.clear()
        for (k in b.pieces.values) {
            // each byte of a place as the block has it, worked out once
            val places = Array(3) { a -> IntArray(256) { ((k.low[a] + it / 255f * k.side - b.low[a] + EDGE_M) * scale + 0.5f).toInt().coerceIn(0, 65535) } }
            val low = intArrayOf(255, 255, 255)
            val high = intArrayOf(0, 0, 0)
            for (i in 0 until k.count) {
                val o = at * DOT_BYTES
                for (a in 0..2) {
                    val v = k.dots[8 * i + a].toInt() and 0xFF
                    if (v < low[a]) low[a] = v
                    if (v > high[a]) high[a] = v
                    out.putShort(o + 2 * a, places[a][v].toShort())
                }
                val born = k.born[i]
                val young = born > 0 && now - born <= OLD_TICKS
                if (young) b.youngest = max(b.youngest, born) else k.born[i] = 0
                out.put(o + 6, k.dots[8 * i + 4]).put(o + 7, k.dots[8 * i + 5])
                out.put(o + 8, (if (young) 1 + born % 255 else 0).toByte()).put(o + 9, k.dots[8 * i + 3]).putShort(o + 10, 0)
                at = (at + step) % n
            }
            for (a in 0..2) {
                from[a] = min(from[a], k.low[a] + low[a] / 255f * k.side)
                to[a] = max(to[a], k.low[a] + high[a] / 255f * k.side)
            }
        }
        out.position(0)
        out.limit(need)
        return Packed(b.key, b.low, from, to, n, out)
    }

    /** Now as [Packed] tells of how old a dot is, with its fraction. */
    fun clock(nowNs: Long): Float = (((nowNs - startNs).toDouble() / (TICK_MS * 1_000_000L) + 1) % 255).toFloat()

    companion object {
        /** More dots are not kept: a room has 150 000 to 240 000. */
        const val MOST_DOTS = 800_000
        const val BLOCK_M = 1f
        /** What the two bytes of a place in a block go over: a piece reaches out of the block that its middle is in. */
        const val SPAN_M = 2f
        /** So far below a block's corner its places begin. */
        const val EDGE_M = (SPAN_M - BLOCK_M) / 2
        const val DOT_BYTES = 12
        private const val PACKED_AT_ONCE = 3
        private const val AGAIN_NS = 200_000_000L
        const val TICK_MS = 50L
        /** Older than this, in ticks, a dot is there for good: it came in long ago. */
        const val OLD_TICKS = 40
        private const val CELLS = 13
        private const val MENDING_NS = 4_000_000_000L
        private const val FARTHEST_M = 1000f

        private fun common(a: Int, b: Int): Int = if (b == 0) a else common(b, a % b)

        private fun key(low: FloatArray, side: Float): Long {
            fun at(i: Int) = (floor((low[i] + side / 2) / BLOCK_M).toLong() and 0xFFFFF)
            return (at(0) shl 40) or (at(1) shl 20) or at(2)
        }

        private fun corner(key: Long): FloatArray {
            fun of(v: Long) = (if (v >= 0x80000) v - 0x100000 else v) * BLOCK_M
            return floatArrayOf(of(key shr 40 and 0xFFFFF), of(key shr 20 and 0xFFFFF), of(key and 0xFFFFF))
        }
    }
}
