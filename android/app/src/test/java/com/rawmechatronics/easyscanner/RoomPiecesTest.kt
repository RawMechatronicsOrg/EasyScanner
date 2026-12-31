package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import kotlin.math.abs

/** The room's pieces as the phone keeps and packs them ([RoomPieces]). */
class RoomPiecesTest {
    private val ms = 1_000_000L
    private val side = 0.27f

    /** A wall across the piece at its byte [x], a dot every 20 bytes: 169 of them. */
    private fun wall(number: Int, low: FloatArray, x: Int = 100, seen: Int = 255) = StreamMessage.Piece(
        number, low,
        ByteArray(8 * 169) { i ->
            val k = i / 8
            when (i % 8) {
                0 -> x
                1 -> k / 13 * 20
                2 -> k % 13 * 20
                3 -> seen
                4 -> 7
                5 -> 9
                else -> 0
            }.toByte()
        },
    )

    private fun room(vararg p: StreamMessage.Piece, number: Long = 5) = StreamMessage.Room(number, side, 0.02f, p.toList())

    /** A dot as it is packed: its place, its direction, how old, how well seen. */
    private class Dot(val at: List<Float>, val n: Pair<Int, Int>, val born: Int, val seen: Int)

    private fun dots(b: RoomPieces.Packed): List<Dot> {
        val buf = b.bytes
        assertEquals(b.count * RoomPieces.DOT_BYTES, buf.remaining())
        return List(b.count) { i ->
            val o = i * RoomPieces.DOT_BYTES
            fun byte(k: Int) = buf.get(o + k).toInt() and 0xFF
            Dot(List(3) { a -> b.low[a] - RoomPieces.EDGE_M + (buf.getShort(o + 2 * a).toInt() and 0xFFFF) / 65535f * RoomPieces.SPAN_M }, byte(6) to byte(7), byte(8), byte(9))
        }
    }

    private val boxes = HashMap<Long, Pair<FloatArray, FloatArray>>()

    /** What lies ready at [nowNs] after all that has changed was packed, [most] blocks at the most. */
    private fun all(r: RoomPieces, nowNs: Long, most: Int = 99): Map<Long, List<Dot>> {
        r.pack(nowNs, most)
        return generateSequence { r.ready() }.toList().associate { p -> (p.key to dots(p)).also { boxes[p.key] = p.from to p.to; r.done(p) } }
    }

    @Test
    fun whatIsPackedLiesWhereItWasSent() {
        val r = RoomPieces()
        assertNull(r.number)
        val lows = listOf(floatArrayOf(0.1f, 0.2f, 0.3f), floatArrayOf(-0.2f, -3.4f, 0.9f), floatArrayOf(-0.05f, 0.4f, 0.3f))
        r.put(room(*lows.mapIndexed { i, l -> wall(i, l) }.toTypedArray()), 0)
        assertEquals(listOf<Any?>(5L, 3 * 169, 3), listOf<Any?>(r.number, r.dots, r.count))
        assertEquals(0.02f, r.apart)
        val got = all(r, 0)
        // the first and the last lie in one block by their middles, though the last begins in another
        assertEquals(listOf(169, 338), got.values.map { it.size }.sorted())
        val want = lows.flatMap { l -> List(169) { k -> listOf(l[0] + 100 / 255f * side, l[1] + k / 13 * 20 / 255f * side, l[2] + k % 13 * 20 / 255f * side) } }
        val there = got.values.flatten().map { it.at }
        assertEquals(want.size, there.size)
        for (w in want) assertTrue("$w", there.any { t -> (0..2).all { abs(t[it] - w[it]) < 1e-4f } })
        assertTrue(got.values.flatten().all { it.n == 7 to 9 && it.seen == 255 })
        // their boxes hold them, and each half of a block's dots goes over all of it
        for ((key, d) in got) {
            val (from, to) = boxes.getValue(key)
            for (a in 0..2) assertTrue(abs(d.minOf { it.at[a] } - from[a]) < 1e-4f && abs(d.maxOf { it.at[a] } - to[a]) < 1e-4f)
            val half = d.take(d.size / 2)
            for (a in 0..2) assertTrue(half.minOf { it.at[a] } < from[a] + 0.05f && half.maxOf { it.at[a] } > to[a] - 0.05f)
        }
        assertTrue("nothing has changed", all(r, 1000 * ms).isEmpty())
    }

    @Test
    fun aDotComesInOnceHoweverOftenItsPieceIsSent() {
        val r = RoomPieces()
        val low = FloatArray(3)
        r.put(room(wall(1, low)), 0)
        assertTrue(all(r, 0).values.flatten().all { it.born == 2 })
        // a second later the same wall, 2 mm on, and a new one before it
        val both = StreamMessage.Piece(1, low, wall(1, low, x = 102).dots + wall(1, low, x = 200).dots)
        r.put(room(both), 1000 * ms)
        val d = all(r, 1000 * ms).values.flatten()
        assertEquals(169 to 169, d.count { it.born == 2 } to d.count { it.born == 22 })
        assertEquals(21f, r.clock(1000 * ms), 1e-3f)
        // once they are old they are packed once more, by themselves, and then never again
        assertTrue(all(r, 2900 * ms).isEmpty())
        assertTrue(all(r, 3200 * ms).values.flatten().let { it.size == 338 && it.all { d -> d.born == 0 } })
        assertTrue(all(r, 60_000 * ms).isEmpty())
        // and old ones stay old when their piece comes again
        r.put(room(both), 60_000 * ms)
        assertTrue(all(r, 60_000 * ms).values.flatten().all { it.born == 0 })
    }

    @Test
    fun aRoomThatIsMendedDoesNotComeInAnew() {
        val r = RoomPieces()
        r.put(room(wall(1, FloatArray(3)), wall(2, floatArrayOf(2f, 0f, 0f))), 0)
        all(r, 10_000 * ms)
        r.mending(10_000 * ms)
        // 5 cm on, and a piece where there was none
        r.put(room(wall(1, FloatArray(3), x = 150), wall(3, floatArrayOf(0f, side, 0f))), 11_000 * ms)
        assertTrue(all(r, 11_000 * ms).values.flatten().all { it.born == 0 })
        // a part of the room that nobody has seen yet comes in as ever, and so does what is beside it alone
        r.put(room(wall(5, floatArrayOf(6f, 2f, 0f))), 11_100 * ms)
        r.put(room(wall(6, floatArrayOf(6f, 2f + side, 0f))), 11_200 * ms)
        assertTrue(all(r, 11_500 * ms).values.flatten().filter { it.born > 0 }.size == wall(5, FloatArray(3)).count + wall(6, FloatArray(3)).count)
        r.put(room(wall(4, floatArrayOf(0f, 4f, 0f))), 20_000 * ms)
        assertEquals("and after a while whatever is new", wall(4, FloatArray(3)).count, all(r, 20_000 * ms).values.flatten().count { it.born > 0 })
    }

    @Test
    fun aPieceTakesThePlaceOfTheOneBefore() {
        val r = RoomPieces()
        r.put(room(wall(1, FloatArray(3)), wall(2, floatArrayOf(5f, 0f, 0f))), 0)
        assertEquals(2, all(r, 0).size)
        // moved to another block: the one is empty and says so, once; what is packed again waits a little, for more may come
        r.put(room(wall(1, floatArrayOf(0f, 0f, 3f), seen = 0)), 0)
        assertEquals(1, all(r, 100 * ms).size)
        val got = all(r, 300 * ms) + mapOf(-1L to emptyList())
        assertEquals(2, got.size)
        assertEquals(2 * 169 to 2, r.dots to r.count)
        r.put(room(StreamMessage.Piece(1, FloatArray(3), ByteArray(0)), StreamMessage.Piece(77, FloatArray(3), ByteArray(0))), 0)
        assertEquals(169 to 1, r.dots to r.count)
        assertEquals(listOf(0), all(r, 1000 * ms).values.map { it.size })
        // another room: all of this is gone
        r.put(room(wall(9, FloatArray(3)), number = 6), 0)
        assertEquals(listOf<Any?>(6L, 169, 1), listOf<Any?>(r.number, r.dots, r.count))
        assertEquals(listOf(0, 169), all(r, 2000 * ms).values.map { it.size }.sorted())
        r.clear()
        assertNull(r.number)
        assertEquals(listOf(0), all(r, 5000 * ms).values.map { it.size })
    }

    @Test
    fun aFewBlocksATimeAndNoMoreThanThereIsRoomFor() {
        val r = RoomPieces(mostDots = 10 * 169)
        r.put(room(*(0 until 12).map { wall(it, floatArrayOf(3f * it, 0f, 0f)) }.toTypedArray()), 0)
        assertEquals("two too many, and it says so", listOf(1690, 10, 2), listOf(r.dots, r.count, r.leftOut))
        assertEquals(listOf(4, 4, 2, 0), List(4) { all(r, 0, most = 4).size })
        // what is there is kept up to date all the same
        r.put(room(wall(3, floatArrayOf(9f, 0f, 0f), x = 50)), 0)
        assertEquals(1, all(r, 1000 * ms).size)
        // what is no place is not kept
        r.put(room(wall(3, floatArrayOf(Float.NaN, 0f, 0f))), 0)
        r.put(StreamMessage.Room(5, 0f, 0.02f, listOf(wall(3, FloatArray(3)))), 0)
        assertTrue(all(r, 2000 * ms).isEmpty())
        assertNotNull(r.number)
    }

    @Test
    fun itsWorkIsDoneElsewhere() {
        val jobs = ArrayDeque<Runnable>()
        val r = RoomPieces({ jobs.addLast(it) })
        r.put(room(wall(1, FloatArray(3))), 0)
        r.pack(0)
        r.pack(0)
        assertTrue(r.dots == 0 && r.ready() == null)
        assertEquals("a second asking for the same is none", 2, jobs.size)
        jobs.forEach { it.run() }
        assertEquals(169, r.dots)
        val p = r.ready()!!
        r.done(p)
        assertNull(r.ready())
    }
}
