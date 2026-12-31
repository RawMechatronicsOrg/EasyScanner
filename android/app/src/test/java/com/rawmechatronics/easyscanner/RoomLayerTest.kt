package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import kotlin.math.PI
import kotlin.math.sqrt

/** What the hosted screen's layer is made of beside its pose and its pieces: the look, what is told of the drawing, the camera's pictures, the lens. */
class RoomLayerTest {
    private fun pose(ts: Long, mended: Long = 0) = StreamMessage.Pose(
        ts, 1, 9, mended, floatArrayOf(1f, 0f, 0f, 0f), FloatArray(3), FloatArray(3), FloatArray(3), 3f, 1440, 1080, floatArrayOf(1100f, 1100f, 719.5f, 539.5f),
        FloatArray(5), FloatArray(4), 0f,
    )

    private fun shown(state: RoomAhead.State, cover: Float = 1f) = RoomAhead.Shown(Quat.one(), DoubleArray(3), cover, state, null, 100_000_000)

    @Test
    fun whatIsToldOfTheLastSecond() {
        val l = RoomLayer { it.run() }
        assertNull("not shown: nothing is told, and the PC sends nothing", l.status(0))
        l.show(RoomLook.TINT, 90) { 0 }
        assertEquals("waiting", l.status(0)!!.getString("shown"))
        assertTrue(l.status(0)!!.isNull("draw_ms"))
        val s = 1_000_000_000L
        for (i in 0 until 90) l.drawn(s + i * 33_333_333L, 10.0 + i % 10, shown(RoomAhead.State.ROOM, if (i == 89) 0f else 1f), 1000 + i, 95.0, if (i % 2 == 0) 30.0 else null)
        val o = l.status(s + 89 * 33_333_333L)!!
        assertEquals(listOf("tint", "room", 1089, 0), listOf(o.getString("look"), o.getString("shown"), o.getInt("drawn"), o.getInt("dots")))
        assertTrue("${o.getInt("fps")} of thirty", o.getInt("fps") in 30..31)
        assertEquals(15.0, o.getJSONObject("draw_ms").getDouble("median"), 1.0)
        assertEquals(19.0, o.getJSONObject("draw_ms").getDouble("p95"), 0.1)
        assertEquals(30.0, o.getJSONObject("pose_ms").getDouble("median"), 0.0)
        assertEquals(100.0, o.getJSONObject("behind_ms").getDouble("p95"), 0.0)
        assertEquals("nothing for a second", 0, l.status(9 * s)!!.getInt("fps"))
        l.change(RoomLook.MISSING)
        assertEquals("missing", l.status(9 * s)!!.getString("look"))
        l.hide()
        assertNull(l.status(9 * s))
        l.change(RoomLook.TINT)
        assertNull("a look alone does not show it", l.look)
        assertEquals(listOf(RoomLook.MODEL, RoomLook.MISSING, RoomLook.TINT, null, null), listOf("model", "missing", "tint", "veil", null).map { RoomLook.of(it) })
    }

    @Test
    fun aMendedWayIsNoNewRoom() {
        val l = RoomLayer { it.run() }
        val wall = StreamMessage.Piece(1, FloatArray(3), ByteArray(80))
        fun born(at: Long): Int {
            l.pieces.pack(at)
            return generateSequence { l.pieces.ready() }.first().bytes.get(8).toInt()
        }
        l.pose(pose(1), 0)
        l.room(StreamMessage.Room(9, .27f, .02f, listOf(wall)), 0)
        assertEquals("a wall that comes in", 2, born(0))
        l.pose(pose(2, mended = 1), 5_000_000_000)
        l.room(StreamMessage.Room(9, .27f, .02f, listOf(StreamMessage.Piece(2, FloatArray(3) { .1f }, ByteArray(80)))), 5_100_000_000)
        assertEquals("the same wall, elsewhere", 0, born(5_200_000_000))
        // another stream: nothing of this one
        l.begin()
        assertNull(l.pieces.number)
        assertNull(l.ahead.latest)
    }

    @Test
    fun whatHoldsNoNumbersIsNoPose() {
        val l = RoomLayer { it.run() }
        l.pose(pose(1), 0)
        for (bad in listOf(Float.NaN, Float.POSITIVE_INFINITY)) {
            val p = pose(2)
            p.place[1] = bad
            l.pose(p, 0)
            assertEquals("one of them would stay in all that comes after it", 1L, l.ahead.latest!!.pose.tsNs)
        }
        // one that says it is lost may have what it likes
        val lost = StreamMessage.Pose(3, 0, 9, 0, FloatArray(4), FloatArray(3) { Float.NaN }, FloatArray(3), FloatArray(3), 3f, 1440, 1080, FloatArray(4), FloatArray(5), FloatArray(4), 0f)
        l.pose(lost, 0)
        assertEquals(3L, l.ahead.latest!!.pose.tsNs)
    }

    @Test
    fun theFilmIsAskedForWithTheEnginesPictureAndToldOf() {
        val l = RoomLayer { it.run() }
        val got = ArrayList<Long>()
        l.film = { m, _ -> got += m.number }
        fun picture(n: Long, w: Int = 1152, near: Float = .25f) = StreamMessage.Picture(1, n, n * 100, 9, floatArrayOf(1f, 0f, 0f, 0f), FloatArray(3), w, 864, floatArrayOf(900f, 900f, 575.5f, 431.5f), near, ByteArray(4))
        l.show(RoomLook.TINT, 90) { 0 }
        l.picture(picture(1), 0)
        assertTrue("another look has no use for it, and the PC draws nothing", got.isEmpty() && l.status(0)!!.isNull("film"))
        l.change(RoomLook.MODEL)
        assertTrue(l.status(0)!!.getJSONObject("film").getBoolean("key"))
        l.picture(picture(2), 0)
        l.picture(picture(3, w = 0), 0)
        l.picture(picture(4, near = Float.NaN), 0)
        assertEquals(listOf(2L), got)
        l.note.needsKey = false
        // of the frame at 1 s the pose came at 1.1 and the picture at 1.14; it was drawn over the camera's of 1.08, which was 95 ms old by then
        val ms = 1_000_000L
        l.pose(pose(1000 * ms), 1100 * ms)
        l.note.drawn(1000 * ms, 1140 * ms, 1080 * ms, 1175 * ms, 95.0)
        val f = l.status(1200 * ms)!!.getJSONObject("film")
        assertEquals(listOf(false, 1, 80.0), listOf(f.getBoolean("key"), f.getInt("fps"), f.getDouble("ahead_ms")))
        assertEquals(listOf(35.0, 75.0, 175.0), listOf("way_ms", "pose_ms", "age_ms").map { f.getJSONObject(it).getDouble("median") })
        assertFalse("nothing for a second", l.status(3000 * ms)!!.getJSONObject("film").has("ahead_ms"))
        l.note.view = listOf(-.25f, 0f, 1.25f, 1f)
        assertEquals("[-0.25,0,1.25,1]", l.status(0)!!.getJSONObject("film").getJSONArray("view").toString())
        l.note.hot = true
        l.picture(picture(5), 0)
        assertTrue("too warm: the PC draws none, and none that comes is taken", l.status(0)!!.isNull("film") && got.last() == 2L)
        l.note.hot = false
        assertFalse(l.status(0)!!.isNull("film"))
        l.note.broken = true
        assertTrue("this phone cannot: the PC need not draw", l.status(0)!!.isNull("film"))
    }

    @Test
    fun aHotPhoneLetsTheFilmGoFirstAndThenAllOfIt() {
        val h = RoomHeat()
        val s = 1_000_000_000L
        assertEquals(listOf(true, true, true), (0..2).map { h.films(it, it * s) })
        assertFalse(h.films(3, 10 * s))
        assertTrue("what is missing is still drawn", h.draws(3))
        assertFalse(h.draws(4))
        // it does not come and go with a state that trembles about its edge
        assertEquals(listOf(false, false, false, true), listOf(11, 30, 70, 71).map { h.films(2, it * s) })
        assertTrue(!h.films(3, 80 * s) && !h.films(3, 170 * s) && !h.films(0, 200 * s) && h.films(0, 231 * s))
    }

    @Test
    fun aPictureIsCopiedAsItCame() {
        // 4 x 4, each row two bytes longer, the colours between one another; the last row of a colour ends with its last pixel
        val y = ByteBuffer.allocateDirect(6 * 4).also { b -> for (i in 0 until 24) b.put(i, i.toByte()) }
        val uv = ByteBuffer.allocateDirect(6 * 2).also { b -> for (i in 0 until 12) b.put(i, (100 + i).toByte()) }
        val u = uv.duplicate().apply { limit(11) }.slice()
        val v = uv.duplicate().apply { position(1) }.slice()
        val p = CameraPicture()
        p.copy(77, 4, 4, arrayOf(y, u, v), intArrayOf(6, 6, 6), intArrayOf(1, 2, 2))
        assertEquals(listOf(77L, 4L, 4L), listOf(p.tsNs, p.width.toLong(), p.height.toLong()))
        assertEquals(24 to 23.toByte(), p.planes[0]!!.remaining() to p.planes[0]!!.get(23))
        assertEquals(listOf(100, 102, 106, 108), listOf(0, 2, 6, 8).map { p.planes[1]!!.get(it).toInt() })
        assertEquals(listOf(101, 103, 107, 109), listOf(0, 2, 6, 8).map { p.planes[2]!!.get(it).toInt() })
        assertEquals("what is read is whole rows", 12 to 12, p.planes[1]!!.remaining() to p.planes[2]!!.remaining())
        // the next goes into the same memory, and the source stays where it was
        val memory = p.planes[0]
        p.copy(78, 4, 4, arrayOf(y, u, v), intArrayOf(6, 6, 6), intArrayOf(1, 2, 2))
        assertTrue(memory === p.planes[0] && y.position() == 0 && p.tsNs == 78L)
        assertEquals(EvenLight.mean(y, 4, 4, 6, step = 2), (7 + 9 + 19 + 21) / 4.0, 1e-9)
    }

    @Test
    fun aLightThatFlashesInTurnDoesNotBlinkOnTheScreen() {
        val every = 33_333_333L
        fun EvenLight.of(vararg means: Double) = means.mapIndexed { i, m -> shows(i * every, m) }
        // long and short flashes in turn: only the bright ones are shown
        assertEquals(List(10) { it % 2 == 0 }, EvenLight().of(*DoubleArray(10) { if (it % 2 == 0) 120.0 else 60.0 }))
        // even light with the trembling it has: all of them
        assertTrue(EvenLight().of(*DoubleArray(20) { 100.0 + it % 3 }).all { it })
        // a room that gets dark is shown so, one picture later, and one that slowly does at once
        assertEquals(listOf(true, true, false, true, true), EvenLight().of(100.0, 100.0, 20.0, 20.0, 20.0))
        assertTrue(EvenLight().of(*DoubleArray(50) { 200.0 - 3 * it }).all { it })
        // and one that is quite dark does not tremble
        assertTrue(EvenLight().of(4.0, 3.5, 4.0, 3.2).all { it })
        // a bright one that is missing does not let the dark one through that comes after it
        val a = EvenLight()
        val bright = (0 until 60).filter { it % 2 == 0 && it != 20 && it != 30 && it != 32 }
        val shown = (0 until 60).filter { it % 2 == 1 || it in bright }.filter { a.shows(it * every, if (it % 2 == 0) 120.0 else 60.0) }
        assertEquals(bright, shown)
        // but a dark room is a dark room, though pictures are missing
        val b = EvenLight()
        for (i in 0 until 10) b.shows(i * every, 100.0)
        assertEquals(listOf(false, false, false, true), (0 until 4).map { b.shows((12 + 2 * it) * every, 20.0) })
    }

    @Test
    fun theLensIsFollowedAsFarAsItGoes() {
        assertEquals(2.56f, RoomLens.farthest(0f, 0f, 0f), 0f)
        assertEquals(2.56f, RoomLens.farthest(0.1f, 0f, 0f), 0f)
        // r (1 - 0.4 r^2) turns back at r^2 = 1 / 1.2
        assertEquals(1 / 1.2f, RoomLens.farthest(-0.4f, 0f, 0f), 0.02f)
    }

    @Test
    fun whatIsBesideTheViewIsNotDrawn() {
        // at 1, 2, 1.5, looking along the room's x: the camera's z is that, its x is down
        val turn = Quat.mul(Quat.exp(0.0, PI / 2, 0.0), Quat.one())
        val eye = doubleArrayOf(1.0, 2.0, 1.5)
        val v = RoomLens.View(turn, eye, 0.65f, 0.5f, 8f)
        fun box(x: Float, y: Float, z: Float, r: Float = 0.1f) = v.sees(floatArrayOf(x - r, y - r, z - r), floatArrayOf(x + r, y + r, z + r))
        assertTrue(box(3f, 2f, 1.5f))
        assertFalse("behind", box(-1f, 2f, 1.5f))
        assertTrue("about it", box(1f, 2f, 1.5f, 0.5f))
        assertFalse("too far", box(9.5f, 2f, 1.5f))
        // 2 m before it the picture reaches 1.3 m down and up, 1 m to the sides
        assertTrue(box(3f, 2f, 1.5f - 1.25f) && box(3f, 2.95f, 1.5f))
        assertFalse(box(3f, 2f, 1.5f - 1.6f) || box(3f, 2f, 1.5f + 1.6f) || box(3f, 3.4f, 1.5f) || box(3f, 0.6f, 1.5f))
        assertEquals(sqrt(0.9f * 0.9f + 0.4f * 0.4f), v.near(floatArrayOf(1.9f, 2.4f, 1f), floatArrayOf(3f, 3f, 2f)), 1e-5f)
        assertEquals(0f, v.near(floatArrayOf(0f, 1f, 1f), floatArrayOf(3f, 3f, 2f)), 0f)
    }
}
