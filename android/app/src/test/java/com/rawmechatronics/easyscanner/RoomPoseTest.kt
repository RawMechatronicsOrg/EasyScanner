package com.rawmechatronics.easyscanner

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * The room over the picture, its pose ([RoomAhead]): a hand that is made up walks and turns, the PC's
 * poses come late, some of them never, and what is drawn is held against where the camera really was.
 */
class RoomPoseTest {
    private val t0 = 5_000_000_000_000L
    private val frame = 33_333_333L

    /** How the camera is at [t] s: what takes its axes to the room's, and its place. A hand's sway, 20 to 40 degrees a second at the most. */
    private fun hand(t: Double): Pair<DoubleArray, DoubleArray> {
        val q = Quat.mul(Quat.exp(0.0, 0.0, 0.5 * sin(0.9 * t)), Quat.mul(Quat.exp(PI / 2 + 0.2 * sin(1.3 * t), 0.0, 0.0), Quat.exp(0.0, 0.15 * sin(2.1 * t + 1), 0.0)))
        return Quat.norm(q) to doubleArrayOf(0.4 * sin(0.5 * t), 0.3 * cos(0.4 * t), 1.5 + 0.05 * sin(2 * t))
    }

    /** What the camera's axes feel at [t] s, rad/s. */
    private fun rate(t: Double): DoubleArray {
        val h = 1e-4
        val d = Quat.log(Quat.mul(Quat.inv(hand(t - h).first), hand(t + h).first))
        return DoubleArray(3) { d[it] / (2 * h) }
    }

    private fun f(a: DoubleArray) = FloatArray(a.size) { a[it].toFloat() }

    private fun pose(t: Double, gyro: Boolean = false, flags: Int = 1, mended: Long = 0, room: Long = 3, off: DoubleArray = DoubleArray(3)): StreamMessage.Pose {
        val (q, c) = hand(t)
        val before = hand(t - 0.067).second
        return StreamMessage.Pose(
            t0 + (t * 1e9).toLong(), flags or (if (gyro) StreamMessage.Pose.GYRO else 0), room, mended, f(q), f(DoubleArray(3) { c[it] + off[it] }),
            FloatArray(3) { ((c[it] - before[it]) / 0.067).toFloat() }, f(rate(t - 0.033)), 3f, 1440, 1080, floatArrayOf(1100f, 1100f, 719.5f, 539.5f), FloatArray(5),
            f(axes), lateMs,
        )
    }

    /** The sensor sits askew by a little, and tells late. */
    private val axes = Quat.norm(Quat.mul(Quat.exp(0.02, -0.03, 0.01), GyroTrack.mount(90)))
    private val lateMs = 25f

    private fun feel(g: GyroTrack, from: Double, to: Double) {
        var i = Math.ceil(from * 200).toLong()
        while (i / 200.0 <= to) {
            val r = Quat.turn(Quat.inv(axes), rate(i / 200.0 - lateMs / 1e3))
            g.add(t0 + i * 5_000_000L, r[0].toFloat(), r[1].toFloat(), r[2].toFloat())
            i++
        }
    }

    /** Off by, in px of a picture 1440 wide, at what lies 2 m before the camera. */
    private fun off(s: RoomAhead.Shown, t: Double): Double {
        val (q, c) = hand(t)
        var worst = 0.0
        for (at in listOf(doubleArrayOf(0.0, 0.0, 2.0), doubleArrayOf(0.8, 0.5, 2.0), doubleArrayOf(-0.8, 0.5, 2.0))) {
            val X = Quat.turn(q, at).let { v -> DoubleArray(3) { v[it] + c[it] } }
            val y = Quat.turn(Quat.inv(s.turn), DoubleArray(3) { X[it] - s.place[it] })
            val u = 1100 * (y[0] / y[2] - at[0] / at[2])
            val v = 1100 * (y[1] / y[2] - at[1] / at[2])
            worst = maxOf(worst, sqrt(u * u + v * v))
        }
        return worst
    }

    @Test
    fun theGyroscopeTellsHowTheCameraTurned() {
        val g = GyroTrack()
        g.axes = axes
        g.lateNs = 25_000_000
        assertNull("nothing yet", g.turn(t0, t0 + 1))
        feel(g, 0.0, 4.0)
        for ((a, b) in listOf(1.0 to 1.2, 2.013 to 2.014, 3.5 to 3.1, 0.5 to 3.0)) {
            val want = Quat.mul(Quat.inv(hand(a).first), hand(b).first)
            val got = g.turn(t0 + (a * 1e9).toLong(), t0 + (b * 1e9).toLong())!!
            assertTrue("$a to $b: ${Math.toDegrees(Quat.apart(want, got))} degrees off", Quat.apart(want, got) < Math.toRadians(0.03))
        }
        // a little past the last sample it goes on, longer it does not; nor before the first, nor over a hole
        assertNotNull(g.turn(t0 + 3_900_000_000, t0 + 4_010_000_000))
        assertNull(g.turn(t0 + 3_900_000_000, t0 + 4_020_000_000))
        assertNull(g.turn(t0 - 100_000_000, t0 + 1_000_000_000))
        feel(g, 4.2, 5.0)
        assertNull(g.turn(t0 + 3_900_000_000, t0 + 4_500_000_000))
        assertNotNull(g.turn(t0 + 4_300_000_000, t0 + 4_500_000_000))
        // no more is kept than there is room for
        val small = GyroTrack(100)
        small.axes = axes
        feel(small, 0.0, 4.0)
        assertNull(small.turn(t0 + 3_000_000_000, t0 + 3_200_000_000))
        assertNotNull(small.turn(t0 + 3_600_000_000, t0 + 3_800_000_000))
    }

    @Test
    fun theAxesOfACameraAsPhonesHaveThem() {
        // research/boardless/gyro.py, NOMINAL: the camera's x is the phone's -y, its y the phone's -x, its z the phone's -z
        val m = GyroTrack.mount(90)
        assertArrayEquals(doubleArrayOf(0.0, -1.0, 0.0), Quat.turn(m, doubleArrayOf(1.0, 0.0, 0.0)), 1e-9)
        assertArrayEquals(doubleArrayOf(-1.0, 0.0, 0.0), Quat.turn(m, doubleArrayOf(0.0, 1.0, 0.0)), 1e-9)
        assertArrayEquals(doubleArrayOf(0.0, 0.0, -1.0), Quat.turn(m, doubleArrayOf(0.0, 0.0, 1.0)), 1e-9)
        // a sensor that stands upright: right is right, up is not down
        assertArrayEquals(doubleArrayOf(1.0, 0.0, 0.0), Quat.turn(GyroTrack.mount(0), doubleArrayOf(1.0, 0.0, 0.0)), 1e-9)
        assertArrayEquals(doubleArrayOf(0.0, -1.0, 0.0), Quat.turn(GyroTrack.mount(0), doubleArrayOf(0.0, 1.0, 0.0)), 1e-9)
        // and one the other way round: the picture is the other's, turned by half
        assertArrayEquals(doubleArrayOf(0.0, 1.0, 0.0), Quat.turn(GyroTrack.mount(270), doubleArrayOf(1.0, 0.0, 0.0)), 1e-9)
    }

    /** Pictures 30 a second, each frame's pose [late] frames after it; how far off each picture's layer is, from the second second on. */
    private fun walk(gyro: Boolean, late: Int, seconds: Int = 12): List<Double> {
        val a = RoomAhead()
        val out = ArrayList<Double>()
        for (i in 0 until seconds * 30) {
            val t = i / 30.0
            if (gyro) feel(a.gyro, t - 1 / 30.0 + 1e-9, t + 0.05)
            if (i >= late) a.put(pose((i - late) / 30.0, gyro), 0)
            val s = a.at(t0 + (t * 1e9).toLong(), 3)
            if (i > 45) {
                assertEquals(RoomAhead.State.ROOM, s.state)
                assertEquals(1f, s.cover)
                assertTrue(abs(s.behindNs - late * frame) < 100)
                out += off(s, t)
            }
        }
        return out.sorted()
    }

    @Test
    fun aPoseIsMovedOnToThePicture() {
        for ((gyro, most) in listOf(true to 5.0, false to 45.0)) {
            val e = walk(gyro, 5)
            println("a pose of 167 ms ago moved on, gyroscope $gyro: %.1f px off at the median, %.1f at 95 %%, %.1f at the most".format(e[e.size / 2], e[e.size * 95 / 100], e.last()))
            assertTrue("$gyro: ${e[e.size * 95 / 100]} px", e[e.size * 95 / 100] < most)
        }
        // left where it was it would be this far off
        val left = (46 until 360).map { i -> off(RoomAhead.Shown(hand((i - 5) / 30.0).first, hand((i - 5) / 30.0).second, 1f, RoomAhead.State.ROOM, null, 0), i / 30.0) }.sorted()
        println("left where it was: %.0f px at the median".format(left[left.size / 2]))
        assertTrue(left[left.size / 2] > 40)
    }

    /** From one picture to the next the layer moves as the camera does, and by no more than [most] px beside that. */
    private fun steps(from: Int, to: Int, put: (Int, RoomAhead) -> Unit): List<Pair<Double, RoomAhead.Shown>> {
        val a = RoomAhead()
        var last: RoomAhead.Shown? = null
        val out = ArrayList<Pair<Double, RoomAhead.Shown>>()
        for (i in 0 until to) {
            val t = i / 30.0
            feel(a.gyro, t - 1 / 30.0 + 1e-9, t + 0.05)
            put(i, a)
            val s = a.at(t0 + (t * 1e9).toLong(), 3)
            val was = last
            if (was != null && i >= from) {
                // the error now against the error a picture before
                val (q0, c0) = hand(t - 1 / 30.0)
                val (q1, c1) = hand(t)
                val e0 = DoubleArray(3) { was.place[it] - c0[it] }
                val e1 = DoubleArray(3) { s.place[it] - c1[it] }
                val turn = Quat.apart(Quat.mul(was.turn, Quat.inv(q0)), Quat.mul(s.turn, Quat.inv(q1)))
                out += (1100 * turn + 550 * sqrt((0..2).sumOf { (e1[it] - e0[it]) * (e1[it] - e0[it]) })) to s
            }
            last = s
        }
        return out
    }

    @Test
    fun aWayThatIsMendedGlides() {
        // the room was mended by 49 mm, the most of a recorded walk, at the 60th picture
        val moved = doubleArrayOf(0.03, -0.03, 0.025)
        val steps = steps(60, 90) { i, a -> if (i >= 5) a.put(pose((i - 5) / 30.0, true, mended = if (i >= 60) 1 else 0, off = if (i >= 60) moved else DoubleArray(3)), 0) }
        val jump = 550 * sqrt(moved.sumOf { it * it })
        val worst = steps.maxOf { it.first }
        println("mended by 49 mm, %.0f px at 2 m: at most %.1f px from one picture to the next".format(jump, worst))
        assertTrue("$worst px at once of $jump", worst < 0.25 * jump)
        // it is there within half a second, against the same walk with nothing mended
        val plain = steps(60, 90) { i, a -> if (i >= 5) a.put(pose((i - 5) / 30.0, true), 0) }
        fun left(of: List<Pair<Double, RoomAhead.Shown>>, i: Int) = sqrt((0..2).sumOf { (of[i].second.place[it] - plain[i].second.place[it] - moved[it]).let { d -> d * d } })
        assertTrue("${left(steps, 15)} m left", left(steps, 15) < 0.007)
        // the same without a word of it is a guess that was wrong, and goes sooner
        val sudden = steps(60, 90) { i, a -> if (i >= 5) a.put(pose((i - 5) / 30.0, true, off = if (i >= 60) moved else DoubleArray(3)), 0) }
        assertTrue("${left(sudden, 4)} m left, ${left(steps, 4)} of the mended one", left(sudden, 4) < 0.004 && left(steps, 4) > 0.01)
    }

    @Test
    fun theLayerFadesWhenThePlaceIsNotKnownAndComesBack() {
        val a = RoomAhead()
        val seen = ArrayList<RoomAhead.Shown>()
        for (i in 0 until 240) {
            val t = i / 30.0
            feel(a.gyro, t - 1 / 30.0 + 1e-9, t + 0.05)
            val p = i - 5
            when {
                p < 0 -> Unit
                // lost for a second; apart for a second; and none at all for a second
                p in 60 until 90 -> a.put(pose(p / 30.0, true, flags = 0), 0)
                p in 120 until 150 -> a.put(pose(p / 30.0, true, flags = StreamMessage.Pose.APART), 0)
                p in 180 until 210 -> Unit
                else -> a.put(pose(p / 30.0, true), 0)
            }
            seen += a.at(t0 + (t * 1e9).toLong(), 3)
        }
        fun state(i: Int) = seen[i].state to seen[i].cover
        assertEquals(RoomAhead.State.WAITING to 0f, state(4))
        assertEquals("known for half a second, and then softly", listOf(0f, 1f), listOf(seen[19].cover, seen[30].cover))
        assertEquals(RoomAhead.State.ROOM to 1f, state(60))
        // the last it was sure of is of the 59th picture: a quarter of a second it does
        assertEquals(RoomAhead.State.ROOM to 1f, state(66))
        assertEquals(RoomAhead.State.LOST, seen[67].state)
        assertEquals(RoomAhead.State.LOST to 0f, state(77))
        assertEquals(RoomAhead.State.ROOM to 1f, state(121))
        assertEquals(RoomAhead.State.APART to 0f, state(140))
        assertEquals(RoomAhead.State.ROOM to 1f, state(181))
        // the last pose was of the 179th picture: at 195 it is more than half a second old
        assertEquals(RoomAhead.State.ROOM to 1f, state(194))
        assertEquals(RoomAhead.State.OLD, seen[195].state)
        assertEquals(RoomAhead.State.OLD to 0f, state(206))
        assertEquals(RoomAhead.State.ROOM to 1f, state(239))
        // never at once, neither away nor back
        for ((x, y) in seen.zipWithNext()) assertTrue("${x.cover} to ${y.cover}", abs(x.cover - y.cover) < 0.12)
        // while it fades it stays where the room is
        for (i in 65..70) assertTrue("${off(seen[i], i / 30.0)} px", off(seen[i], i / 30.0) < 14)
    }

    @Test
    fun anotherRoomAndAPhoneWithoutPieces() {
        val a = RoomAhead()
        a.put(pose(0.0), 0)
        assertEquals(RoomAhead.State.WAITING, a.at(t0, null).state)
        assertEquals(RoomAhead.State.WAITING, a.at(t0 + frame, 4).state)
        assertEquals(RoomAhead.State.ROOM, a.at(t0 + 2 * frame, 3).state)
        a.forget()
        assertEquals(RoomAhead.State.WAITING, a.at(t0 + 3 * frame, 3).state)
    }

    @Test
    fun aPlaceThatIsSomewhereElseIsNotFlownTo() {
        val steps = steps(50, 100) { i, a -> if (i >= 5) a.put(pose((i - 5) / 30.0, true, off = if (i >= 60) doubleArrayOf(1.0, 0.0, 0.0) else DoubleArray(3)), 0) }
        assertEquals(1f, steps[9].second.cover)
        for (i in 10..17) {
            val (s, x) = steps[i].second to hand((50 + i) / 30.0).second[0]
            assertTrue("$i: it goes where it was, softly: ${s.cover}, ${s.place[0] - x} m off", s.cover in 0.02f..0.95f && abs(s.place[0] - x) < 0.02)
        }
        val gone = steps.drop(10).first { it.second.cover == 0f }.second
        assertTrue(steps.indexOfFirst { it.second === gone } in 18..20)
        for (i in 21..49) assertEquals("and comes in where it is now", hand((50 + i) / 30.0).second[0] + 1.0, steps[i].second.place[0], 0.02)
        assertTrue(steps[33].second.cover == 0f && steps[46].second.cover == 1f)
    }

    /** How often the cover turns from coming to going or back, at the most within a second. */
    private fun turns(covers: List<Float>): Int {
        val at = ArrayList<Int>()
        var way = 0
        for ((i, p) in covers.zipWithNext().withIndex()) {
            val now = p.second.compareTo(p.first)
            if (now != 0 && now != way) {
                if (way != 0 || now > 0) at += i
                way = now
            }
        }
        return at.indices.maxOfOrNull { i -> at.count { it in at[i] until at[i] + 30 } } ?: 0
    }

    @Test
    fun theLayerNeverFlickersWhateverThePosesDo() {
        // '#': known, '.': lost, ' ': none comes, '!': somewhere else; 30 a second. As a tracker loses its way over a table: the review of 31 December
        val patterns = mapOf(
            "lost and found" to "###.#..###.#...#.#####",
            "every other" to "#.",
            "a third of a second each" to "##########..........",
            "just long enough to begin" to "################........",
            "just past the hold" to "#################.........",
            "none comes" to "################                 ",
            "elsewhere and back" to "####################!!!!!!!!",
            "elsewhere now and then" to "#######!#####!!##",
            "somewhere new each time" to "##########!!!!!!!!!!",
        )
        for ((name, pattern) in patterns) for (begin in 0 until 8) {
            val a = RoomAhead()
            val covers = ArrayList<Float>()
            for (i in 0 until 900) {
                val t = i / 30.0
                val c = if (i < 60) '#' else pattern[(i + begin) % pattern.length]
                if (c != ' ') a.put(pose(t, flags = if (c == '.') 0 else 1, off = if (c == '!') doubleArrayOf(2.0, 0.0, 0.0) else DoubleArray(3)), 0)
                covers += a.at(t0 + (t * 1e9).toLong(), 3).cover
            }
            assertTrue("$name: ${turns(covers)} turns in a second", turns(covers) <= 2)
            for ((x, y) in covers.zipWithNext()) assertTrue("$name: $x to $y", abs(x - y) < 0.12)
            if (name == "every other") assertEquals("a frame lost now and then is nothing", 1f, covers.drop(60).min())
        }
        // and at random
        val r = java.util.Random(1)
        repeat(40) {
            val c = Cover()
            val p = r.nextDouble() * 0.3
            var there = true
            val covers = (0 until 900).map { i ->
                if (r.nextDouble() < p) there = !there
                c.at(i * frame, there)
            }
            assertTrue("${turns(covers)} turns in a second", turns(covers) <= 2)
        }
    }
}
