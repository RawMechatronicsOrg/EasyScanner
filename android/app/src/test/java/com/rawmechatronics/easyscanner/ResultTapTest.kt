package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * The scan camera's capture results, routed once ([ResultTap]): each
 * request's record to the engine, the film it fed and a still's pairing. A
 * result here is its record already; the camera's is a `CaptureResult`
 * turned into one by `filmFrame`.
 */
class ResultTapTest {
    private val ms = 1_000_000L
    private val engine = ArrayList<FilmFrame>()
    private val film = ArrayList<FilmFrame?>()
    private val stills = ArrayList<Still>()
    private val shots = StillShots(10_000 * ms, { stills += it }, { _, why -> throw AssertionError(why) })
    private val made = ArrayList<FilmFrame?>()
    private val tap = ResultTap<FilmFrame>({ it.takeIf { r -> r.tsNs > 0 }.also { f -> made += f } }, { engine += it }, shots)

    /** A frame at [ts], [durationNs] long (a still's frame may be longer than the film's: R9). */
    private fun result(ts: Long, durationNs: Long = 33_333_333) = FilmFrame(ts, ts / 1000, 5_000_000, 320, 16_500_000, durationNs, 2.5f)

    @Test
    fun eachResultIsRecordedOnceForTheEngineAndTheFilmItFed() {
        tap.result(result(1_000), film = { film += it })
        tap.result(result(2_000), film = null)
        assertEquals(listOf(1_000L, 2_000L), engine.map { it.tsNs })
        assertEquals(listOf(1_000L), film.map { it?.tsNs })
        assertEquals(2, made.size)
        // a result with no timestamp gives no record: the film still hears of it (its encoder's state is checked there)
        assertNull(tap.result(result(0), film = { film += it }))
        assertEquals(2, engine.size)
        assertEquals(listOf(1_000L, null), film.map { it?.tsNs })
    }

    @Test
    fun aStillsFrameGoesToTheFilmAndTheEngineLikeAnyOtherAndItsRecordToTheStill() {
        val shot = shots.submitted("s0", 0)
        // R9: the still's request feeds the film; its record, with its own frame duration, is the film's frame of that time
        tap.result(result(1_000), film = { film += it })
        tap.result(result(1_066, durationNs = 66_666_666), film = { film += it }, shot = shot, nowNs = 50 * ms)
        tap.result(result(1_100), film = { film += it })
        assertEquals(listOf(1_000L, 1_066L, 1_100L), film.map { it!!.tsNs })
        assertEquals(66_666_666L, film[1]!!.durationNs)
        assertEquals(3, engine.size)
        assertTrue(stills.isEmpty())
        shots.jpeg(byteArrayOf(-1, -40, -1, -39), 4080, 3060, 1_066, 60 * ms)
        val s = stills.single()
        assertEquals("s0", s.tag)
        assertEquals(1_066L, s.timestampNs)
        // the still's record is the very one the film got
        assertTrue(s.result === film[1])
        assertEquals("timestamp", s.paired)
    }
}
