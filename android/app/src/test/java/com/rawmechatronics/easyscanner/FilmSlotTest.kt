package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

/**
 * The film's place in a camera's session ([FilmSlot]; `docs/SENSOR_HEAD.md`,
 * step 7): hosted mode's recordings and streams set up through one loop that
 * starts the encoder at the first size both it and the camera take, keep the
 * one encoder, and take their clocks from [SensorClock].
 */
class FilmSlotTest {
    private class Encoder {
        var released = 0
    }

    private fun clock(sdk: Int) = SensorClock({ 2_000L }, { 1_000L }, sdk)

    @Test
    fun theFirstSizeTheEncoderAndTheCameraBothTakeIsTheFilms() {
        var made = 0
        val slot = FilmSlot(clock(34), realtime = true) { made++; Encoder() }
        val asked = ArrayList<Pair<Int, Int>>()
        val sizes = listOf(4096 to 3072, 1920 to 1440, 1440 to 1080)
        val got = slot.start(
            sizes,
            setUp = { _, size ->
                asked += size
                // the encoder refuses the largest
                if (size.first == 4096) throw IllegalStateException("too large")
                "surface ${size.first}"
            },
            // the camera refuses the next one next to its full-size stills
            attach = { it == "surface 1440" },
            release = { it.released++ },
        )
        assertEquals("surface 1440", got)
        assertEquals(sizes, asked)
        val enc = slot.encoder!!
        assertEquals(1, enc.released)

        // the next film keeps the encoder
        slot.start(listOf(1440 to 1080), { _, _ -> "again" }, { true }, { it.released++ })
        assertSame(enc, slot.encoder)
        assertEquals(1, made)
    }

    @Test
    fun noSizeTakenSaysTheLastRefusal() {
        val slot = FilmSlot(clock(34), realtime = true) { Encoder() }
        try {
            slot.start(listOf(1920 to 1440, 1440 to 1080), { _, size -> size }, { false }, { it.released++ })
            fail("a size was taken")
        } catch (e: FilmSlot.Refused) {
            assertEquals("it refused a 1440x1080 video next to them", e.why)
        }
        assertEquals(2, slot.encoder!!.released)
        try {
            slot.start(listOf(640 to 480), { _, _ -> throw IllegalArgumentException("no such size") }, { true }, { it.released++ })
            fail("a size was taken")
        } catch (e: FilmSlot.Refused) {
            assertEquals("the encoder cannot be set up for 640x480: no such size", e.why)
        }
    }

    @Test
    fun aCameraThatGoesWhileAttachingReleasesTheEncoder() {
        val slot = FilmSlot(clock(34), realtime = true) { Encoder() }
        try {
            slot.start(listOf(1440 to 1080), { _, size -> size }, { throw HostedCameraException("camera is error") }, { it.released++ })
            fail("the camera's failure was swallowed")
        } catch (e: HostedCameraException) {
            assertEquals("camera is error", e.message)
        }
        assertEquals(1, slot.encoder!!.released)
    }

    @Test
    fun theClocksAreTheSensorClocks() {
        // Android 12, a REALTIME camera: the encoder's frames on the monotonic clock
        val old = FilmSlot(clock(32), realtime = true) { Encoder() }
        assertTrue(old.monotonic)
        assertEquals(SensorClock.MONOTONIC, old.videoTimebase)
        assertEquals(2_000L, old.cameraClock())
        val now = FilmSlot(clock(33), realtime = true) { Encoder() }
        assertFalse(now.monotonic)
        assertEquals(SensorClock.SENSOR, now.videoTimebase)
        // a camera that does not say REALTIME: taken as the monotonic clock
        val unknown = FilmSlot(clock(32), realtime = false) { Encoder() }
        assertFalse(unknown.monotonic)
        assertEquals(1_000L, unknown.cameraClock())
    }
}
