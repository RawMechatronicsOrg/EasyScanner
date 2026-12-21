package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * [SensorClock] on a phone made up here: the bracketed `boot_minus_mono_ns`
 * and the read it keeps, the sleep test, the camera clock and the timebase
 * rule (`docs/CAPTURE.md`, "Clocks"; `docs/SENSOR_HEAD.md`, step 1).
 */
class SensorClockTest {
    /**
     * A phone's two clocks on one timeline: time awake moves both, a sleep
     * only the boot clock. Every read takes [READ_NS]; a [stalls] entry is
     * time lost just before a read, the thread preempted.
     */
    private class Phone(var bootMinusMono: Long = 86_400_123_456_789L) {
        var monoNs = 5_000_000_000L
        val stalls = ArrayDeque<Long>()

        private fun read(): Long {
            monoNs += READ_NS + (stalls.removeFirstOrNull() ?: 0L)
            return monoNs
        }

        fun mono(): Long = read()
        fun boot(): Long = read() + bootMinusMono
        fun awake(ns: Long) { monoNs += ns }
        fun sleep(ns: Long) { bootMinusMono += ns }
        fun clock(sdk: Int = 34) = SensorClock(::boot, ::mono, sdk)

        companion object {
            const val READ_NS = 300L
        }
    }

    @Test
    fun aPreemptedReadIsNotTakenAndAPlainOneWouldLookLikeASleep() {
        val phone = Phone()
        val clock = phone.clock()
        // the first of three reads (mono, boot, mono) loses 3 ms between its mono and its boot
        phone.stalls.addAll(listOf(0L, 3_000_000L))
        assertEquals(phone.bootMinusMono, clock.bootMinusMono())

        // a plain read, boot then mono, preempted the same way: 3 ms off, which is more than a sleep
        phone.stalls.addAll(listOf(0L, 3_000_000L))
        val plain = phone.boot() - phone.mono()
        assertEquals(phone.bootMinusMono - Phone.READ_NS - 3_000_000L, plain)
        assertTrue(SensorClock.slept(phone.bootMinusMono, plain))
    }

    @Test
    fun theTightestOfTheThreeBracketsIsKeptWhereverItComes() {
        val phone = Phone()
        val clock = phone.clock()
        // the first two reads preempted, between boot and the second mono and between the first mono and boot
        phone.stalls.addAll(listOf(0L, 0L, 2_000_000L, 0L, 700_000L))
        assertEquals(phone.bootMinusMono, clock.bootMinusMono())
        // all three preempted: the least of them counts, by half its time
        phone.stalls.addAll(listOf(0L, 900_000L, 0L, 0L, 40_000L, 0L, 0L, 400_000L))
        assertEquals(phone.bootMinusMono + 20_000L, clock.bootMinusMono())
        // the reads asked for, as many as that
        phone.stalls.addAll(listOf(0L, 900_000L))
        assertEquals(phone.bootMinusMono + 450_000L, SensorClock.bracketed(phone::boot, phone::mono, reads = 1))
    }

    @Test
    fun aSleepOverAMillisecondIsSeenTimeAwakeAndPreemptionsAreNot() {
        val phone = Phone()
        val clock = phone.clock()
        val open = clock.bootMinusMono()
        // ten minutes awake, and reads preempted by 50 ms: both clocks moved alike
        phone.awake(600_000_000_000L)
        phone.stalls.addAll(listOf(0L, 50_000_000L, 0L, 0L, 50_000_000L))
        assertFalse(SensorClock.slept(open, clock.bootMinusMono()))
        // asleep for 0.9 ms: within what the reads may disagree by
        phone.sleep(900_000L)
        assertFalse(SensorClock.slept(open, clock.bootMinusMono()))
        // asleep for 0.2 ms more: the monotonic clock stood still for 1.1 ms in all
        phone.sleep(200_000L)
        val now = clock.bootMinusMono()
        assertEquals(open + 1_100_000L, now)
        assertTrue(SensorClock.slept(open, now))
        // either way round, and the bound itself is not a sleep
        assertTrue(SensorClock.slept(now, open))
        assertFalse(SensorClock.slept(0L, SensorClock.SLEPT_NS))
        assertTrue(SensorClock.slept(0L, SensorClock.SLEPT_NS + 1))
    }

    @Test
    fun aRealtimeCameraStampsOnTheBootClockAnyOtherOnTheMonotonicOne() {
        val clock = SensorClock({ 2_000L }, { 1_000L }, 34)
        assertEquals(2_000L, clock.cameraClock(realtime = true)())
        assertEquals(1_000L, clock.cameraClock(realtime = false)())
        assertEquals("realtime", SensorClock.timestampSource(true))
        assertEquals("unknown", SensorClock.timestampSource(false))
        // the name the film files and capture.json have always written
        assertEquals(SensorClock.timestampSource(true), FilmFiles.timestampSource(true))
        assertEquals(SensorClock.timestampSource(false), FilmFiles.timestampSource(false))
    }

    @Test
    fun beforeAndroid13ARealtimeCamerasFilmIsOnTheMonotonicClock() {
        for (sdk in listOf(31, 32)) {
            val clock = SensorClock({ 2_000L }, { 1_000L }, sdk)
            assertTrue(clock.monotonicFilm(realtime = true))
            assertEquals(SensorClock.MONOTONIC, clock.videoTimebase(realtime = true))
            assertEquals(1_000L, clock.filmClock(realtime = true)())
            // a camera that does not stamp REALTIME: its film is on its own clock, the monotonic one
            assertFalse(clock.monotonicFilm(realtime = false))
            assertEquals(SensorClock.SENSOR, clock.videoTimebase(realtime = false))
            assertEquals(1_000L, clock.filmClock(realtime = false)())
        }
        for (sdk in listOf(33, 36)) {
            val clock = SensorClock({ 2_000L }, { 1_000L }, sdk)
            assertFalse(clock.monotonicFilm(realtime = true))
            assertEquals(SensorClock.SENSOR, clock.videoTimebase(realtime = true))
            assertEquals(2_000L, clock.filmClock(realtime = true)())
            assertEquals(SensorClock.SENSOR, clock.videoTimebase(realtime = false))
            assertEquals(1_000L, clock.filmClock(realtime = false)())
        }
        // the names HostedStreamer writes into a stream's clocks
        assertEquals(HostedStreamer.SENSOR, SensorClock.SENSOR)
        assertEquals(HostedStreamer.MONOTONIC, SensorClock.MONOTONIC)
    }
}
