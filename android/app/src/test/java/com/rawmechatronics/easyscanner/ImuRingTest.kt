package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * The process's one IMU source and its cursors ([ImuRing], [ImuSource];
 * `docs/SENSOR_HEAD.md`, step 7, R6): two consumers each get every sample,
 * one's `listen` leaves the other's samples and count alone, `startAt`, and
 * the sensors at the fastest rate a listening cursor asked for.
 */
class ImuRingTest {
    /** What one drain handed on: the timestamps by kind. */
    private fun drained(drain: ((Int, Int, LongArray, FloatArray) -> Unit) -> Unit): Map<Int, List<Long>> {
        val got = sortedMapOf<Int, MutableList<Long>>()
        drain { kind, n, ts, _ -> got.getOrPut(kind) { mutableListOf() } += ts.take(n) }
        return got
    }

    private fun ImuRing.Cursor.take() = drained(this::drain)
    private fun HostedImu.take() = drained(this::drain)

    private fun ImuRing.both(range: Iterable<Long>) {
        for (t in range) {
            add(ImuSource.KIND_GYRO, t, t.toFloat(), 0f, 0f)
            add(ImuSource.KIND_ACCEL, t, 0f, t.toFloat(), 9.81f)
        }
    }

    private val gyroAccel = listOf(ImuSource.KIND_GYRO, ImuSource.KIND_ACCEL)

    // ── the ring ─────────────────────────────────────────────────────────────

    @Test
    fun twoCursorsEachGetEverySample() {
        val ring = ImuRing()
        val a = ring.cursor(gyroAccel)
        val b = ring.cursor(gyroAccel)
        ring.both(1L..5L)
        assertEquals(mapOf(1 to (1L..5L).toList(), 2 to (1L..5L).toList()), a.take())
        ring.both(6L..20L)
        assertEquals((6L..20L).toList(), a.take()[1])
        // b drained nothing so far: it has all of them, a's drains took none of its
        val all = (1L..20L).toList()
        assertEquals(mapOf(1 to all, 2 to all), b.take())
        assertEquals(0L, a.dropped)
        assertEquals(0L, b.dropped)
        assertTrue(a.take().isEmpty())
    }

    @Test
    fun oneCursorsRestartLeavesTheOtherAlone() {
        val ring = ImuRing(capacity = 8)
        val a = ring.cursor(gyroAccel)
        val b = ring.cursor(gyroAccel)
        ring.both(1L..5L)
        // a listens again: what it left undrained is dropped, b's is not
        a.restart()
        ring.both(6L..7L)
        assertEquals(listOf(6L, 7L), a.take()[1])
        assertEquals((1L..7L).toList(), b.take()[1])

        // b stalls past the ring, a keeps up: only b lost samples, and a's restart does not reset b's count
        for (t in 8L..27L) {
            ring.both(t..t)
            a.take()
        }
        assertEquals(0L, a.dropped)
        assertEquals(12L * 2, b.dropped)
        a.restart()
        assertEquals(24L, b.dropped)
        assertEquals((20L..27L).toList(), b.take()[1])
        assertEquals(24L, b.dropped)
        b.restart()
        assertEquals(0L, b.dropped)
    }

    @Test
    fun startAtTakesWhatTheRingStillHoldsFromThatTimeOn() {
        val ring = ImuRing()
        ring.both(100L..1000L step 100)
        val fromNow = ring.cursor(gyroAccel)
        val from450 = ring.cursor(gyroAccel, startAt = 450L)
        ring.both(1100L..1100L)
        assertEquals(listOf(1100L), fromNow.take()[1])
        assertEquals(listOf(500L, 600L, 700L, 800L, 900L, 1000L, 1100L), from450.take()[1])
        // and again, on a cursor that was listening
        fromNow.restart(startAt = 1000L)
        assertEquals(listOf(1000L, 1100L), fromNow.take()[2])
    }

    @Test
    fun anEndedCursorKeepsWhatCameAndNothingAfter() {
        val ring = ImuRing()
        val a = ring.cursor(gyroAccel)
        ring.both(1L..3L)
        a.end()
        assertFalse(a.open)
        ring.both(4L..6L)
        assertEquals((1L..3L).toList(), a.take()[1])
        assertTrue(a.take().isEmpty())
        a.restart()
        assertTrue(a.open)
        ring.both(7L..7L)
        assertEquals(listOf(7L), a.take()[1])
    }

    @Test
    fun aSampleThatComesTwiceIsKeptOnce() {
        val ring = ImuRing()
        val a = ring.cursor(listOf(ImuSource.KIND_GYRO))
        // a sensor listened to at two rates for a moment hands each sample to both listeners
        assertTrue(ring.add(1, 10L, 0f, 0f, 0f))
        assertTrue(ring.add(1, 20L, 0f, 0f, 0f))
        assertFalse(ring.add(1, 10L, 0f, 0f, 0f))
        assertFalse(ring.add(1, 20L, 0f, 0f, 0f))
        assertTrue(ring.add(1, 30L, 0f, 0f, 0f))
        assertEquals(listOf(10L, 20L, 30L), a.take()[1])
    }

    // ── the source ───────────────────────────────────────────────────────────

    /** SensorManager as the source sees it: every listener of a sensor gets each of its samples; one thread, this one. */
    private class FakeSensors(kinds: List<Int> = ImuSource.ALL_KINDS) : ImuSensors {
        override val sensors = kinds.map { ImuSensor(it, "Fake $it", "Test", 0.001f, 40f, 1000) }

        class Feed(val kind: Int, val periodUs: Int, val sample: (Long, Float, Float, Float) -> Unit)

        val feeds = ArrayList<Feed>()

        override fun listen(kind: Int, periodUs: Int, sample: (ts: Long, x: Float, y: Float, z: Float) -> Unit): Any =
            Feed(kind, periodUs, sample).also { feeds += it }

        override fun unlisten(handle: Any) {
            feeds.remove(handle)
        }

        override fun post(block: () -> Unit): Boolean {
            block()
            return true
        }

        fun emit(kind: Int, ts: Long) = feeds.filter { it.kind == kind }.forEach { it.sample(ts, ts.toFloat(), 0f, 0f) }

        fun both(range: LongRange) = range.forEach { emit(1, it); emit(2, it) }

        /** The periods each kind is listened to at. */
        fun periods(kind: Int) = feeds.filter { it.kind == kind }.map { it.periodUs }
    }

    /**
     * R6: a recording and a stream in hosted mode (or the engine beside a
     * PC stream) each drain the process's sensors. Before step 7 both had
     * the one source ([HostedCamera2.imu] handed every caller the same
     * [ImuSource]) and split the samples between them.
     */
    @Test
    fun twoConsumersOfTheSourceEachGetEverySample() {
        val hw = FakeSensors()
        val src = ImuSource(hw)
        val recording: HostedImu = src.cursor()
        val stream: HostedImu = src.cursor()
        recording.listen(400)
        stream.listen(400)
        hw.both(1L..5L)
        assertEquals((1L..5L).toList(), recording.take()[1])
        hw.both(6L..10L)
        assertEquals((6L..10L).toList(), recording.take()[1])
        val all = (1L..10L).toList()
        assertEquals(mapOf(1 to all, 2 to all), stream.take())
        assertEquals(0L, recording.dropped)
        assertEquals(0L, stream.dropped)
    }

    @Test
    fun oneConsumersListenLeavesTheOthersSamplesAndCountAlone() {
        val hw = FakeSensors(listOf(1))
        val src = ImuSource(hw)
        val recording = src.cursor()
        val stream = src.cursor()
        recording.listen(1000)
        stream.listen(1000)
        // the recording stalls past the ring; the stream keeps up
        for (t in 1L..(ImuRing.MAX_SAMPLES + 100L)) {
            hw.emit(1, t)
            if (t % 50 == 0L) stream.take()
        }
        assertEquals(100L, recording.dropped)
        assertEquals(0L, stream.dropped)
        // a stream that opens again: the recording's samples and its count stay
        stream.listen(400)
        assertEquals(100L, recording.dropped)
        val got = recording.take()[1]!!
        assertEquals(ImuRing.MAX_SAMPLES, got.size)
        assertEquals(101L, got.first())
        assertEquals(0L, stream.dropped)
    }

    @Test
    fun theSensorsRunAtTheFastestRateAListeningCursorAskedFor() {
        val hw = FakeSensors()
        val src = ImuSource(hw)
        // the scan: 200 Hz, calibrated only
        src.start()
        assertEquals(listOf(5000), hw.periods(1))
        assertEquals(emptyList<Int>(), hw.periods(3))
        // a hosted stream at 400 Hz: faster for everyone, the uncalibrated sensors on
        val stream = src.cursor(owner = this)
        stream.listen(400)
        assertEquals(listOf(2500), hw.periods(1))
        assertEquals(listOf(2500), hw.periods(3))
        // the scan gets every sample at the faster rate, the stream its kinds
        hw.both(1L..3L)
        hw.emit(3, 1L)
        assertEquals(mapOf(1 to listOf(1L, 2L, 3L), 2 to listOf(1L, 2L, 3L)), src.take())
        assertEquals(listOf(1, 2, 3), stream.take().keys.toList())
        // the stream goes: back to the scan's rate, the uncalibrated sensors off
        stream.stopListening()
        assertEquals(listOf(5000), hw.periods(1))
        assertEquals(emptyList<Int>(), hw.periods(3))
        src.stop()
        assertTrue(hw.feeds.isEmpty())
    }

    @Test
    fun aStoppedCursorKeepsWhatCameAndNothingAfter() {
        val hw = FakeSensors()
        val src = ImuSource(hw)
        src.start()
        val recording = src.cursor()
        recording.listen(200)
        hw.both(1L..3L)
        recording.stopListening()
        // the scan still runs the sensors: nothing more is the recording's
        hw.both(4L..6L)
        assertEquals((1L..3L).toList(), recording.take()[1])
        assertTrue(recording.take().isEmpty())
        assertEquals((1L..6L).toList(), src.take()[1])
        // the scan stops and starts again: what came between is not its
        src.stop()
        val other = src.cursor()
        other.listen(200)
        hw.both(7L..8L)
        src.start()
        hw.both(9L..9L)
        assertEquals(listOf(9L), src.take()[1])
        assertEquals((7L..9L).toList(), other.take()[1])
    }

    @Test
    fun stopAllStopsOnlyTheOwnersCursors() {
        val hw = FakeSensors()
        val src = ImuSource(hw)
        val hosted = Any()
        src.start()
        src.cursor(owner = hosted).listen(400)
        src.cursor(owner = hosted).listen(100)
        assertEquals(listOf(2500), hw.periods(1))
        src.stopAll(hosted)
        assertEquals(listOf(5000), hw.periods(1))
        assertEquals(emptyList<Int>(), hw.periods(4))
    }

    /**
     * The scan's local engine and a phone-led stream on the same source: the
     * stream drains its own cursor (kinds 1 and 2 at 200 Hz, as `PhoneLed`
     * opens it), and the scan's samples stay for the scan.
     */
    @Test
    fun aStreamsCursorLeavesTheScansSamplesToTheScan() {
        val hw = FakeSensors()
        val src = ImuSource(hw)
        val stream = src.cursor(listOf(ImuSource.KIND_GYRO, ImuSource.KIND_ACCEL), owner = this)
        src.start()
        stream.listen(ImuSource.REQUESTED_HZ)
        hw.both(1L..5L)
        assertEquals(listOf(1, 2), stream.sensors.map { it.kind })
        assertEquals(mapOf(1 to (1L..5L).toList(), 2 to (1L..5L).toList()), stream.take())
        assertEquals(mapOf(1 to (1L..5L).toList(), 2 to (1L..5L).toList()), src.take())
        // the stream pauses (the screen): the scan goes on alone, and the stream listens again from now
        stream.stopListening()
        hw.both(6L..8L)
        assertEquals(mapOf(1 to (6L..8L).toList(), 2 to (6L..8L).toList()), src.take())
        stream.listen(ImuSource.REQUESTED_HZ)
        hw.both(9L..9L)
        assertEquals(listOf(9L), stream.take()[1])
        assertEquals(0L, stream.dropped)
        assertEquals(0L, src.dropped)
    }
}
