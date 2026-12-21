package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.concurrent.CountDownLatch
import java.util.concurrent.atomic.AtomicReference

/**
 * The pairing of the analysis frames with their capture results for the
 * phone's engine ([FrameMetaStore]), with synthetic results: a frame's own
 * result, a timestamp a microsecond off, the newest result for a frame whose
 * own has not come, none only before the first, a value not reported, the
 * trimming, a clock that went back, and the camera's and the processing
 * thread at once.
 */
class FrameMetaStoreTest {
    /** 30 fps on the camera clock, from a boot-time origin. */
    private fun ts(i: Int) = 218_388_000_000_000L + i * 33_333_333L

    /** Frame [i]'s result: an exposure of 4 ms + [i] µs, so each frame's values are its own. */
    private fun result(tsNs: Long, i: Int, skewNs: Long? = 16_500_000L) =
        FilmFrame(tsNs, i.toLong(), 4_000_000L + i * 1_000L, 200, skewNs, 33_333_333L, 2.22f)

    /** What the engine gets from [result] of frame [i]. */
    private fun meta(i: Int) = FrameMeta(4_000_000L + i * 1_000L, 16_500_000L, 33_333_333L)

    @Test
    fun aFrameGetsItsOwnResultsValues() {
        val s = FrameMetaStore()
        for (i in 0..2) s.add(result(ts(i), i))
        assertEquals(meta(1), s.forFrame(ts(1)))
        assertEquals(meta(0), s.forFrame(ts(0)))
        assertEquals(meta(2), s.forFrame(ts(2)))
    }

    @Test
    fun aTimestampAMicrosecondOffIsStillItsFramesAndOneNanosecondMoreIsNot() {
        val s = FrameMetaStore()
        for (i in 0..2) s.add(result(ts(i), i))
        assertEquals(meta(1), s.forFrame(ts(1) + 1_000))
        assertEquals(meta(1), s.forFrame(ts(1) - 1_000))
        // further off: no frame's own, so the newest stands in
        assertEquals(meta(2), s.forFrame(ts(1) + 1_001))
        assertEquals(meta(2), s.forFrame(ts(1) - 1_001))
    }

    @Test
    fun aFrameWhoseResultHasNotComeGetsTheNewestResultsValues() {
        val s = FrameMetaStore()
        s.add(result(ts(0), 0))
        s.add(result(ts(1), 1))
        assertEquals(meta(1), s.forFrame(ts(2)))
        // its result comes: it has its own now, a later frame without one the newest, an earlier one still its own
        s.add(result(ts(2), 2))
        assertEquals(meta(2), s.forFrame(ts(2)))
        assertEquals(meta(2), s.forFrame(ts(3)))
        assertEquals(meta(0), s.forFrame(ts(0)))
    }

    @Test
    fun onlyBeforeTheFirstResultDoesAFrameGetNone() {
        val s = FrameMetaStore()
        assertEquals(FrameMeta(-1L, -1L, -1L), FrameMeta.NONE)
        assertEquals(FrameMeta.NONE, s.forFrame(ts(0)))
        s.add(result(ts(5), 5))
        // even a frame from before that result: never none again
        assertEquals(meta(5), s.forFrame(ts(0)))
        assertEquals(meta(5), s.forFrame(ts(9)))
    }

    @Test
    fun aValueTheResultDidNotReportIsMinusOneAndAZeroSkewIsAValue() {
        val s = FrameMetaStore()
        s.add(FilmFrame(ts(0), 0L, null, null, null, null, null))
        assertEquals(FrameMeta.NONE, s.forFrame(ts(0)))
        s.add(result(ts(1), 1, skewNs = null))
        assertEquals(FrameMeta(4_001_000L, -1L, 33_333_333L), s.forFrame(ts(1)))
        // a global shutter reports a skew of 0
        s.add(result(ts(2), 2, skewNs = 0L))
        assertEquals(FrameMeta(4_002_000L, 0L, 33_333_333L), s.forFrame(ts(2)))
    }

    @Test
    fun resultsASecondBehindTheNewestAreForgottenAndTheNewestStays() {
        val s = FrameMetaStore()
        for (i in 0 until 300) s.add(result(ts(i), i))
        // a second at 30 fps: the newest and the 30 before it
        assertEquals(31, s.size)
        assertEquals(meta(269), s.forFrame(ts(269)))
        // frame 268's result is forgotten: the newest stands in
        assertEquals(meta(299), s.forFrame(ts(268)))
        assertEquals(meta(299), s.forFrame(ts(0)))
        // a shorter memory
        val short = FrameMetaStore(keepNs = 100_000_000L)
        for (i in 0 until 300) short.add(result(ts(i), i))
        assertEquals(4, short.size)
    }

    @Test
    fun theNewestIsTheResultAddedLastEvenOnAClockBehindTheOneBefore() {
        // a camera on CLOCK_BOOTTIME, then one on CLOCK_MONOTONIC, which lags by the time the phone slept
        val s = FrameMetaStore()
        for (i in 1000..1002) s.add(result(ts(i), i))
        s.add(result(ts(0), 7))
        assertEquals(meta(7), s.forFrame(ts(0)))
        assertEquals(meta(7), s.forFrame(ts(1)))
        s.add(result(ts(1), 8))
        assertEquals(meta(8), s.forFrame(ts(1)))
        assertEquals(meta(8), s.forFrame(ts(2)))
    }

    @Test
    fun theCamerasThreadAddsWhileTheProcessingThreadAsks() {
        val s = FrameMetaStore()
        val n = 20_000
        val failure = AtomicReference<Throwable?>(null)
        val start = CountDownLatch(1)
        fun guarded(body: () -> Unit) = Thread {
            try {
                start.await()
                body()
            } catch (t: Throwable) {
                failure.compareAndSet(null, t)
            }
        }
        val camera = guarded { for (i in 0 until n) s.add(result(ts(i), i)) }
        val processing = guarded {
            for (i in 0 until n) {
                val m = s.forFrame(ts(i))
                if (m == FrameMeta.NONE) continue
                // one result's values, whole: frame k's
                val k = ((m.exposureNs - 4_000_000L) / 1_000L).toInt()
                assertTrue("frame $k of $n", k in 0 until n)
                assertEquals(meta(k), m)
            }
        }
        camera.start()
        processing.start()
        start.countDown()
        camera.join(10_000)
        processing.join(10_000)
        assertFalse("the camera's thread is still adding", camera.isAlive)
        assertFalse("the processing thread is still asking", processing.isAlive)
        assertNull(failure.get())
        // what is left is as one thread would have left it
        assertEquals(31, s.size)
        for (i in n - 31 until n) assertEquals(meta(i), s.forFrame(ts(i)))
    }
}
