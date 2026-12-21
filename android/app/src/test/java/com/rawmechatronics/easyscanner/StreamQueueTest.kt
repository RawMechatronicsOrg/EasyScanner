package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer

/**
 * The phone's send queue (`docs/STREAM.md`, "Keeping the delay down"): no
 * more than 150 ms of video waits, the frames dropped are those nothing can
 * be decoded from, the encoder is asked for a key frame once per drop, a
 * ping goes ahead of everything, and nothing else is ever dropped.
 */
class StreamQueueTest {
    private fun frame(ptsUs: Long, key: Boolean) =
        StreamProtocol.frame(ptsUs, if (key) StreamProtocol.FLAG_KEY else 0, """{"ts_ns":${ptsUs * 1000}}""", ByteBuffer.wrap(ByteArray(10)))

    private fun other(n: Int) = StreamProtocol.json(StreamProtocol.STATUS, """{"n":$n}""")

    private fun StreamQueue.drain(): List<StreamQueue.Item> = generateSequence { take(0) }.toList()

    private fun StreamQueue.offer(ptsUs: Long, key: Boolean) = video(ptsUs, key, frame(ptsUs, key))

    @Test
    fun aConnectionsVideoBeginsWithAKeyFrame() {
        val q = StreamQueue()
        assertFalse(q.offer(0, key = false))
        assertEquals(0, q.size)
        assertEquals(1L, q.framesDropped)
        assertFalse(q.offer(33_000, key = true))
        assertFalse(q.offer(66_000, key = false))
        assertEquals(listOf(33_000L, 66_000L), q.drain().map { it.ptsUs })
        assertEquals(3L, q.framesEncoded)
        // a new connection: no video until a key frame again
        q.reset()
        assertFalse(q.offer(100_000, key = false))
        assertEquals(0, q.size)
    }

    @Test
    fun moreThan150msOfVideoDropsWhatCannotBeDecodedAndAsksForAKeyFrameOnce() {
        val q = StreamQueue()
        q.offer(0, key = true)
        q.other(other(1))
        for (i in 1..4) assertFalse(q.offer(i * 33_333L, key = false))
        assertEquals(133.332, q.queueMs, 0.001)
        // the fifth frame passes 150 ms: every frame that is not a key frame goes, the new one too
        assertTrue("the encoder is asked for a key frame", q.offer(5 * 33_333L, key = false))
        assertEquals(1L, q.keyFramesAsked)
        assertEquals(5L, q.framesDropped)
        // until it comes, no video is queued, and it is not asked for again
        assertFalse(q.offer(6 * 33_333L, key = false))
        assertEquals(6L, q.framesDropped)
        // the key frame comes 233 ms after the one waiting: that one goes, the new one stays
        assertFalse(q.offer(7 * 33_333L, key = true))
        val left = q.drain()
        assertEquals("the status is never dropped", listOf(StreamProtocol.STATUS, StreamProtocol.FRAME), left.map { it.type })
        assertEquals(7 * 33_333L, left[1].ptsUs)
        assertEquals(7L, q.framesDropped)
        assertEquals(1L, q.keyFramesAsked)
    }

    @Test
    fun keyFramesGoTooOldestFirstWhileTheQueueHoldsTooMuch() {
        val q = StreamQueue()
        for (i in 0..3) q.offer(i * 60_000L, key = true)
        // 0, 60, 120 ms; the fourth at 180 ms makes 180: the oldest key frame goes, and the newest stays
        assertEquals(listOf(60_000L, 120_000L, 180_000L), q.drain().map { it.ptsUs })
        assertEquals(1L, q.framesDropped)
        assertEquals("the newest is a key frame: nothing to ask", 0L, q.keyFramesAsked)
    }

    @Test
    fun aPingGoesAheadOfEverythingButThePingsBeforeIt() {
        val q = StreamQueue()
        q.offer(0, key = true)
        q.other(other(1))
        q.ping(StreamProtocol.clockPing(1))
        q.ping(StreamProtocol.clockPing(2))
        val items = q.drain()
        assertEquals(listOf(true, true, false, false), items.map { it.ping })
        assertEquals(listOf(1L, 2L), items.take(2).map { StreamProtocol.pingSeq(it.bytes) })
    }

    @Test
    fun aConnectionThatEndsLosesWhatWasQueuedForIt() {
        val q = StreamQueue()
        q.offer(0, key = true)
        q.offer(33_000, key = false)
        q.other(other(1))
        val before = q.currentEpoch
        val epoch = q.reset()
        assertEquals(before + 1, epoch)
        assertEquals(0, q.size)
        assertEquals(2L, q.framesDropped)
        q.offer(66_000, key = true)
        val item = q.take(0)!!
        assertEquals(epoch, item.epoch)
        q.discarded(item)
        assertEquals(3L, q.framesDropped)
    }

    @Test
    fun theCountersCountWhatWasWritten() {
        val q = StreamQueue()
        q.offer(0, key = true)
        q.other(StreamProtocol.encode(StreamMessage.Still("{}", ByteArray(5))))
        // a still not yet written counts against the host's still requests
        assertEquals(1, q.stillsWaiting)
        for (item in q.drain()) q.sent(item)
        assertEquals(0, q.stillsWaiting)
        assertEquals(1L, q.framesSent)
        assertEquals(1L, q.stillsSent)
        assertEquals(frame(0, true).size + 5L + 4 + 2 + 5, q.bytesSent)
        assertTrue(q.lost())
        assertFalse("waiting for a key frame already", q.lost())
        assertEquals(1L, q.keyFramesAsked)
        assertEquals(2L, q.framesDropped)
        q.keyFrameAsked()
        assertEquals(2L, q.keyFramesAsked)
    }

    @Test
    fun aSealedQueueSendsItsLastAndTakesNothingMore() {
        val q = StreamQueue()
        q.offer(0, key = true)
        val end = StreamProtocol.json(StreamProtocol.END, "{}")
        q.seal(end)
        q.other(other(2))
        assertFalse(q.offer(33_000, key = true))
        assertFalse(q.drained)
        q.take(0)
        assertSame(end, q.take(0)!!.bytes)
        assertTrue(q.drained)
        assertNull(q.take(1000))
        q.close()
        assertNull(q.take(0))
    }

    @Test
    fun aWaitingWriterWakesForAMessage() {
        val q = StreamQueue()
        val t = Thread {
            Thread.sleep(50)
            q.other(other(1))
        }
        t.start()
        val started = System.nanoTime()
        assertEquals(StreamProtocol.STATUS, q.take(5000)!!.type)
        assertTrue((System.nanoTime() - started) / 1_000_000 < 4000)
        t.join()
    }
}
