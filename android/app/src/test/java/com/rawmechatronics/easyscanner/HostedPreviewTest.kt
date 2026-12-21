package com.rawmechatronics.easyscanner

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.TimeUnit

/** The preview's JPEGs: one at a time, off the offering thread, at most one a period. */
class HostedPreviewTest {
    private val ms = 1_000_000L
    private val queued = ArrayDeque<Runnable>()
    private var copies = 0
    private var failCompress = false
    private val preview = HostedPreview(100 * ms, { queued.addLast(it) }) { f ->
        if (failCompress) throw IllegalArgumentException("bad frame")
        byteArrayOf(f.nv21[0])
    }

    private fun image(b: Int): () -> HostedPreview.Frame = {
        copies++
        HostedPreview.Frame(byteArrayOf(b.toByte()), 2, 2)
    }

    @Test
    fun anImageOfferedWhileAJpegIsMadeIsDroppedUncopied() {
        assertTrue(preview.offer(0, image(1)))
        assertNull(preview.latest)
        // the compression has not run: later images are dropped, and not even copied
        assertFalse(preview.offer(150 * ms, image(2)))
        assertFalse(preview.offer(300 * ms, image(3)))
        assertEquals(1, copies)
        queued.removeFirst().run()
        assertEquals(1L, preview.latest!!.first)
        assertArrayEquals(byteArrayOf(1), preview.latest!!.second)
        // done: the next one is taken
        assertTrue(preview.offer(400 * ms, image(4)))
        queued.removeFirst().run()
        assertEquals(2L, preview.latest!!.first)
        assertArrayEquals(byteArrayOf(4), preview.latest!!.second)
    }

    @Test
    fun atMostOneImageAPeriod() {
        assertTrue(preview.offer(0, image(1)))
        queued.removeFirst().run()
        assertFalse(preview.offer(99 * ms, image(2)))
        assertTrue(preview.offer(100 * ms, image(3)))
        assertEquals(2, copies)
    }

    @Test
    fun aJpegThatCannotBeMadeLeavesTheLastOneAndTheNextIsTaken() {
        assertTrue(preview.offer(0, image(1)))
        queued.removeFirst().run()
        failCompress = true
        assertTrue(preview.offer(100 * ms, image(2)))
        queued.removeFirst().run()
        assertArrayEquals(byteArrayOf(1), preview.latest!!.second)
        failCompress = false
        assertTrue(preview.offer(200 * ms, image(3)))
        queued.removeFirst().run()
        assertArrayEquals(byteArrayOf(3), preview.latest!!.second)
    }

    @Test
    fun aCopyThatFailsDoesNotWedgeIt() {
        val thrown = runCatching { preview.offer(0) { throw IllegalStateException("image closed") } }
        assertTrue(thrown.isFailure)
        assertTrue(preview.offer(1 * ms, image(1)))
    }

    @Test
    fun aClosedPreviewDropsTheImage() {
        val closed = HostedPreview(100 * ms, { throw RejectedExecutionException("shut down") }) { it.nv21 }
        assertFalse(closed.offer(0, image(1)))
        assertNull(closed.latest)
    }

    @Test
    fun theJpegIsMadeOnTheExecutorsThread() {
        val pool = Executors.newSingleThreadExecutor { Thread(it, "preview-test") }
        try {
            val done = CountDownLatch(1)
            var thread: String? = null
            val real = HostedPreview(100 * ms, pool) { f ->
                thread = Thread.currentThread().name
                done.countDown()
                f.nv21
            }
            assertTrue(real.offer(0, image(7)))
            assertTrue(done.await(5, TimeUnit.SECONDS))
            assertEquals("preview-test", thread)
            assertNotEquals(Thread.currentThread().name, thread)
        } finally {
            pool.shutdownNow()
        }
    }
}
