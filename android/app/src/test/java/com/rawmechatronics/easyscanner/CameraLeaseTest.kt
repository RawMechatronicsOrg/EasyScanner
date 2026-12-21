package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.concurrent.ConcurrentLinkedQueue
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference
import kotlin.concurrent.thread

/**
 * [CameraLease]: the scan screen and hosted mode hand the camera over, a new
 * holder waits for the old one's release, and a release that never comes
 * times out saying why (`docs/SENSOR_HEAD.md`, step 4, R7).
 */
class CameraLeaseTest {
    @Test
    fun aNewHolderWaitsForTheOldOnesRelease() {
        val lease = CameraLease(waitMs = 5000)
        val asked = CountDownLatch(1)
        val scan = lease.acquire(SCAN) { asked.countDown() }
        val got = AtomicReference<CameraLease.Hold>()
        val hosted = thread { got.set(lease.acquire(HOSTED) {}) }

        assertTrue("the scan screen is asked to give the camera up", asked.await(1, TimeUnit.SECONDS))
        assertTrue(scan.revoked)
        Thread.sleep(100)
        assertNull("hosted mode does not have it before the scan screen's release", got.get())
        assertEquals(SCAN, lease.holder)

        scan.release()
        hosted.join(1000)
        assertEquals(HOSTED, got.get().who)
        assertNull(got.get().late)
        assertEquals(HOSTED, lease.holder)
    }

    @Test
    fun aReleaseThatNeverComesTimesOutSayingWhy() {
        val lease = CameraLease(waitMs = 150)
        val stuck = lease.acquire(SCAN) {}
        val t0 = System.nanoTime()
        val hosted = lease.acquire(HOSTED) {}
        val waitedMs = (System.nanoTime() - t0) / 1_000_000

        assertTrue("waited $waitedMs ms", waitedMs >= 140)
        assertEquals("the scan screen did not give the camera up within 150 ms", hosted.late)
        assertEquals(HOSTED, lease.holder)
        // the release that comes after all changes nothing for the holder after it
        stuck.release()
        assertEquals(HOSTED, lease.holder)
        hosted.release()
        assertNull(lease.holder)
    }

    @Test
    fun tryAcquireTakesAFreeCameraOnlyAndAsksNobody() {
        val lease = CameraLease()
        val asked = AtomicBoolean(false)
        val hosted = lease.tryAcquire(HOSTED) { asked.set(true) }!!
        assertNull(lease.tryAcquire(SCAN) {})
        assertFalse(asked.get())
        hosted.release()
        hosted.release()
        assertNull(lease.holder)
        assertEquals(SCAN, lease.tryAcquire(SCAN) {}?.who)
    }

    /**
     * R7 as a race: the two modes take the camera from each other again and
     * again, each closing it on its own camera thread, which takes a moment,
     * before it releases. The scan screen gives the camera up when asked
     * (MainActivity); hosted mode only when it stops (HostedService). A
     * camera device opened while the other mode's is still open is what the
     * lease is there to prevent.
     */
    @Test
    fun theTwoModesHandTheCameraOverAndNeverHoldItAtOnce() {
        val lease = CameraLease(waitMs = 5000)
        val device = AtomicReference<String?>(null)
        val wrong = ConcurrentLinkedQueue<String>()
        val opens = AtomicInteger()

        class Mode(val who: String, val yields: Boolean) {
            val cameraThread = Executors.newSingleThreadExecutor()
            /** The hold this mode's device is open under; on the camera thread. */
            var openUnder: CameraLease.Hold? = null

            /** Closes what [h] opened (a late ask for an older hold closes nothing), then releases [h]. */
            fun close(h: CameraLease.Hold) = cameraThread.execute {
                if (openUnder === h) {
                    openUnder = null
                    Thread.sleep(1) // the device closes in the camera service
                    if (!device.compareAndSet(who, null)) wrong += "$who's device was not its own at the close"
                }
                h.release()
            }

            fun use(times: Int) = repeat(times) {
                val h = lease.acquire(who) { if (yields) close(it) }
                h.late?.let { wrong += it }
                // the open runs on the camera thread, after this mode's earlier close; a mode asked to give
                // the camera up before it opened does not open (MainActivity's grant)
                cameraThread.submit(Runnable {
                    if (yields && h.revoked) return@Runnable
                    val other = device.get()
                    if (!device.compareAndSet(null, who)) {
                        wrong += "$who opened while $other held the camera"
                    } else {
                        openUnder = h
                        opens.incrementAndGet()
                    }
                }).get()
                Thread.sleep((0L..2L).random())
                close(h)
            }
        }

        val scan = Mode(SCAN, yields = true)
        val hosted = Mode(HOSTED, yields = false)
        val a = thread { scan.use(200) }
        val b = thread { hosted.use(200) }
        a.join(30_000)
        b.join(30_000)
        scan.cameraThread.shutdown()
        hosted.cameraThread.shutdown()
        assertTrue(scan.cameraThread.awaitTermination(5, TimeUnit.SECONDS))
        assertTrue(hosted.cameraThread.awaitTermination(5, TimeUnit.SECONDS))

        assertEquals(emptyList<String>(), wrong.toList())
        // hosted mode opens every time; the scan screen each time it was not asked first
        assertTrue("opens ${opens.get()}", opens.get() >= 200)
        assertNull(device.get())
        assertNull(lease.holder)
    }

    private companion object {
        const val SCAN = "the scan screen"
        const val HOSTED = "hosted mode"
    }
}
