package com.rawmechatronics.easyscanner

import java.util.concurrent.TimeUnit
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock

/**
 * One holder of the camera devices in the process at a time: the scan
 * screen or hosted mode (`docs/SENSOR_HEAD.md`, "What SensorHead owns", R7).
 *
 * A mode that wants the camera [acquire]s it. The mode holding it is asked
 * to give it up (the `revoke` it acquired with, called once), and the new
 * one waits until that one calls [Hold.release], which a holder does once
 * its devices are closed. So a camera is never opened while the last
 * holder's is still open, and the two do not race through the camera
 * service and hosted mode's reopen back-off.
 *
 * A release that does not come within [waitMs] is taken for a holder that
 * is gone: the new one gets the camera anyway, and [Hold.late] says why.
 * The camera service still arbitrates between the two devices then.
 *
 * No Android types: the hand-over is tested on the JVM (`CameraLeaseTest`).
 */
class CameraLease(
    /** How long [acquire] waits for the holder it asked before it takes the camera anyway. */
    val waitMs: Long = WAIT_MS,
) {
    private val lock = ReentrantLock()
    /** Signalled by every release. */
    private val freed = lock.newCondition()
    private var current: Hold? = null

    /** One mode's hold on the camera, from its open to its close. */
    inner class Hold internal constructor(
        /** Who holds it, in words; said when it does not give the camera up in time. */
        val who: String,
        private val revoke: (Hold) -> Unit,
        /** Why the camera was taken without the last holder's release; null when it was handed over. */
        val late: String?,
    ) {
        /** Another mode asked for the camera: this one is to close it and [release] it. */
        @Volatile var revoked = false
            private set
        @Volatile var released = false
            private set

        /**
         * This holder's camera devices are closed: the next holder may open
         * its own. Once; a second call, or one after another took the camera
         * anyway, changes nothing.
         */
        fun release() {
            lock.withLock {
                if (released) return
                released = true
                if (current === this) {
                    current = null
                    freed.signalAll()
                }
            }
        }

        /** Asks this holder to give the camera up, once; outside the lock, on the asking thread. */
        internal fun ask() {
            val first = lock.withLock {
                if (revoked) false else {
                    revoked = true
                    true
                }
            }
            if (first) revoke(this)
        }
    }

    /** Who holds the camera now; null when nobody does. */
    val holder: String? get() = lock.withLock { current?.who }

    /** The camera for [who] when nobody holds it; else null, without waiting and without asking the holder. */
    fun tryAcquire(who: String, revoke: (Hold) -> Unit): Hold? = lock.withLock {
        if (current != null) null else Hold(who, revoke, null).also { current = it }
    }

    /**
     * The camera for [who]. Whoever holds it is asked to give it up and this
     * waits for its release, at most [waitMs] per holder asked; then it
     * takes the camera anyway ([Hold.late]). When several wait, each takes
     * it in turn and asks the next to give it up. Blocks: not on the main
     * thread. [revoke] is what [who] does when the next mode asks: close its
     * devices, then [Hold.release]; a mode that gives the camera up only when
     * it stops does nothing there.
     */
    fun acquire(who: String, revoke: (Hold) -> Unit): Hold {
        var asked: Hold? = null
        var deadline = 0L
        while (true) {
            val next: Hold = lock.withLock {
                val c = current ?: return Hold(who, revoke, null).also { current = it }
                if (c !== asked) return@withLock c
                val left = deadline - System.nanoTime()
                if (left <= 0) {
                    return Hold(who, revoke, "${c.who} did not give the camera up within $waitMs ms").also { current = it }
                }
                freed.awaitNanos(left)
                null
            } ?: continue
            asked = next
            deadline = System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(waitMs)
            next.ask()
        }
    }

    companion object {
        /** A close takes up to about a second on a slow phone; the release waits for the camera service ([SensorHead.CLOSE_WAIT_MS]). */
        const val WAIT_MS = 3000L
    }
}
