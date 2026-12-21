package com.rawmechatronics.easyscanner

import java.util.concurrent.Executor
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.atomic.AtomicBoolean

/**
 * The hosted preview's JPEGs (`GET /preview`), compressed off the camera's
 * thread: that thread also delivers the capture results a `/lock` waits for,
 * and a compression there delays each of them (`docs/SENSOR_HEAD.md`, R4).
 *
 * The camera's thread offers each preview image. It is copied there, so the
 * image goes back to its reader at once, only when a JPEG is wanted: none is
 * being made and the last was taken at least [periodNs] before. The copy is
 * compressed on [executor], one at a time; every other image is dropped
 * uncopied. No Android classes.
 */
class HostedPreview(
    private val periodNs: Long,
    private val executor: Executor,
    private val compress: (Frame) -> ByteArray,
) {
    /** A preview image as NV21. */
    class Frame(val nv21: ByteArray, val width: Int, val height: Int)

    /** A JPEG is being made: until it is, nothing else is copied. */
    private val busy = AtomicBoolean(false)
    /** When the last image was taken; on the offering thread. */
    private var lastNs: Long? = null
    /** Numbers the JPEGs; only the one compression under way touches it. */
    private var seq = 0L

    /** The newest JPEG and its number, for the viewers. */
    @Volatile var latest: Pair<Long, ByteArray>? = null
        private set

    /** The newest JPEG is too old to show (nobody asked for a while): none until the next. */
    fun forget() {
        latest = null
    }

    /** One image at [nowNs]: [copy] runs here when it is wanted. False when it was dropped. */
    fun offer(nowNs: Long, copy: () -> Frame): Boolean {
        lastNs?.let { if (nowNs - it < periodNs) return false }
        if (!busy.compareAndSet(false, true)) return false
        val frame = try {
            copy()
        } catch (e: Exception) {
            busy.set(false)
            throw e
        }
        lastNs = nowNs
        try {
            executor.execute {
                try {
                    latest = ++seq to compress(frame)
                } catch (e: Exception) {
                    // a frame that cannot be compressed is not shown; the next one may be
                } finally {
                    busy.set(false)
                }
            }
        } catch (e: RejectedExecutionException) {
            // the preview's thread is gone: the camera is closing
            busy.set(false)
            return false
        }
        return true
    }
}
