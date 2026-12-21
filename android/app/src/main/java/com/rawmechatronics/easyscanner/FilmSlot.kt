package com.rawmechatronics.easyscanner

import android.hardware.camera2.params.OutputConfiguration
import android.os.Build
import android.view.Surface

/**
 * The film's place in one camera's session (`docs/SENSOR_HEAD.md`, "What
 * SensorHead owns", `FilmSlot`): the camera's one encoder, made with its
 * first film and kept for the next; the set-up that starts it at the first
 * size both the encoder and the camera take ([start]); the clocks of its
 * frames ([SensorClock]); and its output in the session, on the sensor's
 * time base ([output]). Hosted mode's recordings and streams set up through
 * it; the scan camera's `CaptureFilm` is to follow.
 *
 * The encoder is [E] and the camera's side comes in as functions, so the
 * set-up runs in JVM tests (`FilmSlotTest`).
 */
class FilmSlot<E : Any>(clock: SensorClock, realtime: Boolean, private val make: () -> E) {
    /** The clock of the camera's timestamps: every frame's, every still's. */
    val cameraClock: () -> Long = clock.cameraClock(realtime)
    /** The encoder gets its frames on the monotonic clock (before Android 13, a REALTIME camera). */
    val monotonic: Boolean = clock.monotonicFilm(realtime)
    /** `video_timebase`: [SensorClock.MONOTONIC] for a [monotonic] film, else [SensorClock.SENSOR]. */
    val videoTimebase: String = clock.videoTimebase(realtime)

    /** The encoder, made with the first film and kept for the next; null before. */
    @Volatile var encoder: E? = null
        private set

    /** No size was taken: [why] is the last refusal, the encoder's or the camera's. */
    class Refused(val why: String) : Exception(why)

    /**
     * The encoder set up at the first of [sizes] that it and the camera both
     * take: [setUp] starts it at a size (a throw: the encoder refuses that
     * size, the next is tried); [attach] asks the camera to take what
     * [setUp] gave next to its other streams (false: refused, the encoder is
     * [release]d and the next size tried; a throw: the camera went, the
     * encoder is released and the throw passed on). Returns what [setUp]
     * gave for the size taken; throws [Refused] when none was.
     */
    fun <S> start(sizes: List<Pair<Int, Int>>, setUp: (E, Pair<Int, Int>) -> S, attach: (S) -> Boolean, release: (E) -> Unit): S {
        val enc = encoder ?: make().also { encoder = it }
        var why = "it refused every video size"
        for (size in sizes) {
            val setup = try {
                setUp(enc, size)
            } catch (e: Exception) {
                why = "the encoder cannot be set up for ${size.first}x${size.second}: ${e.message}"
                continue
            }
            val attached = try {
                attach(setup)
            } catch (e: Exception) {
                // the camera went while the encoder was being joined to it: the encoder goes too
                release(enc)
                throw e
            }
            if (attached) return setup
            why = "it refused a ${size.first}x${size.second} video next to them"
            release(enc)
        }
        throw Refused(why)
    }

    companion object {
        /** The encoder's [surface] as a session's output: its frames carry the sensor timestamp, as the capture results and the stills do (Android 13). */
        fun output(surface: Surface): OutputConfiguration = OutputConfiguration(surface).apply {
            if (Build.VERSION.SDK_INT >= 33) setTimestampBase(OutputConfiguration.TIMESTAMP_BASE_SENSOR)
        }
    }
}
