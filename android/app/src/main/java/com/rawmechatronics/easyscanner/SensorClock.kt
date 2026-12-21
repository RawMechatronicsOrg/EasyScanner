package com.rawmechatronics.easyscanner

import android.os.Build
import android.os.SystemClock
import kotlin.math.abs

/**
 * The phone's clocks, owned in one place (`docs/SENSOR_HEAD.md`, "What
 * SensorHead owns"; `docs/CAPTURE.md`, "Clocks"). Two clocks: [boot],
 * `elapsedRealtimeNanos` (`CLOCK_BOOTTIME`, the sensors' clock and a
 * REALTIME camera's), and [mono], `System.nanoTime` (`CLOCK_MONOTONIC`,
 * which stops while the phone sleeps). From them:
 *
 * - [bootMinusMono], `boot_minus_mono_ns`: the tightest of [READS] reads of
 *   the boot clock, each bracketed between two of the monotonic one, so a
 *   preemption between the reads is not taken for a sleep;
 * - [cameraClock], the clock of a camera's `SENSOR_TIMESTAMP`, and
 *   [timestampSource], its name;
 * - the timebase rule: before Android 13 a REALTIME camera hands an encoder
 *   its frames on the monotonic clock ([monotonicFilm], [videoTimebase],
 *   [filmClock]; `docs/CAPTURE.md`, "Android 12");
 * - [slept]: two `boot_minus_mono_ns` more than [SLEPT_NS] apart, the phone
 *   slept between them (`docs/CAPTURE.md`, "A sleep").
 *
 * The reads and the Android version come in from outside, so all of it runs
 * in JVM tests; [phone] is the phone's own.
 */
class SensorClock(
    /** `elapsedRealtimeNanos`. */
    val boot: () -> Long,
    /** `System.nanoTime`. */
    val mono: () -> Long,
    /** `Build.VERSION.SDK_INT`. */
    private val sdk: Int,
) {
    /** `elapsedRealtimeNanos − System.nanoTime()` now: the tightest of [READS] bracketed reads ([bracketed]). */
    fun bootMinusMono(): Long = bracketed(boot, mono)

    /** The clock a camera stamps its frames and stills with: the boot clock when it says REALTIME, else taken as the monotonic one. */
    fun cameraClock(realtime: Boolean): () -> Long = if (realtime) boot else mono

    /** An encoder fed by a REALTIME camera gets its frames on the monotonic clock: before Android 13, which has no `setTimestampBase`. */
    fun monotonicFilm(realtime: Boolean): Boolean = sdk < 33 && realtime

    /** `video_timebase`: [MONOTONIC] for a [monotonicFilm], else [SENSOR] (the camera clock). */
    fun videoTimebase(realtime: Boolean): String = if (monotonicFilm(realtime)) MONOTONIC else SENSOR

    /** The clock of an encoder's presentation times: the monotonic one for a [monotonicFilm], else the camera's. */
    fun filmClock(realtime: Boolean): () -> Long = if (monotonicFilm(realtime)) mono else cameraClock(realtime)

    companion object {
        /** `video_timebase`: the encoder's times are the camera clock's. */
        const val SENSOR = "sensor"
        /** `video_timebase`: the encoder's times are `CLOCK_MONOTONIC`; the camera clock is `boot_minus_mono_ns` later. */
        const val MONOTONIC = "monotonic"
        /** Bracketed reads per `boot_minus_mono_ns`. */
        const val READS = 3
        /** `boot_minus_mono_ns` moved by more than this: the phone slept. The reads agree to a few µs. */
        const val SLEPT_NS = 1_000_000L

        /** The phone's clocks. */
        val phone: SensorClock by lazy { SensorClock({ SystemClock.elapsedRealtimeNanos() }, { System.nanoTime() }, Build.VERSION.SDK_INT) }

        /** `timestamp_source`: `realtime` (the boot clock), or `unknown` (taken as the monotonic clock). */
        fun timestampSource(realtime: Boolean): String = if (realtime) "realtime" else "unknown"

        /** Two `boot_minus_mono_ns`, [then] and [now], more than [SLEPT_NS] apart: the phone slept between them. */
        fun slept(then: Long, now: Long): Boolean = abs(now - then) > SLEPT_NS

        /**
         * [boot] − [mono]: [reads] reads of [boot], each bracketed between
         * two of [mono] and taken against their midpoint, and the one with
         * the tightest bracket kept. A thread preempted between two reads
         * widens that read's bracket by the time it lost, so its value is not
         * the one kept unless every read was preempted.
         */
        fun bracketed(boot: () -> Long, mono: () -> Long, reads: Int = READS): Long {
            var best = Long.MAX_VALUE
            var value = 0L
            repeat(reads) {
                val m0 = mono()
                val b = boot()
                val m1 = mono()
                if (m1 - m0 < best) {
                    best = m1 - m0
                    value = b - (m0 + (m1 - m0) / 2)
                }
            }
            return value
        }
    }
}
