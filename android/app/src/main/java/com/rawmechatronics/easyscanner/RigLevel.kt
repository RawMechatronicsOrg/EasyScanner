package com.rawmechatronics.easyscanner

import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.sqrt

/**
 * The arm's elevation from the phone's sense of gravity, and the encoder zero
 * that makes the rig agree with it.
 *
 * Geometry (Orbiter `docs/ARCHITECTURE.md`, Coordinate conventions): elevation
 * 0° is the arm horizontal, +90° the arm vertical with the camera looking
 * straight down at the platform; the camera's optical axis runs along the arm
 * towards the platform. So the arm's elevation is the angle by which the
 * optical axis points *below* the horizontal — positive when the camera looks
 * down.
 *
 * Android's gravity sensor and accelerometer report, at rest, the reaction to
 * gravity in the device frame (x right, y to the top edge, z out of the
 * screen): a unit vector `u` pointing up, times 9.81. The back camera looks
 * along −z, so the optical axis is `(0, 0, −1)` and its angle below the
 * horizontal is `asin(u_z)`. Lying flat, screen up, camera down: `u = (0,0,1)`,
 * +90°. Upright in the hand, camera at the horizon: `u_z = 0`, 0°. Only `z`
 * against the length of `(x, y)` enters, so turning the phone about the
 * optical axis — portrait or landscape in the clamp — changes nothing.
 *
 * The firmware (`el_user_from_raw` in `firmware/main/motion.c`) reports
 * `elevation = wrap180(el_sign · (raw − zero))`, with `raw` the encoder angle
 * after its motor-calibration correction. Moving the zero while the arm
 * stands still moves the reading by the same amount: `zero' = raw − el_sign ·
 * target`, and since `raw = zero + el_sign · elevation` (mod 360) that is
 * `zero + el_sign · (elevation − target)`. It is computed from `/state` alone
 * for that reason: `GET /test/encoder` gives the sensor's uncorrected angle,
 * which is not the frame the zero lives in when the correction is on.
 */
object RigLevel {
    /** The arm elevation, degrees, that the gravity vector ([x], [y], [z]) — any length — shows. */
    fun elevationFromGravity(x: Double, y: Double, z: Double): Double = Math.toDegrees(atan2(z, hypot(x, y)))

    /**
     * The arm's elevation from the camera's: [mountPitchDeg] is how far the
     * clamp tips the optical axis below the direction the arm points
     * (negative: above it). Nominally from the clamp's CAD model.
     */
    fun armElevation(phoneElevationDeg: Double, mountPitchDeg: Double): Double = phoneElevationDeg - mountPitchDeg

    /** The `el_zero_raw_deg`, in [0, 360), with which a rig now reading [rigElevationDeg] reads [targetElevationDeg]. */
    fun elevationZero(zeroRawDeg: Double, elSign: Int, rigElevationDeg: Double, targetElevationDeg: Double): Double {
        require(elSign == 1 || elSign == -1) { "el_sign $elSign" }
        return wrap360(zeroRawDeg + elSign * (rigElevationDeg - targetElevationDeg))
    }

    /** Into [0, 360). */
    fun wrap360(deg: Double): Double {
        val r = deg % 360.0
        // a tiny negative remainder plus 360 rounds to 360.0, which is 0
        return if (r < 0) (r + 360.0).let { if (it >= 360.0) 0.0 else it } else r
    }

    /** Into (−180, 180] — the firmware's `fmod(x + 540, 360) − 180` range, mirrored at the seam. */
    fun wrap180(deg: Double): Double {
        val r = wrap360(deg)
        return if (r > 180.0) r - 360.0 else r
    }
}

/** What [TiltAverager] makes of its window. */
data class Tilt(
    /** Arm elevation from the mean gravity vector, before the mount offset. */
    val elevationDeg: Double,
    /** The phone stood still for the whole window. */
    val steady: Boolean,
    /** RMS angle of the samples about their mean: sensor noise plus vibration. */
    val noiseDeg: Double,
)

/**
 * The mean gravity direction over the last [windowS] seconds, and whether the
 * phone was still through them. Still means: the samples scatter no more
 * than sensor noise about their mean, the first and the second half of the
 * window agree (a slow, smooth turn has little scatter but a clear drift),
 * and the mean has the length of gravity (a phone being swung does not).
 *
 * The vectors are averaged, not the angles: near ±90° the angle folds, the
 * vector does not.
 */
class TiltAverager(private val windowS: Double = 1.5) {
    private class Sample(val tNs: Long, val x: Double, val y: Double, val z: Double)

    private val samples = ArrayDeque<Sample>()

    /** One sensor event: [tNs] its timestamp, the vector in m/s². */
    fun add(tNs: Long, x: Double, y: Double, z: Double) {
        if (samples.isNotEmpty() && tNs < samples.last().tNs) samples.clear() // the clock went back
        samples.addLast(Sample(tNs, x, y, z))
        // one sample older than the window stays, so the window is covered end to end
        val start = tNs - (windowS * 1e9).toLong()
        while (samples.size > 1 && samples[1].tNs <= start) samples.removeFirst()
    }

    fun clear() = samples.clear()

    /** The reading at [nowNs] (same clock as the samples), or null until the window is full or when samples stopped coming. */
    fun reading(nowNs: Long): Tilt? {
        if (samples.size < MIN_SAMPLES) return null
        val first = samples.first()
        val last = samples.last()
        if (nowNs - last.tNs > STALE_NS || last.tNs - first.tNs < (windowS * 1e9 * COVERAGE).toLong()) return null

        val n = samples.size
        val mean = mean(0, n)
        val length = norm(mean)
        if (length < 1e-6) return null
        var sq = 0.0
        for (s in samples) {
            val a = angleDeg(doubleArrayOf(s.x, s.y, s.z), mean)
            sq += a * a
        }
        val noise = sqrt(sq / n)
        val drift = angleDeg(mean(0, n / 2), mean(n / 2, n))
        val steady = noise <= MAX_NOISE_DEG && drift <= MAX_DRIFT_DEG && abs(length - GRAVITY) <= MAX_LENGTH_ERROR
        return Tilt(RigLevel.elevationFromGravity(mean[0], mean[1], mean[2]), steady, noise)
    }

    private fun mean(from: Int, to: Int): DoubleArray {
        val m = DoubleArray(3)
        for (i in from until to) {
            val s = samples[i]
            m[0] += s.x; m[1] += s.y; m[2] += s.z
        }
        val k = (to - from).toDouble()
        m[0] /= k; m[1] /= k; m[2] /= k
        return m
    }

    private fun norm(v: DoubleArray) = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])

    private fun angleDeg(a: DoubleArray, b: DoubleArray): Double {
        val d = norm(a) * norm(b)
        if (d < 1e-12) return 180.0
        // the cross product keeps precision at the small angles this is about
        val cx = a[1] * b[2] - a[2] * b[1]
        val cy = a[2] * b[0] - a[0] * b[2]
        val cz = a[0] * b[1] - a[1] * b[0]
        val sin = sqrt(cx * cx + cy * cy + cz * cz) / d
        val cos = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / d
        return Math.toDegrees(if (cos > 0.9) Math.asin(sin.coerceAtMost(1.0)) else acos(cos.coerceIn(-1.0, 1.0)))
    }

    companion object {
        const val GRAVITY = 9.80665
        /** Fewer samples than this is no average. */
        const val MIN_SAMPLES = 10
        /** The samples must span this part of the window. */
        const val COVERAGE = 0.9
        /** No sample for this long: the sensor stopped. */
        const val STALE_NS = 500_000_000L
        /** A phone accelerometer at rest scatters 0.05–0.15° per sample; a hand-held phone several times that. */
        const val MAX_NOISE_DEG = 0.3
        const val MAX_DRIFT_DEG = 0.1
        /** m/s²: accelerometer scale errors of a few percent pass, a moving phone does not. */
        const val MAX_LENGTH_ERROR = 0.8
    }
}
