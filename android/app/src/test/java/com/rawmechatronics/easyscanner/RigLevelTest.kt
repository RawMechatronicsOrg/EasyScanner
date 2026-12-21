package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.Random
import kotlin.math.cos
import kotlin.math.sin

class RigLevelTest {
    private val g = TiltAverager.GRAVITY

    /**
     * What the sensor reports with the arm at [elevationDeg] and the phone
     * turned [rollDeg] about the optical axis in its clamp. Device frame: x
     * right, y to the top edge, z out of the screen; the back camera looks
     * along −z; the sensor vector points up.
     *
     * Roll 0 is portrait: at elevation 0 the phone stands upright, up = +y.
     * Raising the arm tips the camera down, which brings up towards +z.
     */
    private fun gravity(elevationDeg: Double, rollDeg: Double): DoubleArray {
        val e = Math.toRadians(elevationDeg)
        val r = Math.toRadians(rollDeg)
        return doubleArrayOf(g * cos(e) * sin(r), g * cos(e) * cos(r), g * sin(e))
    }

    @Test
    fun knownGravityVectorsGiveKnownElevations() {
        // upright in the hand, camera at the horizon
        assertEquals(0.0, RigLevel.elevationFromGravity(0.0, g, 0.0), 1e-9)
        // flat on the table, screen up, camera looking down: the arm vertical
        assertEquals(90.0, RigLevel.elevationFromGravity(0.0, 0.0, g), 1e-9)
        // screen down, camera at the ceiling
        assertEquals(-90.0, RigLevel.elevationFromGravity(0.0, 0.0, -g), 1e-9)
        // tipped 30° forward from upright: the camera looks 30° below the horizon
        assertEquals(30.0, RigLevel.elevationFromGravity(0.0, g * cos(Math.toRadians(30.0)), g * 0.5), 1e-9)
        // the rig's lower limit: the camera looks up
        assertEquals(-25.0, RigLevel.elevationFromGravity(0.0, g * cos(Math.toRadians(25.0)), -g * sin(Math.toRadians(25.0))), 1e-9)
        // the length of the vector does not matter
        assertEquals(30.0, RigLevel.elevationFromGravity(0.0, 3 * cos(Math.toRadians(30.0)), 1.5), 1e-9)
    }

    @Test
    fun aRollAboutTheOpticalAxisChangesNothing() {
        for (el in listOf(-25.0, -3.1, 0.0, 12.5, 45.0, 89.0)) {
            // portrait, landscape either way, upside down, and a crooked clamp
            for (roll in listOf(0.0, 90.0, -90.0, 180.0, 37.0)) {
                val v = gravity(el, roll)
                assertEquals("el $el roll $roll", el, RigLevel.elevationFromGravity(v[0], v[1], v[2]), 1e-9)
            }
        }
        // landscape, spelled out: up along the phone's x axis
        assertEquals(0.0, RigLevel.elevationFromGravity(g, 0.0, 0.0), 1e-9)
        assertEquals(0.0, RigLevel.elevationFromGravity(-g, 0.0, 0.0), 1e-9)
    }

    /** `el_user_from_raw` of `firmware/main/motion.c`, in double. */
    private fun firmwareElevation(rawDeg: Double, zeroDeg: Double, sign: Int): Double =
        ((sign * (rawDeg - zeroDeg) + 540.0) % 360.0 + 360.0) % 360.0 - 180.0

    @Test
    fun theNewZeroMakesTheFirmwareReadTheTarget() {
        for (sign in listOf(1, -1)) {
            for (raw in listOf(0.2, 13.6, 138.3, 318.8, 359.9)) {
                for (zero in listOf(0.0, 138.296, 344.668, 359.95)) {
                    val reads = firmwareElevation(raw, zero, sign)
                    for (target in listOf(-25.0, -0.84, 0.0, 17.3, 90.0)) {
                        val z = RigLevel.elevationZero(zero, sign, reads, target)
                        assertTrue("zero $z", z >= 0.0 && z < 360.0)
                        assertEquals("sign $sign raw $raw zero $zero target $target", target, firmwareElevation(raw, z, sign), 1e-9)
                    }
                }
            }
        }
    }

    @Test
    fun theZeroOfTheBenchRig() {
        // 2026-11-15: zero 344.668, el_sign +1, reading −25.863°; the phone says −24.9°.
        // The reading must rise by 0.963°, so with sign +1 the zero falls by as much.
        assertEquals(343.705, RigLevel.elevationZero(344.668, 1, -25.863, -24.9), 1e-9)
        // with the sensor counting the other way the zero moves the other way
        assertEquals(345.631, RigLevel.elevationZero(344.668, -1, -25.863, -24.9), 1e-9)
        // across the seam
        assertEquals(359.5, RigLevel.elevationZero(0.5, 1, 0.0, 1.0), 1e-9)
        assertEquals(0.5, RigLevel.elevationZero(359.5, -1, 0.0, 1.0), 1e-9)
    }

    @Test
    fun wraps() {
        assertEquals(0.0, RigLevel.wrap360(360.0), 0.0)
        assertEquals(359.0, RigLevel.wrap360(-1.0), 1e-12)
        assertEquals(0.0, RigLevel.wrap360(-1e-18), 0.0)
        assertEquals(1.0, RigLevel.wrap360(721.0), 1e-12)
        assertEquals(180.0, RigLevel.wrap180(180.0), 0.0)
        assertEquals(180.0, RigLevel.wrap180(-180.0), 0.0)
        assertEquals(-179.0, RigLevel.wrap180(181.0), 1e-12)
        assertEquals(-0.963, RigLevel.wrap180(359.037), 1e-9)
    }

    // ── the averager ────────────────────────────────────────────────────────

    private val stepNs = 20_000_000L // 50 Hz, SENSOR_DELAY_GAME

    /** Feeds [seconds] of samples of [at] (elevation, roll at time t in seconds) with Gaussian noise. */
    private fun feed(
        a: TiltAverager, startNs: Long, seconds: Double, noise: Double = 0.01, seed: Long = 1,
        at: (Double) -> Pair<Double, Double>,
    ): Long {
        val rnd = Random(seed)
        var t = startNs
        val n = (seconds * 1e9 / stepNs).toInt()
        repeat(n) {
            val (el, roll) = at((t - startNs) / 1e9)
            val v = gravity(el, roll)
            a.add(t, v[0] + rnd.nextGaussian() * noise, v[1] + rnd.nextGaussian() * noise, v[2] + rnd.nextGaussian() * noise)
            t += stepNs
        }
        return t - stepNs
    }

    @Test
    fun averagesAStillPhone() {
        val a = TiltAverager()
        // 0.01 m/s² per axis is a phone accelerometer at rest (about 0.06° per sample)
        val last = feed(a, 0, 2.0) { -24.9 to 90.0 }
        val t = a.reading(last)!!
        assertTrue(t.steady)
        assertEquals(-24.9, t.elevationDeg, 0.02)
        assertTrue("noise ${t.noiseDeg}", t.noiseDeg > 0.02 && t.noiseDeg < 0.15)
    }

    @Test
    fun nothingUntilTheWindowIsFull() {
        val a = TiltAverager(windowS = 1.5)
        assertNull(a.reading(0))
        var last = feed(a, 0, 1.0) { 10.0 to 0.0 }
        assertNull(a.reading(last))
        last = feed(a, last + stepNs, 0.6) { 10.0 to 0.0 }
        assertNotNull(a.reading(last))
    }

    @Test
    fun aMovingPhoneIsNotSteady() {
        // the arm turning slowly: 1°/s, smooth
        val turning = TiltAverager()
        var last = feed(turning, 0, 2.0) { t -> 10.0 + t to 0.0 }
        assertFalse(turning.reading(last)!!.steady)

        // held in the hand: shaking
        val shaking = TiltAverager()
        last = feed(shaking, 0, 2.0, noise = 0.2) { 10.0 to 0.0 }
        assertFalse(shaking.reading(last)!!.steady)

        // swung: the mean is not gravity's length
        val swung = TiltAverager()
        var t = 0L
        repeat(100) {
            swung.add(t, 0.0, 12.0, 0.0)
            t += stepNs
        }
        assertFalse(swung.reading(t - stepNs)!!.steady)
    }

    @Test
    fun turningInTheClampWhileTheArmStandsIsStillMotion() {
        // a roll changes no elevation, but a phone being turned is not at rest
        val a = TiltAverager()
        val last = feed(a, 0, 2.0) { t -> 10.0 to 5.0 * t }
        val r = a.reading(last)!!
        assertFalse(r.steady)
        assertEquals(10.0, r.elevationDeg, 0.05)
    }

    @Test
    fun steadyAgainOnceTheMotionHasLeftTheWindow() {
        val a = TiltAverager(windowS = 1.5)
        var last = feed(a, 0, 2.0) { t -> 10.0 + 2 * t to 0.0 }
        assertFalse(a.reading(last)!!.steady)
        last = feed(a, last + stepNs, 1.0, seed = 2) { 14.0 to 0.0 }
        assertFalse("the turn is still in the window", a.reading(last)!!.steady)
        last = feed(a, last + stepNs, 0.7, seed = 3) { 14.0 to 0.0 }
        val r = a.reading(last)!!
        assertTrue(r.steady)
        assertEquals(14.0, r.elevationDeg, 0.02)
    }

    @Test
    fun samplesThatStoppedComingAreNoReading() {
        val a = TiltAverager()
        val last = feed(a, 0, 2.0) { 10.0 to 0.0 }
        assertNotNull(a.reading(last + 100_000_000L))
        assertNull(a.reading(last + 600_000_000L))
    }

    @Test
    fun theVectorsAreAveragedNotTheAngles() {
        // at the zenith the angle folds at 90°; the mean vector does not
        val a = TiltAverager()
        var t = 0L
        repeat(100) { i ->
            val tip = Math.toRadians(if (i % 2 == 0) 0.1 else -0.1)
            a.add(t, 0.0, g * sin(tip), g * cos(tip))
            t += stepNs
        }
        val r = a.reading(t - stepNs)!!
        assertEquals(90.0, r.elevationDeg, 1e-6)
        assertTrue(r.steady)
    }

    @Test
    fun theMountPitchIsTakenOffThePhonesAngle() {
        val a = TiltAverager()
        val last = feed(a, 0, 2.0, noise = 0.0) { -24.9 to 0.0 }
        val phone = a.reading(last)!!.elevationDeg
        assertEquals(-24.9, RigLevel.armElevation(phone, 0.0), 1e-6)
        // a clamp that tips the camera 1.5° further down than the arm points:
        // the phone shows 1.5° more than the arm has
        assertEquals(-26.4, RigLevel.armElevation(phone, 1.5), 1e-6)
        // and one that tips it up
        assertEquals(-23.4, RigLevel.armElevation(phone, -1.5), 1e-6)
        // a level arm with the camera tipped 2° down reads 2° on the phone
        assertEquals(0.0, RigLevel.armElevation(RigLevel.elevationFromGravity(0.0, g * cos(Math.toRadians(2.0)), g * sin(Math.toRadians(2.0))), 2.0), 1e-9)
    }
}
