package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class RigLevelTest {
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
}
