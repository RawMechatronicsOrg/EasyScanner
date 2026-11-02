package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

class PhotosTest {
    /** A Hamilton quaternion, w first, as photos.jsonl writes them. */
    private class Q(val w: Double, val x: Double, val y: Double, val z: Double) {
        operator fun times(o: Q) = Q(
            w * o.w - x * o.x - y * o.y - z * o.z,
            w * o.x + x * o.w + y * o.z - z * o.y,
            w * o.y - x * o.z + y * o.w + z * o.x,
            w * o.z + x * o.y - y * o.x + z * o.w,
        )
    }

    private fun aboutX(deg: Double) = (deg * PI / 180).let { Q(cos(it / 2), sin(it / 2), 0.0, 0.0) }
    private fun aboutZ(deg: Double) = (deg * PI / 180).let { Q(cos(it / 2), 0.0, 0.0, sin(it / 2)) }
    private fun turn(q: Q) = Photos.uprightTurn(q.w, q.x, q.y, q.z)

    /**
     * The board→camera rotation of a camera looking 45° down at a board that
     * lies face up, rolled about its optical axis by [roll]: at roll 0 the
     * board's +Z (the world's up) points to the image top.
     */
    private fun looking(roll: Double) = aboutZ(roll) * aboutX(135.0)

    @Test
    fun upOnTheImageTopNeedsNoTurn() {
        // the raw frame of a sensor-90 phone held in landscape (top to the left) is upright as it is
        assertEquals(0, turn(looking(0.0)))
    }

    @Test
    fun eachQuarterOfRoll() {
        assertEquals(270, turn(looking(90.0)))    // up points right: a quarter turn counter-clockwise
        assertEquals(180, turn(looking(180.0)))   // the other landscape
        assertEquals(90, turn(looking(-90.0)))    // portrait on a sensor-90 phone: the old app's fixed 90
    }

    @Test
    fun rollsBetweenQuartersRoundToTheNearest() {
        assertEquals(0, turn(looking(40.0)))
        assertEquals(270, turn(looking(50.0)))
        assertEquals(90, turn(looking(-130.0)))
        assertEquals(180, turn(looking(-140.0)))
    }

    @Test
    fun straightDownSaysNothing() {
        assertNull(turn(aboutX(180.0)))                        // the optical axis on the board normal
        assertNull(turn(aboutZ(90.0) * aboutX(170.0)))         // 10° off it
        assertEquals(270, turn(aboutZ(90.0) * aboutX(160.0)))  // 20° off: enough
    }

    @Test
    fun displayTurnIsTheSensorAgainstTheScreen() {
        assertEquals(90, Photos.displayTurn(90, 0))
        assertEquals(0, Photos.displayTurn(90, 90))
        assertEquals(180, Photos.displayTurn(90, 270))
        assertEquals(270, Photos.displayTurn(270, 0))
        assertEquals(180, Photos.displayTurn(270, 90))
    }

    @Test
    fun majorityAndItsTies() {
        assertNull(Photos.majority(emptyList()))
        assertEquals(0, Photos.majority(listOf(0, 0, 180, 0, 90)))
        assertEquals(90, Photos.majority(listOf(180, 90, 90, 180)))   // a tie: the smaller turn
    }

    @Test
    fun counterPadsToTheTotal() {
        assertEquals("01 / 27", Photos.counter(0, 27))
        assertEquals("27 / 27", Photos.counter(26, 27))
        assertEquals("03 / 05", Photos.counter(2, 5))
        assertEquals("007 / 120", Photos.counter(6, 120))
    }
}
