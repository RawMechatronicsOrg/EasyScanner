package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** Which JPEG goes to which shot: never the photograph of one pose under another's name. */
class StillPairingTest {
    private val ms = 1_000_000L
    private val pairing = StillPairing<String, String>(strayNs = 10_000 * ms)

    @Test
    fun aJpegGoesToTheShotWithItsTimestampWhicheverComesFirst() {
        pairing.submitted("a", 0)
        // the result first
        assertTrue(pairing.exposed("a", 111, 50 * ms).isEmpty())
        assertEquals(listOf("a" to "jpeg-a"), pairing.jpeg("jpeg-a", 111, 300 * ms))
        assertTrue(pairing.sameClock)

        // the JPEG first
        pairing.submitted("b", 1000 * ms)
        assertTrue(pairing.jpeg("jpeg-b", 222, 1200 * ms).isEmpty())
        assertEquals(listOf("b" to "jpeg-b"), pairing.exposed("b", 222, 1300 * ms))
        assertTrue(pairing.inFlight.isEmpty())
    }

    @Test
    fun stillsOnTheirWayTogetherAreToldApartByTime() {
        pairing.submitted("a", 0)
        pairing.submitted("b", 10 * ms)
        pairing.exposed("a", 111, 50 * ms)
        pairing.exposed("b", 222, 90 * ms)
        // b's JPEG overtakes a's
        assertEquals(listOf("b" to "jpeg-b"), pairing.jpeg("jpeg-b", 222, 300 * ms))
        assertEquals(listOf("a" to "jpeg-a"), pairing.jpeg("jpeg-a", 111, 400 * ms))
    }

    @Test
    fun aLateJpegOfAShotThatGaveUpIsNotGivenToTheNext() {
        // the camera matches by time: the late one simply matches nobody
        pairing.submitted("first", 0)
        pairing.exposed("first", 100, 50 * ms)
        pairing.jpeg("jpeg-first", 100, 200 * ms)

        pairing.submitted("a", 1000 * ms)
        pairing.exposed("a", 111, 1050 * ms)
        pairing.ended("a", imageMayCome = true, nowNs = 11_050 * ms)
        pairing.submitted("b", 12_000 * ms)
        assertTrue(pairing.jpeg("jpeg-a", 111, 12_100 * ms).isEmpty())
        assertTrue(pairing.exposed("b", 222, 12_200 * ms).isEmpty())
        assertEquals(listOf("b" to "jpeg-b"), pairing.jpeg("jpeg-b", 222, 12_400 * ms))
    }

    @Test
    fun aCameraThatDoesNotStampItsJpegsIsPairedByOrderOnlyWhereNothingCanBeConfused() {
        pairing.submitted("a", 0)
        pairing.exposed("a", 111, 50 * ms)
        // another clock: the only still on its way, the only JPEG, arrived after it was asked for
        assertEquals(listOf("a" to "jpeg-a"), pairing.jpeg("jpeg-a", 999_111, 300 * ms))
        assertFalse(pairing.sameClock)

        // the JPEG first
        pairing.submitted("b", 1000 * ms)
        assertTrue(pairing.jpeg("jpeg-b", 999_222, 1200 * ms).isEmpty())
        assertEquals(listOf("b" to "jpeg-b"), pairing.exposed("b", 222, 1300 * ms))
    }

    @Test
    fun onSuchACameraTwoStillsAtOnceGetNoPhotographRatherThanTheWrongOne() {
        pairing.submitted("a", 0)
        pairing.submitted("b", 10 * ms)
        pairing.exposed("a", 111, 50 * ms)
        pairing.exposed("b", 222, 90 * ms)
        assertTrue(pairing.jpeg("jpeg-1", 999_111, 300 * ms).isEmpty())
        assertTrue(pairing.jpeg("jpeg-2", 999_222, 400 * ms).isEmpty())
        assertEquals(listOf("a", "b"), pairing.inFlight)
    }

    @Test
    fun onSuchACameraAJpegStillOwedToAShotThatGaveUpKeepsTheNextFromBeingPairedByOrder() {
        // a failed after its picture was taken; b is asked for while a's JPEG is still on its way
        pairing.submitted("a", 0)
        pairing.ended("a", imageMayCome = true, nowNs = 100 * ms)
        pairing.submitted("b", 200 * ms)
        // a's JPEG arrives after b was asked for: by order alone it would be b's
        assertTrue(pairing.jpeg("jpeg-a", 999_111, 400 * ms).isEmpty())
        assertTrue(pairing.exposed("b", 222, 500 * ms).isEmpty())
        assertTrue(pairing.jpeg("jpeg-b", 999_222, 700 * ms).isEmpty())
        assertEquals(listOf("b"), pairing.inFlight)

        // long after, with nothing owed, order is trusted again
        pairing.ended("b", imageMayCome = true, nowNs = 10_500 * ms)
        pairing.submitted("c", 30_000 * ms)
        pairing.exposed("c", 333, 30_050 * ms)
        assertEquals(listOf("c" to "jpeg-c"), pairing.jpeg("jpeg-c", 999_333, 30_300 * ms))
    }

    @Test
    fun aJpegThatArrivedBeforeTheShotWasAskedForIsNeverIts() {
        pairing.submitted("a", 0)
        pairing.exposed("a", 111, 50 * ms)
        // lost buffer: no JPEG will come, nothing is owed
        pairing.ended("a", imageMayCome = false, nowNs = 100 * ms)
        // and yet one turns up
        assertTrue(pairing.jpeg("jpeg-a", 999_111, 150 * ms).isEmpty())
        pairing.submitted("b", 200 * ms)
        assertTrue(pairing.exposed("b", 222, 250 * ms).isEmpty())
        assertEquals(listOf("b" to "jpeg-b"), pairing.jpeg("jpeg-b", 999_222, 500 * ms))
    }

    @Test
    fun aCameraThatReportsNoTimestampsAtAllIsNotTakenForOneThatMatches() {
        pairing.submitted("a", 0)
        pairing.submitted("b", 10 * ms)
        pairing.exposed("a", 0, 50 * ms)
        pairing.exposed("b", 0, 90 * ms)
        assertTrue(pairing.jpeg("jpeg-1", 0, 300 * ms).isEmpty())
        assertFalse(pairing.sameClock)
    }

    @Test
    fun whenTheCameraIsLostEveryStillOnItsWayIsHandedBack() {
        pairing.submitted("a", 0)
        pairing.submitted("b", 10 * ms)
        pairing.exposed("a", 111, 50 * ms)
        pairing.jpeg("jpeg-x", 5, 60 * ms)
        assertEquals(listOf("a", "b"), pairing.clear())
        assertTrue(pairing.inFlight.isEmpty())
        // a result that still arrives for a still that was handed back pairs nothing
        assertTrue(pairing.exposed("b", 222, 100 * ms).isEmpty())
        pairing.ended("a", imageMayCome = true, nowNs = 100 * ms)
        // nothing of before the loss counts against the first still after it
        pairing.submitted("c", 2000 * ms)
        pairing.exposed("c", 333, 2050 * ms)
        assertEquals(listOf("c" to "jpeg-c"), pairing.jpeg("jpeg-c", 999_333, 2300 * ms))
    }
}
