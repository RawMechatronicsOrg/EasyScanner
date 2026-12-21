package com.rawmechatronics.easyscanner

import com.rawmechatronics.easyscanner.RequestPolicy.Key
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

/** The keys both camera drivers set on every request: the geometry fixed, the frame rate pinned. */
class RequestPolicyTest {
    /** The Galaxy A23's main camera. */
    private val a23 = listOf(7..10, 10..10, 15..15, 7..30, 30..30)

    private fun keys(policy: RequestPolicy, fps: Int): Map<Key, Any> {
        val set = LinkedHashMap<Key, Any>()
        policy.frame({ key, value -> check(set.put(key, value) == null) { "$key set twice" } }, fps)
        return set
    }

    @Test
    fun everyRequestHasAutoControlThePinnedRangeAndTheGeometryOff() {
        val keys = keys(RequestPolicy(oisOff = true, stabilizationOff = true, distortionOff = true, fpsRanges = a23), 30)
        assertEquals(
            mapOf(
                // Camera2's values: CONTROL_MODE_AUTO 1, each mode's OFF 0
                Key.CONTROL_MODE to 1,
                Key.AE_TARGET_FPS_RANGE to 30..30,
                Key.OPTICAL_STABILIZATION_MODE to 0,
                Key.VIDEO_STABILIZATION_MODE to 0,
                Key.DISTORTION_CORRECTION_MODE to 0,
            ),
            keys,
        )
    }

    @Test
    fun aModeTheCameraCannotTurnOffIsLeftAlone() {
        val keys = keys(RequestPolicy(oisOff = false, stabilizationOff = true, distortionOff = false, fpsRanges = a23), 30)
        assertEquals(setOf(Key.CONTROL_MODE, Key.AE_TARGET_FPS_RANGE, Key.VIDEO_STABILIZATION_MODE), keys.keys)
    }

    @Test
    fun theRangeIsPinnedAtTheRateEachDriverAsksFor() {
        val policy = RequestPolicy(oisOff = false, stabilizationOff = false, distortionOff = false, fpsRanges = a23)
        // the scan at its settings' rate; hosted mode metering, and its film at the film's
        assertEquals(30..30, keys(policy, 30)[Key.AE_TARGET_FPS_RANGE])
        assertEquals(15..15, keys(policy, 15)[Key.AE_TARGET_FPS_RANGE])
        assertEquals(10..10, keys(policy, 10)[Key.AE_TARGET_FPS_RANGE])
    }

    @Test
    fun withoutASteadyRangeTheFloorIsAsHighAsTheCameraGoes() {
        // a camera with no [30, 30]: the range up to 30 with the highest floor
        assertEquals(15..30, RequestPolicy.fpsRange(listOf(7..30, 15..30, 15..15), 30))
        // none ends at the rate: the lowest that reaches it, the highest floor among those
        assertEquals(24..60, RequestPolicy.fpsRange(listOf(15..60, 24..60, 120..120), 30))
        // none reaches it: the fastest
        assertEquals(15..24, RequestPolicy.fpsRange(listOf(7..15, 15..24), 30))
        // a camera that lists none: the key is not set
        assertNull(RequestPolicy.fpsRange(emptyList(), 30))
        val none = RequestPolicy(oisOff = false, stabilizationOff = false, distortionOff = false, fpsRanges = emptyList())
        assertEquals(setOf(Key.CONTROL_MODE), keys(none, 30).keys)
    }

    @Test
    fun aStillsJpegIsSensorNativeAtQuality95() {
        val set = LinkedHashMap<Key, Any>()
        RequestPolicy.jpeg { key, value -> set[key] = value }
        assertEquals(mapOf(Key.JPEG_ORIENTATION to 0, Key.JPEG_QUALITY to 95), set)
    }
}
