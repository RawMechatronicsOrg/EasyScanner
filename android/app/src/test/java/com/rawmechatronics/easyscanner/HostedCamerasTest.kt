package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Test

/** A lock whose autofocus did not finish says where the autofocus stood. */
class HostedCamerasTest {
    @Test
    fun theAfTimeoutNamesTheAfStateAndTheFramesThatCame() {
        // Camera2's CONTROL_AF_STATE_ACTIVE_SCAN is 3
        assertEquals(
            "autofocus did not finish within 4000 ms: AF state active_scan after 118 frames",
            HostedCameras.afTimeout(4000, true, 3, 118),
        )
        assertEquals("autofocus did not finish within 4000 ms: AF state inactive", HostedCameras.afTimeout(4000, true, 0, null))
        assertEquals("autofocus did not finish within 4000 ms: AF state not reported after 2 frames", HostedCameras.afTimeout(4000, true, null, 2))
        assertEquals("autofocus did not finish within 4000 ms: no frame of the lock came", HostedCameras.afTimeout(4000, false, null, null))
    }
}
