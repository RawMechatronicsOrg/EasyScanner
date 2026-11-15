package com.rawmechatronics.easyscanner

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

/**
 * What a lock and a profile change make of a camera's capabilities. The
 * cameras are the ones the node met: the Galaxy S24's ultra-wide as its
 * `GET /capabilities` gave it (manual exposure, a lens that does not move),
 * and a main camera with a lens to focus.
 */
class NodeControlsTest {
    /** `{"camera_id":"2","manual_sensor":true,"iso_range":[48,3200],"exposure_range_ns":[60000,100000000],"focus_min_diopters":0}` */
    private val wide = NodeControls("2", manualSensor = true, focusMinDiopters = 0f, isoRange = 48..3200, exposureRangeNs = 60_000L..100_000_000L)
    private val main = NodeControls("0", manualSensor = true, focusMinDiopters = 10f, isoRange = 50..3200, exposureRangeNs = 100_000L..30_000_000_000L)

    private fun refused(block: () -> Unit): String = try {
        block()
        fail("not refused")
        ""
    } catch (e: NodeCameraException) {
        e.message.orEmpty()
    }

    @Test
    fun aLensThatDoesNotMoveIsLockedByConstruction() {
        assertNull(wide.refusal())
        assertTrue(wide.focusFixed)
        // the camera gives no focus distance for it, or some number: the lock freezes exposure and white balance
        for (reported in listOf(null, 0f, 0.37f)) {
            val p = wide.metered(8_333_333, 160, reported, JSONObject(), "manual", false, listOf(2.0f, 1.0f, 1.0f, 1.6f))
            assertEquals(8_333_333L, p.exposureNs)
            assertEquals(160, p.iso)
            assertTrue(p.focusFixed)
            assertEquals(0f, p.focusDiopters)
            assertEquals("manual", p.wbMode)
            val j = p.toJson()
            assertTrue(j.getBoolean("focus_fixed"))
            assertEquals(0.0, j.getDouble("focus_diopters"), 0.0)
        }
        // what a still of it reports for the focus
        assertEquals(0f, wide.focus(null))
        assertEquals(0f, wide.focus(0.37f))
    }

    @Test
    fun onlyACameraWhoseExposureCannotBeSetIsRefused() {
        assertEquals("camera 3 has no manual exposure control", NodeControls("3", manualSensor = false, focusMinDiopters = 10f).refusal())
        assertEquals("camera 3 has no manual exposure control", NodeControls("3", manualSensor = false, focusMinDiopters = 0f).refusal())
        assertNull(main.refusal())
    }

    @Test
    fun aLensThatMovesIsLockedWhereItStandsAndMustSayWhere() {
        assertFalse(main.focusFixed)
        val p = main.metered(10_000_000, 100, 2.5f, JSONObject(), "auto_locked", true)
        assertEquals(2.5f, p.focusDiopters)
        assertFalse(p.focusFixed)
        assertFalse(p.toJson().getBoolean("focus_fixed"))
        assertTrue(p.torch)
        assertEquals("the camera reports no focus distance", refused { main.metered(10_000_000, 100, null, JSONObject(), "auto_locked", false) })
        assertNull(main.focus(null))
        assertEquals(2.5f, main.focus(2.5f))
    }

    @Test
    fun aLockMayBeGivenTheSensitivityOrTheExposureAndTheOtherFollows() {
        val byIso = wide.metered(10_000_000, 400, null, JSONObject().put("iso", 100), "manual", false)
        assertEquals(100, byIso.iso)
        assertEquals(40_000_000L, byIso.exposureNs)
        val byTime = wide.metered(10_000_000, 400, null, JSONObject().put("exposure_ns", 20_000_000), "manual", false)
        assertEquals(20_000_000L, byTime.exposureNs)
        assertEquals(200, byTime.iso)
        // within what the camera can do: the least sensitivity is 48, the longest exposure 100 ms
        val low = wide.metered(10_000_000, 400, null, JSONObject().put("iso", 10), "manual", false)
        assertEquals(48, low.iso)
        assertEquals(83_333_333L, low.exposureNs)
        val long = wide.metered(50_000_000, 400, null, JSONObject().put("iso", 48), "manual", false)
        assertEquals(100_000_000L, long.exposureNs)
        assertEquals(
            "give iso or exposure_ns, not both",
            refused { wide.metered(10_000_000, 400, null, JSONObject().put("iso", 100).put("exposure_ns", 1), "manual", false) },
        )
    }

    @Test
    fun aProfileForALensThatDoesNotMoveNeedsNoFocus() {
        // with no profile yet, the exposure and the sensitivity are all of it
        val p = wide.patched(null, JSONObject().put("exposure_ns", 5_000_000).put("iso", 100))
        assertEquals(5_000_000L, p.exposureNs)
        assertEquals(100, p.iso)
        assertTrue(p.focusFixed)
        assertEquals(0f, p.focusDiopters)
        assertEquals("no profile yet: send exposure_ns and iso, or POST /lock", refused { wide.patched(null, JSONObject().put("iso", 100)) })
        assertEquals("no profile yet: send exposure_ns and iso, or POST /lock", refused { wide.patched(null, JSONObject()) })
        // a focus sent all the same — a profile saved elsewhere, sent back whole — sets nothing and fails nothing
        val sent = wide.patched(null, JSONObject().put("exposure_ns", 5_000_000).put("iso", 100).put("focus_diopters", 3.0))
        assertEquals(0f, sent.focusDiopters)
        assertTrue(sent.focusFixed)
        assertEquals(p.fingerprint, sent.fingerprint)
    }

    @Test
    fun aProfileChangeKeepsWhatItDoesNotName() {
        val locked = wide.metered(8_000_000, 200, null, JSONObject(), "manual", false, listOf(2.0f, 1.0f, 1.0f, 1.6f))
        // `{}` locks on the saved profile again; the torch alone is what set_torch sends
        assertEquals(locked, wide.patched(locked, JSONObject()))
        val lit = wide.patched(locked, JSONObject().put("torch", true))
        assertEquals(locked.copy(torch = true), lit)
        // within what the camera can do
        val far = wide.patched(locked, JSONObject().put("exposure_ns", 1_000_000_000L).put("iso", 10))
        assertEquals(100_000_000L, far.exposureNs)
        assertEquals(48, far.iso)
        assertEquals("manual", far.wbMode)
        assertEquals(listOf(2.0f, 1.0f, 1.0f, 1.6f), far.wbGains)
        assertEquals("unknown profile keys: [zoom]", refused { wide.patched(locked, JSONObject().put("zoom", 2)) })
    }

    @Test
    fun aProfileForALensThatMovesCarriesItsFocus() {
        assertEquals(
            "no profile yet: send exposure_ns, iso and focus_diopters, or POST /lock",
            refused { main.patched(null, JSONObject().put("exposure_ns", 5_000_000).put("iso", 100)) },
        )
        val p = main.patched(null, JSONObject().put("exposure_ns", 5_000_000).put("iso", 100).put("focus_diopters", 3.0))
        assertEquals(3.0f, p.focusDiopters)
        assertFalse(p.focusFixed)
        // no closer than the lens goes
        assertEquals(10f, main.patched(p, JSONObject().put("focus_diopters", 25.0)).focusDiopters)
        assertEquals(3.0f, main.patched(p, JSONObject().put("iso", 200)).focusDiopters)
    }

    @Test
    fun noStillOfALensThatDoesNotMoveIsHeldAgainstItsFocus() {
        val fixed = wide.metered(8_000_000, 200, null, JSONObject(), "manual", false)
        assertEquals(emptyList<String>(), CaptureNode.deviations(fixed, NodeFrame(1, 8_000_000, 200, 0.37f)))
        assertEquals(emptyList<String>(), CaptureNode.deviations(fixed, NodeFrame(1, 8_000_000, 200, null)))
        // its exposure is held against it like any other
        assertEquals(listOf("exposure_ns 8000000 -> 9000000"), CaptureNode.deviations(fixed, NodeFrame(1, 9_000_000, 200, 0f)))
        val moving = main.metered(8_000_000, 200, 2.5f, JSONObject(), "manual", false)
        assertEquals(listOf("focus_diopters 2.500 -> 3.500"), CaptureNode.deviations(moving, NodeFrame(1, 8_000_000, 200, 3.5f)))
    }
}
