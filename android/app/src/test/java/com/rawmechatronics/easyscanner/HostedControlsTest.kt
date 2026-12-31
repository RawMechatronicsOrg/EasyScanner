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
class HostedControlsTest {
    /** `{"camera_id":"2","manual_sensor":true,"iso_range":[48,3200],"exposure_range_ns":[60000,100000000],"focus_min_diopters":0}` */
    private val wide = HostedControls("2", manualSensor = true, focusMinDiopters = 0f, isoRange = 48..3200, exposureRangeNs = 60_000L..100_000_000L)
    private val main = HostedControls("0", manualSensor = true, focusMinDiopters = 10f, isoRange = 50..3200, exposureRangeNs = 100_000L..30_000_000_000L)

    /** The Galaxy M31's main camera: no `MANUAL_SENSOR` among its capabilities, and yet auto exposure that can be off, and these ranges. */
    private val onTrial = HostedControls("0", manualSensor = false, focusMinDiopters = 10f, isoRange = 20..3200, exposureRangeNs = 60_000L..100_000_000L, byTrial = true)

    private fun refused(block: () -> Unit): String = try {
        block()
        fail("not refused")
        ""
    } catch (e: HostedCameraException) {
        e.message.orEmpty()
    }

    /** Refused as a bad request: a `400`, the camera untouched. */
    private fun badRequest(block: () -> Unit): String = try {
        block()
        fail("not refused")
        ""
    } catch (e: HostedRequestException) {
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
        assertEquals("camera 3 has no manual exposure control", HostedControls("3", manualSensor = false, focusMinDiopters = 10f).refusal())
        assertEquals("camera 3 has no manual exposure control", HostedControls("3", manualSensor = false, focusMinDiopters = 0f).refusal())
        assertNull(main.refusal())
        // a camera that focuses by itself and takes no distance by hand: nothing would hold its lens
        assertEquals(
            "camera 4 has autofocus but no manual focus control",
            HostedControls("4", manualSensor = true, focusMinDiopters = 0f, focusFixed = false).refusal(),
        )
    }

    @Test
    fun aCameraThatPromisesNoExposureIsTriedWithThreePictures() {
        assertNull(onTrial.refusal())
        val p = onTrial.metered(16_000_000, 400, 2.5f, JSONObject(), "manual", false, listOf(2.0f, 1.0f, 1.0f, 1.6f))
        fun of(t: HostedProfile) = t.exposureNs to t.iso
        val t = onTrial.trial(p)
        // as it was, then a quarter of the sensitivity, then a quarter of the time; the lens and the colours as they were
        assertEquals(listOf(16_000_000L to 400, 16_000_000L to 100, 4_000_000L to 400), listOf(t.bright, t.lessIso, t.lessTime).map(::of))
        assertEquals(p.copy(iso = 100), t.lessIso)
        // at the ends of its ranges there is still a quarter below the first
        val low = onTrial.trial(p.copy(exposureNs = 100_000, iso = 20))
        assertEquals(listOf(240_000L to 80, 240_000L to 20, 60_000L to 80), listOf(low.bright, low.lessIso, low.lessTime).map(::of))
        val high = onTrial.trial(p.copy(exposureNs = 30_000_000, iso = 3200))
        assertEquals(listOf(30_000_000L to 3200, 30_000_000L to 800, 7_500_000L to 3200), listOf(high.bright, high.lessIso, high.lessTime).map(::of))
    }

    private fun look(y: Double, colour: Double = 0.0, burnt: Double = 0.0) = HostedControls.Look(y, 120 + colour / 2, 130 + colour / 2, burnt)

    @Test
    fun whatACameraReportsIsNotBelievedAgainstItsPictures() {
        fun of(bright: Double, lessIso: Double, lessTime: Double, colour: Double = 0.08 * bright, again: Double = bright) =
            HostedControls.byHand(look(bright), look(lessIso), look(lessTime), look(bright, colour), look(again))
        // a quarter of the light in a picture's curve
        assertEquals(HostedControls.ByHand(true, true), of(120.0, 64.0, 63.0))
        // the Galaxy M31: the exposure and the colours change the picture, the sensitivity only what it says
        assertEquals(HostedControls.ByHand(false, true), of(120.0, 119.0, 63.0))
        assertEquals(HostedControls.ByHand(false, true), of(120.0, 64.0, 121.0))
        assertEquals(HostedControls.ByHand(true, false), of(120.0, 64.0, 63.0, colour = 0.4))
        // in dim light the colours move less, and count all the same
        assertEquals(HostedControls.ByHand(false, true), of(30.0, 30.0, 16.0))
    }

    @Test
    fun picturesThatCannotTellGiveNoVerdict() {
        val a = look(120.0)
        fun of(bright: HostedControls.Look? = a, lessIso: HostedControls.Look? = look(64.0), lessTime: HostedControls.Look? = look(63.0), again: HostedControls.Look? = a) =
            HostedControls.byHand(bright, lessIso, lessTime, look(120.0, 10.0), again)
        assertEquals(HostedControls.ByHand(true, true), of())
        // one did not come: the camera was taken, or hosted mode ended
        assertNull(of(bright = null))
        assertNull(of(lessIso = null))
        assertNull(of(lessTime = null))
        assertNull(of(again = null))
        // dark, burnt out, or somebody went by the lamp while it was tried
        assertNull(of(bright = look(9.0), lessIso = look(9.0), lessTime = look(9.0), again = look(9.0)))
        assertNull(of(bright = look(200.0, burnt = 0.3), again = look(200.0)))
        assertNull(of(again = look(90.0)))
        // a white balance that cannot be tried is one it does not take
        assertEquals(HostedControls.ByHand(true, false), HostedControls.byHand(a, look(64.0), look(63.0), null, a))
    }

    @Test
    fun aVerdictIsKeptForAsLongAsTheSystemIsTheSame() {
        val v = HostedControls.ByHand(exposure = false, gains = true)
        assertEquals(v, HostedControls.ByHand.of(v.kept("samsung/m31/1"), "samsung/m31/1"))
        assertNull(HostedControls.ByHand.of(v.kept("samsung/m31/1"), "samsung/m31/2"))
        assertNull(HostedControls.ByHand.of(null, "samsung/m31/1"))
        assertNull(HostedControls.ByHand.of("something else", "samsung/m31/1"))
    }

    @Test
    fun aFrozenExposureIsAProfileOfItsOwnAndTakesNoOther() {
        val p = HostedProfile(20_000_000, 118, 2.5f, "manual", false, listOf(2.0f, 1.0f, 1.0f, 1.6f))
        val held = p.copy(exposureMode = "auto_locked")
        assertFalse(p.frozen)
        assertTrue(held.frozen && held.exposureFrozen)
        assertTrue(p.copy(wbMode = "auto_locked").frozen)
        assertFalse(p.fingerprint == held.fingerprint)
        assertEquals("manual", p.toJson().getString("exposure_mode"))
        assertEquals("auto_locked", held.toJson().getString("exposure_mode"))
        for (patch in listOf("exposure_ns", "iso")) {
            assertTrue(refused { onTrial.patched(held, JSONObject().put(patch, 1000)) }.startsWith("camera 0 takes no exposure_ns and no iso"))
        }
        // the lens and the lamp are still its own
        assertEquals(3.0f, onTrial.patched(held, JSONObject().put("focus_diopters", 3.0)).focusDiopters)
        assertTrue(onTrial.patched(held, JSONObject().put("torch", true)).torch)
    }

    @Test
    fun aCameraOnTrialHasToSayWhatItDid() {
        val silent = HostedFrame(1, null, null, 2.5f)
        val p = HostedProfile(8_000_000, 200, 2.5f, "manual", false)
        assertEquals(listOf("exposure", "iso"), onTrial.exposureIssues(p, silent))
        // one that promises it is believed where it says nothing, as before
        assertEquals(emptyList<String>(), main.exposureIssues(p, silent))
        assertEquals(listOf("exposure"), main.exposureIssues(p, HostedFrame(1, 9_000_000, 200, 2.5f)))
        assertEquals(listOf("iso"), main.exposureIssues(p, HostedFrame(1, 8_000_000, 220, 2.5f)))
    }

    @Test
    fun aLensThatMovesIsLockedWhereItStandsAndMustSayWhere() {
        assertFalse(main.focusFixed)
        val p = main.metered(10_000_000, 100, 2.5f, JSONObject(), "auto_locked", true)
        assertEquals(2.5f, p.focusDiopters)
        assertFalse(p.focusFixed)
        assertFalse(p.toJson().getBoolean("focus_fixed"))
        assertTrue(p.torch)
        assertEquals(0f, main.metered(10_000_000, 100, -1.12f, JSONObject(), "auto_locked", true).focusDiopters)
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
            badRequest { wide.metered(10_000_000, 400, null, JSONObject().put("iso", 100).put("exposure_ns", 1), "manual", false) },
        )
        // a camera that gives no ranges clamps nothing: a hint of nothing is still refused, not divided by
        val open = HostedControls("0", manualSensor = true, focusMinDiopters = 0f)
        assertEquals("iso must be a positive number", badRequest { open.metered(10_000_000, 400, null, JSONObject().put("iso", 0), "manual", false) })
        assertEquals(
            "exposure_ns must be a positive number",
            badRequest { open.metered(10_000_000, 400, null, JSONObject().put("exposure_ns", -5), "manual", false) },
        )
        assertEquals("iso must be a positive number", badRequest { open.metered(10_000_000, 400, null, JSONObject().put("iso", "high"), "manual", false) })
        // the same check, before the camera meters at all
        assertEquals("iso must be a positive number", badRequest { HostedControls.checkHint(JSONObject().put("iso", "100")) })
        HostedControls.checkHint(JSONObject())
        HostedControls.checkHint(JSONObject().put("exposure_ns", 4_000_000))
    }

    @Test
    fun aProfileForALensThatDoesNotMoveNeedsNoFocus() {
        // with no profile yet, the exposure and the sensitivity are all of it
        val p = wide.patched(null, JSONObject().put("exposure_ns", 5_000_000).put("iso", 100))
        assertEquals(5_000_000L, p.exposureNs)
        assertEquals(100, p.iso)
        assertTrue(p.focusFixed)
        assertEquals(0f, p.focusDiopters)
        assertEquals("no profile yet: send exposure_ns and iso, or POST /lock", badRequest { wide.patched(null, JSONObject().put("iso", 100)) })
        assertEquals("no profile yet: send exposure_ns and iso, or POST /lock", badRequest { wide.patched(null, JSONObject()) })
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
        assertEquals("unknown profile keys: [zoom]", badRequest { wide.patched(locked, JSONObject().put("zoom", 2)) })
        // each key of its kind
        assertEquals("torch must be true or false", badRequest { wide.patched(locked, JSONObject().put("torch", "on")) })
        assertEquals("iso must be a positive number", badRequest { wide.patched(locked, JSONObject().put("iso", -1)) })
        assertEquals("exposure_ns must be a positive number", badRequest { wide.patched(locked, JSONObject().put("exposure_ns", "long")) })
        assertEquals("focus_diopters must be a number", badRequest { main.patched(locked, JSONObject().put("focus_diopters", "near")) })
    }

    @Test
    fun aProfileForALensThatMovesCarriesItsFocus() {
        assertEquals(
            "no profile yet: send exposure_ns, iso and focus_diopters, or POST /lock",
            badRequest { main.patched(null, JSONObject().put("exposure_ns", 5_000_000).put("iso", 100)) },
        )
        val p = main.patched(null, JSONObject().put("exposure_ns", 5_000_000).put("iso", 100).put("focus_diopters", 3.0))
        assertEquals(3.0f, p.focusDiopters)
        assertFalse(p.focusFixed)
        // no closer than the lens goes
        assertEquals(10f, main.patched(p, JSONObject().put("focus_diopters", 25.0)).focusDiopters)
        assertEquals(3.0f, main.patched(p, JSONObject().put("iso", 200)).focusDiopters)
    }

    // ── which camera ────────────────────────────────────────────────────────

    /** A phone with three back cameras, the way a Galaxy S24 lists them: main, ultra-wide (a lens that does not move), tele. */
    private val wideLens = HostedLens("2", HostedLens.equivalentFocalMm(2.2f, 4.6f, 3.45f), 4000 to 3000, focusFixed = true, manualSensor = true)
    private val mainLens = HostedLens("0", HostedLens.equivalentFocalMm(6.3f, 8.16f, 6.12f), 4080 to 3060, focusFixed = false, manualSensor = true)
    private val teleLens = HostedLens("3", HostedLens.equivalentFocalMm(7.0f, 3.7f, 2.77f), 3648 to 2736, focusFixed = false, manualSensor = true)

    @Test
    fun aCameraIsNamedByItsAngleOfView() {
        assertEquals(26.7, mainLens.equivalentFocalMm!!, 0.1)
        assertEquals("main", mainLens.kind)
        assertEquals("ultra_wide", wideLens.kind)
        assertEquals("tele", teleLens.kind)
        // the edges: 20 mm and 40 mm are still the main camera
        assertEquals("main", HostedLens("0", 20.0, null, false, true).kind)
        assertEquals("ultra_wide", HostedLens("0", 19.9, null, false, true).kind)
        assertEquals("main", HostedLens("0", 40.0, null, false, true).kind)
        assertEquals("tele", HostedLens("0", 40.1, null, false, true).kind)
        // a camera that does not say its lens or its sensor is not guessed at
        assertNull(HostedLens.equivalentFocalMm(null, 8f, 6f))
        assertNull(HostedLens.equivalentFocalMm(6.3f, null, 6f))
        assertNull(HostedLens.equivalentFocalMm(6.3f, 0f, 0f))
        assertEquals("unknown", HostedLens("5", null, null, false, true).kind)
        // several lenses behind one camera: it opens on its main one, whatever focal lengths it lists
        assertEquals("main", HostedLens("0", null, null, false, true, logical = true).kind)
        assertEquals("main", HostedLens("0", 13.0, null, false, true, logical = true).kind)
    }

    @Test
    fun theMainRearCameraIsUsedUnlessAnotherWasChosen() {
        // whatever the order the phone lists them in
        for (lenses in listOf(listOf(mainLens, wideLens, teleLens), listOf(wideLens, teleLens, mainLens))) {
            assertEquals(mainLens, HostedLens.choose(null, lenses))
            // a choice made on the mode's screen holds
            assertEquals(wideLens, HostedLens.choose("2", lenses))
            assertEquals(teleLens, HostedLens.choose("3", lenses))
            // a camera the phone no longer has is not one
            assertEquals(mainLens, HostedLens.choose("7", lenses))
        }
        assertNull(HostedLens.choose(null, emptyList()))
        assertNull(HostedLens.choose("0", emptyList()))
    }

    @Test
    fun aMainCameraThatCannotBeLockedGivesWayToOneThatCan() {
        val plain = mainLens.copy(manualSensor = false)
        assertEquals(wideLens, HostedLens.default(listOf(plain, wideLens)))
        // so does one that only may take an exposure, to one that promises it; to one that cannot it does not
        assertEquals(wideLens, HostedLens.default(listOf(plain.copy(byTrial = true), wideLens)))
        assertEquals(plain.copy(byTrial = true), HostedLens.default(listOf(wideLens.copy(manualSensor = false), plain.copy(byTrial = true))))
        val wideOnTrial = wideLens.copy(manualSensor = false, byTrial = true)
        assertEquals(wideOnTrial, HostedLens.default(listOf(plain, wideOnTrial)))
        assertEquals(plain.copy(byTrial = true), HostedLens.default(listOf(wideOnTrial, plain.copy(byTrial = true))))
        // with none that can be locked it is the main one all the same, and the screen says what it lacks
        assertEquals(plain, HostedLens.default(listOf(wideLens.copy(manualSensor = false), plain)))
        // cameras that do not say what they are: the first that can be locked, else the first
        val a = HostedLens("0", null, null, false, false)
        val b = HostedLens("1", null, null, false, true)
        assertEquals(b, HostedLens.default(listOf(a, b)))
        assertEquals(a, HostedLens.default(listOf(a)))
    }

    @Test
    fun noStillOfALensThatDoesNotMoveIsHeldAgainstItsFocus() {
        val fixed = wide.metered(8_000_000, 200, null, JSONObject(), "manual", false)
        assertEquals(emptyList<String>(), HostedApi.deviations(fixed, HostedFrame(1, 8_000_000, 200, 0.37f)))
        assertEquals(emptyList<String>(), HostedApi.deviations(fixed, HostedFrame(1, 8_000_000, 200, null)))
        // its exposure is held against it like any other
        assertEquals(listOf("exposure_ns 8000000 -> 9000000"), HostedApi.deviations(fixed, HostedFrame(1, 9_000_000, 200, 0f)))
        val moving = main.metered(8_000_000, 200, 2.5f, JSONObject(), "manual", false)
        assertEquals(listOf("focus_diopters 2.500 -> 3.500"), HostedApi.deviations(moving, HostedFrame(1, 8_000_000, 200, 3.5f)))
    }
}
