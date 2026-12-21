package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

class RigProtocolTest {
    /** What the bench rig answered on 2026-11-15 (`motor_cal` as `handler_state` prints it). */
    private val today = """{"state":"idle","motors_enabled":false,"light":"off","laser":false,"spinning_az":false,"spinning_el":false,"azimuth":{"angle_deg":48.655},"elevation":{"angle_deg":-25.863},"calibration":{"az_zero_raw_deg":13.623,"el_zero_raw_deg":344.668,"el_sign":1},"runner":{"id":0,"kind":"unknown","status":"idle","result":{}},"motor_cal":{"active":false,"az":{"valid":true,"steps_per_deg":62.2222,"max_speed_dps":40.00,"dir_sign":1},"el":{"valid":true,"steps_per_deg":88.8889,"max_speed_dps":25.00,"dir_sign":-1}}}"""

    /** The `/state` of Orbiter's `docs/API.md`: before `el_sign`, `runner` and `motor_cal`. */
    private val older = """
        {
          "state": "idle",
          "motors_enabled": true,
          "light": "off",
          "laser": false,
          "spinning_az": false,
          "spinning_el": false,
          "azimuth":   { "angle_deg": 123.45 },
          "elevation": { "angle_deg":  -3.10 },
          "calibration": {
            "az_zero_raw_deg":   0.000,
            "el_zero_raw_deg": 138.296
          }
        }
    """.trimIndent()

    @Test
    fun readsTodaysState() {
        val s = RigState.parse(today)
        assertEquals("idle", s.state)
        assertFalse(s.motorsEnabled)
        assertEquals("off", s.light)
        assertEquals(false, s.laser)
        assertEquals(48.655, s.azimuthDeg, 1e-9)
        assertEquals(-25.863, s.elevationDeg, 1e-9)
        assertEquals(344.668, s.elZeroRawDeg!!, 1e-9)
        assertEquals(1, s.elSign)
        assertEquals(RigState.Runner(0, "unknown", "idle"), s.runner)
        assertFalse(s.moving)
    }

    @Test
    fun readsAStateWithoutTheNewerFields() {
        val s = RigState.parse(older)
        assertTrue(s.motorsEnabled)
        assertEquals(123.45, s.azimuthDeg, 1e-9)
        assertEquals(-3.10, s.elevationDeg, 1e-9)
        assertEquals(138.296, s.elZeroRawDeg!!, 1e-9)
        assertNull(s.elSign)
        assertNull(s.runner)
        assertFalse(s.moving)
        // and one from before the lights
        val bare = RigState.parse("""{"state":"idle","motors_enabled":false,"azimuth":{"angle_deg":1.0},"elevation":{"angle_deg":2.0}}""")
        assertNull(bare.light)
        assertNull(bare.laser)
        assertNull(bare.elZeroRawDeg)
    }

    @Test
    fun aRunningTaskASpinOrACalibrationIsMoving() {
        fun state(edit: (String) -> String) = RigState.parse(edit(today))
        assertTrue(state { it.replace("\"state\":\"idle\"", "\"state\":\"moving\"") }.moving)
        assertTrue(state { it.replace("\"spinning_el\":false", "\"spinning_el\":true") }.moving)
        assertTrue(state { it.replace("\"status\":\"idle\"", "\"status\":\"running\"") }.moving)
        assertTrue(state { it.replace("\"motor_cal\":{\"active\":false", "\"motor_cal\":{\"active\":true") }.moving)
        assertFalse(state { it.replace("\"status\":\"idle\"", "\"status\":\"done\"") }.moving)
    }

    @Test
    fun aReplyThatIsNotAStateIsABadReply() {
        for (text in listOf(
            "garbage", "", "[]", "{}",
            """{"state":"idle","motors_enabled":false,"azimuth":{"angle_deg":"north"},"elevation":{"angle_deg":2.0}}""",
            """{"state":"idle","motors_enabled":false,"azimuth":{},"elevation":{"angle_deg":2.0}}""",
            today.replace("\"el_sign\":1", "\"el_sign\":0"),
        )) {
            try {
                RigState.parse(text)
                fail("accepted: $text")
            } catch (e: RigException) {
                assertEquals(RigException.Kind.BAD_REPLY, e.kind)
            }
        }
    }

    @Test
    fun readsHealthWithAndWithoutCapabilities() {
        val new = RigHealth.parse(
            """{"status":"ok","device":"Orbiter","chip":"ESP32-D0WD-V3","revision":301,"cores":2,"mac":"d4:e9:f4:88:f3:e8","free_heap_bytes":214320,"uptime_ms":83400,"idf_version":"v6.0.1","api_version":1,"board":"wired","wifi_mode":"station","capabilities":{"lights":{"modes":["off","cross","parallel","neutral"]},"laser":true,"ota":true,"wifi_config":true,"elevation":{"min_deg":-25,"max_deg":90}}}"""
        )
        assertEquals("Orbiter", new.device)
        assertEquals(1, new.apiVersion)
        assertEquals("wired", new.board)
        assertEquals("station", new.wifiMode)
        assertEquals(ElevationLimits(-25.0, 90.0), new.elevation)

        val old = RigHealth.parse(
            """{"status":"ok","device":"Orbiter","chip":"ESP32-D0WD-V3","revision":301,"cores":2,"mac":"d4:e9:f4:88:f3:e8","free_heap_bytes":214320,"uptime_ms":83400,"idf_version":"v6.0.1"}"""
        )
        assertEquals("Orbiter", old.device)
        assertNull(old.apiVersion)
        assertNull(old.board)
        assertNull(old.elevation)
    }

    @Test
    fun readsWhoHoldsTheControlLease() {
        fun withControl(control: String) = RigState.parse(today.dropLast(1) + ""","control":$control}""").control
        assertNull(RigState.parse(today).control)
        assertNull(withControl("""{"owner":null}"""))
        assertEquals(
            RigControl("srv-4f2a", "Orbiter UI", 17),
            withControl("""{"owner":"srv-4f2a","label":"Orbiter UI","expires_in_s":17}"""),
        )
        // a holder without a label is called by its id
        assertEquals("srv-4f2a", withControl("""{"owner":"srv-4f2a"}""")!!.name)
        assertEquals("Orbiter UI", RigControl("srv-4f2a", "Orbiter UI", 17).name)

        // the refusal of a held rig, and refusals that are something else
        assertEquals(
            RigControl("srv-4f2a", "Orbiter UI", 9),
            parseHeld("""{"status":"held","owner":"srv-4f2a","label":"Orbiter UI","expires_in_s":9}"""),
        )
        assertNull(parseHeld("""{"status":"busy"}"""))
        assertNull(parseHeld("This URI does not exist"))
    }

    @Test
    fun readsTheNewerCapabilities() {
        val h = RigHealth.parse(
            """{"status":"ok","device":"Orbiter","firmware_version":"0.4.0","api_version":1,"capabilities":{"laser":true,"control_lease":true,"stop":true,"elevation":{"min_deg":-25,"max_deg":90}}}"""
        )
        assertTrue(h.controlLease)
        assertTrue(h.stop)
        assertEquals("0.4.0", h.firmware)
        // absent, or switched off: not there
        val older = RigHealth.parse("""{"status":"ok","device":"Orbiter","api_version":1,"capabilities":{"laser":true,"stop":false}}""")
        assertFalse(older.controlLease)
        assertFalse(older.stop)
        assertNull(older.firmware)
        val oldest = RigHealth.parse("""{"status":"ok","device":"Orbiter"}""")
        assertFalse(oldest.controlLease || oldest.stop)
    }

    @Test
    fun ownerAndLabelGoIntoBodiesAndHeadersAsTheyAre() {
        assertEquals("""{"owner":"es-1a2b3c4d","label":"EasyScanner SM-S921B","ttl_s":15,"force":false}""", RigBody.claim("es-1a2b3c4d", "EasyScanner SM-S921B", 15, false))
        assertEquals("""{"owner":"es-1a2b3c4d"}""", RigBody.release("es-1a2b3c4d"))
        // nothing that would end the string early or break a header
        assertEquals("EasyScanner Bob-s -Pixel-", RigBody.safe("EasyScanner Bob's \"Pixel\""))
        assertEquals("a-b", RigBody.safe(" a\nb "))
        assertEquals(31, RigBody.safe("EasyScanner " + "X".repeat(60)).length)
    }

    @Test
    fun readsTheElevationEncoder() {
        val ok = RigEncoder.parse(
            """{"azimuth":{"ok":true,"raw":553,"angle_deg":48.604,"lines":{"sda":1,"scl":1,"external_pullups":1}},"elevation":{"ok":true,"raw":3627,"angle_deg":318.779,"magnet_missing":0,"magnet_weak":0,"magnet_strong":0,"agc":128,"magnitude":2000,"lines":{"sda":1,"scl":1,"external_pullups":1}}}"""
        )
        assertTrue(ok.elevationOk)
        assertEquals(318.779, ok.elevationRawDeg!!, 1e-9)
        val dead = RigEncoder.parse("""{"azimuth":{"ok":true,"raw":1,"angle_deg":0.088,"lines":{}},"elevation":{"ok":false,"lines":{"sda":0,"scl":1,"external_pullups":0}}}""")
        assertFalse(dead.elevationOk)
        assertNull(dead.elevationRawDeg)
    }

    @Test
    fun bodiesAreWhatTheFirmwareParses() {
        // "key": without a space, plain decimals, no exponent
        assertEquals("""{"azimuth_deg":90.000,"elevation_deg":-12.500,"timeout_ms":15000}""", RigBody.move(90.0, -12.5, 15000))
        assertEquals("""{"elevation_deg":0.000,"timeout_ms":8000}""", RigBody.move(null, 0.00001, 8000))
        assertEquals("""{"azimuth_deg":359.900,"timeout_ms":15000}""", RigBody.move(359.9, null, 15000))
        assertEquals("""{"enabled":true}""", RigBody.enabled(true))
        assertEquals("""{"mode":"parallel"}""", RigBody.light(RigLight.PARALLEL))
        assertEquals("""{"axis":"both"}""", RigBody.stopSpin(az = true, el = true))
        assertEquals("""{"axis":"az"}""", RigBody.stopSpin(az = true, el = false))
        assertEquals("""{"axis":"el"}""", RigBody.stopSpin(az = false, el = true))
        assertEquals("""{"axis":"el","mode":"explicit","el_raw_deg":343.708}""", RigBody.elevationZero(343.7081))
    }

    @Test
    fun elevationLimits() {
        val l = ElevationLimits.DEFAULT
        assertTrue(l.contains(-25.0))
        assertTrue(l.contains(90.0))
        assertFalse(l.contains(-25.01))
        assertFalse(l.contains(90.5))
        assertFalse(l.contains(Double.NaN))
        assertEquals(90.0, l.clamp(93.0), 0.0)
        assertEquals(-25.0, l.clamp(-25.863), 0.0)
        assertEquals(10.0, l.clamp(10.0), 0.0)
    }

    @Test
    fun aJogIsItsStepCutShortAtTheEndOfTheTravel() {
        val l = ElevationLimits.DEFAULT
        assertEquals(15.0, l.jog(10.0, 5.0)!!, 1e-9)
        assertEquals(-5.0, l.jog(10.0, -15.0)!!, 1e-9)
        // cut short at the ends
        assertEquals(90.0, l.jog(88.0, 5.0)!!, 1e-9)
        assertEquals(-25.0, l.jog(-24.0, -1.0)!!, 1e-9)
        // at the end there is nowhere to go
        assertNull(l.jog(90.0, 1.0))
        assertNull(l.jog(-25.0, -15.0))
        assertNull(l.jog(89.98, 5.0))
    }

    @Test
    fun aJogNeverGoesAgainstItsDirectionOrFurtherThanItsStep() {
        val l = ElevationLimits.DEFAULT
        // the bench rig read −25.863° on 2026-11-15, just outside the travel
        assertEquals(-20.863, l.jog(-25.863, 5.0)!!, 1e-9)
        assertEquals(-24.863, l.jog(-25.863, 1.0)!!, 1e-9)
        assertNull("half a degree up would not reach the travel", l.jog(-25.863, 0.5))
        assertNull("down would move the arm up to −25", l.jog(-25.863, -5.0))
        // a rig whose zero is not set reads anything: no jog may become a throw to the far end
        assertNull("up would move 80° down", l.jog(170.0, 5.0))
        assertNull("5° down would move 80°", l.jog(170.0, -5.0))
        assertNull("1° down would move 145° up", l.jog(-170.0, -1.0))
        assertNull("15° up would move 145°", l.jog(-170.0, 15.0))
        // close enough that the step reaches the travel: allowed, and it is the step
        assertEquals(88.0, l.jog(93.0, -5.0)!!, 1e-9)
        assertEquals(-25.0, l.jog(-30.0, 5.0)!!, 1e-9)
        assertNull(l.jog(Double.NaN, 5.0))
    }

    @Test
    fun onlyLocalAddressesAreRigs() {
        assertEquals("http://192.168.1.42", RigAddress.baseUrl("192.168.1.42"))
        assertEquals("http://192.168.4.1", RigAddress.baseUrl(" http://192.168.4.1/ "))
        assertEquals("http://10.0.0.7:8080", RigAddress.baseUrl("10.0.0.7:8080"))
        assertEquals("http://172.16.5.5", RigAddress.baseUrl("172.16.5.5:80"))
        assertEquals("http://169.254.10.1", RigAddress.baseUrl("169.254.10.1"))
        assertEquals("http://orbiter.local", RigAddress.baseUrl("orbiter.local"))
        assertEquals("http://127.0.0.1:4711", RigAddress.baseUrl("127.0.0.1:4711"))
        for (no in listOf(
            "", "8.8.8.8", "172.32.0.1", "192.169.1.1", "example.com", "orbiter.local.example.com",
            "https://192.168.1.42", "192.168.1.42/state", "192.168.1.42:0", "192.168.1.42:99999",
            "192.168.1", "192.168.1.256", "user@192.168.1.42", "-.local", "a b.local", ".local",
            "010.8.8.8", "192.168.01.42",
        )) {
            assertNull(no, RigAddress.baseUrl(no))
        }
    }
}
