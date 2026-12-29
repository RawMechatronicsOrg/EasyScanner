package com.rawmechatronics.easyscanner

import com.rawmechatronics.easyscanner.SettingRule.Kind
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

/** What a setting takes from a PC ([RemoteControl]): what its row on the Settings screen would, and nothing else. */
class SettingRuleTest {
    private fun refuses(r: SettingRule, v: Any, says: String) {
        val e = assertThrows(IllegalArgumentException::class.java) { r.read(v) }
        assertTrue("${r.key} $v: ${e.message}", says in e.message.orEmpty())
    }

    @Test
    fun aSwitchTakesABoolean() {
        val r = SettingRule("keep_raw", Kind.SWITCH, "false")
        assertEquals(true, r.read(true))
        assertEquals(false, r.read("False"))
        refuses(r, "yes", "true or false")
        refuses(r, 1, "true or false")
    }

    @Test
    fun aSliderTakesAWholeNumberInItsRange() {
        val r = SettingRule("iso", Kind.SLIDER, "400", 50..3200)
        assertEquals(800, r.read(800))
        assertEquals(50, r.read("50"))
        assertEquals(400, r.read(400.0))
        for (v in listOf(49, 3201, 1.5, "much", 1e12)) refuses(r, v, "50..3200")
    }

    @Test
    fun aListTakesOneOfItsValuesAndACameraAnyIdTheProviderChecks() {
        val r = SettingRule("laser_color", Kind.LIST, "red", choices = listOf("red", "green", "auto"))
        assertEquals("green", r.read("green"))
        refuses(r, "blue", "red, green, auto")
        assertEquals("52", SettingRule("camera_id", Kind.LIST, "").read(52))
    }

    @Test
    fun typedTextIsANumberOfTheKindTheAppReads() {
        assertEquals("33.3", SettingRule("board_marker_mm", Kind.TEXT, "33.3").read(33.3))
        assertEquals("4,5", SettingRule("volume_margin_mm", Kind.TEXT, "20").read("4,5"))
        refuses(SettingRule("volume_margin_mm", Kind.TEXT, "20"), "-1", "0 or more")
        refuses(SettingRule("volume_margin_mm", Kind.TEXT, "20"), "NaN", "0 or more")
        // read with toInt by the app, which would take the default instead
        refuses(SettingRule("board_squares_x", Kind.TEXT, "8"), "8.5", "whole")
        assertEquals("12", SettingRule("gate_min_corners", Kind.TEXT, "12").read(12))
    }

    @Test
    fun aPortAnAddressAndThePhonesNumberAreChecked() {
        assertEquals("8090", SettingRule("node_port", Kind.TEXT, "8080").read(8090))
        refuses(SettingRule("node_port", Kind.TEXT, "8080"), 80, "1024..65535")
        assertEquals("192.168.0.215:8090", SettingRule("engine_pc", Kind.TEXT, "").read("192.168.0.215:8090"))
        refuses(SettingRule("engine_pc", Kind.TEXT, ""), "8.8.8.8", "on this network")
        assertEquals("3", SettingRule("phone_number", Kind.TEXT, "0").read(3))
        assertEquals("0", SettingRule("phone_number", Kind.TEXT, "0").read(0))
        for (v in listOf(-1, 100, "two")) refuses(SettingRule("phone_number", Kind.TEXT, "0"), v, "0 (none) to 99")
    }

    @Test
    fun aSettingIsDescribedWithWhatItTakes() {
        val r = SettingRule("iso", Kind.SLIDER, "400", 50..3200)
        val untouched = r.describe(null)
        assertEquals(400, untouched.getInt("value"))
        assertEquals("slider", untouched.getString("kind"))
        assertEquals("[50,3200]", untouched.getJSONArray("range").toString())
        assertFalse(untouched.has("default"))
        val changed = r.describe(800)
        assertEquals(800, changed.getInt("value"))
        assertEquals("400", changed.getString("default"))
    }
}
