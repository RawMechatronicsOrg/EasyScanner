package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class SettingsTextTest {
    @Test
    fun unitsFollowTheNumberSiStyle() {
        assertEquals("45 mm", withUnit("45", "mm"))
        assertEquals("≥ 12 corners", withUnit("12", "corners", "≥"))
        assertEquals("≤ 1.2 px RMS", withUnit("1.2", "px RMS", "≤"))
        assertEquals("≥ 15°", withUnit("15", "°", "≥"))
        assertEquals("≤ 10°/s", withUnit("10", "°/s", "≤"))
        assertEquals("≥ 3×", withUnit("3", "×", "≥"))
        assertEquals("8000 µs", withUnit("8000", "µs"))
        assertEquals("≥ 100", withUnit("100", "", "≥"))
    }

    @Test
    fun numbersReadAsTyped() {
        assertEquals("45", plain(45.0))
        assertEquals("33.3", plain(33.3))
        assertEquals("0", plain(0.0))
        assertEquals("8.1", plain(8100 / 1000.0))
    }

    @Test
    fun focusAndShutterReadLikeACamera() {
        assertNull(focusDistanceCm(0))
        assertEquals(33, focusDistanceCm(30))
        assertEquals(10, focusDistanceCm(100))
        assertEquals(1000, focusDistanceCm(1))
        assertEquals(125, shutterDenominator(8000))
        assertEquals(30, shutterDenominator(33000))
        assertEquals(10000, shutterDenominator(100))
    }

    private fun words(s: String) = s.split(Regex("\\s+")).filter { it.isNotEmpty() && !it.all { c -> c == '-' } }

    @Test
    fun reflowJoinsParagraphsAndKeepsEveryWord() {
        for (name in listOf("OFL-Rajdhani.txt", "OFL-Geist.txt", "OFL-GeistMono.txt")) {
            val original = File("src/main/assets/licenses", name).readText()
            val flowed = reflow(original)
            assertEquals(name, words(original), words(flowed))
            val lines = flowed.lines()
            // headings stand alone, paragraphs are one line each
            assertTrue(name, "PREAMBLE" in lines)
            assertTrue(name, "DISCLAIMER" in lines)
            assertTrue(name, lines.any { it.startsWith("The goals of the Open Font License (OFL) are to stimulate worldwide development") })
            assertTrue(name, lines.none { it.isNotEmpty() && it.all { c -> c == '-' } })
        }
    }

    @Test
    fun reflowLeavesAShortUpperCaseParagraphAlone() {
        assertEquals("NOTE\nThe text goes on here.", reflow("NOTE\nThe text\ngoes on here.\n"))
        assertEquals("ALL CAPS ON ONE LINE", reflow("ALL CAPS ON ONE LINE"))
        assertEquals("a b\n\nc", reflow("a\r\nb\r\n\r\n-----\r\nc"))
    }
}
