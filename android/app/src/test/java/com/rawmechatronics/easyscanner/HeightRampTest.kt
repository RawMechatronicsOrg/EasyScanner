package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class HeightRampTest {
    private fun channels(c: Int) = Triple((c shr 16) and 0xFF, (c shr 8) and 0xFF, c and 0xFF)

    /** Rec. 709 luma of an sRGB colour, 0..255: a stand-in for lightness, enough to see the ramp climb. */
    private fun luma(c: Int): Double {
        val (r, g, b) = channels(c)
        return 0.2126 * r + 0.7152 * g + 0.0722 * b
    }

    @Test
    fun endsOnViridisPastItsDarkQuarter() {
        // 0.25 of viridis lies half way between its stops at 0.2 (#414487) and 0.3 (#355F8D)
        assertEquals(Triple(0x3B, 0x52, 0x8A), channels(HeightRamp.rgb(0f)))
        assertEquals(0xFDE725, HeightRamp.rgb(1f))
        assertEquals(HeightRamp.rgb(0f), HeightRamp.rgb(-3f))
        assertEquals(HeightRamp.rgb(1f), HeightRamp.rgb(7f))
    }

    @Test
    fun lightnessClimbsAllTheWay() {
        val l = (0..100).map { luma(HeightRamp.rgb(it / 100f)) }
        for (i in 1 until l.size) assertTrue("step $i: ${l[i - 1]} -> ${l[i]}", l[i] > l[i - 1])
        // the low end stays visible on the near-black canvas (#080808, luma 8)
        assertTrue(l.first() > 60)
    }

    @Test
    fun rangeIgnoresStrays() {
        // 1000 points from 0 to 99.9 mm, plus two strays far below and above
        val zs = (0 until 1000).map { it / 10f } + listOf(-500f, 900f)
        val xyz = FloatArray(zs.size * 3).also { a -> zs.forEachIndexed { i, z -> a[3 * i + 2] = z } }
        val r = HeightRamp.range(xyz)
        assertTrue("lo ${r.lo}", r.lo in 0f..2f)
        assertTrue("hi ${r.hi}", r.hi in 97f..100f)
    }

    @Test
    fun flatCloudGetsTheMinimumSpan() {
        val xyz = FloatArray(30).also { a -> for (i in 0 until 10) a[3 * i + 2] = 12f }
        val r = HeightRamp.range(xyz)
        assertEquals(HeightRamp.MIN_SPAN_MM, r.hi - r.lo, 1e-4f)
        assertEquals(12f, (r.lo + r.hi) / 2, 1e-4f)
    }

    @Test
    fun coloursFollowZAndClampOutsideTheRange() {
        val xyz = floatArrayOf(0f, 0f, 10f, 0f, 0f, 20f, 0f, 0f, -5f, 0f, 0f, 50f, 0f, 0f, 15f)
        val rgb = HeightRamp.colours(xyz, HeightRamp.Range(10f, 20f))
        fun at(i: Int) = ((rgb[3 * i].toInt() and 0xFF) shl 16) or ((rgb[3 * i + 1].toInt() and 0xFF) shl 8) or (rgb[3 * i + 2].toInt() and 0xFF)
        assertEquals(HeightRamp.rgb(0f), at(0))
        assertEquals(HeightRamp.rgb(1f), at(1))
        assertEquals(HeightRamp.rgb(0f), at(2))
        assertEquals(HeightRamp.rgb(1f), at(3))
        // the middle of the range: the table's nearest level to the ramp's middle
        val (r, g, b) = channels(at(4))
        val (mr, mg, mb) = channels(HeightRamp.rgb(.5f))
        assertTrue(kotlin.math.abs(r - mr) <= 2 && kotlin.math.abs(g - mg) <= 2 && kotlin.math.abs(b - mb) <= 2)
    }

    @Test
    fun legendIsOpaqueAndSpansTheRamp() {
        val l = HeightRamp.legend(5)
        assertEquals(5, l.size)
        assertTrue(l.all { (it ushr 24) == 0xFF })
        assertEquals(HeightRamp.rgb(0f), l.first() and 0xFFFFFF)
        assertEquals(HeightRamp.rgb(1f), l.last() and 0xFFFFFF)
    }
}
