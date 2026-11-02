package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Test

class ScanGridTest {
    @Test
    fun landscapePhonesGetTwoToThreeColumns() {
        // the list's inner width: the window less a 48 dp navigation bar, a ~30 dp cutout and 12 dp of padding
        assertEquals(2, ScanGrid.cardColumns(620f, landscape = true))   // a small phone
        assertEquals(2, ScanGrid.cardColumns(690f, landscape = true))   // Galaxy S24, 780 dp
        assertEquals(3, ScanGrid.cardColumns(766f, landscape = true))   // Galaxy A23, 856 dp
        assertEquals(3, ScanGrid.cardColumns(1280f, landscape = true))  // a tablet: three wide cards, not five
        assertEquals(2, ScanGrid.cardColumns(300f, landscape = true))   // split screen: never one strip in landscape
    }

    @Test
    fun portraitGetsOneToTwo() {
        assertEquals(1, ScanGrid.cardColumns(348f, landscape = false))
        assertEquals(1, ScanGrid.cardColumns(400f, landscape = false))
        assertEquals(2, ScanGrid.cardColumns(788f, landscape = false))
        assertEquals(2, ScanGrid.cardColumns(1200f, landscape = false))
        assertEquals(1, ScanGrid.cardColumns(200f, landscape = false))
    }

    @Test
    fun photoCells() {
        assertEquals(3, ScanGrid.photoColumns(360f))
        assertEquals(3, ScanGrid.photoColumns(312f))   // the landscape side pane of a 780 dp phone
        assertEquals(2, ScanGrid.photoColumns(150f))
        assertEquals(7, ScanGrid.photoColumns(780f))
    }
}
