package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class FrameResultTest {
    @Test
    fun theHeaderIsGivenByNameWithNullWhereThereIsNoNumber() {
        // every slot of the header once, and nothing else
        assertEquals((0 until FrameResult.H.LEN).toList(), FrameResult.SLOTS.values.toList())
        val r = FrameResult()
        r.data[FrameResult.H.N_CORNERS] = 46f
        r.data[FrameResult.H.REPROJ_RMS] = Float.NaN
        val o = r.numbers()
        assertEquals(46.0, o.getDouble("n_corners"), 0.0)
        assertTrue(o.isNull("reproj_rms"))
        assertEquals(FrameResult.H.LEN, o.length())
    }
}
