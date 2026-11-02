package com.rawmechatronics.easyscanner

import android.view.Surface
import org.junit.Assert.assertEquals
import org.junit.Test

class PreviewGeometryTest {
    @Test
    fun landscapeEitherWayUp() {
        // the usual back camera, mounted 90°: upright in the natural landscape, upside down in the other
        assertEquals(0, PreviewGeometry.frameRotation(90, Surface.ROTATION_90))
        assertEquals(180, PreviewGeometry.frameRotation(90, Surface.ROTATION_270))
        // the old portrait-locked layout turned the frame by the sensor orientation itself
        assertEquals(90, PreviewGeometry.frameRotation(90, Surface.ROTATION_0))
        // a camera mounted 270° (some phones) is the mirror case
        assertEquals(180, PreviewGeometry.frameRotation(270, Surface.ROTATION_90))
        assertEquals(0, PreviewGeometry.frameRotation(270, Surface.ROTATION_270))
    }

    @Test
    fun pictureTakesTheHeightAndLeavesThePanelItsWidth() {
        // a 2400×1080 phone in landscape, 4:3 picture: 1440 wide, the panel gets 960
        assertEquals(1440 to 1080, PreviewGeometry.fit(2400, 1080, 4f / 3f, 787))
        // a squarer screen: the panel's minimum wins and the picture shrinks at its aspect
        assertEquals(1213 to 909, PreviewGeometry.fit(2000, 1200, 4f / 3f, 787))
    }
}
