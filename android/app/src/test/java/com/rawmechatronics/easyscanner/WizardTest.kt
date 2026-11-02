package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class WizardTest {
    private val none = Readiness.NONE
    private val calibrated = Readiness(boardConfirmed = true, focusLocked = true, cameraReady = true, planeReady = true, setupDone = false)
    private val ready = calibrated.copy(setupDone = true)

    @Test
    fun walksTheCalibrationInOrder() {
        val w = Wizard()
        assertEquals(Step.BOARD, w.update(none))
        assertEquals(Step.FOCUS, w.update(none.copy(boardConfirmed = true)))
        assertEquals(Step.CAMERA, w.update(none.copy(boardConfirmed = true, focusLocked = true)))
        assertEquals(Step.LASER, w.update(calibrated.copy(planeReady = false)))
        assertEquals(Step.SETUP, w.update(calibrated))
        assertEquals(Step.SCAN, w.update(ready))
    }

    @Test
    fun theScanWaitsForEveryCalibrationStep() {
        // a confirmed setup does not open the scan while a calibration step is missing
        assertFalse(ready.copy(planeReady = false).calibrated)
        assertEquals(Step.LASER, Wizard().update(ready.copy(planeReady = false)))
        assertTrue(ready.calibrated)
    }

    @Test
    fun aBrokenPrerequisiteMovesBack() {
        val w = Wizard()
        w.update(ready)
        // a new focus lock voids the camera check (and the plane with it)
        assertEquals(Step.CAMERA, w.update(ready.copy(cameraReady = false, planeReady = false)))
    }

    @Test
    fun theResultStaysUntilANewScan() {
        val w = Wizard()
        w.update(ready)
        w.finished()
        assertEquals(Step.DONE, w.update(ready))
        // the next scan asks for its setup again
        w.newScan(calibrated)
        assertEquals(Step.SETUP, w.step)
        w.finished()
        w.newScan(calibrated.copy(planeReady = false))
        assertEquals(Step.LASER, w.step)
    }
}
