package com.rawmechatronics.easyscanner

import com.rawmechatronics.easyscanner.FrameResult.Gate
import com.rawmechatronics.easyscanner.FrameResult.H
import com.rawmechatronics.easyscanner.FrameResult.Imu
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Test

class HudTest {
    private fun frame(vararg slots: Pair<Int, Float>) = FrameResult(H.LEN).apply {
        data.fill(Float.NaN)
        for ((slot, v) in slots) data[slot] = v
    }

    @Test
    fun boardChipTellsSeenWrongAndNone() {
        assertEquals(Hud.Board.Seen(46, goodFit = true),
            Hud.board(frame(H.DETECTED to 1f, H.N_CORNERS to 46f, H.REPROJ_RMS to 0.7f, H.N_MARKERS to 30f), 1.2))
        assertEquals(Hud.Board.Seen(12, goodFit = false),
            Hud.board(frame(H.DETECTED to 1f, H.N_CORNERS to 12f, H.REPROJ_RMS to 2.1f, H.N_MARKERS to 9f), 1.2))
        // markers but no corners: the settings name another board
        assertEquals(Hud.Board.Wrong(7), Hud.board(frame(H.DETECTED to 0f, H.N_CORNERS to 0f, H.N_MARKERS to 7f), 1.2))
        assertEquals(Hud.Board.None, Hud.board(frame(H.DETECTED to 0f, H.N_CORNERS to 0f, H.N_MARKERS to 2f), 1.2))
    }

    @Test
    fun gyroChipFollowsTheCalibration() {
        assertNull(Hud.gyro(frame(H.IMU_STATE to Imu.OFF.toFloat())))
        assertEquals(Hud.Gyro.Calibrating(40, lastFitRejected = false),
            Hud.gyro(frame(H.IMU_STATE to Imu.COLLECTING.toFloat(), H.IMU_PROGRESS to 0.4f)))
        assertEquals(Hud.Gyro.Calibrating(0, lastFitRejected = true),
            Hud.gyro(frame(H.IMU_STATE to Imu.REJECTED.toFloat())))
        assertEquals(Hud.Gyro.Calibrated, Hud.gyro(frame(H.IMU_STATE to Imu.CALIBRATED.toFloat())))
        assertEquals(Hud.Gyro.NoClock, Hud.gyro(frame(H.IMU_STATE to Imu.NO_CLOCK.toFloat())))
    }

    @Test
    fun holdOnlyWhileScanningWithTheGateOn() {
        val jumped = frame(H.GATE_REASON to Gate.JUMP.toFloat())
        assertEquals(Gate.JUMP, Hud.hold(jumped, gateOn = true, scanning = true))
        assertNull(Hud.hold(jumped, gateOn = true, scanning = false))
        assertNull(Hud.hold(jumped, gateOn = false, scanning = true))
        assertNull(Hud.hold(frame(H.GATE_REASON to Gate.ACCEPT.toFloat()), gateOn = true, scanning = true))
    }

    @Test
    fun everyGateVerdictOfTheEngineHasALabel() {
        // scan_algo::gate::Reject, 1 to 14; 14 is the blur gate's
        assertEquals(14, Gate.BLURRED)
        for (reason in Gate.ACCEPT..Gate.BLURRED) {
            assertNotEquals("verdict $reason", "?", Hud.gateLabel(reason, 2, 5))
        }
        assertEquals("moved while the shutter was open", Hud.gateLabel(Gate.BLURRED, 0, 5))
        assertEquals("?", Hud.gateLabel(Gate.BLURRED + 1, 0, 5))
    }

    @Test
    fun cloudChipAppearsWithTheFirstPoint() {
        assertNull(Hud.cloud(frame(H.CLOUD_RAW to 0f, H.CLOUD_POINTS to 0f)))
        assertEquals(0f, Hud.cloud(frame(H.CLOUD_RAW to 120f, H.CLOUD_POINTS to 0f)))
        assertEquals("12 k", Hud.pointsText(12_345f))
        assertEquals("1.5 M", Hud.pointsText(1_500_000f))
    }
}
