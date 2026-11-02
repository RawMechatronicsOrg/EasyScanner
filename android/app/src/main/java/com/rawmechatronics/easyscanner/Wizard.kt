package com.rawmechatronics.easyscanner

/**
 * The guided flow, in the order every launch walks it: the four calibration
 * steps, the scan's setup, the scan, its result. Calibration and scanning
 * never share a screen: the scan opens only once all four calibration steps
 * are done in this launch.
 */
enum class Step { BOARD, FOCUS, CAMERA, LASER, SETUP, SCAN, DONE }

/** The steps that calibrate the scanner, in order. */
val CALIBRATION_STEPS = listOf(Step.BOARD, Step.FOCUS, Step.CAMERA, Step.LASER)

/**
 * What this launch has done so far, refreshed from every frame result.
 * Nothing carries over from an earlier launch: the saved calibrations are
 * there to be checked (the camera) or replaced (the laser plane), not trusted.
 */
data class Readiness(
    /** The board in the settings was confirmed in view in this launch. */
    val boardConfirmed: Boolean,
    /** The lens was locked in this launch (or the camera has no manual focus). */
    val focusLocked: Boolean,
    /** A camera calibration for this focus was checked, or solved, in this launch. */
    val cameraReady: Boolean,
    /** The laser plane was fitted in this launch, with that calibration. */
    val planeReady: Boolean,
    /** The scan's setup (photos, object size, laser colour) was confirmed for this scan. */
    val setupDone: Boolean,
) {
    fun done(s: Step) = when (s) {
        Step.BOARD -> boardConfirmed
        Step.FOCUS -> focusLocked
        Step.CAMERA -> cameraReady
        Step.LASER -> planeReady
        Step.SETUP -> setupDone
        Step.SCAN, Step.DONE -> false
    }

    /** The first step still to do: everything before it holds. */
    val firstOpen get() = Step.entries.first { !done(it) }

    /** All four calibration steps hold: the scan may open. */
    val calibrated get() = CALIBRATION_STEPS.all { done(it) }

    companion object {
        val NONE = Readiness(boardConfirmed = false, focusLocked = false, cameraReady = false, planeReady = false, setupDone = false)
    }
}

/**
 * The step on screen: always the first one not done, so the flow moves on by
 * itself and comes back when a prerequisite breaks (a new focus lock voids the
 * camera check, a new camera calibration the laser plane). There is no
 * jumping ahead; going back is done by clearing a step's state (see
 * MainActivity's `back`). Only the result stays on screen until a new scan.
 * Pure logic, no Android calls.
 */
class Wizard {
    var step = Step.BOARD
        private set

    fun update(r: Readiness): Step {
        if (step != Step.DONE) step = r.firstOpen
        return step
    }

    /** The scan is finished and saved: its result stays until [newScan]. */
    fun finished() {
        step = Step.DONE
    }

    /** Leave the result: the next scan starts at its setup, or wherever the state says. */
    fun newScan(r: Readiness) {
        step = Step.SETUP
        update(r)
    }
}
