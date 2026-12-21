package com.rawmechatronics.easyscanner

/**
 * The rig's angles: the encoder zero that makes the rig read a given
 * elevation, and the wraps of its angle ranges.
 *
 * The firmware (`el_user_from_raw` in `firmware/main/motion.c`) reports
 * `elevation = wrap180(el_sign · (raw − zero))`, with `raw` the encoder angle
 * after its motor-calibration correction. Moving the zero while the arm
 * stands still moves the reading by the same amount: `zero' = raw − el_sign ·
 * target`, and since `raw = zero + el_sign · elevation` (mod 360) that is
 * `zero + el_sign · (elevation − target)`. It is computed from `/state` alone
 * for that reason: `GET /test/encoder` gives the sensor's uncorrected angle,
 * which is not the frame the zero lives in when the correction is on.
 */
object RigLevel {
    /** The `el_zero_raw_deg`, in [0, 360), with which a rig now reading [rigElevationDeg] reads [targetElevationDeg]. */
    fun elevationZero(zeroRawDeg: Double, elSign: Int, rigElevationDeg: Double, targetElevationDeg: Double): Double {
        require(elSign == 1 || elSign == -1) { "el_sign $elSign" }
        return wrap360(zeroRawDeg + elSign * (rigElevationDeg - targetElevationDeg))
    }

    /** Into [0, 360). */
    fun wrap360(deg: Double): Double {
        val r = deg % 360.0
        // a tiny negative remainder plus 360 rounds to 360.0, which is 0
        return if (r < 0) (r + 360.0).let { if (it >= 360.0) 0.0 else it } else r
    }

    /** Into (−180, 180] — the firmware's `fmod(x + 540, 360) − 180` range, mirrored at the seam. */
    fun wrap180(deg: Double): Double {
        val r = wrap360(deg)
        return if (r > 180.0) r - 360.0 else r
    }
}
