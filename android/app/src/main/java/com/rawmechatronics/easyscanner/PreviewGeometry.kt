package com.rawmechatronics.easyscanner

import android.graphics.Matrix
import android.graphics.RectF
import android.view.Surface
import kotlin.math.max

/**
 * How the camera picture sits on the display. The preview buffer, the
 * analysis frames and the overlay layers are all in sensor orientation; the
 * scanner runs landscape either way up (`sensorLandscape`), so the quarter
 * turns between them follow the display's current rotation, not a fixed
 * portrait as before.
 */
object PreviewGeometry {

    fun degrees(displayRotation: Int) = when (displayRotation) {
        Surface.ROTATION_90 -> 90
        Surface.ROTATION_180 -> 180
        Surface.ROTATION_270 -> 270
        else -> 0
    }

    /**
     * Degrees clockwise that turn a sensor-oriented frame upright on a display
     * at [displayRotation] (a `Surface.ROTATION_*`), for a back camera mounted
     * at [sensorOrientation]: with the usual 90° sensor that is 0 in the
     * natural landscape and 180 upside down.
     */
    fun frameRotation(sensorOrientation: Int, displayRotation: Int) =
        ((sensorOrientation - degrees(displayRotation)) % 360 + 360) % 360

    /**
     * The TextureView transform. Camera2's SurfaceTexture already turns the
     * buffer upright for the device's natural orientation; what is left is
     * the display's own rotation, plus the scale that keeps the buffer's
     * aspect (Camera2Basic's configureTransform).
     */
    fun textureMatrix(viewW: Int, viewH: Int, bufW: Int, bufH: Int, displayRotation: Int): Matrix {
        val m = Matrix()
        val view = RectF(0f, 0f, viewW.toFloat(), viewH.toFloat())
        val cx = view.centerX()
        val cy = view.centerY()
        when (displayRotation) {
            Surface.ROTATION_90, Surface.ROTATION_270 -> {
                val buffer = RectF(0f, 0f, bufH.toFloat(), bufW.toFloat())
                buffer.offset(cx - buffer.centerX(), cy - buffer.centerY())
                m.setRectToRect(view, buffer, Matrix.ScaleToFit.FILL)
                val s = max(viewH.toFloat() / bufH, viewW.toFloat() / bufW)
                m.postScale(s, s, cx, cy)
                m.postRotate(90f * (displayRotation - 2), cx, cy)
            }
            Surface.ROTATION_180 -> m.postRotate(180f, cx, cy)
        }
        return m
    }

    /**
     * The picture's size in the space [availW]×[availH]: as tall as it fits,
     * at [aspect] (width / height), leaving [panelMin] for the panel beside it.
     */
    fun fit(availW: Int, availH: Int, aspect: Float, panelMin: Int): Pair<Int, Int> {
        val w = minOf(availH * aspect, (availW - panelMin).toFloat()).coerceAtLeast(1f)
        return w.toInt() to (w / aspect).toInt()
    }
}
