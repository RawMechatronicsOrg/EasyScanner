package com.rawmechatronics.easyscanner

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.util.AttributeSet
import android.view.View
import androidx.core.content.ContextCompat
import com.rawmechatronics.easyscanner.FrameResult.Layer

/**
 * Draws the newest [FrameResult]'s layers over the camera preview. Layers are
 * in analysis-frame pixels (sensor orientation); one matrix rotates and
 * scales them onto the view, so the float data is drawn in place, uncopied.
 * The board is drawn as drafting hairlines with amber corners, the cloud in
 * the RWM confirmation colours (`cloud_level_*`).
 */
class OverlayView @JvmOverloads constructor(ctx: Context, attrs: AttributeSet? = null) : View(ctx, attrs) {

    var source: TripleBuffer<FrameResult>? = null
    /** Degrees clockwise from the analysis frame to the display (see [PreviewGeometry.frameRotation]). */
    var frameRotation = 0
    /** After each draw, the result drawn: a host's results are timed to here (`docs/STREAM.md`, `result_latency_ms`). */
    var onDrawn: ((FrameResult) -> Unit)? = null

    private val m = Matrix()
    private val dp = resources.displayMetrics.density

    private fun stroke(color: Int, widthDp: Float, round: Boolean = false) = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        this.color = color
        style = Paint.Style.STROKE
        strokeWidth = widthDp * dp
        if (round) strokeCap = Paint.Cap.ROUND
    }

    private fun color(id: Int) = ContextCompat.getColor(context, id)

    private val paints = mapOf(
        Layer.CORNERS to stroke(color(R.color.rwm_accent_400), 5f, round = true),
        Layer.RINGS to stroke(Color.rgb(64, 230, 64), 9f, round = true),
        Layer.GRID to stroke(Color.argb(90, 255, 255, 255), 1f),
        Layer.OUTLINE to stroke(Color.argb(220, 250, 250, 250), 1.5f),
        Layer.AXIS_X to stroke(Color.rgb(255, 64, 64), 3f),
        Layer.AXIS_Y to stroke(Color.rgb(64, 230, 64), 3f),
        Layer.AXIS_Z to stroke(Color.rgb(64, 120, 255), 3f),
        Layer.VOLUME to stroke(Color.argb(150, 60, 110, 120), 1f),
        Layer.CLOUD to stroke(Color.rgb(170, 210, 190), 2f, round = true),
        Layer.LASER_RAW to stroke(Color.rgb(255, 0, 255), 3f, round = true),
        Layer.LASER_IN to stroke(Color.rgb(255, 255, 0), 3f, round = true),
        Layer.LASER_OUT to stroke(Color.rgb(120, 120, 120), 3f, round = true),
        Layer.LASER_FIT to stroke(Color.rgb(255, 165, 0), 2f),
        // held back by the scan gates: red for a whole frame, cyan for single
        // points (orange/amber already mean the stripe fit and cloud level 1)
        Layer.LASER_FRAME_GATED to stroke(Color.rgb(255, 60, 60), 3f, round = true),
        Layer.LASER_POINT_GATED to stroke(Color.rgb(0, 200, 255), 3f, round = true),
        // the cloud by confirmation: grey, then amber -> lime -> green as
        // more viewpoints agree; the confirmed levels a little larger
        Layer.CLOUD_L0 to stroke(color(R.color.cloud_level_0), 2.5f, round = true),
        Layer.CLOUD_L1 to stroke(color(R.color.cloud_level_1), 3f, round = true),
        Layer.CLOUD_L2 to stroke(color(R.color.cloud_level_2), 3f, round = true),
        Layer.CLOUD_L3 to stroke(color(R.color.cloud_level_3), 3.5f, round = true),
    )

    /**
     * Dark rims drawn under the cloud dots, so each level keeps its colour
     * over a bright, grey or same-coloured camera picture alike.
     */
    private val halos = listOf(Layer.CLOUD_L0, Layer.CLOUD_L1, Layer.CLOUD_L2, Layer.CLOUD_L3).associateWith {
        stroke(Color.argb(150, 0, 0, 0), paints.getValue(it).strokeWidth / dp + 2f, round = true)
    }

    override fun onDraw(canvas: Canvas) {
        val r = source?.latest() ?: return
        val fw = r[FrameResult.H.FRAME_W]
        val fh = r[FrameResult.H.FRAME_H]
        if (fw <= 0f || fh <= 0f) return
        val rot = ((frameRotation % 360) + 360) % 360
        val (rw, rh) = if (rot % 180 == 0) fw to fh else fh to fw
        val s = minOf(width / rw, height / rh)
        m.reset()
        m.postRotate(rot.toFloat())
        when (rot) {
            90 -> m.postTranslate(fh, 0f)
            180 -> m.postTranslate(fw, fh)
            270 -> m.postTranslate(0f, fw)
        }
        m.postScale(s, s)
        m.postTranslate((width - rw * s) / 2f, (height - rh * s) / 2f)

        canvas.save()
        canvas.concat(m)
        r.forEachLayer { kind, stride, count, offset ->
            val paint = paints[kind] ?: return@forEachLayer
            halos[kind]?.let { draw(canvas, r, stride, count, offset, it, s) }
            draw(canvas, r, stride, count, offset, paint, s)
        }
        canvas.restore()
        onDrawn?.invoke(r)
    }

    private fun draw(canvas: Canvas, r: FrameResult, stride: Int, count: Int, offset: Int, paint: Paint, s: Float) {
        val base = paint.strokeWidth
        paint.strokeWidth = base / s // widths are in screen pixels
        if (stride == 4) canvas.drawLines(r.data, offset, count * 4, paint)
        else if (stride == 2) canvas.drawPoints(r.data, offset, count * 2, paint)
        paint.strokeWidth = base
    }
}
