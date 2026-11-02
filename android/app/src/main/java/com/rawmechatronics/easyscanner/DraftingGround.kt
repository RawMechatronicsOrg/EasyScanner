package com.rawmechatronics.easyscanner

import android.content.Context
import android.graphics.Canvas
import android.graphics.ColorFilter
import android.graphics.Paint
import android.graphics.PixelFormat
import android.graphics.drawable.Drawable
import androidx.core.content.ContextCompat

/**
 * The portal's media ground: the canvas under a faint drafting grid and a
 * diagonal hatch. It sits under a thumbnail while it decodes and stands in
 * for one when a scan has no photos. Drawn rather than tiled from a bitmap so
 * the lines stay one hairline at every density.
 */
class DraftingGround(context: Context) : Drawable() {
    private val dp = context.resources.displayMetrics.density
    private val fill = ContextCompat.getColor(context, R.color.rwm_bg_canvas)
    private val grid = Paint().apply {
        color = ContextCompat.getColor(context, R.color.rwm_border_subtle)
        strokeWidth = 1f
    }
    private val hatch = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.rwm_grid_line)
        strokeWidth = dp
    }

    override fun draw(canvas: Canvas) {
        val b = bounds
        canvas.save()
        canvas.clipRect(b)
        canvas.drawColor(fill)
        val cell = GRID_DP * dp
        var x = b.left + cell
        while (x < b.right) { canvas.drawLine(x, b.top.toFloat(), x, b.bottom.toFloat(), grid); x += cell }
        var y = b.top + cell
        while (y < b.bottom) { canvas.drawLine(b.left.toFloat(), y, b.right.toFloat(), y, grid); y += cell }
        // 45° strokes, bottom-left to top-right, started far enough left to cover the corner
        val step = HATCH_DP * dp
        val h = b.height().toFloat()
        var s = b.left - h
        while (s < b.right) { canvas.drawLine(s, b.bottom.toFloat(), s + h, b.top.toFloat(), hatch); s += step }
        canvas.restore()
    }

    override fun setAlpha(alpha: Int) {
        grid.alpha = alpha
        hatch.alpha = alpha
        invalidateSelf()
    }

    override fun setColorFilter(colorFilter: ColorFilter?) {
        grid.colorFilter = colorFilter
        hatch.colorFilter = colorFilter
        invalidateSelf()
    }

    @Deprecated("Deprecated in Java")
    override fun getOpacity() = PixelFormat.OPAQUE

    private companion object {
        const val GRID_DP = 24f
        const val HATCH_DP = 9f
    }
}
