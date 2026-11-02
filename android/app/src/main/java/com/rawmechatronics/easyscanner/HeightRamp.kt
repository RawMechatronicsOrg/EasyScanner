package com.rawmechatronics.easyscanner

/**
 * Height colours for a Z-up cloud: viridis over the cloud's own Z range.
 * The cloud's RGB is the camera's colour at the laser pixel, tinted by the
 * laser itself (often all pink), so it rarely shows the shape; the height
 * does. Viridis because it is perceptually uniform (equal steps in Z read as
 * equal steps in colour, also for colour-blind eyes); it starts above its
 * darkest quarter, whose deep purple would vanish into the near-black canvas.
 */
object HeightRamp {
    /** matplotlib's viridis at 0, 0.1, … 1. Linear steps between them stay within a few levels of the full map. */
    private val STOPS = intArrayOf(
        0x440154, 0x482475, 0x414487, 0x355F8D, 0x2A788E, 0x21918C,
        0x22A884, 0x44BF70, 0x7AD151, 0xBDDF26, 0xFDE725,
    )

    /** Where on viridis the lowest point lands: past the purple that is lost on the canvas. */
    const val START = 0.25f

    /** Percentiles of the range: a few stray points above or below must not squeeze the object into one colour. */
    const val LOW_PERCENTILE = 0.01f
    const val HIGH_PERCENTILE = 0.99f

    /** The cloud's Z range, robust to strays: the 1st and 99th percentile of (a sample of) its points. */
    class Range(val lo: Float, val hi: Float)

    /** 0xRRGGBB at [t] in 0..1 along the used part of the ramp ([START]..1 of viridis). */
    fun rgb(t: Float): Int {
        val v = (START + (1f - START) * t.coerceIn(0f, 1f)) * (STOPS.size - 1)
        val i = v.toInt().coerceAtMost(STOPS.size - 2)
        val f = v - i
        val a = STOPS[i]
        val b = STOPS[i + 1]
        fun mix(shift: Int): Int {
            val ca = (a shr shift) and 0xFF
            val cb = (b shr shift) and 0xFF
            return (ca + (cb - ca) * f + .5f).toInt().coerceIn(0, 255)
        }
        return (mix(16) shl 16) or (mix(8) shl 8) or mix(0)
    }

    fun range(xyz: FloatArray, sample: Int = PlyCloud.SAMPLE): Range {
        val n = xyz.size / 3
        if (n == 0) return Range(0f, 1f)
        val step = maxOf(1, n / sample)
        val z = FloatArray((n + step - 1) / step) { xyz[3 * (it * step) + 2] }
        z.sort()
        val lo = z[((z.size - 1) * LOW_PERCENTILE).toInt()]
        val hi = z[((z.size - 1) * HIGH_PERCENTILE + .5f).toInt()]
        // a flat cloud (a sheet of paper) still gets a ramp, centred on it
        return if (hi - lo < MIN_SPAN_MM) Range((lo + hi) / 2 - MIN_SPAN_MM / 2, (lo + hi) / 2 + MIN_SPAN_MM / 2) else Range(lo, hi)
    }

    /** One RGB triple per point, in the layout of [PlyCloud.rgb]; points outside [r] take the end colours. */
    fun colours(xyz: FloatArray, r: Range): ByteArray {
        val lut = IntArray(LUT) { rgb(it / (LUT - 1f)) }
        val out = ByteArray(xyz.size)
        val k = (LUT - 1) / (r.hi - r.lo)
        for (p in 0 until xyz.size / 3) {
            val c = lut[((xyz[3 * p + 2] - r.lo) * k + .5f).toInt().coerceIn(0, LUT - 1)]
            out[3 * p] = (c shr 16).toByte()
            out[3 * p + 1] = (c shr 8).toByte()
            out[3 * p + 2] = c.toByte()
        }
        return out
    }

    /** Colours for a legend bar, bottom to top of the range, as opaque ARGB. */
    fun legend(steps: Int = 8): IntArray = IntArray(steps) { 0xFF000000.toInt() or rgb(it / (steps - 1f)) }

    /** 256 levels: finer than the eye separates along the ramp, and one table lookup per point. */
    private const val LUT = 256
    /** The narrowest range spread over the ramp, mm: below it, scan noise would be coloured as shape. */
    const val MIN_SPAN_MM = 5f
}
