package com.rawmechatronics.easyscanner

/** Column counts for the scan list and the photo grids, from the space they get. */
object ScanGrid {
    /**
     * The narrowest column of scan cards, dp, the card's 12 dp of gaps
     * included: its action row holds three 48 dp buttons beside the padding
     * and an age ("4 DAYS AGO"), and its title (a date and a time in
     * Rajdhani) fits on one line.
     */
    const val MIN_CARD_DP = 248f

    /** A photo cell, dp: three across a phone's portrait width, three to four in the landscape side pane. */
    const val PHOTO_CELL_DP = 104f

    /**
     * Scan cards across a list [widthDp] wide inside its padding (the window
     * less the bars and the cutout): as many as fit at [MIN_CARD_DP], two to
     * three in landscape (a landscape phone leaves 620–850 dp), one to two in
     * portrait, so cards neither shrink below their action row nor turn into
     * wide strips on a tablet.
     */
    fun cardColumns(widthDp: Float, landscape: Boolean): Int {
        val fit = (widthDp / MIN_CARD_DP).toInt()
        return if (landscape) fit.coerceIn(2, 3) else fit.coerceIn(1, 2)
    }

    /** Photo cells across a grid [widthDp] wide; at least two, so a narrow pane still reads as a grid. */
    fun photoColumns(widthDp: Float): Int = maxOf(2, (widthDp / PHOTO_CELL_DP).toInt())
}
