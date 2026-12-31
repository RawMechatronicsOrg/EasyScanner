package com.rawmechatronics.easyscanner

import android.view.View
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat

/**
 * Pads [view] clear of the system bars. Targeting Android 15+ draws every
 * window edge to edge, so without this the content starts under the status
 * bar; AppCompat already counts its action bar into the top inset it passes on.
 */
fun padBelowBars(view: View) {
    val own = intArrayOf(view.paddingLeft, view.paddingTop, view.paddingRight, view.paddingBottom)
    ViewCompat.setOnApplyWindowInsetsListener(view) { v, insets ->
        val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout())
        v.setPadding(own[0] + bars.left, own[1] + bars.top, own[2] + bars.right, own[3] + bars.bottom)
        insets
    }
}
