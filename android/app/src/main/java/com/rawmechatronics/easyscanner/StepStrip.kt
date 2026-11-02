package com.rawmechatronics.easyscanner

import android.content.Context
import android.text.TextUtils
import android.util.AttributeSet
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.widget.LinearLayout
import android.widget.TextView
import androidx.core.content.ContextCompat
import androidx.core.widget.TextViewCompat

/**
 * The row at the top of the panel: the guided steps, or in expert mode the
 * four tool modes. Each cell is an upper-case label under a 3 dp bar — amber
 * for the one on screen, a deeper amber for a finished one, a hairline for
 * the rest — the portal's progress-rule idiom rather than tabs. A step that
 * waits for an earlier one is dimmed and stays tappable, so the panel can say
 * what it waits for.
 */
class StepStrip @JvmOverloads constructor(ctx: Context, attrs: AttributeSet? = null) : LinearLayout(ctx, attrs) {

    enum class State { CURRENT, DONE, OPEN, LOCKED }

    data class Item(val label: String, val state: State)

    /** A cell was tapped (its index), whatever its state. */
    var onSelect: ((Int) -> Unit)? = null

    private class Cell(val root: LinearLayout, val bar: View, val label: TextView)

    private val cells = ArrayList<Cell>()
    private var items: List<Item> = emptyList()
    private val dp = resources.displayMetrics.density

    init {
        orientation = HORIZONTAL
    }

    fun set(next: List<Item>) {
        if (next == items) return
        if (next.size != cells.size) rebuild(next.size)
        items = next
        next.forEachIndexed { i, it -> bind(cells[i], it) }
    }

    private fun rebuild(n: Int) {
        removeAllViews()
        cells.clear()
        val ripple = TypedValue().also { context.theme.resolveAttribute(android.R.attr.selectableItemBackground, it, true) }
        repeat(n) { i ->
            val bar = View(context)
            val label = TextView(context).apply {
                TextViewCompat.setTextAppearance(this, R.style.RWM_StepLabel)
                // neither caps nor line limits travel with a text appearance set from code
                isAllCaps = true
                maxLines = 1
                ellipsize = TextUtils.TruncateAt.END
                setPadding(0, (6 * dp).toInt(), 0, 0)
            }
            val root = LinearLayout(context).apply {
                orientation = VERTICAL
                gravity = Gravity.START
                minimumHeight = (44 * dp).toInt()
                setPadding(0, (6 * dp).toInt(), 0, (6 * dp).toInt())
                setBackgroundResource(ripple.resourceId)
                isClickable = true
                isFocusable = true
                setOnClickListener { onSelect?.invoke(i) }
                addView(bar, LayoutParams(LayoutParams.MATCH_PARENT, (3 * dp).toInt()))
                addView(label, LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT))
            }
            addView(root, LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f).apply {
                if (i > 0) marginStart = (6 * dp).toInt()
            })
            cells.add(Cell(root, bar, label))
        }
    }

    private fun bind(c: Cell, item: Item) {
        fun color(id: Int) = ContextCompat.getColor(context, id)
        val (bar, text) = when (item.state) {
            State.CURRENT -> R.color.rwm_accent_500 to R.color.rwm_fg_primary
            State.DONE -> R.color.rwm_accent_700 to R.color.rwm_fg_secondary
            State.OPEN -> R.color.rwm_border_strong to R.color.rwm_fg_secondary
            State.LOCKED -> R.color.rwm_border to R.color.rwm_fg_muted
        }
        // the state is the bar's and the label's colour: a glyph does not fit a
        // five-step strip in a landscape panel ("CAMERA" alone takes the cell)
        c.bar.setBackgroundColor(color(bar))
        c.label.text = item.label
        c.label.setTextColor(color(text))
        c.root.contentDescription = item.label + ", " + context.getString(
            when (item.state) {
                State.CURRENT -> R.string.cd_step_current
                State.DONE -> R.string.cd_step_done
                State.OPEN -> R.string.cd_step_open
                State.LOCKED -> R.string.cd_step_locked
            }
        )
    }
}
