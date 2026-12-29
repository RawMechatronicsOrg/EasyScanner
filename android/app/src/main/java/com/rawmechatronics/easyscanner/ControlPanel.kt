package com.rawmechatronics.easyscanner

import android.view.View
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView
import com.rawmechatronics.easyscanner.databinding.ActivityMainBinding

/**
 * One action of the panel; [onLong] is an optional second action on a long
 * press. [id] names it for a PC ([RemoteControl]), whatever its label says.
 */
class Act(val id: String, val label: String, val enabled: Boolean = true, val onLong: (() -> Unit)? = null, val run: () -> Unit)

/**
 * What the panel shows for the step (guided) or mode (expert) on screen:
 * a title with its number, what to do, how it goes (the live read-out, in
 * mono), one primary action and up to three secondary ones.
 */
data class PanelState(
    val kicker: String,
    val title: String,
    val body: String,
    val readout: String,
    val primary: Act?,
    val secondary: List<Act> = emptyList(),
) {
    val actions get() = listOfNotNull(primary) + secondary
}

/**
 * Puts a [PanelState] on the panel's views. The guided steps and the expert
 * modes both describe themselves as a [PanelState], so the buttons live here
 * once: the one amber action bottom right, where the right thumb rests in
 * landscape; up to two hairline actions share its row, three get a row of
 * their own above it (the panel is short in landscape, so a row saved is the
 * read-out shown). [afterAction] runs after every click, so the panel shows
 * the action's effect without waiting for the next frame.
 */
class ControlPanel(private val b: ActivityMainBinding, private val afterAction: () -> Unit) {

    /** What the panel shows now. */
    var state: PanelState? = null
        private set
    private val rowButtons: List<Button> = listOf(b.action2, b.action3, b.action4)
    private val inlineButtons: List<Button> = listOf(b.inline1, b.inline2)
    /** The secondary actions in on-screen order, whichever buttons carry them. */
    private var secondaryOn: List<Button> = emptyList()

    init {
        b.action1.setOnClickListener { click(state?.primary) }
        (rowButtons + inlineButtons).forEach { btn ->
            btn.setOnClickListener { click(secondaryFor(btn)) }
            btn.setOnLongClickListener {
                val long = secondaryFor(btn)?.onLong ?: return@setOnLongClickListener false
                long()
                afterAction()
                true
            }
        }
    }

    private fun secondaryFor(btn: Button): Act? = state?.secondary?.getOrNull(secondaryOn.indexOf(btn))

    fun render(p: PanelState) {
        state = p
        b.stepKicker.setIfChanged(p.kicker)
        b.stepTitle.setIfChanged(p.title)
        b.status.setIfChanged(p.body)
        // a step that is all form (the scan's setup) has no instruction line to keep room for
        b.status.visibility = if (p.body.isEmpty()) View.GONE else View.VISIBLE
        b.readout.setIfChanged(p.readout)
        b.readout.visibility = if (p.readout.isEmpty()) View.GONE else View.VISIBLE
        bind(b.action1, p.primary)
        val ownRow = p.secondary.size > inlineButtons.size
        secondaryOn = if (ownRow) rowButtons else inlineButtons
        b.secondaryRow.visibility = if (ownRow) View.VISIBLE else View.GONE
        rowButtons.forEachIndexed { i, btn -> bind(btn, if (ownRow) p.secondary.getOrNull(i) else null) }
        inlineButtons.forEachIndexed { i, btn -> bind(btn, if (ownRow) null else p.secondary.getOrNull(i)) }
        // the primary is a little wider beside one hairline action; three in a row share it evenly
        val weight = if (!ownRow && p.secondary.size == inlineButtons.size) 1f else PRIMARY_WEIGHT
        val lp = b.action1.layoutParams as LinearLayout.LayoutParams
        if (lp.weight != weight) {
            lp.weight = weight
            b.action1.layoutParams = lp
        }
    }

    private fun bind(btn: Button, a: Act?) {
        btn.visibility = if (a == null) View.GONE else View.VISIBLE
        btn.setIfChanged(a?.label ?: "")
        btn.isEnabled = a?.enabled == true
    }

    /** Presses the action [id] as a tap on its button does; false when the panel has none, or not enabled. */
    fun press(id: String): Boolean {
        val a = state?.actions?.firstOrNull { it.id == id && it.enabled } ?: return false
        click(a)
        return true
    }

    private fun click(a: Act?) {
        if (a == null || !a.enabled) return
        a.run()
        afterAction()
    }

    private companion object {
        /** The primary's share of its row beside one secondary action (the layout's own weight). */
        const val PRIMARY_WEIGHT = 1.3f
    }
}

/** Set [s] only when it differs: a frame-rate refresh must not restart a running ellipsis or relayout. */
fun TextView.setIfChanged(s: String) {
    if (text.toString() != s) text = s
}
