package com.rawmechatronics.easyscanner

import android.app.Dialog
import android.content.Context
import android.content.res.ColorStateList
import android.graphics.Typeface
import android.os.Bundle
import android.text.InputType
import android.text.SpannableStringBuilder
import android.text.Spanned
import android.text.TextPaint
import android.text.style.MetricAffectingSpan
import android.view.View
import android.view.WindowManager
import android.widget.EditText
import android.widget.TextView
import androidx.annotation.PluralsRes
import androidx.annotation.StringRes
import androidx.appcompat.app.AlertDialog
import androidx.core.os.bundleOf
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.updatePadding
import androidx.preference.EditTextPreference
import androidx.preference.EditTextPreferenceDialogFragmentCompat
import androidx.preference.ListPreference
import androidx.preference.ListPreferenceDialogFragmentCompat
import androidx.preference.Preference
import androidx.preference.PreferenceDialogFragmentCompat
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import kotlin.math.abs
import kotlin.math.roundToInt

/**
 * A typed setting's number: its unit (a symbol, or [counted], a word that
 * takes the number's plural) and whether the setting is a floor
 * ("≥ 12 corners") or a ceiling ("≤ 1.2 px RMS"). [integer] settings are
 * parsed with toInt by [AppSettings], which falls back to the default on
 * "12.0", so their keyboard offers no decimal point; [signed] ones may be
 * negative. A setting that is no number but an address or a token has its
 * keyboard in [text] (an InputType), and a [secret] one shows whether it is
 * set, never what it is.
 */
internal class Measure(
    @StringRes val unit: Int = 0,
    val bound: String = "",
    val integer: Boolean = false,
    @PluralsRes val counted: Int = 0,
    val signed: Boolean = false,
    val text: Int = 0,
    val secret: Boolean = false,
) {
    /** The unit after [value] ("" for none); a counted word is plural unless the value is 1. */
    fun unitFor(ctx: Context, value: String): String = when {
        counted != 0 -> ctx.resources.getQuantityString(counted, value.toIntOrNull() ?: 2)
        unit != 0 -> ctx.getString(unit)
        else -> ""
    }
}

private const val MIN = "≥"
private const val MAX = "≤"

/** Every EditTextPreference, by key (SettingsXmlTest checks that none is missing). */
internal val MEASURES: Map<String, Measure> = mapOf(
    "board_squares_x" to Measure(integer = true),
    "board_squares_y" to Measure(integer = true),
    "board_square_mm" to Measure(R.string.unit_mm),
    "board_marker_mm" to Measure(R.string.unit_mm),
    "board_dict" to Measure(integer = true),
    "volume_height_mm" to Measure(R.string.unit_mm),
    "volume_margin_mm" to Measure(R.string.unit_mm),
    "photo_interval_s" to Measure(R.string.unit_s),
    "photo_move_mm" to Measure(R.string.unit_mm),
    "photo_turn_deg" to Measure(R.string.unit_deg),
    "photo_max_speed" to Measure(R.string.unit_mm_s),
    "photo_max_turn" to Measure(R.string.unit_deg_s),
    "gate_min_corners" to Measure(bound = MIN, integer = true, counted = R.plurals.unit_corners),
    "gate_max_reproj_px" to Measure(R.string.unit_px_rms, MAX),
    "gate_min_margin" to Measure(R.string.unit_times, MIN),
    "gate_max_jump_mm" to Measure(R.string.unit_mm, MAX),
    "gate_max_speed" to Measure(R.string.unit_mm_s, MAX),
    "gate_max_turn" to Measure(R.string.unit_deg_s, MAX),
    "gate_recover_frames" to Measure(integer = true, counted = R.plurals.unit_frames),
    "gate_min_range_mm" to Measure(R.string.unit_mm, MIN),
    "gate_max_range_mm" to Measure(R.string.unit_mm, MAX),
    "gate_min_incidence_deg" to Measure(R.string.unit_deg, MIN),
    "gate_min_mass" to Measure(bound = MIN),
    "rig_address" to Measure(text = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_URI),
    "rig_mount_pitch_deg" to Measure(R.string.unit_deg, signed = true),
    "node_port" to Measure(integer = true),
    "host_address" to Measure(text = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_URI),
    "host_token" to Measure(text = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD, secret = true),
)

/**
 * "≥ 12 corners", "1.2 px RMS", "10°", "3×": a space before a unit that
 * starts with a letter (SI style, µ included), none before ° or ×.
 */
internal fun withUnit(value: String, unit: String, bound: String = ""): String = buildString {
    if (bound.isNotEmpty()) append(bound).append(' ')
    append(value)
    if (unit.isNotEmpty()) {
        if (unit.first().isLetter()) append(' ')
        append(unit)
    }
}

/** 45.0 → "45", 33.3 → "33.3": a number the way a person types it (and the board sheets print it). */
internal fun plain(d: Double): String =
    if (d == Math.rint(d) && abs(d) < 1e15) d.toLong().toString() else d.toString()

/** The focus slider's tenths of a diopter as a distance in cm; null at 0, focused at infinity. */
internal fun focusDistanceCm(tenths: Int): Int? = if (tenths <= 0) null else (1000.0 / tenths).roundToInt()

/** An exposure time as the shutter-speed denominator photographers read: 8000 µs → 1/125 s. */
internal fun shutterDenominator(us: Int): Int = (1e6 / us.coerceAtLeast(1)).roundToInt()

/**
 * The licence files are hard-wrapped at ~76 columns, which re-wraps raggedly
 * on a phone: each paragraph's lines are joined, so the text wraps to the
 * screen. A block's short upper-case first line ("PREAMBLE") stays a heading
 * on its own line; the dashed rules, drawn for a fixed-width terminal, go.
 * Every word stays (SettingsTextTest).
 */
internal fun reflow(text: String): String =
    text.replace("\r\n", "\n").split(Regex("\n[ \t]*\n")).mapNotNull { block ->
        val lines = block.lines().map(String::trim).filter { it.isNotEmpty() && !it.all { c -> c == '-' } }
        if (lines.isEmpty()) return@mapNotNull null
        val first = lines.first()
        val heading = lines.size > 1 && first.length <= 32 && first.any(Char::isLetter) && first == first.uppercase()
        if (heading) first + "\n" + lines.drop(1).joinToString(" ") else lines.joinToString(" ")
    }.joinToString("\n\n")

/**
 * Formats the settings rows: the value in Geist Mono ([ValueSpan]) on the
 * summary's first line, the row's note (its XML summary) below it in the
 * summary's muted Geist. A preference keeps no second text view for its
 * value, so both share the summary.
 */
class Rows(private val ctx: Context) {
    private val face: Typeface = ctx.resources.getFont(R.font.geist_mono)
    private val colors: ColorStateList = ctx.getColorStateList(R.color.rwm_pref_value)
    private val dictNames = ctx.resources.getStringArray(R.array.aruco_dict_names)

    fun value(text: CharSequence, note: CharSequence? = null): CharSequence =
        SpannableStringBuilder().append(text, ValueSpan(face, colors), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE).apply {
            if (!note.isNullOrEmpty()) append('\n').append(note)
        }

    private fun notSet(note: CharSequence?): CharSequence =
        if (note.isNullOrEmpty()) ctx.getString(R.string.pref_not_set) else "${ctx.getString(R.string.pref_not_set)}\n$note"

    /** The typed number with its unit, the keyboard a number pad; an address or a token as text. */
    fun bind(p: EditTextPreference) {
        val note = p.summary
        val m = MEASURES[p.key]
        p.summaryProvider = Preference.SummaryProvider<EditTextPreference> { e ->
            val text = e.text?.trim().orEmpty()
            when {
                text.isEmpty() -> notSet(note)
                m?.secret == true -> value(ctx.getString(R.string.host_token_set), note)
                e.key == "board_dict" -> value(dictLabel(text), note)
                else -> value(withUnit(text, m?.unitFor(ctx, text).orEmpty(), m?.bound.orEmpty()), note)
            }
        }
        p.setOnBindEditTextListener { edit ->
            edit.inputType = when {
                m != null && m.text != 0 -> m.text
                else -> InputType.TYPE_CLASS_NUMBER or
                    (if (m?.integer == true) 0 else InputType.TYPE_NUMBER_FLAG_DECIMAL) or
                    (if (m?.signed == true) InputType.TYPE_NUMBER_FLAG_SIGNED else 0)
            }
            edit.setSelection(edit.length())
        }
    }

    /** The chosen entry's label. */
    fun bind(p: ListPreference) {
        val note = p.summary
        p.summaryProvider = Preference.SummaryProvider<ListPreference> { l ->
            l.entry?.let { value(it, note) } ?: notSet(note)
        }
    }

    /** OpenCV's name for a predefined dictionary id, as the board sheets print it ("DICT_5X5_100"). */
    fun dictName(id: Int): String = dictNames.getOrNull(id) ?: id.toString()

    /** "5 · DICT_5X5_100": the typed id and its name. */
    private fun dictLabel(id: String): String =
        id.toIntOrNull()?.let { dictNames.getOrNull(it) }?.let { ctx.getString(R.string.pref_board_dict_value, id, it) } ?: id
}

/**
 * Geist Mono in [colors], picked by the text view's own state: a disabled
 * row (a dependency off, the scan gates without expert mode) greys its value
 * along with its title and note.
 */
private class ValueSpan(private val face: Typeface, private val colors: ColorStateList) : MetricAffectingSpan() {
    override fun updateMeasureState(paint: TextPaint) {
        paint.typeface = face
    }

    override fun updateDrawState(paint: TextPaint) {
        paint.typeface = face
        paint.color = colors.getColorForState(paint.drawableState, colors.defaultColor)
    }
}

/**
 * The library's fragment manager tag for a preference dialog; using it
 * keeps its own one-dialog-at-a-time check working.
 */
internal const val DIALOG_TAG = "androidx.preference.PreferenceFragment.DIALOG"

/**
 * What the library's onCreateDialog does, with [MaterialAlertDialogBuilder]:
 * the library's plain AlertDialog.Builder takes alertDialogTheme, this one
 * the theme's materialAlertDialogTheme (ThemeOverlay.RWM.Dialog: Rajdhani
 * title, amber text buttons, the raised surface, 10dp corners), like every
 * other dialog of the app.
 */
private fun PreferenceDialogFragmentCompat.materialDialog(
    createView: (Context) -> View?,
    bindView: (View) -> Unit,
    prepare: (AlertDialog.Builder) -> Unit,
): Dialog {
    val p = preference
    val builder = MaterialAlertDialogBuilder(requireContext())
        .setTitle(p.dialogTitle)
        .setIcon(p.dialogIcon)
        .setPositiveButton(p.positiveButtonText, this)
        .setNegativeButton(p.negativeButtonText, this)
    val content = createView(requireContext())
    if (content != null) {
        bindView(content)
        builder.setView(content)
    } else {
        builder.setMessage(p.dialogMessage)
    }
    prepare(builder)
    return builder.create()
}

/** A typed value's dialog: the number in Geist Mono, its unit beside the field, the keyboard up. */
class EditValueDialog : EditTextPreferenceDialogFragmentCompat() {
    fun forKey(key: String) = apply { arguments = bundleOf(ARG_KEY to key) }

    override fun onCreateDialog(savedInstanceState: Bundle?): Dialog =
        materialDialog({ onCreateDialogView(it) }, { onBindDialogView(it) }, { onPrepareDialogBuilder(it) }).apply {
            window?.setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_STATE_ALWAYS_VISIBLE)
        }

    override fun onBindDialogView(view: View) {
        super.onBindDialogView(view)
        val p = preference as EditTextPreference
        // the field's label for TalkBack, and a prompt while it is empty
        view.findViewById<EditText>(android.R.id.edit)?.hint = p.title
        view.findViewById<TextView>(R.id.pref_unit)?.text = MEASURES[p.key]?.unitFor(requireContext(), p.text.orEmpty()).orEmpty()
    }
}

/** A list setting's dialog: one tap picks and closes, as in the library's. */
class ChoiceDialog : ListPreferenceDialogFragmentCompat() {
    fun forKey(key: String) = apply { arguments = bundleOf(ARG_KEY to key) }

    override fun onCreateDialog(savedInstanceState: Bundle?): Dialog =
        materialDialog({ onCreateDialogView(it) }, { onBindDialogView(it) }, { onPrepareDialogBuilder(it) })
}

/**
 * Pads a settings screen's scrolling view so its last row clears the
 * navigation bar, while the list itself scrolls on under the bar (edge to
 * edge: targetSdk 36). The sides and the top are the activity's padding.
 */
internal fun padForNavigationBar(scroller: View) {
    val base = scroller.paddingBottom
    ViewCompat.setOnApplyWindowInsetsListener(scroller) { v, insets ->
        val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout())
        v.updatePadding(bottom = base + bars.bottom)
        insets
    }
}
