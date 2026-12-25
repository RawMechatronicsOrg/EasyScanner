package com.rawmechatronics.easyscanner

import android.content.Context
import android.content.res.XmlResourceParser
import org.json.JSONArray
import org.json.JSONObject
import org.xmlpull.v1.XmlPullParser

/**
 * What one setting takes, and the type it is stored in: what its row on the
 * Settings screen lets a person choose, for a value that comes from a PC
 * ([RemoteControl]). No Android types: tested on the JVM.
 */
class SettingRule(
    val key: String,
    val kind: Kind,
    /** The default as the settings XML has it. */
    val default: String,
    /** A slider's range. */
    val range: IntRange = 0..0,
    /** A list's values; empty when they are not in the XML (the cameras). */
    val choices: List<String> = emptyList(),
) {
    enum class Kind { SWITCH, SLIDER, LIST, TEXT }

    /** [v] as it is stored: a Boolean, an Int or a String; an [IllegalArgumentException] says why it is not taken. */
    fun read(v: Any): Any = when (kind) {
        Kind.SWITCH -> requireNotNull(v as? Boolean ?: v.toString().lowercase().toBooleanStrictOrNull()) { "true or false" }
        Kind.SLIDER -> requireNotNull(v.toString().trim().toDoubleOrNull()?.takeIf { it == Math.rint(it) }?.toInt()?.takeIf { it in range }) {
            "a whole number ${range.first}..${range.last}"
        }
        Kind.LIST -> v.toString().also { require(choices.isEmpty() || it in choices) { "one of ${choices.joinToString(", ")}" } }
        Kind.TEXT -> text(v.toString().trim())
    }

    private fun text(s: String): String {
        when (key) {
            in PORTS -> require(s.toIntOrNull() in 1024..65535) { "a port, 1024..65535" }
            "phone_number" -> require(s.toIntOrNull() in 0..AppSettings.MAX_PHONE_NUMBER) { "0 (none) to ${AppSettings.MAX_PHONE_NUMBER}" }
            in TYPED_TEXT -> require(s.isEmpty() || StreamClient.parse(s) != null) { "a PC on this network, <ip>[:<port>]" }
            else -> {
                val d = s.replace(',', '.').toDoubleOrNull()
                require(d != null && d.isFinite() && d >= 0) { "a number, 0 or more" }
                // the app reads these with toInt, and would fall back to the default
                if (MEASURES[key]?.integer == true) require(s.toIntOrNull() != null) { "a whole number" }
            }
        }
        return s
    }

    /** The setting for a person or a program on the PC; [stored] is null while it has its default. */
    fun describe(stored: Any?): JSONObject = JSONObject().apply {
        put("value", stored ?: runCatching { read(default) }.getOrDefault(default))
        put("kind", kind.name.lowercase())
        if (stored != null) put("default", default)
        if (kind == Kind.SLIDER) put("range", JSONArray(listOf(range.first, range.last)))
        if (choices.isNotEmpty()) put("choices", JSONArray(choices))
    }

    private companion object {
        val PORTS = setOf("node_port", "node_stream_port")
    }
}

/** Every setting's [SettingRule], read from the settings XML the screens are made of, so the two never differ. */
object SettingRules {
    private const val ANDROID = "http://schemas.android.com/apk/res/android"
    private const val APP = "http://schemas.android.com/apk/res-auto"

    /** The main settings screen and every screen it opens. */
    private val SCREENS = listOf(
        R.xml.preferences, R.xml.prefs_board, R.xml.prefs_calibration, R.xml.prefs_camera, R.xml.prefs_detector, R.xml.prefs_engine,
        R.xml.prefs_gates, R.xml.prefs_hosted, R.xml.prefs_motion, R.xml.prefs_performance, R.xml.prefs_photos,
    )

    fun of(ctx: Context): Map<String, SettingRule> =
        SCREENS.flatMap { id -> ctx.resources.getXml(id).use { read(ctx, it) } }.associateBy { it.key }

    private fun read(ctx: Context, x: XmlResourceParser): List<SettingRule> {
        val out = ArrayList<SettingRule>()
        while (x.next() != XmlPullParser.END_DOCUMENT) {
            if (x.eventType != XmlPullParser.START_TAG) continue
            val kind = when (x.name) {
                "SwitchPreferenceCompat" -> SettingRule.Kind.SWITCH
                "SeekBarPreference" -> SettingRule.Kind.SLIDER
                "ListPreference" -> SettingRule.Kind.LIST
                "EditTextPreference" -> SettingRule.Kind.TEXT
                else -> continue
            }
            val key = x.getAttributeValue(ANDROID, "key") ?: continue
            val values = x.getAttributeResourceValue(ANDROID, "entryValues", 0)
            out += SettingRule(
                key, kind, x.getAttributeValue(ANDROID, "defaultValue").orEmpty(),
                x.getAttributeIntValue(APP, "min", 0)..x.getAttributeIntValue(ANDROID, "max", 100),
                if (values != 0) ctx.resources.getStringArray(values).toList() else emptyList(),
            )
        }
        return out
    }
}
