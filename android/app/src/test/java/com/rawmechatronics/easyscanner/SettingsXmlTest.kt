package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.w3c.dom.Element
import java.io.File
import javax.xml.parsers.DocumentBuilderFactory

/**
 * The settings XML, split over the main screen and its sub-screens, against
 * the flat preferences.xml it replaced: [AppSettings] reads every value by
 * key, so each key must keep its preference type, default, dependency and
 * (sliders, lists) its range or choices, wherever it now lives.
 */
class SettingsXmlTest {
    private val android = "http://schemas.android.com/apk/res/android"
    private val app = "http://schemas.android.com/apk/res-auto"
    private val xmlDir = File("src/main/res/xml")

    /**
     * tag key default dependency [extra...] — preferences.xml as of 086ae28, the
     * hosted mode's port (prefs_hosted.xml) as feat/normal-node had it (530fb03),
     * Keep raw data (the device capture, docs/CAPTURE.md), off unless asked for,
     * the hosted mode's stream port (docs/STREAM.md), and the engine on a PC
     * and its address (prefs_engine.xml, docs/STREAM.md "Phone-led").
     */
    private val expected = """
        SwitchPreferenceCompat expert_mode false -
        SwitchPreferenceCompat keep_raw false -
        ListPreference target_fps 30 - @array/fps_labels @array/fps_values
        SwitchPreferenceCompat auto_resolution true -
        ListPreference max_long_side 1920 - @array/long_side_labels @array/long_side_values
        ListPreference camera_id - - - -
        SwitchPreferenceCompat manual_focus false -
        SeekBarPreference focus_tenths 30 manual_focus 0 100 -
        SwitchPreferenceCompat manual_exposure false -
        SeekBarPreference exposure_us 8000 manual_exposure 100 33000 100
        SeekBarPreference iso 400 manual_exposure 50 3200 50
        SeekBarPreference exposure_comp 0 - -12 12 -
        EditTextPreference board_squares_x 8 -
        EditTextPreference board_squares_y 8 -
        EditTextPreference board_square_mm 45.0 -
        EditTextPreference board_marker_mm 33.3 -
        EditTextPreference board_dict 5 -
        SwitchPreferenceCompat laser_enabled true -
        ListPreference laser_color red - @array/laser_color_labels @array/laser_color_values
        SeekBarPreference laser_thresh 12 - 1 80 -
        SeekBarPreference laser_min_sat 40 - 0 200 -
        SwitchPreferenceCompat laser_without_board true -
        EditTextPreference volume_height_mm 0 -
        EditTextPreference volume_margin_mm 20 -
        SwitchPreferenceCompat gate_enabled true expert_mode
        EditTextPreference gate_min_corners 12 expert_mode
        EditTextPreference gate_max_reproj_px 1.2 expert_mode
        EditTextPreference gate_min_margin 3 expert_mode
        EditTextPreference gate_max_speed 50 expert_mode
        EditTextPreference gate_max_turn 10 expert_mode
        EditTextPreference gate_max_jump_mm 3 expert_mode
        EditTextPreference gate_recover_frames 5 expert_mode
        EditTextPreference gate_min_incidence_deg 15 expert_mode
        EditTextPreference gate_min_mass 100 expert_mode
        EditTextPreference gate_min_range_mm 120 expert_mode
        EditTextPreference gate_max_range_mm 600 expert_mode
        SwitchPreferenceCompat photos_with_scan true -
        ListPreference photo_trigger both - @array/photo_trigger_labels @array/photo_trigger_values
        EditTextPreference photo_interval_s 5 -
        EditTextPreference photo_move_mm 50 -
        EditTextPreference photo_turn_deg 10 -
        EditTextPreference photo_max_speed 40 -
        EditTextPreference photo_max_turn 8 -
        SwitchPreferenceCompat imu_enabled true -
        SwitchPreferenceCompat imu_smooth false imu_enabled
        SwitchPreferenceCompat imu_record true -
        SeekBarPreference calib_views 64 - 8 128 -
        SeekBarPreference plane_views 10 - 3 32 -
        SwitchPreferenceCompat aruco3 false -
        SwitchPreferenceCompat roi_tracking true -
        SwitchPreferenceCompat ring_markers false -
        SwitchPreferenceCompat draw_grid true -
        SwitchPreferenceCompat draw_axes true -
        SwitchPreferenceCompat draw_corners true -
        SwitchPreferenceCompat draw_volume true -
        SwitchPreferenceCompat draw_cloud true -
        EditTextPreference phone_number 0 -
        EditTextPreference node_port 8080 -
        EditTextPreference node_stream_port 8081 -
        SwitchPreferenceCompat engine_on_pc false -
        EditTextPreference engine_pc - engine_on_pc
    """.trimIndent().lines().associate { line -> line.split(' ').let { it[1] to line } }

    private fun Element.attr(ns: String, name: String) = getAttributeNS(ns, name).ifEmpty { "-" }

    /** Every element of every settings XML, with the file it is in. */
    private fun elements(): List<Pair<String, Element>> =
        xmlDir.listFiles { f -> f.name == "preferences.xml" || f.name.startsWith("prefs_") }!!.sorted().flatMap { f ->
            val doc = DocumentBuilderFactory.newInstance().apply { isNamespaceAware = true }.newDocumentBuilder().parse(f)
            val all = doc.getElementsByTagName("*")
            (0 until all.length).map { f.name to all.item(it) as Element }
        }

    /** Keys that store a value (a plain Preference row opens a screen or shows a note). */
    private fun stored() = elements().filter { (_, e) ->
        e.attr(android, "key") != "-" && e.tagName != "Preference"
    }

    private fun describe(e: Element): String {
        val base = listOf(e.tagName, e.attr(android, "key"), e.attr(android, "defaultValue"), e.attr(android, "dependency"))
        val extra = when (e.tagName) {
            "SeekBarPreference" -> listOf(e.attr(app, "min"), e.attr(android, "max"), e.attr(app, "seekBarIncrement"))
            "ListPreference" -> listOf(e.attr(android, "entries"), e.attr(android, "entryValues"))
            else -> emptyList()
        }
        return (base + extra).joinToString(" ")
    }

    @Test
    fun everyKeyKeepsItsTypeDefaultAndDependency() {
        val found = stored().associate { (_, e) -> e.attr(android, "key") to describe(e) }
        assertEquals(expected.keys.sorted(), found.keys.sorted())
        for ((key, line) in expected) assertEquals(key, line, found[key])
    }

    @Test
    fun everyKeyLivesOnOneScreen() {
        val keys = elements().map { it.second.attr(android, "key") }.filter { it != "-" }
        assertEquals(keys.groupBy { it }.filterValues { it.size > 1 }.keys, emptySet<String>())
    }

    @Test
    fun everyTypedNumberHasAUnit() {
        val typed = stored().filter { it.second.tagName == "EditTextPreference" }.map { it.second.attr(android, "key") }.filter { it !in TYPED_TEXT }
        assertEquals(typed.sorted(), MEASURES.keys.sorted())
    }

    @Test
    fun everyScreenRowOpensAFragmentThatExists() {
        val targets = elements().map { it.second.attr(app, "fragment") }.filter { it != "-" }.distinct()
        assertTrue(targets.size >= 9)
        for (name in targets) Class.forName(name, false, javaClass.classLoader)
    }

    @Test
    fun theLicencesTheAboutScreenOpensAreBundled() {
        val assets = elements().filter { it.second.tagName == "extra" }.map { it.second.attr(android, "value") }
        assertEquals(setOf("licenses/OFL-Rajdhani.txt", "licenses/OFL-Geist.txt", "licenses/OFL-GeistMono.txt"), assets.toSet())
        for (a in assets) assertTrue(a, File("src/main/assets", a).isFile)
    }
}
