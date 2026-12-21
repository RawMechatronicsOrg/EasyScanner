package com.rawmechatronics.easyscanner

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.hardware.camera2.CameraManager
import android.os.Build
import android.os.Bundle
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.annotation.XmlRes
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.updatePadding
import androidx.fragment.app.Fragment
import androidx.preference.EditTextPreference
import androidx.preference.ListPreference
import androidx.preference.Preference
import androidx.preference.PreferenceCategory
import androidx.preference.PreferenceFragmentCompat
import androidx.preference.PreferenceGroup
import androidx.preference.SeekBarPreference
import androidx.recyclerview.widget.RecyclerView
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgcodecs.Imgcodecs
import org.opencv.imgproc.Imgproc
import org.opencv.objdetect.QRCodeDetector
import java.io.File
import java.util.Locale

/**
 * Settings: a short main screen of what a scan needs (the printed board,
 * the laser, photos, the gyroscope, expert mode), the way into the Orbiter
 * rig, the server's camera and their settings ([OrbiterScreen]) and, under
 * Advanced, one sub-screen per group of engineering knobs, each a [Screen] over its own
 * XML (`res/xml/preferences.xml` is the main one, `prefs_*.xml` the rest)
 * opened through `app:fragment`. [AppSettings] reads every value by key, so
 * where a preference lives does not matter to it.
 *
 * The rows, section heads and dialogs are RWM (`styles_settings.xml`); the
 * column is capped at `settings_max_width` and centred, so a landscape phone
 * keeps rows readable. Edge to edge: this activity pads its content clear of
 * the status, action and side bars and cutouts; each list pads only its end
 * and scrolls under the navigation bar ([padForNavigationBar]).
 */
class SettingsActivity : AppCompatActivity(), PreferenceFragmentCompat.OnPreferenceStartFragmentCallback {
    override fun onCreate(savedInstanceState: Bundle?) {
        // Before super.onCreate: a fragment restored there reads preferenceTheme in its own
        // onCreate. The shared theme sets none, so this overlay carries it.
        theme.applyStyle(R.style.ThemeOverlay_RWM_Settings, true)
        super.onCreate(savedInstanceState)
        supportActionBar?.setDisplayHomeAsUpEnabled(true)
        padBesideBars(findViewById(android.R.id.content))
        if (savedInstanceState == null) {
            supportFragmentManager.beginTransaction().replace(android.R.id.content, MainScreen()).commit()
        }
    }

    /** Up walks back through the sub-screens, then leaves Settings. */
    override fun onSupportNavigateUp(): Boolean {
        onBackPressedDispatcher.onBackPressed()
        return true
    }

    override fun onPreferenceStartFragment(caller: PreferenceFragmentCompat, pref: Preference): Boolean {
        val name = pref.fragment ?: return false
        val fragment = supportFragmentManager.fragmentFactory.instantiate(classLoader, name)
        fragment.arguments = Bundle(pref.extras).apply { putCharSequence(ARG_TITLE, pref.title) }
        supportFragmentManager.beginTransaction()
            .setReorderingAllowed(true)
            .replace(android.R.id.content, fragment)
            .addToBackStack(name)
            .commit()
        return true
    }

    /**
     * Pads the content clear of the status bar, the action bar (AppCompat
     * counts it into the top inset it passes on), a side navigation bar and
     * a cutout in landscape, but not of the bottom bar: the lists run under it.
     */
    private fun padBesideBars(view: View) {
        ViewCompat.setOnApplyWindowInsetsListener(view) { v, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout())
            v.updatePadding(left = bars.left, top = bars.top, right = bars.right)
            insets
        }
    }

    /**
     * One settings screen over its XML: numbers the section heads
     * ("01 /"), formats the values ([Rows]), resolves a dependency on a
     * switch of another screen, opens the value dialogs in the RWM dialog
     * theme and names itself in the action bar.
     */
    abstract class Screen(@XmlRes private val xml: Int) : PreferenceFragmentCompat() {
        protected lateinit var rows: Rows

        override fun onCreatePreferences(savedInstanceState: Bundle?, rootKey: String?) {
            setPreferencesFromResource(xml, rootKey)
            rows = Rows(requireContext())
            val stored = preferenceManager.sharedPreferences
            var section = 0
            for (p in preferenceScreen.descendants()) {
                // The library resolves a dependency only inside one screen and throws for a
                // key it cannot find there. The scan gates depend on expert mode and smoothing
                // on the gyroscope, both switches of the main screen: such a dependency is taken
                // off and applied once from the stored value (a switch off disables its
                // dependents, as disableDependentsState is never set). The switch cannot change
                // while this screen covers it, and the main screen, always created first, has
                // stored its default on inflation.
                val dependency = p.dependency
                if (dependency != null && findPreference<Preference>(dependency) == null) {
                    p.dependency = null
                    p.isEnabled = stored?.getBoolean(dependency, false) == true
                }
                when (p) {
                    is PreferenceCategory -> p.summary = getString(R.string.pref_section_index, ++section)
                    is EditTextPreference -> rows.bind(p)
                    is ListPreference -> rows.bind(p)
                }
            }
            onScreenCreated()
        }

        /** After the rows are bound: fill or tie together what the XML cannot. */
        protected open fun onScreenCreated() {}

        override fun onCreateRecyclerView(
            inflater: LayoutInflater, parent: ViewGroup, savedInstanceState: Bundle?,
        ): RecyclerView = super.onCreateRecyclerView(inflater, parent, savedInstanceState).also {
            it.updatePadding(
                top = resources.getDimensionPixelSize(R.dimen.settings_list_top),
                bottom = resources.getDimensionPixelSize(R.dimen.settings_list_bottom),
            )
            padForNavigationBar(it)
        }

        override fun onResume() {
            super.onResume()
            showTitle()
        }

        /** The value dialogs as RWM dialogs ([EditValueDialog], [ChoiceDialog]). */
        @Suppress("DEPRECATION") // the library's dialogs still find their preference through the target fragment
        override fun onDisplayPreferenceDialog(preference: Preference) {
            if (parentFragmentManager.findFragmentByTag(DIALOG_TAG) != null) return
            val dialog = when (preference) {
                is EditTextPreference -> EditValueDialog().forKey(preference.key)
                is ListPreference -> ChoiceDialog().forKey(preference.key)
                else -> {
                    super.onDisplayPreferenceDialog(preference)
                    return
                }
            }
            dialog.setTargetFragment(this, 0)
            dialog.show(parentFragmentManager, DIALOG_TAG)
        }

        /**
         * A slider whose raw number needs reading (tenths of a diopter,
         * microseconds): its summary says what the value means, updated when
         * the slider is let go.
         */
        protected fun explainSlider(key: String, text: (Int) -> CharSequence) {
            val bar = findPreference<SeekBarPreference>(key) ?: return
            bar.summary = text(bar.value)
            bar.setOnPreferenceChangeListener { p, v ->
                p.summary = text(v as Int)
                true
            }
        }
    }

    /** The main screen; its entries show what their screens hold. */
    class MainScreen : Screen(R.xml.preferences) {
        override fun onResume() {
            super.onResume()
            val ctx = requireContext()
            val s = AppSettings.load(ctx)
            findPreference<Preference>("screen_board")?.summary = rows.value(boardText(s.board))
            findPreference<Preference>("screen_photos")?.summary = rows.value(photoText(s.photos))
            findPreference<Preference>("screen_about")?.summary =
                rows.value(getString(R.string.pref_about_value, appVersion(ctx).first))
        }

        /** "A2 · 8 × 10 · 45 mm squares · DICT_5X5_100": the preset's paper when it is one. */
        private fun boardText(b: AppSettings.Board): String {
            val text = getString(R.string.pref_board_value, b.squaresX, b.squaresY, plain(b.squareMm), rows.dictName(b.dict))
            val paper = AppSettings.BOARD_PRESETS.firstOrNull { it.board == b }?.paper
            return if (paper != null) getString(R.string.pref_board_preset, paper, text) else text
        }

        private fun photoText(p: AppSettings.Photos): String = when (p.trigger) {
            "interval" -> getString(R.string.pref_photo_timing_interval, plain(p.intervalS))
            "motion" -> getString(R.string.pref_photo_timing_motion, plain(p.moveMm), plain(p.turnDeg))
            else -> getString(R.string.pref_photo_timing_both, plain(p.intervalS), plain(p.moveMm), plain(p.turnDeg))
        }
    }

    class BoardScreen : Screen(R.xml.prefs_board)

    class PhotoScreen : Screen(R.xml.prefs_photos) {
        /**
         * Only the chosen trigger's numbers count (AppSettings sends the
         * other one as 0 = off), so the rest are greyed while it is chosen.
         */
        override fun onScreenCreated() {
            val trigger = findPreference<ListPreference>("photo_trigger") ?: return
            fun show(t: String?) {
                findPreference<Preference>("photo_interval_s")?.isEnabled = t != "motion"
                findPreference<Preference>("photo_move_mm")?.isEnabled = t != "interval"
                findPreference<Preference>("photo_turn_deg")?.isEnabled = t != "interval"
            }
            show(trigger.value)
            trigger.setOnPreferenceChangeListener { _, v ->
                show(v as String)
                true
            }
        }
    }

    class CameraScreen : Screen(R.xml.prefs_camera) {
        override fun onScreenCreated() {
            val ctx = requireContext()
            val mgr = ctx.getSystemService(CameraManager::class.java)
            val fps = AppSettings.load(ctx).targetFps
            val cams = CameraInfo.backCameraIds(mgr).map { CameraInfo.query(mgr, it, fps, 0) }
            findPreference<ListPreference>("camera_id")?.apply {
                entries = cams.map { it.label }.toTypedArray()
                entryValues = cams.map { it.id }.toTypedArray()
                if (value == null && cams.isNotEmpty()) value = cams.first().id
            }
            explainSlider("focus_tenths") { tenths ->
                val distance = focusDistanceCm(tenths)?.let { cm ->
                    if (cm < 100) getString(R.string.pref_distance_cm, cm)
                    else getString(R.string.pref_distance_m, plain(Math.round(cm / 10.0) / 10.0))
                } ?: getString(R.string.pref_focus_infinity)
                val diopters = String.format(Locale.ROOT, "%.1f", tenths / 10.0)
                rows.value(getString(R.string.pref_focus_value, diopters, distance), getString(R.string.pref_focus_value_note))
            }
            explainSlider("exposure_us") { us ->
                val time = if (us < 1000) getString(R.string.pref_exposure_us_value, us)
                else getString(R.string.pref_exposure_ms, plain(us / 1000.0))
                rows.value(
                    getString(R.string.pref_exposure_value, time, shutterDenominator(us)),
                    getString(R.string.pref_exposure_value_note),
                )
            }
        }
    }

    class DetectorScreen : Screen(R.xml.prefs_detector)

    class GatesScreen : Screen(R.xml.prefs_gates) {
        /** The gates are greyed without expert mode (their dependency, see [Screen]); the note says why. */
        override fun onScreenCreated() {
            val expert = preferenceManager.sharedPreferences?.getBoolean("expert_mode", false) == true
            findPreference<Preference>("gates_locked")?.isVisible = !expert
        }
    }

    class MotionScreen : Screen(R.xml.prefs_motion)

    class CalibrationScreen : Screen(R.xml.prefs_calibration)

    class PerformanceScreen : Screen(R.xml.prefs_performance)

    /**
     * Orbiter → Rig, server camera and host: what is typed is checked before
     * it is stored, a change of host wakes the uploader at once, and the host's
     * address (with its token) can be read off the QR code the host shows.
     */
    class OrbiterScreen : Screen(R.xml.prefs_orbiter) {
        /** Where the camera app writes the picture of the host's QR code. */
        private val qrFile by lazy { File(requireContext().cacheDir, "qr/host.jpg") }

        private val takeQr = registerForActivityResult(ActivityResultContracts.TakePicture()) { taken -> if (taken) readQr() }

        // the manifest declares CAMERA, so the system asks for it before another app may take a picture for this one
        private val askCamera = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted -> if (granted) startQr() }

        override fun onScreenCreated() {
            findPreference<EditTextPreference>("host_address")?.setOnPreferenceChangeListener { _, value ->
                val text = value.toString().trim()
                val ok = text.isEmpty() || HostAddress.baseUrl(text) != null
                if (ok) uploadsChanged() else Toast.makeText(requireContext(), getString(R.string.host_bad_address, text), Toast.LENGTH_LONG).show()
                ok
            }
            findPreference<EditTextPreference>("host_token")?.setOnPreferenceChangeListener { _, value ->
                // what a header can carry; anything else could never be sent
                val ok = value.toString().trim().all { it.code in 0x21..0x7E }
                if (ok) uploadsChanged() else Toast.makeText(requireContext(), R.string.host_bad_token, Toast.LENGTH_LONG).show()
                ok
            }
            findPreference<Preference>("host_wifi_only")?.setOnPreferenceChangeListener { _, _ -> uploadsChanged(); true }
            findPreference<EditTextPreference>("node_port")?.setOnPreferenceChangeListener { _, value ->
                value.toString().trim().toIntOrNull()?.let { it in 1024..65535 } == true
            }
            findPreference<Preference>("host_scan_qr")?.setOnPreferenceClickListener {
                // the camera app would take the camera from the server in the middle of its scan
                if (CaptureNodeService.active) Toast.makeText(requireContext(), R.string.node_active, Toast.LENGTH_LONG).show()
                else if (ContextCompat.checkSelfPermission(requireContext(), Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) startQr()
                else askCamera.launch(Manifest.permission.CAMERA)
                true
            }
        }

        /** The new value is stored after the listener returns: the uploader looks once it is. */
        private fun uploadsChanged() {
            val app = requireContext().applicationContext
            view?.post { Uploads.kick(app, now = true) }
        }

        private fun startQr() {
            try {
                qrFile.parentFile?.mkdirs()
                qrFile.delete()
                val ctx = requireContext()
                takeQr.launch(FileProvider.getUriForFile(ctx, "${ctx.packageName}.files", qrFile))
            } catch (e: Exception) {
                // no camera app, or the file could not be offered
                Toast.makeText(requireContext(), getString(R.string.host_qr_failed, e.message ?: e.javaClass.simpleName), Toast.LENGTH_LONG).show()
            }
        }

        /**
         * Reads the QR code in the picture with OpenCV, which the app carries
         * anyway for the board — no scanner library, no Play services. The code
         * holds the host's address, alone or with its token ([HostAddress.fromQr]).
         */
        private fun readQr() {
            val ctx = requireContext().applicationContext
            val file = qrFile
            Thread {
                val result = runCatching {
                    System.loadLibrary("opencv_java4")
                    val full = Imgcodecs.imread(file.absolutePath, Imgcodecs.IMREAD_GRAYSCALE)
                    if (full.empty()) throw IllegalStateException("no picture")
                    // a phone's photograph is far larger than a code needs, and the detector slower for it
                    val long = maxOf(full.cols(), full.rows())
                    val gray = if (long > QR_LONG_SIDE) Mat().also {
                        val k = QR_LONG_SIDE.toDouble() / long
                        Imgproc.resize(full, it, Size(full.cols() * k, full.rows() * k), 0.0, 0.0, Imgproc.INTER_AREA)
                    } else full
                    HostAddress.fromQr(QRCodeDetector().detectAndDecode(gray))
                }
                // the picture has served, whether or not it held a code
                file.delete()
                view?.post {
                    if (!isAdded) return@post
                    val found = result.getOrNull()
                    when {
                        result.isFailure -> Toast.makeText(
                            ctx, getString(R.string.host_qr_failed, result.exceptionOrNull()?.message ?: "?"), Toast.LENGTH_LONG,
                        ).show()
                        found == null -> Toast.makeText(ctx, R.string.host_qr_none, Toast.LENGTH_LONG).show()
                        else -> {
                            val (host, token) = found
                            // asked first, with the address in sight: a code is easy to put in front of a camera
                            MaterialAlertDialogBuilder(requireContext())
                                .setTitle(R.string.host_qr_title)
                                .setMessage(getString(R.string.host_qr_confirm, host, getString(if (token.isEmpty()) R.string.host_qr_no_token else R.string.host_qr_with_token)))
                                .setNegativeButton(android.R.string.cancel, null)
                                .setPositiveButton(android.R.string.ok) { _, _ ->
                                    // the same rule as for a token typed in
                                    if (!token.all { it.code in 0x21..0x7E }) {
                                        Toast.makeText(ctx, R.string.host_bad_token, Toast.LENGTH_LONG).show()
                                        return@setPositiveButton
                                    }
                                    val address = findPreference<EditTextPreference>("host_address")
                                    val was = HostAddress.baseUrl(address?.text.orEmpty())
                                    address?.text = host
                                    // a token is one host's: it is never carried over to another
                                    if (token.isNotEmpty() || was != host) findPreference<EditTextPreference>("host_token")?.text = token
                                    Uploads.kick(ctx, now = true)
                                }
                                .show()
                        }
                    }
                }
            }.start()
        }

        private companion object {
            const val QR_LONG_SIDE = 1600
        }
    }

    class AboutScreen : Screen(R.xml.prefs_about) {
        override fun onScreenCreated() {
            val (name, code) = appVersion(requireContext())
            findPreference<Preference>("about_version")?.summary = rows.value(getString(R.string.pref_version_value, name, code))
            findPreference<Preference>("about_maker")?.summary = rows.value(getString(R.string.pref_maker_value))
        }
    }

    /**
     * A bundled font's licence (`assets/licenses/`, the `asset` extra), in
     * full: the OFL asks for it to ship with the fonts and be viewable. The
     * file is a few kB, read as the screen opens.
     */
    class LicenceScreen : Fragment(R.layout.fragment_licence) {
        override fun onViewCreated(view: View, savedInstanceState: Bundle?) {
            super.onViewCreated(view, savedInstanceState)
            val asset = requireArguments().getString(ARG_ASSET) ?: return
            val text = view.context.assets.open(asset).bufferedReader().use { it.readText() }
            view.findViewById<TextView>(R.id.licence_text).text = reflow(text)
            padForNavigationBar(view.findViewById(R.id.licence_scroll))
        }

        override fun onResume() {
            super.onResume()
            showTitle()
        }
    }

    companion object {
        /** A sub-screen's title: the title of the row that opened it. */
        const val ARG_TITLE = "title"

        /** [LicenceScreen]'s file under assets/ (an `<extra>` in prefs_about.xml). */
        const val ARG_ASSET = "asset"
    }
}

private fun PreferenceGroup.descendants(): Sequence<Preference> = sequence {
    for (i in 0 until preferenceCount) {
        val p = getPreference(i)
        yield(p)
        if (p is PreferenceGroup) yieldAll(p.descendants())
    }
}

/** The action bar names the screen in front: the row that opened it, or Settings for the main one. */
private fun Fragment.showTitle() {
    requireActivity().title = arguments?.getCharSequence(SettingsActivity.ARG_TITLE) ?: getString(R.string.settings)
}

/** The installed version name and code; the build does not generate BuildConfig. */
internal fun appVersion(ctx: Context): Pair<String, Long> {
    val pm = ctx.packageManager
    val info = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
        pm.getPackageInfo(ctx.packageName, PackageManager.PackageInfoFlags.of(0))
    } else {
        @Suppress("DEPRECATION")
        pm.getPackageInfo(ctx.packageName, 0)
    }
    return info.versionName.orEmpty() to info.longVersionCode
}
