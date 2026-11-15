package com.rawmechatronics.easyscanner

import android.Manifest
import android.content.pm.PackageManager
import android.hardware.camera2.CameraManager
import android.os.Bundle
import android.text.InputType
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import androidx.preference.EditTextPreference
import androidx.preference.ListPreference
import androidx.preference.Preference
import androidx.preference.PreferenceFragmentCompat
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgcodecs.Imgcodecs
import org.opencv.imgproc.Imgproc
import org.opencv.objdetect.QRCodeDetector
import java.io.File

class SettingsActivity : AppCompatActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        padBelowBars(findViewById(android.R.id.content))
        if (savedInstanceState == null) {
            supportFragmentManager.beginTransaction().replace(android.R.id.content, Fragment()).commit()
        }
    }

    class Fragment : PreferenceFragmentCompat() {
        /** Where the camera app writes the picture of the host's QR code. */
        private val qrFile by lazy { File(requireContext().cacheDir, "qr/host.jpg") }

        private val takeQr = registerForActivityResult(ActivityResultContracts.TakePicture()) { taken -> if (taken) readQr() }

        // the manifest declares CAMERA, so the system asks for it before another app may take a picture for this one
        private val askCamera = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted -> if (granted) startQr() }

        override fun onCreatePreferences(savedInstanceState: Bundle?, rootKey: String?) {
            setPreferencesFromResource(R.xml.preferences, rootKey)
            val mgr = requireContext().getSystemService(CameraManager::class.java)
            val fps = AppSettings.load(requireContext()).targetFps
            val cams = CameraInfo.backCameraIds(mgr).map { CameraInfo.query(mgr, it, fps, 0) }
            findPreference<ListPreference>("camera_id")?.apply {
                entries = cams.map { it.label }.toTypedArray()
                entryValues = cams.map { it.id }.toTypedArray()
                if (value == null && cams.isNotEmpty()) value = cams.first().id
            }

            // ── the host scans are uploaded to ──
            findPreference<EditTextPreference>("host_address")?.setOnPreferenceChangeListener { _, value ->
                val text = value.toString().trim()
                val ok = text.isEmpty() || HostAddress.baseUrl(text) != null
                if (ok) uploadsChanged() else Toast.makeText(requireContext(), getString(R.string.host_bad_address, text), Toast.LENGTH_LONG).show()
                ok
            }
            findPreference<EditTextPreference>("host_token")?.apply {
                setOnBindEditTextListener { it.inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD }
                // whether there is one, not what it is
                summaryProvider = Preference.SummaryProvider<EditTextPreference> {
                    getString(if (it.text.isNullOrBlank()) R.string.host_token_none else R.string.host_token_set)
                }
                setOnPreferenceChangeListener { _, value ->
                    // what a header can carry; anything else could never be sent
                    val ok = value.toString().trim().all { it.code in 0x21..0x7E }
                    if (ok) uploadsChanged() else Toast.makeText(requireContext(), R.string.host_bad_token, Toast.LENGTH_LONG).show()
                    ok
                }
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
                            androidx.appcompat.app.AlertDialog.Builder(requireContext())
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
}
