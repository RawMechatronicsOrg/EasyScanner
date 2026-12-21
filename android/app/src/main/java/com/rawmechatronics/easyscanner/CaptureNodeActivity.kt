package com.rawmechatronics.easyscanner

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.hardware.camera2.CameraManager
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.view.WindowManager
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.content.edit
import androidx.preference.PreferenceManager
import com.rawmechatronics.easyscanner.databinding.ActivityCaptureNodeBinding
import org.json.JSONObject

/**
 * The switch and the status of "camera for the server" ([CaptureNodeService]):
 * the address to enter in the Orbiter server, what the camera is doing, the
 * preview as the server sees it, Lock and Unlock (the server refuses to scan
 * on a phone that is not locked), which of the phone's cameras the server
 * gets, and Stop. The mode is switched here and
 * nowhere else; while it is on, the scan screen and the rig screen send the
 * user back here.
 */
class CaptureNodeActivity : AppCompatActivity() {
    private lateinit var b: ActivityCaptureNodeBinding
    private val main = Handler(Looper.getMainLooper())
    private var lastPreview = -1L
    private var working = false
    /** The phone's back cameras, read when the screen comes up. */
    private var lenses: List<NodeLens> = emptyList()

    private val askCamera = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) askNotifications() else b.nodeMessage.text = getString(R.string.need_camera)
    }

    // without it the service still runs and Android lists it among the active apps; with it the notification shows
    private val askNotify = registerForActivityResult(ActivityResultContracts.RequestPermission()) { start() }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        b = ActivityCaptureNodeBinding.inflate(layoutInflater)
        setContentView(b.root)
        supportActionBar?.setDisplayHomeAsUpEnabled(true)
        padBelowBars(b.root)
        b.nodeToggle.setOnClickListener {
            if (CaptureNodeService.active) {
                CaptureNodeService.stop(this)
                b.nodeMessage.text = ""
            } else if (OpenSessions.anyOpen()) {
                // one master at a time: a scan of the app's own is still open
                b.nodeMessage.text = getString(R.string.node_scan_open)
            } else if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
                askCamera.launch(Manifest.permission.CAMERA)
            } else {
                askNotifications()
            }
        }
        b.nodeCamera.setOnClickListener { chooseCamera() }
        b.nodeLock.setOnClickListener { control(getString(R.string.node_locking)) { it.lock(JSONObject()) } }
        b.nodeUnlock.setOnClickListener { control(getString(R.string.node_unlocking)) { it.unlock() } }
    }

    private fun askNotifications() {
        if (Build.VERSION.SDK_INT >= 33 &&
            ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
        ) {
            askNotify.launch(Manifest.permission.POST_NOTIFICATIONS)
        } else {
            start()
        }
    }

    private fun start() {
        b.nodeMessage.text = ""
        CaptureNodeService.start(this)
    }

    /** Which lens, in words; the id the server shows; the still's size; whether there is a focus to lock. */
    private fun label(l: NodeLens): String {
        val name = when (l.kind) {
            "main" -> getString(R.string.node_lens_main)
            "ultra_wide" -> getString(R.string.node_lens_ultra_wide)
            "tele" -> getString(R.string.node_lens_tele)
            else -> getString(R.string.node_lens_unknown)
        }
        return listOfNotNull(
            getString(R.string.node_lens_id, name, l.id),
            l.stillSize?.let { "${it.first}×${it.second}" },
            getString(if (l.focusFixed) R.string.node_focus_fixed else R.string.node_focus_auto),
            if (l.manualSensor) null else getString(R.string.node_lens_no_manual),
        ).joinToString(" · ")
    }

    private fun chosen(): NodeLens? =
        NodeLens.choose(PreferenceManager.getDefaultSharedPreferences(this).getString(NodeCameras.PREF, null), lenses)

    /** The camera is chosen while the mode is off: the server is told of one camera for as long as it is on. */
    private fun chooseCamera() {
        if (CaptureNodeService.active || lenses.isEmpty()) return
        val at = lenses.indexOf(chosen())
        AlertDialog.Builder(this)
            .setTitle(R.string.node_choose_camera)
            .setSingleChoiceItems(lenses.map { label(it) }.toTypedArray(), at) { dialog, which ->
                PreferenceManager.getDefaultSharedPreferences(this).edit { putString(NodeCameras.PREF, lenses[which].id) }
                dialog.dismiss()
                render()
            }
            .setNegativeButton(android.R.string.cancel, null)
            .show()
    }

    /** Lock or unlock from the phone, off the main thread: the camera takes seconds to meter and settle. */
    private fun control(what: String, op: (Camera2Node) -> Unit) {
        val camera = CaptureNodeService.instance?.camera
        if (camera == null || working) return
        working = true
        b.nodeMessage.text = what
        Thread({
            val failed = try {
                op(camera)
                null
            } catch (e: NodeCameraException) {
                e.message
            }
            main.post {
                working = false
                b.nodeMessage.text = failed ?: ""
            }
        }, "node-control").start()
    }

    override fun onStart() {
        super.onStart()
        lenses = try {
            NodeCameras.lenses(getSystemService(CameraManager::class.java))
        } catch (e: Exception) {
            emptyList()
        }
        main.post(tick)
    }

    override fun onStop() {
        super.onStop()
        main.removeCallbacks(tick)
    }

    override fun onSupportNavigateUp(): Boolean {
        finish()
        return true
    }

    private val tick = object : Runnable {
        override fun run() {
            render()
            main.postDelayed(this, 500)
        }
    }

    private fun render() {
        val service = CaptureNodeService.instance
        val on = service != null
        b.nodeToggle.setText(if (on) R.string.node_stop else R.string.node_start)
        // the screen stays on while the phone is the camera: it sits on the arm, out of reach
        if (on) window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON) else window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        val camera = service?.camera
        // the camera the server gets: chosen while the mode is off, said while it is on
        val lens = camera?.state()?.cameraId?.let { id -> lenses.firstOrNull { it.id == id } } ?: chosen()
        b.nodeCamera.text = getString(R.string.node_camera, lens?.let { label(it) } ?: getString(R.string.no_camera))
        b.nodeCamera.isEnabled = !on && lenses.size > 1
        b.nodeLock.isEnabled = camera != null && !working
        b.nodeUnlock.isEnabled = camera != null && !working
        if (service == null) {
            b.nodeAddress.text = getString(R.string.node_off)
            b.nodeState.text = ""
            b.nodePreview.setImageDrawable(null)
            lastPreview = -1L
            return
        }
        val address = service.address
        b.nodeAddress.text = if (address != null) "http://$address:${service.port}" else (service.problem ?: getString(R.string.node_starting))
        if (camera == null) {
            b.nodeState.text = service.problem.orEmpty()
            return
        }
        val c = camera.state()
        val p = c.profile
        b.nodeState.text = listOfNotNull(
            getString(R.string.node_camera_state, c.state, c.mode, getString(if (c.settled) R.string.node_settled else R.string.node_unsettled)),
            c.lastError,
            p?.let {
                val torch = getString(if (it.torch) R.string.rig_on else R.string.rig_off)
                if (it.focusFixed) getString(R.string.node_profile_fixed, it.exposureNs / 1e6, it.iso, torch)
                else getString(R.string.node_profile, it.exposureNs / 1e6, it.iso, it.focusDiopters, torch)
            },
            c.settleIssues.takeIf { it.isNotEmpty() }?.joinToString(", "),
            if (address != null) getString(R.string.node_hint) else null,
        ).joinToString("\n")

        // the preview the server sees, turned upright for the phone held in the hand
        val frame = camera.preview()
        if (frame != null && frame.first != lastPreview) {
            lastPreview = frame.first
            val bmp = BitmapFactory.decodeByteArray(frame.second, 0, frame.second.size)
            if (bmp != null) {
                val turn = camera.capabilities().optInt("sensor_orientation", 0)
                b.nodePreview.setImageBitmap(
                    if (turn == 0) bmp
                    else android.graphics.Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, Matrix().apply { postRotate(turn.toFloat()) }, true)
                )
            }
        }
    }
}
