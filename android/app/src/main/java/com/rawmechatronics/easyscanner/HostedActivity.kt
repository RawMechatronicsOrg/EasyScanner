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
import android.view.View
import android.view.WindowManager
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.content.edit
import androidx.preference.PreferenceManager
import com.rawmechatronics.easyscanner.databinding.ActivityHostedBinding
import org.json.JSONObject

/**
 * The switch and the status of the hosted mode ([HostedService]), where
 * a PC controls the phone: the address to enter on the PC, what the camera is
 * doing, the preview as the PC sees it, Lock and Unlock (a scan needs a locked
 * camera), which of the phone's cameras the PC gets, and Stop. The mode is
 * switched here and nowhere else; while it is on, the scan screen sends the
 * user back here. While a PC streams from the phone (`docs/STREAM.md`,
 * "Hosted"), its engine's results are drawn over the preview as the scan
 * screen draws its own, its live cloud turns beside them, and its status
 * lines are shown ([StreamScreen]).
 */
class HostedActivity : AppCompatActivity() {
    private lateinit var b: ActivityHostedBinding
    private val main = Handler(Looper.getMainLooper())
    private var lastPreview = -1L
    /** Decodes and turns the preview off the main thread, one frame at a time. */
    private val previewThread = java.util.concurrent.Executors.newSingleThreadExecutor { r -> Thread(r, "node-preview").apply { isDaemon = true } }
    /** A preview frame is being decoded: a newer one waits for the next tick (main thread). */
    private var decoding = false
    private var working = false
    /** The phone's back cameras, read when the screen comes up. */
    private var lenses: List<HostedLens> = emptyList()
    /** The stream screen the overlay is bound to: the running node's. */
    private var bound: StreamScreen? = null
    /** The cloud shown: its count in the stream, and the stream's first frames it. */
    private var shownClouds = 0L
    /** The camera's turn to upright, read once per camera: the screen renders ten times a second while a stream is open. */
    private var turnOf: Pair<HostedCamera2, Int>? = null

    private val askCamera = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) askNotifications() else b.nodeMessage.text = getString(R.string.need_camera)
    }

    // without it the service still runs and Android lists it among the active apps; with it the notification shows
    private val askNotify = registerForActivityResult(ActivityResultContracts.RequestPermission()) { start() }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        b = ActivityHostedBinding.inflate(layoutInflater)
        setContentView(b.root)
        supportActionBar?.setDisplayHomeAsUpEnabled(true)
        padBelowBars(b.root)
        b.nodeToggle.setOnClickListener {
            if (HostedService.active) {
                HostedService.stop(this)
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
        // the cloud in the overlay's colours of the confirmation levels
        b.nodeCloud.colouring = CloudView.Colouring.OWN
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
        HostedService.start(this)
    }

    /** Which lens, in words; the id the PC shows; the still's size; whether there is a focus to lock. */
    private fun label(l: HostedLens): String {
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
            if (l.manualSensor) null else getString(if (l.byTrial) R.string.node_lens_by_trial else R.string.node_lens_no_manual),
        ).joinToString(" · ")
    }

    private fun chosen(): HostedLens? =
        HostedLens.choose(PreferenceManager.getDefaultSharedPreferences(this).getString(HostedCameras.PREF, null), lenses)

    /** The camera is chosen while the mode is off: the PC is told of one camera for as long as it is on. */
    private fun chooseCamera() {
        if (HostedService.active || lenses.isEmpty()) return
        val at = lenses.indexOf(chosen())
        AlertDialog.Builder(this)
            .setTitle(R.string.node_choose_camera)
            .setSingleChoiceItems(lenses.map { label(it) }.toTypedArray(), at) { dialog, which ->
                PreferenceManager.getDefaultSharedPreferences(this).edit { putString(HostedCameras.PREF, lenses[which].id) }
                dialog.dismiss()
                render()
            }
            .setNegativeButton(android.R.string.cancel, null)
            .show()
    }

    /** Lock or unlock from the phone, off the main thread: the camera takes seconds to meter and settle. */
    private fun control(what: String, op: (HostedCamera2) -> Unit) {
        val camera = HostedService.instance?.camera
        if (camera == null || working) return
        working = true
        b.nodeMessage.text = what
        Thread({
            val failed = try {
                op(camera)
                null
            } catch (e: HostedCameraException) {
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
            HostedCameras.lenses(getSystemService(CameraManager::class.java))
        } catch (e: Exception) {
            emptyList()
        }
        main.post(tick)
    }

    override fun onStop() {
        super.onStop()
        main.removeCallbacks(tick)
        bind(null)
    }

    override fun onResume() {
        super.onResume()
        b.nodeCloud.onResume()
    }

    override fun onPause() {
        super.onPause()
        b.nodeCloud.onPause()
    }

    override fun onDestroy() {
        previewThread.shutdownNow()
        super.onDestroy()
    }

    override fun onSupportNavigateUp(): Boolean {
        finish()
        return true
    }

    private val tick = object : Runnable {
        override fun run() {
            render()
            // the preview under a stream's results is refreshed as often as the camera makes it (10 a second)
            main.postDelayed(this, if (bound?.open == true) STREAM_TICK_MS else TICK_MS)
        }
    }

    /** The overlay draws [screen]'s results, and times them for the phone's STATUS; null: none. */
    private fun bind(screen: StreamScreen?) {
        if (screen === bound) return
        bound?.onResult = null
        bound = screen
        b.nodeOverlay.source = screen?.results
        b.nodeOverlay.onDrawn = screen?.let { s -> { r: FrameResult -> s.drawn(r) } }
        screen?.onResult = { b.nodeOverlay.postInvalidateOnAnimation() }
        shownClouds = 0
    }

    /** The stream's results over the preview, its cloud and its lines; all gone without a stream. */
    private fun renderStream(screen: StreamScreen?, turn: Int) {
        bind(screen)
        val lines = screen?.lines()
        b.nodeStreamRow.visibility = if (lines != null) View.VISIBLE else View.GONE
        b.nodeStream.text = lines.orEmpty()
        val drawing = screen != null && screen.open && screen.resultCount > 0
        b.nodeOverlay.frameRotation = turn
        b.nodeOverlay.visibility = if (drawing) View.VISIBLE else View.GONE
        val cloud = screen?.cloud?.takeIf { screen.open }
        b.nodeCloud.visibility = if (cloud != null) View.VISIBLE else View.GONE
        if (cloud == null) {
            shownClouds = 0
            return
        }
        val n = screen.cloudCount
        if (n != shownClouds) {
            val colours = intArrayOf(R.color.cloud_level_0, R.color.cloud_level_1, R.color.cloud_level_2, R.color.cloud_level_3)
                .map { ContextCompat.getColor(this, it) }.toIntArray()
            val ply = StreamResults.cloud(cloud, colours)
            // a cloud that grows stays framed until somebody turns it; then the next ones keep the view as it is
            b.nodeCloud.show(ply, ply.rgb, reframe = shownClouds == 0L || !b.nodeCloud.turned)
            shownClouds = n
        }
    }

    private fun render() {
        val service = HostedService.instance
        val on = service != null
        b.nodeToggle.setText(if (on) R.string.node_stop else R.string.node_start)
        // several phones serve at once: which one this is, to be read from across the room, in place of the introduction
        val number = AppSettings.phoneNumber(this)
        b.nodeNumber.text = number?.toString().orEmpty()
        b.nodeNumber.visibility = if (number != null) View.VISIBLE else View.GONE
        b.nodeIntro.visibility = if (on && number != null) View.GONE else View.VISIBLE
        // the screen stays on while the phone is the camera: it sits on the arm, out of reach
        if (on) window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON) else window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        val camera = service?.camera
        // the camera the PC gets: chosen while the mode is off, said while it is on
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
            renderStream(null, 0)
            return
        }
        val address = service.address
        b.nodeAddress.text = if (address != null) "http://$address:${service.port}" else (service.problem ?: getString(R.string.node_starting))
        if (camera == null) {
            b.nodeState.text = service.problem.orEmpty()
            renderStream(null, 0)
            return
        }
        val c = camera.state()
        val p = c.profile
        b.nodeState.text = listOfNotNull(
            getString(R.string.node_camera_state, c.state, c.mode, getString(if (c.settled) R.string.node_settled else R.string.node_unsettled)),
            c.lastError,
            p?.let {
                val torch = getString(if (it.torch) R.string.torch_on else R.string.torch_off)
                if (it.focusFixed) getString(R.string.node_profile_fixed, it.exposureNs / 1e6, it.iso, torch)
                else getString(R.string.node_profile, it.exposureNs / 1e6, it.iso, it.focusDiopters, torch)
            },
            c.settleIssues.takeIf { it.isNotEmpty() }?.joinToString(", "),
            if (address != null) getString(R.string.node_hint) else null,
        ).joinToString("\n")

        // the preview the PC sees, turned upright for the phone held in the hand
        val turn = turnOf?.takeIf { it.first === camera }?.second
            ?: camera.capabilities().optInt("sensor_orientation", 0).also { turnOf = camera to it }
        renderStream(service.streamScreen, turn)
        val frame = camera.preview()
        if (frame != null && frame.first != lastPreview && !decoding) {
            val (id, jpeg) = frame
            lastPreview = id
            decoding = true
            // a full-size JPEG decoded and turned on the main thread would hold up the stream's overlay ten times a second
            previewThread.execute {
                var bmp: android.graphics.Bitmap? = null
                try {
                    bmp = BitmapFactory.decodeByteArray(jpeg, 0, jpeg.size)?.let {
                        if (turn == 0) it
                        else android.graphics.Bitmap.createBitmap(it, 0, 0, it.width, it.height, Matrix().apply { postRotate(turn.toFloat()) }, true)
                    }
                } finally {
                    main.post {
                        decoding = false
                        // the mode stopped meanwhile, or a newer frame is shown: this one is not
                        if (bmp != null && lastPreview == id && !isDestroyed) b.nodePreview.setImageBitmap(bmp)
                    }
                }
            }
        }
    }

    private companion object {
        const val TICK_MS = 500L
        const val STREAM_TICK_MS = 100L
    }
}
