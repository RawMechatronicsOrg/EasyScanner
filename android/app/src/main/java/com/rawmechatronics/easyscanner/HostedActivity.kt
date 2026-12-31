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
import android.os.PowerManager
import android.util.TypedValue
import android.view.Gravity
import android.view.OrientationEventListener
import android.view.View
import android.view.ViewGroup
import android.view.WindowManager
import android.widget.FrameLayout
import androidx.activity.OnBackPressedCallback
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.content.edit
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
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
 * lines are shown ([StreamScreen]). One button lays what the PC has of a room over
 * the camera's picture, as large as the screen ([RoomView], `docs/HOSTED.md`, "The room over the picture").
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
    /** The room over the picture while it is on, of this camera. */
    private var over: Pair<RoomView, HostedCamera2>? = null
    private val back = object : OnBackPressedCallback(false) {
        override fun handleOnBackPressed() = closeLayer()
    }
    /** How the phone is held, in quarter turns: the words over the picture stand upright. */
    private val held by lazy {
        object : OrientationEventListener(this) {
            override fun onOrientationChanged(degrees: Int) {
                if (degrees == ORIENTATION_UNKNOWN) return
                // a quarter is left only well after its middle, so that the words do not flutter
                val now = b.layerWords.rotation.toInt()
                val to = -((degrees + 45) / 90 % 4) * 90
                val off = Math.floorMod(degrees + now + 180, 360) - 180
                if (Math.abs(off) > 60) turnWords(to.toFloat())
            }
        }
    }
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
        // as Android 15 has it anyway: the window goes on under the bars, for the room's picture takes all of the screen, and the page keeps beside them by itself
        WindowCompat.setDecorFitsSystemWindows(window, false)
        padBelowBars(b.nodePage)
        onBackPressedDispatcher.addCallback(this, back)
        b.nodeLayer.setOnClickListener { remoteLayer(look().word)?.let { why -> b.nodeMessage.text = why } }
        b.layerClose.setOnClickListener { closeLayer() }
        b.layerLook.setOnClickListener { remoteLayer(RoomLook.entries[(look().ordinal + 1) % RoomLook.entries.size].word) }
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
        closeLayer()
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

    // ── the room over the picture ───────────────────────────────────────────

    /** The look that was chosen last; the engine's picture at first. */
    private fun look(): RoomLook = RoomLook.of(PreferenceManager.getDefaultSharedPreferences(this).getString(PREF_LOOK, null)) ?: RoomLook.MODEL

    private fun warmth() = getSystemService(PowerManager::class.java)?.currentThermalStatus ?: 0

    /** The thermal state at which the drawing stops, for the scan comes first. */
    private fun hot() = warmth() >= PowerManager.THERMAL_STATUS_SEVERE

    /**
     * The room over the picture with the look [word] ([RoomLook.word]), or `off`, as the screen's buttons do it. Null, or why not.
     */
    fun remoteLayer(word: String): String? {
        if (word == LAYER_OFF) {
            closeLayer()
            return null
        }
        val look = RoomLook.of(word) ?: return "no look $word: ${RoomLook.entries.joinToString(", ") { it.word }} or $LAYER_OFF"
        val service = HostedService.instance
        val camera = service?.camera
        val screen = service?.streamScreen?.takeIf { it.open }
        if (camera == null || screen == null) return getString(R.string.layer_no_stream)
        if (hot()) return getString(R.string.layer_hot)
        PreferenceManager.getDefaultSharedPreferences(this).edit { putString(PREF_LOOK, look.word) }
        if (over == null) openLayer(camera, screen.layer, look) else screen.layer.change(look)
        b.layerLook.setText(
            when (look) {
                RoomLook.MODEL -> R.string.layer_model
                RoomLook.MISSING -> R.string.layer_missing
                RoomLook.TINT -> R.string.layer_tint
            },
        )
        return null
    }

    private fun openLayer(camera: HostedCamera2, layer: RoomLayer, look: RoomLook) {
        b.nodeMessage.text = ""
        val turn = camera.capabilities().optInt("sensor_orientation", 0)
        layer.show(look, turn) { camera.sensorsAheadNs }
        val pictures = RoomPictures()
        val v = RoomView(this, layer, pictures, turn, camera.pictureClock)
        v.contentDescription = getString(R.string.layer_picture)
        v.onFailed = { why -> main.post { closeLayer(getString(R.string.layer_failed, why)) } }
        b.layerView.addView(v, ViewGroup.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT))
        b.layerWords.visibility = View.GONE
        b.layerPage.visibility = View.VISIBLE
        // a surface below another is drawn all the same
        b.nodeCloud.visibility = View.GONE
        b.nodeOverlay.visibility = View.GONE
        camera.pictures = pictures
        over = v to camera
        plainSinceNs = System.nanoTime()
        wordsAsked = 0
        wordsShown = 0
        turnWords(0f)
        back.isEnabled = true
        held.enable()
        supportActionBar?.hide()
        WindowCompat.getInsetsController(window, b.root).apply {
            systemBarsBehavior = WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
            hide(WindowInsetsCompat.Type.systemBars())
        }
        // beside the camera's cut-out too: the picture goes to the screen's edge
        window.attributes = window.attributes.apply { layoutInDisplayCutoutMode = WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES }
    }

    /** The words stand over the picture while the phone does, and in its middle when it lies on its side: there they have the room. */
    private fun turnWords(degrees: Float) {
        b.layerWords.rotation = degrees
        b.layerWords.layoutParams = (b.layerWords.layoutParams as FrameLayout.LayoutParams).apply {
            gravity = if (degrees % 180 == 0f) Gravity.TOP or Gravity.CENTER_HORIZONTAL else Gravity.CENTER
        }
    }

    /** The page below again; [why]: said there, when nobody asked for it. */
    private fun closeLayer(why: String? = null) {
        val (view, camera) = over ?: return
        over = null
        why?.let { b.nodeMessage.text = it }
        camera.pictures = null
        // no picture of it is drawn any more: only then it is said to be gone
        view.end()
        HostedService.instance?.streamScreen?.layer?.hide()
        b.layerView.removeView(view)
        b.layerPage.visibility = View.GONE
        back.isEnabled = false
        held.disable()
        supportActionBar?.show()
        window.attributes = window.attributes.apply { layoutInDisplayCutoutMode = WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_DEFAULT }
        WindowCompat.getInsetsController(window, b.root).show(WindowInsetsCompat.Type.systemBars())
        lastPreview = -1L
    }

    /** Ten times a second while the room is over the picture: whether it can stay, and what there is to be said. */
    private fun renderLayer(service: HostedService, screen: StreamScreen?) {
        if (screen?.open != true || service.camera !== over?.second) {
            closeLayer()
            return
        }
        if (hot()) {
            closeLayer(getString(R.string.layer_hot))
            return
        }
        val now = System.nanoTime()
        // the engine's film goes before the drawing does, and comes back only once the phone is cool again
        val note = screen.layer.note
        val warmth = warmth()
        if (warmth >= PowerManager.THERMAL_STATUS_MODERATE) note.hot = true else if (warmth == PowerManager.THERMAL_STATUS_NONE) note.hot = false
        val room = screen.layer.state == RoomAhead.State.ROOM
        if (!room || screen.layer.look != RoomLook.MODEL || now - note.seenNs < WORDS_COME_NS) plainSinceNs = now
        val words = if (!screen.connected) R.string.layer_no_stream else if (now - screen.layer.drawnNs > STANDS_NS) R.string.layer_stands else when (screen.layer.state) {
            // no model, though it was chosen: why, for as long as it takes to read it
            RoomAhead.State.ROOM -> if (now - plainSinceNs !in PLAIN_COMES_NS..PLAIN_GOES_NS) 0 else if (note.hot) R.string.layer_warm else if (note.broken) R.string.layer_no_film else R.string.layer_no_model
            RoomAhead.State.WAITING -> R.string.layer_waiting
            RoomAhead.State.LOST -> R.string.layer_lost
            RoomAhead.State.APART -> R.string.layer_apart
            RoomAhead.State.OLD -> R.string.layer_old
        }
        // a frame or two without a pose is nothing to speak of; and what is said stays long enough to be read
        if (words != wordsAsked) {
            wordsAsked = words
            wordsSinceNs = now
        }
        if (words != wordsShown && now - wordsSinceNs > if (words == 0) WORDS_GO_NS else WORDS_COME_NS) {
            wordsShown = words
            if (words != 0) b.layerWords.setText(words)
            b.layerWords.visibility = if (words != 0) View.VISIBLE else View.GONE
        }
    }

    private var wordsAsked = 0
    private var wordsShown = 0
    private var wordsSinceNs = 0L
    /** Since when what is missing is shown in the place of the model that was asked for. */
    private var plainSinceNs = 0L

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
        // while a PC streams, the room on the page is the picture's and the map's: what is only for setting it up makes way
        val streaming = service?.streamScreen?.open == true
        b.nodeCamera.visibility = if (streaming) View.GONE else View.VISIBLE
        b.nodeNumber.setTextSize(TypedValue.COMPLEX_UNIT_DIP, if (streaming) NUMBER_STREAMING_DP else NUMBER_DP)
        // the camera the PC gets: chosen while the mode is off, said while it is on
        val lens = camera?.state()?.cameraId?.let { id -> lenses.firstOrNull { it.id == id } } ?: chosen()
        b.nodeCamera.text = getString(R.string.node_camera, lens?.let { label(it) } ?: getString(R.string.no_camera))
        b.nodeCamera.isEnabled = !on && lenses.size > 1
        b.nodeLock.isEnabled = camera != null && !working
        b.nodeUnlock.isEnabled = camera != null && !working
        if (service?.camera == null) {
            closeLayer()
            b.nodeLayer.visibility = View.GONE
        }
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
        val screen = service.streamScreen
        // only where there is a room: over a scan on the table there is nothing to lay
        b.nodeLayer.visibility = if (screen?.open == true && screen.hostStatus?.optBoolean("room") == true) View.VISIBLE else View.GONE
        if (over != null) {
            // everything else is under the picture: nothing of it is drawn, and the preview is not asked for
            renderLayer(service, screen)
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
            if (address != null && !streaming) getString(R.string.node_hint) else null,
        ).joinToString("\n")

        // the preview the PC sees, turned upright for the phone held in the hand
        val turn = turnOf?.takeIf { it.first === camera }?.second
            ?: camera.capabilities().optInt("sensor_orientation", 0).also { turnOf = camera to it }
        renderStream(screen, turn)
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
        /** The phone's number: as large as the screen's width takes two digits, and as large as leaves room for the map. */
        const val NUMBER_DP = 200f
        const val NUMBER_STREAMING_DP = 96f
        const val PREF_LOOK = "node_layer_look"
        const val LAYER_OFF = "off"
        /** No picture of the camera for so long: what is on the screen is an old one. */
        const val STANDS_NS = 1_500_000_000L
        const val WORDS_COME_NS = 300_000_000L
        const val WORDS_GO_NS = 700_000_000L
        const val PLAIN_COMES_NS = 4_000_000_000L
        const val PLAIN_GOES_NS = 11_000_000_000L
    }
}
