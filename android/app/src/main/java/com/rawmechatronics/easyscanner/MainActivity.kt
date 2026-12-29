package com.rawmechatronics.easyscanner

import android.Manifest
import android.content.ContentValues
import android.content.Intent
import android.content.pm.ApplicationInfo
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.graphics.SurfaceTexture
import android.hardware.display.DisplayManager
import android.hardware.camera2.CameraManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.os.Handler
import android.os.Looper
import android.provider.MediaStore
import android.util.Log
import android.view.Surface
import android.view.TextureView
import android.view.View
import android.view.WindowManager
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import androidx.core.widget.TextViewCompat
import androidx.lifecycle.Lifecycle
import androidx.preference.PreferenceManager
import com.rawmechatronics.easyscanner.FrameResult.Calib
import com.rawmechatronics.easyscanner.FrameResult.Ev
import com.rawmechatronics.easyscanner.FrameResult.H
import com.rawmechatronics.easyscanner.FrameResult.Photo
import com.rawmechatronics.easyscanner.databinding.ActivityMainBinding
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.roundToInt

/**
 * The scanner screen, landscape: the live picture with the pose overlay and
 * status chips on the left, the control panel on the right — the guided steps
 * (board → focus → camera → laser plane → scan → saved), or in expert mode the
 * desktop prototype's four modes: viewfinder, camera (intrinsics)
 * calibration, laser-plane calibration and scanning. The panel's look lives
 * in [ControlPanel] and [StepStrip], the read-outs in [Hud], the picture's
 * geometry in [PreviewGeometry]; this class holds the state and the actions.
 *
 * The engine runs on this phone ([FrameProcessor]), or with Settings →
 * Advanced → Engine on a PC ([PhoneLed], `docs/STREAM.md` "Phone-led"):
 * the screen then streams the camera and the sensors to the PC and drives
 * its engine through the same calls, the PC's results drawn and acted on
 * as the phone's own; a chip says how the PC is reached.
 */
class MainActivity : AppCompatActivity(), FrameProcessor.Listener, RemoteScreen {

    private enum class Mode { VIEW, CAMERA, LASER, SCAN }

    private lateinit var b: ActivityMainBinding
    private lateinit var mgr: CameraManager
    /** The engine the screen drives: this phone's ([local]) or the PC's ([remote]). */
    private lateinit var processor: ScanEngine
    /** This phone's engine, when it runs here; a device capture logs into it. */
    private var local: FrameProcessor? = null
    /** The stream to the PC whose engine the screen drives; null when the engine is this phone's. */
    private var remote: PhoneLed? = null
    /** Where this screen's engine runs ([AppSettings.engineAt]): another place in the settings makes a new screen. */
    private var engineAt: Pair<String, Int>? = null
    /** The stream to the PC is over and this phone's engine was offered: once per screen. */
    private var pcGoneOffered = false
    private lateinit var camera: CameraController
    /** Gyroscope + accelerometer, running while the camera does: the process's ([SensorHead.imu]). */
    private lateinit var imu: ImuSource
    /** This screen's hold on the camera ([SensorHead.lease]), from its open to its close (main thread). */
    private var hold: CameraLease.Hold? = null
    /** A thread waits for the camera's last holder to close it; [startCamera] runs again once it has. */
    private var leaseWaiting = false
    /** Hosted mode asks for the camera: this screen closes it and gives it up. */
    private val giveUp: (CameraLease.Hold) -> Unit = { h ->
        main.post {
            if (hold === h) {
                releaseCamera()
                status(getString(R.string.node_active))
            }
        }
    }
    private val main = Handler(Looper.getMainLooper())

    @Volatile private var info: CameraInfo? = null
    @Volatile private var governor: ResolutionGovernor? = null
    private var settings: AppSettings? = null
    private var mode = Mode.VIEW
    private var messages = JSONObject()
    private val fps = FpsMeter()
    private val hudPending = AtomicBoolean(false)

    // last header values the buttons depend on (UI thread)
    private var calibActive = false
    private var planeActive = false
    private var scanOn = false

    /** The open photo session's directory (set on the UI thread, read on the still thread). */
    @Volatile private var photoDir: File? = null
    /**
     * The serial this side gave its photo session. The core echoes the serial
     * of the last session it opened, so "off" with OUR serial means the core
     * closed it, and results from before the session started are told apart.
     */
    private var photoSerial = 0
    /**
     * The open session's device capture (Settings → Keep raw data,
     * `docs/CAPTURE.md`); null without. Read on the processing thread: it
     * holds the resolution governor.
     */
    @Volatile private var capture: DeviceCapture? = null

    private val wizard = Wizard()
    private var readiness = Readiness.NONE

    /**
     * What this launch has done of the guided flow. It lives exactly as long
     * as the activity: every launch calibrates afresh before it may scan
     * (the board in view, the lens locked, the saved camera calibration
     * checked, the laser plane fitted), and every scan asks for its setup.
     */
    private class Launch {
        var boardConfirmed = false
        var focusLocked = false
        var cameraReady = false
        var planeReady = false
        var setupDone = false
    }

    private val launch = Launch()

    /**
     * Debuggable builds only: `am start -n com.rawmechatronics.easyscanner/.MainActivity
     * --ez ui_review true` opens the flow as if this launch had calibrated, so
     * the setup and scan screens can be reviewed on an emulator, which has
     * neither a board nor a laser to calibrate with.
     */
    private val uiReview by lazy {
        applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE != 0 && intent.getBooleanExtra(EXTRA_UI_REVIEW, false)
    }
    private lateinit var panel: ControlPanel
    /** The full HUD over the picture: null follows the mode (shown in expert mode), a tap sets it. */
    private var hudShown: Boolean? = null
    /** The display rotation the picture was laid out for (Surface.ROTATION_*). */
    private var displayRotation = Surface.ROTATION_90
    /** The last copy to Download, for the Saved step, and the session it is of. */
    private var copied: SessionExport.Copied? = null
    private var exporting: File? = null
    private var copyNote = ""
    /** Unsaved sessions are offered once per process. */
    private var pendingOffered = false

    private val expert get() = settings?.expertMode == true

    // on a grant the activity resumes next, and onResume opens the camera
    private val askCamera = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (!granted) status(getString(R.string.need_camera))
    }

    /** The camera was (re)opened for the current resume; reset by onPause. */
    private var cameraStarted = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        b = ActivityMainBinding.inflate(layoutInflater)
        setContentView(b.root)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        // the bars hide (hideSystemBars); what stays is the camera cut-out, kept clear of the panel
        padBelowBars(b.root)
        mgr = getSystemService(CameraManager::class.java)
        imu = SensorHead.imu(this)
        val at = AppSettings.load(this).engineAt
        engineAt = at
        if (at == null) {
            processor = FrameProcessor(filesDir.absolutePath, this, imu).also { local = it }
        } else {
            val r = PhoneLed(this, at.first, at.second, this, imu)
            remote = r
            processor = r.engine
            r.engine.onChange = { renderLink() }
            r.engine.onNewHost = { pcRestarted() }
            // the PC's results are timed to when they are drawn (STATUS result_latency_ms)
            b.overlay.onDrawn = { r.engine.drawn(it) }
        }
        camera = CameraController(
            mgr, local?.handler ?: remote!!.frames, local ?: remote!!.dropFrames,
            onError = { msg -> main.post { onError(msg) } },
            onSizeFailed = { size -> main.post { fallBackFrom(size) } },
            onStill = ::onStill,
            onStillFailed = { msg, fatal, tag -> main.post { onStillFailed(msg, fatal, tag) } },
            frameMeta = local?.frameMeta,
        )
        b.overlay.source = processor.results
        AppSettings.dropRemoved(this)
        settings = AppSettings.load(this)
        panel = ControlPanel(b) { renderPanel() }

        b.settingsButton.setOnClickListener { startActivity(Intent(this, SettingsActivity::class.java)) }
        b.libraryButton.setOnClickListener { startActivity(Intent(this, LibraryActivity::class.java)) }
        // only the expert modes are picked from the strip; the calibration's steps are a progress rule
        b.stepStrip.onSelect = { i -> if (expert) setMode(Mode.entries[i]) }
        b.setupButton.setOnClickListener { reopenSetup() }
        b.recalibrateButton.setOnClickListener { recalibrate() }
        bindSetupForm()
        if (savedInstanceState == null) {
            // a new launch focuses afresh: the lens runs on autofocus until the Focus step locks it
            prefs().edit().putBoolean("manual_focus", false).apply()
        }
        // a tap on the picture shows or hides the full read-out
        b.overlay.setOnClickListener {
            hudShown = !(hudShown ?: expert)
            renderHud()
        }
        b.root.addOnLayoutChangeListener { _, l, t, r, bottom, ol, ot, or, ob ->
            if (r - l != or - ol || bottom - t != ob - ot) b.root.post { layoutPreview() }
        }
        b.texture.surfaceTextureListener = object : TextureView.SurfaceTextureListener {
            override fun onSurfaceTextureAvailable(st: SurfaceTexture, w: Int, h: Int) = startCamera()
            override fun onSurfaceTextureSizeChanged(st: SurfaceTexture, w: Int, h: Int) = applyPreviewTransform()
            override fun onSurfaceTextureDestroyed(st: SurfaceTexture) = true
            override fun onSurfaceTextureUpdated(st: SurfaceTexture) {}
        }
        getSystemService(DisplayManager::class.java).registerDisplayListener(displayListener, main)
        applyInterface()
        setMode(Mode.VIEW)
    }

    override fun onResume() {
        super.onResume()
        hideSystemBars()
        // a PC controls the phone right now (hosted mode): the camera is not this screen's to open
        if (HostedService.active) {
            Toast.makeText(this, R.string.node_active, Toast.LENGTH_LONG).show()
            startActivity(Intent(this, HostedActivity::class.java))
            return
        }
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            askCamera.launch(Manifest.permission.CAMERA)
        } else {
            startCamera()
        }
    }

    override fun onPause() {
        // the scan session stays open and carries on after the resume (unless the
        // settings change the board or the camera); its cloud goes to disk now,
        // in case the process does not come back
        if (photoDir != null) processor.command(Cmd.CHECKPOINT)
        releaseCamera()
        super.onPause()
    }

    /** Close the camera and give it up: the lease passes on once the device is closed ([CameraController.close]). */
    private fun releaseCamera() {
        val held = hold
        hold = null
        camera.close(held?.let { h -> { h.release() } })
        imu.stop()
        remote?.pauseImu()
        cameraStarted = false
    }

    /**
     * The camera for this screen ([SensorHead.lease]); true when it holds
     * it. Else a thread waits for the last holder (hosted mode, stopping) to
     * close it, then runs [startCamera] again, so the two never have the
     * camera open at once (R7).
     */
    private fun holdCamera(): Boolean {
        if (hold != null) return true
        SensorHead.lease.tryAcquire(SCAN_SCREEN, giveUp)?.let {
            hold = it
            return true
        }
        if (leaseWaiting) return false
        leaseWaiting = true
        Thread({
            val h = SensorHead.lease.acquire(SCAN_SCREEN, giveUp)
            main.post {
                leaseWaiting = false
                h.late?.let { Log.w(TAG, it) }
                // paused, hosted mode on again, or asked for it already: not this screen's to open
                if (isDestroyed || !lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED) || HostedService.active || h.revoked) {
                    h.release()
                } else {
                    hold = h
                    startCamera()
                }
            }
        }, "scan-camera-lease").start()
        return false
    }

    override fun onDestroy() {
        getSystemService(DisplayManager::class.java).unregisterDisplayListener(displayListener)
        // The engine goes with this screen, after what is still waiting for it. Only when it is
        // gone does a session it had open get nothing more: then it is closed.
        val dir = photoDir
        val r = remote
        // the PC's, before the camera's thread goes: the film leaves the camera's session on that thread, the
        // stream ends (END), and the encoder goes once the camera no longer feeds it
        r?.close(camera) { dir?.let { OpenSessions.closed(it) } }
        camera.quit()
        // the IMU is the process's (SensorHead): onPause stopped it, the next screen starts it again
        // the capture closes with the screen, its engine log before the engine goes
        capture?.let {
            capture = null
            it.close(local!!)
        }
        if (r == null) processor.release { dir?.let { OpenSessions.closed(it) } }
        super.onDestroy()
    }

    /** (Re)read the settings and (re)open the camera with them. */
    private fun startCamera() {
        if (cameraStarted || !b.texture.isAvailable || !hasCameraPermission() || HostedService.active) return
        val st = AppSettings.load(this)
        if (st.engineAt != engineAt) {
            // the engine moved between this phone and a PC (Settings → Advanced → Engine): a new screen for it
            recreate()
            return
        }
        // the camera is the process's: hosted mode, stopping, may have it open still
        if (!holdCamera()) return
        cameraStarted = true
        settings = st
        b.phoneNumber.text = st.phoneNumber?.toString().orEmpty()
        b.phoneNumber.visibility = if (st.phoneNumber == null) View.GONE else View.VISIBLE
        applyInterface()
        val ids = CameraInfo.backCameraIds(mgr)
        if (ids.isEmpty()) {
            status(getString(R.string.no_camera))
            return
        }
        val inf = CameraInfo.query(mgr, st.cameraId.takeIf { it in ids } ?: ids.first(), st.targetFps, st.maxLongSide)
        info = inf
        layoutPreview()

        processor.configure(st.nativeConfig(inf, imu))
        if (st.imu.wanted) imu.start() else imu.stop()
        remote?.let {
            it.resumeImu()
            openForPc(it, inf, st)
            renderPanel()
            renderLink()
            return
        }
        val sizes = inf.analysisSizes
        // a device capture films at the size it opened with: the camera comes back at it
        val first = capture?.analysis?.takeIf { it in sizes } ?: sizes.first()
        governor = if (st.autoResolution) {
            ResolutionGovernor(sizes.map { FrameSize(it.width, it.height) }, st.targetFps, 0)
                .also { it.reset(sizes.indexOf(first), System.nanoTime()) }
        } else null
        camera.open(inf, b.texture.surfaceTexture!!, first, st)
        renderPanel()
        offerPending()
    }

    /**
     * The camera for the PC's engine: at the size the stream films, which
     * stays for the screen's life (no resolution governor: the film's size
     * is the stream's). Another camera or frame rate in the settings needs
     * another stream, and so a new screen.
     */
    private fun openForPc(r: PhoneLed, inf: CameraInfo, st: AppSettings) {
        governor = null
        // no PC to connect to (Settings → Advanced → Engine left without an address): nothing opens for it
        StreamClient.refusal(r.host, r.port)?.let {
            r.engine.cannotOpen(getString(R.string.pc_no_address, it))
            return
        }
        val k = r.key
        if (k != null && (k.cameraId != inf.id || k.fps != st.targetFps || k.size !in inf.analysisSizes)) {
            recreate()
            return
        }
        val chars = mgr.getCameraCharacteristics(inf.id)
        val size = k?.size ?: r.size(inf, chars, st.targetFps)
        if (size == null) {
            r.engine.cannotOpen(getString(R.string.pc_no_encoder, st.targetFps))
            return
        }
        camera.open(inf, b.texture.surfaceTexture!!, size, st)
        r.open(camera, inf, chars, size, st)
    }

    /** The camera refused [size]: continue one size smaller and never retry it. */
    private fun fallBackFrom(size: android.util.Size) {
        if (remote != null) {
            // the stream films one size: the camera said why the film stopped (its encoder_failure)
            onError("camera refused ${size.width}x${size.height} for the stream to the PC")
            return
        }
        val sizes = info?.analysisSizes ?: return
        val next = sizes.indexOf(size) + 1
        if (next <= 0 || next > sizes.lastIndex) {
            onError("camera session failed at ${size.width}x${size.height}")
            return
        }
        status("camera refused ${size.width}x${size.height}, using ${sizes[next].width}x${sizes[next].height}")
        local?.handler?.post { governor?.limitTo(next, System.nanoTime()) }
        camera.setAnalysisSize(sizes[next])
    }

    private fun hasCameraPermission() =
        ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED

    /** Settings changed here (focus lock, board, laser): reload them and hand them on. */
    private fun applySettingsLive() {
        val st = AppSettings.load(this)
        settings = st
        camera.applySettings(st)
        processor.configure(st.nativeConfig(info, imu))
    }

    // ── processing-thread callbacks ──────────────────────────────────────────

    override fun onResult(r: FrameResult) {
        fps.tick(r.timestampNs)
        governor?.let { g ->
            val photos = r[H.PHOTO_STATE].toInt()
            // one size per calibration solve, per photo session (its stills share one K),
            // and per device capture (its film is the analysis stream's size)
            g.frozen = r.flag(H.CALIB_ACTIVE) || r[H.CALIB_STATE].toInt() == Calib.SOLVING ||
                (photos != Photo.OFF && photos != Photo.NO_PHOTOS) || capture != null
            val from = g.size
            // frames still in flight from before a switch say nothing about the new size
            if (r[H.FRAME_W].toInt() != from.width || r[H.FRAME_H].toInt() != from.height) return@let
            g.onFrame(r.procMs, System.nanoTime())?.let { idx ->
                info?.analysisSizes?.getOrNull(idx)?.let { size ->
                    Log.i(TAG, "resolution $from -> ${size.width}x${size.height}")
                    camera.setAnalysisSize(size)
                }
            }
        }
        val events = r.events()
        if (events and (Ev.INTRINSICS_SAVED or Ev.INTRINSICS_VERIFIED or Ev.PLANE_SAVED) != 0) {
            // a calibration step finished in this launch: the guided flow moves on
            main.post {
                if (events and (Ev.INTRINSICS_SAVED or Ev.INTRINSICS_VERIFIED) != 0) launch.cameraReady = true
                // a new camera calibration voids any plane fitted with the old one
                if (events and Ev.INTRINSICS_SAVED != 0) launch.planeReady = false
                if (events and Ev.PLANE_SAVED != 0) launch.planeReady = true
                renderPanel()
            }
        }
        if (r.events() and Ev.IMU_CALIB_SAVED != 0) {
            main.post { Toast.makeText(this, R.string.imu_calibrated, Toast.LENGTH_SHORT).show() }
        }
        b.overlay.postInvalidateOnAnimation()
        if (hudPending.compareAndSet(false, true)) {
            main.postDelayed({
                hudPending.set(false)
                renderHud()
            }, HUD_PERIOD_MS)
        }
    }

    override fun onPhotoDue() {
        camera.captureStill()
    }

    /** The PC's engine asked for a still: it is taken for that request, and goes back as its answer whatever else the camera does meanwhile. */
    override fun onStillAsked(tag: String) {
        camera.captureStill(tag)
    }

    /** A still is back (still thread): onto disk, then to the core to be posed and named. */
    private fun onStill(s: Still) {
        // the PC's engine asked for it: it goes there as its request's answer, and the PC poses and names it (docs/STREAM.md, STILL)
        remote?.let {
            it.engine.still(s)
            return
        }
        val file = photoDir?.let { File(it, "photos/.pending_${s.timestampNs}.jpg") } ?: return
        capture?.still(s)
        try {
            file.writeBytes(s.jpeg)
        } catch (e: IOException) {
            main.post { onStillFailed("photo not written: ${e.message}", false, s.tag) }
            return
        }
        val arg = JSONObject().put("file", file.absolutePath).put("ts", s.timestampNs)
            .put("w", s.width).put("h", s.height)
        processor.command(Cmd.PHOTO_ADD, arg.toString())
    }

    /**
     * A still did not happen: the core backs off (and stops the photos after a
     * few); when none is possible at all the session carries on without photos.
     */
    private fun onStillFailed(msg: String, fatal: Boolean, tag: String?) {
        // the PC's engine hears of it from its request's STILL error; no still stream at all also stops its photos
        remote?.let {
            it.engine.stillFailed(tag, msg)
            if (fatal && photoDir != null) {
                status(msg)
                Toast.makeText(this, msg, Toast.LENGTH_LONG).show()
                processor.command(Cmd.PHOTOS_OFF, msg) { renderPanel() }
                camera.setStills(emptyList())
            }
            return
        }
        if (photoDir == null) return
        status(msg)
        if (fatal) {
            capture?.stillsGone(msg)
            Toast.makeText(this, msg, Toast.LENGTH_LONG).show()
            processor.command(Cmd.PHOTOS_OFF, msg) { renderPanel() }
            camera.setStills(emptyList())
        } else {
            processor.command(Cmd.PHOTO_FAILED, msg) { renderPanel() }
        }
    }

    override fun onMessages(json: String) {
        messages = runCatching { JSONObject(json) }.getOrDefault(messages)
        renderPanel()
    }

    override fun onMessages(json: JSONObject) {
        messages = json
        renderPanel()
    }

    override fun onError(msg: String) {
        status(msg)
        Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()
    }

    // ── picture: size, turns, system bars ────────────────────────────────────

    private fun currentRotation(): Int =
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) display?.rotation ?: Surface.ROTATION_0
        else @Suppress("DEPRECATION") windowManager.defaultDisplay.rotation

    /**
     * Size the picture for the display's rotation and the preview's aspect: as
     * tall as the screen allows, the panel taking the rest (at least
     * [PANEL_MIN_DP]); then the texture's and the overlay's turns.
     */
    private fun layoutPreview() {
        displayRotation = currentRotation()
        // before the camera is open: the sensors' usual 4:3, so the texture gets a size to open it on
        val inf = info
        val rot = inf?.let { PreviewGeometry.frameRotation(it.sensorOrientation, displayRotation) } ?: 0
        b.overlay.frameRotation = rot
        val pv = inf?.previewSize
        val aspect = when {
            pv == null -> 4f / 3f
            rot % 180 == 0 -> pv.width.toFloat() / pv.height
            else -> pv.height.toFloat() / pv.width
        }
        val availW = b.root.width - b.root.paddingLeft - b.root.paddingRight
        val availH = b.root.height - b.root.paddingTop - b.root.paddingBottom
        if (availW <= 0 || availH <= 0) return
        val (w, h) = PreviewGeometry.fit(availW, availH, aspect, (PANEL_MIN_DP * resources.displayMetrics.density).toInt())
        val lp = b.previewFrame.layoutParams as LinearLayout.LayoutParams
        if (lp.width != w || lp.height != h) {
            lp.width = w
            lp.height = h
            b.previewFrame.layoutParams = lp
        }
        applyPreviewTransform()
        b.overlay.invalidate()
    }

    private fun applyPreviewTransform() {
        val pv = info?.previewSize ?: return
        val tv = b.texture
        if (tv.width == 0 || tv.height == 0) return
        // only the buffer's aspect matters here, and every preview size has the sensor's
        tv.setTransform(PreviewGeometry.textureMatrix(tv.width, tv.height, pv.width, pv.height, displayRotation))
    }

    /** A turn to the other landscape: a 180° flip keeps the size, so no layout pass reports it. */
    private val displayListener = object : DisplayManager.DisplayListener {
        override fun onDisplayAdded(displayId: Int) {}
        override fun onDisplayRemoved(displayId: Int) {}
        override fun onDisplayChanged(displayId: Int) {
            if (currentRotation() != displayRotation) layoutPreview()
        }
    }

    /** The scanner is a viewfinder: the system bars stay out of the picture until swiped in. */
    private fun hideSystemBars() {
        WindowCompat.getInsetsController(window, window.decorView).apply {
            systemBarsBehavior = WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
            hide(WindowInsetsCompat.Type.systemBars())
        }
    }

    // ── HUD and chips ────────────────────────────────────────────────────────

    private fun renderHud() {
        val r = processor.results.latest() ?: return
        val st = settings
        val full = hudShown ?: expert
        b.hud.visibility = if (full) View.VISIBLE else View.GONE
        if (full) {
            val modeLine = when {
                !expert -> Hud.ModeLine.NONE
                mode == Mode.CAMERA -> Hud.ModeLine.CAMERA
                mode == Mode.LASER -> Hud.ModeLine.LASER
                else -> Hud.ModeLine.NONE
            }
            b.hud.setIfChanged(Hud.full(r, Hud.Context(
                fps.fps, governor?.status, messages.optString("intrinsics", "?"),
                st?.gate?.enabled != false, st?.gate?.recoverFrames ?: 0, modeLine,
            )) + (remote?.let { pcLines(it) } ?: ""))
        }
        renderChips(r)
        val photoState = r[H.PHOTO_STATE].toInt()
        // the core closed our session (board, camera or calibration changed, the laser plane re-fitted)
        val closedByCore = photoState == Photo.OFF && photoDir != null && r[H.PHOTO_SERIAL].toInt() == photoSerial

        // every read of r is above: what follows can render, which takes a newer frame
        val newCalib = r.flag(H.CALIB_ACTIVE)
        val newPlane = r.flag(H.PLANE_ACTIVE)
        val newScan = r.flag(H.SCAN_ON)
        if (closedByCore) {
            val dir = photoDir
            endPhotos()
            // its files are kept: hand them to Download right away rather than at the next start
            dir?.let {
                exportClosed(it)
                OpenSessions.closed(it)
            }
        }
        calibActive = newCalib
        planeActive = newPlane
        scanOn = newScan
        renderPanel()
    }

    /** What a person scanning needs at a glance: the board, the gyro, the cloud, why points are held. */
    private fun renderChips(r: FrameResult) {
        val st = settings
        when (val board = Hud.board(r, st?.gate?.maxReprojPx ?: 1.2)) {
            is Hud.Board.Seen -> chip(b.chipBoard, getString(R.string.chip_board, board.corners),
                if (board.goodFit) R.color.rwm_success else R.color.rwm_warning)
            is Hud.Board.Wrong -> chip(b.chipBoard, getString(R.string.chip_wrong_board), R.color.rwm_danger)
            Hud.Board.None -> chip(b.chipBoard, getString(R.string.chip_no_board), R.color.rwm_fg_muted)
        }
        when (val g = Hud.gyro(r)) {
            null -> b.chipGyro.visibility = View.GONE
            is Hud.Gyro.Calibrating -> chip(b.chipGyro, getString(R.string.chip_gyro_calibrating, g.percent),
                if (g.lastFitRejected) R.color.rwm_warning else R.color.rwm_accent_500)
            Hud.Gyro.Calibrated -> chip(b.chipGyro, getString(R.string.chip_gyro_ok), R.color.rwm_success)
            Hud.Gyro.NoClock -> chip(b.chipGyro, getString(R.string.chip_gyro_no_clock), R.color.rwm_warning)
        }
        val cloud = Hud.cloud(r)
        if (cloud == null) b.chipCloud.visibility = View.GONE
        else chip(b.chipCloud, getString(R.string.chip_cloud, Hud.pointsText(cloud)),
            if (cloud > 0f) R.color.cloud_level_3 else R.color.cloud_level_0)
        val hold = Hud.hold(r, st?.gate?.enabled != false, scanOn)
        if (hold == null) b.chipGate.visibility = View.GONE
        else chip(b.chipGate, getString(R.string.chip_hold, Hud.gateLabel(hold, r[H.GATE_GOOD_RUN].toInt(), st?.gate?.recoverFrames ?: 0)),
            R.color.rwm_warning)
        b.chipFps.setIfChanged(getString(R.string.chip_fps, fps.fps, r[H.FRAME_W].toInt(), r[H.FRAME_H].toInt()))
        b.legend.visibility = if (cloud != null) View.VISIBLE else View.GONE
    }

    /** The PC's lines under the full read-out: its status, and a note when its engine is another version. */
    private fun pcLines(r: PhoneLed): String = listOfNotNull(
        StreamResults.hostLine(r.engine.hostStatus),
        StreamResults.versionNote(r.engine.hostHeader),
    ).joinToString("") { "\n" + it }

    /**
     * The chip of the PC whose engine the screen drives: connecting, how old
     * its results are when drawn, reconnecting (with why on the panel), or
     * gone; a stream that is over offers this phone's engine.
     */
    private fun renderLink() {
        val r = remote ?: return
        if (isFinishing || isDestroyed) return
        when (val l = r.engine.link) {
            RemoteEngine.Link.Connecting -> chip(b.chipPc, getString(R.string.chip_pc_connecting), R.color.rwm_fg_muted)
            is RemoteEngine.Link.Connected -> {
                if (b.chipPc.tag == R.color.rwm_warning) status("")
                if (l.engine == null) chip(b.chipPc, getString(R.string.chip_pc_no_engine), R.color.rwm_danger)
                else chip(b.chipPc, r.engine.latencyMs()?.let { getString(R.string.chip_pc_latency, it) } ?: getString(R.string.chip_pc), R.color.rwm_success)
            }
            is RemoteEngine.Link.Lost -> {
                chip(b.chipPc, getString(R.string.chip_pc_lost), R.color.rwm_warning)
                status(getString(R.string.pc_lost, l.why))
            }
            is RemoteEngine.Link.Closed -> {
                chip(b.chipPc, getString(R.string.chip_pc_closed), R.color.rwm_danger)
                offerPhoneEngine(l.why)
            }
        }
    }

    /**
     * The PC's program started again (or began another capture) since the
     * last connection: its engine is new, and knows nothing of this screen's
     * scan session nor of the camera check and laser plane done with the old
     * one. The session is forgotten here, as it is there, and those steps
     * are done again; the board and the focus lock are the phone's and stay.
     */
    private fun pcRestarted() {
        if (isFinishing || isDestroyed) return
        photoDir?.let { dir ->
            endPhotos()
            OpenSessions.forgotten(dir)
        }
        launch.cameraReady = false
        launch.planeReady = false
        launch.setupDone = false
        val text = getString(R.string.pc_new_host)
        status(text)
        Toast.makeText(this, text, Toast.LENGTH_LONG).show()
        renderPanel()
    }

    /** The stream to the PC is over: this phone's engine instead, or the PC once more (a new screen either way). */
    private fun offerPhoneEngine(why: String) {
        status(getString(R.string.pc_gone_body, why))
        if (pcGoneOffered) return
        pcGoneOffered = true
        MaterialAlertDialogBuilder(this)
            .setTitle(R.string.pc_gone_title)
            .setMessage(getString(R.string.pc_gone_body, why) + "\n\n" + getString(R.string.pc_gone_ask))
            .setPositiveButton(R.string.act_use_phone) { _, _ ->
                prefs().edit().putBoolean("engine_on_pc", false).apply()
                recreate()
            }
            .setNeutralButton(R.string.act_pc_again) { _, _ -> recreate() }
            .setNegativeButton(android.R.string.cancel, null)
            .show()
    }

    private fun chip(v: TextView, text: String, dotColor: Int) {
        v.visibility = View.VISIBLE
        v.setIfChanged(text)
        // the tint is set once per change of colour, not per frame
        if (v.tag != dotColor) {
            v.tag = dotColor
            TextViewCompat.setCompoundDrawableTintList(v, ColorStateList.valueOf(ContextCompat.getColor(this, dotColor)))
        }
    }

    /**
     * [keepSession]: leaving Scan only pauses the scan and saves its cloud (the
     * guided flow comes back to the same session); otherwise the session ends.
     */
    private fun setMode(m: Mode, keepSession: Boolean = false) {
        // leaving a mode stops what it was doing
        when (mode) {
            Mode.CAMERA -> if (m != Mode.CAMERA && calibCollecting()) processor.command(Cmd.CALIB_STOP)
            Mode.LASER -> if (m != Mode.LASER && planeActive) processor.command(Cmd.PLANE_STOP)
            Mode.SCAN -> if (m != Mode.SCAN) {
                if (keepSession) {
                    if (scanOn) processor.command(Cmd.SCAN_STOP)
                } else {
                    if (scanOn) processor.command(Cmd.SCAN_STOP)
                    if (photoDir != null) stopPhotos()
                }
            }
            Mode.VIEW -> {}
        }
        mode = m
        renderPanel()
    }

    private fun calibCollecting() = calibActive

    private fun laserEnabled() = PreferenceManager.getDefaultSharedPreferences(this).getBoolean("laser_enabled", true)

    /** Guided steps or the expert modes, as the settings say. */
    private fun applyInterface() {
        renderPanel()
    }

    // ── the panel ────────────────────────────────────────────────────────────

    /** The strip and the panel for the mode (expert) or the step (guided) on screen. */
    private fun renderPanel() {
        if (expert) {
            // the expert tools have no calibration flow: the strip is theirs, the scan bar and setup are not
            b.stepStrip.visibility = View.VISIBLE
            b.scanBar.visibility = View.GONE
            b.setupForm.visibility = View.GONE
            renderExpert()
        } else {
            renderWizard()
        }
    }

    private fun modeLabel(m: Mode) = when (m) {
        Mode.VIEW -> R.string.mode_view
        Mode.CAMERA -> R.string.mode_camera
        Mode.LASER -> R.string.mode_laser
        Mode.SCAN -> R.string.mode_scan
    }

    /** The desktop prototype's four tool modes, each with its raw actions. */
    private fun renderExpert() {
        b.stepStrip.set(Mode.entries.map {
            StepStrip.Item(getString(modeLabel(it)), if (it == mode) StepStrip.State.CURRENT else StepStrip.State.OPEN)
        })
        val keys = when (mode) {
            Mode.VIEW -> listOf("intrinsics", "imu")
            Mode.CAMERA -> listOf("calib")
            Mode.LASER -> listOf("plane")
            Mode.SCAN -> listOf("scan", "photos")
        }
        val live = keys.map { messages.optString(it, "") }.filter { it.isNotEmpty() }.joinToString("\n")
        val kicker = getString(R.string.expert_kicker)
        panel.render(when (mode) {
            Mode.VIEW -> PanelState(kicker, getString(R.string.title_view), getString(R.string.hint_view), live,
                Act("laser", getString(if (laserEnabled()) R.string.act_laser_on else R.string.act_laser_off)) {
                    prefs().edit().putBoolean("laser_enabled", !laserEnabled()).apply()
                    applySettingsLive()
                })
            Mode.CAMERA -> PanelState(kicker, getString(R.string.title_camera), getString(R.string.hint_camera), live,
                act(if (calibCollecting()) R.string.act_pause else R.string.act_start) {
                    processor.command(if (calibCollecting()) Cmd.CALIB_STOP else Cmd.CALIB_START) { renderPanel() }
                },
                listOf(
                    act(R.string.act_capture) { processor.command(Cmd.CALIB_CAPTURE) { renderPanel() } },
                    act(R.string.act_reset) { processor.command(Cmd.CALIB_RESET) { renderPanel() } },
                    act(R.string.act_forget_k) { processor.command(Cmd.FORGET_INTRINSICS) { renderPanel() } },
                ))
            Mode.LASER -> PanelState(kicker, getString(R.string.title_laser), getString(R.string.hint_laser), live,
                act(if (planeActive) R.string.act_pause else R.string.act_start) {
                    processor.command(if (planeActive) Cmd.PLANE_STOP else Cmd.PLANE_START) { renderPanel() }
                },
                listOf(
                    act(R.string.act_force) { processor.command(Cmd.PLANE_FORCE) { renderPanel() } },
                    act(R.string.act_forget_plane) { processor.command(Cmd.FORGET_PLANE) { renderPanel() } },
                ))
            Mode.SCAN -> PanelState(kicker, getString(R.string.title_scan), getString(R.string.hint_scan), live,
                act(if (scanOn) R.string.act_stop else R.string.act_start) {
                    processor.command(if (scanOn) Cmd.SCAN_STOP else Cmd.SCAN_START) { renderPanel() }
                },
                listOf(
                    act(R.string.act_export) { exportPly() },
                    act(R.string.act_clear) { processor.command(Cmd.CLOUD_CLEAR) { renderPanel() } },
                    Act("photos", getString(if (photoDir != null) R.string.act_photos_on else R.string.act_photos_off),
                        // a long press takes one photo now
                        onLong = { if (photoDir != null) processor.command(Cmd.PHOTO_SNAP) { renderPanel() } },
                    ) { if (photoDir == null) startPhotos() else stopPhotos() },
                ))
        })
    }

    /** Expert Scan → Export: a Z-up PLY of the confirmed cloud, copied to Download and offered to share. */
    private fun exportPly(share: Boolean = true) {
        val dir = File(getExternalFilesDir(null), "scans").apply { mkdirs() }
        val name = "scan_" + SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date()) + ".ply"
        val file = File(dir, name)
        processor.command(Cmd.EXPORT_PLY, file.absolutePath) { msg ->
            renderPanel()
            Toast.makeText(this, msg, Toast.LENGTH_LONG).show()
            // the PC's engine wrote it on the PC: there is nothing here to share
            if (share && msg.startsWith("exported") && remote == null) shareScan(file)   // engine.rs export_ply
        }
    }

    /** An action of the panel, its id the label's name without `act_`. */
    private fun act(label: Int, enabled: Boolean = true, onLong: (() -> Unit)? = null, run: () -> Unit) =
        Act(resources.getResourceEntryName(label).removePrefix("act_"), getString(label), enabled, onLong, run)

    private fun status(text: String) {
        b.status.text = text
    }

    // ── guided flow: calibration, the scan's setup, the scan ─────────────────

    private fun readinessOf(r: FrameResult): Readiness {
        val st = settings
        if (uiReview) return Readiness(true, true, true, true, launch.setupDone)
        return Readiness(
            // the board confirmed in this launch, and its settings unchanged since
            boardConfirmed = launch.boardConfirmed && st != null && st.boardConfirmed == st.board.key,
            focusLocked = info?.manualFocus != true || (launch.focusLocked && st?.manualFocus == true),
            // checked or solved in this launch, and still the one for this focus
            cameraReady = launch.cameraReady && r.flag(H.K_OK),
            // fitted in this launch, with the calibration in use
            planeReady = launch.planeReady && r.flag(H.PLANE_OK),
            setupDone = launch.setupDone,
        )
    }

    private fun currentReadiness(): Readiness {
        processor.results.latest()?.let { readiness = readinessOf(it) }
        return readiness
    }

    private fun modeFor(s: Step) = when (s) {
        Step.CAMERA -> Mode.CAMERA
        Step.LASER -> Mode.LASER
        Step.SCAN -> Mode.SCAN
        Step.BOARD, Step.FOCUS, Step.SETUP, Step.DONE -> Mode.VIEW
    }

    private fun stepLabel(s: Step) = when (s) {
        Step.BOARD -> R.string.step_board
        Step.FOCUS -> R.string.step_focus
        Step.CAMERA -> R.string.step_camera
        Step.LASER -> R.string.step_laser
        Step.SETUP, Step.SCAN, Step.DONE -> R.string.step_scan
    }

    /**
     * Back one calibration step from [s]: the step before it is undone, and
     * with it everything after it, since each step rests on the ones before.
     */
    private fun back(s: Step) {
        if (calibActive) processor.command(Cmd.CALIB_STOP)
        if (planeActive) processor.command(Cmd.PLANE_STOP)
        when (s) {
            Step.FOCUS -> launch.boardConfirmed = false
            Step.CAMERA -> launch.focusLocked = false
            Step.LASER -> launch.cameraReady = false
            else -> return
        }
        if (s <= Step.FOCUS) launch.focusLocked = false
        if (s <= Step.CAMERA) {
            launch.cameraReady = false
            // the Focus step comes back: the lens runs on autofocus until it is locked again
            unlockFocus()
        }
        launch.planeReady = false
        launch.setupDone = false
        renderPanel()
    }

    /** The scan screen's way back to the four calibration steps (on a yes). */
    private fun recalibrate() {
        if (scanOn) return
        val open = photoDir != null
        MaterialAlertDialogBuilder(this)
            .setTitle(R.string.recalibrate_title)
            .setMessage(if (open) R.string.recalibrate_body_session else R.string.recalibrate_body)
            .setPositiveButton(R.string.act_recalibrate) { _, _ -> recalibrateNow() }
            .setNegativeButton(android.R.string.cancel, null)
            .show()
    }

    private fun recalibrateNow() {
        val reset = {
            processor.command(Cmd.CLOUD_CLEAR)
            launch.boardConfirmed = false
            launch.focusLocked = false
            launch.cameraReady = false
            launch.planeReady = false
            launch.setupDone = false
            renderPanel()
        }
        val dir = photoDir
        if (dir != null && remote != null) {
            // the PC's engine closes the session first; refused, nothing changes
            stopOnPc(dir) {
                endPhotos()
                exportClosed(dir)
                OpenSessions.closed(dir)
                reset()
            }
            return
        }
        dir?.let {
            // the session is closed and kept, like a Finish without the Saved step
            processor.command(Cmd.PHOTOS_STOP) {
                exportClosed(dir)
                // the core has written the session's last files: only now is it closed
                OpenSessions.closed(dir)
            }
            endPhotos()
        }
        reset()
    }

    /** The scan screen's way back to its setup: only between scans, since a session keeps its setup. */
    private fun reopenSetup() {
        if (scanOn) return
        if (photoDir != null) {
            Toast.makeText(this, R.string.setup_locked_session, Toast.LENGTH_SHORT).show()
            return
        }
        launch.setupDone = false
        renderPanel()
    }

    /** One read-out line: an upper-case label padded to a column, then the value (mono, so the values align). */
    private fun kv(label: Int, value: String) = getString(label).uppercase(Locale.ROOT).padEnd(KV_COLUMN) + value

    /**
     * The guided panel: one step on screen at a time. The four calibration
     * steps share a progress rule and their own heading; the scan's setup and
     * the scan have screens of their own, which the calibration never shares.
     */
    private fun renderWizard() {
        if (expert) return
        val r = processor.results.latest()
        val rd = r?.let { readinessOf(it) } ?: readiness
        readiness = rd
        val step = wizard.update(rd)
        if (modeFor(step) != mode) {
            // setMode renders the panel itself, from a newer frame than r
            setMode(modeFor(step), keepSession = true)
            return
        }
        val st = settings ?: return
        val calibrating = step in CALIBRATION_STEPS
        b.stepStrip.visibility = if (calibrating) View.VISIBLE else View.GONE
        b.scanBar.visibility = if (step == Step.SCAN) View.VISIBLE else View.GONE
        b.setupForm.visibility = if (step == Step.SETUP) View.VISIBLE else View.GONE
        if (calibrating) {
            b.stepStrip.set(CALIBRATION_STEPS.map { s ->
                val state = when {
                    s == step -> StepStrip.State.CURRENT
                    rd.done(s) -> StepStrip.State.DONE
                    else -> StepStrip.State.LOCKED
                }
                StepStrip.Item(getString(stepLabel(s)), state)
            })
        }
        if (step == Step.SCAN) {
            b.setupButton.isEnabled = !scanOn && photoDir == null
            b.recalibrateButton.isEnabled = !scanOn
        }
        val kicker = when (step) {
            Step.SETUP -> getString(R.string.kicker_setup)
            Step.SCAN -> getString(
                when {
                    scanOn -> R.string.kicker_scan_on
                    photoDir != null -> R.string.kicker_scan_paused
                    else -> R.string.kicker_scan_ready
                },
            )
            Step.DONE -> getString(R.string.kicker_saved)
            else -> getString(R.string.kicker_calibration, CALIBRATION_STEPS.indexOf(step) + 1, CALIBRATION_STEPS.size)
        }
        val backAct = act(R.string.act_back) { back(step) }

        fun f(slot: Int) = r?.get(slot) ?: Float.NaN
        fun msg(key: String) = messages.optString(key, "").let { if (it.isEmpty()) "" else "\n$it" }
        val p = when (step) {
            Step.BOARD -> {
                val board = st.board
                val name = AppSettings.BOARD_PRESETS.firstOrNull { it.board == board }?.label
                    ?: "${board.squaresX}×${board.squaresY} · ${board.squareMm} / ${board.markerMm} mm · dict ${board.dict}"
                val corners = f(H.N_CORNERS).toInt()
                val seen = r?.flag(H.DETECTED) == true
                val live = when {
                    seen -> getString(R.string.board_seen, corners, f(H.REPROJ_RMS))
                    f(H.N_MARKERS) >= 4f -> getString(R.string.board_mismatch, f(H.N_MARKERS).toInt())
                    else -> getString(R.string.board_none)
                }
                PanelState(kicker, getString(R.string.title_board), getString(R.string.body_board),
                    kv(R.string.ro_board, name) + "\n" + kv(R.string.ro_seen, live),
                    act(R.string.act_board_ok, enabled = seen && corners >= 12) { confirmBoard() },
                    listOf(act(R.string.act_board_change) { chooseBoard() }))
            }
            Step.FOCUS -> {
                val d = camera.focusDiopters
                val live = getString(
                    R.string.focus_live,
                    getString(if (camera.focusSettled) R.string.focus_settled else R.string.focus_moving),
                    d?.let { focusText(it) } ?: "?",
                )
                val kFocus = messages.optDouble("k_focus").toFloat()
                val calibrated = if (kFocus.isNaN()) "" else "\n" + kv(R.string.ro_calibrated_at, focusText(kFocus))
                PanelState(kicker, getString(R.string.title_focus), getString(R.string.body_focus_launch),
                    kv(R.string.ro_focus, live) + calibrated,
                    // not only once settled: some autofocus never reports it on a flat board
                    act(R.string.act_focus_lock, enabled = d != null) { d?.let { lockFocus(it) } },
                    listOfNotNull(
                        backAct,
                        if (kFocus.isNaN()) null else act(R.string.act_focus_calibrated) { lockFocus(kFocus) },
                    ))
            }
            Step.CAMERA -> {
                val rms = f(H.CALIB_RMS)
                // a calibration saved for this focus is checked; without one the check is a full calibration
                val saved = r?.flag(H.K_OK) == true
                PanelState(kicker, getString(R.string.title_camera),
                    getString(if (saved) R.string.body_camera_check else R.string.body_camera),
                    kv(R.string.ro_views, getString(R.string.camera_live, f(H.CALIB_COUNT).toInt(), f(H.CALIB_TARGET).toInt())) + "\n" +
                        kv(R.string.ro_last_fit, if (rms.isNaN()) "-" else "%.2f px".format(rms)) + msg("calib"),
                    act(if (calibActive) R.string.act_pause else if (saved) R.string.act_check else R.string.act_start) {
                        processor.command(if (calibActive) Cmd.CALIB_STOP else Cmd.CALIB_CHECK)
                    },
                    listOf(backAct))
            }
            Step.LASER -> {
                val rms = f(H.PLANE_RMS)
                PanelState(kicker, getString(R.string.title_laser), getString(R.string.body_laser_launch),
                    kv(R.string.ro_lines, getString(R.string.laser_live, f(H.PLANE_LINES).toInt(), f(H.PLANE_TARGET).toInt(), f(H.PLANE_SPREAD))) + "\n" +
                        kv(R.string.ro_last_fit, if (rms.isNaN()) "-" else "%.2f mm".format(rms)) + msg("plane"),
                    act(if (planeActive) R.string.act_pause else R.string.act_start) {
                        if (planeActive) processor.command(Cmd.PLANE_STOP) else {
                            ensureLaserOn()
                            processor.command(Cmd.PLANE_START)
                        }
                    },
                    listOfNotNull(
                        backAct,
                        act(R.string.act_force, enabled = planeActive && f(H.PLANE_LINES) >= 3f) {
                            processor.command(Cmd.PLANE_FORCE)
                        },
                    ))
            }
            Step.SETUP -> {
                renderSetupForm()
                PanelState(kicker, getString(R.string.title_setup), "", "",
                    act(R.string.act_start_scanning) { applySetup() })
            }
            Step.SCAN -> {
                val open = photoDir != null
                val photoState = f(H.PHOTO_STATE).toInt()
                val photos = when {
                    // before the session opens: what the setup asked for
                    !open -> if (st.photos.withScan) getString(R.string.scan_photos_planned, triggerLabel(st)) else getString(R.string.scan_no_photos)
                    photoState == Photo.NO_PHOTOS -> getString(R.string.scan_no_photos)
                    else -> getString(R.string.scan_photos, f(H.PHOTO_COUNT).toInt(), Hud.photoStateLabel(photoState))
                }
                // once a session is open the read-out is what matters; the colours are in the picture's legend
                val intro = if (open || scanOn) "" else getString(R.string.body_scan_short)
                val confirmed = f(H.CLOUD_POINTS)
                val pending = f(H.CLOUD_RAW) - confirmed
                val full = if (r?.flag(H.CLOUD_FULL) == true) "\n\n" + getString(R.string.scan_full) else ""
                // the scan gate holding points back, while it matters
                val hold = r?.let { Hud.hold(it, st.gate.enabled, scanOn) }
                val held = hold?.let {
                    "\n" + kv(R.string.ro_held, getString(R.string.scan_gate, Hud.gateLabel(it, f(H.GATE_GOOD_RUN).toInt(), st.gate.recoverFrames)))
                } ?: ""
                PanelState(kicker, getString(R.string.title_scan), (intro + full).trim(),
                    kv(R.string.ro_object, objectLine(st)) + "\n" +
                        kv(R.string.ro_cloud, getString(R.string.scan_live, Hud.pointsText(confirmed), Hud.pointsText(pending))) + "\n" +
                        kv(R.string.ro_photos, photos) + held + msg("scan"),
                    act(if (scanOn) R.string.act_pause else if (open) R.string.act_resume else R.string.act_start) {
                        toggleScan()
                    },
                    listOfNotNull(
                        act(R.string.act_finish, enabled = open) { finishScan() },
                        act(R.string.act_discard, enabled = open) { discardScan() },
                        if (open && photoState != Photo.NO_PHOTOS) act(R.string.act_photo_now) {
                            processor.command(Cmd.PHOTO_SNAP)
                        } else null,
                    ))
            }
            Step.DONE -> {
                val uri = copied?.scanUri
                PanelState(kicker, getString(R.string.title_done), copyNote, "",
                    act(R.string.act_new_scan) { newScan() },
                    listOfNotNull(uri?.let { act(R.string.act_share_ply) { sharePly(it) } }))
            }
        }
        panel.render(p)
    }

    // ── the scan's setup ─────────────────────────────────────────────────────

    /** Photo rate presets: (interval s, move mm, turn °) for Fewer, Normal, More. */
    private val photoRates = listOf(Triple(8.0, 80.0, 15.0), Triple(5.0, 50.0, 10.0), Triple(3.0, 30.0, 6.0))
    /** Object size presets: the working volume's height over the board (mm; 0 = the board's own size). */
    private val objectSizes = listOf(80.0, 160.0, 0.0)
    private val triggers = listOf("interval", "motion", "both")
    private val laserColours = listOf("red", "green", "auto")

    private fun bindSetupForm() {
        // the timing rows matter only with photos on
        b.photosSwitch.setOnCheckedChangeListener { _, on ->
            b.photoTimingRow.visibility = if (on) View.VISIBLE else View.GONE
            b.photoRateRow.visibility = if (on) View.VISIBLE else View.GONE
        }
    }

    /** The form shows the settings in force, matched to the nearest preset. */
    private fun renderSetupForm() {
        val st = settings ?: return
        if (b.setupForm.tag == true) return
        b.setupForm.tag = true
        b.photosSwitch.isChecked = st.photos.withScan
        b.photoTimingRow.visibility = if (st.photos.withScan) View.VISIBLE else View.GONE
        b.photoRateRow.visibility = if (st.photos.withScan) View.VISIBLE else View.GONE
        val triggerIds = listOf(R.id.triggerTime, R.id.triggerMotion, R.id.triggerBoth)
        b.photoTrigger.check(triggerIds[triggers.indexOf(st.photos.trigger).let { if (it < 0) 2 else it }])
        val rate = photoRates.indices.minBy { kotlin.math.abs(photoRates[it].first - st.photos.intervalS) }
        b.photoRate.check(listOf(R.id.rateFewer, R.id.rateNormal, R.id.rateMore)[rate])
        val size = objectSizes.indices.minBy { kotlin.math.abs(objectSizes[it] - st.volumeHeightMm) }
        b.objectSize.check(listOf(R.id.sizeSmall, R.id.sizeMedium, R.id.sizeLarge)[size])
        b.laserColour.check(listOf(R.id.laserRed, R.id.laserGreen, R.id.laserAuto)[laserColours.indexOf(st.laserColor).coerceAtLeast(0)])
    }

    /** Write the form into the settings the core and the photo trigger read, and open the scan. */
    private fun applySetup() {
        val trigger = triggers[listOf(R.id.triggerTime, R.id.triggerMotion, R.id.triggerBoth).indexOf(b.photoTrigger.checkedButtonId).coerceAtLeast(0)]
        val (interval, move, turn) = photoRates[listOf(R.id.rateFewer, R.id.rateNormal, R.id.rateMore).indexOf(b.photoRate.checkedButtonId).coerceAtLeast(0)]
        val height = objectSizes[listOf(R.id.sizeSmall, R.id.sizeMedium, R.id.sizeLarge).indexOf(b.objectSize.checkedButtonId).coerceAtLeast(0)]
        val laser = laserColours[listOf(R.id.laserRed, R.id.laserGreen, R.id.laserAuto).indexOf(b.laserColour.checkedButtonId).coerceAtLeast(0)]
        prefs().edit()
            .putBoolean("photos_with_scan", b.photosSwitch.isChecked)
            .putString("photo_trigger", trigger)
            .putString("photo_interval_s", fmt(interval))
            .putString("photo_move_mm", fmt(move))
            .putString("photo_turn_deg", fmt(turn))
            .putString("volume_height_mm", fmt(height))
            .putString("laser_color", laser)
            .apply()
        applySettingsLive()
        b.setupForm.tag = null
        launch.setupDone = true
    }

    private fun fmt(v: Double) = if (v == Math.rint(v)) v.toLong().toString() else v.toString()

    /** The photo trigger as the setup named it. */
    private fun triggerLabel(st: AppSettings) = getString(
        when (st.photos.trigger) {
            "interval" -> R.string.setup_trigger_time
            "motion" -> R.string.setup_trigger_motion
            else -> R.string.setup_trigger_both
        },
    ).lowercase(Locale.ROOT)

    // ── a PC reads and presses the screen (RemoteControl, docs/REMOTE.md) ────

    override fun remoteState(): JSONObject {
        val p = panel.state
        val actions = p?.actions.orEmpty().filter { it.id !in FINGERS_ONLY }.map { Triple(it.id, it.label, it.enabled) } + remoteExtras()
        return JSONObject()
            .put("in_front", lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED))
            .put("step", if (expert) mode.name.lowercase() else wizard.step.name.lowercase())
            .put("expert", expert)
            .put("title", p?.title).put("kicker", p?.kicker).put("body", p?.body).put("readout", p?.readout)
            .put("actions", JSONArray(actions.map { (id, label, enabled) -> JSONObject().put("id", id).put("label", label).put("enabled", enabled) }))
            .put("scanning", scanOn)
            .put("session", photoDir?.name ?: JSONObject.NULL)
            .put("engine", remote?.let { "${it.host}:${it.port}" } ?: "phone")
            .put("fps", fps.fps)
            .put("messages", messages)
            .put("numbers", processor.results.latest()?.numbers() ?: JSONObject.NULL)
    }

    /** What the screen offers besides the panel's buttons: the bar over the scan, the expert strip, a long press. */
    private fun remoteExtras(): List<Triple<String, String, Boolean>> = when {
        expert -> Mode.entries.map { Triple(MODE_ACTION + it.name.lowercase(), getString(modeLabel(it)), it != mode) } +
            listOfNotNull(Triple(PHOTO_NOW, getString(R.string.act_photo_now), true).takeIf { mode == Mode.SCAN && photoDir != null })
        wizard.step == Step.SCAN -> listOf(
            Triple("setup", getString(R.string.act_scan_setup), !scanOn && photoDir == null),
            Triple("recalibrate", getString(R.string.act_recalibrate), !scanOn),
        )
        else -> emptyList()
    }

    override fun remoteAct(action: String): String? {
        val (id, _, enabled) = (panel.state?.actions.orEmpty().map { Triple(it.id, it.label, it.enabled) } + remoteExtras())
            .firstOrNull { it.first == action && it.first !in FINGERS_ONLY }
            ?: return "$action is not on the screen now"
        if (!enabled) return "$action is not possible now"
        when {
            id == "setup" -> reopenSetup()
            // the questions these ask on the screen are the PC's to have asked
            id == "recalibrate" -> recalibrateNow()
            id == "discard" -> discardNow()
            // the setup is the settings as they are: the form knows only its presets
            id == "start_scanning" -> {
                b.setupForm.tag = null
                launch.setupDone = true
            }
            id == "export" -> exportPly(share = false)
            expert && id == PHOTO_NOW -> processor.command(Cmd.PHOTO_SNAP)
            id.startsWith(MODE_ACTION) -> setMode(Mode.valueOf(id.removePrefix(MODE_ACTION).uppercase()))
            else -> panel.press(id)
        }
        renderPanel()
        return null
    }

    override fun remoteSettingsChanged() {
        // the setup's form shows the settings anew
        b.setupForm.tag = null
        if (!lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED) || HostedService.active) return
        // as a visit to the Settings screen: the camera closes, and opens with what was chosen
        if (photoDir != null) processor.command(Cmd.CHECKPOINT)
        releaseCamera()
        startCamera()
    }

    /** The scan screen's reminder of the object size and laser its setup chose. */
    private fun objectLine(st: AppSettings): String {
        val size = if (st.volumeHeightMm > 0) "≤ %.0f mm".format(st.volumeHeightMm) else getString(R.string.setup_size_large).lowercase(Locale.ROOT)
        return getString(R.string.scan_object_line, size, st.laserColor)
    }

    private fun focusText(d: Float) = if (d > 0.01f) "%.1f D (%.0f cm)".format(d, 100f / d) else "infinity"

    private fun prefs() = PreferenceManager.getDefaultSharedPreferences(this)

    private fun confirmBoard() {
        val st = settings ?: return
        prefs().edit().putString("board_confirmed", st.board.key).apply()
        settings = AppSettings.load(this)
        launch.boardConfirmed = true
        renderPanel()
    }

    private fun chooseBoard() {
        val presets = AppSettings.BOARD_PRESETS
        val labels = presets.map { it.label } + getString(R.string.board_other)
        MaterialAlertDialogBuilder(this)
            .setTitle(R.string.board_pick)
            .setItems(labels.toTypedArray()) { _, i ->
                if (i < presets.size) {
                    AppSettings.saveBoard(this, presets[i].board)
                    applySettingsLive()
                    renderWizard()
                } else {
                    startActivity(Intent(this, SettingsActivity::class.java))
                }
            }
            .show()
    }

    /** Lock the lens at [diopters] (where autofocus settled, or where the camera was calibrated). */
    private fun lockFocus(diopters: Float) {
        // the Settings slider holds tenths up to 10 D; the lens may stop sooner
        val closest = ((info?.maxDiopters ?: 10f) * 10).toInt().coerceIn(0, 100)
        prefs().edit()
            .putBoolean("manual_focus", true)
            .putInt("focus_tenths", (diopters * 10).roundToInt().coerceIn(0, closest))
            .apply()
        applySettingsLive()
        // a new focus wants its calibration checked, and a plane fitted with it
        launch.focusLocked = true
        launch.cameraReady = false
        launch.planeReady = false
        renderPanel()
    }

    private fun unlockFocus() {
        prefs().edit().putBoolean("manual_focus", false).apply()
        applySettingsLive()
    }

    private fun ensureLaserOn() {
        if (laserEnabled()) return
        prefs().edit().putBoolean("laser_enabled", true).apply()
        applySettingsLive()
    }

    /** Start (a new session for the first start), pause or resume the scan. */
    private fun toggleScan() {
        if (scanOn) {
            processor.command(Cmd.SCAN_STOP)
            return
        }
        ensureLaserOn()
        if (photoDir != null) {
            processor.command(Cmd.SCAN_START)
            return
        }
        val inf = info ?: return
        // a fresh session starts from an empty cloud, unless it holds points no
        // session saved; the scan runs only once the session is there
        startPhotos(settings?.photos?.withScan == true && inf.stillSizes.isNotEmpty(), fresh = true) {
            processor.command(Cmd.SCAN_START)
        }
    }

    /** Close the session (the core stops the scan and writes its clouds) and copy it to Download. */
    private fun finishScan() {
        val dir = photoDir ?: return
        val finished = {
            endPhotos()
            copied = null
            exporting = dir
            copyNote = getString(R.string.done_saving)
            wizard.finished()
        }
        if (remote != null) {
            // the PC's engine wrote the session on the PC: the Saved step says where, once the PC has closed it
            stopOnPc(dir) { msg ->
                finished()
                savedOnPc(dir, msg)
                OpenSessions.closed(dir)
            }
            return
        }
        processor.command(Cmd.PHOTOS_STOP) {
            exportSession(dir)
            // the core has written the session's last files: only now is it closed
            OpenSessions.closed(dir)
        }
        finished()
    }

    /**
     * Phone-led: the PC's engine closes the scan session [dir]
     * (`PHOTOS_STOP`), and only once it says it has is the session over here
     * too ([then], with its answer). Refused (no connection to the PC), the
     * session stays open on the PC and so here, and the screen says to try
     * again. A session ended here meanwhile (another stop) hears nothing more.
     */
    private fun stopOnPc(dir: File, then: (String) -> Unit) {
        processor.command(Cmd.PHOTOS_STOP) { msg ->
            if (photoDir !== dir) return@command
            if (msg.startsWith(REFUSED)) {
                val text = getString(R.string.pc_stop_refused, msg.removePrefix(REFUSED).trim())
                status(text)
                Toast.makeText(this, text, Toast.LENGTH_LONG).show()
                renderPanel()
                return@command
            }
            then(msg)
        }
    }

    private fun discardScan() {
        MaterialAlertDialogBuilder(this)
            .setTitle(R.string.discard_title)
            .setMessage(R.string.discard_body)
            .setPositiveButton(R.string.act_discard) { _, _ -> discardNow() }
            .setNegativeButton(android.R.string.cancel, null)
            .show()
    }

    private fun discardNow() {
        val dir = photoDir
        // cleared first, so closing the session writes no cloud just to delete it
        processor.command(Cmd.CLOUD_CLEAR)
        if (dir != null && remote != null) {
            // the PC's engine holds the session: it is gone here only once it is closed there
            stopOnPc(dir) {
                endPhotos(discard = true)
                OpenSessions.forgotten(dir)
                renderWizard()
            }
            return
        }
        processor.command(Cmd.PHOTOS_STOP) {
            dir?.let {
                Thread {
                    it.deleteRecursively()
                    OpenSessions.forgotten(it)
                }.start()
            }
        }
        endPhotos(discard = true)
        renderWizard()
    }

    /** After a saved scan: the next one asks for its setup again; the calibration holds. */
    private fun newScan() {
        processor.command(Cmd.CLOUD_CLEAR)
        copied = null
        launch.setupDone = false
        wizard.newScan(currentReadiness())
    }

    private fun exportSession(dir: File) = Thread {
        val res = runCatching { SessionExport.copyToDownloads(this, dir) }
        runOnUiThread {
            // a later Finish owns the Saved step now
            if (isFinishing || isDestroyed || exporting != dir) return@runOnUiThread
            copied = res.getOrNull()
            copyNote = res.fold(
                { savedText(it) },
                // the core leaves no session behind when nothing was captured
                { if (dir.exists()) getString(R.string.done_failed, it.message, dir.absolutePath) else getString(R.string.done_empty) },
            )
            renderWizard()
        }
    }.start()

    /** The Saved step of a scan the PC's engine wrote: [answer] is its PHOTOS_STOP's, with the session's place on the PC. */
    private fun savedOnPc(dir: File, answer: String) {
        if (isFinishing || isDestroyed || exporting != dir) return
        copied = null
        copyNote = getString(R.string.done_on_pc, answer)
        renderWizard()
    }

    private fun savedText(c: SessionExport.Copied): String {
        val parts = listOfNotNull(
            SessionExport.SCAN_PLY.takeIf { it in c.names },
            "laser.ply".takeIf { it in c.names },
            if (c.photos > 0) resources.getQuantityString(R.plurals.photos, c.photos, c.photos) else null,
            "session.json".takeIf { it in c.names },
        )
        val raw = c.captures.joinToString("") { getString(R.string.done_raw, it) }
        return getString(R.string.done_body, c.relativeDir, parts.joinToString(", "), c.files) + raw
    }

    /** The core closed the session mid-scan; its files go to Download now, with a note. */
    private fun exportClosed(dir: File) = Thread {
        // the PC's engine keeps its session's files on the PC: the note says so
        if (remote != null) {
            runOnUiThread {
                if (isFinishing || isDestroyed) return@runOnUiThread
                val why = messages.optString("photos", "")
                Toast.makeText(this, getString(R.string.closed_on_pc) + if (why.isEmpty()) "" else "\n$why", Toast.LENGTH_LONG).show()
            }
            return@Thread
        }
        if (!dir.exists()) return@Thread
        val res = runCatching { SessionExport.copyToDownloads(this, dir) }
        runOnUiThread {
            if (isFinishing || isDestroyed) return@runOnUiThread
            val why = messages.optString("photos", "")
            val note = res.fold({ getString(R.string.closed_saved, it.relativeDir) }, { getString(R.string.closed_kept, dir.name) })
            Toast.makeText(this, if (why.isEmpty()) note else "$note\n$why", Toast.LENGTH_LONG).show()
        }
    }.start()

    /** Sessions that never reached Download (the app was killed, or a scan from before): copy them on a yes. */
    private fun offerPending() {
        if (pendingOffered) return
        pendingOffered = true
        val root = File(getExternalFilesDir(null), "sessions")
        val open = photoDir
        Thread {
            val pending = SessionExport.pending(root, open)
            if (pending.isEmpty()) return@Thread
            val latest = pending.last()
            runOnUiThread {
                if (isFinishing || isDestroyed) return@runOnUiThread
                MaterialAlertDialogBuilder(this)
                    .setTitle(R.string.pending_title)
                    .setMessage(getString(R.string.pending_body, pending.size, latest.name, SessionExport.photoCount(latest)))
                    .setPositiveButton(R.string.act_save_now) { _, _ -> copyPending(pending) }
                    .setNegativeButton(R.string.act_later, null)
                    .show()
            }
        }.start()
    }

    private fun copyPending(dirs: List<File>) = Thread {
        val ok = dirs.count { runCatching { SessionExport.copyToDownloads(this, it) }.onFailure { e -> Log.w(TAG, "copy ${it.name}", e) }.isSuccess }
        runOnUiThread { Toast.makeText(this, getString(R.string.pending_saved, ok), Toast.LENGTH_LONG).show() }
    }.start()

    private fun sharePly(uri: Uri) {
        val send = Intent(Intent.ACTION_SEND)
            .setType(PLY_MIME)
            .putExtra(Intent.EXTRA_STREAM, uri)
            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        startActivity(Intent.createChooser(send, getString(R.string.share_scan)))
    }

    // ── export and photo sessions ────────────────────────────────────────────

    /**
     * Copy an exported scan to Download/EasyScanner (our own MediaStore entry needs no
     * storage permission) and offer it to other apps; the original stays in the app's files.
     */
    private fun shareScan(file: File) = Thread {
        val values = ContentValues().apply {
            put(MediaStore.Downloads.DISPLAY_NAME, file.name)
            put(MediaStore.Downloads.MIME_TYPE, PLY_MIME)
            put(MediaStore.Downloads.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS + "/" + SessionExport.DOWNLOADS_DIR)
            put(MediaStore.Downloads.IS_PENDING, 1)
        }
        var uri: Uri? = null
        try {
            uri = contentResolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
                ?: throw IOException("MediaStore refused the entry")
            contentResolver.openOutputStream(uri)!!.use { out -> file.inputStream().use { it.copyTo(out) } }
            contentResolver.update(uri, ContentValues().apply { put(MediaStore.Downloads.IS_PENDING, 0) }, null, null)
        } catch (e: Exception) {
            Log.w(TAG, "copy to Downloads failed", e)
            uri?.let { contentResolver.delete(it, null, null) }
            uri = null
        }
        runOnUiThread {
            if (isFinishing || isDestroyed) return@runOnUiThread
            if (uri == null) {
                Toast.makeText(this, getString(R.string.scan_copy_failed), Toast.LENGTH_LONG).show()
                return@runOnUiThread
            }
            Toast.makeText(this, getString(R.string.scan_saved, "${SessionExport.DOWNLOADS_DIR}/${file.name}"), Toast.LENGTH_LONG).show()
            sharePly(uri)
        }
    }.start()

    /**
     * Open a scan session (`docs/SCAN_SESSION.md`) under the app's files and,
     * with [photos], add the still stream to the camera; without, the session
     * only keeps the scan. [fresh]: a new scan (see `engine.rs` PhotosStartArg);
     * [onOpen] runs once the core has opened it.
     */
    private fun startPhotos(photos: Boolean = true, fresh: Boolean = false, onOpen: () -> Unit = {}) {
        val inf = info ?: return
        if (photos && inf.stillSizes.isEmpty()) {
            onError(getString(R.string.photos_unavailable))
            return
        }
        val now = Date()
        val id = SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(now)
        val utc = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss'Z'", Locale.US)
            .apply { timeZone = TimeZone.getTimeZone("UTC") }.format(now)
        val root = File(getExternalFilesDir(null), "sessions")
        // the core refuses an existing directory: a second start within the same second gets a suffix
        val dir = generateSequence(1) { it + 1 }.map { File(root, if (it == 1) id else "$id-$it") }.first { !it.exists() }
        photoDir = dir
        OpenSessions.opened(dir)
        val serial = ++photoSerial
        val st = settings
        // with the engine on a PC, the PC writes the capture of the stream (docs/STREAM.md): none here
        if (st?.keepRaw == true && remote == null) {
            // ahead of PHOTOS_START: the engine's log opens before the session's first command
            capture = DeviceCapture.open(
                this, dir, camera, local!!, inf, mgr.getCameraCharacteristics(inf.id), st,
                camera.analysis ?: inf.analysisSizes.first(), imu.takeIf { st.imu.wanted }, photos,
            )
            if (capture == null) Toast.makeText(this, R.string.capture_failed, Toast.LENGTH_LONG).show()
        }
        if (photos) camera.setStills(inf.stillSizes)
        val arg = JSONObject().put("dir", dir.absolutePath).put("session_id", dir.name)
            .put("started_utc", utc).put("serial", serial).put("photos", photos).put("fresh", fresh)
        processor.command(Cmd.PHOTOS_START, arg.toString()) { msg ->
            renderPanel()
            // engine.rs open_photos: anything else is a refusal
            if (msg.startsWith("photos on")) {
                if (photoSerial == serial && photoDir != null) onOpen()
            } else if (photoSerial == serial && photoDir != null) {
                Toast.makeText(this, msg, Toast.LENGTH_LONG).show()
                OpenSessions.forgotten(dir)
                endPhotos(discard = true)
            }
        }
        renderPanel()
    }

    private fun stopPhotos() {
        val dir = photoDir
        if (dir != null && remote != null) {
            stopOnPc(dir) { msg ->
                endPhotos()
                OpenSessions.closed(dir)
                Toast.makeText(this, msg, Toast.LENGTH_LONG).show()
            }
            return
        }
        processor.command(Cmd.PHOTOS_STOP) { msg ->
            dir?.let { OpenSessions.closed(it) }
            renderPanel()
            Toast.makeText(this, msg, Toast.LENGTH_LONG).show()
        }
        endPhotos()
    }

    /**
     * Forget the session on this side and give the camera its still stream
     * back. Its device capture closes after what was posted to the engine
     * before this (the session's PHOTOS_STOP); [discard]: the session came to
     * nothing, and the capture is deleted.
     */
    private fun endPhotos(discard: Boolean = false) {
        photoDir = null
        capture?.let {
            capture = null
            it.close(local!!, discard)
        }
        camera.setStills(emptyList())
        renderPanel()
    }

    /** Delivered frame rate from sensor timestamps (smoothed). */
    private class FpsMeter {
        @Volatile var fps = 0.0
            private set
        private var last = 0L

        fun tick(ts: Long) {
            if (last != 0L && ts > last) {
                val inst = 1e9 / (ts - last)
                fps = if (fps == 0.0) inst else fps * 0.9 + inst * 0.1
            }
            last = ts
        }
    }

    private companion object {
        const val TAG = "EasyScanner"
        const val HUD_PERIOD_MS = 100L
        /** No registered PLY type; a generic one keeps MediaStore from renaming the file. */
        const val PLY_MIME = "application/octet-stream"
        val STEPS = listOf(Step.BOARD, Step.FOCUS, Step.CAMERA, Step.LASER, Step.SCAN)
        /** The panel's narrowest: its four buttons and the read-out's columns still fit. */
        const val PANEL_MIN_DP = 300
        /** The read-out's value column (the longest label is CALIBRATED). */
        const val KV_COLUMN = 11
        /** See [uiReview]. */
        const val EXTRA_UI_REVIEW = "ui_review"
        /** Buttons that open a dialog or a share sheet: a PC has the `board` and `set` calls, and the files, instead. */
        val FINGERS_ONLY = setOf("board_change", "share_ply")
        /** An expert tool of the strip, as an action for a PC: `mode_scan`. */
        const val MODE_ACTION = "mode_"
        const val PHOTO_NOW = "photo_now"
        /** Who this screen is to the camera's lease. */
        const val SCAN_SCREEN = "the scan screen"
        /** How a command's answer begins when the engine, or the way to a PC's, did not run it (`docs/STREAM.md`, COMMAND_ANSWER). */
        const val REFUSED = "refused:"
    }
}
