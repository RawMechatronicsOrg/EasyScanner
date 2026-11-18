package com.rawmechatronics.easyscanner

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.SurfaceTexture
import android.hardware.camera2.CameraManager
import android.net.ConnectivityManager
import android.net.Network
import android.net.NetworkCapabilities
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.view.TextureView
import android.view.View
import android.view.WindowManager
import android.widget.EditText
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.content.edit
import androidx.core.widget.doAfterTextChanged
import androidx.preference.PreferenceManager
import com.rawmechatronics.easyscanner.databinding.ActivitySweepBinding
import org.json.JSONObject
import java.io.File
import java.net.URL
import java.net.URLConnection
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/**
 * A laser sweep ([SweepRun], Orbiter `docs/SWEEP.md`), opened from the rig
 * screen with the rig it has connected: the camera's preview on the sweep's
 * profile, with a laser test to judge the exposure by; the plan, the camera
 * and the film settings, kept like the app's other settings; Start, Stop, and
 * what the sweep is doing while it runs.
 *
 * Whenever the screen stops being shown — back, home, another app, screen
 * off — a sweep under way ends: the spin is stopped and the laser and the
 * light are switched off ([RigClient.safeOff]), the film and the log are
 * closed, and what was recorded goes to the host like any session. The screen
 * stays on while it is shown: the phone sits on the arm.
 *
 * Threads: the sweep runs on a thread of its own; the laser test and the
 * light go to the rig on another; everything else is on the main thread.
 */
class SweepActivity : AppCompatActivity() {
    private lateinit var b: ActivitySweepBinding
    private val main = Handler(Looper.getMainLooper())
    private val commands: ExecutorService = Executors.newSingleThreadExecutor()
    private var client: RigClient? = null
    private var rigName = ""
    private var rigAddress = ""

    private var recorder: SweepRecorder? = null
    private var lenses: List<NodeLens> = emptyList()
    private var texture: SurfaceTexture? = null
    /** The sweep under way; null when none is. */
    @Volatile private var sweep: SweepRun? = null
    /** Between onStart and onStop. */
    private var shown = false
    private var screenStarted = false
    /** Switch-offs from leaving that are still running: the client is resumed once they are through. */
    private var leaving = 0
    private var laserTest = false
    private var uploadText: String? = null
    private var lastPlanFps = -1
    private var planned: String = ""
    /** The encoder a sweep at the frame rate typed would use has a constant-quality mode. */
    private var cqAvailable = false
    /** The rig answered `/health` and can sweep; until then, and on a rig that cannot, Start stays off. */
    private var rigReady = false
    /** Why the rig cannot sweep, or could not be asked. */
    private var rigProblem: String? = null

    private val askCamera = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) openCamera() else b.message.text = getString(R.string.need_camera)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        b = ActivitySweepBinding.inflate(layoutInflater)
        setContentView(b.root)
        supportActionBar?.setDisplayHomeAsUpEnabled(true)
        padBelowBars(b.root)
        // the phone sits on the arm: the screen going off would end the sweep
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        rigName = intent.getStringExtra(EXTRA_NAME).orEmpty()
        rigAddress = intent.getStringExtra(EXTRA_ADDRESS).orEmpty()
        @Suppress("DEPRECATION") // getParcelableExtra(String, Class) is API 33
        val network: Network? = intent.getParcelableExtra(EXTRA_NETWORK) ?: wifi()
        val p = PreferenceManager.getDefaultSharedPreferences(this)
        val owner = p.getString(KEY_OWNER, null) ?: ("es-" + java.util.UUID.randomUUID().toString().take(8)).also {
            p.edit { putString(KEY_OWNER, it) }
        }
        client = RigAddress.baseUrl(rigAddress)?.let { url ->
            val over: (URL) -> URLConnection = { u -> network?.openConnection(u) ?: u.openConnection() }
            RigClient(url, open = over, owner = owner, label = RigBody.safe("EasyScanner ${Build.MODEL}"))
        }

        load()
        for (field in fields()) field.doAfterTextChanged { settingsChanged() }
        b.light.setOnCheckedChangeListener { _, _ ->
            settingsChanged()
            // shown on the rig at once, so that the preview has the light the film will have
            if (sweep == null) rigCommand { it.setLight(lightChosen()) }
        }
        b.bitrateMode.setOnCheckedChangeListener { _, _ -> settingsChanged() }
        b.laserTest.setOnClickListener {
            if (sweep != null) return@setOnClickListener
            val on = !laserTest
            laserTest = on
            render()
            rigCommand { it.setLaser(on) }
        }
        b.cameraButton.setOnClickListener { chooseCamera() }
        b.startButton.setOnClickListener { start() }
        b.stopButton.setOnClickListener { stop() }
        b.preview.surfaceTextureListener = object : TextureView.SurfaceTextureListener {
            override fun onSurfaceTextureAvailable(st: SurfaceTexture, w: Int, h: Int) {
                texture = st
                if (shown) openCamera()
            }

            override fun onSurfaceTextureSizeChanged(st: SurfaceTexture, w: Int, h: Int) {}
            override fun onSurfaceTextureDestroyed(st: SurfaceTexture): Boolean {
                texture = null
                return true
            }

            override fun onSurfaceTextureUpdated(st: SurfaceTexture) {}
        }
    }

    override fun onStart() {
        super.onStart()
        // one master at a time: while the phone is the server's camera, the server drives the rig
        if (CaptureNodeService.active) {
            Toast.makeText(this, R.string.node_active, Toast.LENGTH_LONG).show()
            finish()
            return
        }
        screenStarted = true
        shown = true
        if (leaving == 0) client?.resume()
        lenses = try {
            NodeCameras.lenses(getSystemService(CameraManager::class.java))
        } catch (e: Exception) {
            emptyList()
        }
        Uploads.addListener(uploadsChanged)
        checkRig()
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            askCamera.launch(Manifest.permission.CAMERA)
        } else {
            openCamera()
        }
        main.post(tick)
    }

    override fun onStop() {
        super.onStop()
        if (!screenStarted) return
        screenStarted = false
        shown = false
        main.removeCallbacks(tick)
        Uploads.removeListener(uploadsChanged)
        laserTest = false
        val r = sweep
        // a sweep under way ends; its thread closes the film, then the camera goes (runEnded)
        r?.stop(getString(R.string.sweep_left))
        if (r == null) closeCamera()
        val c = client ?: return
        val app = applicationContext
        leaving++
        // not on the command thread: a laser test may be holding it, and this must not wait
        Thread({
            val failed = c.safeOff()
            main.post {
                leaving--
                if (shown && leaving == 0 && sweep == null) c.resume()
                if (failed.isNotEmpty()) Toast.makeText(app, getString(R.string.sweep_off_failed, failed.joinToString("; ")), Toast.LENGTH_LONG).show()
            }
        }, "sweep-off").start()
    }

    override fun onDestroy() {
        super.onDestroy()
        commands.shutdown()
    }

    override fun onSupportNavigateUp(): Boolean {
        finish()
        return true
    }

    @Suppress("DEPRECATION") // a look at what is there, once
    private fun wifi(): Network? {
        val cm = getSystemService(ConnectivityManager::class.java)
        return cm.allNetworks.firstOrNull { cm.getNetworkCapabilities(it)?.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) == true }
    }

    // ── the camera ──────────────────────────────────────────────────────────

    private fun chosenLens(): NodeLens? =
        NodeLens.choose(PreferenceManager.getDefaultSharedPreferences(this).getString(KEY_CAMERA, null), lenses)

    private fun openCamera() {
        if (!shown || recorder != null || sweep != null) return
        val st = texture ?: return
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) return
        val lens = chosenLens() ?: run {
            b.message.text = getString(R.string.no_camera)
            return
        }
        val rec = try {
            SweepRecorder(this, lens.id)
        } catch (e: Exception) {
            b.message.text = getString(R.string.node_camera_failed, e.message)
            return
        }
        recorder = rec
        lastPlanFps = -1
        // the sensor's picture upright on a phone held upright: its sides swap with a quarter turn
        val size = rec.previewSize
        val turned = rec.sensorOrientation % 180 != 0
        val lp = b.preview.layoutParams
        lp.width = lp.height * (if (turned) size.height else size.width) / (if (turned) size.width else size.height)
        b.preview.layoutParams = lp
        rec.open(st, settings() ?: SweepSettings())
    }

    private fun closeCamera() {
        recorder?.close()
        recorder = null
    }

    private fun chooseCamera() {
        if (sweep != null || lenses.isEmpty()) return
        val at = lenses.indexOf(chosenLens())
        AlertDialog.Builder(this)
            .setTitle(R.string.sweep_choose_camera)
            .setSingleChoiceItems(lenses.map { "${it.kind} (id ${it.id})" + (it.stillSize?.let { s -> " · ${s.first}×${s.second}" } ?: "") }.toTypedArray(), at) { dialog, which ->
                PreferenceManager.getDefaultSharedPreferences(this).edit { putString(KEY_CAMERA, lenses[which].id) }
                dialog.dismiss()
                closeCamera()
                openCamera()
                render()
            }
            .setNegativeButton(android.R.string.cancel, null)
            .show()
    }

    // ── settings ────────────────────────────────────────────────────────────

    private fun fields(): List<EditText> = listOf(
        b.ringsInput, b.speedInput, b.turnInput, b.exposureInput, b.isoInput, b.focusInput, b.fpsInput, b.bitrateInput, b.chunkInput,
    )

    private fun load() {
        val p = PreferenceManager.getDefaultSharedPreferences(this)
        val d = SweepSettings()
        fun put(field: EditText, key: String, default: String) = field.setText(p.getString(key, null) ?: default)
        put(b.ringsInput, "sweep_rings", SweepSettings.ringsText(d.ringsElDeg))
        put(b.speedInput, "sweep_speed_deg_s", SweepSettings.num(d.speedDegS))
        put(b.turnInput, "sweep_turn_deg", SweepSettings.num(d.turnDeg))
        put(b.exposureInput, "sweep_exposure_ms", SweepSettings.num(d.exposureNs / 1e6))
        put(b.isoInput, "sweep_iso", d.iso.toString())
        put(b.focusInput, "sweep_focus_diopters", SweepSettings.num(d.focusDiopters))
        put(b.fpsInput, "sweep_fps", d.fps.toString())
        put(b.bitrateInput, "sweep_bitrate_mbps", (d.bitrate / 1_000_000).toString())
        put(b.chunkInput, "sweep_chunk_s", SweepSettings.num(d.chunkS))
        b.bitrateMode.check(if (p.getString("sweep_bitrate_mode", d.bitrateMode) == SweepSettings.MODE_CQ) R.id.modeCq else R.id.modeVbr)
        b.light.check(
            when (RigLight.of(p.getString("sweep_light", d.light.wire))) {
                RigLight.CROSS -> R.id.lightCross
                RigLight.PARALLEL -> R.id.lightParallel
                RigLight.NEUTRAL -> R.id.lightNeutral
                else -> R.id.lightOff
            }
        )
    }

    private fun lightChosen() = when (b.light.checkedRadioButtonId) {
        R.id.lightCross -> RigLight.CROSS
        R.id.lightParallel -> RigLight.PARALLEL
        R.id.lightNeutral -> RigLight.NEUTRAL
        else -> RigLight.OFF
    }

    /** The settings as typed, or null — with the field marked when [mark] — when one is not a number. */
    private fun settings(mark: Boolean = true): SweepSettings? {
        fun dbl(f: EditText) = f.text.toString().trim().replace(',', '.').toDoubleOrNull()?.takeIf { !it.isNaN() && !it.isInfinite() }
        var ok = true
        fun <T> need(f: EditText, v: T?): T? {
            if (mark) f.error = if (v == null) getString(R.string.sweep_bad_setting, f.text) else null
            if (v == null) ok = false
            return v
        }
        val rings = need(b.ringsInput, SweepSettings.parseRings(b.ringsInput.text.toString()))
        val speed = need(b.speedInput, dbl(b.speedInput))
        val turn = need(b.turnInput, dbl(b.turnInput))
        val exposure = need(b.exposureInput, dbl(b.exposureInput))
        val iso = need(b.isoInput, b.isoInput.text.toString().trim().toIntOrNull())
        val focus = need(b.focusInput, dbl(b.focusInput))
        val fps = need(b.fpsInput, b.fpsInput.text.toString().trim().toIntOrNull())
        val bitrate = need(b.bitrateInput, dbl(b.bitrateInput))
        val chunk = need(b.chunkInput, dbl(b.chunkInput))
        if (!ok) return null
        return SweepSettings(
            ringsElDeg = rings!!, speedDegS = speed!!, turnDeg = turn!!, exposureNs = (exposure!! * 1e6).toLong(), iso = iso!!,
            focusDiopters = focus!!, fps = fps!!, bitrate = (bitrate!! * 1e6).toInt(),
            bitrateMode = if (b.bitrateMode.checkedRadioButtonId == R.id.modeCq) SweepSettings.MODE_CQ else SweepSettings.MODE_VBR,
            chunkS = chunk!!, light = lightChosen(),
        )
    }

    private fun save(s: SweepSettings) {
        PreferenceManager.getDefaultSharedPreferences(this).edit {
            putString("sweep_rings", SweepSettings.ringsText(s.ringsElDeg))
            putString("sweep_speed_deg_s", SweepSettings.num(s.speedDegS))
            putString("sweep_turn_deg", SweepSettings.num(s.turnDeg))
            putString("sweep_exposure_ms", SweepSettings.num(s.exposureNs / 1e6))
            putString("sweep_iso", s.iso.toString())
            putString("sweep_focus_diopters", SweepSettings.num(s.focusDiopters))
            putString("sweep_fps", s.fps.toString())
            putString("sweep_bitrate_mbps", SweepSettings.num(s.bitrate / 1e6))
            putString("sweep_bitrate_mode", s.bitrateMode)
            putString("sweep_chunk_s", SweepSettings.num(s.chunkS))
            putString("sweep_light", s.light.wire)
        }
    }

    /** A field changed: kept, and the preview takes the new exposure, sensitivity and focus at once. */
    private fun settingsChanged() {
        if (sweep != null) return
        val s = settings() ?: return
        save(s)
        recorder?.apply(s)
        render()
    }

    // ── the rig ─────────────────────────────────────────────────────────────

    /** A switch on the rig outside a sweep (the laser test, the light), one at a time; a failure is said. */
    private fun rigCommand(action: (RigClient) -> Unit) {
        val c = client ?: return
        commands.execute {
            val failed = try {
                action(c)
                null
            } catch (e: RigException) {
                if (e.kind == RigException.Kind.HELD) getString(R.string.rig_held, e.holder?.name.orEmpty()) else e.message
            }
            if (failed != null) main.post { b.message.text = failed }
        }
    }

    /** Asks the rig who it is and whether it logs its encoders: a rig without `GET /poses` is refused before anything starts. */
    private fun checkRig() {
        val c = client ?: return
        if (rigReady) return
        Thread({
            val problem = try {
                if (c.health().poses) null else SweepRun.NO_POSES
            } catch (e: RigException) {
                e.message ?: e.kind.name
            }
            main.post {
                rigReady = problem == null
                rigProblem = problem
                render()
            }
        }, "sweep-hello").start()
    }

    // ── the sweep ───────────────────────────────────────────────────────────

    private fun start() {
        val c = client ?: return
        if (sweep != null || leaving > 0) return
        val rec = recorder ?: return
        val s = settings() ?: return
        s.problems(c.limits).firstOrNull()?.let {
            b.message.text = it
            return
        }
        save(s)
        laserTest = false
        uploadText = null
        val root = File(getExternalFilesDir(null) ?: filesDir, "sessions")
        val app = applicationContext
        val r = SweepRun(c, rec, s, root, device(), object : SweepRun.Events {
            override fun opened(dir: File) = Uploads.opened(dir)
            override fun closed(file: File) = Uploads.kick(app)
            override fun ended(dir: File?, outcome: String, reason: String) {
                dir?.let { Uploads.closed(app, it) }
                main.post { runEnded(rec, outcome, reason) }
            }
        })
        sweep = r
        b.message.text = getString(R.string.sweep_starting)
        render()
        Thread({ r.run() }, "sweep").start()
    }

    private fun runEnded(rec: SweepRecorder, outcome: String, reason: String) {
        val r = sweep
        sweep = null
        b.message.text = listOfNotNull(
            when (outcome) {
                "done" -> getString(R.string.sweep_ended_done)
                "stopped" -> getString(R.string.sweep_ended_stopped, reason)
                else -> getString(R.string.sweep_ended_failed, reason)
            },
            r?.offFailures?.takeIf { it.isNotEmpty() }?.let { getString(R.string.sweep_off_failed, it.joinToString("; ")) },
            lensWarning(rec),
        ).joinToString("\n")
        if (r?.offFailures?.isNotEmpty() == true) Toast.makeText(applicationContext, b.message.text, Toast.LENGTH_LONG).show()
        // the screen was left meanwhile: the camera is through with the sweep and goes
        if (!shown && recorder === rec) closeCamera()
        else if (shown) {
            if (leaving == 0) client?.resume()
            // a camera lost during the sweep is opened again for the next one
            if (recorder === rec && rec.state == "error") {
                closeCamera()
                openCamera()
            }
        }
        render()
    }

    /** Stop: a sweep ends, and the rig halts what turns at once — also a move of the arm between two rings. */
    private fun stop() {
        val c = client ?: return
        laserTest = false
        val r = sweep
        r?.stop(getString(R.string.sweep_by_user))
        b.message.text = getString(if (r != null) R.string.sweep_stopping else R.string.rig_stopping)
        Thread({
            val text = try {
                c.stop()
                if (r == null) c.setLaser(false)
                null
            } catch (e: RigException) {
                getString(R.string.rig_stop_failed, e.message)
            }
            if (text != null) main.post { b.message.text = text }
        }, "sweep-stop").start()
        render()
    }

    /** The phone, for `session.json`. */
    private fun device(): JSONObject {
        val version = try {
            packageManager.getPackageInfo(packageName, 0).versionName
        } catch (e: PackageManager.NameNotFoundException) {
            null
        }
        return JSONObject()
            .put("manufacturer", Build.MANUFACTURER)
            .put("model", Build.MODEL)
            .put("android_sdk", Build.VERSION.SDK_INT)
            .put("app", "EasyScanner")
            .put("app_version", version ?: JSONObject.NULL)
    }

    // ── the screen ──────────────────────────────────────────────────────────

    private val uploadsChanged: () -> Unit = {
        val dir = sweep?.dir
        if (dir != null) {
            Thread {
                val st = UploadState.read(dir)
                main.post { uploadText = st?.let { getString(R.string.sweep_upload_files, it.sent, it.total) + (it.reason.takeIf { r -> r.isNotEmpty() }?.let { r -> " · $r" } ?: "") } }
            }.start()
        }
    }

    private val tick = object : Runnable {
        override fun run() {
            render()
            main.postDelayed(this, TICK_MS)
        }
    }

    /** The phone switched lens behind the logical camera while filming: the intrinsics are not those of every frame. */
    private fun lensWarning(rec: SweepRecorder?): String? =
        rec?.physicalIds?.takeIf { it.size > 1 }?.let { getString(R.string.sweep_lens_changed, it.joinToString(" → ")) }

    private fun angle(v: Double?) = v?.let { String.format(Locale.ROOT, "%.2f°", it) } ?: getString(R.string.sweep_angle_none)

    private fun render() {
        val r = sweep
        val rec = recorder
        val c = client
        b.rigInfo.text = if (c == null) getString(R.string.sweep_no_rig)
        else getString(R.string.sweep_rig, rigName, rigAddress) + (rigProblem?.let { "\n$it" } ?: "")

        // the camera: which, what the film would be, what the sensor reports now
        val lens = rec?.cameraId?.let { id -> lenses.firstOrNull { it.id == id } } ?: chosenLens()
        b.cameraButton.text = getString(R.string.sweep_camera, lens?.let { "${it.kind} (id ${it.id})" } ?: getString(R.string.no_camera))
        b.cameraButton.isEnabled = r == null && lenses.size > 1
        val s = settings(mark = false)
        if (rec != null && s != null && s.fps != lastPlanFps && r == null) {
            // what the encoder would make of it, and whether it has a constant-quality mode: looked up when the rate changes
            lastPlanFps = s.fps
            planned = rec.planned(s.fps)?.let { (mime, size) -> getString(R.string.sweep_video_plan, size.first, size.second, mime.removePrefix("video/")) }
                ?: getString(R.string.sweep_video_none)
            cqAvailable = rec.cqAvailable(s.fps)
            if (!cqAvailable && b.modeCq.isChecked) b.bitrateMode.check(R.id.modeVbr)
        }
        val video = r?.video
        val head = if (video != null) "${video.size.first}×${video.size.second} ${video.codec.removePrefix("video/")} · ${video.encoder} · ${video.bitrate / 1_000_000} Mbit/s ${video.bitrateMode}"
        else listOfNotNull(planned.ifEmpty { null }, rec?.problem).joinToString(" · ")
        val now = rec?.reported()?.let { (e, iso, focus) ->
            getString(R.string.sweep_camera_now, (e ?: 0L) / 1e6, iso?.toString() ?: "?", focus?.let { String.format(Locale.ROOT, "%.2f", it) } ?: "?")
        } ?: getString(R.string.sweep_camera_waiting)
        b.cameraInfo.text = getString(R.string.sweep_camera_info, head, now)

        if (r != null) {
            val delay = r.lastDelayNs?.let { String.format(Locale.ROOT, "%.1f ms", it / 1e6) } ?: getString(R.string.sweep_angle_none)
            val errors = listOfNotNull(r.rigError, rec?.failure, lensWarning(rec)).joinToString("\n")
            b.progress.text = getString(
                R.string.sweep_progress, r.phase, r.ring, r.settings.ringsElDeg.size, r.turnedDeg, SweepSettings.num(r.settings.turnDeg),
                angle(r.azDeg), angle(r.elDeg), rec?.frames ?: 0, rec?.chunks ?: 0, r.segments,
                uploadText ?: getString(R.string.sweep_upload_none), delay,
            ) + if (errors.isEmpty()) "" else "\n$errors"
        } else {
            b.progress.text = getString(R.string.sweep_idle)
        }

        val idle = r == null
        for (f in fields()) f.isEnabled = idle
        for (i in 0 until b.light.childCount) b.light.getChildAt(i).isEnabled = idle
        b.modeVbr.isEnabled = idle
        b.modeCq.isEnabled = idle && cqAvailable
        b.startButton.isEnabled = idle && c != null && rigReady && rec != null && rec.filmRefusal == null && leaving == 0 && s != null
        b.laserTest.isEnabled = idle && c != null
        b.laserTest.text = getString(if (laserTest) R.string.sweep_laser_test_on else R.string.sweep_laser_test_off)
        // the laser as the rig last reported it during a sweep, else the test's
        val laserOn = if (r != null) (r.flags ?: 0) and 1 != 0 else laserTest
        b.laserBanner.visibility = if (laserOn) View.VISIBLE else View.GONE
    }

    companion object {
        const val EXTRA_NAME = "rig_name"
        const val EXTRA_ADDRESS = "rig_address"
        const val EXTRA_NETWORK = "rig_network"
        /** The same install id as the rig screen's: the lease is this phone's either way. */
        private const val KEY_OWNER = "rig_owner_id"
        private const val KEY_CAMERA = "sweep_camera_id"
        private const val TICK_MS = 250L
    }
}
