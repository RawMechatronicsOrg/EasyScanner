package com.rawmechatronics.easyscanner

import android.content.Context
import android.content.Intent
import android.content.res.ColorStateList
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.net.ConnectivityManager
import android.net.Network
import android.net.NetworkCapabilities
import android.net.NetworkRequest
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.view.View
import android.widget.Button
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.preference.PreferenceManager
import com.google.android.material.button.MaterialButton
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import com.rawmechatronics.easyscanner.databinding.ActivityRigBinding
import java.net.URL
import java.net.URLConnection
import java.util.UUID
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.ScheduledExecutorService
import java.util.concurrent.TimeUnit
import kotlin.math.abs

/**
 * The Orbiter rig, driven by hand: find it, see its state, jog both axes,
 * switch motors, lights and the laser, and set the arm's elevation zero from
 * this phone's tilt. Reached from Settings; the scan screens know nothing of it.
 *
 * The rig may be driven from a browser on the Orbiter server at the same
 * time. Whenever the screen stops being shown — back, home, another app,
 * screen off — the laser and the light are switched off and a move this
 * phone started is stopped; motion started elsewhere is left alone
 * ([RigClient.safeOff]). A process that dies cannot do that. The screen shows
 * who holds the rig's control lease and can take it over when asked to;
 * driving by hand does not claim it.
 *
 * Threads: the rig is polled on one thread and commanded on another, so the
 * angles stay live during a move; Stop has a thread of its own and never
 * waits for either. Everything else, including all state below, is on the
 * main thread.
 */
class RigActivity : AppCompatActivity(), SensorEventListener {
    /** The rig being talked to. [verified] once `/health` showed an Orbiter rig there: only then is anything sent to it. */
    private class Rig(val name: String, val address: String, var network: Network?, val client: RigClient) {
        @Volatile var verified = false
        /** The board's MAC address: which rig this is, whatever answers at its address later. */
        var mac: String? = null
        /** Switch-offs on leaving that have not finished yet. */
        var leaving = 0
        var about = ""
        var failure: String? = null
    }

    private lateinit var b: ActivityRigBinding
    private val main = Handler(Looper.getMainLooper())
    private val commands: ExecutorService = Executors.newSingleThreadExecutor()
    private var poller: ScheduledExecutorService? = null
    private lateinit var discovery: RigDiscovery
    private lateinit var sensors: SensorManager
    private lateinit var connectivity: ConnectivityManager

    @Volatile private var rig: Rig? = null
    /** The rig being asked who it is; it becomes [rig] when it has answered. */
    private var candidate: Rig? = null
    /** This install in the rig's control lease. */
    private var ownerId = ""
    private var ownerLabel = ""
    @Volatile private var lastRenewMs = 0L
    /** The Wi-Fi network, to send requests over it even when it has no internet. */
    @Volatile private var wifi: Network? = null
    private var state: RigState? = null
    private var online = false
    private var lostWhy = ""
    private var busy = false
    private var found: List<FoundRig> = emptyList()
    private var listed: List<FoundRig>? = null
    /** Addresses that did not turn out to be a rig since the screen came up; the search does not try them again by itself. */
    private val failedAddresses = HashSet<String>()
    private var shown = false
    /** Why the search is not running, and why the address from Settings was not used. */
    private var searchError: String? = null
    private var addressError: String? = null
    private var leftReport: String? = null

    private var manualAddress = ""
    private var lastName: String? = null
    private var lastAddress: String? = null
    private var mountPitchDeg = 0.0

    private val tilt = TiltAverager()
    private var gravitySensor: Sensor? = null
    private var lastEventNs = 0L
    private var lastEventAtNs = 0L
    private var tiltNow: Tilt? = null
    private lateinit var plainTint: ColorStateList

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        b = ActivityRigBinding.inflate(layoutInflater)
        setContentView(b.root)
        supportActionBar?.setDisplayHomeAsUpEnabled(true)
        padBelowBars(b.root)
        plainTint = b.azMinus.backgroundTintList ?: ColorStateList.valueOf(0xFF3F3F46.toInt())

        sensors = getSystemService(SensorManager::class.java)
        connectivity = getSystemService(ConnectivityManager::class.java)
        // the fused gravity sensor where there is one, else the accelerometer; the window average is the low-pass for both
        gravitySensor = sensors.getDefaultSensor(Sensor.TYPE_GRAVITY) ?: sensors.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
        discovery = RigDiscovery(
            this,
            onChange = { rigs ->
                found = rigs
                connectToFound()
                render()
            },
            onError = { why ->
                searchError = getString(R.string.rig_search_failed, why)
                render()
            },
        )

        b.azMinus.setOnClickListener { jogAzimuth(-1) }
        b.azPlus.setOnClickListener { jogAzimuth(+1) }
        b.elDown.setOnClickListener { jogElevation(-1) }
        b.elUp.setOnClickListener { jogElevation(+1) }
        b.motorsButton.setOnClickListener {
            val on = state?.motorsEnabled != true
            command(getString(if (on) R.string.rig_do_motors_on else R.string.rig_do_motors_off), evenWhenBusy = !on) { it.setMotors(on); null }
        }
        for ((button, mode) in lightButtons()) {
            button.setOnClickListener {
                command(getString(R.string.rig_do_light, mode.wire), evenWhenBusy = mode == RigLight.OFF) { it.setLight(mode); null }
            }
        }
        b.laserButton.setOnClickListener {
            val on = state?.laser != true
            command(getString(if (on) R.string.rig_do_laser_on else R.string.rig_do_laser_off), evenWhenBusy = !on) { it.setLaser(on); null }
        }
        b.levelButton.setOnClickListener { planLevel() }
        b.sweepButton.setOnClickListener { openSweep() }
        b.stopButton.setOnClickListener { stop() }
        b.controlButton.setOnClickListener { takeOrRelease() }

        val p = PreferenceManager.getDefaultSharedPreferences(this)
        ownerId = p.getString(KEY_OWNER, null) ?: ("es-" + UUID.randomUUID().toString().take(8)).also {
            p.edit().putString(KEY_OWNER, it).apply()
        }
        ownerLabel = RigBody.safe("EasyScanner ${Build.MODEL}")
    }

    /** [onStart] ran through: there is something for [onStop] to undo. */
    private var screenStarted = false

    override fun onStart() {
        super.onStart()
        // one master at a time: while the phone is the server's camera, the server drives the rig
        if (CaptureNodeService.active) {
            Toast.makeText(this, R.string.node_active, Toast.LENGTH_LONG).show()
            startActivity(Intent(this, CaptureNodeActivity::class.java))
            finish()
            // nothing is searched, polled or sent: not a request reaches the rig the server is driving
            return
        }
        screenStarted = true
        val p = PreferenceManager.getDefaultSharedPreferences(this)
        manualAddress = p.getString("rig_address", "")?.trim().orEmpty()
        lastName = p.getString(KEY_LAST_NAME, null)
        lastAddress = p.getString(KEY_LAST_ADDRESS, null)
        mountPitchDeg = (p.getString("rig_mount_pitch_deg", "0")?.trim()?.replace(',', '.')?.toDoubleOrNull() ?: 0.0)
            .coerceIn(-MAX_MOUNT_PITCH_DEG, MAX_MOUNT_PITCH_DEG)

        shown = true
        leftReport?.let { b.message.text = it }
        leftReport = null
        failedAddresses.clear()
        // while a switch-off from leaving is still running, it resumes the client when it is through
        rig?.let { if (it.leaving == 0) it.client.resume() }

        watchWifi()
        gravitySensor?.let { sensors.registerListener(this, it, SensorManager.SENSOR_DELAY_GAME) }
        main.post(tiltTick)
        searchError = null
        addressError = null
        discovery.start()
        poller = Executors.newSingleThreadScheduledExecutor().also {
            it.scheduleWithFixedDelay({ poll() }, 0, POLL_MS, TimeUnit.MILLISECONDS)
        }

        // the address typed in Settings is the user's word; else the rig of last time; else whatever the search finds
        val current = rig?.takeIf { it.verified }
        val last = lastAddress
        when {
            current != null && (manualAddress.isEmpty() || current.address == manualAddress) -> Unit
            manualAddress.isNotEmpty() -> connect(getString(R.string.rig_manual), manualAddress)
            last != null -> connect(lastName ?: getString(R.string.rig_remembered), last)
        }
        render()
    }

    override fun onStop() {
        super.onStop()
        // sent away in onStart: nothing was started, and the rig is not told to stop
        if (!screenStarted) return
        screenStarted = false
        shown = false
        poller?.shutdownNow()
        poller = null
        discovery.stop()
        found = emptyList()
        sensors.unregisterListener(this)
        main.removeCallbacks(tiltTick)
        tilt.clear()
        tiltNow = null
        connectivity.unregisterNetworkCallback(wifiCallback)

        rig?.let { leave(it) }
    }

    /**
     * Motion stopped, laser off, light off — when the screen is left, and when
     * another rig is taken. A failure is said at once, in a toast that
     * outlives the screen: after Back there is no screen to come back to.
     */
    private fun leave(r: Rig) {
        if (!r.verified) return
        val app = applicationContext
        // from this line on the client switches nothing on, whatever command is still on its way
        r.client.leave()
        r.leaving++
        // not on the command thread: a move may be holding it, and this must not wait
        Thread({
            val failed = r.client.safeOff()
            main.post {
                r.leaving--
                if (shown && rig === r && r.leaving == 0) r.client.resume()
                val report = if (failed.isEmpty()) getString(R.string.rig_left_ok)
                else getString(R.string.rig_left_failed, failed.joinToString("; "))
                if (failed.isNotEmpty()) Toast.makeText(app, report, Toast.LENGTH_LONG).show()
                // on the screen when it is this rig's again; kept for the return when it is not shown now
                if (rig === r) {
                    if (shown) b.message.text = report else leftReport = report
                }
            }
        }, "rig-off").start()
    }

    override fun onDestroy() {
        super.onDestroy()
        commands.shutdown()
    }

    override fun onSupportNavigateUp(): Boolean {
        finish()
        return true
    }

    // ── the network ─────────────────────────────────────────────────────────

    private val wifiCallback = object : ConnectivityManager.NetworkCallback() {
        override fun onAvailable(network: Network) {
            wifi = network
            // A rig is tied to the Wi-Fi network it was verified on. On another one the same
            // address may be another device: it is asked who it is again before anything is sent.
            main.post {
                val r = rig
                if (shown && r != null && r.network != network) connect(r.name, r.address)
            }
        }

        override fun onLost(network: Network) {
            if (wifi == network) wifi = null
        }
    }

    /**
     * Keeps [wifi] at the Wi-Fi network. The rig's own access point has no
     * internet; Android then keeps mobile data as the default network and
     * would send the requests there. A rig's requests stay on the network it
     * was verified on ([Rig.network]); when that network goes they fail.
     */
    private fun watchWifi() {
        @Suppress("DEPRECATION") // the callback below reports the same, but only after the first request may have gone out
        wifi = connectivity.allNetworks.firstOrNull {
            connectivity.getNetworkCapabilities(it)?.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) == true
        }
        val request = NetworkRequest.Builder()
            .addTransportType(NetworkCapabilities.TRANSPORT_WIFI)
            .removeCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET)
            .build()
        connectivity.registerNetworkCallback(request, wifiCallback)
    }

    private fun connect(name: String, address: String) {
        // while the phone is the server's camera the server is the rig's master: nothing is sent from here
        if (CaptureNodeService.active) return
        val url = RigAddress.baseUrl(address)
        val current = rig
        // The rig in use, asked again who it is after a change of network, stays in use until
        // the answer is in — Stop above all must not wait for it. Another rig is left first.
        val again = url != null && current != null && current.verified && current.address == address
        if (current != null && !again) leave(current)
        if (url == null) {
            rig = null
            candidate = null
            state = null
            addressError = getString(R.string.rig_bad_address, address)
            connectToFound()
            render()
            return
        }
        val network = wifi
        val over: (URL) -> URLConnection = { u -> network?.openConnection(u) ?: u.openConnection() }
        // the one asked who it is; for the rig in use it is only a probe, and the rig's own
        // client — which knows the move it started and a lease it holds — moves over afterwards
        val r = Rig(name, address, network, RigClient(url, open = over, owner = ownerId, label = ownerLabel))
        candidate = r
        if (!again) {
            rig = r
            state = null
            online = false
        }
        render()
        // on a thread of its own: the command thread may be waiting out a move
        Thread({
            try {
                val h = r.client.health()
                val s = r.client.state()
                main.post {
                    if (candidate !== r) return@post
                    candidate = null
                    val about = listOfNotNull(h.firmware?.let { "firmware $it" }, h.apiVersion?.let { "API $it" }, h.board, h.wifiMode)
                        .joinToString(", ").let { if (it.isEmpty()) "" else " ($it)" }
                    var carriedOn = false
                    if (again && rig === current) {
                        if (current.mac == null || h.mac == null || current.mac == h.mac) {
                            // the same rig on the new network: its client carries on there
                            current.client.rebind(over)
                            current.network = network
                            current.about = about
                            carriedOn = true
                            // left meanwhile: the switch-offs went out over the network that is gone
                            if (!shown) leave(current)
                        } else {
                            // another rig answers at this address now (two rigs on their own access
                            // points share one): what is known of the first is not true of this one
                            leave(current)
                        }
                    }
                    if (!carriedOn) {
                        r.verified = true
                        r.about = about
                        r.mac = h.mac
                        rig = r
                        PreferenceManager.getDefaultSharedPreferences(this).edit()
                            .putString(KEY_LAST_NAME, name).putString(KEY_LAST_ADDRESS, address).apply()
                    }
                    state = s
                    online = true
                    render()
                }
            } catch (e: RigException) {
                main.post {
                    if (candidate !== r) return@post
                    candidate = null
                    // what no longer answers as the rig it was is not used any more
                    if (again && rig === current) leave(current)
                    r.failure = e.message
                    rig = r
                    state = null
                    online = false
                    failedAddresses += r.address
                    connectToFound()
                    render()
                }
            }
        }, "rig-hello").start()
    }

    /** With no rig connected and none being tried, takes one the search found: the rig of last time first. */
    private fun connectToFound() {
        val current = rig
        if (candidate != null || (current != null && current.failure == null)) return
        val next = found.filter { it.address !in failedAddresses }.let { rigs -> rigs.firstOrNull { it.name == lastName } ?: rigs.firstOrNull() }
            ?: return
        connect(next.name, next.address)
    }

    private fun poll() {
        val r = rig?.takeIf { it.verified } ?: return
        // a lease this phone took over is kept alive for as long as the screen is shown
        if (r.client.holdsLease && SystemClock.elapsedRealtime() - lastRenewMs >= LEASE_RENEW_MS) {
            try {
                r.client.renew()
                lastRenewMs = SystemClock.elapsedRealtime()
            } catch (e: RigException) {
                if (e.kind == RigException.Kind.HELD) {
                    main.post { if (rig === r) b.message.text = getString(R.string.rig_control_lost, e.holder?.name.orEmpty()) }
                }
            }
        }
        try {
            val s = r.client.state()
            main.post {
                if (rig !== r) return@post
                state = s
                online = true
                render()
            }
        } catch (e: RigException) {
            main.post {
                if (rig !== r) return@post
                online = false
                lostWhy = e.message.orEmpty()
                render()
            }
        }
    }

    // ── commands ────────────────────────────────────────────────────────────

    /**
     * Runs [action] against the rig off the main thread; its text, or "done",
     * becomes the message. One command at a time — except a switch-off
     * ([evenWhenBusy]), which gets a thread of its own like Stop.
     */
    private fun command(what: String, evenWhenBusy: Boolean = false, action: (RigClient) -> String?) {
        val r = rig?.takeIf { it.verified }
        if (r == null || (busy && !evenWhenBusy)) return
        val counted = !busy
        if (counted) busy = true
        b.message.text = getString(R.string.rig_doing, what)
        render()
        val work = Runnable {
            val result = try {
                action(r.client)
            } catch (e: RigException) {
                // not a fault of the rig: somebody else is driving, and the screen says who
                if (e.kind == RigException.Kind.HELD) getString(R.string.rig_held, e.holder?.name.orEmpty()) else e.message
            }
            main.post {
                if (counted) busy = false
                if (rig === r) {
                    b.message.text = if (result == null) getString(R.string.rig_done, what) else getString(R.string.rig_failed, what, result)
                }
                render()
            }
        }
        if (counted) commands.execute(work) else Thread(work, "rig-off-now").start()
    }

    private fun stepDeg() = when (b.jogStep.checkedRadioButtonId) {
        R.id.step1 -> 1.0
        R.id.step15 -> 15.0
        else -> 5.0
    }

    private fun jogAzimuth(direction: Int) {
        val s = state ?: return
        val target = RigLevel.wrap360(s.azimuthDeg + direction * stepDeg())
        // read now, at the tap: a Stop pressed before the move is sent stops it too
        val mark = rig?.client?.stopMark() ?: return
        command(getString(R.string.rig_do_az, target)) { describe(it.move(azimuthDeg = target, since = mark)) }
    }

    private fun jogElevation(direction: Int) {
        val s = state ?: return
        val limits = rig?.client?.limits ?: return
        val target = limits.jog(s.elevationDeg, direction * stepDeg())
        if (target == null) {
            b.message.text = if (limits.contains(s.elevationDeg)) getString(R.string.rig_at_limit, limits.minDeg, limits.maxDeg)
            else getString(R.string.rig_outside_travel, s.elevationDeg, limits.minDeg, limits.maxDeg)
            return
        }
        val mark = rig?.client?.stopMark() ?: return
        command(getString(R.string.rig_do_el, target)) { describe(it.move(elevationDeg = target, since = mark)) }
    }

    private fun describe(out: MoveOutcome): String = when (out) {
        is MoveOutcome.Done -> getString(R.string.rig_move_done, out.state.azimuthDeg, out.state.elevationDeg)
        is MoveOutcome.Failed -> getString(R.string.rig_move_failed, out.reason)
        is MoveOutcome.TimedOut -> getString(if (out.byRig) R.string.rig_move_timeout_rig else R.string.rig_move_timeout_app)
        MoveOutcome.Busy -> getString(R.string.rig_move_busy)
        MoveOutcome.Stopped -> getString(R.string.rig_move_stopped)
        is MoveOutcome.OutOfRange -> getString(R.string.rig_move_out_of_range, out.elevationDeg, out.limits.minDeg, out.limits.maxDeg)
    }

    private fun stop() {
        val r = rig?.takeIf { it.verified }
        if (r == null) {
            b.message.text = getString(R.string.rig_none)
            return
        }
        b.message.text = getString(R.string.rig_stopping)
        Thread({
            val text = try {
                // what it says follows what was done: the rig's own stop holds the axes, the old way may free them
                getString(if (r.client.stop()) R.string.rig_stopped else R.string.rig_stopped_cut)
            } catch (e: RigException) {
                getString(R.string.rig_stop_failed, e.message)
            }
            main.post { b.message.text = text }
        }, "rig-stop").start()
    }

    /**
     * The laser sweep, with the rig this screen has connected and the network
     * it answers on. Leaving this screen for it switches the laser and the
     * light off as any leaving does; the sweep screen drives the rig from then on.
     */
    private fun openSweep() {
        val r = rig?.takeIf { it.verified } ?: return
        startActivity(Intent(this, SweepActivity::class.java).apply {
            putExtra(SweepActivity.EXTRA_NAME, r.name)
            putExtra(SweepActivity.EXTRA_ADDRESS, r.address)
            r.network?.let { putExtra(SweepActivity.EXTRA_NETWORK, it) }
        })
    }

    // ── who drives ──────────────────────────────────────────────────────────

    /** The button under the lease line: give the lease back when it is this phone's, else take it — asked first. */
    private fun takeOrRelease() {
        val holder = state?.control ?: return
        if (holder.owner == ownerId) {
            command(getString(R.string.rig_do_release)) { it.release(); null }
            return
        }
        MaterialAlertDialogBuilder(this)
            .setTitle(R.string.rig_take_over_title)
            .setMessage(getString(R.string.rig_take_over_body, holder.name))
            .setNegativeButton(android.R.string.cancel, null)
            .setPositiveButton(R.string.rig_take_over) { _, _ ->
                command(getString(R.string.rig_do_take_over)) {
                    it.claim(force = true)
                    lastRenewMs = SystemClock.elapsedRealtime()
                    null
                }
            }
            .show()
    }

    // ── levelling ───────────────────────────────────────────────────────────

    /** The arm's elevation as the phone measures it now, or null while the phone is not at rest. */
    private fun steadyArmElevation(): Double? =
        tiltNow?.takeIf { it.steady }?.let { RigLevel.armElevation(it.elevationDeg, mountPitchDeg) }

    private fun planLevel() {
        val r = rig?.takeIf { it.verified }
        if (r == null || busy) return
        val target = steadyArmElevation()
        if (target == null) {
            b.message.text = getString(R.string.rig_level_hold_still)
            return
        }
        busy = true
        b.message.text = getString(R.string.rig_doing, getString(R.string.rig_level_reading))
        render()
        commands.execute {
            val plan = try {
                r.client.planElevationZero(target)
            } catch (e: RigException) {
                main.post {
                    busy = false
                    if (rig === r) b.message.text = getString(R.string.rig_failed, getString(R.string.rig_level_reading), e.message)
                    render()
                }
                return@execute
            }
            main.post {
                busy = false
                b.message.text = ""
                render()
                if (rig === r && !isFinishing && !isDestroyed) confirmLevel(r, plan)
            }
        }
    }

    private fun confirmLevel(r: Rig, shown: ZeroPlan) {
        MaterialAlertDialogBuilder(this)
            .setTitle(R.string.rig_level_title)
            .setMessage(
                getString(
                    R.string.rig_level_confirm,
                    shown.rigElevationDeg, shown.targetElevationDeg, shown.oldZeroRawDeg, shown.newZeroRawDeg, shown.changeDeg,
                )
            )
            .setNegativeButton(android.R.string.cancel, null)
            .setPositiveButton(R.string.rig_level_write) { _, _ -> if (rig === r) writeLevel(shown) }
            .show()
    }

    /** Works the zero out again at the moment of writing; what was confirmed must still hold. */
    private fun writeLevel(shown: ZeroPlan) {
        val target = steadyArmElevation()
        if (target == null) {
            b.message.text = getString(R.string.rig_level_hold_still)
            return
        }
        command(getString(R.string.rig_level_writing)) { client ->
            val plan = client.planElevationZero(target)
            if (abs(RigLevel.wrap180(plan.newZeroRawDeg - shown.newZeroRawDeg)) > LEVEL_AGREE_DEG) {
                return@command getString(R.string.rig_level_changed)
            }
            val after = client.applyElevationZero(plan)
            getString(
                R.string.rig_level_done,
                plan.newZeroRawDeg, after.elevationDeg, target, RigLevel.wrap180(after.elevationDeg - target),
            )
        }
    }

    override fun onSensorChanged(event: SensorEvent) {
        tilt.add(event.timestamp, event.values[0].toDouble(), event.values[1].toDouble(), event.values[2].toDouble())
        lastEventNs = event.timestamp
        lastEventAtNs = SystemClock.elapsedRealtimeNanos()
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}

    private val tiltTick = object : Runnable {
        override fun run() {
            // event timestamps have their own epoch on some phones: "now" on that clock is the last event plus the time since
            tiltNow = tilt.reading(lastEventNs + (SystemClock.elapsedRealtimeNanos() - lastEventAtNs))
            renderLevel()
            main.postDelayed(this, TILT_TICK_MS)
        }
    }

    // ── the screen ──────────────────────────────────────────────────────────

    private fun lightButtons() = listOf(
        b.lightOff to RigLight.OFF, b.lightCross to RigLight.CROSS,
        b.lightParallel to RigLight.PARALLEL, b.lightNeutral to RigLight.NEUTRAL,
    )

    private fun tint(button: Button, color: Int?) {
        button.backgroundTintList = if (color == null) plainTint else ColorStateList.valueOf(color)
    }

    private fun render() {
        val r = rig
        val s = state
        val live = r != null && r.verified && online && s != null

        b.status.text = when {
            r == null -> listOfNotNull(addressError, searchError ?: getString(R.string.rig_searching)).joinToString("\n")
            r.failure != null -> getString(R.string.rig_connect_failed, r.name, r.address, r.failure)
            !r.verified -> getString(R.string.rig_connecting, r.name, r.address)
            online -> getString(R.string.rig_connected, r.name, r.address, r.about)
            else -> getString(R.string.rig_lost, r.name, r.address, lostWhy)
        }

        // the rigs the search sees, other than the one in use; rebuilt only when they change, not under a finger
        val others = found.filter { it.address != r?.address || r?.failure != null }
        if (others != listed) {
            listed = others
            b.rigList.removeAllViews()
            for (f in others) {
                b.rigList.addView(MaterialButton(this).apply {
                    text = getString(R.string.rig_found, f.name, f.address)
                    isAllCaps = false
                    setOnClickListener { connect(f.name, f.address) }
                })
            }
        }

        val onOff = { v: Boolean? -> getString(if (v == null) R.string.rig_unknown else if (v) R.string.rig_on else R.string.rig_off) }
        if (live) {
            b.position.text = getString(R.string.rig_position, s.azimuthDeg, s.elevationDeg)
            b.rigFlags.text = getString(R.string.rig_flags, s.state, onOff(s.motorsEnabled), s.light ?: getString(R.string.rig_unknown), onOff(s.laser))
        } else {
            b.position.text = getString(R.string.rig_position_none)
            b.rigFlags.text = ""
        }

        // who holds the rig's control lease; nothing on a free rig and on firmware without one
        val holder = s?.control?.takeIf { live }
        b.controlInfo.visibility = if (holder == null) View.GONE else View.VISIBLE
        b.controlButton.visibility = b.controlInfo.visibility
        if (holder != null) {
            val mine = holder.owner == ownerId
            b.controlInfo.text = if (mine) getString(R.string.rig_control_mine, holder.expiresInS ?: 0)
            else getString(R.string.rig_control_other, holder.name, holder.expiresInS ?: 0)
            b.controlButton.text = getString(if (mine) R.string.rig_do_release else R.string.rig_take_over)
            b.controlButton.isEnabled = !busy
        }

        val ready = live && !busy
        val still = ready && s?.moving == false
        for (v in listOf(b.azMinus, b.azPlus, b.elDown, b.elUp)) v.isEnabled = still
        // off is always possible, also during a command; on not while the rig runs a task:
        // a move halted by cutting the motors would carry on
        b.motorsButton.isEnabled = live && if (s?.motorsEnabled == true) true else !busy && s?.taskRunning == false
        b.motorsButton.text = getString(if (s?.motorsEnabled == true) R.string.rig_motors_on else R.string.rig_motors_off)
        tint(b.motorsButton, if (s?.motorsEnabled == true) COLOR_ACTIVE else null)

        for ((button, mode) in lightButtons()) {
            button.isEnabled = (if (mode == RigLight.OFF) live else ready) && s?.light != null
            tint(button, if (s?.light == mode.wire && mode != RigLight.OFF) COLOR_LIGHT else if (s?.light == mode.wire) COLOR_ACTIVE else null)
        }

        // the last word from the rig stands, also when it stopped answering: a laser last seen on is shown on
        val laserOn = s?.laser == true
        b.laserButton.isEnabled = (if (laserOn) live else ready) && s?.laser != null
        b.laserButton.text = getString(if (laserOn) R.string.rig_laser_on else R.string.rig_laser_off)
        tint(b.laserButton, if (laserOn) COLOR_LASER else null)
        b.laserBanner.visibility = if (laserOn) View.VISIBLE else View.GONE
        b.sweepButton.isEnabled = live && !busy

        renderLevel()
    }

    private fun renderLevel() {
        val s = state?.takeIf { online }
        val t = tiltNow
        val arm = t?.let { RigLevel.armElevation(it.elevationDeg, mountPitchDeg) }
        val angle = { v: Double? -> if (v == null) getString(R.string.rig_no_angle) else getString(R.string.rig_angle, v) }
        b.levelInfo.text = getString(
            R.string.rig_level_info,
            angle(t?.elevationDeg),
            getString(
                when {
                    gravitySensor == null -> R.string.rig_tilt_none
                    t == null -> R.string.rig_tilt_waiting
                    t.steady -> R.string.rig_tilt_steady
                    else -> R.string.rig_tilt_moving
                }
            ),
            angle(arm),
            mountPitchDeg,
            angle(s?.elevationDeg),
            angle(if (s != null && arm != null) RigLevel.wrap180(s.elevationDeg - arm) else null),
        )
        b.levelButton.isEnabled = s != null && rig?.verified == true && !busy && !s.moving && t?.steady == true
    }

    companion object {
        private const val KEY_LAST_NAME = "rig_last_name"
        private const val KEY_LAST_ADDRESS = "rig_last_address"
        private const val KEY_OWNER = "rig_owner_id"
        /** A lease of [RigClient.LEASE_TTL_S] seconds is renewed this often. */
        private const val LEASE_RENEW_MS = 5000L
        private const val POLL_MS = 400L
        private const val TILT_TICK_MS = 250L
        /** A clamp does not tip the camera further than this; a larger setting is a typing error. */
        private const val MAX_MOUNT_PITCH_DEG = 45.0
        /** The zero written may differ from the zero confirmed by no more than this. */
        private const val LEVEL_AGREE_DEG = 0.3
        private const val COLOR_ACTIVE = 0xFF4F46E5.toInt()
        private const val COLOR_LIGHT = 0xFFB45309.toInt()
        private const val COLOR_LASER = 0xFFDC2626.toInt()
    }
}
