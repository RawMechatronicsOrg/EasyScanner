package com.rawmechatronics.easyscanner

import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone
import java.util.concurrent.Executors
import java.util.concurrent.ScheduledExecutorService
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference

/** Why a sweep cannot go on, in words for the screen and for `run.json`. */
class SweepException(message: String, cause: Throwable? = null) : Exception(message, cause)

/** The camera and the encoder of a sweep as [SweepRun] drives them; [SweepRecorder] on the phone. */
interface SweepCamera {
    /** The clock the camera stamps its frames with: every phone time of a sweep is on it. */
    val clock: () -> Long
    /** Why the film broke off (the camera was lost, the encoder failed); null while it goes on. */
    val failure: String?
    /** Frames in the film so far, and chunks closed. */
    val frames: Int
    val chunks: Int
    /** The physical lenses of a logical camera the film's frames came from, in the order first seen; empty on a camera of one lens. */
    val physicalIds: List<String>

    /** Sets the camera on [s]'s fixed profile and the encoder up; nothing is filmed yet. Throws [SweepException]. */
    fun prepare(s: SweepSettings): SweepVideoSpec

    /** Starts filming into [dir]; returns once the first frame is in the film. [closed] hears every file that got its final name. */
    fun record(dir: File, closed: (File) -> Unit)

    /** Ends the film: the last chunk and its sidecar get their final names. */
    fun finish()
}

/**
 * One laser sweep, from the first command to `run.json` (Orbiter
 * `docs/SWEEP.md`, "Phone: running a sweep"):
 *
 * 1. the rig's control lease, renewed for as long as the sweep runs; the
 *    light as planned, the laser off;
 * 2. the camera on its fixed profile, the encoder and the `GET /poses`
 *    poller started, a burst of pure clock exchanges;
 * 3. per ring: the arm to the ring's elevation (a closed-loop move), the
 *    laser on, the table spun at the plan's step rate until the logged
 *    azimuth has turned [SweepSettings.turnDeg], the spin stopped, the laser
 *    off;
 * 4. the film and the log closed, the lease given back, `run.json`.
 *
 * Filming runs from 2 to 4 without a break. Whatever way the sweep ends — done,
 * [stop], an error of the rig, the camera or the phone — the spin is stopped
 * and the laser and the light are switched off, each whatever became of the
 * others, and `run.json` says how it ended. Every command to the rig is in the
 * rig log as a `cmd` record. [run] blocks; the screen reads the fields.
 */
class SweepRun(
    private val rig: RigClient,
    private val camera: SweepCamera,
    val settings: SweepSettings,
    private val sessionsRoot: File,
    private val device: JSONObject,
    private val events: Events,
    private val pollPeriodMs: Long = PoseLogger.PERIOD_MS,
    private val now: () -> Date = ::Date,
) {
    interface Events {
        /** The session's directory was made; nothing is in it yet. The upload has to know it is open before it holds anything. */
        fun opened(dir: File)
        /** A file of the sweep has its final name: it can go to the host. */
        fun closed(file: File)
        /** The sweep is over: [dir] (null when none was made) holds `run.json`. */
        fun ended(dir: File?, outcome: String, reason: String)
    }

    private class Stopped(why: String) : Exception(why)

    private val clock = camera.clock
    private val stopWhy = AtomicReference<String?>(null)

    @Volatile var phase = "starting"
        private set
    /** The ring under way, from 1; 0 before the first. */
    @Volatile var ring = 0
        private set
    @Volatile var dir: File? = null
        private set
    @Volatile var video: SweepVideoSpec? = null
        private set
    @Volatile var outcome: String? = null
        private set
    @Volatile var reason = ""
        private set
    /** Switch-offs at the end that did not go through. */
    @Volatile var offFailures: List<String> = emptyList()
        private set
    @Volatile private var log: PoseLog? = null
    @Volatile private var logger: PoseLogger? = null
    @Volatile private var spinning = false
    @Volatile private var leaseLost: String? = null
    @Volatile private var renewError: String? = null

    /** How far the table has turned in the ring under way. */
    val turnedDeg get() = if (spinning) log?.turnedDeg() ?: 0.0 else 0.0
    val azDeg get() = log?.latestAzDeg
    val elDeg get() = log?.latestElDeg
    /** The rig's flags in its latest sample (`1` laser on). */
    val flags get() = log?.latestFlags
    val segments get() = log?.segments ?: 0
    val lastDelayNs get() = log?.lastDelayNs
    /** What the rig last failed at: a poll, a renewal of the lease. */
    val rigError get() = logger?.lastError ?: renewError

    /** Ends the sweep at the next look: the spin stopped, the laser off, everything closed. [why] goes into `run.json`. */
    fun stop(why: String) {
        stopWhy.compareAndSet(null, why)
    }

    fun run() {
        var result = "done"
        var why = ""
        val rings = ArrayList<SweepRing>()
        var current: SweepRing? = null
        var claimed = false
        var recording = false
        var renewer: ScheduledExecutorService? = null
        try {
            phase = "checking the rig"
            // a rig that does not log its encoders cannot sweep: nothing is started on it
            if (!rig.health().poses) throw SweepException(NO_POSES)
            settings.problems(rig.limits).firstOrNull()?.let { throw SweepException(it) }
            val probe = try {
                rig.poses(null, 0, clock)
            } catch (e: RigException) {
                if (e.httpCode == 404) throw SweepException(NO_POSES)
                throw e
            }
            ensureGoing()

            // the session, known to the upload as open before anything is in it
            val d = newDir()
            dir = d
            val sweep = File(d, SessionUpload.SWEEP_DIR)
            if (!sweep.mkdirs()) throw IOException("cannot make ${sweep.path}")
            events.opened(d)
            // the log from the start: the commands before the poller runs are in it too
            val l = PoseLog(sweep, settings.chunkNs) { events.closed(it) }
            log = l

            phase = "taking control of the rig"
            command("claim", JSONObject().put("ttl_s", LEASE_TTL_S)) { rig.claim(LEASE_TTL_S) }
            claimed = true
            renewer = Executors.newSingleThreadScheduledExecutor().also {
                it.scheduleWithFixedDelay({ renew() }, RENEW_MS, RENEW_MS, TimeUnit.MILLISECONDS)
            }
            command("light", JSONObject().put("mode", settings.light.wire)) { rig.setLight(settings.light) }
            command("laser", JSONObject().put("enabled", false)) { rig.setLaser(false) }
            ensureGoing()

            phase = "starting the camera"
            val v = camera.prepare(settings)
            video = v
            SweepFiles.writeAtomically(
                d, "session.json",
                SweepFiles.sessionJson(d.name, utc(now()), device, v, rig.baseUrl.removePrefix("http://"), probe.hz, settings),
            )
            val lg = PoseLogger(l, { after, max -> rig.poses(after, max, clock) }, clock, pollPeriodMs)
            logger = lg
            lg.start(BURST)
            // finished on the way out also when it does not get going: whatever it started is closed
            recording = true
            camera.record(sweep) { events.closed(it) }

            phase = "exchanging clocks"
            val burstUntil = clock() + BURST_WAIT_NS
            while (lg.burstLeft > 0) {
                ensureGoing()
                if (clock() - burstUntil > 0) throw SweepException("the rig does not answer GET /poses (${lg.lastError})")
                Thread.sleep(WAIT_MS)
            }

            for ((i, el) in settings.ringsElDeg.withIndex()) {
                ring = i + 1
                phase = "ring ${i + 1}: moving the arm to ${SweepSettings.num(el)}°"
                ensureGoing()
                val mark = rig.stopMark()
                val out = command("move", JSONObject().put("elevation_deg", el)) { rig.move(elevationDeg = el, since = mark) }
                when (out) {
                    is MoveOutcome.Done -> Unit
                    MoveOutcome.Stopped -> throw Stopped(stopWhy.get() ?: "stopped on the rig")
                    else -> throw SweepException("the arm did not get to ${SweepSettings.num(el)}°: ${describe(out)}")
                }
                ensureGoing()
                command("laser", JSONObject().put("enabled", true)) { rig.setLaser(true) }
                val azStart = l.mark()
                val tStart = clock()
                current = SweepRing(el, azStart, 0.0, tStart, tStart)
                phase = "ring ${i + 1}: turning"
                spinning = true
                command("spin", JSONObject().put("axis", "az").put("dir", "cw").put("step_hz", settings.stepHz)) {
                    rig.spin("az", "cw", settings.stepHz)
                }
                // what a turn at the planned speed takes, and a good margin: a table that does
                // not get round in that time is stuck or much slower than asked
                val deadline = tStart + ((settings.turnDeg / settings.speedDegS * 1.5 + 30) * 1e9).toLong()
                while (l.turnedDeg() < settings.turnDeg) {
                    ensureGoing()
                    val t = clock()
                    if (t - deadline > 0) {
                        throw SweepException("the table turned only ${"%.1f".format(Locale.ROOT, l.turnedDeg())}° of ${SweepSettings.num(settings.turnDeg)}° in ${(t - tStart) / 1_000_000_000L} s")
                    }
                    val seen = l.latestSampleNs ?: tStart
                    if (t - maxOf(seen, tStart) > SAMPLES_LOST_NS) {
                        throw SweepException("no machine samples from the rig for ${SAMPLES_LOST_NS / 1_000_000_000L} s (${lg.lastError})")
                    }
                    Thread.sleep(WAIT_MS)
                }
                val tEnd = clock()
                command("spin_stop", JSONObject().put("axis", "az")) { rig.stopSpin("az") }
                spinning = false
                command("laser", JSONObject().put("enabled", false)) { rig.setLaser(false) }
                rings += SweepRing(el, azStart, l.turnedDeg(), tStart, tEnd)
                current = null
            }
            phase = "ending"
        } catch (e: Stopped) {
            result = "stopped"
            why = e.message.orEmpty()
        } catch (e: InterruptedException) {
            result = "stopped"
            why = stopWhy.get() ?: "interrupted"
        } catch (e: RigException) {
            result = "failed"
            why = if (e.kind == RigException.Kind.HELD) "the rig was taken over by ${e.holder?.name.orEmpty()}" else "the rig: ${e.message}"
        } catch (e: SweepException) {
            result = "failed"
            why = e.message.orEmpty()
        } catch (e: IOException) {
            result = "failed"
            why = "the phone cannot write the sweep (${e.message})"
        } catch (e: RuntimeException) {
            // a fault of the app's own: the rig is switched off all the same, and the screen says what it was
            result = "failed"
            why = e.toString()
        } finally {
            phase = "switching off"
            renewer?.shutdownNow()
            val l = log
            // Off on every way out, each whatever became of the others. The spin only when one
            // may be running: a stop with nothing spinning is no business of this sweep's.
            val failed = ArrayList<String>()
            fun off(what: String, body: JSONObject, action: () -> Unit) {
                try {
                    command(what, body, action)
                } catch (e: Exception) {
                    failed += "$what: ${e.message}"
                }
            }
            if (spinning) off("spin_stop", JSONObject().put("axis", "az")) { rig.stopSpin("az") }
            spinning = false
            off("laser", JSONObject().put("enabled", false)) { rig.setLaser(false) }
            off("light", JSONObject().put("mode", RigLight.OFF.wire)) { rig.setLight(RigLight.OFF) }
            current?.let { rings += it.copy(azTurnedDeg = l?.turnedDeg() ?: 0.0, tEndNs = clock()) }
            if (recording) {
                try {
                    camera.finish()
                } catch (e: Exception) {
                    if (result == "done") {
                        result = "failed"
                        why = "the film could not be closed (${e.message})"
                    }
                }
            }
            if (claimed) off("release", JSONObject()) { rig.release() }
            offFailures = failed
            logger?.stop()
            try {
                l?.close()
            } catch (e: IOException) {
                if (result == "done") {
                    result = "failed"
                    why = "the rig log cannot be closed (${e.message})"
                }
            }
            val d = dir
            if (d != null) {
                try {
                    val text = SweepFiles.runJson(utc(now()), result, why, camera.chunks, l?.segments ?: 0, rings, camera.physicalIds)
                    events.closed(SweepFiles.writeAtomically(File(d, SessionUpload.SWEEP_DIR), SweepFiles.RUN_JSON, text))
                } catch (e: IOException) {
                    if (result == "done") result = "failed"
                    why = listOf(why, "run.json cannot be written (${e.message})").filter { it.isNotEmpty() }.joinToString("; ")
                }
            }
            outcome = result
            reason = why
            phase = "ended"
            events.ended(d, result, why)
        }
    }

    /** Throws when the sweep must not go on. */
    private fun ensureGoing() {
        stopWhy.get()?.let { throw Stopped(it) }
        camera.failure?.let { throw SweepException("the camera: $it") }
        logger?.fatal?.let { throw SweepException(it) }
        leaseLost?.let { throw SweepException("the rig was taken over by $it") }
        if ((log?.reboots ?: 0) > 0) throw SweepException("the rig restarted during the sweep")
    }

    private fun describe(out: MoveOutcome): String = when (out) {
        is MoveOutcome.Done -> "done"
        is MoveOutcome.Failed -> out.reason
        is MoveOutcome.TimedOut -> if (out.byRig) "the rig timed the move out" else "the rig never reported the end of the move"
        MoveOutcome.Busy -> "the rig is running another task"
        MoveOutcome.Stopped -> "stopped"
        is MoveOutcome.OutOfRange -> "outside the arm's travel (${out.limits.minDeg}…${out.limits.maxDeg}°)"
    }

    /** Logs the command with the phone time just before it is sent, then sends it. */
    private inline fun <T> command(what: String, body: JSONObject, action: () -> T): T {
        log?.cmd(clock(), what, body)
        return action()
    }

    private fun renew() {
        try {
            command("claim", JSONObject().put("ttl_s", LEASE_TTL_S)) { rig.renew() }
            renewError = null
        } catch (e: RigException) {
            if (e.kind == RigException.Kind.HELD) leaseLost = e.holder?.name ?: "another client"
            else renewError = "lease: ${e.message}"
        } catch (e: Exception) {
            renewError = "lease: ${e.message}"
        }
    }

    /** `sweep-20261118-173102` in the sessions; a second start within the same second gets a suffix. */
    private fun newDir(): File {
        val id = "sweep-" + SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(now())
        if (!sessionsRoot.isDirectory && !sessionsRoot.mkdirs()) throw IOException("cannot make ${sessionsRoot.path}")
        val d = generateSequence(1) { it + 1 }.map { File(sessionsRoot, if (it == 1) id else "$id-$it") }.first { !it.exists() }
        if (!d.mkdir()) throw IOException("cannot make ${d.path}")
        return d
    }

    companion object {
        const val NO_POSES = "this rig's firmware does not log its encoders (no GET /poses in its /health): update the firmware to sweep"
        const val LEASE_TTL_S = 15
        /** A lease of [LEASE_TTL_S] seconds is renewed this often. */
        const val RENEW_MS = 5000L
        /** Pure clock exchanges before the first ring. */
        const val BURST = 20
        const val BURST_WAIT_NS = 10_000_000_000L
        /** No new sample for this long during a turn ends the sweep: the turn can no longer be followed. */
        const val SAMPLES_LOST_NS = 10_000_000_000L
        const val WAIT_MS = 50L

        fun utc(d: Date): String =
            SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss'Z'", Locale.US).apply { timeZone = TimeZone.getTimeZone("UTC") }.format(d)
    }
}
