package com.rawmechatronics.easyscanner

import com.rawmechatronics.easyscanner.RigException.Kind
import java.io.IOException
import java.net.HttpURLConnection
import java.net.SocketTimeoutException
import java.net.URL
import java.net.URLConnection
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock

/** How a [RigClient.move] ended. A lost connection is not an outcome: it throws. */
sealed class MoveOutcome {
    /** The rig reports both axes inside its arrival tolerance (± 1°). */
    data class Done(val state: RigState) : MoveOutcome()
    /** The rig gave up: an encoder or driver error during the move. */
    data class Failed(val reason: String) : MoveOutcome()
    /** Not there in time: the rig's own verdict ([byRig]), or it never reported an end. */
    data class TimedOut(val byRig: Boolean) : MoveOutcome()
    /** `409`: another task is running. Nothing was started. */
    data object Busy : MoveOutcome()
    /** [RigClient.stop] was called while waiting. */
    data object Stopped : MoveOutcome()
    /** The target is outside the elevation travel. Nothing was sent. */
    data class OutOfRange(val elevationDeg: Double, val limits: ElevationLimits) : MoveOutcome()
}

/** A new elevation zero, worked out but not yet written. */
data class ZeroPlan(
    val oldZeroRawDeg: Double,
    val newZeroRawDeg: Double,
    val rigElevationDeg: Double,
    val targetElevationDeg: Double,
) {
    /** How far the rig's elevation reading will jump. */
    val changeDeg get() = RigLevel.wrap180(targetElevationDeg - rigElevationDeg)
}

/**
 * One Orbiter rig over its HTTP API. Every call blocks until the rig has
 * answered, so call from a worker thread; calls may overlap ([stop] during a
 * [move]). All commands are absolute — a target angle, a state — so sending
 * one twice does no harm.
 *
 * Everything that switches something on or starts motion goes through one
 * lock and is refused once [safeOff] has begun, until [resume]: a command
 * still on its way when the screen is left can then not land after the
 * switch-off.
 *
 * The platform's `HttpURLConnection` is the whole transport: a handful of
 * small JSON requests to one host needs no connection pool, interceptors or
 * HTTP/2. Each request closes its connection: the rig's server has a dozen
 * sockets and purges idle ones, and a reused connection it has already
 * dropped is the one case where a POST would be re-sent behind our back.
 *
 * [open] lets the caller pin requests to the Wi-Fi network; [nanoTime] and
 * [sleep] are the clock of the move wait, replaced in tests.
 */
class RigClient(
    val baseUrl: String,
    private val open: (URL) -> URLConnection = { it.openConnection() },
    private val connectTimeoutMs: Int = 2500,
    private val readTimeoutMs: Int = 3000,
    private val nanoTime: () -> Long = System::nanoTime,
    private val sleep: (Long) -> Unit = { Thread.sleep(it) },
) {
    /** The elevation travel moves are held to; the rig's own once [health] has read it. */
    @Volatile
    var limits: ElevationLimits = ElevationLimits.DEFAULT
        private set

    private val stops = AtomicInteger()
    /** Held by a command that switches something on or starts a move, and by [safeOff]'s switch-offs. */
    private val switching = ReentrantLock()
    @Volatile private var left = false

    /** Under [switching]; refuses once the rig was left. */
    private inline fun <T> switchingOn(block: () -> T): T = switching.withLock {
        if (left) throw RigException(Kind.REFUSED, "the rig is being switched off because its screen was left; try again in a moment")
        block()
    }

    /** From now on nothing is switched on and no move is started, until [resume]. [safeOff] begins with it. */
    fun leave() {
        left = true
    }

    /** Commands are accepted again. Not while a [safeOff] is still running: it would be undone by it. */
    fun resume() {
        left = false
    }

    /** Checks that an Orbiter rig with an API this app knows answers at [baseUrl]. */
    fun health(): RigHealth {
        val h = RigHealth.parse(expect200(request("GET", "/health")))
        if (h.device != "Orbiter") throw RigException(Kind.BAD_REPLY, "the device at $baseUrl is \"${h.device}\", not an Orbiter rig")
        if (h.apiVersion != null && h.apiVersion > API_VERSION) {
            throw RigException(Kind.BAD_REPLY, "the rig speaks API version ${h.apiVersion}; this app knows $API_VERSION — update the app")
        }
        h.elevation?.let { limits = it }
        return h
    }

    fun state(): RigState = RigState.parse(expect200(request("GET", "/state")))

    /**
     * Motors off always goes through. Motors on is refused while the rig runs
     * a task: a move that [stop] halted by cutting the drivers keeps stepping
     * inside the firmware until its timeout, and enabling the drivers then
     * would let it carry on to its old target.
     */
    fun setMotors(on: Boolean) {
        if (!on) {
            expect200(request("POST", "/motors", RigBody.enabled(false)))
            return
        }
        switchingOn {
            if (state().taskRunning) {
                throw RigException(Kind.REFUSED, "the rig is still running a task (a stopped move runs on until its timeout); try again in a few seconds")
            }
            expect200(request("POST", "/motors", RigBody.enabled(true)))
        }
    }

    fun setLight(mode: RigLight) {
        if (mode == RigLight.OFF) {
            expect200(request("POST", "/light", RigBody.light(mode)))
        } else {
            switchingOn { expect200(request("POST", "/light", RigBody.light(mode))) }
        }
    }

    fun setLaser(on: Boolean) {
        if (!on) {
            expect200(request("POST", "/laser", RigBody.enabled(false)))
        } else {
            switchingOn { expect200(request("POST", "/laser", RigBody.enabled(true))) }
        }
    }

    /**
     * Drives to the given angles (an axis left null stays) and returns when the
     * rig says the move is over, watching `runner` in `/state` for the task
     * the `202` named. The rig energises the motors for a move by itself.
     *
     * Throws [RigException] when the rig cannot be reached to start with, and
     * when it drops off the network during the move — the rig then finishes or
     * times out on its own; the app no longer knows which.
     */
    fun move(azimuthDeg: Double? = null, elevationDeg: Double? = null, timeoutMs: Int = MOVE_TIMEOUT_MS): MoveOutcome {
        require(azimuthDeg != null || elevationDeg != null) { "no axis given" }
        require(azimuthDeg == null || !(azimuthDeg.isNaN() || azimuthDeg.isInfinite())) { "azimuth $azimuthDeg" }
        if (elevationDeg != null && !limits.contains(elevationDeg)) return MoveOutcome.OutOfRange(elevationDeg, limits)

        val stopsBefore = stops.get()
        val accepted = switchingOn { request("POST", "/move", RigBody.move(azimuthDeg, elevationDeg, timeoutMs)) }
        if (accepted.code == 409) return MoveOutcome.Busy
        if (accepted.code != 202) throw refused(accepted)
        val task = parseTaskId(accepted.body)

        val deadline = nanoTime() + (timeoutMs + MOVE_GRACE_MS) * 1_000_000L
        var lost = 0
        while (true) {
            // checked before the first wait as well: the stop may have come during the POST
            if (stops.get() != stopsBefore) return stopped(task)
            sleep(MOVE_POLL_MS)
            if (stops.get() != stopsBefore) return stopped(task)
            val s = try {
                state()
            } catch (e: RigException) {
                if (++lost < MOVE_LOST_POLLS) continue
                throw RigException(e.kind, "lost the rig during a move — it may still be moving (${e.message})", e.httpCode, e)
            }
            lost = 0
            val runner = s.runner
                ?: throw RigException(Kind.BAD_REPLY, "this rig's firmware does not report its task runner; a move cannot be followed")
            if (runner.id == task) {
                when (runner.status) {
                    "done" -> return MoveOutcome.Done(s)
                    "timeout" -> return MoveOutcome.TimedOut(byRig = true)
                    "error" -> return MoveOutcome.Failed("the rig reports a motion error")
                }
            } else if (runner.id > task) {
                // the one task slot already holds a later task: ours ended unseen
                return MoveOutcome.Failed("another client started task ${runner.id}; the end of this move was not seen")
            }
            if (nanoTime() - deadline >= 0) return MoveOutcome.TimedOut(byRig = false)
        }
    }

    /**
     * A stop came while this move waited. The stop itself may have looked at
     * the rig before the task was there to see — before the POST arrived, or
     * in the moment between the `202` and the runner showing the task — and
     * found nothing to halt. The move knows its task was accepted, so it cuts
     * the motors itself unless the rig shows that very task finished.
     */
    private fun stopped(task: Long): MoveOutcome {
        val runner = try {
            state().runner
        } catch (e: RigException) {
            null
        }
        val over = runner != null && runner.id == task && runner.status != "running"
        if (!over) setMotors(false)
        return MoveOutcome.Stopped
    }

    /**
     * Stops whatever turns, and ends a [move] that is waiting.
     *
     * A spinning axis stops on `POST /spin/stop`, sent for that axis only and
     * never with nothing spinning: the firmware's handler then releases the
     * motion mutex whoever holds it, and during a `/move` that is the runner
     * task — an assert in FreeRTOS, a reboot of the rig.
     *
     * The firmware has no way to abort a `/move`, a jog or a motor
     * calibration that is already running, so those are halted the only way
     * there is: the motor drivers are switched off, which leaves the axes free
     * until the motors are enabled again. The same when the state cannot be
     * read: what cannot be shown to stand still is halted. With nothing
     * moving the motors are left as they are, so an arm that is held stays held.
     */
    fun stop() {
        stops.incrementAndGet()
        halt()
    }

    private fun halt() {
        val s = try {
            state()
        } catch (e: RigException) {
            setMotors(false)
            return
        }
        var failure: RigException? = null
        if (s.spinningAz || s.spinningEl) {
            try {
                expect200(request("POST", "/spin/stop", RigBody.stopSpin(s.spinningAz, s.spinningEl)))
            } catch (e: RigException) {
                failure = e
            }
        }
        // a spin that would not stop is halted like a move
        if (s.taskRunning || failure != null) setMotors(false)
        failure?.let { throw it }
    }

    /**
     * Leaving the rig alone: motion stopped, laser off, light off, and
     * nothing switched on any more until [resume]. Each step is tried even
     * when another fails; returns what could not be done. The switch-offs wait
     * for a switch-on that is still on its way, so they land after it.
     */
    fun safeOff(): List<String> {
        leave()
        val failed = ArrayList<String>()
        fun attempt(what: String, action: () -> Unit) {
            try {
                action()
            } catch (e: RigException) {
                failed += "$what: ${e.message}"
            }
        }
        attempt("stop") { stop() }
        switching.withLock {
            attempt("laser off") { setLaser(false) }
            attempt("light off") { setLight(RigLight.OFF) }
        }
        return failed
    }

    /**
     * The elevation zero that makes the rig read [targetElevationDeg] where
     * the arm is now. Reads the rig, changes nothing. Refuses while anything
     * moves, when the encoder does not answer, or when the firmware does not
     * report what the calculation needs.
     */
    fun planElevationZero(targetElevationDeg: Double): ZeroPlan {
        // `/state` repeats its last angle when the encoder read inside it fails, and says nothing:
        // the encoder must answer right before and right after the state is taken
        encoderMustAnswer()
        val s = state()
        if (s.moving) throw RigException(Kind.REFUSED, "the rig is moving")
        encoderMustAnswer()
        val zero = s.elZeroRawDeg
        val sign = s.elSign
        if (zero == null || sign == null) {
            throw RigException(Kind.BAD_REPLY, "this rig's firmware does not report its elevation zero and sign; update the firmware")
        }
        return ZeroPlan(
            oldZeroRawDeg = zero,
            newZeroRawDeg = RigLevel.elevationZero(zero, sign, s.elevationDeg, targetElevationDeg),
            rigElevationDeg = s.elevationDeg,
            targetElevationDeg = targetElevationDeg,
        )
    }

    private fun encoderMustAnswer() {
        if (!RigEncoder.parse(expect200(request("GET", "/test/encoder"))).elevationOk) {
            throw RigException(Kind.REFUSED, "the elevation encoder does not answer; the rig's angle is not current")
        }
    }

    /** Writes [plan]'s zero to the rig (stored in its flash) and returns the state read back. */
    fun applyElevationZero(plan: ZeroPlan): RigState {
        val stored = switchingOn {
            parseElevationZero(expect200(request("POST", "/calibrate", RigBody.elevationZero(plan.newZeroRawDeg))))
        }
        if (Math.abs(RigLevel.wrap180(stored - plan.newZeroRawDeg)) > 0.01) {
            throw RigException(Kind.BAD_REPLY, "the rig stored zero $stored°, not the ${plan.newZeroRawDeg}° it was sent")
        }
        return state()
    }

    private class Reply(val code: Int, val body: String)

    private fun expect200(r: Reply): String = if (r.code == 200) r.body else throw refused(r)

    private fun refused(r: Reply): RigException {
        val why = parseMessage(r.body) ?: if (r.code == 409) "busy" else "HTTP ${r.code}"
        return RigException(Kind.REFUSED, "the rig refused: $why", r.code)
    }

    private fun request(method: String, path: String, body: String? = null): Reply {
        var connected = false
        var conn: HttpURLConnection? = null
        try {
            conn = open(URL(baseUrl + path)) as HttpURLConnection
            conn.requestMethod = method
            conn.connectTimeout = connectTimeoutMs
            conn.readTimeout = readTimeoutMs
            conn.useCaches = false
            conn.setRequestProperty("Connection", "close")
            conn.setRequestProperty("Accept", "application/json")
            val bytes = body?.toByteArray(Charsets.UTF_8)
            if (bytes != null) {
                conn.doOutput = true
                conn.setRequestProperty("Content-Type", "application/json")
                // the firmware needs a Content-Length; a fixed-length body is also never re-sent
                conn.setFixedLengthStreamingMode(bytes.size)
            }
            conn.connect()
            connected = true
            if (bytes != null) conn.outputStream.use { it.write(bytes) }
            val code = conn.responseCode
            val stream = if (code >= 400) conn.errorStream else conn.inputStream
            return Reply(code, stream?.use { it.readBytes().toString(Charsets.UTF_8) } ?: "")
        } catch (e: SocketTimeoutException) {
            if (connected) throw RigException(Kind.TIMEOUT, "the rig at $baseUrl did not answer $path in time", cause = e)
            throw RigException(Kind.UNREACHABLE, "no rig answers at $baseUrl (connection timed out)", cause = e)
        } catch (e: IOException) {
            if (connected) throw RigException(Kind.UNREACHABLE, "the connection to the rig at $baseUrl broke (${e.message ?: e.javaClass.simpleName})", cause = e)
            throw RigException(Kind.UNREACHABLE, "cannot reach a rig at $baseUrl (${e.message ?: e.javaClass.simpleName})", cause = e)
        } finally {
            conn?.disconnect()
        }
    }

    companion object {
        /** The `api_version` this client was written against; firmware older than the field is the same API. */
        const val API_VERSION = 1
        /** The firmware's own default for `timeout_ms`. */
        const val MOVE_TIMEOUT_MS = 15_000
        const val MOVE_POLL_MS = 250L
        /** How long past the rig's timeout the app still waits for the rig to say so. */
        const val MOVE_GRACE_MS = 3_000
        /** State reads in a row that may fail during a move before the rig counts as lost. */
        const val MOVE_LOST_POLLS = 4
    }
}
