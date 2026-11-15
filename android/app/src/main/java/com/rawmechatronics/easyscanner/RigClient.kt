package com.rawmechatronics.easyscanner

import com.rawmechatronics.easyscanner.RigException.Kind
import java.io.IOException
import java.net.HttpURLConnection
import java.net.SocketTimeoutException
import java.net.URL
import java.net.URLConnection
import java.util.concurrent.atomic.AtomicInteger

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

    fun setMotors(on: Boolean) {
        expect200(request("POST", "/motors", RigBody.enabled(on)))
    }

    fun setLight(mode: RigLight) {
        expect200(request("POST", "/light", RigBody.light(mode)))
    }

    fun setLaser(on: Boolean) {
        expect200(request("POST", "/laser", RigBody.enabled(on)))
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
        val accepted = request("POST", "/move", RigBody.move(azimuthDeg, elevationDeg, timeoutMs))
        if (accepted.code == 409) return MoveOutcome.Busy
        if (accepted.code != 202) throw refused(accepted)
        val task = parseTaskId(accepted.body)

        val deadline = nanoTime() + (timeoutMs + MOVE_GRACE_MS) * 1_000_000L
        var lost = 0
        while (true) {
            sleep(MOVE_POLL_MS)
            if (stops.get() != stopsBefore) return MoveOutcome.Stopped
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
     * Stops whatever turns. Spins stop on `POST /spin/stop`. The firmware has
     * no way to abort a `/move` (or a jog, or a motor calibration) that is
     * already running, so those are halted the only way there is: the motor
     * drivers are switched off, which leaves the axes free until the motors
     * are enabled again. With nothing moving the motors are left as they are.
     */
    fun stop() {
        stops.incrementAndGet()
        expect200(request("POST", "/spin/stop", RigBody.STOP_SPINS))
        if (state().moving) setMotors(false)
    }

    /**
     * Leaving the rig alone: laser off, motion stopped, light off. Each step
     * is tried even when another fails; returns what could not be done.
     */
    fun safeOff(): List<String> {
        val failed = ArrayList<String>()
        fun attempt(what: String, action: () -> Unit) {
            try {
                action()
            } catch (e: RigException) {
                failed += "$what: ${e.message}"
            }
        }
        attempt("laser off") { setLaser(false) }
        attempt("stop") { stop() }
        attempt("light off") { setLight(RigLight.OFF) }
        return failed
    }

    /**
     * The elevation zero that makes the rig read [targetElevationDeg] where
     * the arm is now. Reads the rig, changes nothing. Refuses while anything
     * moves, when the encoder does not answer, or when the firmware does not
     * report what the calculation needs.
     */
    fun planElevationZero(targetElevationDeg: Double): ZeroPlan {
        val s = state()
        if (s.moving) throw RigException(Kind.REFUSED, "the rig is moving")
        if (!request("GET", "/test/encoder").let { RigEncoder.parse(expect200(it)).elevationOk }) {
            throw RigException(Kind.REFUSED, "the elevation encoder does not answer; the rig's angle is not current")
        }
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

    /** Writes [plan]'s zero to the rig (stored in its flash) and returns the state read back. */
    fun applyElevationZero(plan: ZeroPlan): RigState {
        val stored = parseElevationZero(expect200(request("POST", "/calibrate", RigBody.elevationZero(plan.newZeroRawDeg))))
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
