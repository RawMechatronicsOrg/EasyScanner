package com.rawmechatronics.easyscanner

import com.rawmechatronics.easyscanner.RigException.Kind
import java.io.IOException
import java.net.HttpURLConnection
import java.net.SocketTimeoutException
import java.net.URL
import java.net.URLConnection
import java.util.concurrent.TimeUnit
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
    /** A stop ended it: [RigClient.stop] here, leaving, or the rig's stop from another client. */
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
 * The rig may be shared: a browser on the Orbiter server can drive it at the
 * same time. So this client stops on leaving only the motion it started
 * itself ([safeOff]), reports who holds the rig's control lease instead of a
 * bare refusal ([Kind.HELD]), and can hold the lease itself ([claim]) —
 * which plain manual control never does.
 *
 * Everything that switches something on or starts motion goes through one
 * lock and is refused once the rig was left ([leave], [safeOff]), until
 * [resume]: a command still on its way when the screen is left can then not
 * land after the switch-off.
 *
 * The platform's `HttpURLConnection` is the whole transport: a handful of
 * small JSON requests to one host needs no connection pool, interceptors or
 * HTTP/2. Each request closes its connection: the rig's server has a dozen
 * sockets and purges idle ones, and a reused connection it has already
 * dropped is the one case where a POST would be re-sent behind our back.
 *
 * [open] pins requests to a network ([rebind] moves them to another);
 * [nanoTime] and [sleep] are the client's clock, replaced in tests. [owner]
 * and [label] are this install in the rig's control lease ([RigBody.safe]
 * text; the firmware takes an owner of up to 32 characters without spaces).
 */
class RigClient(
    val baseUrl: String,
    open: (URL) -> URLConnection = { it.openConnection() },
    private val connectTimeoutMs: Int = 2500,
    private val readTimeoutMs: Int = 3000,
    private val nanoTime: () -> Long = System::nanoTime,
    private val sleep: (Long) -> Unit = { Thread.sleep(it) },
    val owner: String = "",
    val label: String = "",
) {
    @Volatile private var open: (URL) -> URLConnection = open

    /** The elevation travel moves are held to; the rig's own once [health] has read it. */
    @Volatile
    var limits: ElevationLimits = ElevationLimits.DEFAULT
        private set

    /** What `/health` said the rig has; null until [health] was read. */
    @Volatile private var features: RigHealth? = null

    /** Counts stops: a [move] that waits ends when it changes, and halts whatever it cannot see. */
    private val stops = AtomicInteger()
    /** Counts leavings: a [move] that waits ends then too, but halts only what is surely its own. */
    private val leaves = AtomicInteger()
    /** When the rig started, on this client's clock, as its `uptime_ms` last said; null on firmware without it. */
    @Volatile private var bootNs: Long? = null

    /**
     * A move this client started and has not seen end. It is this client's
     * for as long as the rig could still be running it: past [deadlineNs] the
     * firmware's own timeout has ended it, and a rig that restarted since
     * ([bootNs] no longer holds) numbers its tasks anew.
     */
    private class Own(val task: Long, val acceptedNs: Long, val deadlineNs: Long, val bootNs: Long?)

    @Volatile private var own: Own? = null

    /** The axis this client set spinning ([spin]) and has not seen stopped; [safeOff] stops it. */
    @Volatile private var ownSpin: String? = null

    /** Held by a command that switches something on or starts a move, and by [safeOff]'s switch-offs. */
    private val switching = ReentrantLock()
    /** One halt at a time: the second reads the state the first left. */
    private val halting = ReentrantLock()
    @Volatile private var left = false

    @Volatile private var leaseHeld = false
    @Volatile private var leaseUntilNs = 0L
    @Volatile private var leaseTtlS = LEASE_TTL_S

    /** The rig has the universal `POST /stop`. */
    val hasStop get() = features?.stop == true

    /** This client claimed the rig's control lease and it has not run out or been taken. */
    val holdsLease get() = leaseHeld && nanoTime() - leaseUntilNs < 0

    /**
     * Sends the requests another way from now on — over another network.
     * What this client knows of the rig (its own move, a lease it holds)
     * stays. The caller has made sure the same rig answers there.
     */
    fun rebind(open: (URL) -> URLConnection) {
        this.open = open
    }

    /** Under [switching]; refuses once the rig was left. */
    private inline fun <T> switchingOn(block: () -> T): T = switching.withLock {
        if (left) throw RigException(Kind.REFUSED, "the rig is being switched off because its screen was left; try again in a moment")
        block()
    }

    /**
     * A switch-off outside [safeOff]. It waits a moment for a switch-on that
     * is still on its way, so that it lands after it — but only a moment: an
     * off is never held up by a rig that answers slowly.
     */
    private inline fun switchingOff(block: () -> Unit) {
        val locked = try {
            switching.tryLock(OFF_WAIT_MS, TimeUnit.MILLISECONDS)
        } catch (_: InterruptedException) {
            false
        }
        try {
            block()
        } finally {
            if (locked) switching.unlock()
        }
    }

    /**
     * From now on nothing is switched on and no move is started, until
     * [resume], and a [move] that is waiting ends and halts its task — also
     * one whose `/move` is still on its way. [safeOff] begins with it.
     */
    fun leave() {
        left = true
        leaves.incrementAndGet()
    }

    /** Commands are accepted again. Not while a [safeOff] is still running: it would be undone by it. */
    fun resume() {
        left = false
    }

    /** Checks that an Orbiter rig with an API this app knows answers at [baseUrl], and notes what it has. */
    fun health(): RigHealth {
        val h = RigHealth.parse(expect200(request("GET", "/health")))
        if (h.device != "Orbiter") throw RigException(Kind.BAD_REPLY, "the device at $baseUrl is \"${h.device}\", not an Orbiter rig")
        if (h.apiVersion != null && h.apiVersion > API_VERSION) {
            throw RigException(Kind.BAD_REPLY, "the rig speaks API version ${h.apiVersion}; this app knows $API_VERSION — update the app")
        }
        h.elevation?.let { limits = it }
        h.uptimeMs?.let { bootNs = nanoTime() - it * 1_000_000L }
        features = h
        return h
    }

    /**
     * Whether the rig has restarted since [since] was noted; null when it
     * cannot be told. Reading it also notes the rig's start as of now
     * ([bootNs]), for the moves to come.
     */
    private fun restartedSince(since: Long?): Boolean? {
        val uptime = try {
            RigHealth.parse(expect200(request("GET", "/health"))).uptimeMs
        } catch (e: RigException) {
            null
        } ?: return if (since == null) false else null
        val boot = nanoTime() - uptime * 1_000_000L
        bootNs = boot
        // firmware without uptime, or a move from before it was known: nothing to compare
        return since != null && Math.abs(boot - since) > BOOT_SLACK_NS
    }

    fun state(): RigState = RigState.parse(expect200(request("GET", "/state")))

    /**
     * Motors off always goes through. Motors on is refused while the rig runs
     * a task: on a rig without `/stop`, a move halted by cutting the drivers
     * keeps stepping inside the firmware until its timeout, and enabling the
     * drivers then would let it carry on to its old target.
     */
    fun setMotors(on: Boolean) {
        if (!on) {
            switchingOff { expect200(request("POST", "/motors", RigBody.enabled(false))) }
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
            switchingOff { expect200(request("POST", "/light", RigBody.light(mode))) }
        } else {
            switchingOn { expect200(request("POST", "/light", RigBody.light(mode))) }
        }
    }

    fun setLaser(on: Boolean) {
        if (!on) {
            switchingOff { expect200(request("POST", "/laser", RigBody.enabled(false))) }
        } else {
            switchingOn { expect200(request("POST", "/laser", RigBody.enabled(true))) }
        }
    }

    /**
     * Turns [axis] without end at [stepHz] steps a second, [dir] `cw` or
     * `ccw`; on an axis that already spins this retunes it. The rig energises
     * the motors by itself. `409` (a move or a motor calibration is running)
     * is a refusal.
     *
     * The axis counts as this client's from before the request goes out: an
     * answer that gets lost may hide a spin that started, and [safeOff] stops
     * it all the same.
     */
    fun spin(axis: String, dir: String, stepHz: Int) {
        val body = RigBody.spin(axis, dir, stepHz)
        switchingOn {
            val had = ownSpin
            ownSpin = axis
            try {
                expect200(request("POST", "/spin", body))
            } catch (e: RigException) {
                // refused, or never sent: nothing was started by this request
                if (!e.sent) ownSpin = had
                throw e
            }
        }
    }

    /**
     * Stops the spin of [axis]. Firmware without `POST /stop` must not get
     * `/spin/stop` with nothing spinning (see [stop]): there the state is
     * looked at first, and an axis that does not spin is left alone.
     */
    fun stopSpin(axis: String) {
        require(axis == "az" || axis == "el") { "axis $axis" }
        switchingOff {
            val spinning = hasStop || state().let { if (axis == "az") it.spinningAz else it.spinningEl }
            if (spinning) expect200(request("POST", "/spin/stop", RigBody.stopSpin(axis == "az", axis == "el")))
            if (ownSpin == axis) ownSpin = null
        }
    }

    /**
     * `GET /poses?after=&max=`: the samples after [after] (null: from the
     * oldest the rig holds), at most [max] (0…256; 0 is a pure clock
     * exchange). [clock] is the phone's clock for `t1` and `t4`: the one the
     * camera stamps its frames with. `t1` is taken once the connection is up,
     * right before the request goes out, so the TCP handshake is not part of
     * the exchange; `t4` once the whole reply is in. Needs no lease.
     */
    fun poses(after: Long?, max: Int, clock: () -> Long): RigPoses {
        require(max in 0..POSES_MAX) { "max $max" }
        require(after == null || after >= 0) { "after $after" }
        val r = request("GET", "/poses?" + (if (after != null) "after=$after&" else "") + "max=$max", clock = clock)
        return RigPoses.parse(expect200(r), r.t1Ns, r.t4Ns)
    }

    /** What [move] takes as `since`: read when a move is asked for, so that a stop between asking and sending counts. */
    fun stopMark(): Int = stops.get()

    /**
     * Drives to the given angles (an axis left null stays) and returns when the
     * rig says the move is over, watching `runner` in `/state` for the task
     * the `202` named. The rig energises the motors for a move by itself.
     *
     * A [stop], or leaving, at any time after [since] ([stopMark]) ends it:
     * the move halts its own task, also when the stop came before the move was
     * sent or before the rig showed it.
     *
     * Throws [RigException] when the rig cannot be reached to start with, and
     * when it drops off the network during the move — the rig then finishes or
     * times out on its own; the app no longer knows which. When the answer to
     * the `/move` itself is lost, the move may have started unseen: if the
     * rig then shows the very next task running as a move, that is the one,
     * and it is halted before the error is thrown.
     */
    fun move(
        azimuthDeg: Double? = null, elevationDeg: Double? = null, timeoutMs: Int = MOVE_TIMEOUT_MS, since: Int = stops.get(),
    ): MoveOutcome {
        require(azimuthDeg != null || elevationDeg != null) { "no axis given" }
        require(azimuthDeg == null || !(azimuthDeg.isNaN() || azimuthDeg.isInfinite())) { "azimuth $azimuthDeg" }
        if (elevationDeg != null && !limits.contains(elevationDeg)) return MoveOutcome.OutOfRange(elevationDeg, limits)
        if (left) throw RigException(Kind.REFUSED, "the rig is being switched off because its screen was left; try again in a moment")
        val leftAt = leaves.get()
        var before: RigState.Runner? = null
        val accepted = try {
            switchingOn {
                // One look first, right before sending. A move can only be followed through the
                // runner: without it none is started. And the task in the slot now tells which
                // one is ours should the answer get lost.
                val slot = state().runner
                    ?: throw RigException(Kind.BAD_REPLY, "this rig's firmware does not report its task runner; a move cannot be followed, so none is started")
                if (stops.get() != since) return MoveOutcome.Stopped
                // when the rig started, as of now: a restart since the last look would otherwise
                // make this very move look like one from before it
                if (bootNs != null) restartedSince(null)
                before = slot
                request("POST", "/move", RigBody.move(azimuthDeg, elevationDeg, timeoutMs))
            }
        } catch (e: RigException) {
            val slot = before
            // not sent, or it was the look before it that failed: nothing was started
            if (!e.sent || slot == null) throw e
            val halted = haltLostMove(slot, timeoutMs)
            throw RigException(
                e.kind,
                "${e.message}; the rig may have started the move" +
                    if (halted) " — it had, and the move was halted" else " — press STOP if the rig moves",
                e.httpCode, cause = e, sent = true,
            )
        }
        if (accepted.code != 202) {
            val e = refused(accepted)
            if (accepted.code == 409 && e.kind != Kind.HELD) return MoveOutcome.Busy
            throw e
        }
        val now = nanoTime()
        val mine = Own(parseTaskId(accepted.body), now, now + (timeoutMs + MOVE_GRACE_MS) * 1_000_000L, bootNs)
        own = mine

        var lost = 0
        while (true) {
            // checked before the first wait as well: the stop, or the leaving, may have come while the move was sent
            if (stops.get() != since) return stopped(mine, blind = true)
            if (leaves.get() != leftAt) return stopped(mine, blind = false)
            sleep(MOVE_POLL_MS)
            if (stops.get() != since) return stopped(mine, blind = true)
            if (leaves.get() != leftAt) return stopped(mine, blind = false)
            val s = try {
                state()
            } catch (e: RigException) {
                if (++lost < MOVE_LOST_POLLS) continue
                throw RigException(e.kind, "lost the rig during a move — it may still be moving (${e.message})", e.httpCode, e)
            }
            lost = 0
            val runner = s.runner
                ?: throw RigException(Kind.BAD_REPLY, "this rig's firmware does not report its task runner; a move cannot be followed")
            if (runner.id == mine.task) {
                val end: MoveOutcome? = when (runner.status) {
                    "running" -> null
                    "done" -> MoveOutcome.Done(s)
                    "timeout" -> MoveOutcome.TimedOut(byRig = true)
                    "error" -> MoveOutcome.Failed("the rig reports a motion error")
                    // the rig's stop, sent by another client, ends a task as "cancelled"
                    else -> if (STOP_WORDS.any { it in runner.status }) MoveOutcome.Stopped
                    else MoveOutcome.Failed("the rig ended the move as \"${runner.status}\"")
                }
                if (end != null) {
                    forget(mine)
                    return end
                }
            } else if (runner.id > mine.task) {
                // the one task slot already holds a later task: ours ended unseen
                forget(mine)
                return MoveOutcome.Failed("another client started task ${runner.id}; the end of this move was not seen")
            }
            if (nanoTime() - mine.deadlineNs >= 0) {
                // past the firmware's own timeout: whatever became of it, it runs no more
                forget(mine)
                return MoveOutcome.TimedOut(byRig = false)
            }
        }
    }

    private fun forget(mine: Own) {
        if (own === mine) own = null
    }

    /**
     * A stop, or leaving, came while this move waited. The stop itself may
     * have looked at the rig before the task was there to see — before the
     * POST arrived, or in the moment between the `202` and the runner starting
     * the task — and found nothing to halt. The move knows its task was
     * accepted, so it halts that task itself.
     */
    private fun stopped(mine: Own, blind: Boolean): MoveOutcome {
        // Asked to stop everything ([blind]), what cannot be seen is halted too; on leaving, only what is surely ours.
        if (haltOwn(mine, blind)) return MoveOutcome.Stopped
        return MoveOutcome.Failed("the screen was left, and the rig does not show whether this move still runs")
    }

    /**
     * Halts the task this client started, and only that one, and sees that it
     * stays halted. Returns false when it could not tell and, not being
     * [blind], did nothing.
     *
     * It waits until the rig shows the task before acting on it. The runner
     * starts a task a moment after the `202` — first its snapshot says
     * "running", then the move switches the motors on — so on firmware
     * without `/stop` a cut that lands before that is undone: the task counts
     * as halted only when it was seen running with the motors off twice in a
     * row, and it is cut again whenever they are on. With `/stop` it is over
     * when the rig says so.
     *
     * What is not this client's is left alone: a later task in the slot is
     * another client's; a slot that counts from a lower number is a rig that
     * restarted; past its deadline the task cannot be running. When the state
     * cannot be read, [blind] decides: a stop the user asked for halts
     * whatever there is, leaving does not.
     */
    private fun haltOwn(mine: Own, blind: Boolean): Boolean {
        halting.withLock {
            var offReads = 0
            var sameRig = false
            val started = nanoTime()
            repeat(HALT_POLLS) {
                if (nanoTime() - mine.deadlineNs >= 0) {
                    forget(mine)
                    return true
                }
                // on a rig that answers slowly or not at all, the looks are few: Stop is not kept waiting behind this
                if (nanoTime() - started > HALT_BUDGET_NS) return@repeat
                val s = try {
                    state()
                } catch (e: RigException) {
                    null
                }
                val runner = s?.runner
                if (s == null || runner == null) {
                    if (blind) {
                        stopOrCut()
                        forget(mine)
                        return true
                    }
                } else if (runner.id > mine.task || (runner.id == mine.task && runner.status != "running")) {
                    forget(mine)
                    return true
                } else if (runner.id == mine.task) {
                    // A rig that restarted counts its tasks from 1 again: the same number may be
                    // another client's move by now. Its uptime tells.
                    if (!sameRig) {
                        when (restartedSince(mine.bootNs)) {
                            true -> {
                                forget(mine)
                                return true
                            }
                            null -> if (!blind) return false
                            false -> {}
                        }
                        sameRig = true
                    }
                    val stoppedByRig = hasStop && postStop()
                    if (!stoppedByRig) {
                        if (s.motorsEnabled) {
                            setMotors(false)
                            offReads = 0
                        } else if (++offReads >= 2) {
                            // cut, and still cut a moment later: halted for as long as the motors stay off
                            forget(mine)
                            return true
                        }
                    }
                } else if (nanoTime() - mine.acceptedNs > START_WINDOW_NS) {
                    // a lower number, long after the 202: the rig restarted and counts anew
                    forget(mine)
                    return true
                }
                // else the runner has not started it yet
                sleep(HALT_POLL_MS)
            }
            if (!blind) return false
            stopOrCut()
            forget(mine)
            return true
        }
    }

    /**
     * The answer to a `/move` was lost: the rig may have started it, and the
     * task id went with the answer. The firmware numbers its tasks one by
     * one, so only the task right after [before] — the one in the slot when
     * the move was sent — can be ours, and only if the slot was free then; a
     * running move under any other number is somebody else's and is not
     * touched. Returns whether ours was found and halted.
     *
     * The firmware does not say who started a task. Two clients sending a
     * move in the same instant, with this one's answer lost, cannot be told
     * apart here; a client that needs to be sure holds the lease.
     */
    private fun haltLostMove(before: RigState.Runner, timeoutMs: Int): Boolean {
        // A task was running when the move was sent: the rig refused ours as busy, and the task
        // seen next — another client's next move — is not ours either.
        if (before.status == "running") return false
        val now = nanoTime()
        val mine = Own(before.id + 1, now, now + (timeoutMs + MOVE_GRACE_MS) * 1_000_000L, bootNs)
        repeat(LOST_MOVE_POLLS) {
            val runner = try {
                state().runner
            } catch (e: RigException) {
                null
            }
            if (runner != null && runner.id == mine.task && runner.kind == "move") {
                if (runner.status != "running") return false
                own = mine
                return haltOwn(mine, blind = true)
            }
            if (runner != null && runner.id > mine.task) return false
            sleep(HALT_POLL_MS)
        }
        // Not to be seen: it is not taken for this client's unseen. A task that takes that number
        // later may be anybody's, and leaving must not stop it on a guess.
        return false
    }

    /** The rig's `/stop` where it has one, else the motors off. */
    private fun stopOrCut() {
        if (hasStop && postStop()) return
        setMotors(false)
    }

    /** `POST /stop`; false when the rig turns out not to have the route. */
    private fun postStop(): Boolean {
        val r = request("POST", "/stop", RigBody.EMPTY)
        if (r.code == 200) return true
        if (r.code == 404 || r.code == 405) return false
        throw refused(r)
    }

    /**
     * Stops whatever turns, whoever started it, and ends a [move] that is
     * waiting. Returns true when the rig stopped it itself and holds the axes,
     * false when it was done the old way, which may have left them free.
     *
     * A rig with `POST /stop` (`capabilities.stop` in `/health`) is stopped
     * by it: the firmware aborts a move, both spins and a motor calibration,
     * and the drivers stay as they were.
     *
     * On a rig without it: a spinning axis stops on `POST /spin/stop`, sent
     * for that axis only and never with nothing spinning — that firmware's
     * handler then releases the motion mutex whoever holds it, and during a
     * `/move` that is the runner task: an assert in FreeRTOS, a reboot of the
     * rig. A `/move` or a jog that is already running cannot be aborted
     * there, so it is halted the only way there is: the motor drivers are
     * switched off, which leaves the axes free until the motors are enabled
     * again. The same when the state cannot be read: what cannot be shown to
     * stand still is halted. With nothing moving the motors are left as they
     * are, so an arm that is held stays held.
     */
    fun stop(): Boolean {
        stops.incrementAndGet()
        // the rig's own stop needs no look at the state first, and waits for nothing here
        if (hasStop && postStop()) {
            // it stopped both spins as well
            ownSpin = null
            return true
        }
        // a halt in progress is waited for a moment only: doing it twice does no harm, waiting may
        val locked = try {
            halting.tryLock(OFF_WAIT_MS, TimeUnit.MILLISECONDS)
        } catch (_: InterruptedException) {
            false
        }
        try {
            haltWithoutStopRoute()
        } finally {
            if (locked) halting.unlock()
        }
        return false
    }

    private fun haltWithoutStopRoute() {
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
        if (s.taskRunning || failure != null) {
            setMotors(false)
            // A move that was only just starting switches the motors on after the cut:
            // it holds when two looks in a row find nothing running with the motors on.
            var quiet = 0
            repeat(CUT_CHECKS) {
                if (quiet >= 2) return@repeat
                sleep(HALT_POLL_MS)
                val after = try {
                    state()
                } catch (e: RigException) {
                    null
                }
                if (after == null || (after.taskRunning && after.motorsEnabled)) {
                    setMotors(false)
                    quiet = 0
                } else {
                    quiet++
                }
            }
        }
        failure?.let { throw it }
    }

    /**
     * Leaving the rig: the laser and the light off — always, whoever switched
     * them on — and the move and the spin this client started stopped. Motion
     * started by another client (the browser on the Orbiter server) is not
     * this client's to stop on its way out; [stop] is there for that. A lease
     * this client holds is given back. Nothing is switched on any more until
     * [resume].
     *
     * Each step is tried even when another fails; returns what could not be
     * done. The switch-offs wait for a switch-on that is still on its way, so
     * they land after it.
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
        // First what cannot wait; a move this client is still waiting on halts itself meanwhile.
        // The offs go out after a moment at most, and once more when a switch-on that was still
        // on its way has landed — the second time is what counts then.
        val offs = {
            failed.removeAll { it.startsWith("laser off") || it.startsWith("spin stop") || it.startsWith("light off") }
            attempt("laser off") { setLaser(false) }
            ownSpin?.let { axis -> attempt("spin stop") { stopSpin(axis) } }
            attempt("light off") { setLight(RigLight.OFF) }
        }
        val quick = try {
            switching.tryLock(OFF_WAIT_MS, TimeUnit.MILLISECONDS)
        } catch (_: InterruptedException) {
            false
        }
        try {
            offs()
        } finally {
            if (quick) switching.unlock()
        }
        if (!quick) switching.withLock { offs() }
        own?.let { mine ->
            attempt("stop") {
                if (!haltOwn(mine, blind = false)) {
                    throw RigException(Kind.UNREACHABLE, "the rig does not show whether the move this phone started still runs")
                }
            }
        }
        if (leaseHeld) attempt("release control") { release() }
        return failed
    }

    // ── the control lease ───────────────────────────────────────────────────

    /**
     * Claims the rig's control lease for [ttlS] seconds (5…120): while it is
     * held, the rig refuses state-changing requests from everyone else.
     * Claiming again renews it. [force] takes it from another holder.
     * Throws [Kind.HELD], naming the holder, when another client has it.
     *
     * For work that must not be interleaved with another client's — a capture
     * plan. Manual control does not claim: it works as long as nobody holds
     * the lease.
     */
    fun claim(ttlS: Int = LEASE_TTL_S, force: Boolean = false): RigControl = switchingOn {
        require(owner.isNotEmpty()) { "no owner id" }
        if (features?.controlLease == false) throw noLease()
        val r = request("POST", "/control/claim", RigBody.claim(owner, label, ttlS, force))
        if (r.code == 404 || r.code == 405) throw noLease()
        // a refusal as "held" ends what this client held; any other failure of a renewal leaves the lease where it is
        val granted = parseControl(expect200(r))
        leaseTtlS = ttlS
        leaseUntilNs = nanoTime() + (granted.expiresInS ?: ttlS) * 1_000_000_000L
        leaseHeld = true
        granted
    }

    /** Extends the lease this client holds by its time to live. Throws [Kind.HELD] when another client took it meanwhile. */
    fun renew(): RigControl = claim(leaseTtlS, force = false)

    /** Gives the lease back. A rig that no longer knows it, or where another client has it by now, is not an error. */
    fun release() {
        require(owner.isNotEmpty()) { "no owner id" }
        // given up only once the rig has answered: a release that never arrived leaves it held
        val r = request("POST", "/control/release", RigBody.release(owner))
        if (r.code == 200 || r.code == 404 || r.code == 405) {
            leaseHeld = false
            return
        }
        val e = refused(r)
        if (e.kind != Kind.HELD) throw e
        leaseHeld = false
    }

    private fun noLease() = RigException(Kind.REFUSED, "this rig's firmware has no control lease")

    // ── levelling ───────────────────────────────────────────────────────────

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

    // ── transport ───────────────────────────────────────────────────────────

    /** [t1Ns] and [t4Ns]: the request's [clock][request] just before it went out and once the reply was in; 0 without one. */
    private class Reply(val code: Int, val body: String, val t1Ns: Long = 0, val t4Ns: Long = 0)

    private fun expect200(r: Reply): String = if (r.code == 200) r.body else throw refused(r)

    private fun refused(r: Reply): RigException {
        if (r.code == 409) {
            parseHeld(r.body)?.let { holder ->
                // whatever this client thought it held, it does not
                leaseHeld = false
                return RigException(Kind.HELD, "the rig is controlled by ${holder.name}", 409, holder = holder)
            }
        }
        val why = parseMessage(r.body) ?: if (r.code == 409) "busy" else "HTTP ${r.code}"
        return RigException(Kind.REFUSED, "the rig refused: $why", r.code)
    }

    private fun request(method: String, path: String, body: String? = null, clock: (() -> Long)? = null): Reply {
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
            // The rig lets state-changing requests through a held lease only from its holder.
            // Sent always, not only while this client believes it holds the lease: a lease the
            // rig still has for this install — a release that got lost, the app restarted —
            // would otherwise lock the phone out of its own rig. Without a lease it means nothing.
            if (owner.isNotEmpty()) conn.setRequestProperty(OWNER_HEADER, owner)
            val bytes = body?.toByteArray(Charsets.UTF_8)
            if (bytes != null) {
                conn.doOutput = true
                conn.setRequestProperty("Content-Type", "application/json")
                // the firmware needs a Content-Length; a fixed-length body is also never re-sent
                conn.setFixedLengthStreamingMode(bytes.size)
            }
            conn.connect()
            connected = true
            // the connection is up: what follows is the request itself
            val t1 = clock?.invoke() ?: 0L
            if (bytes != null) conn.outputStream.use { it.write(bytes) }
            val code = conn.responseCode
            val stream = if (code >= 400) conn.errorStream else conn.inputStream
            val text = stream?.use { it.readBytes().toString(Charsets.UTF_8) } ?: ""
            return Reply(code, text, t1, clock?.invoke() ?: 0L)
        } catch (e: SocketTimeoutException) {
            if (connected) throw RigException(Kind.TIMEOUT, "the rig at $baseUrl did not answer $path in time", cause = e, sent = true)
            throw RigException(Kind.UNREACHABLE, "no rig answers at $baseUrl (connection timed out)", cause = e)
        } catch (e: IOException) {
            if (connected) {
                throw RigException(
                    Kind.UNREACHABLE, "the connection to the rig at $baseUrl broke (${e.message ?: e.javaClass.simpleName})",
                    cause = e, sent = true,
                )
            }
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
        /** Looks at the rig, [HALT_POLL_MS] apart, while halting a task: for it to show up, and to stay halted. */
        const val HALT_POLLS = 25
        const val HALT_POLL_MS = 100L
        /** And no longer than this in all, however slowly the rig answers. */
        const val HALT_BUDGET_NS = 6_000_000_000L
        /** How far two readings of the rig's start may differ and still be the same start. */
        const val BOOT_SLACK_NS = 5_000_000_000L
        /** A task the runner has not shown this long after its `202` is not going to start. */
        const val START_WINDOW_NS = 2_000_000_000L
        /** Looks after a cut of the motors, to see that it held. */
        const val CUT_CHECKS = 4
        /** Looks for a move whose `202` was lost. */
        const val LOST_MOVE_POLLS = 5
        /** How long a switch-off waits for a switch-on still on its way. */
        const val OFF_WAIT_MS = 1500L
        /** The lease's time to live when none is given; the firmware takes 5…120 s. */
        const val LEASE_TTL_S = 15
        /** The most samples one `GET /poses` returns. */
        const val POSES_MAX = 256
        const val OWNER_HEADER = "X-Orbiter-Owner"
        /** How firmware names a task its stop ended ("cancelled"). */
        private val STOP_WORDS = listOf("cancel", "stop", "abort")
    }
}
