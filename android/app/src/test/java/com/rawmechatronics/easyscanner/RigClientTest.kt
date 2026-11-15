package com.rawmechatronics.easyscanner

import com.rawmechatronics.easyscanner.RigException.Kind
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.net.ServerSocket
import java.util.concurrent.CountDownLatch

/** [RigClient] against [FakeRig] on the loopback interface; the client's clock is the test's. */
class RigClientTest {
    private var nowNs = 0L
    private val rig = FakeRig().also { it.clockMs = { nowNs / 1_000_000L } }
    private val client = client()

    private fun client(readTimeoutMs: Int = 2000) = RigClient(
        rig.baseUrl,
        connectTimeoutMs = 2000,
        readTimeoutMs = readTimeoutMs,
        nanoTime = { nowNs },
        sleep = { ms -> nowNs += ms * 1_000_000L },
        owner = "phone-1",
        label = "EasyScanner Test",
    )

    @After
    fun tearDown() {
        rig.close()
        // nothing was sent that the real firmware accepts and then misbehaves on
        assertEquals(emptyList<String>(), rig.violations)
    }

    private fun failsWith(kind: Kind, block: () -> Unit): RigException {
        try {
            block()
        } catch (e: RigException) {
            assertEquals(e.message, kind, e.kind)
            return e
        }
        fail("no $kind")
        throw AssertionError()
    }

    /** Runs [block] on another thread and waits for it: a second client action in the middle of a request. */
    private fun meanwhile(block: () -> Unit) = Thread(block).apply { start() }.join()

    /** The firmware with the control lease and `/stop`, and a client that has read its `/health`. */
    private fun newFirmware() {
        rig.control = true
        client.health()
        rig.requests.clear()
    }

    // ── state, health, switches ─────────────────────────────────────────────

    @Test
    fun readsStateAndHealth() {
        val h = client.health()
        assertEquals(1, h.apiVersion)
        assertEquals(ElevationLimits(-25.0, 90.0), client.limits)
        assertFalse(client.hasStop)
        val s = client.state()
        assertEquals(48.655, s.azimuthDeg, 1e-9)
        assertEquals(-25.863, s.elevationDeg, 1e-3)
        assertNull(s.control)
        assertEquals(listOf("GET /health", "GET /state"), rig.requests)
    }

    @Test
    fun worksWithFirmwareWithoutTheNewerFields() {
        rig.oldFirmware = true
        val h = client.health()
        assertEquals(null, h.apiVersion)
        assertEquals(ElevationLimits.DEFAULT, client.limits)
        assertEquals("idle", client.state().state)
        client.setLight(RigLight.CROSS)
        assertEquals("cross", rig.light)
        // a move cannot be followed without the runner: none is started, and it says why
        val e = failsWith(Kind.BAD_REPLY) { client.move(azimuthDeg = 10.0) }
        assertTrue(e.message!!, e.message!!.contains("runner"))
        assertEquals(0, rig.count("POST /move"))
        // also when no state was read before
        failsWith(Kind.BAD_REPLY) { client().move(azimuthDeg = 10.0) }
        assertEquals(0, rig.count("POST /move"))
    }

    @Test
    fun refusesADeviceThatIsNotARigOrSpeaksANewerApi() {
        rig.intercept = { _, path, _ -> if (path == "/health") FakeRig.Response(200, """{"status":"ok","device":"Printer"}""") else null }
        failsWith(Kind.BAD_REPLY) { client.health() }
        rig.intercept = { _, path, _ -> if (path == "/health") FakeRig.Response(200, """{"status":"ok","device":"Orbiter","api_version":2}""") else null }
        val e = failsWith(Kind.BAD_REPLY) { client.health() }
        assertTrue(e.message!!, e.message!!.contains("API version 2"))
    }

    @Test
    fun switchesMotorsLightAndLaser() {
        client.setMotors(true)
        client.setLight(RigLight.PARALLEL)
        client.setLaser(true)
        assertTrue(rig.motors)
        assertEquals("parallel", rig.light)
        assertTrue(rig.laser)
        client.setLaser(false)
        client.setLight(RigLight.OFF)
        client.setMotors(false)
        assertFalse(rig.laser)
        assertEquals("off", rig.light)
        assertFalse(rig.motors)
        assertEquals(
            listOf(
                // motors on first looks whether a task still runs
                "GET /state", """POST /motors {"enabled":true}""",
                """POST /light {"mode":"parallel"}""", """POST /laser {"enabled":true}""",
                """POST /laser {"enabled":false}""", """POST /light {"mode":"off"}""", """POST /motors {"enabled":false}""",
            ),
            rig.requests,
        )
        // the owner goes out with every request; without a lease it means nothing to the rig
        assertEquals("phone-1", rig.lastOwnerHeader)
    }

    // ── move and wait ───────────────────────────────────────────────────────

    @Test
    fun aMoveReturnsWhenTheRunnerSaysDone() {
        rig.movePolls = 3
        val out = client.move(azimuthDeg = 90.0, elevationDeg = 10.0)
        assertTrue(out.toString(), out is MoveOutcome.Done)
        val s = (out as MoveOutcome.Done).state
        assertEquals(90.0, s.azimuthDeg, 1e-3)
        assertEquals(10.0, s.elevationDeg, 1e-3)
        // one look at the state first: is there a runner to follow the move by
        assertEquals(
            listOf("GET /state", """POST /move {"azimuth_deg":90.000,"elevation_deg":10.000,"timeout_ms":15000}"""),
            rig.requests.take(2),
        )
        assertEquals(1 + 3, rig.count("GET /state"))
        assertEquals(3 * RigClient.MOVE_POLL_MS * 1_000_000L, nowNs)
    }

    @Test
    fun aMoveIsNotDoneWhileTheTaskBeforeIsStillShown() {
        // the task before ended "done"; the state shows it until the runner starts the new one
        rig.runnerId = 6
        rig.runnerStatus = "done"
        rig.snapshotLag = 2
        rig.movePolls = 2
        val out = client.move(elevationDeg = 0.0)
        assertTrue(out.toString(), out is MoveOutcome.Done)
        assertEquals(0.0, (out as MoveOutcome.Done).state.elevationDeg, 1e-3)
        assertEquals(1 + 2 + 2, rig.count("GET /state"))
    }

    @Test
    fun aMoveTheRigGivesUpOnFailsOrTimesOut() {
        rig.moveEnds = "error"
        assertTrue(client.move(azimuthDeg = 10.0) is MoveOutcome.Failed)
        rig.moveEnds = "timeout"
        assertEquals(MoveOutcome.TimedOut(byRig = true), client.move(azimuthDeg = 10.0))
    }

    @Test
    fun aMoveThatNeverEndsTimesOutOnTheAppsClock() {
        rig.movePolls = -1
        val out = client.move(azimuthDeg = 10.0, timeoutMs = 2000)
        assertEquals(MoveOutcome.TimedOut(byRig = false), out)
        assertEquals((2000 + RigClient.MOVE_GRACE_MS).toLong(), nowNs / 1_000_000L)
        assertEquals("""POST /move {"azimuth_deg":10.000,"timeout_ms":2000}""", rig.requests[1])
    }

    @Test
    fun aBusyRigStartsNothing() {
        rig.busy = true
        assertEquals(MoveOutcome.Busy, client.move(azimuthDeg = 10.0))
        assertEquals(listOf("GET /state", """POST /move {"azimuth_deg":10.000,"timeout_ms":15000}"""), rig.requests)
        assertEquals(0L, nowNs)
    }

    @Test
    fun aRigThatDropsOffTheNetworkMidMoveIsAnErrorNotAnOutcome() {
        rig.movePolls = -1
        var polls = 0
        rig.intercept = { _, path, _ ->
            if (path == "/state" && ++polls == 3) rig.close()
            null
        }
        val e = failsWith(Kind.UNREACHABLE) { client.move(elevationDeg = 30.0) }
        assertTrue(e.message!!, e.message!!.contains("may still be moving"))
    }

    @Test
    fun oneLostStateReadDoesNotEndAMove() {
        rig.movePolls = 4
        var polls = 0
        rig.intercept = { _, path, _ -> if (path == "/state" && ++polls == 3) FakeRig.Response(200, "garbage") else null }
        assertTrue(client.move(azimuthDeg = 10.0) is MoveOutcome.Done)
    }

    @Test
    fun aTaskStartedByAnotherClientEndsTheWait() {
        rig.movePolls = -1
        var polls = 0
        rig.intercept = { _, path, _ ->
            if (path == "/state" && ++polls == 3) rig.runnerId += 1
            null
        }
        val out = client.move(azimuthDeg = 10.0)
        assertTrue(out.toString(), out is MoveOutcome.Failed)
    }

    @Test
    fun aMoveWhoseAnswerIsLostIsHalted() {
        // weak Wi-Fi: the rig took the move and started it, the 202 never arrived
        val c = client(readTimeoutMs = 300)
        c.state()
        rig.movePolls = -1
        rig.loseMoveReply = true
        val e = failsWith(Kind.TIMEOUT) { c.move(azimuthDeg = 200.0) }
        assertTrue(e.message!!, e.message!!.contains("may have started") && e.message!!.contains("halted"))
        assertEquals(1, rig.count("POST /move"))
        assertFalse(rig.motors)
    }

    @Test
    fun aLostRefusalDoesNotHaltTheMoveOfAnotherClient() {
        // the browser's move is running; the phone's /move was answered "busy", and the answer got lost.
        // The running move is not the task right after the one seen before: it is not the phone's.
        for (newer in listOf(false, true)) {
            if (newer) newFirmware()
            val c = client(readTimeoutMs = 300)
            if (newer) c.health()
            rig.startForeignMove()
            rig.loseMoveReply = true
            rig.requests.clear()
            val e = failsWith(Kind.TIMEOUT) { c.move(azimuthDeg = 200.0) }
            assertFalse(e.message!!, e.message!!.contains("halted"))
            assertEquals("running", rig.runnerStatus)
            assertTrue(rig.motors)
            assertEquals(0, rig.count("POST /motors"))
            assertEquals(0, rig.count("POST /stop"))
            rig.loseMoveReply = false
            rig.runnerStatus = "done"
        }
    }

    @Test
    fun aMoveOfAnotherClientThatFollowsARefusedOneIsNotHalted() {
        // The browser's capture runs move after move. Its move was running when the phone's was sent
        // and refused as busy; the answer got lost; by the time the phone looks, the browser's next
        // move is in the slot — under the very number the phone's would have had.
        val c = client(readTimeoutMs = 300)
        rig.startForeignMove()
        rig.loseMoveReply = true
        rig.intercept = { _, path, _ ->
            if (path == "/move") {
                rig.runnerStatus = "done"
                rig.startForeignMove()
                FakeRig.Response(409, """{"status":"busy"}""")
            } else null
        }
        val e = failsWith(Kind.TIMEOUT) { c.move(azimuthDeg = 200.0) }
        assertTrue(e.message!!, e.message!!.contains("press STOP"))
        assertEquals(2L, rig.runnerId)
        assertEquals("running", rig.runnerStatus)
        assertTrue(rig.motors)
        assertEquals(0, rig.count("POST /motors"))
        // and leaving later does not take it for the phone's either
        rig.intercept = null
        rig.loseMoveReply = false
        assertEquals(emptyList<String>(), c.safeOff())
        assertTrue(rig.motors)
    }

    @Test
    fun aStopPressedBetweenTheTapAndTheMoveBeingSentStopsIt() {
        // the mark is read when the jog is tapped; the move runs later, on the command thread
        val mark = client.stopMark()
        client.stop()
        assertEquals(MoveOutcome.Stopped, client.move(azimuthDeg = 10.0, since = mark))
        assertEquals(0, rig.count("POST /move"))
    }

    @Test
    fun elevationOutsideTheTravelIsNotSent() {
        for (el in listOf(-25.5, 90.01, 180.0, Double.NaN)) {
            val out = client.move(elevationDeg = el)
            assertTrue(out.toString(), out is MoveOutcome.OutOfRange)
        }
        assertTrue(rig.requests.isEmpty())
        // the ends of the travel are inside it
        rig.movePolls = 1
        assertTrue(client.move(elevationDeg = -25.0) is MoveOutcome.Done)
        assertTrue(client.move(elevationDeg = 90.0) is MoveOutcome.Done)
    }

    @Test
    fun theRigsOwnLimitsReplaceTheDefault() {
        rig.intercept = { _, path, _ ->
            if (path == "/health") {
                FakeRig.Response(200, """{"status":"ok","device":"Orbiter","api_version":1,"capabilities":{"elevation":{"min_deg":-10,"max_deg":60}}}""")
            } else null
        }
        client.health()
        assertEquals(ElevationLimits(-10.0, 60.0), client.limits)
        assertTrue(client.move(elevationDeg = -20.0) is MoveOutcome.OutOfRange)
        assertTrue(client.move(elevationDeg = 75.0) is MoveOutcome.OutOfRange)
        assertEquals(0, rig.count("POST /move"))
    }

    // ── stop, on a rig without /stop ────────────────────────────────────────

    @Test
    fun stopWithNothingMovingSendsNothingAndLeavesTheMotorsAlone() {
        rig.motors = true
        client.stop()
        assertTrue(rig.motors)
        // no /spin/stop with nothing spinning: the firmware would release a mutex it may not hold
        assertEquals(listOf("GET /state"), rig.requests)
    }

    @Test
    fun stopEndsASpinOnTheAxisThatSpins() {
        rig.motors = true
        rig.spinningEl = true
        client.stop()
        assertFalse(rig.spinningEl)
        assertTrue(rig.motors)
        assertEquals(listOf("GET /state", """POST /spin/stop {"axis":"el"}"""), rig.requests)

        rig.requests.clear()
        rig.spinningAz = true
        rig.spinningEl = true
        client.stop()
        assertFalse(rig.spinningAz || rig.spinningEl)
        assertEquals("""POST /spin/stop {"axis":"both"}""", rig.requests[1])
    }

    @Test
    fun aSpinThatWillNotStopIsHaltedByTheMotors() {
        rig.motors = true
        rig.spinningAz = true
        rig.intercept = { _, path, _ -> if (path == "/spin/stop") FakeRig.Response(500, """{"status":"error","message":"spin stop failed"}""") else null }
        failsWith(Kind.REFUSED) { client.stop() }
        assertFalse(rig.motors)
    }

    @Test
    fun stopWithoutAReadableStateCutsTheMotors() {
        rig.motors = true
        rig.intercept = { _, path, _ -> if (path == "/state") FakeRig.Response(200, "garbage") else null }
        client.stop()
        assertFalse(rig.motors)
    }

    @Test
    fun stopHaltsAMoveAnotherClientStarted() {
        // Stop is for everything, whoever started it
        rig.startForeignMove()
        assertFalse(client.stop())
        assertFalse(rig.motors)
        assertEquals(0, rig.count("POST /spin/stop"))
    }

    @Test
    fun stopDuringAMoveCutsTheMotorsAndEndsTheWait() {
        rig.movePolls = -1
        var polls = 0
        rig.intercept = { _, path, _ ->
            if (path == "/state" && ++polls == 3) meanwhile { client.stop() }
            null
        }
        assertEquals(MoveOutcome.Stopped, client.move(azimuthDeg = 200.0))
        assertFalse(rig.motors)
        assertTrue(rig.count("""POST /motors {"enabled":false}""") >= 1)
        assertEquals(0, rig.count("POST /spin/stop"))
    }

    @Test
    fun aStopThatCameBeforeTheMoveArrivedStillHaltsIt() {
        // Stop pressed right after the jog button: the stop reads the rig before the /move is there.
        // The runner starts the move a moment after the 202 and switches the motors on then:
        // a cut before that would be undone, so the move waits for its task to show and cuts after.
        rig.movePolls = -1
        rig.snapshotLag = 3
        rig.intercept = { _, path, _ ->
            if (path == "/move") meanwhile { client.stop() }
            null
        }
        assertEquals(MoveOutcome.Stopped, client.move(elevationDeg = 30.0))
        assertEquals(1, rig.count("POST /move"))
        assertEquals("running", rig.runnerStatus)
        assertFalse(rig.motors)
    }

    @Test
    fun aStopBeforeTheRunnerStartsTheTaskStillHaltsIt() {
        // after the 202 the state still shows the task before for a moment: a stop then sees "idle"
        rig.movePolls = -1
        rig.snapshotLag = 2
        var polls = 0
        rig.intercept = { _, path, _ ->
            if (path == "/state" && ++polls == 2) meanwhile { client.stop() }
            null
        }
        assertEquals(MoveOutcome.Stopped, client.move(azimuthDeg = 120.0))
        assertFalse(rig.motors)
    }

    @Test
    fun aStoppedMoveThatHadAlreadyArrivedLeavesTheMotorsOn() {
        // the move finished in the same moment: the arm is held where it arrived
        rig.movePolls = 0
        var polls = 0
        rig.intercept = { _, path, _ ->
            if (path == "/state" && ++polls == 2) meanwhile { client.stop() }
            null
        }
        // either answer is right for the wait; what matters is that the arm is not dropped
        val out = client.move(azimuthDeg = 120.0)
        assertTrue(out.toString(), out is MoveOutcome.Done || out == MoveOutcome.Stopped)
        assertTrue(rig.motors)
    }

    @Test
    fun afterAStopTheMotorsAreNotSwitchedOnWhileTheTaskStillRuns() {
        // that firmware cannot abort a move: with the motors cut it steps on until its timeout,
        // and motors on would let the arm drive on to the old target
        rig.movePolls = -1
        assertEquals(MoveOutcome.TimedOut(byRig = false), client.move(azimuthDeg = 10.0, timeoutMs = 500))
        client.stop()
        assertFalse(rig.motors)
        val e = failsWith(Kind.REFUSED) { client.setMotors(true) }
        assertTrue(e.message!!, e.message!!.contains("still running"))
        assertFalse(rig.motors)
        assertEquals(0, rig.count("""POST /motors {"enabled":true}"""))

        // the firmware's own timeout ends the task
        rig.runnerStatus = "timeout"
        client.setMotors(true)
        assertTrue(rig.motors)
    }

    // ── stop, on a rig with /stop ───────────────────────────────────────────

    @Test
    fun theRigsOwnStopIsUsedWhenItHasOne() {
        newFirmware()
        assertTrue(client.hasStop)
        rig.spinningAz = true
        rig.startForeignMove()
        // one request: the firmware aborts the move and the spins and keeps the drivers holding
        assertTrue(client.stop())
        assertEquals(listOf("POST /stop {}"), rig.requests)
        assertEquals("cancelled", rig.runnerStatus)
        assertFalse(rig.spinningAz)
        assertTrue(rig.motors)
    }

    @Test
    fun stoppingAMoveWithTheRigsStopKeepsTheArmHeld() {
        newFirmware()
        rig.movePolls = -1
        var polls = 0
        rig.intercept = { _, path, _ ->
            if (path == "/state" && ++polls == 3) meanwhile { client.stop() }
            null
        }
        assertEquals(MoveOutcome.Stopped, client.move(elevationDeg = 40.0))
        assertEquals("cancelled", rig.runnerStatus)
        assertTrue(rig.motors)
        assertEquals(0, rig.count("POST /motors"))
    }

    @Test
    fun aStopBeforeTheRunnerStartsTheTaskIsRepeatedUntilItHolds() {
        // a /stop that arrives before the task exists may find nothing to stop
        newFirmware()
        rig.movePolls = -1
        rig.snapshotLag = 3
        rig.intercept = { _, path, _ ->
            if (path == "/move") meanwhile { client.stop() }
            null
        }
        assertEquals(MoveOutcome.Stopped, client.move(azimuthDeg = 300.0))
        assertEquals("cancelled", rig.runnerStatus)
        assertTrue(rig.count("POST /stop") >= 2)
        assertEquals(0, rig.count("POST /motors"))
    }

    @Test
    fun theRigsStopCatchesATaskThatIsStillQueued() {
        // the firmware keeps a stop request for the task it was sent for: the runner does not even start it
        newFirmware()
        rig.movePolls = -1
        rig.snapshotLag = 3
        var polls = 0
        rig.intercept = { _, path, _ ->
            if (path == "/state" && ++polls == 2) meanwhile { client.stop() }
            null
        }
        assertEquals(MoveOutcome.Stopped, client.move(azimuthDeg = 300.0))
        assertEquals("cancelled", rig.runnerStatus)
        assertFalse(rig.motors)
    }

    @Test
    fun aMoveStoppedFromAnotherClientEndsAsStopped() {
        newFirmware()
        rig.movePolls = -1
        var polls = 0
        rig.intercept = { _, path, _ ->
            // the browser presses its stop
            if (path == "/state" && ++polls == 3) rig.runnerStatus = "cancelled"
            null
        }
        assertEquals(MoveOutcome.Stopped, client.move(azimuthDeg = 300.0))
        assertEquals(0, rig.count("POST /stop"))
    }

    @Test
    fun aRigThatAdvertisesStopButDoesNotHaveItIsStoppedTheOldWay() {
        newFirmware()
        rig.stopRouteMissing = true
        rig.startForeignMove()
        // and says that the axes may be free, not that the rig holds them
        assertFalse(client.stop())
        assertEquals(1, rig.count("POST /stop"))
        assertFalse(rig.motors)
    }

    // ── leaving ─────────────────────────────────────────────────────────────

    @Test
    fun leavingSwitchesTheLaserAndTheLightOffAndLeavesOthersMotionAlone() {
        // the browser on the Orbiter server is driving: its move and its spin are not the phone's to stop
        for (newer in listOf(false, true)) {
            if (newer) newFirmware()
            rig.laser = true
            rig.light = "neutral"
            rig.spinningAz = true
            rig.startForeignMove()
            rig.requests.clear()
            assertEquals(emptyList<String>(), client.safeOff())
            assertFalse(rig.laser)
            assertEquals("off", rig.light)
            assertTrue(rig.spinningAz)
            assertEquals("running", rig.runnerStatus)
            assertTrue(rig.motors)
            assertEquals(listOf("""POST /laser {"enabled":false}""", """POST /light {"mode":"off"}"""), rig.requests)
            client.resume()
            rig.runnerStatus = "done"
        }
    }

    /** A move of this client's that is still running, its wait having ended on a rig that stopped answering. */
    private fun ownMoveLeftRunning() {
        rig.movePolls = -1
        var polls = 0
        rig.intercept = { _, path, _ -> if (path == "/state" && ++polls in 3..6) FakeRig.Response(200, "garbage") else null }
        failsWith(Kind.BAD_REPLY) { client.move(azimuthDeg = 10.0) }
        rig.intercept = null
        assertEquals("running", rig.runnerStatus)
        assertTrue(rig.motors)
        rig.requests.clear()
    }

    @Test
    fun leavingHaltsTheMoveThisClientStarted() {
        rig.laser = true
        rig.light = "cross"
        ownMoveLeftRunning()
        assertEquals(emptyList<String>(), client.safeOff())
        assertFalse(rig.laser)
        assertEquals("off", rig.light)
        assertFalse(rig.motors)
        // the laser and the light first: they do not wait for the halt
        assertEquals(listOf("""POST /laser {"enabled":false}""", """POST /light {"mode":"off"}"""), rig.requests.take(2))
    }

    @Test
    fun leavingWhileTheMoveIsStillBeingSentHaltsItToo() {
        // the jog was tapped, Home was pressed before the rig answered the /move
        for (newer in listOf(false, true)) {
            if (newer) newFirmware()
            rig.movePolls = -1
            var done = false
            rig.intercept = { _, path, _ ->
                // only the leaving itself, not the switch-off that follows it: the move must halt its own task
                if (path == "/move" && !done) {
                    done = true
                    client.leave()
                }
                null
            }
            assertEquals(MoveOutcome.Stopped, client.move(azimuthDeg = 10.0))
            if (newer) assertEquals("cancelled", rig.runnerStatus) else assertFalse(rig.motors)
            assertEquals(emptyList<String>(), client.safeOff())
            rig.intercept = null
            client.resume()
            rig.runnerStatus = "done"
        }
    }

    @Test
    fun aMoveOfThisClientsThatCanNoLongerBeRunningIsNotStoppedOnLeaving() {
        // past the firmware's own timeout the task is over, whatever became of it:
        // what runs in the slot now, under whatever number, is somebody else's
        ownMoveLeftRunning()
        nowNs += (RigClient.MOVE_TIMEOUT_MS + RigClient.MOVE_GRACE_MS) * 1_000_000L
        assertEquals(emptyList<String>(), client.safeOff())
        assertTrue(rig.motors)
        assertEquals(0, rig.count("POST /motors"))
        assertEquals(0, rig.count("GET /state"))
    }

    @Test
    fun aRigThatRestartedIsNotStoppedOnLeavingForAMoveFromBefore() {
        // the phone's move was task 6; the rig restarted and the browser's move is its task 1
        rig.runnerId = 5
        rig.runnerStatus = "done"
        ownMoveLeftRunning()
        rig.reboot()
        rig.startForeignMove()
        nowNs += 5_000_000_000L
        rig.requests.clear()
        assertEquals(emptyList<String>(), client.safeOff())
        assertEquals("running", rig.runnerStatus)
        assertTrue(rig.motors)
        assertEquals(0, rig.count("POST /motors"))
    }

    @Test
    fun aRigThatRestartedAndCountsToTheSameNumberIsNotStoppedOnLeaving() {
        // freshly started, the phone's jog is task 1; the rig resets; the browser's move is task 1 again
        client.health()
        ownMoveLeftRunning()
        assertEquals(1L, rig.runnerId)
        nowNs += 6_000_000_000L
        rig.reboot()
        rig.startForeignMove()
        assertEquals(1L, rig.runnerId)
        nowNs += 2_000_000_000L
        rig.requests.clear()
        assertEquals(emptyList<String>(), client.safeOff())
        assertEquals("running", rig.runnerStatus)
        assertTrue(rig.motors)
        assertEquals(0, rig.count("POST /motors"))

        // the same task on a rig that did not restart is still this phone's
        val other = client()
        other.health()
        rig.runnerStatus = "done"
        rig.movePolls = -1
        var polls = 0
        rig.intercept = { _, path, _ -> if (path == "/state" && ++polls in 3..6) FakeRig.Response(200, "garbage") else null }
        failsWith(Kind.BAD_REPLY) { other.move(azimuthDeg = 10.0) }
        rig.intercept = null
        assertEquals(emptyList<String>(), other.safeOff())
        assertFalse(rig.motors)
    }

    @Test
    fun onLeavingAMoveThatCannotBeSeenIsReportedNotStoppedBlind() {
        // the state cannot be read: the task in the slot may be the browser's by now
        newFirmware()
        ownMoveLeftRunning()
        rig.intercept = { _, path, _ -> if (path == "/state") FakeRig.Response(200, "garbage") else null }
        val failed = client.safeOff()
        assertEquals(1, failed.size)
        assertTrue(failed[0], failed[0].startsWith("stop:"))
        assertEquals(0, rig.count("POST /stop"))
        assertEquals(0, rig.count("POST /motors"))
        assertEquals("running", rig.runnerStatus)
    }

    @Test
    fun leavingDuringTheWaitEndsItAndHaltsTheMove() {
        newFirmware()
        rig.movePolls = -1
        var polls = 0
        var failed: List<String>? = null
        rig.intercept = { _, path, _ ->
            if (path == "/state" && ++polls == 3) meanwhile { failed = client.safeOff() }
            null
        }
        assertEquals(MoveOutcome.Stopped, client.move(azimuthDeg = 10.0))
        assertEquals(emptyList<String>(), failed)
        assertEquals("cancelled", rig.runnerStatus)
    }

    @Test
    fun leavingDuringTheWaitWithARigThatCannotBeSeenStopsNothingBlind() {
        // the wait ends because the screen was left, not because Stop was pressed:
        // with the state unreadable, the task in the slot may not be this phone's any more
        rig.movePolls = -1
        var polls = 0
        rig.intercept = { _, path, _ ->
            if (path == "/state" && ++polls == 3) client.leave()
            if (path == "/state" && polls >= 3) FakeRig.Response(200, "garbage") else null
        }
        // not "stopped": nothing was halted, and it says so
        val out = client.move(azimuthDeg = 10.0)
        assertTrue(out.toString(), out is MoveOutcome.Failed)
        assertEquals(0, rig.count("POST /motors"))
        assertTrue(rig.motors)
    }

    @Test
    fun aMoveThisClientStartedAndSawEndIsNoLongerItsToStop() {
        // the phone's jog arrived; then the browser starts a move; then the phone's screen is left
        rig.movePolls = 1
        assertTrue(client.move(azimuthDeg = 10.0) is MoveOutcome.Done)
        rig.startForeignMove()
        assertEquals(emptyList<String>(), client.safeOff())
        assertEquals("running", rig.runnerStatus)
        assertTrue(rig.motors)
    }

    @Test
    fun leavingTriesEveryStepAndReportsWhatFailed() {
        rig.laser = true
        rig.light = "cross"
        rig.intercept = { _, path, _ -> if (path == "/laser") FakeRig.Response(500, """{"status":"error","message":"output fault"}""") else null }
        val failed = client.safeOff()
        assertEquals(1, failed.size)
        assertTrue(failed[0], failed[0].startsWith("laser off") && failed[0].contains("output fault"))
        assertEquals("off", rig.light)

        // an unreachable rig: both are reported, none throws
        rig.close()
        assertEquals(listOf("laser off", "light off"), client.safeOff().map { it.substringBefore(':') })
    }

    @Test
    fun afterLeavingNothingIsSwitchedOnUntilResumed() {
        client.state()
        assertEquals(emptyList<String>(), client.safeOff())
        rig.requests.clear()
        failsWith(Kind.REFUSED) { client.setLaser(true) }
        failsWith(Kind.REFUSED) { client.setLight(RigLight.CROSS) }
        failsWith(Kind.REFUSED) { client.setMotors(true) }
        failsWith(Kind.REFUSED) { client.move(azimuthDeg = 10.0) }
        failsWith(Kind.REFUSED) { client.claim() }
        failsWith(Kind.REFUSED) { client.applyElevationZero(ZeroPlan(344.668, 343.705, -25.863, -24.9)) }
        assertTrue(rig.requests.toString(), rig.requests.isEmpty())
        assertEquals(344.668, rig.elZeroRawDeg, 0.0)

        // switching off is never refused
        client.setLaser(false)
        client.setLight(RigLight.OFF)
        client.setMotors(false)
        assertEquals(3, rig.requests.size)

        client.resume()
        client.setLaser(true)
        assertTrue(rig.laser)
    }

    @Test
    fun aLaserOnStillOnItsWayDoesNotOutliveLeaving() {
        // "Laser on" tapped, Home pressed before the rig answered
        val onItsWay = CountDownLatch(1)
        val release = CountDownLatch(1)
        rig.intercept = { _, path, body ->
            if (path == "/laser" && body.contains("true")) {
                onItsWay.countDown()
                release.await()
            }
            null
        }
        val on = Thread { client.setLaser(true) }.apply { start() }
        onItsWay.await()
        var failed: List<String>? = null
        val off = Thread { failed = client.safeOff() }.apply { start() }
        // the switch-off must wait for the switch-on; time for it to overtake if it could
        Thread.sleep(300)
        assertEquals(0, rig.count("""POST /laser {"enabled":false}"""))
        release.countDown()
        on.join()
        off.join()
        assertEquals(emptyList<String>(), failed)
        assertFalse(rig.laser)
    }

    @Test
    fun aLightOffTappedRightAfterALightOnLandsAfterIt() {
        val onItsWay = CountDownLatch(1)
        val release = CountDownLatch(1)
        rig.intercept = { _, path, body ->
            if (path == "/light" && body.contains("cross")) {
                onItsWay.countDown()
                release.await()
            }
            null
        }
        val on = Thread { client.setLight(RigLight.CROSS) }.apply { start() }
        onItsWay.await()
        val off = Thread { client.setLight(RigLight.OFF) }.apply { start() }
        Thread.sleep(200)
        release.countDown()
        on.join()
        off.join()
        assertEquals("off", rig.light)
    }

    // ── errors ──────────────────────────────────────────────────────────────

    @Test
    fun errorsSayWhatHappened() {
        // refused, with the rig's own words
        rig.intercept = { _, path, _ -> if (path == "/light") FakeRig.Response(400, """{"status":"error","message":"mode must be off, cross, parallel or neutral"}""") else null }
        val refused = failsWith(Kind.REFUSED) { client.setLight(RigLight.CROSS) }
        assertEquals(400, refused.httpCode)
        assertTrue(refused.message!!, refused.message!!.contains("mode must be"))

        // a reply that is not JSON
        rig.intercept = { _, _, _ -> FakeRig.Response(200, "<html>router login</html>") }
        failsWith(Kind.BAD_REPLY) { client.state() }

        // connected, no answer
        val hang = CountDownLatch(1)
        rig.intercept = { _, _, _ -> hang.await(); null }
        val late = failsWith(Kind.TIMEOUT) { client(readTimeoutMs = 200).state() }
        assertTrue(late.sent)
        hang.countDown()

        // nobody there
        val port = ServerSocket(0).use { it.localPort }
        val nobody = RigClient("http://127.0.0.1:$port", connectTimeoutMs = 1000)
        assertFalse(failsWith(Kind.UNREACHABLE) { nobody.state() }.sent)
    }

    // ── the control lease ───────────────────────────────────────────────────

    @Test
    fun claimsAFreeRigAndSendsItsOwnerFromThenOn() {
        newFirmware()
        assertFalse(client.holdsLease)
        val granted = client.claim()
        assertEquals(RigControl("phone-1", "EasyScanner Test", RigClient.LEASE_TTL_S), granted)
        assertTrue(client.holdsLease)
        assertEquals("phone-1", rig.leaseOwner)
        assertEquals("""POST /control/claim {"owner":"phone-1","label":"EasyScanner Test","ttl_s":15,"force":false}""", rig.requests[0])
        assertEquals(RigControl("phone-1", "EasyScanner Test", 15), client.state().control)

        // the rig lets the holder through, by its header
        client.setLaser(true)
        assertEquals("phone-1", rig.lastOwnerHeader)
        assertTrue(rig.laser)
        rig.movePolls = 1
        assertTrue(client.move(azimuthDeg = 10.0) is MoveOutcome.Done)
    }

    @Test
    fun aRigHeldByAnotherRefusesAndSaysWhoHoldsIt() {
        newFirmware()
        rig.claimFor("browser-7", "Orbiter UI", 30)
        assertEquals(RigControl("browser-7", "Orbiter UI", 30), client.state().control)

        val e = failsWith(Kind.HELD) { client.setLaser(true) }
        assertEquals(RigControl("browser-7", "Orbiter UI", 30), e.holder)
        assertTrue(e.message!!, e.message!!.contains("Orbiter UI"))
        assertFalse(rig.laser)
        failsWith(Kind.HELD) { client.setLight(RigLight.CROSS) }
        failsWith(Kind.HELD) { client.setMotors(true) }
        failsWith(Kind.HELD) { client.applyElevationZero(ZeroPlan(344.668, 343.705, -25.863, -24.9)) }
        // a held move is not "busy"
        failsWith(Kind.HELD) { client.move(azimuthDeg = 10.0) }
        assertEquals(0L, rig.runnerId)
        // and a plain claim does not take it
        assertEquals("Orbiter UI", failsWith(Kind.HELD) { client.claim() }.holder!!.label)
        assertFalse(client.holdsLease)
        assertEquals("browser-7", rig.leaseOwner)
    }

    @Test
    fun readingStoppingAndSwitchingOffAreNeverHeld() {
        newFirmware()
        rig.claimFor("browser-7", "Orbiter UI", 30)
        rig.laser = true
        rig.light = "cross"
        rig.startForeignMove()
        client.state()
        client.setLaser(false)
        client.setLight(RigLight.OFF)
        client.stop()
        assertEquals("cancelled", rig.runnerStatus)
        client.setMotors(false)
        assertFalse(rig.laser || rig.motors)
        assertEquals("off", rig.light)
        assertEquals(emptyList<String>(), client.safeOff())
        // leaving did not touch the browser's lease
        assertEquals("browser-7", rig.leaseOwner)
    }

    @Test
    fun aForcedClaimTakesTheRigOver() {
        newFirmware()
        rig.claimFor("browser-7", "Orbiter UI", 30)
        val granted = client.claim(ttlS = 20, force = true)
        assertEquals("phone-1", granted.owner)
        assertEquals("phone-1", rig.leaseOwner)
        assertTrue(rig.requests[0], rig.requests[0].endsWith(""""ttl_s":20,"force":true}"""))
        assertTrue(client.holdsLease)
        client.setLaser(true)
        assertTrue(rig.laser)
    }

    @Test
    fun renewingKeepsTheLease() {
        newFirmware()
        client.claim(ttlS = 10)
        for (round in 1..3) {
            rig.pass(8.0)
            nowNs += 8_000_000_000L
            assertEquals(RigControl("phone-1", "EasyScanner Test", 10), client.renew())
            assertTrue(client.holdsLease)
        }
        // 24 s after a 10 s claim: still the phone's, and its laser still on
        client.setLaser(true)
        rig.pass(8.0)
        assertEquals("phone-1", rig.leaseOwner)
        assertTrue(rig.laser)
    }

    @Test
    fun aReleasedLeaseIsFreeForOthers() {
        newFirmware()
        client.claim()
        client.release()
        assertFalse(client.holdsLease)
        assertNull(rig.leaseOwner)
        assertNull(client.state().control)
        // the phone goes on by hand, without a lease
        client.setLaser(true)
        assertTrue(rig.laser)
        // until somebody else holds the rig
        rig.claimFor("browser-7", "Orbiter UI", 30)
        failsWith(Kind.HELD) { client.setLight(RigLight.CROSS) }
    }

    @Test
    fun aLeaseThatRunsOutIsGoneOnBothSides() {
        newFirmware()
        client.claim(ttlS = 10)
        client.setLaser(true)
        client.setLight(RigLight.CROSS)
        // nobody renews: the firmware lets the lease go and switches the laser and the light off
        rig.pass(11.0)
        nowNs += 11_000_000_000L
        assertFalse(client.holdsLease)
        assertNull(rig.leaseOwner)
        assertFalse(rig.laser)
        assertEquals("off", rig.light)
        assertNull(client.state().control)
        // the rig is free again, and the phone drives it by hand
        client.setLaser(true)
        assertTrue(rig.laser)
        // renewing a lease that ran out claims it anew
        client.renew()
        assertEquals("phone-1", rig.leaseOwner)
        assertTrue(client.holdsLease)
    }

    @Test
    fun aLeaseTakenByAnotherIsNoticedAtTheNextCommand() {
        newFirmware()
        client.claim()
        // the browser forces its way in
        rig.claimFor("browser-7", "Orbiter UI", 30)
        assertTrue(client.holdsLease)
        val e = failsWith(Kind.HELD) { client.setLaser(true) }
        assertEquals("browser-7", e.holder!!.owner)
        assertFalse(client.holdsLease)
        assertEquals("Orbiter UI", failsWith(Kind.HELD) { client.renew() }.holder!!.label)
    }

    @Test
    fun givingBackALeaseAnotherHasTakenIsNoFailure() {
        newFirmware()
        client.claim()
        rig.claimFor("browser-7", "Orbiter UI", 30)
        // the phone has not noticed; the rig answers "held" to its release
        client.release()
        assertFalse(client.holdsLease)
        assertEquals("browser-7", rig.leaseOwner)
        // and leaving reports nothing
        client.claim(force = true)
        rig.claimFor("browser-7", "Orbiter UI", 30)
        assertEquals(emptyList<String>(), client.safeOff())
        assertEquals("browser-7", rig.leaseOwner)
    }

    @Test
    fun aRenewalThatFailsForAnotherReasonLeavesTheLeaseWhereItIs() {
        newFirmware()
        client.claim(ttlS = 30)
        rig.intercept = { _, path, _ -> if (path == "/control/claim") FakeRig.Response(500, """{"status":"error","message":"out of memory"}""") else null }
        failsWith(Kind.REFUSED) { client.renew() }
        rig.intercept = null
        // the rig still holds it for the phone, and the phone still says so
        assertTrue(client.holdsLease)
        client.setLaser(true)
        assertEquals("phone-1", rig.lastOwnerHeader)
        assertTrue(rig.laser)
    }

    @Test
    fun movingToAnotherNetworkKeepsTheLeaseAndTheMove() {
        // the phone re-joined the Wi-Fi: the same client goes on over the new network
        newFirmware()
        client.claim()
        ownMoveLeftRunning()
        var over = 0
        client.rebind { url -> over++; url.openConnection() }
        assertTrue(client.holdsLease)
        client.setLaser(true)
        assertEquals("phone-1", rig.lastOwnerHeader)
        assertTrue(over > 0)
        // it still knows the move is its own, and gives the lease back
        assertEquals(emptyList<String>(), client.safeOff())
        assertEquals("cancelled", rig.runnerStatus)
        assertNull(rig.leaseOwner)
    }

    @Test
    fun leavingGivesTheLeaseBack() {
        newFirmware()
        client.claim()
        client.setLaser(true)
        assertEquals(emptyList<String>(), client.safeOff())
        assertNull(rig.leaseOwner)
        assertFalse(rig.laser)
        assertFalse(client.holdsLease)
    }

    @Test
    fun aRigWithoutALeaseWorksAsBefore() {
        // capabilities without control_lease: nothing is sent for a claim
        client.health()
        rig.requests.clear()
        val e = failsWith(Kind.REFUSED) { client.claim() }
        assertTrue(e.message!!, e.message!!.contains("no control lease"))
        assertTrue(rig.requests.isEmpty())
        assertFalse(client.holdsLease)
        client.setLaser(true)
        assertTrue(rig.laser)
        assertEquals("phone-1", rig.lastOwnerHeader)
        assertNull(client.state().control)

        // firmware older than capabilities, and no /health read: the 404 says the same
        rig.oldFirmware = true
        val fresh = client()
        assertTrue(failsWith(Kind.REFUSED) { fresh.claim() }.message!!.contains("no control lease"))
        fresh.release()
        fresh.setLight(RigLight.NEUTRAL)
        assertEquals("neutral", rig.light)
    }

    // ── levelling ───────────────────────────────────────────────────────────

    @Test
    fun setsTheElevationZeroSoThatTheRigReadsThePhonesAngle() {
        for (sign in listOf(1, -1)) {
            rig.elSign = sign
            rig.elRawDeg = 318.805
            rig.elZeroRawDeg = 344.668
            rig.requests.clear()
            val before = rig.elevationDeg
            val plan = client.planElevationZero(targetElevationDeg = -24.9)
            assertEquals(before, plan.rigElevationDeg, 1e-3)
            assertEquals(-24.9 - before, plan.changeDeg, 1e-3)
            assertEquals(344.668, plan.oldZeroRawDeg, 1e-9)
            // planning writes nothing
            assertEquals(listOf("GET /test/encoder", "GET /state", "GET /test/encoder"), rig.requests)
            assertEquals(344.668, rig.elZeroRawDeg, 0.0)

            val after = client.applyElevationZero(plan)
            assertEquals("el_sign $sign", -24.9, after.elevationDeg, 2e-3)
            assertEquals(-24.9, rig.elevationDeg, 2e-3)
            // the arm did not move
            assertEquals(318.805, rig.elRawDeg, 0.0)
            assertEquals(1, rig.count("POST /calibrate {\"axis\":\"el\",\"mode\":\"explicit\",\"el_raw_deg\":"))
            assertEquals(0, rig.count("POST /move"))
        }
    }

    @Test
    fun theZeroIsNotPlannedWhileMovingOrWithoutWhatItNeeds() {
        rig.spinningEl = true
        failsWith(Kind.REFUSED) { client.planElevationZero(0.0) }
        rig.spinningEl = false

        rig.movePolls = -1
        assertEquals(MoveOutcome.TimedOut(byRig = false), client.move(azimuthDeg = 10.0, timeoutMs = 500))
        failsWith(Kind.REFUSED) { client.planElevationZero(0.0) }
        rig.runnerStatus = "timeout"

        rig.encoderOk = false
        val dead = failsWith(Kind.REFUSED) { client.planElevationZero(0.0) }
        assertTrue(dead.message!!, dead.message!!.contains("encoder"))
        rig.encoderOk = true

        rig.oldFirmware = true
        failsWith(Kind.BAD_REPLY) { client.planElevationZero(0.0) }
        assertEquals(0, rig.count("POST /calibrate"))
    }
}
