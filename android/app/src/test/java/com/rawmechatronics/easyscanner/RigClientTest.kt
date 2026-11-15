package com.rawmechatronics.easyscanner

import com.rawmechatronics.easyscanner.RigException.Kind
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.net.ServerSocket
import java.util.concurrent.CountDownLatch

/** [RigClient] against [FakeRig] on the loopback interface; the move wait runs on a clock the test owns. */
class RigClientTest {
    private val rig = FakeRig()
    private var nowNs = 0L
    private val client = client()

    private fun client(readTimeoutMs: Int = 2000) = RigClient(
        rig.baseUrl,
        connectTimeoutMs = 2000,
        readTimeoutMs = readTimeoutMs,
        nanoTime = { nowNs },
        sleep = { ms -> nowNs += ms * 1_000_000L },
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

    @Test
    fun readsStateAndHealth() {
        val h = client.health()
        assertEquals(1, h.apiVersion)
        assertEquals(ElevationLimits(-25.0, 90.0), client.limits)
        val s = client.state()
        assertEquals(48.655, s.azimuthDeg, 1e-9)
        assertEquals(-25.863, s.elevationDeg, 1e-3)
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
        // but a move cannot be followed without the runner, and says so
        val e = failsWith(Kind.BAD_REPLY) { client.move(azimuthDeg = 10.0) }
        assertTrue(e.message!!, e.message!!.contains("runner"))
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
    }

    @Test
    fun aMoveReturnsWhenTheRunnerSaysDone() {
        rig.movePolls = 3
        val out = client.move(azimuthDeg = 90.0, elevationDeg = 10.0)
        assertTrue(out.toString(), out is MoveOutcome.Done)
        val s = (out as MoveOutcome.Done).state
        assertEquals(90.0, s.azimuthDeg, 1e-3)
        assertEquals(10.0, s.elevationDeg, 1e-3)
        assertEquals("""POST /move {"azimuth_deg":90.000,"elevation_deg":10.000,"timeout_ms":15000}""", rig.requests[0])
        assertEquals(3, rig.count("GET /state"))
        assertEquals(3 * RigClient.MOVE_POLL_MS * 1_000_000L, nowNs)
    }

    @Test
    fun aMoveIsNotDoneWhileAnOlderTaskIsStillShown() {
        // the previous task finished "done"; the state may show it for a moment after the 202
        rig.runnerId = 6
        rig.runnerStatus = "done"
        var stale = 2
        rig.intercept = { _, path, _ ->
            if (path == "/state" && rig.runnerId == 7L && stale-- > 0) {
                FakeRig.Response(200, """{"state":"idle","motors_enabled":true,"azimuth":{"angle_deg":48.655},"elevation":{"angle_deg":-25.863},"runner":{"id":6,"kind":"move","status":"done","result":{}}}""")
            } else null
        }
        rig.movePolls = 2
        val out = client.move(elevationDeg = 0.0)
        assertTrue(out.toString(), out is MoveOutcome.Done)
        assertEquals(0.0, (out as MoveOutcome.Done).state.elevationDeg, 1e-3)
        assertEquals(4, rig.count("GET /state"))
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
        val waitedMs = nowNs / 1_000_000L
        assertEquals((2000 + RigClient.MOVE_GRACE_MS).toLong(), waitedMs)
        assertTrue(rig.requests[0], rig.requests[0].contains("\"timeout_ms\":2000"))
    }

    @Test
    fun aBusyRigStartsNothing() {
        rig.busy = true
        assertEquals(MoveOutcome.Busy, client.move(azimuthDeg = 10.0))
        assertEquals(listOf("""POST /move {"azimuth_deg":10.000,"timeout_ms":15000}"""), rig.requests)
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
        rig.intercept = { _, path, _ -> if (path == "/state" && ++polls == 2) FakeRig.Response(200, "garbage") else null }
        assertTrue(client.move(azimuthDeg = 10.0) is MoveOutcome.Done)
    }

    @Test
    fun aTaskStartedByAnotherClientEndsTheWait() {
        rig.movePolls = -1
        var polls = 0
        rig.intercept = { _, path, _ ->
            if (path == "/state" && ++polls == 2) rig.runnerId += 1
            null
        }
        val out = client.move(azimuthDeg = 10.0)
        assertTrue(out.toString(), out is MoveOutcome.Failed)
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
    fun stopDuringAMoveCutsTheMotorsAndEndsTheWait() {
        rig.movePolls = -1
        var polls = 0
        val stopped = CountDownLatch(1)
        rig.intercept = { _, path, _ ->
            if (path == "/state" && ++polls == 2) {
                Thread {
                    client.stop()
                    stopped.countDown()
                }.start()
                stopped.await()
            }
            null
        }
        assertEquals(MoveOutcome.Stopped, client.move(azimuthDeg = 200.0))
        assertFalse(rig.motors)
        assertTrue(rig.count("""POST /motors {"enabled":false}""") >= 1)
        assertEquals(0, rig.count("POST /spin/stop"))
    }

    @Test
    fun aStopThatCameBeforeTheMoveArrivedStillHaltsIt() {
        // Stop pressed right after the jog button: the stop reads the rig before the /move is there
        rig.movePolls = -1
        rig.snapshotLag = 3
        rig.intercept = { _, path, _ ->
            if (path == "/move") Thread { client.stop() }.apply { start() }.join()
            null
        }
        assertEquals(MoveOutcome.Stopped, client.move(elevationDeg = 30.0))
        // the stop saw an idle rig and had nothing to halt; the move halted its own task
        assertEquals(1, rig.count("POST /move"))
        assertFalse(rig.motors)
    }

    @Test
    fun aStopBeforeTheRunnerShowsTheTaskStillHaltsIt() {
        // after the 202 the state still shows the task before for a moment: a stop then sees "idle"
        rig.movePolls = -1
        rig.snapshotLag = 2
        var polls = 0
        rig.intercept = { _, path, _ ->
            if (path == "/state" && ++polls == 1) Thread { client.stop() }.apply { start() }.join()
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
            if (path == "/state" && ++polls == 1) Thread { client.stop() }.apply { start() }.join()
            null
        }
        // either answer is right for the wait; what matters is that the arm is not dropped
        val out = client.move(azimuthDeg = 120.0)
        assertTrue(out.toString(), out is MoveOutcome.Done || out == MoveOutcome.Stopped)
        assertTrue(rig.motors)
    }

    @Test
    fun afterAStopTheMotorsAreNotSwitchedOnWhileTheTaskStillRuns() {
        // the firmware cannot abort a move: with the motors cut it steps on until its timeout,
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

    @Test
    fun leavingSwitchesEverythingOff() {
        rig.laser = true
        rig.light = "neutral"
        rig.motors = true
        rig.spinningAz = true
        assertEquals(emptyList<String>(), client.safeOff())
        assertFalse(rig.laser)
        assertEquals("off", rig.light)
        assertFalse(rig.spinningAz)
        // holding the arm is not motion: the motors stay on
        assertTrue(rig.motors)
    }

    @Test
    fun leavingDuringAMoveAlsoCutsTheMotors() {
        rig.laser = true
        rig.light = "cross"
        rig.movePolls = -1
        assertEquals(MoveOutcome.TimedOut(byRig = false), client.move(azimuthDeg = 10.0, timeoutMs = 500))
        // the rig still shows the task as running
        assertEquals(emptyList<String>(), client.safeOff())
        assertFalse(rig.laser)
        assertEquals("off", rig.light)
        assertFalse(rig.motors)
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

        // an unreachable rig: all three are reported, none throws
        rig.close()
        assertEquals(listOf("stop", "laser off", "light off"), client.safeOff().map { it.substringBefore(':') })
    }

    @Test
    fun afterLeavingNothingIsSwitchedOnUntilResumed() {
        assertEquals(emptyList<String>(), client.safeOff())
        rig.requests.clear()
        failsWith(Kind.REFUSED) { client.setLaser(true) }
        failsWith(Kind.REFUSED) { client.setLight(RigLight.CROSS) }
        failsWith(Kind.REFUSED) { client.setMotors(true) }
        failsWith(Kind.REFUSED) { client.move(azimuthDeg = 10.0) }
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
        failsWith(Kind.TIMEOUT) { client(readTimeoutMs = 200).state() }
        hang.countDown()

        // nobody there
        val port = ServerSocket(0).use { it.localPort }
        val nobody = RigClient("http://127.0.0.1:$port", connectTimeoutMs = 1000)
        failsWith(Kind.UNREACHABLE) { nobody.state() }
    }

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
