package com.rawmechatronics.easyscanner

import org.json.JSONObject
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files
import java.util.concurrent.CopyOnWriteArrayList

/**
 * A whole sweep ([SweepRun]) against [FakeRig] on the loopback interface,
 * with a camera that writes stand-in chunks: the run procedure, the rig log,
 * the files, and the rig switched off on every way out.
 */
class SweepRunTest {
    private val rig = FakeRig().apply {
        control = true
        poses = true
        movePolls = 1
        // fast enough that a test turn is over in a few polls
        azDegPerS = 300.0
    }
    private val root: File = Files.createTempDirectory("easyscanner-sweep-run").toFile()
    private val client = RigClient(
        rig.baseUrl, connectTimeoutMs = 2000, readTimeoutMs = 2000, sleep = { Thread.sleep(2) }, owner = "phone-1", label = "EasyScanner Test",
    )

    private class FakeCamera : SweepCamera {
        override val clock: () -> Long = System::nanoTime
        @Volatile override var failure: String? = null
        @Volatile override var frames = 0
        @Volatile override var chunks = 0
        @Volatile var finished = false
        override val physicalIds = listOf("5")
        private var dir: File? = null
        private var closed: (File) -> Unit = {}

        override fun prepare(s: SweepSettings) = SweepVideoSpec(
            "0", "realtime", 4080 to 3060, 4000 to 3000, s.fps, "video/hevc", "fake.encoder", s.bitrate, "vbr", null, 1, s.chunkS,
            90, s.exposureNs, s.iso, s.focusDiopters, false,
        )

        override fun record(dir: File, closed: (File) -> Unit) {
            this.dir = dir
            this.closed = closed
            chunk()
        }

        private fun chunk() {
            chunks++
            frames += 150
            val d = dir!!
            closed(SweepFiles.writeAtomically(d, SweepFiles.name("video", chunks, "mp4"), "mp4"))
            closed(SweepFiles.writeAtomically(d, SweepFiles.name("video", chunks, "json"), "{}"))
        }

        override fun finish() {
            chunk()
            finished = true
        }
    }

    private val opened = CopyOnWriteArrayList<File>()
    private val closed = CopyOnWriteArrayList<File>()
    @Volatile private var ended: Triple<File?, String, String>? = null
    private val events = object : SweepRun.Events {
        override fun opened(dir: File) {
            // known to the upload as open before there is anything in it
            assertFalse(File(dir, "session.json").exists())
            opened += dir
        }

        override fun closed(file: File) {
            closed += file
        }

        override fun ended(dir: File?, outcome: String, reason: String) {
            ended = Triple(dir, outcome, reason)
        }
    }

    private fun sweep(camera: SweepCamera, s: SweepSettings = SweepSettings(ringsElDeg = listOf(25.0, 35.0), turnDeg = 30.0)) =
        SweepRun(client, camera, s, root, JSONObject().put("model", "test"), events, pollPeriodMs = 5)

    @After
    fun tearDown() {
        rig.close()
        root.deleteRecursively()
        assertEquals(emptyList<String>(), rig.violations)
    }

    /** What the sweep sent to the rig, renewals of the lease aside. */
    private fun commands() = rig.requests.filter { !it.startsWith("GET") && !it.startsWith("POST /control/claim") }

    private fun records(): List<JSONObject> =
        closed.filter { it.name.startsWith("rig_") }.sortedBy { it.name }.flatMap { f -> f.readLines().filter { it.isNotBlank() }.map { JSONObject(it) } }

    /** The rig is as a sweep must leave it: nothing turning, laser and light off, the lease given back. */
    private fun assertSwitchedOff() {
        assertFalse(rig.laser)
        assertEquals("off", rig.light)
        assertFalse(rig.spinningAz)
        assertNull(rig.leaseOwner)
    }

    private fun startInBackground(run: SweepRun) = Thread { run.run() }.apply { start() }

    private fun waitFor(what: String, test: () -> Boolean) {
        val until = System.nanoTime() + 10_000_000_000L
        while (!test()) {
            if (System.nanoTime() > until) throw AssertionError("no $what")
            Thread.sleep(5)
        }
    }

    @Test
    fun aSweepRunsItsRingsAndLeavesEverythingOff() {
        val camera = FakeCamera()
        val run = sweep(camera)
        run.run()
        assertEquals("done", run.outcome)
        assertEquals("", run.reason)
        assertSwitchedOff()
        assertTrue(camera.finished)

        // claimed before anything else is switched
        assertEquals("POST /control/claim", rig.requests.first { !it.startsWith("GET") }.substringBefore(" {"))
        assertEquals(
            listOf(
                """POST /light {"mode":"off"}""", """POST /laser {"enabled":false}""",
                """POST /move {"elevation_deg":25.000,"timeout_ms":15000}""", """POST /laser {"enabled":true}""",
                """POST /spin {"axis":"az","dir":"cw","step_hz":187}""", """POST /spin/stop {"axis":"az"}""", """POST /laser {"enabled":false}""",
                """POST /move {"elevation_deg":35.000,"timeout_ms":15000}""", """POST /laser {"enabled":true}""",
                """POST /spin {"axis":"az","dir":"cw","step_hz":187}""", """POST /spin/stop {"axis":"az"}""", """POST /laser {"enabled":false}""",
                // and on the way out, whatever came before
                """POST /laser {"enabled":false}""", """POST /light {"mode":"off"}""", """POST /control/release {"owner":"phone-1"}""",
            ),
            commands(),
        )

        val dir = opened.single()
        assertEquals(dir, ended!!.first)
        assertEquals(root, dir.parentFile)
        assertTrue(dir.name, dir.name.startsWith("sweep-"))
        val session = JSONObject(File(dir, "session.json").readText())
        assertEquals(dir.name, session.getString("session_id"))
        assertEquals("orbiter.native.photo_session.v1", session.getString("schema"))
        val plan = session.getJSONObject("sweep").getJSONObject("plan")
        assertEquals(187, plan.getInt("step_hz"))
        assertEquals("off", plan.getString("light"))
        assertEquals(200, session.getJSONObject("sweep").getJSONObject("rig").getInt("pose_hz"))
        assertEquals("127.0.0.1:${rig.baseUrl.substringAfterLast(':')}", session.getJSONObject("sweep").getJSONObject("rig").getString("address"))

        val runJson = JSONObject(File(dir, "sweep/run.json").readText())
        assertEquals("done", runJson.getString("outcome"))
        assertEquals(2, runJson.getInt("video_chunks"))
        assertEquals("5", runJson.getJSONArray("physical_ids").getString(0))
        assertEquals(run.segments, runJson.getInt("rig_segments"))
        val rings = runJson.getJSONArray("rings")
        assertEquals(2, rings.length())
        for (i in 0 until 2) {
            val r = rings.getJSONObject(i)
            assertEquals(listOf(25.0, 35.0)[i], r.getDouble("el_deg"), 0.0)
            assertTrue(r.getDouble("az_turned_deg") >= 30.0)
            assertTrue(r.getLong("t_end_ns") > r.getLong("t_start_ns"))
        }
        // every file has its final name, and was handed to the upload
        val files = File(dir, "sweep").list()!!.sorted()
        assertFalse(files.toString(), files.any { it.startsWith(".") })
        assertEquals(files, closed.map { it.name }.sorted())

        val log = records()
        // every command in the log, with the phone time just before it went out
        val cmds = log.filter { it.getString("k") == "cmd" }.map { it.getString("what") }.filter { it != "claim" }
        assertEquals(listOf("light", "laser", "move", "laser", "spin", "spin_stop", "laser", "move", "laser", "spin", "spin_stop", "laser", "laser", "light", "release"), cmds)
        assertEquals(187, log.first { it.optString("what") == "spin" }.getJSONObject("body").getInt("step_hz"))
        // the burst of clock exchanges, and the rig's own word on the laser, once each
        assertTrue(log.count { it.getString("k") == "x" } >= PoseLogger.BURST)
        val laser = log.filter { it.getString("k") == "ev" && it.getString("what") == "laser" }.map { it.getInt("v") }
        assertEquals(listOf(1, 0, 1, 0), laser)
        val seqs = log.filter { it.getString("k") == "s" }.map { it.getLong("seq") }
        assertEquals((seqs.first()..seqs.last()).toList(), seqs)
    }

    @Test
    fun stoppedMidRingTheSpinStopsAndRunJsonSaysSo() {
        rig.azDegPerS = 0.0
        val run = sweep(FakeCamera())
        val t = startInBackground(run)
        waitFor("spin") { rig.spinningAz }
        run.stop("stopped by the user")
        t.join(10_000)
        assertEquals("stopped", run.outcome)
        assertEquals("stopped by the user", run.reason)
        assertSwitchedOff()
        val runJson = JSONObject(File(opened.single(), "sweep/run.json").readText())
        assertEquals("stopped", runJson.getString("outcome"))
        assertEquals("stopped by the user", runJson.getString("reason"))
        // the ring it was in, as far as it got
        assertEquals(1, runJson.getJSONArray("rings").length())
    }

    @Test
    fun leavingTheScreenInTheMiddleSwitchesTheRigOffAtOnceAndTheSweepEndsStopped() {
        rig.azDegPerS = 0.0
        val run = sweep(FakeCamera())
        val t = startInBackground(run)
        waitFor("spin") { rig.spinningAz }
        // as the screen does: the sweep is told, and the client switches off without waiting for it
        run.stop("the screen was left")
        assertEquals(emptyList<String>(), client.safeOff())
        t.join(10_000)
        assertEquals("stopped", run.outcome)
        assertSwitchedOff()
        assertTrue(File(opened.single(), "sweep/run.json").isFile)
    }

    @Test
    fun aCameraThatFailsEndsTheSweepAsFailed() {
        rig.azDegPerS = 0.0
        val camera = FakeCamera()
        val run = sweep(camera)
        val t = startInBackground(run)
        waitFor("spin") { rig.spinningAz }
        camera.failure = "the camera was taken by another app"
        t.join(10_000)
        assertEquals("failed", run.outcome)
        assertEquals("the camera: the camera was taken by another app", run.reason)
        assertSwitchedOff()
        assertEquals("failed", JSONObject(File(opened.single(), "sweep/run.json").readText()).getString("outcome"))
    }

    @Test
    fun aRigThatRestartsEndsTheSweep() {
        rig.azDegPerS = 0.0
        val run = sweep(FakeCamera())
        val t = startInBackground(run)
        waitFor("spin") { rig.spinningAz }
        rig.reboot()
        t.join(10_000)
        assertEquals("failed", run.outcome)
        assertEquals("the rig restarted during the sweep", run.reason)
        val log = records()
        val reboot = log.indexOfFirst { it.getString("k") == "reboot" }
        assertTrue(reboot >= 0)
        // the restart ended a segment: the reboot record begins the next one, before any record of the new clock
        assertTrue(log.drop(reboot + 1).first { it.getString("k") == "x" }.getLong("boot") == rig.boot)
        assertTrue(log.take(reboot).filter { it.getString("k") == "x" }.all { it.getLong("boot") != rig.boot })
        assertFalse(rig.laser)
    }

    @Test
    fun aRigThatIsTakenOverEndsTheSweep() {
        rig.azDegPerS = 0.0
        val run = sweep(FakeCamera())
        val t = startInBackground(run)
        waitFor("spin") { rig.spinningAz }
        rig.claimFor("browser", "Orbiter UI", 60)
        t.join(15_000)
        assertEquals("failed", run.outcome)
        assertEquals("the rig was taken over by Orbiter UI", run.reason)
        // the switch-offs are anybody's
        assertFalse(rig.laser)
        assertFalse(rig.spinningAz)
    }

    @Test
    fun aRigWithoutTheEncoderLogIsRefusedBeforeAnythingStarts() {
        rig.poses = false
        val run = sweep(FakeCamera())
        run.run()
        assertEquals("failed", run.outcome)
        assertEquals(SweepRun.NO_POSES, run.reason)
        assertTrue(opened.isEmpty())
        assertNull(ended!!.first)
        assertTrue(root.list()!!.isEmpty())
        assertFalse(rig.requests.any { it.startsWith("POST") && !it.startsWith("POST /laser {\"enabled\":false}") && !it.startsWith("POST /light {\"mode\":\"off\"}") })
    }

    @Test
    fun settingsTheRigCannotRunAreRefusedBeforeAnythingStarts() {
        val run = sweep(FakeCamera(), SweepSettings(ringsElDeg = listOf(25.0, 120.0)))
        run.run()
        assertEquals("failed", run.outcome)
        assertTrue(run.reason, run.reason.contains("120"))
        assertTrue(opened.isEmpty())
    }
}
