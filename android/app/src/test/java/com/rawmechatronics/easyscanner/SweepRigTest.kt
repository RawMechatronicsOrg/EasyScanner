package com.rawmechatronics.easyscanner

import com.rawmechatronics.easyscanner.RigException.Kind
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.util.concurrent.atomic.AtomicLong

/** What a laser sweep asks of [RigClient]: `GET /poses` and its clock exchange, `/spin`, `/spin/stop`, and leaving a spin behind. */
class SweepRigTest {
    private val rig = FakeRig().apply {
        control = true
        poses = true
    }
    private val client = RigClient(
        rig.baseUrl, connectTimeoutMs = 2000, readTimeoutMs = 2000, sleep = {}, owner = "phone-1", label = "EasyScanner Test",
    )

    @After
    fun tearDown() {
        rig.close()
        assertEquals(emptyList<String>(), rig.violations)
    }

    // ── GET /poses ──────────────────────────────────────────────────────────

    @Test
    fun posesReadsTheSamplesAndTakesTheClockRightAroundTheRequest() {
        // the camera's clock: each reading is 1000 ns after the one before
        val t = AtomicLong(5_000_000L)
        val calls = AtomicLong()
        val clock = {
            calls.incrementAndGet()
            t.addAndGet(1000)
        }
        val r = client.poses(null, 256, clock)
        // once before the request, once after the reply: nothing else reads the clock
        assertEquals(2, calls.get())
        assertEquals(5_001_000L, r.t1Ns)
        assertEquals(5_002_000L, r.t4Ns)
        assertTrue(r.t3Us > r.t2Us)
        assertEquals(200, r.hz)
        assertEquals(rig.boot, r.boot)
        assertEquals(20, r.samples.size)
        assertEquals(0L, r.first)
        assertEquals(19L, r.last)
        assertEquals((0L..19L).toList(), r.samples.map { it.seq })
        assertEquals(48.655, r.samples.first().azDeg, 1e-9)
        assertEquals(-25.863, r.samples.first().elDeg, 1e-3)
        assertEquals(1000L - (r.t3Us - r.t2Us) * 1000, r.delayNs)
        assertEquals("GET /poses?max=256", rig.requests.last())

        // after the last held, at most max; max=0 is a pure clock exchange
        val next = client.poses(19, 5, clock)
        assertEquals((20L..24L).toList(), next.samples.map { it.seq })
        assertEquals("GET /poses?after=19&max=5", rig.requests.last())
        val x = client.poses(24, 0, clock)
        assertTrue(x.samples.isEmpty())
        assertTrue(x.t2Us >= next.t3Us)
    }

    @Test
    fun posesParsesTheRepliesKeysInAnyOrderAndAnEmptyRing() {
        // the firmware sends t3_us last, and 0 / -1 while its ring is empty
        val r = RigPoses.parse("""{"t2_us":1000,"hz":200,"first":0,"last":-1,"s":[],"ev":[],"t3_us":1400}""", 10, 20)
        assertEquals(1000L, r.t2Us)
        assertEquals(1400L, r.t3Us)
        assertEquals(0L, r.first)
        assertNull(r.last)
        assertTrue(r.samples.isEmpty())
        // firmware from before `boot`
        assertNull(r.boot)
        assertEquals(3_000_000_000L, RigPoses.parse("""{"t2_us":1,"boot":3000000000,"t3_us":2}""", 0, 0).boot)

        val full = RigPoses.parse(
            """{"t2_us":123456789012,"hz":200,"first":18340,"last":19363,
               "s":[[19300,123456476210,182.371,35.004,1203345,-40211,9],[19301,123456481208,182.386,35.004,1203350,-40211,9]],
               "ev":[[123450001234,"laser",1],[123450512345,"spin_az",1]],"t3_us":123456789410}""",
            218388400000000, 218388408120000,
        )
        assertEquals(RigPoses.Sample(19300, 123456476210, 182.371, 35.004, 1203345, -40211, 9), full.samples[0])
        assertEquals(listOf(RigPoses.Event(123450001234, "laser", 1), RigPoses.Event(123450512345, "spin_az", 1)), full.events)
        // delay = (t4 - t1) - (t3 - t2)
        assertEquals(8_120_000L - 398_000L, full.delayNs)
    }

    @Test
    fun posesOnARigWithoutTheLogIsARefusalAndHealthSaysSo() {
        assertTrue(client.health().poses)
        assertEquals(200, client.health().posesHz)
        rig.poses = false
        assertFalse(client.health().poses)
        try {
            client.poses(null, 0) { 0L }
            fail("no refusal")
        } catch (e: RigException) {
            assertEquals(Kind.REFUSED, e.kind)
            assertEquals(404, e.httpCode)
        }
    }

    @Test
    fun aBadReplyIsBadReply() {
        try {
            RigPoses.parse("""{"t2_us":1,"s":[[1,2,"x",4,5,6,7]],"t3_us":3}""", 0, 0)
            fail("parsed")
        } catch (e: RigException) {
            assertEquals(Kind.BAD_REPLY, e.kind)
        }
    }

    // ── spin ────────────────────────────────────────────────────────────────

    @Test
    fun spinAndStopSpinSendTheFirmwaresBodies() {
        client.health()
        rig.requests.clear()
        client.spin("az", "cw", 187)
        assertTrue(rig.spinningAz)
        assertEquals(187, rig.spinStepHz)
        client.stopSpin("az")
        assertFalse(rig.spinningAz)
        assertEquals(listOf("""POST /spin {"axis":"az","dir":"cw","step_hz":187}""", """POST /spin/stop {"axis":"az"}"""), rig.requests)
        try {
            RigBody.spin("az", "cw", 0)
            fail("a spin at 0 step/s")
        } catch (_: IllegalArgumentException) {
        }
    }

    @Test
    fun onFirmwareWithoutStopNothingSpinningIsNotStopped() {
        // that firmware's /spin/stop with nothing spinning gives a mutex a running move holds
        rig.control = false
        client.health()
        rig.requests.clear()
        client.stopSpin("az")
        assertEquals(listOf("GET /state"), rig.requests)
        client.spin("az", "cw", 300)
        client.stopSpin("az")
        assertEquals("""POST /spin/stop {"axis":"az"}""", rig.requests.last())
    }

    @Test
    fun aSpinIsRefusedWhileATaskRunsAndUnderAnotherHoldersLease() {
        client.health()
        rig.startForeignMove()
        try {
            client.spin("az", "cw", 187)
            fail("spun during a move")
        } catch (e: RigException) {
            assertEquals(Kind.REFUSED, e.kind)
            assertEquals(409, e.httpCode)
        }
        client.stop()
        rig.claimFor("browser", "Orbiter UI", 30)
        try {
            client.spin("az", "cw", 187)
            fail("spun under another's lease")
        } catch (e: RigException) {
            assertEquals(Kind.HELD, e.kind)
        }
        assertFalse(rig.spinningAz)
    }

    @Test
    fun leavingStopsTheSpinThisClientStartedAndNoOther() {
        client.health()
        client.spin("az", "cw", 187)
        rig.laser = true
        val failed = client.safeOff()
        assertEquals(emptyList<String>(), failed)
        assertFalse(rig.spinningAz)
        assertFalse(rig.laser)
        // nothing is started after leaving
        try {
            client.spin("az", "cw", 187)
            fail("spun after leaving")
        } catch (e: RigException) {
            assertEquals(Kind.REFUSED, e.kind)
        }
        client.resume()
        // a spin somebody else started is not this client's to stop on leaving
        rig.spinningAz = true
        rig.requests.clear()
        client.safeOff()
        assertTrue(rig.spinningAz)
        assertFalse(rig.requests.any { it.startsWith("POST /spin/stop") })
    }
}
