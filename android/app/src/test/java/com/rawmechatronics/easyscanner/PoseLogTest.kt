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

/** [PoseLog]'s records and segments, from replies made up here; [PoseLogger] against [FakeRig]. */
class PoseLogTest {
    private val dir: File = Files.createTempDirectory("easyscanner-poses").toFile()
    private val closed = ArrayList<File>()
    private val log = PoseLog(dir, SEGMENT_NS) { closed += it }

    @After
    fun tearDown() {
        dir.deleteRecursively()
    }

    private fun sample(seq: Long, az: Double = 10.0, tUs: Long = 1_000_000 + seq * 5000) = RigPoses.Sample(seq, tUs, az, 35.004, seq * 3, -40211, 9)

    /** A reply that arrived at [t4Ns] on the phone; the rig's clock at [t2Us]. */
    private fun reply(
        t4Ns: Long, samples: List<RigPoses.Sample> = emptyList(), events: List<RigPoses.Event> = emptyList(),
        first: Long? = samples.firstOrNull()?.seq ?: 0, last: Long? = samples.lastOrNull()?.seq, t2Us: Long = 10_000_000 + t4Ns / 1000,
        boot: Long? = null,
    ) = RigPoses(t4Ns - 3_000_000, t2Us, t2Us + 400, t4Ns, 200, first, last, samples, events, boot)

    private fun lines(f: File) = f.readLines().filter { it.isNotBlank() }.map { JSONObject(it) }

    private fun kinds(f: File) = lines(f).map { it.getString("k") }

    @Test
    fun writesTheExchangeTheSamplesAndEachEventOnce() {
        val laser = RigPoses.Event(900_000, "laser", 1)
        log.poll(reply(1_000_000_000, listOf(sample(0), sample(1)), listOf(laser)), null)
        // the rig repeats its last events in every reply: the one written is not written again
        val spin = RigPoses.Event(1_004_000, "spin_az", 1)
        log.poll(reply(1_100_000_000, listOf(sample(2)), listOf(laser, spin)), log.after())
        log.cmd(1_150_000_000, "spin", JSONObject().put("axis", "az").put("dir", "cw").put("step_hz", 187))
        log.close()

        val f = File(dir, "rig_0001.jsonl")
        assertEquals(listOf(f), closed)
        assertEquals(listOf("x", "s", "s", "ev", "x", "s", "ev", "cmd"), kinds(f))
        val l = lines(f)
        val x = l[0]
        assertEquals(997_000_000L, x.getLong("t1_ns"))
        assertEquals(1_000_000_000L, x.getLong("t4_ns"))
        assertEquals(11_000_000L, x.getLong("t2_us"))
        assertEquals(11_000_400L, x.getLong("t3_us"))
        val s = l[1]
        assertEquals(0L, s.getLong("seq"))
        assertEquals(1_000_000L, s.getLong("t_us"))
        assertEquals(10.0, s.getDouble("az"), 0.0)
        assertEquals(35.004, s.getDouble("el"), 0.0)
        assertEquals(0L, s.getLong("az_steps"))
        assertEquals(-40211L, s.getLong("el_steps"))
        assertEquals(9, s.getInt("f"))
        assertEquals("laser", l[3].getString("what"))
        assertEquals(900_000L, l[3].getLong("t_us"))
        assertEquals(1, l[3].getInt("v"))
        assertEquals("spin_az", l[6].getString("what"))
        val cmd = l[7]
        assertEquals(1_150_000_000L, cmd.getLong("t_ns"))
        assertEquals("spin", cmd.getString("what"))
        assertEquals(187, cmd.getJSONObject("body").getInt("step_hz"))
        assertEquals(2L, log.after())
        assertEquals(3L, log.samples)
    }

    @Test
    fun eventsAreTheSameOnlyWhenTimeWhatAndValueAre() {
        // a lease that runs out switches the light and the laser off in the same microsecond
        val light = RigPoses.Event(2_000_000, "light", 0)
        val laser = RigPoses.Event(2_000_000, "laser", 0)
        log.poll(reply(1_000_000_000, events = listOf(light, laser)), null)
        log.poll(reply(1_100_000_000, events = listOf(light, laser, RigPoses.Event(2_000_000, "laser", 1))), null)
        log.close()
        val ev = lines(File(dir, "rig_0001.jsonl")).filter { it.getString("k") == "ev" }.map { Triple(it.getLong("t_us"), it.getString("what"), it.getInt("v")) }
        assertEquals(listOf(Triple(2_000_000L, "light", 0), Triple(2_000_000L, "laser", 0), Triple(2_000_000L, "laser", 1)), ev)
    }

    @Test
    fun anotherBootIsARestartWhateverTheSequenceAndTheClockSay() {
        log.poll(reply(1_000_000_000, listOf(sample(5)), boot = 77), null)
        // sequence and clock both went on: only the boot tells
        log.poll(reply(1_100_000_000, listOf(sample(9)), first = 0, last = 9, boot = 78), 5)
        assertEquals(1, log.reboots)
        // and the same boot again is the same clock
        log.poll(reply(1_200_000_000, listOf(sample(10)), first = 0, last = 10, boot = 78), 9)
        assertEquals(1, log.reboots)
        log.close()
        val all = closed.flatMap { lines(it) }
        assertEquals(listOf("x", "s", "reboot", "x", "s", "x", "s"), all.map { it.getString("k") })
        // each exchange says which boot it was with
        assertEquals(listOf(77L, 78L, 78L), all.filter { it.getString("k") == "x" }.map { it.getLong("boot") })
        // without a boot in the reply, the exchange has none
        val other = File(dir, "other").apply { mkdirs() }
        PoseLog(other, SEGMENT_NS).apply {
            poll(reply(1_000_000_000), null)
            close()
        }
        assertFalse(JSONObject(File(other, "rig_0001.jsonl").readLines().first()).has("boot"))
    }

    @Test
    fun aSampleTheLogHoldsIsNotWrittenTwice() {
        log.poll(reply(1_000_000_000, listOf(sample(5), sample(6))), null)
        log.poll(reply(1_100_000_000, listOf(sample(6), sample(7))), 6)
        log.close()
        assertEquals(listOf(5L, 6L, 7L), lines(File(dir, "rig_0001.jsonl")).filter { it.getString("k") == "s" }.map { it.getLong("seq") })
    }

    @Test
    fun samplesTheRingLostBeforeThePhoneAskedAreAGap() {
        log.poll(reply(1_000_000_000, listOf(sample(100))), null)
        // asked for what follows 100; the ring's oldest is 150 by now
        log.poll(reply(7_000_000_000, listOf(sample(150), sample(151)), first = 150), 100)
        log.close()
        val all = closed.flatMap { lines(it) }
        val gap = all.single { it.getString("k") == "gap" }
        assertEquals(100L, gap.getLong("after"))
        assertEquals(150L, gap.getLong("first"))
        // the very next sample, after a gap of nothing, is no gap
        val other = File(dir, "other").apply { mkdirs() }
        assertEquals(0, PoseLog(other, SEGMENT_NS).let {
            it.poll(reply(1_000_000_000, listOf(sample(1))), null)
            it.poll(reply(1_100_000_000, listOf(sample(2))), 1)
            it.close()
            File(other, "rig_0001.jsonl").readText().split("\"gap\"").size - 1
        })
    }

    @Test
    fun anEmptyRingIsNeitherARestartNorAGap() {
        // the firmware's empty ring: first 0, last -1
        val empty = RigPoses.parse("""{"t2_us":2000,"hz":200,"first":0,"last":-1,"s":[],"ev":[],"t3_us":2400}""", 1_000_000_000, 1_002_000_000)
        log.poll(empty, null)
        log.poll(RigPoses.parse("""{"t2_us":3000,"hz":200,"first":0,"last":-1,"s":[],"ev":[],"t3_us":3400}""", 1_100_000_000, 1_102_000_000), 7)
        log.close()
        assertEquals(listOf("x", "x"), kinds(File(dir, "rig_0001.jsonl")))
        assertEquals(0, log.reboots)
    }

    @Test
    fun aRigThatRestartedEndsTheSegmentAndBeginsANewClock() {
        val laser = RigPoses.Event(900_000, "laser", 1)
        log.poll(reply(1_000_000_000, listOf(sample(500), sample(501)), listOf(laser)), null)
        // the sequence went back: the rig restarted; its clock went back with it
        val again = RigPoses.Event(900_000, "laser", 1)
        log.poll(reply(1_100_000_000, listOf(sample(0, tUs = 5000)), listOf(again), first = 0, last = 3, t2Us = 20_000), 501)
        assertEquals(1, log.reboots)
        // what follows is asked for after the first sample of the new clock
        assertEquals(0L, log.after())
        log.close()

        assertEquals(2, closed.size)
        assertEquals(listOf("x", "s", "s", "ev"), kinds(closed[0]))
        val second = lines(closed[1])
        assertEquals(listOf("reboot", "x", "s", "ev"), second.map { it.getString("k") })
        assertEquals(1_100_000_000L, second[0].getLong("t_ns"))
        // an event of the new clock at a time the old one had is the new clock's: written
        assertEquals(900_000L, second[3].getLong("t_us"))
    }

    @Test
    fun aRestartIsSeenByTheClockAlsoWhenTheSequenceDoesNotTellIt() {
        log.poll(reply(1_000_000_000, listOf(sample(5)), t2Us = 50_000_000), null)
        log.poll(reply(1_100_000_000, listOf(sample(9)), first = 0, last = 9, t2Us = 3_000_000), 5)
        assertEquals(1, log.reboots)
    }

    @Test
    fun segmentsAreClosedOnTimeAndOnlyThenGetTheirName() {
        log.poll(reply(1_000_000_000, listOf(sample(0))), null)
        // being written: only under its temporary name
        assertTrue(File(dir, ".rig_0001.jsonl.part").isFile)
        assertFalse(File(dir, "rig_0001.jsonl").exists())
        log.poll(reply(3_000_000_000, listOf(sample(1))), 0)
        log.poll(reply(5_900_000_000, listOf(sample(2))), 1)
        assertTrue(closed.isEmpty())
        // five seconds after the segment began: it is closed, and the record begins the next
        log.poll(reply(6_000_000_000, listOf(sample(3))), 2)
        assertEquals(listOf(File(dir, "rig_0001.jsonl")), closed)
        assertFalse(File(dir, ".rig_0001.jsonl.part").exists())
        assertEquals(3, lines(closed[0]).count { it.getString("k") == "s" })
        assertTrue(File(dir, ".rig_0002.jsonl.part").isFile)
        assertEquals(1, log.segments)

        // a stretch with nothing to write leaves no empty segment behind
        log.rotateIfDue(20_000_000_000)
        log.rotateIfDue(30_000_000_000)
        assertEquals(2, log.segments)
        log.poll(reply(31_000_000_000, listOf(sample(4))), 3)
        log.close()
        assertEquals(listOf("rig_0001.jsonl", "rig_0002.jsonl", "rig_0003.jsonl"), closed.map { it.name })
        assertEquals(listOf("rig_0001.jsonl", "rig_0002.jsonl", "rig_0003.jsonl"), dir.list()!!.sorted())
        // nothing is written after the close
        log.cmd(32_000_000_000, "laser", JSONObject())
        assertEquals(3, dir.list()!!.size)
    }

    @Test
    fun followsTheTurnOfTheTableAcrossTheWrap() {
        log.poll(reply(1_000_000_000, listOf(sample(0, az = 340.0), sample(1, az = 345.0))), null)
        assertEquals(0.0, log.turnedDeg(), 0.0)
        assertEquals(345.0, log.mark()!!, 0.0)
        log.poll(reply(1_100_000_000, listOf(sample(2, az = 355.0), sample(3, az = 359.5), sample(4, az = 4.5), sample(5, az = 25.0))), 1)
        assertEquals(40.0, log.turnedDeg(), 1e-9)
        assertEquals(25.0, log.latestAzDeg!!, 0.0)
        assertEquals(35.004, log.latestElDeg!!, 0.0)
        assertEquals(9, log.latestFlags)
        // turning the other way counts the same
        log.mark()
        log.poll(reply(1_200_000_000, listOf(sample(6, az = 10.0), sample(7, az = 350.0))), 5)
        assertEquals(35.0, log.turnedDeg(), 1e-9)
        assertNull(PoseLog(dir, SEGMENT_NS).mark())
    }

    @Test
    fun theLoggerBeginsWithPureClockExchangesThenFollowsTheRig() {
        FakeRig().use { rig ->
            rig.poses = true
            val client = RigClient(rig.baseUrl, connectTimeoutMs = 2000, readTimeoutMs = 2000)
            val logger = PoseLogger(log, { after, max -> client.poses(after, max, System::nanoTime) }, System::nanoTime, periodMs = 5, burstPeriodMs = 1)
            logger.start(burst = 3)
            val until = System.nanoTime() + 5_000_000_000L
            while (log.samples < 60 && System.nanoTime() < until) Thread.sleep(5)
            logger.stop()
            log.close()
            val polls = rig.requests.filter { it.startsWith("GET /poses") }
            assertEquals(listOf("GET /poses?max=0", "GET /poses?max=0", "GET /poses?max=0"), polls.take(3))
            // then from the oldest the rig holds, and from the last one held after that
            assertEquals("GET /poses?max=256", polls[3])
            assertTrue(polls[4], polls[4].startsWith("GET /poses?after="))
            assertEquals(0, logger.burstLeft)
            val records = closed.flatMap { lines(it) }
            val seqs = records.filter { it.getString("k") == "s" }.map { it.getLong("seq") }
            // every sample the rig held, once, in order
            assertEquals((0L until seqs.size).toList(), seqs)
            assertEquals(polls.size, records.count { it.getString("k") == "x" })
            assertTrue(log.lastDelayNs != null)
        }
    }

    @Test
    fun aPollThatFailsIsNotedAndTheNextOneTried() {
        val fail = java.util.concurrent.atomic.AtomicBoolean(true)
        val at = java.util.concurrent.atomic.AtomicLong()
        val logger = PoseLogger(log, { _, _ ->
            val t = at.addAndGet(100_000_000)
            if (fail.get()) throw RigException(RigException.Kind.UNREACHABLE, "no rig") else reply(t, listOf(sample(t / 100_000_000)))
        }, { at.get() }, periodMs = 1, burstPeriodMs = 1)
        logger.start(burst = 0)
        val until = System.nanoTime() + 5_000_000_000L
        while (logger.failures < 3 && System.nanoTime() < until) Thread.sleep(1)
        assertEquals("no rig", logger.lastError)
        fail.set(false)
        while (log.samples < 2 && System.nanoTime() < until) Thread.sleep(1)
        logger.stop()
        assertNull(logger.lastError)
        assertEquals(0, logger.failures)
    }

    private companion object {
        const val SEGMENT_NS = 5_000_000_000L
    }
}
