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
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

/** [ClockLog]'s lines and files, from exchanges made up here; [ClockLogger] against [FakeClock]. */
class ClockLogTest {
    private val dir: File = Files.createTempDirectory("easyscanner-clock").toFile()
    private val log = ClockLog(dir, FILE_NS)

    @After
    fun tearDown() {
        dir.deleteRecursively()
    }

    /** An exchange whose reply arrived at [t4Ns] on the camera's clock. */
    private fun x(t4Ns: Long, boot: Long? = 77) = ClockExchange(t4Ns - 3_000_000, 10_000_000 + t4Ns / 1000, 10_000_400 + t4Ns / 1000, t4Ns, boot)

    private fun lines(f: File) = f.readLines().filter { it.isNotBlank() }.map { JSONObject(it) }

    @Test
    fun oneXLinePerExchangeInTheOrderMade() {
        log.add(x(1_000_000_000))
        log.add(x(1_100_000_000, boot = null))
        log.close()
        val l = lines(File(dir, "clock_0001.jsonl"))
        assertEquals(listOf("x", "x"), l.map { it.getString("k") })
        assertEquals(997_000_000L, l[0].getLong("t1_ns"))
        assertEquals(11_000_000L, l[0].getLong("t2_us"))
        assertEquals(11_000_400L, l[0].getLong("t3_us"))
        assertEquals(1_000_000_000L, l[0].getLong("t4_ns"))
        assertEquals(77L, l[0].getLong("boot"))
        // a reference that names no clock: no boot
        assertFalse(l[1].has("boot"))
        assertEquals(setOf("k", "t1_ns", "t2_us", "t3_us", "t4_ns", "boot"), l[0].keys().asSequence().toSet())
        assertEquals(2L, log.exchanges)
        assertEquals(3_000_000L - 400_000L, log.lastDelayNs)
    }

    @Test
    fun filesAreClosedOnCameraTimeAndOnlyThenGetTheirName() {
        log.add(x(1_000_000_000))
        // being written: only under its temporary name
        assertTrue(File(dir, ".clock_0001.jsonl.part").isFile)
        assertFalse(File(dir, "clock_0001.jsonl").exists())
        log.add(x(3_000_000_000))
        log.add(x(5_900_000_000))
        assertEquals(0, log.files)
        // five seconds after the file began: it is closed, and the line begins the next
        log.add(x(6_000_000_000))
        assertEquals(1, log.files)
        assertEquals(3, lines(File(dir, "clock_0001.jsonl")).size)
        assertFalse(File(dir, ".clock_0001.jsonl.part").exists())
        assertTrue(File(dir, ".clock_0002.jsonl.part").isFile)

        // a time without exchanges makes no file
        log.rotateIfDue(20_000_000_000)
        log.rotateIfDue(30_000_000_000)
        assertEquals(2, log.files)
        log.add(x(31_000_000_000))
        log.close()
        assertEquals(listOf("clock_0001.jsonl", "clock_0002.jsonl", "clock_0003.jsonl"), dir.list()!!.sorted())
        assertEquals(3, log.files)
        // nothing is written after the close
        log.add(x(32_000_000_000))
        assertEquals(3, dir.list()!!.size)
        assertEquals(5L, log.exchanges)
    }

    @Test
    fun theLoggerBeginsWithABurstThenGoesOnAndMakesOneMoreAtTheStop() {
        FakeClock().use { ref ->
            val client = ClockClient(ref.url, connectTimeoutMs = 2000, readTimeoutMs = 2000)
            val threads = java.util.concurrent.CopyOnWriteArrayList<String>()
            val logger = ClockLogger(log, {
                threads += Thread.currentThread().name
                client.exchange(System::nanoTime)
            }, System::nanoTime, periodMs = 5, burstPeriodMs = 1)
            logger.start(burst = 3)
            val until = System.nanoTime() + 5_000_000_000L
            while (log.exchanges < 10 && System.nanoTime() < until) Thread.sleep(5)
            assertEquals(0, logger.burstLeft)
            logger.stop()
            // the stop makes one more itself, once the logger's own thread has ended
            val me = Thread.currentThread().name
            assertEquals(me, threads.last())
            assertEquals(1, threads.count { it == me })
            val after = ref.requests.size
            Thread.sleep(50)
            assertEquals(after, ref.requests.size)
            log.close()
            val all = dir.listFiles()!!.sortedBy { it.name }.flatMap { lines(it) }
            assertEquals(ref.requests.size, all.size)
            assertTrue(ref.requests.all { it == "GET /clock" })
            // in the order made
            assertEquals(all.map { it.getLong("t1_ns") }.sorted(), all.map { it.getLong("t1_ns") })
            assertEquals(0L, logger.failed)
            assertNull(logger.lastError)
        }
    }

    @Test
    fun anExchangeThatFailsIsCountedNotLoggedAndTheNextOneTried() {
        val fail = AtomicBoolean(true)
        val at = AtomicLong()
        val logger = ClockLogger(log, {
            val t = at.addAndGet(100_000_000)
            if (fail.get()) throw ClockException("nobody there") else x(t)
        }, { at.get() }, periodMs = 1, burstPeriodMs = 1)
        logger.start(burst = 0)
        val until = System.nanoTime() + 5_000_000_000L
        while (logger.failed < 3 && System.nanoTime() < until) Thread.sleep(1)
        assertEquals("nobody there", logger.lastError)
        assertEquals(0L, log.exchanges)
        fail.set(false)
        while (log.exchanges < 2 && System.nanoTime() < until) Thread.sleep(1)
        logger.stop()
        assertNull(logger.lastError)
        // the failures stay counted
        assertTrue(logger.failed >= 3)
    }

    @Test
    fun theBurstCountsAttemptsSoARefusingReferenceIsNotAskedAt25MsForever() {
        val at = AtomicLong()
        val tries = java.util.concurrent.atomic.AtomicInteger()
        val logger = ClockLogger(log, { tries.incrementAndGet(); at.addAndGet(1); throw ClockException("refused") }, { at.get() }, periodMs = 1000, burstPeriodMs = 1)
        logger.start(burst = 5)
        val until = System.nanoTime() + 5_000_000_000L
        while (logger.burstLeft > 0 && System.nanoTime() < until) Thread.sleep(1)
        assertEquals(0, logger.burstLeft)
        Thread.sleep(100)
        // five attempts in the burst, then the long period: no more than one more in 100 ms
        assertTrue("${tries.get()} attempts", tries.get() <= 6)
        logger.stop()
    }

    private companion object {
        const val FILE_NS = 5_000_000_000L
    }
}
