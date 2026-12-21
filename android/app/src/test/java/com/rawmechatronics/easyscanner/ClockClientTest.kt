package com.rawmechatronics.easyscanner

import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.net.ServerSocket
import java.util.concurrent.CountDownLatch
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong

/** [ClockClient] against [FakeClock] on the loopback interface, and what [LocalAddress] lets through. */
class ClockClientTest {
    private val ref = FakeClock("/clock?max=0")

    private fun client(url: String = ref.url, readTimeoutMs: Int = 2000) = ClockClient(url, connectTimeoutMs = 2000, readTimeoutMs = readTimeoutMs)

    @After
    fun tearDown() {
        ref.close()
    }

    private fun fails(block: () -> Unit): String {
        try {
            block()
        } catch (e: ClockException) {
            return e.message ?: ""
        }
        fail("no ClockException")
        throw AssertionError()
    }

    @Test
    fun anExchangeIsStampedOnTheCameraClockRightAroundTheRequest() {
        // the camera's clock: each reading is 1000 ns after the one before
        val t = AtomicLong(5_000_000L)
        val reads = AtomicInteger()
        val x = client().exchange { reads.incrementAndGet(); t.addAndGet(1000) }
        // once before the request, once after the reply: nothing else reads the clock
        assertEquals(2, reads.get())
        assertEquals(5_001_000L, x.t1Ns)
        assertEquals(5_002_000L, x.t4Ns)
        assertEquals(1_100_000L, x.t2Us)
        assertEquals(1_100_400L, x.t3Us)
        assertEquals(3_735_928_559L, x.boot)
        assertEquals(1000L - 400_000L, x.delayNs)
        // the URL exactly as given, query and all, and nothing else
        assertEquals(listOf("GET /clock?max=0"), ref.requests)
    }

    @Test
    fun theLineIsTheExchangeAsTheSpecWritesIt() {
        val x = ClockExchange(218388400000000, 123456789012, 123456789410, 218388408120000, 3735928559)
        assertEquals(
            """{"k":"x","t1_ns":218388400000000,"t2_us":123456789012,"t3_us":123456789410,"t4_ns":218388408120000,"boot":3735928559}""",
            x.line(),
        )
        // round trip less the reference's own time
        assertEquals(8_120_000L - 398_000L, x.delayNs)
        assertEquals("""{"k":"x","t1_ns":1,"t2_us":2,"t3_us":3,"t4_ns":4}""", ClockExchange(1, 2, 3, 4).line())
    }

    @Test
    fun theAnswerNeedsIntegerTimesAndMayLeaveTheBootOut() {
        // other keys are not read; boot may be absent or null
        val x = ClockExchange.parse("""{"t3_us":20,"hz":200,"s":[[1,2]],"t2_us":10}""", 1, 2)
        assertEquals(10L, x.t2Us)
        assertEquals(20L, x.t3Us)
        assertNull(x.boot)
        assertNull(ClockExchange.parse("""{"t2_us":10,"t3_us":20,"boot":null}""", 1, 2).boot)
        assertEquals(123_456_789_012L, ClockExchange.parse("""{"t2_us":123456789012,"t3_us":123456789410}""", 0, 0).t2Us)
        for (bad in listOf(
            "", "[]", "ok", """{"t2_us":10}""", """{"t3_us":20}""", """{"t2_us":10.5,"t3_us":20}""", """{"t2_us":"10","t3_us":20}""",
            """{"t2_us":10,"t3_us":2e1}""", """{"t2_us":10,"t3_us":null}""", """{"t2_us":10,"t3_us":20,"boot":"x"}""", """{"t2_us":10,"t3_us":20,"boot":1.5}""",
        )) {
            fails { ClockExchange.parse(bad, 0, 0) }
        }
    }

    @Test
    fun anythingButAReadable200IsAFailedExchange() {
        // another status, with its number
        ref.intercept = { _, _ -> FakeClock.Response(503, """{"error":"busy"}""") }
        assertTrue(fails { client().exchange(System::nanoTime) }.contains("503"))
        // a redirect is not followed: it could lead anywhere
        ref.intercept = { _, _ -> FakeClock.Response(302, "") }
        assertTrue(fails { client().exchange(System::nanoTime) }.contains("302"))
        // not the reference's answer
        ref.intercept = { _, _ -> FakeClock.Response(200, "<html>router login</html>") }
        assertTrue(fails { client().exchange(System::nanoTime) }.contains("not a JSON object"))
        ref.intercept = { _, _ -> FakeClock.Response(200, """{"t2_us":1.5,"t3_us":2}""") }
        assertTrue(fails { client().exchange(System::nanoTime) }.contains("t2_us"))
        // not there
        ref.intercept = null
        assertTrue(fails { client(ref.url.replace("/clock", "/nothing")).exchange(System::nanoTime) }.contains("404"))

        // connected, no answer
        val hang = CountDownLatch(1)
        ref.intercept = { _, _ -> hang.await(); null }
        assertTrue(fails { client(readTimeoutMs = 200).exchange(System::nanoTime) }.contains("in time"))
        hang.countDown()

        // nobody there
        val port = ServerSocket(0).use { it.localPort }
        assertTrue(fails { client("http://127.0.0.1:$port/clock").exchange(System::nanoTime) }.contains("cannot reach"))
    }

    @Test
    fun anAnswerThatNeverEndsOrIsTooLargeIsCutOff() {
        ref.intercept = { _, _ -> FakeClock.Response(200, "", endless = true) }
        val began = System.nanoTime()
        val msg = fails { ClockClient(ref.url, connectTimeoutMs = 2000, readTimeoutMs = 2000, deadlineMs = 500).exchange(System::nanoTime) }
        assertTrue(msg, msg.contains("too large") || msg.contains("within 500 ms"))
        assertTrue((System.nanoTime() - began) / 1_000_000 < 2500)
        // a big file with a length
        ref.intercept = { _, _ -> FakeClock.Response(200, "y".repeat(ClockClient.MAX_ANSWER + 1)) }
        assertTrue(fails { client().exchange(System::nanoTime) }.contains("too large"))
    }

    @Test
    fun aLocalNameIsResolvedAndOnlyALocalAddressIsConnectedTo() {
        val port = ref.url.substringAfter("127.0.0.1:").substringBefore('/')
        val asked = java.util.concurrent.CopyOnWriteArrayList<String>()
        fun named(vararg ips: String) = ClockClient(
            "http://pc.local:$port/clock?max=0", connectTimeoutMs = 2000, readTimeoutMs = 2000,
            resolve = { h -> asked += h; ips.map { java.net.InetAddress.getByName(it) }.toTypedArray() },
        )
        // the first address on the local network is the one connected to
        assertEquals(1_100_000L, named("8.8.8.8", "127.0.0.1").exchange(System::nanoTime).t2Us)
        assertEquals(listOf("pc.local"), asked)
        // a public address, or an IPv6 one, is no clock
        assertTrue(fails { named("8.8.8.8").exchange(System::nanoTime) }.contains("local network"))
        assertTrue(fails { named("::1").exchange(System::nanoTime) }.contains("local network"))
        assertTrue(fails { named().exchange(System::nanoTime) }.contains("local network"))
        // a name that does not resolve
        val gone = ClockClient("http://pc.local:$port/clock", resolve = { throw java.net.UnknownHostException("pc.local") })
        assertTrue(fails { gone.exchange(System::nanoTime) }.contains("cannot resolve"))
    }

    @Test
    fun onlyHttpUrlsOfLocalHostsAreClocks() {
        for (ok in listOf(
            "http://192.168.0.10:8000/clock", "http://192.168.1.42", "http://10.0.0.7:8080/", "http://172.16.5.5/poses?max=0",
            "http://169.254.10.1/t", "http://127.0.0.1:4711/clock?a=1&b=2", "http://localhost:9000/clock", "http://host-pc.local/clock",
            "HTTP://192.168.1.42/clock",
        )) {
            assertEquals(ok, ok, LocalAddress.httpUrl(ok))
        }
        for (no in listOf(
            "", "192.168.1.42", "192.168.1.42:8000/clock", "https://192.168.1.42/clock", "ftp://192.168.1.42/clock",
            "http://8.8.8.8/clock", "http://172.32.0.1/", "http://192.169.1.1/", "http://example.com/clock", "http://pc.local.example.com/",
            "http://192.168.1.42:0/", "http://192.168.1.42:99999/", "http://192.168.1.42:/clock", "http://192.168.1.42:80a/",
            "http://192.168.1/", "http://192.168.1.256/", "http://user@192.168.1.42/", "http://user:pw@192.168.1.42/",
            "http://192.168.1.42/clock#now", "http://-.local/", "http://.local/", "http://010.8.8.8/", "http://192.168.01.42/",
            " http://192.168.1.42/clock", "http://192.168.1.42/clock ", "http://192.168.1.42/a b", "http://192.168.1.42/ä",
            "http://[::1]/clock", "http://",
        )) {
            assertNull(no, LocalAddress.httpUrl(no))
        }
    }
}
