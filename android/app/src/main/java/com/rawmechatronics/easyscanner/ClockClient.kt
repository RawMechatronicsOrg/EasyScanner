package com.rawmechatronics.easyscanner

import org.json.JSONException
import org.json.JSONObject
import java.io.IOException
import java.math.BigInteger
import java.net.HttpURLConnection
import java.net.Inet4Address
import java.net.InetAddress
import java.net.SocketTimeoutException
import java.net.URL
import java.net.URLConnection
import java.util.Locale
import java.util.concurrent.ScheduledThreadPoolExecutor
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

/*
 * The clock reference of a hosted recording (`docs/HOSTED.md`, "Clock"): a
 * URL the host names in `POST /record/open`. The phone sends it `GET`, as
 * given; the reference answers `t2_us` and `t3_us`, its own clock when the
 * request arrived and just before the reply went out, and may name that
 * clock with `boot`. With `t1` and `t4`, taken around the request on the
 * camera's clock, that is one NTP-style exchange. Nothing else is asked of
 * the reference. No Android classes: all of this runs in JVM tests.
 */

/** Why an exchange with the clock reference did not work. */
class ClockException(message: String, cause: Throwable? = null) : Exception(message, cause)

/**
 * One clock exchange: [t1Ns] and [t4Ns] on the camera's clock, just before
 * the request went out and once the whole reply was in; [t2Us] and [t3Us] the
 * reference's, as it answered; [boot] its name for its clock, null when it
 * gave none.
 */
data class ClockExchange(val t1Ns: Long, val t2Us: Long, val t3Us: Long, val t4Ns: Long, val boot: Long? = null) {
    /** The round trip on the wire: what the phone waited, less what the reference took. */
    val delayNs get() = (t4Ns - t1Ns) - (t3Us - t2Us) * 1000L

    /** The `x` line of `clock_NNNN.jsonl`, without its line end. */
    fun line(): String =
        """{"k":"x","t1_ns":$t1Ns,"t2_us":$t2Us,"t3_us":$t3Us,"t4_ns":$t4Ns""" + (boot?.let { ""","boot":$it""" } ?: "") + "}"

    companion object {
        /**
         * The reference's answer: a JSON object with `t2_us` and `t3_us`
         * integers, and `boot` an integer where it is given. Other keys are
         * not read.
         */
        fun parse(body: String, t1Ns: Long, t4Ns: Long): ClockExchange {
            val o = try {
                JSONObject(body)
            } catch (e: JSONException) {
                throw ClockException("the answer is not a JSON object", e)
            }
            return ClockExchange(t1Ns, integer(o, "t2_us"), integer(o, "t3_us"), t4Ns, if (o.isNull("boot")) null else integer(o, "boot"))
        }

        private fun integer(o: JSONObject, key: String): Long {
            if (!o.has(key) || o.isNull(key)) throw ClockException("the answer has no $key")
            return when (val v = o.get(key)) {
                is Int -> v.toLong()
                is Long -> v
                is BigInteger -> if (v.bitLength() <= 63) v.toLong() else throw ClockException("$key is out of range")
                else -> throw ClockException("$key is not an integer: $v")
            }
        }
    }
}

/**
 * The clock reference at [url], an address [LocalAddress.httpUrl] let
 * through. Every exchange blocks until the reference has answered, so call
 * from a worker thread. The platform's `HttpURLConnection` is the whole
 * transport, one connection per exchange; [open] pins the requests to a
 * network (the Wi-Fi, which may have no internet).
 */
class ClockClient(
    val url: String,
    private val open: (URL) -> URLConnection = { it.openConnection() },
    private val connectTimeoutMs: Int = 2500,
    private val readTimeoutMs: Int = 3000,
    /** The whole exchange, connect to last byte: a reference that trickles or streams is cut off at this. */
    private val deadlineMs: Long = DEADLINE_MS,
    /** Resolves a `*.local` name: the bound network's `getAllByName`, so the answer is checked before it is used. */
    private val resolve: (String) -> Array<InetAddress> = { InetAddress.getAllByName(it) },
) {
    /**
     * One exchange: `GET` [url]. [clock] is the camera's: `t1` is taken once
     * the connection is up, right before the request goes out, so the
     * connection set-up is not part of the exchange; `t4` once the whole
     * reply is in. Anything but a `200` with a readable answer is a
     * [ClockException].
     */
    fun exchange(clock: () -> Long): ClockExchange {
        var connected = false
        var conn: HttpURLConnection? = null
        val late = AtomicBoolean()
        var watchdog: java.util.concurrent.ScheduledFuture<*>? = null
        try {
            val target = URL(url)
            // a `.local` name is resolved here, on the bound network, and only an address on the local network is connected to
            val host = target.host
            val dial = if (host.lowercase(Locale.ROOT).endsWith(".local")) {
                val ip = try {
                    resolve(host).filterIsInstance<Inet4Address>().firstOrNull { LocalAddress.isLocal(it.hostAddress ?: "") }
                } catch (e: IOException) {
                    throw ClockException("cannot resolve $host (${e.message ?: e.javaClass.simpleName})", e)
                } ?: throw ClockException("$host does not resolve to an IPv4 address on the local network")
                URL(target.protocol, ip.hostAddress, target.port, target.file)
            } else target
            conn = open(dial) as HttpURLConnection
            val c = conn
            watchdog = WATCHDOG.schedule({ late.set(true); c.disconnect() }, deadlineMs, TimeUnit.MILLISECONDS)
            if (dial !== target) conn.setRequestProperty("Host", if (target.port > 0) "$host:${target.port}" else host)
            conn.requestMethod = "GET"
            conn.connectTimeout = connectTimeoutMs
            conn.readTimeout = readTimeoutMs
            conn.useCaches = false
            // a redirect could lead off the local network: it is an answer like any other that is not 200
            conn.instanceFollowRedirects = false
            conn.setRequestProperty("Connection", "close")
            conn.setRequestProperty("Accept", "application/json")
            conn.connect()
            connected = true
            // the connection is up: what follows is the request itself
            val t1 = clock()
            val code = conn.responseCode
            val stream = if (code >= 400) conn.errorStream else conn.inputStream
            val body = stream?.use { readCapped(it) } ?: ByteArray(0)
            val t4 = clock()
            if (code != 200) throw ClockException("the clock at $url answered HTTP $code")
            return try {
                ClockExchange.parse(String(body, Charsets.UTF_8), t1, t4)
            } catch (e: ClockException) {
                throw ClockException("the clock at $url: ${e.message}", e)
            }
        } catch (e: SocketTimeoutException) {
            if (late.get()) throw ClockException("the clock at $url did not finish its answer within $deadlineMs ms", e)
            if (connected) throw ClockException("the clock at $url did not answer in time", e)
            throw ClockException("nothing answers at $url (connection timed out)", e)
        } catch (e: IOException) {
            if (late.get()) throw ClockException("the clock at $url did not finish its answer within $deadlineMs ms", e)
            if (connected) throw ClockException("the connection to $url broke (${e.message ?: e.javaClass.simpleName})", e)
            throw ClockException("cannot reach $url (${e.message ?: e.javaClass.simpleName})", e)
        } finally {
            watchdog?.cancel(false)
            conn?.disconnect()
        }
    }

    /** At most [MAX_ANSWER] bytes: a longer answer is no clock's. */
    private fun readCapped(stream: java.io.InputStream): ByteArray {
        val out = java.io.ByteArrayOutputStream()
        val buf = ByteArray(4096)
        while (true) {
            val n = stream.read(buf)
            if (n < 0) break
            if (out.size() + n > MAX_ANSWER) throw ClockException("the clock at $url: answer too large (over $MAX_ANSWER bytes)")
            out.write(buf, 0, n)
        }
        return out.toByteArray()
    }

    companion object {
        const val DEADLINE_MS = 3000L
        const val MAX_ANSWER = 64 * 1024
        private val WATCHDOG = ScheduledThreadPoolExecutor(1) { r -> Thread(r, "clock-deadline").apply { isDaemon = true } }
            .apply { removeOnCancelPolicy = true }
    }
}

/**
 * Where the phone sends requests of its own: a host on the local network
 * only. The clock reference speaks plain HTTP, and the platform's cleartext
 * switch cannot be limited to private address ranges
 * (`res/xml/network_security_config.xml`), so the limit is kept here: an IPv4
 * literal in a private, link-local or loopback range, `localhost`, or an mDNS
 * name (`*.local`). Anything else — a public address, an internet host name,
 * `https://` — is refused.
 */
object LocalAddress {
    /**
     * [text] itself when it is a URL the phone may send `GET` to as it is
     * (`docs/HOSTED.md`, "The reference"): `http://`, a local host, an
     * optional port, path and query; no user name, no fragment, nothing that
     * would have to be escaped first. Else null.
     */
    fun httpUrl(text: String): String? {
        if (!text.regionMatches(0, "http://", 0, 7, ignoreCase = true)) return null
        // nothing a URL cannot carry as it is: no space, no control character, nothing beyond ASCII
        if (text.any { it <= ' ' || it.code >= 0x7f }) return null
        val rest = text.substring(7)
        if ('#' in rest) return null
        val authority = rest.substringBefore('/').substringBefore('?')
        if ('@' in authority) return null
        if (':' in authority) {
            val port = authority.substringAfter(':')
            if (port.isEmpty() || port.length > 5 || port.any { it !in '0'..'9' } || port.toInt() !in 1..65535) return null
        }
        return if (isLocal(authority.substringBefore(':'))) text else null
    }

    fun isLocal(host: String): Boolean {
        val h = host.lowercase(Locale.ROOT)
        val octets = h.split('.')
        if (octets.size == 4 && octets.all { o -> o.isNotEmpty() && o.length <= 3 && o.all { it in '0'..'9' } }) {
            val (a, b) = octets.map { it.toInt() }
            // a leading zero is octal to some resolvers: 010.x would then not be the 10.x it looks like
            if (octets.any { it.toInt() > 255 || (it.length > 1 && it[0] == '0') }) return false
            return a == 10 || a == 127 || (a == 172 && b in 16..31) || (a == 192 && b == 168) || (a == 169 && b == 254)
        }
        val label = Regex("[a-z0-9]([a-z0-9-]*[a-z0-9])?")
        return h == "localhost" || (h.endsWith(".local") && h.removeSuffix(".local").split('.').all { label.matches(it) })
    }
}
