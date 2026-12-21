package com.rawmechatronics.easyscanner

import java.io.IOException
import java.net.Inet4Address
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.Socket
import java.util.Locale

/**
 * The phone-led side of a stream (`docs/STREAM.md`, "Phone-led"): the
 * phone's own scan screen runs with its engine on a PC, and connects to it
 * at [host]:[port] (a host on the local network only, the rule of a clock
 * URL, [LocalAddress]). The phone speaks first. A lost connection is made
 * again once a second ([StreamTiming.reconnectMs]) with the same
 * `stream_id`; after [StreamTiming.giveUpMs] without one the stream is given
 * up, and [StreamListener.closed] says so for the screen.
 */
class StreamClient(
    val session: StreamSession,
    val host: String,
    val port: Int = DEFAULT_PORT,
    /** Resolves a `*.local` name on the Wi-Fi network, so the answer is checked before it is used. */
    private val resolve: (String) -> Array<InetAddress> = { InetAddress.getAllByName(it) },
    private val connect: (InetSocketAddress, Int) -> Socket = { a, timeout -> Socket().also { it.connect(a, timeout) } },
) {
    init {
        refusal(host, port)?.let { throw IllegalArgumentException(it) }
    }

    /** Why the last attempt to connect, or the last connection, ended; null before any. */
    @Volatile var lastError: String? = null
        private set

    /** Starts connecting; returns this. */
    fun start(): StreamClient {
        Thread({ run() }, "stream-connect").apply { isDaemon = true }.start()
        return this
    }

    /** The user stopped: what waits goes, then `END`; the stream is closed when this returns. */
    fun stop(reason: String = "") = session.end(reason)

    private fun run() {
        val timing = session.timing
        var downSince = System.nanoTime()
        while (!session.isClosed) {
            val before = session.connections
            val why = try {
                val socket = connect(InetSocketAddress(address(), port), timing.connectTimeoutMs)
                session.serve(socket, opener = true)
            } catch (e: IOException) {
                "cannot reach $host:$port (${e.message ?: e.javaClass.simpleName})"
            }
            if (session.isClosed) break
            val now = System.nanoTime()
            // a connection was in: the 60 s run from its loss
            if (session.connections != before) downSince = now
            lastError = why
            if (now - downSince >= timing.giveUpMs * 1_000_000L) {
                session.abandon("no connection to the host at $host:$port for ${timing.giveUpMs / 1000.0} s: $why")
                break
            }
            session.awaitClosed(timing.reconnectMs)
        }
    }

    /** The host's address: an IPv4 literal or `localhost` as it is; a `*.local` name resolved, and only an address on the local network taken. */
    private fun address(): InetAddress {
        if (!host.lowercase(Locale.ROOT).endsWith(".local")) return InetAddress.getByName(host)
        return resolve(host).filterIsInstance<Inet4Address>().firstOrNull { LocalAddress.isLocal(it.hostAddress ?: "") }
            ?: throw IOException("$host does not resolve to an IPv4 address on the local network")
    }

    companion object {
        /** The host's port unless it says another. */
        const val DEFAULT_PORT = 8090

        /** Why the phone does not connect to [host]:[port]; null when it does: a host on the local network and a port of 1–65535. */
        fun refusal(host: String, port: Int): String? = when {
            host.isBlank() -> "no PC address is set"
            !LocalAddress.isLocal(host) -> "$host is not a host on the local network"
            port !in 1..65535 -> "port $port"
            else -> null
        }

        /**
         * The host's address as the user gives it, `<ip>:<port>` or `<ip>`
         * (port [DEFAULT_PORT]): a host on the local network and a port of
         * 1–65535; null for anything else.
         */
        fun parse(text: String): Pair<String, Int>? {
            val t = text.trim()
            val host = t.substringBefore(':')
            val port = if (':' in t) t.substringAfter(':').takeIf { p -> p.length in 1..5 && p.all { it in '0'..'9' } }?.toInt() else DEFAULT_PORT
            if (port == null || port !in 1..65535 || !LocalAddress.isLocal(host)) return null
            return host to port
        }
    }
}
