package com.rawmechatronics.easyscanner

import java.io.ByteArrayOutputStream
import java.io.Closeable
import java.io.InputStream
import java.net.InetAddress
import java.net.ServerSocket
import java.net.Socket
import java.net.SocketException
import java.util.concurrent.CopyOnWriteArrayList

/**
 * A clock reference on the loopback interface, for tests (`docs/HOSTED.md`,
 * "The reference"): `GET` [path] answers `t2_us`, `t3_us` and [boot] (left
 * out when null), its clock moving on by [stepUs] with every request. Any
 * other path or method is `404`.
 */
class FakeClock(private val path: String = "/clock") : Closeable {
    class Response(val code: Int, val body: String, val endless: Boolean = false)

    private val server = ServerSocket(0, 50, InetAddress.getLoopbackAddress())
    val url = "http://127.0.0.1:${server.localPort}$path"

    /** Every request, as `METHOD /path?query`. */
    val requests = CopyOnWriteArrayList<String>()

    /** Random per start-up of the reference; null: it names no clock. */
    @Volatile var boot: Long? = 3_735_928_559L
    /** How far its clock moves on with each request, microseconds. */
    @Volatile var stepUs = 100_000L

    /** Seen first: a non-null answer replaces the model's; may also block. */
    @Volatile var intercept: ((method: String, path: String) -> Response?)? = null

    private var clockUs = 1_000_000L

    init {
        Thread({
            while (true) {
                val socket = try {
                    server.accept()
                } catch (_: SocketException) {
                    break
                }
                Thread({ socket.use { serve(it) } }, "fake-clock-request").apply { isDaemon = true }.start()
            }
        }, "fake-clock").apply { isDaemon = true }.start()
    }

    /** It drops off the network. */
    override fun close() {
        server.close()
    }

    @Synchronized
    private fun answer(method: String, target: String): Response {
        if (method != "GET" || target != path) return Response(404, "no such page")
        clockUs += stepUs
        val t2 = clockUs
        clockUs += 400
        return Response(200, """{"t2_us":$t2,"t3_us":$clockUs""" + (boot?.let { ""","boot":$it""" } ?: "") + "}")
    }

    private fun serve(socket: Socket) {
        try {
            val input = socket.getInputStream()
            val head = readHead(input) ?: return
            val (method, target) = head.split("\r\n")[0].split(' ')
            requests += "$method $target"
            val r = intercept?.invoke(method, target) ?: answer(method, target)
            val bytes = r.body.toByteArray(Charsets.UTF_8)
            val out = socket.getOutputStream()
            if (r.endless) {
                // a stream with no end, like a camera's MJPEG: until the client hangs up
                out.write("HTTP/1.1 200 X\r\nContent-Type: multipart/x-mixed-replace\r\nConnection: close\r\n\r\n".toByteArray(Charsets.US_ASCII))
                val chunk = ByteArray(4096) { 'x'.code.toByte() }
                while (true) {
                    out.write(chunk)
                    out.flush()
                    Thread.sleep(5)
                }
            }
            out.write(
                ("HTTP/1.1 ${r.code} X\r\nContent-Type: application/json\r\n" +
                    "Content-Length: ${bytes.size}\r\nConnection: close\r\n\r\n").toByteArray(Charsets.US_ASCII)
            )
            out.write(bytes)
            out.flush()
        } catch (_: InterruptedException) {
        } catch (_: java.io.IOException) {
            // the client hung up, or the reference was closed under the request
        }
    }

    private fun readHead(input: InputStream): String? {
        val buf = ByteArrayOutputStream()
        while (true) {
            val c = input.read()
            if (c < 0) return null
            buf.write(c)
            val s = buf.toByteArray()
            val n = s.size
            if (n >= 4 && s[n - 4] == '\r'.code.toByte() && s[n - 3] == '\n'.code.toByte() &&
                s[n - 2] == '\r'.code.toByte() && s[n - 1] == '\n'.code.toByte()
            ) return String(s, Charsets.US_ASCII)
        }
    }
}
