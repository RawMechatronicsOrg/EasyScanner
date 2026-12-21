package com.rawmechatronics.easyscanner

import java.io.BufferedInputStream
import java.io.ByteArrayOutputStream
import java.io.Closeable
import java.io.IOException
import java.io.InputStream
import java.io.OutputStream
import java.net.InetAddress
import java.net.ServerSocket
import java.net.Socket
import java.net.SocketException
import java.net.SocketTimeoutException
import java.net.URLDecoder
import java.util.Locale
import java.util.concurrent.ConcurrentHashMap

/*
 * A small HTTP/1.1 server for the hosted mode: the phone answering a host's
 * requests for stills, status, a preview and recordings (`docs/HOSTED.md`,
 * "Transport"). The platform has an HTTP client and no HTTP server, and what
 * is needed here is little: a request line, headers, a body with a length,
 * JSON and JPEG answers, files, one endless multipart stream. Connections are
 * kept alive — a host holds one open, and a new one costs a Wi-Fi round trip
 * on the scan's critical path. No Android classes: it runs in JVM tests.
 */

/** One request as the handler sees it. */
class HostedRequest(
    val method: String,
    /** The path without the query, percent-decoded. */
    val path: String,
    val query: Map<String, String>,
    /** Header names in lower case. */
    val headers: Map<String, String>,
    val body: ByteArray,
) {
    fun text(): String = String(body, Charsets.UTF_8)
}

/** What a handler answers. */
sealed class HostedResponse {
    /** A whole answer with a known length. */
    class Bytes(
        val status: Int,
        val contentType: String,
        val body: ByteArray,
        val headers: Map<String, String> = emptyMap(),
    ) : HostedResponse()

    /**
     * An answer without an end (the preview): [write] is handed the raw
     * stream after the header and runs until the client goes away, which it
     * learns by an [IOException] from the stream, or until [open] says no.
     */
    class Stream(val contentType: String, val write: (out: OutputStream, open: () -> Boolean) -> Unit) : HostedResponse()

    /** A file, sent from the disk as it is read, with its length: a chunk of film is too large to be held in memory. */
    class FileBody(
        val status: Int,
        val contentType: String,
        val file: java.io.File,
        val headers: Map<String, String> = emptyMap(),
    ) : HostedResponse()

    companion object {
        fun json(status: Int, json: String, headers: Map<String, String> = emptyMap()) =
            Bytes(status, "application/json", json.toByteArray(Charsets.UTF_8), headers)
    }
}

/**
 * Listens on [address] — one interface, not all of them — and hands every
 * request to [handler], each connection on a thread of its own. A handler
 * that throws answers 500 with the message as `{"error": …}`; it never takes
 * the server down.
 *
 * Whoever is on the network can connect, so what one of them can cost is
 * bounded: at most [maxConnections] at a time (the next is told 503 and
 * closed), a request that has begun must be whole within
 * [requestTimeoutMs], and a body takes memory only as it arrives.
 */
class HostedHttpServer(
    address: InetAddress,
    port: Int,
    private val maxConnections: Int = MAX_CONNECTIONS,
    private val requestTimeoutMs: Int = REQUEST_TIMEOUT_MS,
    /** A preview whose viewer has taken nothing for this long is dropped when somebody new connects. */
    private val streamWriteTimeoutMs: Int = STREAM_WRITE_TIMEOUT_MS,
    private val handler: (HostedRequest) -> HostedResponse,
) : Closeable {
    private val server = ServerSocket(port, 16, address)
    private val connections = ConcurrentHashMap.newKeySet<Socket>()
    /** Since when each endless answer has been standing in a write, 0 while it is not; by its connection. */
    private val writing = ConcurrentHashMap<Socket, java.util.concurrent.atomic.AtomicLong>()
    @Volatile private var open = true

    val port: Int get() = server.localPort

    init {
        Thread({
            while (open) {
                val socket = try {
                    server.accept()
                } catch (_: SocketException) {
                    break
                } catch (_: IOException) {
                    continue
                }
                dropStalledStreams()
                if (connections.size >= maxConnections) {
                    refuse(socket)
                    continue
                }
                connections += socket
                try {
                    Thread({ serve(socket) }, "node-http-connection").apply { isDaemon = true }.start()
                } catch (_: Throwable) {
                    // no thread to be had: this connection is dropped, the listener stays
                    connections -= socket
                    try {
                        socket.close()
                    } catch (_: IOException) {
                    }
                }
            }
        }, "node-http").apply { isDaemon = true }.start()
    }

    /** Stops listening and drops every connection, also a preview stream in full flow. */
    override fun close() {
        open = false
        try {
            server.close()
        } catch (_: IOException) {
        }
        for (s in connections) {
            try {
                s.close()
            } catch (_: IOException) {
            }
        }
        connections.clear()
    }

    /**
     * One connection too many: told so in a line, and closed. On the
     * listener's thread. What the client sent is read away for a moment
     * first: a socket closed over unread data is reset, and the reset can
     * reach the client before the line does.
     */
    private fun refuse(socket: Socket) {
        try {
            writeBytes(socket.getOutputStream(), HostedResponse.json(503, errorJson("too many connections")), keepAlive = false, body = true)
            socket.shutdownOutput()
            socket.soTimeout = REFUSE_DRAIN_MS
            val input = socket.getInputStream()
            val scrap = ByteArray(1024)
            val giveUp = System.nanoTime() + REFUSE_DRAIN_MS * 1_000_000L
            while (System.nanoTime() < giveUp && input.read(scrap) >= 0) Unit
        } catch (_: IOException) {
        } finally {
            try {
                socket.close()
            } catch (_: IOException) {
            }
        }
    }

    /**
     * A viewer that stopped reading leaves its stream standing in a write for
     * ever, and its connection with it. Looked for whenever somebody new
     * connects: that is when the room matters.
     */
    private fun dropStalledStreams() {
        val now = System.nanoTime()
        for ((socket, since) in writing) {
            val t = since.get()
            if (t != 0L && now - t > streamWriteTimeoutMs * 1_000_000L) {
                try {
                    socket.close()
                } catch (_: IOException) {
                }
                // its place is free at once, for the one who is connecting now
                connections -= socket
                writing -= socket
            }
        }
    }

    /** Notes how long the write under way has been standing. */
    private class Watched(private val out: OutputStream, private val since: java.util.concurrent.atomic.AtomicLong) : OutputStream() {
        override fun write(b: Int) = timed { out.write(b) }
        override fun write(b: ByteArray, off: Int, len: Int) = timed { out.write(b, off, len) }
        override fun flush() = timed { out.flush() }

        private inline fun timed(block: () -> Unit) {
            since.set(System.nanoTime())
            try {
                block()
            } finally {
                since.set(0L)
            }
        }
    }

    private fun serve(socket: Socket) {
        try {
            socket.tcpNoDelay = true
            val input = BufferedInputStream(socket.getInputStream())
            val output = socket.getOutputStream()
            while (open) {
                val request = try {
                    read(socket, input) ?: break
                } catch (e: BadRequest) {
                    writeBytes(output, HostedResponse.json(400, errorJson(e.message ?: "bad request")), keepAlive = false, body = true)
                    break
                }
                // a HEAD is its GET without the body
                val head = request.method == "HEAD"
                val response = try {
                    handler(if (head) HostedRequest("GET", request.path, request.query, request.headers, request.body) else request)
                } catch (e: Exception) {
                    HostedResponse.json(500, errorJson(e.message ?: e.javaClass.simpleName))
                }
                val keepAlive = request.headers["connection"]?.lowercase(Locale.ROOT) != "close"
                when (response) {
                    is HostedResponse.Bytes -> writeBytes(output, response, keepAlive, body = !head)
                    is HostedResponse.FileBody -> {
                        val sent = try {
                            writeFile(socket, output, response, keepAlive, body = !head)
                        } catch (e: java.io.FileNotFoundException) {
                            writeBytes(output, HostedResponse.json(404, errorJson("${response.file.name} is gone")), keepAlive, body = !head)
                            true
                        }
                        if (!sent) break
                    }
                    is HostedResponse.Stream -> {
                        output.write(
                            ("HTTP/1.1 200 OK\r\nContent-Type: ${response.contentType}\r\nCache-Control: no-store\r\n" +
                                "Connection: close\r\n\r\n").toByteArray(Charsets.US_ASCII)
                        )
                        output.flush()
                        if (!head) {
                            socket.soTimeout = 0
                            val since = java.util.concurrent.atomic.AtomicLong(0L)
                            writing[socket] = since
                            response.write(Watched(output, since)) { open && !socket.isClosed }
                        }
                        break
                    }
                }
                if (!keepAlive) break
            }
        } catch (_: SocketTimeoutException) {
            // idle: the client opens another when it has something to say
        } catch (_: IOException) {
            // the client went away
        } finally {
            connections -= socket
            writing -= socket
            try {
                socket.close()
            } catch (_: IOException) {
            }
        }
    }

    private class BadRequest(message: String) : Exception(message)

    /**
     * The next request on the connection, or null when the client closed it.
     * An idle kept-alive connection may wait [IDLE_TIMEOUT_MS] for its next
     * request; once the first byte is there, the whole request has
     * [requestTimeoutMs] — a client that sends a byte now and then holds a
     * thread no longer than that and one more wait for a byte, twice it at most.
     */
    private fun read(socket: Socket, input: InputStream): HostedRequest? {
        socket.soTimeout = IDLE_TIMEOUT_MS
        input.mark(1)
        if (input.read() < 0) return null
        input.reset()
        socket.soTimeout = requestTimeoutMs
        val deadline = System.nanoTime() + requestTimeoutMs * 1_000_000L
        val head = readHead(input, deadline) ?: return null
        val lines = head.split("\r\n")
        val first = lines[0].split(' ')
        if (first.size < 2) throw BadRequest("malformed request line")
        val headers = HashMap<String, String>()
        for (line in lines.drop(1)) {
            val colon = line.indexOf(':')
            if (colon > 0) headers[line.substring(0, colon).trim().lowercase(Locale.ROOT)] = line.substring(colon + 1).trim()
        }
        if (headers["transfer-encoding"] != null) throw BadRequest("a body needs a Content-Length")
        // a length that is not a number would leave the body to be read as the next request
        val length = headers["content-length"]?.let { it.toIntOrNull() ?: throw BadRequest("malformed Content-Length") } ?: 0
        if (length < 0 || length > MAX_BODY) throw BadRequest("body too large")
        // memory as the body arrives, not as it is announced
        val collected = ByteArrayOutputStream(minOf(length, 8192))
        val chunk = ByteArray(8192)
        while (collected.size() < length) {
            if (System.nanoTime() > deadline) throw SocketTimeoutException("request too slow")
            val n = input.read(chunk, 0, minOf(chunk.size, length - collected.size()))
            if (n < 0) return null
            collected.write(chunk, 0, n)
        }
        val body = collected.toByteArray()
        val target = first[1]
        val rawPath = target.substringBefore('?')
        val query = HashMap<String, String>()
        if ('?' in target) {
            for (pair in target.substringAfter('?').split('&')) {
                if (pair.isEmpty()) continue
                query[decode(pair.substringBefore('='))] = decode(pair.substringAfter('=', ""))
            }
        }
        return HostedRequest(first[0].uppercase(Locale.ROOT), decode(rawPath), query, headers, body)
    }

    private fun decode(s: String): String = try {
        URLDecoder.decode(s, "UTF-8")
    } catch (_: IllegalArgumentException) {
        throw BadRequest("malformed percent-encoding")
    }

    /** The request head up to the blank line, or null at the end of the stream. */
    private fun readHead(input: InputStream, deadline: Long): String? {
        val buf = ByteArrayOutputStream(512)
        var tail = 0
        while (true) {
            val c = input.read()
            if (c < 0) return null
            buf.write(c)
            if (buf.size() > MAX_HEAD) throw BadRequest("request head too large")
            if (System.nanoTime() > deadline) throw SocketTimeoutException("request too slow")
            tail = (tail shl 8) or c
            if (tail == 0x0D0A0D0A) return String(buf.toByteArray(), 0, buf.size() - 4, Charsets.ISO_8859_1)
        }
    }

    /**
     * The file as it is on the disk now, with its length. False when it grew
     * or shrank while it was sent: the connection must go, the client sees a
     * body shorter than announced.
     */
    private fun writeFile(socket: Socket, output: OutputStream, r: HostedResponse.FileBody, keepAlive: Boolean, body: Boolean): Boolean {
        r.file.inputStream().use { input ->
            val length = r.file.length()
            val head = StringBuilder("HTTP/1.1 ${r.status} ${reason(r.status)}\r\n")
            head.append("Content-Type: ${r.contentType}\r\nContent-Length: $length\r\n")
            for ((k, v) in r.headers) head.append("$k: $v\r\n")
            head.append(if (keepAlive) "Connection: keep-alive\r\n\r\n" else "Connection: close\r\n\r\n")
            output.write(head.toString().toByteArray(Charsets.ISO_8859_1))
            if (!body) {
                output.flush()
                return true
            }
            // a large file over a slow link: no request timeout while it goes
            socket.soTimeout = 0
            val buf = ByteArray(256 * 1024)
            var left = length
            while (left > 0) {
                val n = input.read(buf, 0, minOf(buf.size.toLong(), left).toInt())
                if (n < 0) return false
                output.write(buf, 0, n)
                left -= n
            }
            output.flush()
            return true
        }
    }

    private fun writeBytes(output: OutputStream, r: HostedResponse.Bytes, keepAlive: Boolean, body: Boolean) {
        val head = StringBuilder("HTTP/1.1 ${r.status} ${reason(r.status)}\r\n")
        head.append("Content-Type: ${r.contentType}\r\nContent-Length: ${r.body.size}\r\n")
        for ((k, v) in r.headers) head.append("$k: $v\r\n")
        head.append(if (keepAlive) "Connection: keep-alive\r\n\r\n" else "Connection: close\r\n\r\n")
        output.write(head.toString().toByteArray(Charsets.ISO_8859_1))
        if (body) output.write(r.body)
        output.flush()
    }

    companion object {
        const val IDLE_TIMEOUT_MS = 30_000
        /** A request that has begun is whole within this, or the connection is closed. */
        const val REQUEST_TIMEOUT_MS = 10_000
        /** A host holds a handful: its client's pool, a preview, the waits for stills. */
        const val MAX_CONNECTIONS = 32
        /** How long a refused client's request is read away before its connection is closed. */
        const val REFUSE_DRAIN_MS = 200
        const val STREAM_WRITE_TIMEOUT_MS = 10_000
        const val MAX_HEAD = 16 * 1024
        /** Bodies are small JSON objects. */
        const val MAX_BODY = 256 * 1024

        fun errorJson(message: String): String = "{\"error\":" + org.json.JSONObject.quote(message) + "}"

        private fun reason(status: Int) = when (status) {
            200 -> "OK"
            201 -> "Created"
            202 -> "Accepted"
            400 -> "Bad Request"
            404 -> "Not Found"
            405 -> "Method Not Allowed"
            409 -> "Conflict"
            500 -> "Internal Server Error"
            501 -> "Not Implemented"
            502 -> "Bad Gateway"
            503 -> "Service Unavailable"
            504 -> "Gateway Timeout"
            507 -> "Insufficient Storage"
            else -> "Status"
        }
    }
}
