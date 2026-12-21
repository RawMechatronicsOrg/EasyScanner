package com.rawmechatronics.easyscanner

import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.Closeable
import java.io.InputStream
import java.net.InetAddress
import java.net.ServerSocket
import java.net.Socket
import java.net.SocketException
import java.util.concurrent.CopyOnWriteArrayList

/**
 * A host on the loopback interface, for tests: the routes of Orbiter's
 * `docs/HOST_API.md` over sessions kept in memory, with the rules that make
 * an upload resumable — the same thing again is `200`, something else under
 * the same name is `409`, a finished session takes nothing new — and the
 * checks the real host makes on what it is sent (a declared length, the JPEG
 * and PLY signatures, the row's `file`, `side` and `n`). The files of a laser
 * sweep (`PUT .../sweep/{name}`) are kept by the same rules, and finish
 * checks their count when the phone states one.
 */
class FakeHost(private val token: String = "") : Closeable {
    class Session(val json: ByteArray) {
        /** `file` of a row to the row's JSON text, in order of arrival. */
        val rows = LinkedHashMap<String, String>()
        val jpegs = HashMap<String, ByteArray>()
        val clouds = LinkedHashMap<String, ByteArray>()
        val sweep = LinkedHashMap<String, ByteArray>()
        var sealedWith: Int? = null
    }

    /** The bodies of every finish, as sent. */
    val finishBodies = CopyOnWriteArrayList<String>()

    private val server = ServerSocket(0, 50, InetAddress.getLoopbackAddress())
    val baseUrl = "http://127.0.0.1:${server.localPort}"
    val sessions = LinkedHashMap<String, Session>()

    /** Every request, as `METHOD /path`. */
    val requests = CopyOnWriteArrayList<String>()

    /** Break the connection, without an answer, on the request with this number (1 is the first). */
    @Volatile var breakAt = 0
    /** Like [breakAt], but the host stores what it was sent first: the answer is what is lost. */
    @Volatile var loseAnswerAt = 0
    /** Answer this status to everything. */
    @Volatile var failWith = 0
    /** Break the connection, without an answer, on every request whose `METHOD /path` starts with one of these. */
    @Volatile var breakOn: List<String> = emptyList()
    /** Answer this status to everything that is not a GET: the host cannot store anything just now. */
    @Volatile var failWritesWith = 0
    /** Answer the status to every request whose `METHOD /path` starts with the text. */
    @Volatile var failOn: Pair<String, Int>? = null
    /** Take this long to answer every request whose `METHOD /path` starts with the text. */
    @Volatile var slowOn: Pair<String, Long>? = null
    /** Something else answers at this address: the sign-in page of a network, with a `200`. */
    @Volatile var signInPage = false

    init {
        Thread({
            while (true) {
                val socket = try {
                    server.accept()
                } catch (_: SocketException) {
                    break
                }
                Thread({ socket.use { serve(it) } }, "fake-host-request").apply { isDaemon = true }.start()
            }
        }, "fake-host").apply { isDaemon = true }.start()
    }

    /** The host goes away. */
    override fun close() = server.close()

    fun count(prefix: String) = requests.count { it.startsWith(prefix) }

    private class Reply(val code: Int, val body: String)

    private fun serve(socket: Socket) {
        try {
            val input = socket.getInputStream()
            val head = readHead(input) ?: return
            val lines = head.split("\r\n")
            val (method, path) = lines[0].split(' ')
            fun header(name: String) = lines.firstOrNull { it.startsWith("$name:", ignoreCase = true) }?.substringAfter(':')?.trim()
            val length = header("content-length")?.toInt()
            val body = readBody(input, length ?: 0)
            val number = synchronized(this) {
                requests += "$method $path"
                requests.size
            }
            if (number == breakAt || breakOn.any { "$method $path".startsWith(it) }) return
            slowOn?.let { (prefix, ms) -> if ("$method $path".startsWith(prefix)) Thread.sleep(ms) }
            val reply = synchronized(this) {
                when {
                    signInPage -> Reply(200, "<html><body>Sign in to this network</body></html>")
                    failOn?.let { "$method $path".startsWith(it.first) } == true -> Reply(failOn!!.second, """{"detail":"the host fails on this"}""")
                    failWritesWith != 0 && method != "GET" -> Reply(failWritesWith, """{"detail":"the host cannot store this now"}""")
                    failWith != 0 -> Reply(failWith, """{"detail":"the host is unwell"}""")
                    token.isNotEmpty() && header("authorization") != "Bearer $token" -> Reply(401, """{"detail":"missing or wrong bearer token"}""")
                    else -> answer(method, path, header("content-type").orEmpty(), length, header("transfer-encoding"), body)
                }
            }
            if (number == loseAnswerAt) return
            val bytes = reply.body.toByteArray(Charsets.UTF_8)
            val out = socket.getOutputStream()
            out.write(
                ("HTTP/1.1 ${reply.code} X\r\nContent-Type: application/json\r\n" +
                    "Content-Length: ${bytes.size}\r\nConnection: close\r\n\r\n").toByteArray(Charsets.US_ASCII)
            )
            out.write(bytes)
            out.flush()
        } catch (_: java.io.IOException) {
            // the client hung up, or the host was closed under the request
        }
    }

    private fun readHead(input: InputStream): String? {
        val buf = ByteArrayOutputStream()
        var tail = 0
        while (true) {
            val c = input.read()
            if (c < 0) return null
            buf.write(c)
            tail = (tail shl 8) or c
            if (tail == 0x0D0A0D0A) return String(buf.toByteArray(), Charsets.US_ASCII)
        }
    }

    private fun readBody(input: InputStream, n: Int): ByteArray {
        val out = ByteArray(n)
        var got = 0
        while (got < n) {
            val k = input.read(out, got, n - got)
            if (k < 0) break
            got += k
        }
        return out.copyOf(got)
    }

    private fun error(code: Int, detail: String) = Reply(code, JSONObject().put("detail", detail).toString())

    private fun answer(method: String, path: String, type: String, length: Int?, chunked: String?, body: ByteArray): Reply {
        val parts = path.removePrefix("/host/sessions").trim('/').split('/').filter { it.isNotEmpty() }
        if (!path.startsWith("/host/sessions")) return error(404, "Not Found")
        if (parts.isEmpty()) {
            if (method != "POST") return error(405, "Method Not Allowed")
            if (!type.startsWith("application/json")) return error(415, "expected application/json")
            val doc = try {
                JSONObject(String(body, Charsets.UTF_8))
            } catch (e: Exception) {
                return error(400, "invalid JSON")
            }
            if (doc.optString("schema") != "orbiter.native.photo_session.v1") return error(400, "unknown schema")
            val id = doc.optString("session_id")
            if (!Regex("[a-z0-9][a-z0-9_-]{0,63}").matches(id)) return error(400, "invalid session id")
            val had = sessions[id]
            if (had != null) {
                // "the same content" is the same JSON value
                return if (JSONObject(String(had.json, Charsets.UTF_8)).similar(doc)) Reply(200, """{"session_id":"$id","created":false}""")
                else error(409, "session $id exists with a different session.json")
            }
            sessions[id] = Session(body)
            return Reply(201, """{"session_id":"$id","created":true}""")
        }
        val id = parts[0]
        val s = sessions[id] ?: return error(404, "no session $id")
        return when {
            parts.size == 1 && method == "GET" -> Reply(200, statusJson(id, s))
            parts.size == 2 && parts[1] == "photos" && method == "POST" -> addPhoto(s, type, length, chunked, body)
            parts.size == 3 && parts[1] == "clouds" && method == "PUT" -> {
                val name = parts[2]
                when {
                    name != "laser.ply" && name != "scan.ply" -> error(400, "not a cloud name: $name")
                    !type.startsWith("application/octet-stream") -> error(415, "expected application/octet-stream")
                    !String(body, 0, minOf(4, body.size), Charsets.US_ASCII).startsWith("ply\n") -> error(400, "not a PLY file")
                    s.sealedWith != null -> error(409, "session $id is finished")
                    else -> {
                        s.clouds[name] = body
                        Reply(200, """{"file":"$name","size":${body.size}}""")
                    }
                }
            }
            parts.size == 3 && parts[1] == "sweep" && method == "PUT" -> putSweep(id, s, parts[2], type, length, chunked, body)
            parts.size == 2 && parts[1] == "finish" && method == "POST" -> {
                finishBodies += String(body, Charsets.UTF_8)
                val doc = if (body.isEmpty()) null else try {
                    JSONObject(String(body, Charsets.UTF_8))
                } catch (e: Exception) {
                    return error(400, "invalid JSON")
                }
                val n = if (doc == null) null else try {
                    doc.getInt("photos")
                } catch (e: Exception) {
                    return error(400, "photos must be an integer")
                }
                val sweepCount = if (doc != null && doc.has("sweep")) doc.optInt("sweep", -1) else null
                val sealed = s.sealedWith
                when {
                    sweepCount != null && sweepCount != s.sweep.size -> error(409, "the phone states $sweepCount sweep files, the host holds ${s.sweep.size}")
                    // session_store.finish: a row without its file is not sealed
                    s.rows.keys.any { it !in s.jpegs } -> error(409, "a photograph listed has no file")
                    n != null && n != s.rows.size -> error(409, "the phone states $n photographs, the host holds ${s.rows.size}")
                    sealed != null && n != null && n != sealed -> error(409, "finished with $sealed photographs")
                    else -> {
                        s.sealedWith = s.rows.size
                        Reply(200, finishedJson(id, s).toString())
                    }
                }
            }
            else -> error(404, "Not Found")
        }
    }

    /** `PUT /host/sessions/{id}/sweep/{name}`: `201` stored, `200` the same bytes again, `409` other bytes or a finished session. */
    private fun putSweep(id: String, s: Session, name: String, type: String, length: Int?, chunked: String?, body: ByteArray): Reply {
        if (length == null || chunked != null) return error(411, "a sweep file needs a Content-Length")
        if (!type.startsWith("application/octet-stream")) return error(415, "expected application/octet-stream")
        if (!Regex("""video_\d{4,6}\.(mp4|json)|rig_\d{4,6}\.jsonl|run\.json""").matches(name)) return error(400, "not a sweep file name: $name")
        val had = s.sweep[name]
        if (had != null) return if (had.contentEquals(body)) Reply(200, """{"file":"$name","size":${body.size},"stored":false}""")
        else error(409, "sweep/$name is already stored with different bytes")
        if (s.sealedWith != null) return error(409, "session $id is finished")
        s.sweep[name] = body
        return Reply(201, """{"file":"$name","size":${body.size},"stored":true}""")
    }

    private fun addPhoto(s: Session, type: String, length: Int?, chunked: String?, body: ByteArray): Reply {
        if (length == null || chunked != null) return error(411, "a photo upload needs a Content-Length")
        if (!type.startsWith("multipart/form-data")) return error(415, "expected multipart/form-data")
        val boundary = type.substringAfter("boundary=", "").trim('"')
        val fields = multipart(body, boundary) ?: return error(400, "malformed multipart body")
        val file = fields["file"] ?: return error(400, "missing part: file")
        val rowPart = fields["row"] ?: return error(400, "missing part: row")
        if (file.type != "image/jpeg") return error(415, "the file part must be image/jpeg")
        if (file.filename == null) return error(400, "the file part must be a file")
        val jpeg = file.bytes
        if (jpeg.size < 3 || jpeg[0] != 0xFF.toByte() || jpeg[1] != 0xD8.toByte() || jpeg[2] != 0xFF.toByte()) return error(400, "not a JPEG")
        val rowText = String(rowPart.bytes, Charsets.UTF_8)
        val row = try {
            JSONObject(rowText)
        } catch (e: Exception) {
            return error(400, "the row is not JSON")
        }
        val name = row.optString("file")
        val m = Regex("photos/(left|right)_(\\d{4,6})\\.jpg").matchEntire(name) ?: return error(400, "invalid file name in row: $name")
        if (row.optString("side") != m.groupValues[1]) return error(400, "side does not match file")
        if (row.opt("n") !is Int || row.getInt("n") != m.groupValues[2].toInt()) return error(400, "n does not match file")
        val hadRow = s.rows[name]
        if (hadRow != null) {
            if (!JSONObject(hadRow).similar(row)) return error(409, "$name is already listed with a different row")
            val had = s.jpegs[name]
            if (had == null) {
                // a row whose file was removed on the host ("missing" in the status): sending it again puts it back
                s.jpegs[name] = jpeg
                return Reply(201, """{"file":"$name","size":${jpeg.size},"stored":true}""")
            }
            return if (had.contentEquals(jpeg)) Reply(200, """{"file":"$name","size":${jpeg.size},"stored":false}""")
            else error(409, "$name is already stored with different bytes")
        }
        if (s.sealedWith != null) return error(409, "the session is finished and $name is not in it")
        s.jpegs[name] = jpeg
        s.rows[name] = rowText
        return Reply(201, """{"file":"$name","size":${jpeg.size},"stored":true}""")
    }

    private class Part(val filename: String?, val type: String?, val bytes: ByteArray)

    /** The parts of a multipart body by name, or null when it does not parse. */
    private fun multipart(body: ByteArray, boundary: String): Map<String, Part>? {
        if (boundary.isEmpty()) return null
        val mark = "--$boundary".toByteArray(Charsets.US_ASCII)
        val out = LinkedHashMap<String, Part>()
        var at = indexOf(body, mark, 0)
        while (at >= 0) {
            var start = at + mark.size
            if (start + 1 < body.size && body[start] == '-'.code.toByte() && body[start + 1] == '-'.code.toByte()) return out
            start += 2 // CRLF
            val next = indexOf(body, mark, start)
            if (next < 0) return null
            val headEnd = indexOf(body, "\r\n\r\n".toByteArray(Charsets.US_ASCII), start)
            if (headEnd < 0 || headEnd > next) return null
            val head = String(body, start, headEnd - start, Charsets.UTF_8)
            val name = Regex("name=\"([^\"]*)\"").find(head)?.groupValues?.get(1) ?: return null
            val filename = Regex("filename=\"([^\"]*)\"").find(head)?.groupValues?.get(1)
            val type = head.lines().firstOrNull { it.startsWith("Content-Type:", ignoreCase = true) }?.substringAfter(':')?.trim()
            out[name] = Part(filename, type, body.copyOfRange(headEnd + 4, next - 2))
            at = next
        }
        return null
    }

    private fun indexOf(hay: ByteArray, needle: ByteArray, from: Int): Int {
        outer@ for (i in from..hay.size - needle.size) {
            for (j in needle.indices) if (hay[i + j] != needle[j]) continue@outer
            return i
        }
        return -1
    }

    private fun finishedJson(id: String, s: Session) = JSONObject()
        .put("schema", "orbiter.host.finished.v1").put("session_id", id).put("finished_utc", "2026-11-15T10:42:07Z")
        .put("photos", s.rows.size).put("clouds", JSONObject(s.clouds.mapValues { it.value.size }))
        .put("sweep", s.sweep.size)

    private fun statusJson(id: String, s: Session): String {
        val photos = JSONArray()
        for ((file, row) in s.rows) {
            val r = JSONObject(row)
            photos.put(JSONObject().put("file", file).put("side", r.getString("side")).put("n", r.getInt("n")).put("size", s.jpegs[file]?.size))
        }
        val missing = JSONArray()
        // session_store.status: "missing" is a list of the file names
        for (file in s.rows.keys) if (file !in s.jpegs) missing.put(file)
        return JSONObject()
            .put("session_id", id).put("finished", s.sealedWith != null)
            .put("finish", if (s.sealedWith != null) finishedJson(id, s) else JSONObject.NULL)
            .put("photos", photos).put("missing", missing).put("unlisted", JSONArray())
            .put("clouds", JSONObject(s.clouds.mapValues { it.value.size }))
            .put("sweep", JSONObject(s.sweep.mapValues { it.value.size }))
            .toString()
    }
}
