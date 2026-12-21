package com.rawmechatronics.easyscanner

import com.rawmechatronics.easyscanner.HostException.Kind
import org.json.JSONArray
import org.json.JSONException
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.io.OutputStream
import java.net.HttpURLConnection
import java.net.SocketTimeoutException
import java.net.URL
import java.net.URLConnection
import java.util.Locale

/*
 * The host API as the phone calls it (Orbiter `docs/HOST_API.md`): a host —
 * the Orbiter server, later a service in front of a GPU farm — takes in the
 * sessions the phone recorded, photograph by photograph. Every call can be
 * repeated without harm and the host can always say what it holds. Nothing
 * here touches Android, so it runs in JVM tests.
 */

/** Why a call to the host did not store what it carried. What to do next follows from [kind]. */
class HostException(val kind: Kind, message: String, val httpCode: Int = 0, cause: Throwable? = null) : Exception(message, cause) {
    enum class Kind {
        /**
         * No answer, a broken connection, a fault on the host (`5xx`), `408`,
         * `429`, or an answer that is not the API's at all (the sign-in page
         * of a network): the same request later may work.
         */
        RETRY,
        /** `401`, `403`: the token is missing, wrong or not allowed. Nothing will work until the setting changes. */
        UNAUTHORIZED,
        /** `404`: the host has no session with this id. */
        NO_SESSION,
        /** `409`: the host holds something else under this name, or the session is sealed. Not to be retried unchanged. */
        CONFLICT,
        /** `400`, `411`, `413`, `415` and the like: the request itself is wrong. */
        REJECTED,
    }

    /** Sending the same thing again later is worth it. */
    val transient get() = kind == Kind.RETRY
}

/** A file of the session on the phone could not be read: nothing to do with the host or the network. */
class SessionFileException(message: String, cause: Throwable? = null) : IOException(message, cause)

/** `GET /host/sessions/{id}`: what the host holds of one session. */
data class HostStatus(
    val finished: Boolean,
    /** The photographs that have arrived completely (`file` of their rows); none of them is sent again. */
    val photos: Set<String>,
    /** Rows whose JPEG the host lost: to be sent again. */
    val missing: Set<String>,
    /** The clouds present, by name, with their size in bytes. */
    val clouds: Map<String, Long>,
    /** `photos` of `finished.json`: how many photographs the session was sealed with. */
    val sealedPhotos: Int?,
    /** The files of the session's `sweep/` the host holds, by name, with their size in bytes. */
    val sweep: Map<String, Long> = emptyMap(),
) {
    companion object {
        fun parse(json: String): HostStatus = try {
            val o = JSONObject(json)
            // `photos` lists objects with a `file`; `missing` lists the file names themselves
            fun files(key: String): Set<String> {
                val a = o.optJSONArray(key) ?: JSONArray()
                return (0 until a.length()).mapTo(LinkedHashSet()) { i ->
                    a.optJSONObject(i)?.getString("file") ?: a.getString(i)
                }
            }
            val clouds = o.optJSONObject("clouds") ?: JSONObject()
            // a host from before sweeps says nothing of them: it holds none
            val sweep = o.optJSONObject("sweep") ?: JSONObject()
            val missing = files("missing")
            HostStatus(
                finished = o.getBoolean("finished"),
                photos = files("photos") - missing,
                missing = missing,
                clouds = clouds.keys().asSequence().associateWith { clouds.getLong(it) },
                sealedPhotos = o.optJSONObject("finish")?.takeIf { it.has("photos") }?.getInt("photos"),
                sweep = sweep.keys().asSequence().associateWith { sweep.getLong(it) },
            )
        } catch (e: JSONException) {
            // a `200` that is not the API's: something else answers at this address for now — the
            // sign-in page of a network, a proxy. Nothing of the session is wrong; it waits.
            throw HostException(Kind.RETRY, "what answers at the host's address is not the host API (${e.message})", cause = e)
        }
    }
}

/**
 * Where a host may be. Plain `http://` only on the local network — a private,
 * link-local or loopback IPv4 address or a `*.local` name ([RigAddress.isLocal]);
 * the Orbiter server speaks nothing else, and its token would otherwise cross
 * the internet readable. `https://` anywhere.
 */
object HostAddress {
    /** The Orbiter server's port, taken when a plain-HTTP address names none. */
    const val DEFAULT_PORT = 8000

    /** The base URL (no trailing slash) for [text] as typed or scanned, or null when it is not an address a host may have. */
    fun baseUrl(text: String): String? {
        val s = text.trim().trimEnd('/')
        if (s.isEmpty() || s.any { it.isWhitespace() || it == '@' || it == '?' || it == '#' }) return null
        val secure = s.startsWith("https://", ignoreCase = true)
        val rest = when {
            secure -> s.substring(8)
            s.startsWith("http://", ignoreCase = true) -> s.substring(7)
            "://" in s -> return null
            else -> s
        }
        val authority = rest.substringBefore('/')
        val path = rest.substring(authority.length)
        val host = authority.substringBefore(':').lowercase(Locale.ROOT)
        val port = if (':' in authority) (authority.substringAfter(':').toIntOrNull()?.takeIf { it in 1..65535 } ?: return null) else null
        val label = Regex("[a-z0-9]([a-z0-9-]*[a-z0-9])?")
        if (host.isEmpty() || !host.split('.').all { label.matches(it) }) return null
        if (path.any { !(it.isLetterOrDigit() || it in "/-_.~") }) return null
        return if (secure) {
            "https://$host" + (if (port == null || port == 443) "" else ":$port") + path
        } else {
            if (!RigAddress.isLocal(host)) return null
            "http://$host:${port ?: DEFAULT_PORT}$path"
        }
    }

    /**
     * What a QR code for a host holds: its address, alone or with a token as
     * `{"host": "...", "token": "..."}`. Returns the base URL and the token
     * (empty when there is none), or null when the code is something else.
     */
    fun fromQr(text: String): Pair<String, String>? {
        val t = text.trim()
        if (t.startsWith("{")) {
            return try {
                val o = JSONObject(t)
                baseUrl(o.getString("host"))?.let { it to o.optString("token", "") }
            } catch (_: JSONException) {
                null
            }
        }
        return baseUrl(t)?.let { it to "" }
    }
}

/**
 * One host over its HTTP API. Every call blocks; none changes anything on the
 * phone. A `2xx` means the host holds what was sent — it answers only after
 * writing and flushing it.
 *
 * `HttpURLConnection` again, for the same reason as in [RigClient]: a few
 * requests to one host. A photograph and a cloud are streamed from their file
 * with a declared length, which the host requires and which also keeps them
 * out of memory.
 */
class HostClient(
    val baseUrl: String,
    private val token: String = "",
    private val open: (URL) -> URLConnection = { it.openConnection() },
    private val connectTimeoutMs: Int = 5000,
    private val readTimeoutMs: Int = 30000,
) {
    /**
     * Whether anything answers at the host's address right now. Any HTTP
     * answer counts, also a refusal: the question is whether the way there is
     * open, after a connection broke.
     */
    fun answers(): Boolean = try {
        request("GET", "/host/sessions/-")
        true
    } catch (e: HostException) {
        e.httpCode != 0
    }

    /** What the host holds of [sessionId]; [Kind.NO_SESSION] when it was never created there. */
    fun status(sessionId: String): HostStatus = HostStatus.parse(request("GET", "/host/sessions/$sessionId").body)

    /** Creates the session from the bytes of its `session.json`. An existing session with the same content is no error. */
    fun create(sessionJson: ByteArray) {
        request("POST", "/host/sessions", "application/json", sessionJson.size.toLong()) { it.write(sessionJson) }
    }

    /** Sends one photograph with the row the phone wrote for it. Sending one the host has is no error. */
    fun addPhoto(sessionId: String, jpeg: File, row: String) {
        if (!jpeg.isFile) throw SessionFileException("${jpeg.name} is not there")
        val boundary = "easyscanner-" + java.lang.Long.toHexString(System.nanoTime()) + java.lang.Long.toHexString(jpeg.length())
        val head = (
            "--$boundary\r\nContent-Disposition: form-data; name=\"row\"\r\nContent-Type: application/json\r\n\r\n$row\r\n" +
                "--$boundary\r\nContent-Disposition: form-data; name=\"file\"; filename=\"${jpeg.name}\"\r\nContent-Type: image/jpeg\r\n\r\n"
            ).toByteArray(Charsets.UTF_8)
        val tail = "\r\n--$boundary--\r\n".toByteArray(Charsets.UTF_8)
        val size = jpeg.length()
        request("POST", "/host/sessions/$sessionId/photos", "multipart/form-data; boundary=$boundary", head.size + size + tail.size) { out ->
            out.write(head)
            copyExactly(jpeg, size, out)
            out.write(tail)
        }
    }

    /** Puts a cloud snapshot (`laser.ply` or `scan.ply`); it replaces the one before. */
    fun putCloud(sessionId: String, name: String, ply: File) {
        if (!ply.isFile) throw SessionFileException("$name is not there")
        val size = ply.length()
        request("PUT", "/host/sessions/$sessionId/clouds/$name", "application/octet-stream", size) { copyExactly(ply, size, it) }
    }

    /**
     * Puts one finished file of the session's `sweep/` (a video chunk, its
     * frames, a rig log segment, `run.json`). Like a photograph: sending one
     * the host holds with the same bytes is no error, other bytes under the
     * name are a [Kind.CONFLICT], and so is anything new for a sealed session.
     */
    fun putSweep(sessionId: String, name: String, file: File) {
        if (!file.isFile) throw SessionFileException("sweep/$name is not there")
        val size = file.length()
        request("PUT", "/host/sessions/$sessionId/sweep/$name", "application/octet-stream", size) { copyExactly(file, size, it) }
    }

    /**
     * Seals the session, stating how many photographs — and, for a session
     * with a `sweep/`, how many sweep files ([sweep]) — the phone holds: the
     * host's `200` to those numbers is the confirmation that all of them are
     * there. Returns `finished_utc`.
     */
    fun finish(sessionId: String, photos: Int, sweep: Int? = null): String {
        // a session without a sweep is sealed exactly as before
        val body = (if (sweep == null) "{\"photos\":$photos}" else "{\"photos\":$photos,\"sweep\":$sweep}").toByteArray(Charsets.UTF_8)
        val reply = request("POST", "/host/sessions/$sessionId/finish", "application/json", body.size.toLong()) { it.write(body) }
        return try {
            JSONObject(reply.body).optString("finished_utc", "")
        } catch (_: JSONException) {
            ""
        }
    }

    /** [size] bytes of [file], no more and no fewer: the length is already declared. */
    private fun copyExactly(file: File, size: Long, out: OutputStream) {
        var left = size
        val input = try {
            file.inputStream()
        } catch (e: IOException) {
            throw SessionFileException("${file.name} cannot be read (${e.message})", e)
        }
        input.use {
            val buf = ByteArray(64 * 1024)
            while (left > 0) {
                val n = try {
                    input.read(buf, 0, minOf(buf.size.toLong(), left).toInt())
                } catch (e: IOException) {
                    throw SessionFileException("${file.name} cannot be read (${e.message})", e)
                }
                if (n < 0) throw SessionFileException("${file.name} became shorter while it was sent")
                out.write(buf, 0, n)
                left -= n
            }
        }
    }

    private class Reply(val code: Int, val body: String)

    private fun request(
        method: String, path: String, contentType: String? = null, length: Long = 0, write: ((OutputStream) -> Unit)? = null,
    ): Reply {
        // a header carries printable ASCII; anything else would be refused by the platform with an exception of its own
        if (token.any { it.code !in 0x21..0x7E }) {
            throw HostException(Kind.UNAUTHORIZED, "the token holds characters that cannot be sent (only printable ASCII, no spaces)")
        }
        var conn: HttpURLConnection? = null
        val reply = try {
            conn = open(URL(baseUrl + path)) as HttpURLConnection
            conn.requestMethod = method
            conn.connectTimeout = connectTimeoutMs
            conn.readTimeout = readTimeoutMs
            conn.useCaches = false
            conn.setRequestProperty("Connection", "close")
            conn.setRequestProperty("Accept", "application/json")
            if (token.isNotEmpty()) conn.setRequestProperty("Authorization", "Bearer $token")
            if (write != null) {
                conn.doOutput = true
                conn.setRequestProperty("Content-Type", contentType)
                // a declared length: the host refuses a chunked photograph, and nothing is buffered or re-sent
                conn.setFixedLengthStreamingMode(length)
                conn.outputStream.use(write)
            }
            val code = conn.responseCode
            val stream = if (code >= 400) conn.errorStream else conn.inputStream
            Reply(code, stream?.use { it.readBytes().toString(Charsets.UTF_8) } ?: "")
        } catch (e: SessionFileException) {
            // the phone's own file, not the host
            throw e
        } catch (e: SocketTimeoutException) {
            throw HostException(Kind.RETRY, "the host at $baseUrl did not answer in time", cause = e)
        } catch (e: IOException) {
            // also a host that closes the connection on a body it refuses (413) before reading it all
            throw HostException(Kind.RETRY, "cannot reach the host at $baseUrl (${e.message ?: e.javaClass.simpleName})", cause = e)
        } finally {
            conn?.disconnect()
        }
        if (reply.code in 200..299) return reply
        val detail = try {
            JSONObject(reply.body).optString("detail", "")
        } catch (_: JSONException) {
            ""
        }.ifEmpty { "HTTP ${reply.code}" }
        throw when (reply.code) {
            401, 403 -> HostException(Kind.UNAUTHORIZED, "the host refused the token ($detail)", reply.code)
            408, 429 -> HostException(Kind.RETRY, "the host is busy: $detail", reply.code)
            404 -> HostException(Kind.NO_SESSION, "the host has no such session ($detail)", 404)
            409 -> HostException(Kind.CONFLICT, "the host holds something else: $detail", 409)
            in 500..599 -> HostException(Kind.RETRY, "the host failed: $detail", reply.code)
            else -> HostException(Kind.REJECTED, "the host refused the upload: $detail", reply.code)
        }
    }
}
