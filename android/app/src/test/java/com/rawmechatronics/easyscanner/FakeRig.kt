package com.rawmechatronics.easyscanner

import java.io.ByteArrayOutputStream
import java.io.Closeable
import java.io.InputStream
import java.net.InetAddress
import java.net.ServerSocket
import java.net.Socket
import java.net.SocketException
import java.util.Locale
import java.util.concurrent.CopyOnWriteArrayList

/**
 * An Orbiter rig on the loopback interface, for tests: a small HTTP server
 * that answers the routes the app uses the way the firmware does
 * (`firmware/main/http_handlers.c`, `motion.c`), over a model of the rig's
 * state. No real rig is ever involved.
 *
 * It also keeps the firmware's sharp edges, as [violations]: things a client
 * can send that the real rig answers with `200` and then misbehaves on.
 */
class FakeRig : Closeable {
    class Response(val code: Int, val body: String)

    private val server = ServerSocket(0, 50, InetAddress.getLoopbackAddress())
    val baseUrl = "http://127.0.0.1:${server.localPort}"

    /** Every request, as `METHOD /path body`. */
    val requests = CopyOnWriteArrayList<String>()

    /** What the real firmware would have done wrong on a request it accepted. Must stay empty. */
    val violations = CopyOnWriteArrayList<String>()

    // the rig: values of the bench rig's /state on 2026-11-15
    @Volatile var azDeg = 48.655
    @Volatile var elRawDeg = 318.805
    @Volatile var elZeroRawDeg = 344.668
    @Volatile var elSign = 1
    @Volatile var motors = false
    @Volatile var light = "off"
    @Volatile var laser = false
    @Volatile var spinningAz = false
    @Volatile var spinningEl = false
    @Volatile var encoderOk = true
    @Volatile var runnerId = 0L
    @Volatile var runnerKind = "unknown"
    @Volatile var runnerStatus = "idle"

    /** State reads a move takes; a negative value never ends. */
    @Volatile var movePolls = 3
    /** How a move ends: `done`, `timeout` or `error`. */
    @Volatile var moveEnds = "done"
    /** Answer `409` to `/move`. */
    @Volatile var busy = false
    /**
     * State reads after a `202` that still show the task before: `motion_runner_submit` hands
     * out the id at once, the runner task writes its snapshot when it gets to run.
     */
    @Volatile var snapshotLag = 0
    /** Leave the fields newer firmware added out of `/state`. */
    @Volatile var oldFirmware = false
    /** Seen before the model: a non-null answer replaces it; may also block or close the rig. */
    @Volatile var intercept: ((method: String, path: String, body: String) -> Response?)? = null

    private var pollsLeft = 0
    private var lagLeft = 0
    private var shownId = 0L
    private var shownKind = "unknown"
    private var shownStatus = "idle"
    private var target: Pair<Double?, Double?> = null to null

    /** `el_user_from_raw` of the firmware. */
    val elevationDeg: Double
        get() {
            val r = ((elSign * (elRawDeg - elZeroRawDeg) + 540.0) % 360.0 + 360.0) % 360.0
            return r - 180.0
        }

    init {
        Thread({
            while (true) {
                val socket = try {
                    server.accept()
                } catch (_: SocketException) {
                    break
                }
                Thread({ socket.use { serve(it) } }, "fake-rig-request").apply { isDaemon = true }.start()
            }
        }, "fake-rig").apply { isDaemon = true }.start()
    }

    /** The rig drops off the network. */
    override fun close() = server.close()

    fun count(prefix: String) = requests.count { it.startsWith(prefix) }

    private fun serve(socket: Socket) {
        try {
            val input = socket.getInputStream()
            val head = readHead(input) ?: return
            val lines = head.split("\r\n")
            val (method, path) = lines[0].split(' ')
            val length = lines.firstOrNull { it.startsWith("content-length:", ignoreCase = true) }
                ?.substringAfter(':')?.trim()?.toInt() ?: 0
            val body = String(input.readNBytesCompat(length), Charsets.UTF_8)
            requests += "$method $path $body".trim()
            val r = intercept?.invoke(method, path, body) ?: synchronized(this) { answer(method, path, body) }
            val bytes = r.body.toByteArray(Charsets.UTF_8)
            val out = socket.getOutputStream()
            out.write(
                ("HTTP/1.1 ${r.code} X\r\nContent-Type: application/json\r\n" +
                    "Content-Length: ${bytes.size}\r\nConnection: close\r\n\r\n").toByteArray(Charsets.US_ASCII)
            )
            out.write(bytes)
            out.flush()
        } catch (_: java.io.IOException) {
            // the client hung up, or the rig was closed under the request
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

    private fun InputStream.readNBytesCompat(n: Int): ByteArray {
        val out = ByteArray(n)
        var got = 0
        while (got < n) {
            val k = read(out, got, n - got)
            if (k < 0) break
            got += k
        }
        return out
    }

    private fun answer(method: String, path: String, body: String): Response = when ("$method $path") {
        "GET /health" -> Response(
            200,
            if (oldFirmware) """{"status":"ok","device":"Orbiter","chip":"ESP32-D0WD-V3","revision":301,"cores":2,"mac":"d4:e9:f4:88:f3:e8","free_heap_bytes":214320,"uptime_ms":83400,"idf_version":"v6.0.1"}"""
            else """{"status":"ok","device":"Orbiter","chip":"ESP32-D0WD-V3","revision":301,"cores":2,"mac":"d4:e9:f4:88:f3:e8","free_heap_bytes":214320,"uptime_ms":83400,"idf_version":"v6.0.1","api_version":1,"board":"wired","wifi_mode":"station","capabilities":{"lights":{"modes":["off","cross","parallel","neutral"]},"laser":true,"ota":true,"wifi_config":true,"elevation":{"min_deg":-25,"max_deg":90}}}"""
        )
        "GET /state" -> {
            if (lagLeft > 0) {
                lagLeft--
                Response(200, stateJson(lagging = true))
            } else if (runnerStatus == "running" && pollsLeft >= 0 && --pollsLeft <= 0) {
                runnerStatus = moveEnds
                if (moveEnds == "done") {
                    target.first?.let { azDeg = ((it % 360.0) + 360.0) % 360.0 }
                    target.second?.let { elRawDeg = elZeroRawDeg + elSign * it }
                }
                Response(200, stateJson())
            } else {
                Response(200, stateJson())
            }
        }
        "GET /test/encoder" -> Response(
            200,
            """{"azimuth":{"ok":true,"raw":553,"angle_deg":48.604,"lines":{"sda":1,"scl":1,"external_pullups":1}},""" +
                (if (encoderOk) """"elevation":{"ok":true,"raw":3627,"angle_deg":${f(elRawDeg)},"magnet_missing":0,"magnet_weak":0,"magnet_strong":0,"agc":128,"magnitude":2000,"lines":{"sda":1,"scl":1,"external_pullups":1}}}"""
                else """"elevation":{"ok":false,"lines":{"sda":1,"scl":1,"external_pullups":1}}}""")
        )
        "POST /move" -> {
            val el = number(body, "elevation_deg")
            val az = number(body, "azimuth_deg")
            when {
                az == null && el == null -> error400("provide azimuth_deg or elevation_deg")
                el != null && !(el >= -25.0 && el <= 90.0) -> error400("elevation_deg out of range -25..+90")
                busy || runnerStatus == "running" -> Response(409, """{"status":"busy"}""")
                else -> {
                    shownId = runnerId
                    shownKind = runnerKind
                    shownStatus = runnerStatus
                    lagLeft = snapshotLag
                    runnerId += 1
                    runnerKind = "move"
                    runnerStatus = "running"
                    pollsLeft = movePolls
                    target = az to el
                    motors = true
                    Response(202, """{"status":"accepted","task_id":$runnerId,"kind":"move"}""")
                }
            }
        }
        "POST /motors" -> flag(body)?.let {
            // motion_set_motors only drives the ENABLE pin; motion_move keeps stepping until it
            // settles or times out, so drivers switched back on carry a halted move on
            if (it && !motors && runnerStatus == "running") violations += "motors enabled while a halted task still runs: the arm drives on to its old target"
            motors = it
            Response(200, """{"status":"ok","enabled":$it}""")
        } ?: error400("enabled required")
        "POST /laser" -> flag(body)?.let { laser = it; Response(200, """{"status":"ok","enabled":$it}""") }
            ?: error400("enabled must be true or false")
        "POST /light" -> {
            val mode = Regex("\"mode\":\"([a-z]+)\"").find(body)?.groupValues?.get(1)
            if (mode in listOf("off", "cross", "parallel", "neutral")) {
                light = mode!!
                Response(200, """{"status":"ok","mode":"$mode"}""")
            } else error400("mode must be off, cross, parallel or neutral")
        }
        "POST /spin/stop" -> {
            val axis = Regex("\"axis\":\"([a-z]+)\"").find(body)?.groupValues?.get(1)
            if (axis !in listOf("az", "el", "both")) {
                error400("axis must be az, el or both")
            } else {
                if (axis != "el") spinningAz = false
                if (axis != "az") spinningEl = false
                // motion_spin_stop: with no axis spinning (any more) it gives s_move_mutex, whoever
                // holds it. During a /move that is the runner task: a FreeRTOS assert, a reboot.
                if (!spinningAz && !spinningEl && runnerStatus == "running") {
                    violations += "/spin/stop while a task runs: the firmware gives a mutex the runner task holds"
                }
                Response(200, """{"status":"ok"}""")
            }
        }
        "POST /calibrate" -> {
            val raw = number(body, "el_raw_deg")
            if (!body.contains("\"axis\":\"el\"") || !body.contains("\"mode\":\"explicit\"") || raw == null) {
                error400("el_raw_deg required for explicit mode")
            } else {
                elZeroRawDeg = raw
                Response(200, """{"status":"ok","axis":"el","mode":"explicit","az_zero_raw_deg":13.623,"el_zero_raw_deg":${f(elZeroRawDeg)}}""")
            }
        }
        else -> Response(404, "Nothing matches the given URI")
    }

    private fun stateJson(lagging: Boolean = false): String {
        val id = if (lagging) shownId else runnerId
        val kind = if (lagging) shownKind else runnerKind
        val status = if (lagging) shownStatus else runnerStatus
        val state = if (status == "running") "moving" else if (spinningAz || spinningEl) "spinning" else "idle"
        val head = """{"state":"$state","motors_enabled":$motors,"light":"$light","laser":$laser,"spinning_az":$spinningAz,"spinning_el":$spinningEl,""" +
            """"azimuth":{"angle_deg":${f(azDeg)}},"elevation":{"angle_deg":${f(elevationDeg)}},"""
        return if (oldFirmware) {
            head + """"calibration":{"az_zero_raw_deg":13.623,"el_zero_raw_deg":${f(elZeroRawDeg)}}}"""
        } else {
            head + """"calibration":{"az_zero_raw_deg":13.623,"el_zero_raw_deg":${f(elZeroRawDeg)},"el_sign":$elSign},""" +
                """"runner":{"id":$id,"kind":"$kind","status":"$status","result":{}},""" +
                """"motor_cal":{"active":false,"az":{"valid":false,"steps_per_deg":0.0000,"max_speed_dps":0.00,"dir_sign":1},"el":{"valid":false,"steps_per_deg":0.0000,"max_speed_dps":0.00,"dir_sign":1}}}"""
        }
    }

    private fun error400(message: String) = Response(400, """{"status":"error","message":"$message"}""")

    /** The firmware's `json_float`: the text after `"key":`. */
    private fun number(body: String, key: String): Double? =
        Regex("\"$key\":\\s*(-?[0-9.]+)").find(body)?.groupValues?.get(1)?.toDoubleOrNull()

    private fun flag(body: String): Boolean? = when {
        body.contains("\"enabled\":true") -> true
        body.contains("\"enabled\":false") -> false
        else -> null
    }

    private fun f(v: Double) = String.format(Locale.ROOT, "%.3f", v)
}
