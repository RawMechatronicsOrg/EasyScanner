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
import java.util.concurrent.CountDownLatch

/**
 * An Orbiter rig on the loopback interface, for tests: a small HTTP server
 * that answers the routes the app uses the way the firmware does
 * (`firmware/main/http_handlers.c`, `motion.c`, `motion_runner.c`), over a
 * model of the rig's state. No real rig is ever involved.
 *
 * It also keeps the firmware's sharp edges. A move starts a moment after its
 * `202`: the state shows the task before until the runner picks the new one
 * up, then shows it "running", and only after that are the motors switched
 * on — undoing whatever cut them earlier. A move makes its way only with the
 * motors on. And, as [violations], the things a client can send that the
 * real rig answers with `200` and then misbehaves on.
 *
 * [control] turns on what newer firmware adds: the control lease
 * (`/control/claim`, `/control/release`, the owner header) and the universal
 * `POST /stop`, as their contract describes them. [poses] adds the encoder
 * log of a laser sweep (`GET /poses`, Orbiter `docs/SWEEP.md`): every request
 * to it moves the rig's clock on by [pollAdvanceUs] and samples both axes at
 * 200 Hz on the way, the table turning at [azDegPerS] while the azimuth spins.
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
    /** Answer `409 busy` to `/move`. */
    @Volatile var busy = false
    /**
     * State reads after a `202` before the runner task starts the move: `motion_runner_submit`
     * hands out the id at once; the runner writes its snapshot, and `motion_move` switches the
     * motors on, when it gets to run. Until then the state shows the task before.
     */
    @Volatile var snapshotLag = 0
    /** Leave the fields newer firmware added out of `/state`. */
    @Volatile var oldFirmware = false
    /** The firmware with the control lease and `POST /stop`. */
    @Volatile var control = false
    /** `capabilities.stop` is advertised but the route answers 404. */
    @Volatile var stopRouteMissing = false
    /** The status a task gets from `/stop` (`MR_STATUS_CANCELLED`). */
    @Volatile var stoppedStatus = "cancelled"
    /** Handle the `/move` — accept it, or refuse it as busy or held — then never answer it. */
    @Volatile var loseMoveReply = false
    /** The firmware logs its encoders and serves them on `GET /poses` (`capabilities.poses`). */
    @Volatile var poses = false
    /** How fast the table turns while the azimuth spins, whatever the step rate. */
    @Volatile var azDegPerS = 0.0
    /** The step rate of the latest `/spin` of the azimuth. */
    @Volatile var spinStepHz = 0
    /** Rig time each `GET /poses` moves on by, microseconds. */
    @Volatile var pollAdvanceUs = 100_000L
    /** Samples the ring holds. */
    @Volatile var ringLen = 1024

    private class Sample(val seq: Long, val tUs: Long, val az: Double, val el: Double, val flags: Int)
    private val ring = ArrayDeque<Sample>()
    private val events = ArrayList<Triple<Long, String, Int>>()
    private var nextSeq = 0L
    /** `esp_timer_get_time()`. */
    private var espUs = 1_000_000L
    /** `boot` of `/poses`: random per start-up. */
    @Volatile var boot = 2_741_390_211L

    /** Seen before the model: a non-null answer replaces it; may also block or close the rig. */
    @Volatile var intercept: ((method: String, path: String, body: String) -> Response?)? = null

    // the lease
    @Volatile var leaseOwner: String? = null
    @Volatile var leaseLabel = ""
    @Volatile var leaseUntilS = 0.0
    /** The rig's clock, seconds; [pass] moves it. */
    @Volatile var nowS = 0.0
    /** `X-Orbiter-Owner` of the latest request, or null. */
    @Volatile var lastOwnerHeader: String? = null
    /** The clock `uptime_ms` runs on, milliseconds: the test's, so that it agrees with the client's. */
    @Volatile var clockMs: () -> Long = { 0L }
    private var bootedAtMs = -83_400L

    private var pollsLeft = 0
    private var lagLeft = 0
    /** `motion_move` has switched the drivers on for the task in the slot. */
    private var started = true
    /** `/stop` came while the task was still queued: the runner will not even start it. */
    private var cancelQueued = false
    private var shownId = 0L
    private var shownKind = "unknown"
    private var shownStatus = "idle"
    private var target: Pair<Double?, Double?> = null to null
    private val closed = CountDownLatch(1)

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
    override fun close() {
        server.close()
        closed.countDown()
    }

    fun count(prefix: String) = requests.count { it.startsWith(prefix) }

    /** Time passes on the rig; a lease that runs out takes the laser and the light with it. */
    @Synchronized
    fun pass(seconds: Double) {
        nowS += seconds
        expireLease()
    }

    /** Another client — the browser — takes the lease. */
    @Synchronized
    fun claimFor(owner: String, label: String, ttlS: Int) {
        leaseOwner = owner
        leaseLabel = label
        leaseUntilS = nowS + ttlS
    }

    /** Another client starts a move that never ends by itself. */
    @Synchronized
    fun startForeignMove() {
        runnerId += 1
        runnerKind = "move"
        runnerStatus = "running"
        pollsLeft = -1
        lagLeft = 0
        started = true
        cancelQueued = false
        motors = true
    }

    /** The rig restarts: its tasks count from 1 again, and everything is off. */
    @Synchronized
    fun reboot() {
        bootedAtMs = clockMs()
        runnerId = 0
        runnerKind = "unknown"
        runnerStatus = "idle"
        lagLeft = 0
        started = true
        cancelQueued = false
        motors = false
        laser = false
        light = "off"
        spinningAz = false
        spinningEl = false
        leaseOwner = null
        // the encoder log begins again: sequence 0, ESP time 0, another boot
        boot = (boot * 69_069L + 1) % 4_294_967_296L
        ring.clear()
        events.clear()
        nextSeq = 0
        espUs = 0
    }

    /** A rig event at the ESP time now; each its own microsecond. */
    private fun event(what: String, value: Int) {
        espUs += 1
        events += Triple(espUs, what, value)
    }

    private fun flags() = (if (laser) 1 else 0) or (if (spinningAz) 2 else 0) or (if (spinningEl) 4 else 0) or
        (if (motors) 8 else 0) or (if (runnerStatus == "running") 16 else 0)

    private fun posesReply(query: String): Response {
        val params = query.split('&').filter { it.isNotEmpty() }.associate { it.substringBefore('=') to it.substringAfter('=', "") }
        val after = params["after"]?.let { it.toLongOrNull() ?: return error400("after must be a number") }
        val max = (params["max"]?.let { it.toIntOrNull() ?: return error400("max must be a number") } ?: 256).coerceIn(0, 256)
        val t2 = espUs
        // time passes on the rig: a sample every 5 ms, the table turning while it spins
        repeat((pollAdvanceUs / 5000).toInt()) {
            espUs += 5000
            if (spinningAz) azDeg = ((azDeg + azDegPerS * 0.005) % 360.0 + 360.0) % 360.0
            ring.addLast(Sample(nextSeq++, espUs, azDeg, elevationDeg, flags()))
            while (ring.size > ringLen) ring.removeFirst()
        }
        val s = ring.filter { after == null || it.seq > after }.take(max)
            .joinToString(",") { "[${it.seq},${it.tUs},${f(it.az)},${f(it.el)},${(it.az * 100).toLong()},${(it.el * 100).toLong()},${it.flags}]" }
        val ev = events.takeLast(32).joinToString(",") { "[${it.first},\"${it.second}\",${it.third}]" }
        espUs += 400
        // t3_us last: the firmware stamps it just before the last piece of the reply
        return Response(
            200,
            """{"t2_us":$t2,"hz":200,"boot":$boot,"first":${ring.firstOrNull()?.seq ?: 0},"last":${ring.lastOrNull()?.seq ?: -1},"s":[$s],"ev":[$ev],"t3_us":$espUs}""",
        )
    }

    private fun expireLease() {
        if (leaseOwner != null && nowS >= leaseUntilS) {
            leaseOwner = null
            laser = false
            light = "off"
        }
    }

    private fun serve(socket: Socket) {
        try {
            val input = socket.getInputStream()
            val head = readHead(input) ?: return
            val lines = head.split("\r\n")
            val (method, path) = lines[0].split(' ')
            fun header(name: String) = lines.firstOrNull { it.startsWith("$name:", ignoreCase = true) }?.substringAfter(':')?.trim()
            val length = header("content-length")?.toInt() ?: 0
            val body = String(input.readNBytesCompat(length), Charsets.UTF_8)
            val owner = header("x-orbiter-owner")
            lastOwnerHeader = owner
            requests += "$method $path $body".trim()
            val r = intercept?.invoke(method, path, body) ?: synchronized(this) { answer(method, path, body, owner) }
            if (loseMoveReply && path == "/move") {
                closed.await()
                return
            }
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

    private fun answer(method: String, path: String, body: String, owner: String?): Response {
        expireLease()
        val route = "$method $path"
        // while a lease is held, what changes the rig's state needs its holder's header;
        // reading, stopping and switching off are anybody's
        val holder = leaseOwner
        if (control && holder != null && owner != holder && changesState(route, body)) {
            return Response(409, """{"status":"held","owner":"$holder","label":"$leaseLabel","expires_in_s":${(leaseUntilS - nowS).toInt()}}""")
        }
        if (method == "GET" && path.substringBefore('?') == "/poses") {
            return if (poses) posesReply(path.substringAfter('?', "")) else notFound()
        }
        return when (route) {
            "GET /health" -> Response(200, healthJson())
            "GET /state" -> {
                if (lagLeft > 0) {
                    // the runner task has not picked the new task up: the snapshot is the one before
                    lagLeft--
                    Response(200, stateJson(lagging = true))
                } else {
                    // The runner writes "running" into its snapshot first; motion_move switches the
                    // drivers on a moment later. So the first state that shows the task shows the
                    // motors as they were, and a cut made before this moment is undone by the start.
                    val motorsShown = motors
                    if (runnerStatus == "running") {
                        if (cancelQueued) {
                            // stopped while still queued: the runner does not even enable
                            cancelQueued = false
                            runnerStatus = stoppedStatus
                        } else {
                            if (!started) {
                                started = true
                                motors = true
                            }
                            // a move makes its way only with the drivers on
                            if (motors && pollsLeft >= 0 && --pollsLeft <= 0) {
                                runnerStatus = moveEnds
                                if (moveEnds == "done") {
                                    target.first?.let { azDeg = ((it % 360.0) + 360.0) % 360.0 }
                                    target.second?.let { elRawDeg = elZeroRawDeg + elSign * it }
                                }
                            }
                        }
                    }
                    Response(200, stateJson(motorsShown = motorsShown))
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
                        started = false
                        cancelQueued = false // a stop request belongs to the task it was sent for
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
            "POST /laser" -> flag(body)?.let {
                if (it != laser) event("laser", if (it) 1 else 0)
                laser = it
                Response(200, """{"status":"ok","enabled":$it}""")
            } ?: error400("enabled must be true or false")
            "POST /light" -> {
                val mode = Regex("\"mode\":\"([a-z]+)\"").find(body)?.groupValues?.get(1)
                val modes = listOf("off", "cross", "parallel", "neutral")
                if (mode in modes) {
                    if (mode != light) event("light", modes.indexOf(mode))
                    light = mode!!
                    Response(200, """{"status":"ok","mode":"$mode"}""")
                } else error400("mode must be off, cross, parallel or neutral")
            }
            "POST /spin/stop" -> {
                val axis = Regex("\"axis\":\"([a-z]+)\"").find(body)?.groupValues?.get(1)
                if (axis !in listOf("az", "el", "both")) {
                    error400("axis must be az, el or both")
                } else {
                    if (axis != "el" && spinningAz) event("spin_az", 0)
                    if (axis != "az" && spinningEl) event("spin_el", 0)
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
            "POST /spin" -> {
                val axis = text(body, "axis")
                val dir = text(body, "dir") ?: "cw"
                val hz = number(body, "step_hz")?.toInt() ?: 525
                when {
                    axis !in listOf("az", "el") -> error400("axis must be az or el")
                    // motion_spin: the move mutex is the runner's while a task runs
                    runnerStatus == "running" -> Response(409, """{"status":"busy"}""")
                    else -> {
                        if (axis == "az") {
                            if (!spinningAz) event("spin_az", 1)
                            spinningAz = true
                            spinStepHz = hz
                        } else {
                            if (!spinningEl) event("spin_el", 1)
                            spinningEl = true
                        }
                        motors = true
                        Response(200, """{"status":"ok","axis":"$axis","dir":"$dir","step_hz":$hz}""")
                    }
                }
            }
            "POST /stop" -> if (!control || stopRouteMissing) notFound() else {
                if (spinningAz) event("spin_az", 0)
                if (spinningEl) event("spin_el", 0)
                spinningAz = false
                spinningEl = false
                // motion_runner_cancel: a task in flight ends as cancelled, the drivers as they were;
                // one still queued is marked, and the runner drops it when it picks it up
                if (runnerStatus == "running") {
                    if (lagLeft > 0) cancelQueued = true else runnerStatus = stoppedStatus
                }
                Response(200, """{"status":"ok"}""")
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
            "POST /control/claim" -> if (!control) notFound() else {
                val who = text(body, "owner")
                val ttl = number(body, "ttl_s")?.toInt()
                val force = body.contains("\"force\":true")
                when {
                    who.isNullOrEmpty() -> error400("owner required")
                    ttl == null || ttl !in 5..120 -> error400("ttl_s must be 5..120")
                    holder != null && holder != who && !force ->
                        Response(409, """{"status":"held","owner":"$holder","label":"$leaseLabel","expires_in_s":${(leaseUntilS - nowS).toInt()}}""")
                    else -> {
                        leaseOwner = who
                        leaseLabel = text(body, "label").orEmpty()
                        leaseUntilS = nowS + ttl
                        Response(200, """{"status":"ok","owner":"$who","label":"$leaseLabel","expires_in_s":$ttl}""")
                    }
                }
            }
            "POST /control/release" -> if (!control) notFound() else if (holder != null && holder != text(body, "owner")) {
                // handler_control_release: 200 when the caller held it or nobody did, 409 when someone else does
                Response(409, """{"status":"held","owner":"$holder","label":"$leaseLabel","expires_in_s":${(leaseUntilS - nowS).toInt()}}""")
            } else {
                leaseOwner = null
                Response(200, """{"status":"ok"}""")
            }
            else -> notFound()
        }
    }

    private fun changesState(route: String, body: String) = when (route) {
        "POST /move", "POST /calibrate", "POST /spin" -> true
        "POST /motors", "POST /laser" -> flag(body) == true
        "POST /light" -> !body.contains("\"mode\":\"off\"")
        else -> false
    }

    private fun healthJson(): String {
        val head = """{"status":"ok","device":"Orbiter","chip":"ESP32-D0WD-V3","revision":301,"cores":2,"mac":"d4:e9:f4:88:f3:e8","free_heap_bytes":214320,"uptime_ms":${clockMs() - bootedAtMs},"idf_version":"v6.0.1""""
        val caps = """"lights":{"modes":["off","cross","parallel","neutral"]},"laser":true,"ota":true,"wifi_config":true,"elevation":{"min_deg":-25,"max_deg":90}""" +
            if (poses) ""","poses":{"hz":200,"len":$ringLen}""" else ""
        return when {
            oldFirmware -> "$head}"
            control -> """$head,"firmware_version":"0.4.0","api_version":1,"board":"wired","wifi_mode":"station","capabilities":{$caps,"control_lease":true,"stop":true}}"""
            else -> """$head,"api_version":1,"board":"wired","wifi_mode":"station","capabilities":{$caps}}"""
        }
    }

    private fun stateJson(lagging: Boolean = false, motorsShown: Boolean = motors): String {
        val id = if (lagging) shownId else runnerId
        val kind = if (lagging) shownKind else runnerKind
        val status = if (lagging) shownStatus else runnerStatus
        val state = if (status == "running") "moving" else if (spinningAz || spinningEl) "spinning" else "idle"
        val head = """{"state":"$state","motors_enabled":$motorsShown,"light":"$light","laser":$laser,"spinning_az":$spinningAz,"spinning_el":$spinningEl,""" +
            """"azimuth":{"angle_deg":${f(azDeg)}},"elevation":{"angle_deg":${f(elevationDeg)}},"""
        if (oldFirmware) return head + """"calibration":{"az_zero_raw_deg":13.623,"el_zero_raw_deg":${f(elZeroRawDeg)}}}"""
        val holder = leaseOwner
        val lease = when {
            !control -> ""
            holder == null -> ""","control":{"owner":null}"""
            else -> ""","control":{"owner":"$holder","label":"$leaseLabel","expires_in_s":${(leaseUntilS - nowS).toInt()}}"""
        }
        return head + """"calibration":{"az_zero_raw_deg":13.623,"el_zero_raw_deg":${f(elZeroRawDeg)},"el_sign":$elSign},""" +
            """"runner":{"id":$id,"kind":"$kind","status":"$status","result":{}},""" +
            """"motor_cal":{"active":false,"az":{"valid":false,"steps_per_deg":0.0000,"max_speed_dps":0.00,"dir_sign":1},"el":{"valid":false,"steps_per_deg":0.0000,"max_speed_dps":0.00,"dir_sign":1}}""" +
            lease + "}"
    }

    private fun error400(message: String) = Response(400, """{"status":"error","message":"$message"}""")

    /** What the ESP-IDF server answers for a route it does not have. */
    private fun notFound() = Response(404, "This URI does not exist")

    /** The firmware's `json_float`: the text after `"key":`. */
    private fun number(body: String, key: String): Double? =
        Regex("\"$key\":\\s*(-?[0-9.]+)").find(body)?.groupValues?.get(1)?.toDoubleOrNull()

    /** The firmware's `json_str`: up to the next quote. */
    private fun text(body: String, key: String): String? = Regex("\"$key\":\\s*\"([^\"]*)\"").find(body)?.groupValues?.get(1)

    private fun flag(body: String): Boolean? = when {
        body.contains("\"enabled\":true") -> true
        body.contains("\"enabled\":false") -> false
        else -> null
    }

    private fun f(v: Double) = String.format(Locale.ROOT, "%.3f", v)
}
