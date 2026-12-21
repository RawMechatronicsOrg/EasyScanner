package com.rawmechatronics.easyscanner

import org.json.JSONException
import org.json.JSONObject
import java.util.Locale

/*
 * The Orbiter rig's HTTP API as this app uses it (Orbiter `docs/API.md`,
 * `firmware/main/http_handlers.c`): the replies it reads and the bodies it
 * sends. Nothing here touches Android or the network, so it runs in JVM tests.
 */

/** Why a request to the rig did not do what was asked. */
class RigException(
    val kind: Kind,
    message: String,
    val httpCode: Int = 0,
    cause: Throwable? = null,
    /** With [Kind.HELD]: who holds the rig's control lease. */
    val holder: RigControl? = null,
    /** The request reached the rig, or may have: what it asked for may have happened although no answer came. */
    val sent: Boolean = false,
) : Exception(message, cause) {
    enum class Kind {
        /** No connection: wrong address, rig off, another network. */
        UNREACHABLE,
        /** Connected, but no answer in time. */
        TIMEOUT,
        /** The rig answered with an error status (409 busy, 400 bad request, …). */
        REFUSED,
        /** Refused because another client holds the rig's control lease ([holder]). */
        HELD,
        /** An answer this app cannot read, or one that is not from an Orbiter rig. */
        BAD_REPLY,
    }
}

/** The elevation travel `POST /move` enforces. */
data class ElevationLimits(val minDeg: Double, val maxDeg: Double) {
    /** Written as "inside" so NaN is outside. */
    fun contains(deg: Double) = deg >= minDeg && deg <= maxDeg
    fun clamp(deg: Double) = deg.coerceIn(minDeg, maxDeg)

    /**
     * Where a jog of [stepDeg] (signed) from [currentDeg] goes: the step, cut
     * short at the end of the travel, or null when there is nowhere to go
     * that way. A jog never moves against its direction and never further
     * than its step, so a reading outside the travel (an arm whose zero is
     * not set reads anything) is only ever stepped towards the travel, not
     * thrown to its far end.
     */
    fun jog(currentDeg: Double, stepDeg: Double): Double? {
        val target = clamp(currentDeg + stepDeg)
        val way = (target - currentDeg) * Math.signum(stepDeg)
        return if (way >= JOG_MIN_DEG && way <= Math.abs(stepDeg) + 1e-9) target else null
    }

    companion object {
        /** `CONFIG_ORBITER_EL_MIN_DEG` / `_MAX_DEG` of the v2 mechanics, for firmware that does not report them. */
        val DEFAULT = ElevationLimits(-25.0, 90.0)
        /** Less than this is not worth a move: the encoder resolves 0.088°. */
        const val JOG_MIN_DEG = 0.05
    }
}

/** A holder of the rig's control lease: `control` in `/state`, a `held` refusal, a granted claim. */
data class RigControl(val owner: String, val label: String, val expiresInS: Int?) {
    /** What to call it on the screen. */
    val name get() = label.ifEmpty { owner }

    companion object {
        /** From an object with `owner` (not null), `label`, `expires_in_s`; null when it names no owner. */
        internal fun of(o: JSONObject): RigControl? {
            if (!o.has("owner") || o.isNull("owner")) return null
            return RigControl(
                owner = o.getString("owner"),
                label = if (o.has("label") && !o.isNull("label")) o.getString("label") else "",
                expiresInS = if (o.has("expires_in_s") && !o.isNull("expires_in_s")) o.getInt("expires_in_s") else null,
            )
        }
    }
}

/** The flash LEDs; the rig lights one at a time. */
enum class RigLight(val wire: String) {
    OFF("off"), CROSS("cross"), PARALLEL("parallel"), NEUTRAL("neutral");

    companion object {
        fun of(wire: String?) = entries.firstOrNull { it.wire == wire }
    }
}

/** `GET /state`. Fields newer firmware added are null when the rig does not send them. */
data class RigState(
    /** `idle`, `moving`, `spinning` or `error`. */
    val state: String,
    val motorsEnabled: Boolean,
    val light: String?,
    val laser: Boolean?,
    val spinningAz: Boolean,
    val spinningEl: Boolean,
    /** User space: raw encoder minus the zero. Azimuth in [0, 360), elevation signed, + = arm up. */
    val azimuthDeg: Double,
    val elevationDeg: Double,
    val elZeroRawDeg: Double?,
    /** +1: the elevation grows with the raw reading, -1: against it. */
    val elSign: Int?,
    val runner: Runner?,
    /** A motor calibration run is turning an axis. */
    val motorCalActive: Boolean,
    /** Who holds the control lease; null when nobody does, and on firmware without a lease. */
    val control: RigControl? = null,
) {
    /** The firmware's one task slot: the latest `/move`, jog or motor calibration. */
    data class Runner(val id: Long, val kind: String, val status: String)

    /** The firmware is stepping an axis towards a target: a move, a jog, a motor calibration. Only cutting the motors halts it. */
    val taskRunning get() = state == "moving" || runner?.status == "running" || motorCalActive

    /** Something is turning an axis, or about to. */
    val moving get() = state != "idle" || spinningAz || spinningEl || taskRunning

    companion object {
        fun parse(json: String): RigState = reading("/state") {
            val o = JSONObject(json)
            val cal = o.optJSONObject("calibration")
            val sign = cal?.takeIf { it.has("el_sign") }?.getInt("el_sign")
            if (sign != null && sign != 1 && sign != -1) throw JSONException("el_sign $sign")
            RigState(
                state = o.getString("state"),
                motorsEnabled = o.getBoolean("motors_enabled"),
                light = if (o.has("light")) o.getString("light") else null,
                laser = if (o.has("laser")) o.getBoolean("laser") else null,
                spinningAz = o.optBoolean("spinning_az", false),
                spinningEl = o.optBoolean("spinning_el", false),
                azimuthDeg = o.getJSONObject("azimuth").finite("angle_deg"),
                elevationDeg = o.getJSONObject("elevation").finite("angle_deg"),
                elZeroRawDeg = cal?.takeIf { it.has("el_zero_raw_deg") }?.finite("el_zero_raw_deg"),
                elSign = sign,
                runner = o.optJSONObject("runner")?.let {
                    Runner(it.getLong("id"), it.optString("kind", "unknown"), it.getString("status"))
                },
                motorCalActive = o.optJSONObject("motor_cal")?.optBoolean("active", false) ?: false,
                control = o.optJSONObject("control")?.let { RigControl.of(it) },
            )
        }
    }
}

/** `GET /health`: who answers, and — from firmware with `api_version` — what it has. */
data class RigHealth(
    val device: String,
    val apiVersion: Int?,
    val board: String?,
    val wifiMode: String?,
    val elevation: ElevationLimits?,
    /** `capabilities.control_lease`: the rig has `/control/claim` and `/control/release`. */
    val controlLease: Boolean = false,
    /** `capabilities.stop`: the rig has the universal `POST /stop`. */
    val stop: Boolean = false,
    /** The firmware's version, where it reports one. */
    val firmware: String? = null,
    /** The board's MAC address: which rig this is, whatever address it answers at. */
    val mac: String? = null,
    /** Milliseconds since the rig started: it goes back when the rig restarts, and its task numbers with it. */
    val uptimeMs: Long? = null,
    /** `capabilities.poses`: the rig logs its encoders and serves them on `GET /poses` (a laser sweep needs it). */
    val poses: Boolean = false,
    /** The sampler's rate, from `capabilities.poses.hz`. */
    val posesHz: Int? = null,
) {
    companion object {
        fun parse(json: String): RigHealth = reading("/health") {
            val o = JSONObject(json)
            val caps = o.optJSONObject("capabilities")
            val el = caps?.optJSONObject("elevation")
            // a capability is there when its key is, as true or as an object of details
            fun has(key: String) = caps != null && caps.has(key) && !caps.isNull(key) && caps.opt(key) != false
            RigHealth(
                device = o.getString("device"),
                apiVersion = if (o.has("api_version")) o.getInt("api_version") else null,
                board = if (o.has("board")) o.getString("board") else null,
                wifiMode = if (o.has("wifi_mode")) o.getString("wifi_mode") else null,
                elevation = el?.let {
                    val lim = ElevationLimits(it.finite("min_deg"), it.finite("max_deg"))
                    if (lim.minDeg >= lim.maxDeg) throw JSONException("elevation limits $lim")
                    lim
                },
                controlLease = has("control_lease"),
                stop = has("stop"),
                firmware = listOf("firmware_version", "fw_version", "version")
                    .firstOrNull { o.has(it) && !o.isNull(it) }?.let { o.get(it).toString() },
                mac = if (o.has("mac") && !o.isNull("mac")) o.getString("mac") else null,
                uptimeMs = if (o.has("uptime_ms") && !o.isNull("uptime_ms")) o.getLong("uptime_ms") else null,
                poses = has("poses"),
                posesHz = caps?.optJSONObject("poses")?.takeIf { it.has("hz") }?.getInt("hz"),
            )
        }
    }
}

/** The elevation part of `GET /test/encoder`. */
data class RigEncoder(
    /** False when the sensor did not answer: `/state` then repeats the last good angle. */
    val elevationOk: Boolean,
    /** The sensor's own reading, before the motor-calibration correction the firmware applies. */
    val elevationRawDeg: Double?,
) {
    companion object {
        fun parse(json: String): RigEncoder = reading("/test/encoder") {
            val el = JSONObject(json).getJSONObject("elevation")
            RigEncoder(el.getBoolean("ok"), if (el.has("angle_deg")) el.finite("angle_deg") else null)
        }
    }
}

/**
 * `GET /poses` (Orbiter `docs/SWEEP.md`): the machine samples and rig events
 * after a sequence number, and the clock exchange the request was. [t1Ns] and
 * [t4Ns] are the phone's — on the clock of the camera's timestamps, taken just
 * before the request went out and just after the whole reply had arrived;
 * [t2Us] and [t3Us] are the rig's, microseconds since it booted.
 */
data class RigPoses(
    val t1Ns: Long,
    val t2Us: Long,
    val t3Us: Long,
    val t4Ns: Long,
    /** The sampler's rate; null when the rig does not say. */
    val hz: Int?,
    /**
     * The oldest and the newest sequence number the rig holds now. An empty
     * ring answers `first` 0 and `last` -1: [last] is null then, which is
     * neither a restart nor a gap.
     */
    val first: Long?,
    val last: Long?,
    /** Oldest first. */
    val samples: List<Sample>,
    /** The last events the rig holds, oldest first: the caller drops the ones it has. */
    val events: List<Event>,
    /** Random per start-up of the rig: another value is another clock. Null from firmware without it. */
    val boot: Long? = null,
) {
    /** `[seq, t_us, az_deg, el_deg, az_steps, el_steps, flags]`. */
    data class Sample(val seq: Long, val tUs: Long, val azDeg: Double, val elDeg: Double, val azSteps: Long, val elSteps: Long, val flags: Int)

    /** `[t_us, what, value]`: `laser`, `light`, `spin_az`, `spin_el`. */
    data class Event(val tUs: Long, val what: String, val value: Int)

    /** The round trip on the wire: what the phone waited, less what the rig took. */
    val delayNs get() = (t4Ns - t1Ns) - (t3Us - t2Us) * 1000L

    companion object {
        fun parse(json: String, t1Ns: Long, t4Ns: Long): RigPoses = reading("/poses") {
            val o = JSONObject(json)
            fun seq(key: String) = if (o.has(key) && !o.isNull(key)) o.getLong(key).takeIf { it >= 0 } else null
            val s = o.optJSONArray("s")
            val ev = o.optJSONArray("ev")
            RigPoses(
                t1Ns = t1Ns,
                t2Us = o.getLong("t2_us"),
                t3Us = o.getLong("t3_us"),
                t4Ns = t4Ns,
                hz = if (o.has("hz") && !o.isNull("hz")) o.getInt("hz") else null,
                first = seq("first"),
                last = seq("last"),
                samples = (0 until (s?.length() ?: 0)).map { i ->
                    val a = s!!.getJSONArray(i)
                    Sample(a.getLong(0), a.getLong(1), a.finiteAt(2), a.finiteAt(3), a.getLong(4), a.getLong(5), a.getInt(6))
                },
                events = (0 until (ev?.length() ?: 0)).map { i ->
                    val a = ev!!.getJSONArray(i)
                    Event(a.getLong(0), a.getString(1), a.getInt(2))
                },
                boot = if (o.has("boot") && !o.isNull("boot")) o.getLong("boot") else null,
            )
        }
    }
}

/**
 * Request bodies. The firmware finds a value by searching for `"key":` — no
 * space before the colon — and reads numbers with `sscanf("%f")`, so the
 * bodies are written compact and the numbers in plain decimal.
 */
object RigBody {
    fun move(azimuthDeg: Double?, elevationDeg: Double?, timeoutMs: Int): String {
        val parts = ArrayList<String>(3)
        if (azimuthDeg != null) parts += "\"azimuth_deg\":${deg(azimuthDeg)}"
        if (elevationDeg != null) parts += "\"elevation_deg\":${deg(elevationDeg)}"
        parts += "\"timeout_ms\":$timeoutMs"
        return parts.joinToString(",", "{", "}")
    }

    fun enabled(on: Boolean) = "{\"enabled\":$on}"
    fun light(mode: RigLight) = "{\"mode\":\"${mode.wire}\"}"
    fun stopSpin(az: Boolean, el: Boolean): String {
        require(az || el) { "no axis spins" }
        return "{\"axis\":\"${if (az && el) "both" else if (az) "az" else "el"}\"}"
    }

    /** `POST /spin`: [axis] `az` or `el`, [dir] `cw` or `ccw`, [stepHz] the step rate (the firmware takes 1…10000). */
    fun spin(axis: String, dir: String, stepHz: Int): String {
        require(axis == "az" || axis == "el") { "axis $axis" }
        require(dir == "cw" || dir == "ccw") { "dir $dir" }
        require(stepHz in 1..10_000) { "step_hz $stepHz" }
        return "{\"axis\":\"$axis\",\"dir\":\"$dir\",\"step_hz\":$stepHz}"
    }
    /** A body for a route that takes none: the firmware's body reader refuses an empty one. */
    const val EMPTY = "{}"

    fun claim(owner: String, label: String, ttlS: Int, force: Boolean) =
        "{\"owner\":\"${safe(owner)}\",\"label\":\"${safe(label)}\",\"ttl_s\":$ttlS,\"force\":$force}"

    fun release(owner: String) = "{\"owner\":\"${safe(owner)}\"}"

    /**
     * [text] as it can go into a body and a header unescaped: letters,
     * digits, space, dot, dash and underscore, anything else a dash, at most
     * 31 characters. The firmware reads a string up to the next quote into a
     * short buffer.
     */
    fun safe(text: String): String =
        text.trim().map { if (it in 'a'..'z' || it in 'A'..'Z' || it in '0'..'9' || it in " ._-") it else '-' }
            .joinToString("").take(31).trim()

    fun elevationZero(rawDeg: Double) = "{\"axis\":\"el\",\"mode\":\"explicit\",\"el_raw_deg\":${deg(rawDeg)}}"

    private fun deg(v: Double) = String.format(Locale.ROOT, "%.3f", v)
}

/** The `task_id` of a `202` from `POST /move`. */
internal fun parseTaskId(json: String): Long = reading("/move") { JSONObject(json).getLong("task_id") }

/** The `el_zero_raw_deg` of a `200` from `POST /calibrate`. */
internal fun parseElevationZero(json: String): Double = reading("/calibrate") { JSONObject(json).finite("el_zero_raw_deg") }

/** A granted claim: the `200` of `POST /control/claim`. */
internal fun parseControl(json: String): RigControl = reading("/control/claim") {
    RigControl.of(JSONObject(json)) ?: throw JSONException("no owner")
}

/** The holder named by a `409` with `"status":"held"`, or null when the refusal is something else. */
internal fun parseHeld(json: String): RigControl? = try {
    val o = JSONObject(json)
    if (o.optString("status", "") == "held") RigControl.of(o) ?: RigControl("", "another client", null) else null
} catch (_: JSONException) {
    null
}

/** The `message` of an error reply, or null. */
internal fun parseMessage(json: String): String? =
    try { JSONObject(json).optString("message", "").ifEmpty { null } } catch (_: JSONException) { null }

private fun JSONObject.finite(key: String): Double {
    val v = getDouble(key)
    if (v.isNaN() || v.isInfinite()) throw JSONException("$key is not a number")
    return v
}

private fun org.json.JSONArray.finiteAt(i: Int): Double {
    val v = getDouble(i)
    if (v.isNaN() || v.isInfinite()) throw JSONException("element $i is not a number")
    return v
}

private inline fun <T> reading(what: String, block: () -> T): T =
    try {
        block()
    } catch (e: JSONException) {
        throw RigException(RigException.Kind.BAD_REPLY, "the rig's $what reply is not what this app expects (${e.message})", cause = e)
    }

/**
 * Where a rig may be: an address on the local network only. The rig speaks
 * plain HTTP, and the platform's cleartext switch cannot be limited to
 * private address ranges (`res/xml/network_security_config.xml`), so the limit
 * is kept here: an IPv4 literal in a private, link-local or loopback range, or
 * an mDNS name (`*.local`). Anything else — a public address, an internet host
 * name, `https://` — is not a rig.
 */
object RigAddress {
    /** `http://host[:port]` for [text] as typed or discovered, or null. */
    fun baseUrl(text: String): String? {
        var s = text.trim()
        if (s.startsWith("http://", ignoreCase = true)) s = s.substring(7)
        s = s.trimEnd('/')
        if (s.isEmpty() || s.any { it == '/' || it == '@' || it == '?' || it == '#' || it.isWhitespace() }) return null
        val host = s.substringBefore(':')
        val port = if (':' in s) (s.substringAfter(':').toIntOrNull()?.takeIf { it in 1..65535 } ?: return null) else 80
        if (!isLocal(host)) return null
        return if (port == 80) "http://$host" else "http://$host:$port"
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
