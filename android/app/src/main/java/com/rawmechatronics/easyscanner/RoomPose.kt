package com.rawmechatronics.easyscanner

import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/*
 * Where the phone is just now, in the room a PC builds (`docs/STREAM.md`,
 * "POSE"): the PC tells it of a picture that is 100 to 200 ms old by then,
 * and the room is to be laid over the picture the camera has given last.
 * [GyroTrack] knows how the phone turned since, [RoomAhead] moves the pose on
 * by it, without a jump. No Android classes: all of it runs in JVM tests.
 */

/** Unit quaternions `w, x, y, z`, and vectors, as arrays of doubles. */
internal object Quat {
    fun one() = doubleArrayOf(1.0, 0.0, 0.0, 0.0)

    fun of(f: FloatArray) = norm(DoubleArray(4) { f[it].toDouble() })

    fun mul(a: DoubleArray, b: DoubleArray) = doubleArrayOf(
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    )

    fun inv(q: DoubleArray) = doubleArrayOf(q[0], -q[1], -q[2], -q[3])

    fun norm(q: DoubleArray): DoubleArray {
        val n = sqrt(q.sumOf { it * it })
        return if (n > 1e-12) DoubleArray(4) { q[it] / n } else one()
    }

    /** The turn by |[v]| rad about [v]. */
    fun exp(x: Double, y: Double, z: Double): DoubleArray {
        val a = sqrt(x * x + y * y + z * z)
        val k = if (a < 1e-9) 0.5 else sin(a / 2) / a
        return doubleArrayOf(cos(a / 2), x * k, y * k, z * k)
    }

    /** The other way round: the shorter of the two turns. */
    fun log(q: DoubleArray): DoubleArray {
        val s = sqrt(q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
        val sign = if (q[0] < 0) -1.0 else 1.0
        val k = if (s < 1e-9) 2.0 * sign else 2.0 * atan2(s, abs(q[0])) / s * sign
        return doubleArrayOf(q[1] * k, q[2] * k, q[3] * k)
    }

    /** [v] turned by [q]. */
    fun turn(q: DoubleArray, v: DoubleArray): DoubleArray {
        val p = mul(mul(q, doubleArrayOf(0.0, v[0], v[1], v[2])), inv(q))
        return doubleArrayOf(p[1], p[2], p[3])
    }

    /** How far apart two turns are, rad. */
    fun apart(a: DoubleArray, b: DoubleArray): Double = 2 * acos(min(1.0, abs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3])))
}

/**
 * The gyroscope's last samples, and how the camera turned between two
 * moments of its clock. Filled ([add]) and asked by one thread.
 */
class GyroTrack(private val keep: Int = 1024) {
    private val ts = LongArray(keep)
    private val w = DoubleArray(3 * keep)
    private var n = 0L

    /** What takes a reading to the camera's axes. Until a PC tells better: a sensor turned a quarter against the phone's upright, the usual one, or as [mount] says. */
    var axes: DoubleArray = mount(90)
    /** The sensors' clock has a frame's moment so much later than its time stamp, ns. */
    var lateNs: Long = USUAL_LATE_NS

    fun add(tNs: Long, x: Float, y: Float, z: Float) {
        if (n > 0 && tNs <= ts[((n - 1) % keep).toInt()]) return
        val i = (n % keep).toInt()
        ts[i] = tNs
        w[3 * i] = x.toDouble()
        w[3 * i + 1] = y.toDouble()
        w[3 * i + 2] = z.toDouble()
        n++
    }

    /**
     * What takes a vector of the camera at the frame of [toNs] to the camera at the frame of [fromNs] (both on the sensors' clock,
     * [lateNs] not yet in them), or null where the samples do not tell of all the time between: there are none, some are missing, or the
     * last is more than [REACH_NS] too old. For less than that the last goes on.
     */
    fun turn(fromNs: Long, toNs: Long): DoubleArray? {
        val a = min(fromNs, toNs) + lateNs
        val b = max(fromNs, toNs) + lateNs
        val oldest = max(0L, n - keep)
        if (n == 0L || ts[((n - 1) % keep).toInt()] < b - REACH_NS || ts[(oldest % keep).toInt()] > a) return null
        var i = n - 1
        while (i > oldest && ts[(i % keep).toInt()] > a) i--
        var q = Quat.one()
        var t = a
        while (t < b) {
            val j = (i % keep).toInt()
            val next = if (i + 1 < n) ts[((i + 1) % keep).toInt()] else Long.MAX_VALUE
            if (next != Long.MAX_VALUE && next - ts[j] > HOLE_NS) return null
            val until = min(next, b)
            val dt = (until - t) / 1e9
            // even between two samples
            val k = if (next == Long.MAX_VALUE) j else ((i + 1) % keep).toInt()
            q = Quat.mul(q, Quat.exp((w[3 * j] + w[3 * k]) / 2 * dt, (w[3 * j + 1] + w[3 * k + 1]) / 2 * dt, (w[3 * j + 2] + w[3 * k + 2]) / 2 * dt))
            t = until
            i++
        }
        // the sensor's own turn, about the camera's axes
        val c = Quat.norm(Quat.mul(Quat.mul(axes, q), Quat.inv(axes)))
        return if (fromNs <= toNs) c else Quat.inv(c)
    }

    companion object {
        /** So long the last sample may stand for what comes after it. */
        const val REACH_NS = 40_000_000L
        const val HOLE_NS = 50_000_000L
        /** Half an exposure of 20 ms and half a readout of 25 later than the stamp, which is the first row's beginning. */
        const val USUAL_LATE_NS = 22_000_000L

        /** The axes of a back camera whose sensor is mounted at [orientation] (0, 90, 180, 270), from Android's: x right, y up, z out of the screen. */
        fun mount(orientation: Int): DoubleArray {
            // looking the other way, the picture's x is the phone's right and its y down; then the sensor's own quarter turns
            val upright = doubleArrayOf(0.0, 1.0, 0.0, 0.0)
            val a = -Math.toRadians(orientation.toDouble())
            return Quat.norm(Quat.mul(doubleArrayOf(cos(a / 2), 0.0, 0.0, sin(a / 2)), upright))
        }
    }
}

/**
 * How much of what is laid over the picture is to be seen, 0 to 1, whatever it goes by: it comes and goes softly, and it turns from the one to the other no more than
 * [TURNS_NS] allow, twice a second. A large picture that comes and goes faster is a flash before somebody's eyes, and a danger to people with photosensitive
 * epilepsy. Everything that is laid over the picture goes through one of these.
 */
class Cover {
    var now = 0.0
        private set
    private var rises = false
    private var turnedNs = Long.MIN_VALUE / 2
    /** Since when it could be seen without a break. */
    private var thereNs: Long? = null
    private var lastNs = Long.MIN_VALUE

    /** At the picture of [tsNs], one after the other: [there], whether it could be seen. It comes only after it could for [STEADY_NS]; before it may turn again it stays as it is. */
    fun at(tsNs: Long, there: Boolean): Float {
        val dt = if (lastNs == Long.MIN_VALUE) 0.0 else ((tsNs - lastNs) / 1e9).coerceIn(0.0, 0.1)
        lastNs = tsNs
        val since = if (there) thereNs ?: tsNs else null
        thereNs = since
        val up = since != null && (rises || tsNs - since >= STEADY_NS)
        if (up != rises && tsNs - turnedNs >= TURNS_NS) {
            rises = up
            turnedNs = tsNs
        }
        if (up == rises) now = (now + if (up) dt / FADE_S else -dt / FADE_S).let { if (it < 1e-6) 0.0 else minOf(it, 1.0) }
        return now.toFloat()
    }

    companion object {
        const val FADE_S = 0.3
        const val STEADY_NS = 500_000_000L
        const val TURNS_NS = 500_000_000L
    }
}

/**
 * The PC's newest pose moved on to the moment of a picture, and how much of
 * the layer is to be seen. A pose that comes says that the last guess was off by a
 * little: that goes away within some 0.1 s; and when the PC has mended the way by more, it goes away
 * within half a second: the layer glides, it does not jump. While the
 * phone's place is not known the layer fades ([Cover]); a loss of less than [HOLD_NS] is none. [put] by the stream's thread, the rest by the one that draws.
 */
class RoomAhead(val gyro: GyroTrack = GyroTrack(), private val sensorsAhead: () -> Long = { 0L }, private val settleS: Double = SETTLE_S) {
    enum class State(val word: String) {
        /** The room is over the picture. */
        ROOM("room"),
        /** No pose has come yet, or nothing of a room. */
        WAITING("waiting"),
        /** The tracker does not know where the phone is. */
        LOST("lost"),
        /** It knows its way, but not where in the room that lies. */
        APART("apart"),
        /** The newest pose is too old: the PC or the Wi-Fi is behind. */
        OLD("old"),
    }

    /** What one picture is drawn with. [turn]: camera to room; [place] m; [cover] 0 to 1; [behindNs]: how far the pose was moved on; [poseAtNs]: when it came. */
    class Shown(
        val turn: DoubleArray, val place: DoubleArray, val cover: Float, val state: State, val pose: StreamMessage.Pose?, val behindNs: Long,
        val poseAtNs: Long = 0,
    )

    @Volatile private var newest: Came? = null

    /** A pose, and when it came, `System.nanoTime`. */
    class Came(val pose: StreamMessage.Pose, val atNs: Long) {
        internal val turn = Quat.of(pose.turn)
    }

    /** The pose that is drawn by; the last that was [StreamMessage.Pose.known]. */
    private var basis: Came? = null
    private var seen: Came? = null
    // what is still left of the last guesses' errors, and at which picture's time it was so: a turn about the room's axes, and m
    private var offTurn = DoubleArray(3)
    private var offPlace = DoubleArray(3)
    private var offAtNs = 0L
    private var mendedAtNs = Long.MIN_VALUE / 2
    private val cover = Cover()
    /** The newest known pose where that is somewhere else altogether: it is gone to once nothing is seen any more. */
    private var elsewhere: Came? = null

    fun put(m: StreamMessage.Pose, atNs: Long) {
        newest = Came(m, atNs)
    }

    /** The newest pose; null before the first. */
    val latest: Came? get() = newest

    fun forget() {
        newest = null
    }

    /** Where the camera is at the picture of [tsNs], by [c] alone: turned on by the gyroscope or, without one, as fast as the PC says, and moved on. */
    private fun guess(c: Came, tsNs: Long): Pair<DoubleArray, DoubleArray> {
        val p = c.pose
        val dt = ((tsNs - p.tsNs) / 1e9).coerceIn(-FARTHEST_S, FARTHEST_S)
        if (p.hasGyro) {
            gyro.axes = Quat.of(p.gyro)
            gyro.lateNs = (p.gyroMs * 1e6).toLong()
        }
        val ahead = sensorsAhead()
        val turned = gyro.turn(p.tsNs + ahead, tsNs + ahead) ?: Quat.exp(p.turning[0] * dt, p.turning[1] * dt, p.turning[2] * dt)
        return Quat.norm(Quat.mul(c.turn, turned)) to DoubleArray(3) { p.place[it] + p.going[it] * dt }
    }

    /** How the picture of [tsNs] is drawn; the pictures in their order. [room]: the number of the room there are pieces of, null without any. */
    fun at(tsNs: Long, room: Long?): Shown {
        val now = newest
        if (now != null && now !== seen) {
            seen = now
            if (now.pose.known) take(now, tsNs)
        }
        elsewhere?.takeIf { cover.now < 0.02 }?.let { begin(it, tsNs) }
        val b = basis
        val last = elsewhere ?: b
        val state = when {
            now == null || room == null || room != now.pose.room -> State.WAITING
            last != null && last.pose.room == room && tsNs - last.pose.tsNs <= (if (now.pose.known) OLD_NS else HOLD_NS) -> State.ROOM
            now.pose.apart -> State.APART
            !now.pose.known -> State.LOST
            else -> State.OLD
        }
        val seen = cover.at(tsNs, state == State.ROOM && elsewhere == null)
        if (b == null) return Shown(Quat.one(), DoubleArray(3), 0f, state, null, 0)
        val (q, c) = guess(b, tsNs)
        val k = left(tsNs)
        return Shown(
            Quat.norm(Quat.mul(Quat.exp(offTurn[0] * k, offTurn[1] * k, offTurn[2] * k), q)), DoubleArray(3) { c[it] + offPlace[it] * k },
            seen, state, b.pose, tsNs - b.pose.tsNs, b.atNs,
        )
    }

    /** What part of the old guesses' errors is still there at [tsNs]. */
    private fun left(tsNs: Long): Double {
        val after = max(0.0, (tsNs - offAtNs) / 1e9)
        return exp(-after / if (tsNs - mendedAtNs < GLIDES_NS) GLIDE_S else settleS)
    }

    /** From here on by [now] alone. */
    private fun begin(now: Came, tsNs: Long) {
        basis = now
        elsewhere = null
        offTurn = DoubleArray(3)
        offPlace = DoubleArray(3)
        offAtNs = tsNs
    }

    private fun take(now: Came, tsNs: Long) {
        val was = basis
        if (was == null || cover.now < 0.02) {
            // nothing is seen: there is nothing to keep still
            begin(now, tsNs)
            return
        }
        if (was.pose.room != now.pose.room) {
            elsewhere = now
            return
        }
        if (now.pose.mended != was.pose.mended) mendedAtNs = tsNs
        val (q0, c0) = guess(was, tsNs)
        val (q1, c1) = guess(now, tsNs)
        val k = left(tsNs)
        val shown = Quat.mul(Quat.exp(offTurn[0] * k, offTurn[1] * k, offTurn[2] * k), q0)
        val turn = Quat.log(Quat.mul(shown, Quat.inv(q1)))
        val place = DoubleArray(3) { c0[it] + offPlace[it] * k - c1[it] }
        // somewhere else altogether: to glide through the room would be worse than to go here and to come in anew there
        if (sqrt(place.sumOf { it * it }) > ELSEWHERE_M || sqrt(turn.sumOf { it * it }) > ELSEWHERE_RAD) {
            elsewhere = now
            return
        }
        elsewhere = null
        basis = now
        offTurn = turn
        offPlace = place
        offAtNs = tsNs
    }

    companion object {
        /** A pose older than this against the picture is no use any more. */
        const val OLD_NS = 500_000_000L
        /** The hand does not go on as it went for longer than this. */
        const val FARTHEST_S = 0.3
        /** The tracker loses its way for a frame or two again and again: so long the last pose it was sure of still does. */
        const val HOLD_NS = 250_000_000L
        /** The time in which all but a third of an error goes: of a guess, and of a way that was mended. */
        const val SETTLE_S = 0.04
        const val GLIDE_S = 0.16
        const val GLIDES_NS = 700_000_000L
        const val ELSEWHERE_M = 0.4
        const val ELSEWHERE_RAD = 0.35
    }
}
