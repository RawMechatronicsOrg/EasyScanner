package com.rawmechatronics.easyscanner

import org.json.JSONArray
import org.json.JSONObject
import java.nio.ByteBuffer
import java.util.concurrent.Executor
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.ThreadPoolExecutor
import java.util.concurrent.TimeUnit
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.sqrt

/** How the room is laid over the picture. */
enum class RoomLook(val word: String) {
    /** The room as the PC's engine draws it, in the place of the real one; where nothing is scanned the camera's picture, grey and dim. As [MISSING] while no such pictures come. */
    MODEL("model"),
    /** What is scanned stays as it is; what is missing lies under an orange wash with a bright rim. */
    MISSING("missing"),
    /** An even wash over what is scanned. */
    TINT("tint");

    companion object {
        fun of(word: String?): RoomLook? = entries.firstOrNull { it.word == word }
    }
}

/**
 * The room of a stream, for the hosted screen to lay over its picture
 * (`docs/HOSTED.md`, "The room over the picture"): the [pieces] and the poses that came, the
 * [look] it is to have, what the drawing took ([drawn]) and what the phone's
 * `STATUS` says of all that ([status]). The stream fills it, whether it is
 * shown or not; [RoomView] draws it. No Android classes.
 */
class RoomLayer(worker: Executor = worker()) {
    val pieces = RoomPieces(worker)
    /** What there is to be said of the film. */
    val note = FilmNote()
    /** Where the film's pictures go while they are shown. */
    @Volatile var film: ((StreamMessage.Picture, Long) -> Unit)? = null
    /** The gyroscope's samples and the pose of a picture: the drawing thread's, but for [RoomAhead.put]. */
    @Volatile var ahead = RoomAhead()
        private set
    /** How it looks; null: it is not shown, and the host sends nothing of it. */
    @Volatile var look: RoomLook? = null
        private set
    private var mended: Long? = null

    /** Another stream: nothing of the one before. */
    fun begin() {
        pieces.clear()
        note.begin()
        ahead.forget()
        synchronized(this) { mended = null }
        synchronized(rows) { rows.clear() }
    }

    /** It is shown from now on, with the sensors' axes and clock as this camera has them. */
    fun show(as_: RoomLook, orientation: Int, sensorsAhead: () -> Long) {
        val last = ahead.latest
        ahead = RoomAhead(GyroTrack().apply { axes = GyroTrack.mount(orientation) }, sensorsAhead).also { a -> last?.let { a.put(it.pose, it.atNs) } }
        synchronized(rows) { rows.clear() }
        note.begin()
        state = RoomAhead.State.WAITING
        drawnNs = System.nanoTime()
        look = as_
    }

    fun change(to: RoomLook) {
        if (look == null) return
        if (to != look) note.seenNs = System.nanoTime()
        look = to
    }

    /** The engine's pictures are of use: the PC draws none else. */
    val wantsFilm: Boolean get() = look == RoomLook.MODEL && !note.broken && !note.hot

    fun hide() {
        look = null
    }

    /** A pose that is known and holds no numbers is no pose: one of them would stay in all that comes after it. */
    fun pose(m: StreamMessage.Pose, atNs: Long) {
        if (m.known && !sound(m.turn, m.place, m.going, m.turning, m.lens, m.bend) || m.hasGyro && !sound(m.gyro, floatArrayOf(m.gyroMs))) return
        synchronized(this) {
            if (mended != null && mended != m.mended) pieces.mending(atNs)
            mended = m.mended
        }
        ahead.put(m, atNs)
        note.pose(m.tsNs, atNs)
    }

    fun picture(m: StreamMessage.Picture, atNs: Long) {
        if (!wantsFilm || !sound(m.turn, m.place, m.lens, floatArrayOf(m.nearest)) || m.width !in 16..4096 || m.height !in 16..4096) return
        film?.invoke(m, atNs)
    }

    private fun sound(vararg of: FloatArray) = of.all { a -> a.all { it.isFinite() } }

    fun room(m: StreamMessage.Room, atNs: Long) = pieces.put(m, atNs)

    // ── what the drawing took ──────────────────────────────────────────────

    private class Row(val atNs: Long, val drawMs: Double, val poseMs: Double?, val behindMs: Double?, val pictureMs: Double)

    private val rows = ArrayDeque<Row>()
    @Volatile private var dotsDrawn = 0
    /** When a picture was drawn last, `System.nanoTime`; from when it is shown on. */
    @Volatile var drawnNs = 0L
        private set
    /** What the last picture was drawn with. */
    @Volatile var state = RoomAhead.State.WAITING
        private set

    /**
     * A picture was drawn, done at [doneNs] (`System.nanoTime`) after [drawMs]: [shown] over it, [dots] of the room in it, the picture [pictureMs] old by
     * then; [poseMs]: how long ago its pose came, when it is the first picture with it.
     */
    fun drawn(doneNs: Long, drawMs: Double, shown: RoomAhead.Shown, dots: Int, pictureMs: Double, poseMs: Double?) {
        dotsDrawn = dots
        drawnNs = doneNs
        state = shown.state
        synchronized(rows) {
            rows.addLast(Row(doneNs, drawMs, poseMs, shown.behindNs.takeIf { shown.cover > 0 }?.let { it / 1e6 }, pictureMs))
            while (rows.isNotEmpty() && doneNs - rows.first().atNs > WINDOW_NS) rows.removeFirst()
        }
    }

    /** `STATUS`'s `layer` (`docs/STREAM.md`): what the last second's pictures were; null while it is not shown. */
    fun status(nowNs: Long): JSONObject? {
        val l = look ?: return null
        val last = synchronized(rows) { rows.filter { nowNs - it.atNs <= WINDOW_NS } }
        return JSONObject().put("look", l.word).put("shown", state.word).put("fps", last.size)
            .put("draw_ms", spread(last.map { it.drawMs })).put("pose_ms", spread(last.mapNotNull { it.poseMs }))
            .put("behind_ms", spread(last.mapNotNull { it.behindMs })).put("picture_ms", spread(last.map { it.pictureMs }))
            .put("dots", pieces.dots).put("drawn", dotsDrawn).put("pieces", pieces.count).put("left_out", pieces.leftOut)
            .put("film", if (wantsFilm) note.status(nowNs) else JSONObject.NULL)
    }

    companion object {
        internal fun spread(v: List<Double>): Any {
            if (v.isEmpty()) return JSONObject.NULL
            val s = v.sorted()
            fun at(q: Double) = Math.round(10 * s[minOf(s.size - 1, (q * s.size).toInt())]) / 10.0
            return JSONObject().put("median", at(.5)).put("p95", at(.95))
        }

        internal const val WINDOW_NS = 1_000_000_000L

        /** One thread for the pieces, a little behind the others; it goes when there has been nothing to do for a while. */
        private fun worker(): Executor = ThreadPoolExecutor(1, 1, 5, TimeUnit.SECONDS, LinkedBlockingQueue()) { r ->
            Thread(r, "room-pieces").apply { isDaemon = true; priority = Thread.NORM_PRIORITY - 1 }
        }.apply { allowCoreThreadTimeOut(true) }
    }
}

/**
 * What there is to be said of the film of the room, for the PC, which has to know when it is to begin anew and how much later a picture is seen than the frame its pose is of; and
 * for whoever measures. No Android classes.
 */
class FilmNote {
    /** One before is missing: what comes is of no use before one that stands by itself. */
    @Volatile var needsKey = true
    /** This phone's decoder does not take it. */
    @Volatile var broken = false
    /** The phone is too warm to decode it beside the scan. */
    @Volatile var hot = false
    /** When it was seen last, `System.nanoTime`; from when it is asked for on. */
    @Volatile var seenNs = 0L
    /** What the screen shows, as parts of the camera's picture as it is filmed: left, top, right, bottom. A screen of another shape shows more than that picture. */
    @Volatile var view: List<Float>? = null

    private class Row(val atNs: Long, val aheadMs: Double, val wayMs: Double, val ageMs: Double, val poseMs: Double?)

    private val rows = ArrayDeque<Row>()
    private val poses = ArrayDeque<Pair<Long, Long>>()

    fun begin() = synchronized(this) {
        rows.clear()
        poses.clear()
        needsKey = true
        seenNs = System.nanoTime()
    }

    /** The pose of the frame [tsNs] came at [atNs]. */
    fun pose(tsNs: Long, atNs: Long) = synchronized(this) {
        poses.addLast(tsNs to atNs)
        if (poses.size > KEPT) poses.removeFirst()
        Unit
    }

    /** The film's picture of the frame [ofNs], which came at [cameNs], was drawn for the first time, done at [doneNs], over the camera's of [tsNs], which was [pictureMs] old by then. */
    fun drawn(ofNs: Long, cameNs: Long, tsNs: Long, doneNs: Long, pictureMs: Double) = synchronized(this) {
        val ahead = (tsNs - ofNs) / 1e6
        rows.addLast(Row(doneNs, ahead, (doneNs - cameNs) / 1e6, ahead + pictureMs, poses.firstOrNull { it.first == ofNs }?.let { (doneNs - it.second) / 1e6 }))
        while (rows.isNotEmpty() && doneNs - rows.first().atNs > RoomLayer.WINDOW_NS) rows.removeFirst()
    }

    /** `STATUS`'s `layer.film`. */
    fun status(nowNs: Long): JSONObject = synchronized(this) {
        val last = rows.filter { nowNs - it.atNs <= RoomLayer.WINDOW_NS }
        val o = JSONObject().put("key", needsKey).put("fps", last.size)
        view?.let { v -> o.put("view", JSONArray(v.map { Math.round(it * 1000) / 1000.0 })) }
        if (last.isNotEmpty()) o.put("ahead_ms", last.map { it.aheadMs }.sorted()[last.size / 2])
        o.put("way_ms", RoomLayer.spread(last.map { it.wayMs })).put("pose_ms", RoomLayer.spread(last.mapNotNull { it.poseMs })).put("age_ms", RoomLayer.spread(last.map { it.ageMs }))
    }

    private companion object {
        const val KEPT = 64
    }
}

/**
 * What a phone may still do beside the scan, which comes first, by Android's thermal status: at `severe` (3) the engine's film goes, and comes back once the phone has been cooler for
 * [COOLER_NS]; at `critical` (4) nothing is drawn over the picture any more. Not sooner: a phone may stream at `moderate` and `severe` for as long as one walks (docs/LATENCY.md).
 */
class RoomHeat {
    private var hotNs: Long? = null

    fun draws(status: Int) = status < 4

    fun films(status: Int, nowNs: Long): Boolean {
        if (status >= 3) hotNs = nowNs
        return hotNs.let { it == null || nowNs - it > COOLER_NS }
    }

    companion object {
        const val COOLER_NS = 60_000_000_000L
    }
}

/**
 * One picture of the camera's small stream, YUV 4:2:0 as Camera2 hands it out: the planes copied whole, rows and pixels as far apart as they came. The copy is
 * one move of memory for each plane; the graphics chip does the rest. No Android classes.
 */
class CameraPicture {
    var tsNs = 0L
        private set
    var width = 0
        private set
    var height = 0
        private set
    /** Y, then the two colour planes. */
    val planes = arrayOfNulls<ByteBuffer>(3)
    val rowStride = IntArray(3)
    val pixelStride = IntArray(3)

    fun copy(tsNs: Long, width: Int, height: Int, from: Array<ByteBuffer>, rows: IntArray, pixels: IntArray) {
        this.tsNs = tsNs
        this.width = width
        this.height = height
        for (i in 0..2) {
            // a plane's last row may end with its last pixel: what is asked for is whole rows
            val need = rows[i] * (if (i == 0) height else (height + 1) / 2)
            val b = planes[i]?.takeIf { it.capacity() >= need } ?: ByteBuffer.allocateDirect(need).also { planes[i] = it }
            b.clear()
            val source = from[i].duplicate()
            source.position(0)
            source.limit(minOf(source.capacity(), need))
            b.put(source)
            b.clear()
            b.limit(need)
            rowStride[i] = rows[i]
            pixelStride[i] = pixels[i]
        }
    }
}

/**
 * Which pictures are fit to be shown when a light flashes for another time in every other frame (`strobe/README.md`): then every second picture is darker, and a screen that
 * showed them all would blink fifteen times a second before somebody's eyes. A picture that is plainly darker than the one shown before it is left out,
 * but never two in a row: a room that does get darker is shown so, a thirtieth of a second later. Where a picture is missing before the second one, it was the bright one, and
 * up to [MOST] are left out.
 */
class EvenLight {
    private var shown = -1.0
    private var left = 0
    private var lastNs = Long.MIN_VALUE
    /** The time from one picture to the next, ns: the shortest there was lately. */
    private var everyNs = Long.MAX_VALUE

    /** Whether the picture of [tsNs] and mean brightness [mean] (0 to 255) is to be shown. */
    fun shows(tsNs: Long, mean: Double): Boolean {
        val gap = if (lastNs == Long.MIN_VALUE) 0 else tsNs - lastNs
        lastNs = tsNs
        if (gap > 0) everyNs = minOf(gap, if (everyNs == Long.MAX_VALUE) gap else everyNs + everyNs / 32)
        if (shown >= 0 && mean < shown * DARKER - 1 && (left == 0 || left < MOST && 2 * gap > 3 * everyNs)) {
            left++
            return false
        }
        left = 0
        shown = mean
        return true
    }

    companion object {
        private const val DARKER = 0.92
        private const val MOST = 3

        /** The mean of every [step]th pixel both ways of a Y plane. */
        fun mean(y: ByteBuffer, width: Int, height: Int, stride: Int, step: Int = 16): Double {
            var sum = 0L
            var n = 0
            for (r in step / 2 until height step step) for (c in step / 2 until width step step) {
                sum += y.get(r * stride + c).toInt() and 0xFF
                n++
            }
            return if (n == 0) 0.0 else sum.toDouble() / n
        }
    }
}

/** The lens as the drawing needs it. */
object RoomLens {
    /**
     * How far from the middle (squared, of a ray's `x² + y²` at 1 m) the bend [k1], [k2], [k3] can be followed: beyond it the polynomial turns back and
     * what lies outside of the picture would come to lie in it.
     */
    fun farthest(k1: Float, k2: Float, k3: Float): Float {
        var last = 0.0
        for (i in 1..160) {
            val r = i / 100.0
            val q = r * r
            val bent = r * (1 + q * (k1 + q * (k2 + q * k3)))
            if (bent <= last) return ((r - 0.01) * (r - 0.01)).toFloat()
            last = bent
        }
        return 2.56f
    }

    /** How far from the middle the farthest corner of a picture [w] x [h] is seen through the lens fx, fy, cx, cy, at 1 m, bent as it is. */
    fun corner(w: Int, h: Int, lens: FloatArray): Float {
        val x = max(lens[2], w - 1 - lens[2]) / lens[0]
        val y = max(lens[3], h - 1 - lens[3]) / lens[1]
        return sqrt(x * x + y * y)
    }

    /** What a camera sees that stands at [eye]: worked out once for a picture, then asked for every block ([sees]). [turn] takes its axes to the room's. */
    class View(turn: DoubleArray, private val eye: DoubleArray, private val x: Float, private val y: Float, private val far: Float) {
        /** The camera's axes in the room, x, y, z, one after the other. */
        private val axes = FloatArray(9).also { m ->
            for (c in 0..2) Quat.turn(turn, DoubleArray(3) { if (it == c) 1.0 else 0.0 }).forEachIndexed { r, v -> m[3 * c + r] = v.toFloat() }
        }
        private val wx = sqrt(1 + x * x)
        private val wy = sqrt(1 + y * y)

        /**
         * Whether a box from [from] to [to], m, may be in a picture that reaches [x] and [y] from its middle at 1 m, no farther than [far] m.
         */
        fun sees(from: FloatArray, to: FloatArray): Boolean {
            val a = (from[0] + to[0]) / 2 - eye[0].toFloat()
            val b = (from[1] + to[1]) / 2 - eye[1].toFloat()
            val c = (from[2] + to[2]) / 2 - eye[2].toFloat()
            val r = sqrt((to[0] - from[0]) * (to[0] - from[0]) + (to[1] - from[1]) * (to[1] - from[1]) + (to[2] - from[2]) * (to[2] - from[2])) / 2
            val z = axes[6] * a + axes[7] * b + axes[8] * c
            if (z < -r || z - r > far) return false
            // how far outside of each side's plane the middle is
            return abs(axes[0] * a + axes[1] * b + axes[2] * c) - x * z < r * wx && abs(axes[3] * a + axes[4] * b + axes[5] * c) - y * z < r * wy
        }

        /** How far the nearest of a box is, m. */
        fun near(from: FloatArray, to: FloatArray): Float {
            var s = 0f
            for (i in 0..2) {
                val d = max(max(from[i] - eye[i].toFloat(), eye[i].toFloat() - to[i]), 0f)
                s += d * d
            }
            return sqrt(s)
        }
    }
}
