package com.rawmechatronics.easyscanner

/**
 * The process's inertial samples, once (`docs/SENSOR_HEAD.md`, "What
 * SensorHead owns", `ImuSource`; R6): one ring per sensor kind, written by
 * the sensors' thread, and a [Cursor] per consumer that reads it. Each cursor
 * gets every sample written while it is open, whatever the others drain, and
 * counts what it lost on its own ([Cursor.dropped]): a consumer that stalls
 * for longer than the ring holds ([capacity] samples a kind, ~8 s at
 * 1000 Hz) loses the oldest, and only it does.
 *
 * No Android types: the rings and cursors run in JVM tests (`ImuRingTest`).
 */
class ImuRing(val capacity: Int = MAX_SAMPLES) {
    private val lock = Any()

    /** One kind's samples: the last [capacity] of [head] written, at `index % capacity`. */
    private inner class Lane {
        val ts = LongArray(capacity)
        val xyz = FloatArray(3 * capacity)
        /** Samples written so far. */
        var head = 0L
        var last = Long.MIN_VALUE

        /** The oldest index still in the ring. */
        val oldest: Long get() = maxOf(0L, head - capacity)
    }

    /** Indexed by kind (1..[KINDS]); made with a kind's first sample. */
    private val lanes = arrayOfNulls<Lane>(KINDS + 1)

    /** Samples kept, kind by kind: what a cursor made now from the start of the ring would get. */
    fun size(kind: Int): Int = synchronized(lock) { lanes[kind]?.let { (it.head - it.oldest).toInt() } ?: 0 }

    /**
     * One sample of [kind] at [ts]. One that is not later than the kind's
     * last is dropped and false returned: a sensor whose rate changes is
     * listened to twice for a moment, and hands each sample to both.
     */
    fun add(kind: Int, ts: Long, x: Float, y: Float, z: Float): Boolean {
        synchronized(lock) {
            val lane = lanes[kind] ?: Lane().also { lanes[kind] = it }
            if (ts <= lane.last) return false
            val i = (lane.head % capacity).toInt()
            lane.ts[i] = ts
            lane.xyz[3 * i] = x
            lane.xyz[3 * i + 1] = y
            lane.xyz[3 * i + 2] = z
            lane.head++
            lane.last = ts
            return true
        }
    }

    /** A cursor over [kinds], open from [startAt] ([Cursor.restart]). */
    fun cursor(kinds: Collection<Int>, startAt: Long? = null): Cursor = Cursor(kinds.filter { it in 1..KINDS }.distinct().sorted()).also {
        it.restart(startAt)
    }

    /**
     * One consumer's place in the rings. [drain] is called by one thread at
     * a time (the consumer's); [restart] and [end] may come from another.
     */
    inner class Cursor internal constructor(val kinds: List<Int>) {
        /** The next index to read, by kind. */
        private val pos = LongArray(KINDS + 1)
        /** The index reading stops at, by kind; [OPEN] while the cursor is open. */
        private val end = LongArray(KINDS + 1) { OPEN }
        /** Samples older than this are not this cursor's. */
        private var from = Long.MIN_VALUE
        /** Samples lost, counted at the drains. */
        private var lost = 0L

        // the batches handed to the sink, reused from one drain to the next
        private val outTs = arrayOfNulls<LongArray>(KINDS + 1)
        private val outXyz = arrayOfNulls<FloatArray>(KINDS + 1)
        private val outN = IntArray(KINDS + 1)

        /**
         * Samples this cursor lost because the ring wrote over them before it
         * drained them, since its last [restart] that reset the count.
         */
        val dropped: Long
            get() = synchronized(lock) {
                var n = lost
                for (k in kinds) {
                    val lane = lanes[k] ?: continue
                    n += maxOf(0L, minOf(lane.oldest, limit(k, lane)) - pos[k])
                }
                n
            }

        private fun limit(k: Int, lane: Lane) = if (end[k] == OPEN) lane.head else minOf(end[k], lane.head)

        /**
         * Open again, from [startAt] on: with null, the samples written from
         * now on; else every sample still in the ring stamped [startAt] or
         * later, and all that come. What was left undrained before is
         * dropped, and [dropped] counts from zero again unless [keepDropped].
         */
        fun restart(startAt: Long? = null, keepDropped: Boolean = false) {
            synchronized(lock) {
                for (k in kinds) {
                    val lane = lanes[k]
                    pos[k] = when {
                        lane == null -> 0L
                        startAt == null -> lane.head
                        else -> lane.oldest
                    }
                    end[k] = OPEN
                }
                from = startAt ?: Long.MIN_VALUE
                if (!keepDropped) lost = 0L
            }
        }

        /** No sample written from now on is this cursor's; what it has not drained yet stays for the next [drain]. */
        fun end() {
            synchronized(lock) {
                for (k in kinds) {
                    if (end[k] == OPEN) end[k] = lanes[k]?.head ?: 0L
                }
            }
        }

        /** Open: samples written now are this cursor's. */
        val open: Boolean get() = synchronized(lock) { kinds.any { end[it] == OPEN } }

        /**
         * Everything this cursor has not drained yet, kind by kind (in
         * [kinds]' order, the gyroscope first), to [sink]: kind, count,
         * timestamps, x/y/z interleaved. The arrays are this cursor's and
         * are reused by its next drain.
         */
        fun drain(sink: (kind: Int, n: Int, ts: LongArray, xyz: FloatArray) -> Unit) {
            synchronized(lock) {
                for (k in kinds) {
                    outN[k] = 0
                    val lane = lanes[k] ?: continue
                    val to = limit(k, lane)
                    val start = maxOf(pos[k], lane.oldest).coerceAtMost(to)
                    lost += start - pos[k]
                    pos[k] = to
                    val count = (to - start).toInt()
                    if (count <= 0) continue
                    var ts = outTs[k]
                    if (ts == null || ts.size < count) {
                        ts = LongArray(maxOf(count, 256)).also { outTs[k] = it }
                        outXyz[k] = FloatArray(3 * ts.size)
                    }
                    val xyz = outXyz[k]!!
                    var n = 0
                    for (i in start until to) {
                        val j = (i % capacity).toInt()
                        if (lane.ts[j] < from) continue
                        ts[n] = lane.ts[j]
                        xyz[3 * n] = lane.xyz[3 * j]
                        xyz[3 * n + 1] = lane.xyz[3 * j + 1]
                        xyz[3 * n + 2] = lane.xyz[3 * j + 2]
                        n++
                    }
                    outN[k] = n
                }
            }
            // outside the lock: a slow sink never holds up the sensors' thread
            for (k in kinds) {
                if (outN[k] > 0) sink(k, outN[k], outTs[k]!!, outXyz[k]!!)
            }
        }
    }

    companion object {
        /** Record kinds 1..4 ([ImuSource.KIND_GYRO] ... [ImuSource.KIND_ACCEL_UNCAL]). */
        const val KINDS = 4
        /** ~8 s at 1000 Hz, ~40 s at 200 Hz: past that, a stalled consumer loses the oldest samples. */
        const val MAX_SAMPLES = 8192
        private const val OPEN = Long.MAX_VALUE
    }
}
