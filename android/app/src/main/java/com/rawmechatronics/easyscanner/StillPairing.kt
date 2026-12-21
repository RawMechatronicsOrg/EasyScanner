package com.rawmechatronics.easyscanner

/**
 * Which JPEG is which shot's.
 *
 * A still gives two things on two paths: its result (the exposure is over,
 * with the sensor's timestamp) and, a little earlier or later, its JPEG. The
 * platform stamps the JPEG with the same sensor timestamp, and that is what
 * pairs them: by time, whatever the order they arrive in and however many
 * stills are on their way.
 *
 * A camera whose JPEGs do not carry that timestamp can only be paired by
 * order, and order is wrong as soon as one JPEG is late or lost — the
 * photograph of one pose would be stored under the next. So order is used
 * only where there is nothing to confuse: one still on its way, one JPEG
 * that arrived after it was asked for, and no JPEG of a shot that gave up
 * still owed. Where that does not hold the still gets no photograph and
 * fails, which the server sees; a wrong photograph it would not.
 *
 * Not thread-safe: the camera's thread owns it. No Android classes.
 *
 * @param strayNs how long after a shot ended without its JPEG that JPEG may
 *   still turn up.
 */
class StillPairing<S : Any, J : Any>(private val strayNs: Long) {
    private class Shot<S>(val shot: S, val submittedNs: Long) {
        var exposed = false
        var timestampNs = 0L
    }

    private class Early<J>(val jpeg: J, val timestampNs: Long, val arrivedNs: Long)

    /** Every still handed to the camera that has not ended, oldest first. */
    private val shots = ArrayList<Shot<S>>()

    /** JPEGs whose shot is not known yet, oldest first. */
    private val early = ArrayList<Early<J>>()

    /** Until then a JPEG may arrive that belongs to no shot still waiting. */
    private var strayUntilNs = Long.MIN_VALUE

    /** This camera's JPEGs carry their still's sensor timestamp (seen once, it holds). */
    var sameClock = false
        private set

    val inFlight: List<S> get() = shots.map { it.shot }

    /** The still was handed to the camera. */
    fun submitted(shot: S, nowNs: Long) {
        shots += Shot(shot, nowNs)
    }

    /** The still's exposure is over. Returns the pairs that are now known. */
    fun exposed(shot: S, timestampNs: Long, nowNs: Long): List<Pair<S, J>> {
        val s = shots.firstOrNull { it.shot === shot } ?: return emptyList()
        s.exposed = true
        s.timestampNs = timestampNs
        return pair(nowNs)
    }

    /** A JPEG arrived. Returns the pairs that are now known. */
    fun jpeg(jpeg: J, timestampNs: Long, nowNs: Long): List<Pair<S, J>> {
        early += Early(jpeg, timestampNs, nowNs)
        // a camera cannot have more stills on their way than this; older ones belong to shots that gave up
        while (early.size > MAX_EARLY) early.removeAt(0)
        return pair(nowNs)
    }

    /**
     * The shot ended without its photograph. With [imageMayCome] its JPEG may
     * still arrive (a timeout; a failure after the picture was taken): for a
     * while no JPEG is paired by order.
     */
    fun ended(shot: S, imageMayCome: Boolean, nowNs: Long) {
        if (!shots.removeAll { it.shot === shot }) return
        if (imageMayCome) strayUntilNs = maxOf(strayUntilNs, nowNs + strayNs)
    }

    /** The camera is gone: forgets everything and returns the stills that were on their way. */
    fun clear(): List<S> {
        val out = inFlight
        shots.clear()
        early.clear()
        strayUntilNs = Long.MIN_VALUE
        return out
    }

    private fun pair(nowNs: Long): List<Pair<S, J>> {
        val out = ArrayList<Pair<S, J>>()
        val byTime = early.iterator()
        while (byTime.hasNext()) {
            val j = byTime.next()
            // a camera that reports no timestamp at all pairs nothing by it
            if (j.timestampNs == 0L) continue
            val s = shots.firstOrNull { it.exposed && it.timestampNs == j.timestampNs } ?: continue
            byTime.remove()
            shots.remove(s)
            sameClock = true
            out += s.shot to j.jpeg
        }
        // a JPEG nobody claimed for this long is a shot's that gave up
        early.removeAll { nowNs - it.arrivedNs > strayNs }
        if (!sameClock) {
            val only = shots.singleOrNull()?.takeIf { it.exposed }
            if (only != null) {
                // asked for after the JPEG arrived: not its picture
                early.removeAll { it.arrivedNs < only.submittedNs }
                if (early.size == 1 && nowNs >= strayUntilNs) {
                    out += only.shot to early[0].jpeg
                    early.clear()
                    shots.clear()
                }
            }
        }
        return out
    }

    private companion object {
        const val MAX_EARLY = 4
    }
}
