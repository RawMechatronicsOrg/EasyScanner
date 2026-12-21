package com.rawmechatronics.easyscanner

/**
 * Where a capture result of the scan camera goes (`docs/SENSOR_HEAD.md`,
 * 2.1): the result of each request that fed the analysis stream or the film
 * becomes one record ([record], [filmFrame]), made once, for every sink of
 * it: the phone's engine ([engine], its [FrameMetaStore]), the film the
 * request fed (its sidecars, or a stream's pairing), and for a still's
 * request the still's pairing ([StillShots]). A still's request feeds the
 * analysis stream and the film too: its frame goes to them like any other.
 *
 * The camera's thread. No Android classes: [R] is the camera's result type.
 */
class ResultTap<R : Any>(
    private val record: (R) -> FilmFrame?,
    private val engine: ((FilmFrame) -> Unit)?,
    private val stills: StillShots,
) {
    /**
     * [result] of a request that fed [film] (null: no film; it hears the
     * record, or null when the result has none) and, for a still's request,
     * [shot]. Returns the record.
     */
    fun result(result: R, film: ((FilmFrame?) -> Unit)?, shot: StillShots.Shot? = null, nowNs: Long = 0L): FilmFrame? {
        val f = record(result)
        f?.let { engine?.invoke(it) }
        film?.invoke(f)
        if (shot != null) stills.exposed(shot, f, nowNs)
        return f
    }
}
