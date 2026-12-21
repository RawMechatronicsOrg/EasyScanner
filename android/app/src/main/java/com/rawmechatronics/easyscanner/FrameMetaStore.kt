package com.rawmechatronics.easyscanner

/**
 * What the camera reported of one analysis frame, as the engine takes it
 * (`nativeProcess`, the engine's `FrameMeta`): `SENSOR_EXPOSURE_TIME`,
 * `SENSOR_ROLLING_SHUTTER_SKEW` and `SENSOR_FRAME_DURATION`, ns, each −1 when
 * not reported.
 */
data class FrameMeta(val exposureNs: Long, val skewNs: Long, val durationNs: Long) {
    companion object {
        /** Nothing reported: the engine runs the frame on its timestamp alone, as before there was any. */
        val NONE = FrameMeta(-1L, -1L, -1L)

        /** The values of a frame's record ([filmFrame], the one a film's sidecar lists). */
        fun of(f: FilmFrame) = FrameMeta(f.exposureNs ?: -1L, f.skewNs ?: -1L, f.durationNs ?: -1L)
    }
}

/**
 * The analysis frames' capture results, for the phone's engine
 * ([FrameProcessor]): the camera's thread [add]s the result of every request
 * that feeds the analysis stream ([CameraController]: the repeating one's,
 * and a still's), and the processing thread asks for the frame it holds
 * ([forFrame], by the `Image`'s timestamp, its request's `SENSOR_TIMESTAMP`).
 *
 * A result can come after its image. The frame then gets the newest
 * result's values rather than none: exposure and skew change slowly under
 * auto-exposure (the skew not at all within a sensor mode), while frames
 * that alternate between metadata and none alternate the gyroscope's frame
 * time, and at every change the engine forgets its calibration pairs and
 * puts aside a calibration solved on the other kind. So a frame gets none
 * ([FrameMeta.NONE]) only before the first result ever came.
 *
 * Results are kept [keepNs] behind the newest one added (the images the
 * reader dropped never ask for theirs); the newest is kept for good.
 * Thread-safe; no Android classes.
 */
class FrameMetaStore(private val keepNs: Long = KEEP_NS) {
    private val lock = Any()
    /** By `SENSOR_TIMESTAMP`. */
    private val results = FrameResults()
    /** The result added last: what a frame whose own has not come gets. */
    private var latest: FilmFrame? = null

    /** One request's capture result (camera thread). */
    fun add(f: FilmFrame): Unit = synchronized(lock) {
        results.add(f.tsNs, f)
        latest = f
        results.forgetBefore(f.tsNs - keepNs)
    }

    /**
     * What the engine gets with the frame exposed at [tsNs]: its own
     * result's values (at its timestamp, or [MATCH_NS] off for a rounding on
     * the way), else the newest result's, else [FrameMeta.NONE].
     */
    fun forFrame(tsNs: Long): FrameMeta = synchronized(lock) {
        val f = results.nearest(tsNs, MATCH_NS) ?: latest
        if (f == null) FrameMeta.NONE else FrameMeta.of(f)
    }

    /** The results held. */
    val size: Int get() = synchronized(lock) { results.size }

    companion object {
        /** How far apart an image's timestamp and its result's `SENSOR_TIMESTAMP` may be. */
        const val MATCH_NS = 1_000L
        /** Results are kept this long behind the newest added. */
        const val KEEP_NS = 1_000_000_000L
    }
}
