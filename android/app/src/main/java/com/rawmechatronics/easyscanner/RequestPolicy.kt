package com.rawmechatronics.easyscanner

import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureRequest
import android.util.Range

/**
 * What every capture request of both camera drivers carries, the scan
 * screen's ([CameraController]) and the hosted mode's ([HostedCamera2]),
 * whatever else each sets (`docs/SENSOR_HEAD.md`, "What SensorHead owns"):
 *
 * - auto control, under which each driver sets its own exposure and focus;
 * - the frame rate pinned: auto exposure is held to [fpsRange] of the rate
 *   asked for. Metering too: an auto exposure free to lengthen the frames in
 *   the dark slows every frame an autofocus run steps through, and a hosted
 *   lock ran out of its 4 s so; pinned, it raises the sensitivity instead. A
 *   request with auto exposure off is timed by its frame duration, and the
 *   range is ignored;
 * - the lens's geometry, which the calibration describes: optical and video
 *   stabilisation and distortion correction off, where the camera can turn
 *   each off;
 * - a still's JPEG ([jpeg]): sensor-native, the orientation the intrinsics
 *   are in (the host turns it by `sensor_orientation`), at quality 95.
 *
 * The keys go into a [Sink], so the choices are tested on the JVM; on the
 * phone the sink is the request's builder ([CaptureRequestSink]).
 */
class RequestPolicy(
    /** The camera can turn optical stabilisation off. */
    private val oisOff: Boolean,
    /** The camera can turn video stabilisation off. */
    private val stabilizationOff: Boolean,
    /** The camera can turn distortion correction off. */
    private val distortionOff: Boolean,
    /** The camera's `CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES`. */
    private val fpsRanges: List<IntRange>,
) {
    /** The request keys the policy sets. */
    enum class Key {
        CONTROL_MODE, AE_TARGET_FPS_RANGE, OPTICAL_STABILIZATION_MODE, VIDEO_STABILIZATION_MODE, DISTORTION_CORRECTION_MODE,
        JPEG_ORIENTATION, JPEG_QUALITY,
    }

    /** Where the keys go. Values: a mode as Camera2's [CameraMetadata] constant, the fps range as an [IntRange], the JPEG's as Ints. */
    fun interface Sink {
        fun set(key: Key, value: Any)
    }

    /** The keys of every request, at [fps] frames a second. */
    fun frame(sink: Sink, fps: Int) {
        sink.set(Key.CONTROL_MODE, CameraMetadata.CONTROL_MODE_AUTO)
        fpsRange(fpsRanges, fps)?.let { sink.set(Key.AE_TARGET_FPS_RANGE, it) }
        if (oisOff) sink.set(Key.OPTICAL_STABILIZATION_MODE, CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_OFF)
        if (stabilizationOff) sink.set(Key.VIDEO_STABILIZATION_MODE, CameraMetadata.CONTROL_VIDEO_STABILIZATION_MODE_OFF)
        if (distortionOff) sink.set(Key.DISTORTION_CORRECTION_MODE, CameraMetadata.DISTORTION_CORRECTION_MODE_OFF)
    }

    companion object {
        const val JPEG_QUALITY = 95

        /** The keys of a still's JPEG: no rotation, quality [JPEG_QUALITY]. */
        fun jpeg(sink: Sink) {
            sink.set(Key.JPEG_ORIENTATION, 0)
            sink.set(Key.JPEG_QUALITY, JPEG_QUALITY)
        }

        /**
         * The range auto exposure is held to for [fps]: of the ranges up to
         * exactly fps the one with the highest floor (`[fps, fps]` when
         * offered), else the lowest that reaches fps, else the fastest; null
         * when the camera offers none.
         */
        fun fpsRange(ranges: List<IntRange>, fps: Int): IntRange? =
            ranges.filter { it.last == fps }.maxByOrNull { it.first }
                ?: ranges.filter { it.last >= fps }.minWithOrNull(compareBy({ it.last }, { -it.first }))
                ?: ranges.maxByOrNull { it.last }

        fun of(info: CameraInfo) = RequestPolicy(
            info.hasOisOff, info.hasStabilizationOff, info.hasDistortionOff, info.fpsRanges.map { it.lower..it.upper },
        )
    }
}

/** A capture request's builder as a policy's [RequestPolicy.Sink]. */
class CaptureRequestSink(private val b: CaptureRequest.Builder) : RequestPolicy.Sink {
    override fun set(key: RequestPolicy.Key, value: Any) {
        when (key) {
            RequestPolicy.Key.CONTROL_MODE -> b.set(CaptureRequest.CONTROL_MODE, value as Int)
            RequestPolicy.Key.AE_TARGET_FPS_RANGE -> (value as IntRange).let { b.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, Range(it.first, it.last)) }
            RequestPolicy.Key.OPTICAL_STABILIZATION_MODE -> b.set(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE, value as Int)
            RequestPolicy.Key.VIDEO_STABILIZATION_MODE -> b.set(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE, value as Int)
            RequestPolicy.Key.DISTORTION_CORRECTION_MODE -> b.set(CaptureRequest.DISTORTION_CORRECTION_MODE, value as Int)
            RequestPolicy.Key.JPEG_ORIENTATION -> b.set(CaptureRequest.JPEG_ORIENTATION, value as Int)
            RequestPolicy.Key.JPEG_QUALITY -> b.set(CaptureRequest.JPEG_QUALITY, (value as Int).toByte())
        }
    }
}
