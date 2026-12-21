package com.rawmechatronics.easyscanner

import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraMetadata
import android.media.MediaFormat
import org.json.JSONObject

/**
 * The camera block of the scan camera's film, one builder for the two that
 * film it: a device capture's `capture.json` ([DeviceCapture];
 * `docs/CAPTURE.md`, "capture.json") and a phone-led stream's `HELLO`
 * ([PhoneLed]; `docs/STREAM.md`, "HELLO"). Both take the geometry from a
 * capture result of the film ([CaptureFilm.latest]), which gives the crop
 * and the modes in force, and `video_color` from the encoder's output format
 * (`docs/SENSOR_HEAD.md`, `CameraBlock`, R2).
 *
 * [spec] is the film as set up, with the geometry the characteristics alone
 * give; [json] adds what the running film says. Nothing here but [scan] and
 * [json] (chars, film) touches Android, so the rest runs in JVM tests.
 */
class CameraBlock(
    val spec: FilmSpec,
    /** The app's calibration of this camera ([HostedCalibration.block]); null when there is none. */
    private val intrinsics: JSONObject?,
    /** The film's focus: the locked one, 0 on a lens that does not move, null while autofocus runs. */
    private val focus: Double?,
    private val autoExposure: Boolean,
    /** The film is on the monotonic clock (Android 12, a REALTIME camera; `docs/CAPTURE.md`, "Android 12"). */
    private val monotonic: Boolean,
    /** `chunk_s`, in place of [spec]'s; null in a stream's `HELLO`: the host cuts the chunks. */
    private val chunkS: Double?,
) {
    /**
     * The block with [geometry], as [cameraGeometry] gives it from a capture
     * result of the film (null: the characteristics' alone, without the crop
     * and the modes), and [color] as the encoder's output format says
     * ([CaptureFiles.videoColor]; null: absent).
     */
    fun json(geometry: CameraGeometry?, color: JSONObject?): JSONObject {
        val s = spec.copy(chunkS = chunkS ?: 0.0, geometry = geometry ?: spec.geometry)
        val c = CaptureFiles.camera(s, HostedCalibration.at(intrinsics, focus), monotonic, autoExposure, focus != null, color)
        if (chunkS == null) c.put("chunk_s", JSONObject.NULL)
        return c
    }

    /** The block as [film] is now: the geometry from its newest capture result, the colour from its encoder's output format. */
    fun json(chars: CameraCharacteristics, film: CaptureFilm?): JSONObject =
        json(film?.latest?.let { cameraGeometry(chars, it) }, film?.encoder?.outputFormat?.let(::color))

    companion object {
        /** How long a phone-led `HELLO` waits for the film's first capture result and the encoder's format. */
        const val HELLO_WAIT_MS = 1000L

        /**
         * The scan camera's film as [st] and the encoder's [setup] make it, on
         * [info]'s camera; [chunkS] null for a stream.
         */
        fun scan(
            info: CameraInfo, chars: CameraCharacteristics, st: AppSettings, setup: FilmEncoder.Setup,
            keyFrameIntervalS: Int, chunkS: Double?, monotonic: Boolean, intrinsics: JSONObject?,
        ): CameraBlock {
            val autoExposure = !(st.manualExposure && info.manualSensor)
            val focus: Double? = when {
                !info.manualFocus -> 0.0
                st.manualFocus -> st.focusDiopters.coerceIn(0f, info.maxDiopters).toDouble()
                else -> null
            }
            val spec = spec(
                info, chars, setup, st.targetFps, keyFrameIntervalS, chunkS ?: 0.0,
                exposureNs = if (autoExposure) 0L else (st.exposureUs * 1000L).let { e -> info.exposureRangeNs?.clamp(e) ?: e },
                iso = if (autoExposure) 0 else info.isoRange?.clamp(st.iso) ?: st.iso,
                focusDiopters = focus ?: 0.0,
                geometry = cameraGeometry(chars, null),
            )
            return CameraBlock(spec, intrinsics, focus, autoExposure, monotonic, chunkS)
        }

        /**
         * A film of [info]'s camera as the encoder's [setup] makes it, for
         * both drivers ([scan]; hosted mode's recordings and streams, whose
         * [geometry] comes from a fresh capture result of the session with
         * the encoder): the camera, its clock, its active array and its
         * optical stabilisation from the camera; [exposureNs], [iso] and
         * [focusDiopters] as the film is shot.
         */
        fun spec(
            info: CameraInfo, chars: CameraCharacteristics, setup: FilmEncoder.Setup, fps: Int, keyFrameIntervalS: Int, chunkS: Double,
            exposureNs: Long, iso: Int, focusDiopters: Double, geometry: CameraGeometry?,
        ): FilmSpec {
            val active = chars.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)
            val ois = (chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION) ?: IntArray(0))
                .any { it == CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_ON }
            return FilmSpec(
                cameraId = info.id, timestampSource = SensorClock.timestampSource(info.timestampRealtime),
                activeArray = (active?.width() ?: 0) to (active?.height() ?: 0),
                size = setup.size, fps = fps, codec = setup.codec, encoder = setup.encoder, bitrate = setup.bitrate,
                bitrateMode = setup.bitrateMode, quality = setup.quality, keyFrameIntervalS = keyFrameIntervalS,
                chunkS = chunkS, sensorOrientation = info.sensorOrientation,
                exposureNs = exposureNs, iso = iso, focusDiopters = focusDiopters,
                // on unless the camera can switch it off, where the camera has it at all
                ois = !info.hasOisOff && ois,
                geometry = geometry,
            )
        }

        /** `video_color` from the encoder's output format ([CaptureFiles.videoColor]). */
        fun color(fmt: MediaFormat): JSONObject {
            fun int(key: String) = if (fmt.containsKey(key)) fmt.getInteger(key) else null
            return CaptureFiles.videoColor(int(MediaFormat.KEY_COLOR_RANGE), int(MediaFormat.KEY_COLOR_STANDARD))
        }

        /**
         * Waits up to [ms] for [ready], polling; returns at once when [gone]
         * (the film was refused or broke). True: [ready].
         */
        fun await(ms: Long, ready: () -> Boolean, gone: () -> Boolean = { false }): Boolean {
            val until = System.nanoTime() + ms * 1_000_000L
            while (true) {
                if (ready()) return true
                if (gone() || System.nanoTime() >= until) return false
                Thread.sleep(POLL_MS)
            }
        }

        /** [film]'s first capture result and its encoder's format, waited for up to [ms]; true once both are there. */
        fun awaitFilm(film: CaptureFilm, ms: Long): Boolean = await(
            ms,
            ready = { film.latest != null && film.encoder.outputFormat != null },
            gone = { film.refusal != null || film.encoder.failure != null },
        )

        private const val POLL_MS = 10L
    }
}
