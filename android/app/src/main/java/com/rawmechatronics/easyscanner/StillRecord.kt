package com.rawmechatronics.easyscanner

import org.json.JSONObject
import java.security.MessageDigest

/**
 * One still's record, made once for each way a still leaves the phone: a
 * device capture's `stills.jsonl` line ([capture], [line]; `docs/CAPTURE.md`,
 * "Stills") and a stream's `STILL` object ([json]; `docs/STREAM.md`,
 * "STILL"), which is that line without `n` and `file`, plus `error`. The
 * scan camera's stills ([Still]) and the hosted camera's ([HostedFrame]) are
 * recorded alike: the capture result's values, how the JPEG was paired with
 * it, and the app's calibration where it holds at the still's focus.
 */
class StillRecord private constructor(
    /** The name the still was asked for under; null when none. */
    val id: String?,
    /** The exposure's `SENSOR_TIMESTAMP`; null for a still that failed before its exposure. */
    val tsNs: Long?,
    val w: Int?,
    val h: Int?,
    val bytes: Int?,
    val sha256: String?,
    val exposureNs: Long?,
    val iso: Int?,
    /** Finite, or null. */
    val focusDiopters: Float?,
    val physicalId: String?,
    /** `timestamp` or `order`; null when not known. */
    val paired: String?,
    val sameRequest: Boolean,
    /** The app's calibration where it holds at the still's focus; null: absent. */
    val intrinsics: JSONObject?,
    /** Why the still failed; null when it did not. */
    val error: String?,
) {
    /** Still [n] of a device capture: its line is [CaptureFiles.stillLine] of it, its JPEG [CaptureStill.file]. A still that failed has none. */
    fun capture(n: Int): CaptureStill {
        check(error == null) { "a still that failed has no line: $error" }
        return CaptureStill(
            n = n, tsNs = checkNotNull(tsNs), w = checkNotNull(w), h = checkNotNull(h), bytes = checkNotNull(bytes).toLong(),
            sha256 = checkNotNull(sha256), exposureNs = exposureNs, iso = iso, focusDiopters = focusDiopters,
            physicalId = physicalId, paired = paired, sameRequest = sameRequest, id = id, intrinsics = intrinsics,
        )
    }

    /** The `stills.jsonl` line of still [n], with its `\n`. */
    fun line(n: Int): String = CaptureFiles.stillLine(capture(n))

    /** The `STILL` object. */
    fun json(): String {
        fun or(v: Any?): Any = v ?: JSONObject.NULL
        val o = JSONObject().put("id", or(id))
            .put("ts_ns", or(tsNs))
            .put("w", or(w))
            .put("h", or(h))
            .put("bytes", or(bytes))
            .put("sha256", or(sha256))
            .put("exposure_ns", or(exposureNs))
            .put("iso", or(iso))
            // the float as the line writes it (2.22, not 2.2200000286102295)
            .put("focus_diopters", or(focusDiopters?.toString()?.toDouble()))
            .put("physical_id", or(physicalId))
            .put("paired", or(paired))
            .put("same_request", sameRequest)
            .put("error", or(error))
        if (intrinsics != null) o.put("intrinsics", intrinsics)
        return o.toString()
    }

    companion object {
        /**
         * A still with its JPEG: [tsNs] and the values after it are its
         * capture result's, null where it reported nothing. [calibration]:
         * the app's (`HostedCalibration.block`), kept only where it holds at
         * the still's focus.
         */
        fun taken(
            id: String?, jpeg: ByteArray, w: Int, h: Int, tsNs: Long?, exposureNs: Long?, iso: Int?, focusDiopters: Float?,
            physicalId: String?, paired: String?, sameRequest: Boolean, calibration: JSONObject?,
        ): StillRecord {
            val focus = focusDiopters?.takeIf { it.isFinite() }
            return StillRecord(
                id, tsNs, w, h, jpeg.size, sha256(jpeg), exposureNs, iso, focus, physicalId, paired, sameRequest,
                HostedCalibration.at(calibration, focus?.toDouble()), null,
            )
        }

        /** The scan camera's still, taken in one request with the film's and the analysis stream's frame of its time. */
        fun of(id: String?, s: Still, calibration: JSONObject?): StillRecord {
            val r = s.result
            return taken(id, s.jpeg, s.width, s.height, s.timestampNs, r?.exposureNs, r?.iso, r?.focusDiopters, r?.physicalId, s.paired, true, calibration)
        }

        /** The hosted camera's still for a stream ([HostedFrame]: its exposure; null when none came), in one request with a film frame. */
        fun of(id: String?, f: HostedFrame?, jpeg: ByteArray, w: Int, h: Int, paired: String?, calibration: JSONObject?): StillRecord =
            taken(id, jpeg, w, h, f?.sensorTimestampNs, f?.exposureNs, f?.iso, f?.focusDiopters, f?.physicalCameraId, paired, true, calibration)

        /** A still that failed with [why]; [f]: its exposure, when that happened. */
        fun failed(id: String, why: String, f: HostedFrame? = null): StillRecord = StillRecord(
            id, f?.sensorTimestampNs, null, null, null, null, f?.exposureNs, f?.iso, f?.focusDiopters?.takeIf { it.isFinite() },
            f?.physicalCameraId, null, true, null, why,
        )

        /** Lower-case hex. */
        fun sha256(b: ByteArray): String = MessageDigest.getInstance("SHA-256").digest(b).joinToString("") { "%02x".format(it) }
    }
}
