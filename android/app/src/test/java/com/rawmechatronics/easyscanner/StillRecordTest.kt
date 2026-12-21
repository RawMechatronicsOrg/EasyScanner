package com.rawmechatronics.easyscanner

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.security.MessageDigest

/**
 * One still record ([StillRecord]) for a device capture's `stills.jsonl`
 * line and a stream's `STILL` (`docs/STREAM.md`: the line without `n` and
 * `file`, plus `error`), whichever camera took it.
 */
class StillRecordTest {
    private val jpeg = byteArrayOf(-1, -40, 9, 9, -1, -39)
    private val result = FilmFrame(218_388_412_345_678L, 1001, 4_000_000, 200, 16_500_000, 33_333_333, 2.22f, "2")
    private val calibration = JSONObject().put("fx", 3125.0).put("focus_diopters", 2.25).put("camera_id", "0")

    /** [o]'s keys but [without], each with its value as JSON text. */
    private fun keys(o: JSONObject, vararg without: String): Map<String, String> =
        o.keys().asSequence().filter { it !in without }.associateWith { k -> o.get(k).toString() }

    @Test
    fun aCapturesLineIsTheStillMessageWithoutNFileAndError() {
        val r = StillRecord.of("p0007", Still(jpeg, result.tsNs, 4080, 3060, result, "s3", "order"), calibration)
        val line = JSONObject(r.line(1))
        val still = JSONObject(r.json())
        assertEquals(keys(line, "n", "file"), keys(still, "error"))
        assertTrue(still.isNull("error"))
        assertEquals(1, line.getInt("n"))
        assertEquals("still_0001.jpg", line.getString("file"))
        // what it holds: the result's values, how it was paired, the calibration at its focus
        assertEquals("p0007", still.getString("id"))
        assertEquals(218_388_412_345_678L, still.getLong("ts_ns"))
        assertEquals(6, still.getInt("bytes"))
        assertEquals(MessageDigest.getInstance("SHA-256").digest(jpeg).joinToString("") { "%02x".format(it) }, still.getString("sha256"))
        assertEquals("2.22", still.get("focus_diopters").toString())
        assertEquals("order", still.getString("paired"))
        assertTrue(still.getBoolean("same_request"))
        assertEquals(3125.0, still.getJSONObject("intrinsics").getDouble("fx"), 0.0)
    }

    @Test
    fun theScanCamerasStillAndTheHostedOnesAreRecordedAlike() {
        val scan = StillRecord.of("p1", Still(jpeg, result.tsNs, 4080, 3060, result, "s1", "timestamp"), calibration).json()
        val hosted = StillRecord.of(
            "p1", HostedFrame(result.tsNs, result.exposureNs, result.iso, result.focusDiopters, result.physicalId), jpeg, 4080, 3060, "timestamp", calibration,
        ).json()
        assertEquals(keys(JSONObject(scan)), keys(JSONObject(hosted)))
    }

    @Test
    fun theCalibrationGoesOnlyWhereItHoldsAndAFailedStillHasNoJpegsValues() {
        // a focus 0.5 dpt from the calibration's: not its intrinsics; no result at all: none either
        val far = StillRecord.of(null, Still(jpeg, 5L, 4, 3, result.copy(focusDiopters = 2.75f), paired = "timestamp"), calibration)
        assertFalse(JSONObject(far.line(2)).has("intrinsics"))
        val bare = JSONObject(StillRecord.of(null, Still(jpeg, 5L, 4, 3), calibration).json())
        assertFalse(bare.has("intrinsics"))
        for (k in listOf("exposure_ns", "iso", "focus_diopters", "physical_id", "paired", "id")) assertTrue(k, bare.isNull(k))

        val failed = JSONObject(StillRecord.failed("p0008", "capture failed (reason 0)").json())
        assertEquals("p0008", failed.getString("id"))
        assertEquals("capture failed (reason 0)", failed.getString("error"))
        for (k in listOf("ts_ns", "w", "h", "bytes", "sha256", "paired")) assertTrue(k, failed.isNull(k))
        assertTrue(failed.getBoolean("same_request"))
        // exposed, then failed: the exposure's time and values are known
        val exposed = JSONObject(StillRecord.failed("p0009", "no JPEG", HostedFrame(777L, 1_000_000L, 100, 1.5f)).json())
        assertEquals(777L, exposed.getLong("ts_ns"))
        assertEquals(100, exposed.getInt("iso"))
        assertTrue(exposed.isNull("bytes"))
    }
}
