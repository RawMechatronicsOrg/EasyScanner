package com.rawmechatronics.easyscanner

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.concurrent.atomic.AtomicReference

/**
 * The one camera block of the scan camera's film ([CameraBlock];
 * `docs/SENSOR_HEAD.md`, R2): a phone-led `HELLO` made once the film has its
 * first capture result says the crop and the modes in force and the
 * encoder's colour, as a device capture's `capture.json` does.
 */
class CameraBlockTest {
    private val spec = FilmSpec(
        cameraId = "0", timestampSource = "realtime", activeArray = 4080 to 3060, size = 1440 to 1080, fps = 30,
        codec = "video/hevc", encoder = "c2.exynos.hevc.encoder", bitrate = 20_000_000, bitrateMode = "vbr", quality = null,
        keyFrameIntervalS = 1, chunkS = 0.0, sensorOrientation = 90, exposureNs = 0, iso = 0, focusDiopters = 2.5, ois = false,
        geometry = geometry(null, null, null),
    )

    /** The A23's geometry as [cameraGeometry] gives it: the characteristics', and the crop and the modes from a result. */
    private fun geometry(crop: List<Int>?, distortion: String?, stabilization: String?) = CameraGeometry(
        calibration = null, distortion = null, poseRotation = null, poseTranslation = null, poseReference = null,
        pixelArray = 4080 to 3060, preCorrectionActiveArray = listOf(0, 0, 4080, 3060), activeArrayRect = listOf(0, 0, 4080, 3060),
        physicalSizeMm = 5.6f to 4.2f, cropRegion = crop, distortionCorrection = distortion, videoStabilization = stabilization,
    )

    private val fresh = geometry(listOf(0, 0, 4080, 3060), "off", "off")

    @Test
    fun aHelloMadeAfterAResultHasTheCropAndTheModes() {
        val hello = CameraBlock(spec, null, focus = 2.5, autoExposure = true, monotonic = false, chunkS = null)
        // the film's first capture result and the encoder's format come on their own threads, after the HELLO began
        val latest = AtomicReference<CameraGeometry?>()
        val format = AtomicReference<JSONObject?>()
        Thread {
            Thread.sleep(100)
            latest.set(fresh)
            format.set(CaptureFiles.videoColor(2, 1))
        }.start()
        assertTrue(CameraBlock.await(CameraBlock.HELLO_WAIT_MS, ready = { latest.get() != null && format.get() != null }))
        val c = hello.json(latest.get(), format.get())
        val g = c.getJSONObject("geometry")
        assertEquals(listOf(0, 0, 4080, 3060), (0 until 4).map { g.getJSONArray("crop_region").getInt(it) })
        assertEquals("off", g.getString("distortion_correction"))
        assertEquals("off", g.getString("video_stabilization"))
        assertEquals("limited", c.getJSONObject("video_color").getString("range"))
        assertEquals("bt709", c.getJSONObject("video_color").getString("standard"))
        // a stream's: the host cuts the chunks
        assertTrue(c.isNull("chunk_s"))
        assertTrue(c.isNull("exposure_ns"))
        assertEquals(2.5, c.getDouble("focus_diopters"), 0.0)

        // what the HELLO had before (R2): no result, no crop, no modes, no colour
        val before = hello.json(null, null)
        assertTrue(before.getJSONObject("geometry").isNull("crop_region"))
        assertTrue(before.getJSONObject("geometry").isNull("distortion_correction"))
        assertTrue(before.getJSONObject("geometry").isNull("video_stabilization"))
        assertFalse(before.has("video_color"))
    }

    @Test
    fun theCapturesBlockIsTheHellosWithItsChunks() {
        val hello = CameraBlock(spec, null, focus = 2.5, autoExposure = true, monotonic = false, chunkS = null).json(fresh, CaptureFiles.videoColor(2, 1))
        val capture = CameraBlock(spec, null, focus = 2.5, autoExposure = true, monotonic = false, chunkS = 5.0).json(fresh, CaptureFiles.videoColor(2, 1))
        assertEquals(5.0, capture.getDouble("chunk_s"), 0.0)
        capture.put("chunk_s", JSONObject.NULL)
        assertEquals(capture.toString(), hello.toString())
    }

    @Test
    fun aHelloGoesWithoutTheResultAfterTheWaitOrAtOnceOnARefusedFilm() {
        val t0 = System.nanoTime()
        assertFalse(CameraBlock.await(150, ready = { false }))
        assertTrue((System.nanoTime() - t0) / 1_000_000 >= 150)
        val t1 = System.nanoTime()
        assertFalse(CameraBlock.await(CameraBlock.HELLO_WAIT_MS, ready = { false }, gone = { true }))
        assertTrue((System.nanoTime() - t1) / 1_000_000 < 100)
    }
}
