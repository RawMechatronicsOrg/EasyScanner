package com.rawmechatronics.highspeedprobe

import android.content.Intent
import org.json.JSONObject

/** What a run is to do: the extras of `am start`, each with its default. */
class Ask(
    /** The files' name. */
    val name: String,
    val seconds: Int,
    /** An ordinary session instead of the high-speed one, to compare with. */
    val ordinary: Boolean,
    /** Where the pictures go: `film`, `screen`, `both`, or `texture`: the film and a texture that the screen is drawn from. */
    val into: String,
    /** The request as the template makes it, with the frame rate's range alone. */
    val bare: Boolean,
    val width: Int,
    val height: Int,
    val fps: Int,
    /** The lower end of the frame rate's range; equal to [fps]: a fixed rate. */
    val fpsMin: Int,
    /** Auto exposure's compensation, in the camera's steps. */
    val aeCompensation: Int,
    /** Auto exposure and white balance are locked after this many results; 0: never. */
    val lockAfter: Int,
    /** Exposure by hand from the first frame, ns; 0: auto exposure. */
    val exposureNs: Long,
    val iso: Int,
    /** `continuous`; `trigger`: one autofocus run after 30 results; `hand`: [focusDiopters]. */
    val af: String,
    val focusDiopters: Float,
    val bitRate: Int,
    /** Seconds between key frames; 0: every frame is one. */
    val keyFrameS: Int,
) {
    fun json(): JSONObject = JSONObject()
        .put("name", name).put("seconds", seconds).put("ordinary", ordinary).put("into", into).put("bare", bare)
        .put("width", width).put("height", height).put("fps", fps).put("fps_min", fpsMin)
        .put("ae_compensation", aeCompensation).put("lock_after", lockAfter)
        .put("exposure_ns", exposureNs).put("iso", iso)
        .put("af", af).put("focus_diopters", focusDiopters.toDouble())
        .put("bit_rate", bitRate).put("key_frame_s", keyFrameS)

    companion object {
        fun of(i: Intent): Ask {
            val fps = i.getIntExtra("fps", 120)
            return Ask(
                name = (i.getStringExtra("name") ?: "run").filter { it.isLetterOrDigit() || it in "-_" },
                seconds = i.getIntExtra("seconds", 2).coerceIn(1, 20),
                ordinary = i.getBooleanExtra("ordinary", false),
                into = i.getStringExtra("into") ?: "both",
                bare = i.getBooleanExtra("bare", false),
                width = i.getIntExtra("width", 1280),
                height = i.getIntExtra("height", 720),
                fps = fps,
                fpsMin = i.getIntExtra("fps_min", fps),
                aeCompensation = i.getIntExtra("ae_compensation", 0),
                lockAfter = i.getIntExtra("lock_after", 0),
                exposureNs = i.getLongExtra("exposure_ns", 0),
                iso = i.getIntExtra("iso", 400),
                af = i.getStringExtra("af") ?: "continuous",
                focusDiopters = i.getFloatExtra("focus_diopters", 0f),
                bitRate = i.getIntExtra("bit_rate", 40_000_000),
                keyFrameS = i.getIntExtra("key_frame_s", 1),
            )
        }
    }
}
