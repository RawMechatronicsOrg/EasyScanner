package com.rawmechatronics.easyscanner

import android.app.Activity
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.media.ExifInterface
import android.os.Build
import android.util.LruCache
import android.view.Surface
import org.json.JSONObject
import java.io.File
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.roundToInt

/** Decoding a session's photographs for the viewer, turned upright. */
object Photos {
    /**
     * Clockwise degrees that stand each photo of a session upright. The
     * JPEGs keep the raw sensor orientation (`JPEG_ORIENTATION` 0, so their
     * EXIF tag says "normal"), and nothing in the session records how the
     * phone was held: the scanner follows the phone through both landscapes,
     * and older sessions were taken in portrait.
     *
     * The photo's own pose says it. The board lies face up under the object
     * (the scan is Z up over it), so the board's +Z in the camera frame is the
     * world's up; projected into the image it points to the photo's top, and
     * the quarter turn that brings it there is the photo's. That holds per
     * photo (a phone turned over mid-scan included) and is independent of the
     * screen now: the screen follows the phone, so world-up on a photo is
     * screen-up whichever way the phone is held while viewing.
     */
    class Orientation(private val byName: Map<String, Int>, private val fallback: Int) {
        fun degrees(photo: File): Int = byName[photo.name] ?: fallback
    }

    /**
     * The order: an EXIF turn when the camera wrote one (a HAL that rotates
     * by itself); else each photo's pose ([uprightTurn]); photos looking
     * straight down, whose pose says nothing, take the session's most common
     * turn; a session without usable poses falls back to the sensor
     * orientation against the screen's [displayDegrees] — the guess that
     * the photos were taken holding the phone the way it is held now.
     */
    fun orientation(context: Context, dir: File, photos: List<File>, displayDegrees: Int): Orientation {
        val exif = photos.firstOrNull()?.let { runCatching { ExifInterface(it.absolutePath) }.getOrNull() }
        when (exif?.getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_UNDEFINED)) {
            ExifInterface.ORIENTATION_ROTATE_90 -> return Orientation(emptyMap(), 90)
            ExifInterface.ORIENTATION_ROTATE_180 -> return Orientation(emptyMap(), 180)
            ExifInterface.ORIENTATION_ROTATE_270 -> return Orientation(emptyMap(), 270)
        }
        val byName = poseTurns(File(dir, "photos.jsonl"))
        val fallback = majority(byName.values) ?: displayTurn(sensorOrientation(context, dir), displayDegrees)
        return Orientation(byName, fallback)
    }

    /** The photo name → turn of every row of `photos.jsonl` whose pose tells it. */
    private fun poseTurns(rows: File): Map<String, Int> {
        if (!rows.isFile) return emptyMap()
        val out = HashMap<String, Int>()
        runCatching {
            rows.forEachLine { line ->
                if (line.isBlank()) return@forEachLine
                runCatching {
                    val row = JSONObject(line)
                    val q = row.getJSONObject("pose").getJSONArray("q_wxyz")
                    val turn = uprightTurn(q.getDouble(0), q.getDouble(1), q.getDouble(2), q.getDouble(3))
                    if (turn != null) out[row.getString("file").substringAfterLast('/')] = turn
                }
            }
        }
        return out
    }

    /**
     * The quarter turn (clockwise degrees) that stands up a photo whose
     * board→camera rotation is the unit quaternion [w] [x] [y] [z]; null when
     * the camera looks within ~15° of straight down (or up), where the up
     * direction's image projection is too short to trust. The board's +Z in
     * the camera frame is the rotation matrix's third column; its image
     * direction (x right, y down) is (R02, R12).
     */
    fun uprightTurn(w: Double, x: Double, y: Double, z: Double): Int? {
        val ux = 2 * (x * z + w * y)
        val uy = 2 * (y * z - w * x)
        if (hypot(ux, uy) < MIN_TILT) return null
        // screen angles grow clockwise (y down); the top is at -90°
        val turn = -90.0 - Math.toDegrees(atan2(uy, ux))
        return ((turn / 90.0).roundToInt() * 90 % 360 + 360) % 360
    }

    /**
     * The turn that shows a back camera's raw frame upright on a screen at
     * [displayDegrees] (`Surface.ROTATION_*` in degrees), as a viewfinder
     * does: the sensor's orientation against the screen's.
     */
    fun displayTurn(sensorOrientation: Int, displayDegrees: Int): Int = ((sensorOrientation - displayDegrees) % 360 + 360) % 360

    /** The most common turn; ties go to the smaller angle so the answer does not depend on map order. */
    fun majority(turns: Collection<Int>): Int? =
        turns.groupingBy { it }.eachCount().entries.maxWithOrNull(compareBy<Map.Entry<Int, Int>> { it.value }.thenByDescending { it.key })?.key

    /** "07 / 27": the position zero-padded to the total's width (at least two digits), as the portal numbers its steps. */
    fun counter(index: Int, total: Int): String {
        val w = maxOf(2, total.toString().length)
        return "${(index + 1).toString().padStart(w, '0')} / ${total.toString().padStart(w, '0')}"
    }

    /** The screen's rotation, in degrees clockwise from the phone's natural orientation. */
    fun displayDegrees(activity: Activity): Int {
        val r = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) activity.display?.rotation ?: Surface.ROTATION_0
            else @Suppress("DEPRECATION") activity.windowManager.defaultDisplay.rotation
        return when (r) {
            Surface.ROTATION_90 -> 90
            Surface.ROTATION_180 -> 180
            Surface.ROTATION_270 -> 270
            else -> 0
        }
    }

    private fun sensorOrientation(context: Context, dir: File): Int = runCatching {
        val id = JSONObject(File(dir, "session.json").readText()).getJSONObject("eyes").getJSONObject("left").get("camera_id").toString()
        context.getSystemService(CameraManager::class.java).getCameraCharacteristics(id)
            .get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90
    }.getOrDefault(90)

    /**
     * The photo decoded to at most [maxPx] on its long side and turned by
     * [degrees]. JPEG decoding subsamples by powers of two, the cheap part;
     * the rest of the way is one filtered scale, done with the turn.
     */
    fun decode(file: File, maxPx: Int, degrees: Int): Bitmap? {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(file.absolutePath, bounds)
        val long = maxOf(bounds.outWidth, bounds.outHeight)
        if (long <= 0) return null
        var sample = 1
        while (long / (sample * 2) >= maxPx) sample *= 2
        val bmp = BitmapFactory.decodeFile(file.absolutePath, BitmapFactory.Options().apply { inSampleSize = sample }) ?: return null
        val scale = minOf(1f, maxPx.toFloat() / maxOf(bmp.width, bmp.height))
        if (degrees % 360 == 0 && scale >= 1f) return bmp
        val m = Matrix().apply {
            postScale(scale, scale)
            postRotate(degrees.toFloat())
        }
        val turned = Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, m, true)
        if (turned !== bmp) bmp.recycle()
        return turned
    }

    /**
     * Decoded thumbnails, shared by the scan list and the scan viewer and kept
     * across a turn of the phone (the activities are recreated): keyed by
     * file, size and turn, an eighth of the heap at most. Holds no Context.
     */
    val thumbs = object : LruCache<String, Bitmap>((Runtime.getRuntime().maxMemory() / 8).coerceAtMost(64L shl 20).toInt()) {
        override fun sizeOf(key: String, value: Bitmap) = value.byteCount
    }

    fun thumbKey(file: File, maxPx: Int, degrees: Int) = "${file.absolutePath}|${file.lastModified()}|$maxPx|$degrees"

    /** Below this length of the up vector's image projection (sin 15°) the camera looks too steeply down to tell. */
    private const val MIN_TILT = 0.26
}
