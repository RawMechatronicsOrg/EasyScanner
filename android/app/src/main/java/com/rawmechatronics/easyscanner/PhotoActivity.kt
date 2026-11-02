package com.rawmechatronics.easyscanner

import android.annotation.SuppressLint
import android.os.Bundle
import android.view.GestureDetector
import android.view.MotionEvent
import android.view.ViewGroup
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import androidx.core.view.accessibility.AccessibilityNodeInfoCompat.AccessibilityActionCompat
import androidx.core.view.updateLayoutParams
import com.rawmechatronics.easyscanner.databinding.ActivityPhotoBinding
import java.io.File
import java.util.concurrent.Executors
import kotlin.math.abs

/**
 * One session photo full screen on black, upright whichever way the phone is
 * held ([Photos.orientation]; turning the phone recreates the activity, which
 * keeps its place). Tap the right third or swipe left for the next, the left
 * third or swipe right for the previous, the middle to close.
 */
class PhotoActivity : AppCompatActivity() {
    private lateinit var b: ActivityPhotoBinding
    private lateinit var photos: List<File>
    private var orientation: Photos.Orientation? = null
    private var index = 0
    private val decoder = Executors.newSingleThreadExecutor()

    @SuppressLint("ClickableViewAccessibility")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        b = ActivityPhotoBinding.inflate(layoutInflater)
        setContentView(b.root)
        val dir = intent.getStringExtra(EXTRA_DIR)?.let(::File)
        photos = dir?.let(ScanLibrary::photos) ?: emptyList()
        if (dir == null || photos.isEmpty()) {
            finish()
            return
        }
        index = (savedInstanceState?.getInt(EXTRA_INDEX) ?: intent.getIntExtra(EXTRA_INDEX, 0)).coerceIn(photos.indices)
        hideBars()

        val gestures = GestureDetector(this, object : GestureDetector.SimpleOnGestureListener() {
            override fun onDown(e: MotionEvent) = true

            override fun onSingleTapUp(e: MotionEvent): Boolean {
                val w = b.image.width
                when {
                    e.x > w * 2 / 3 -> show(index + 1)
                    e.x < w / 3 -> show(index - 1)
                    else -> finish()
                }
                return true
            }

            override fun onFling(e1: MotionEvent?, e2: MotionEvent, vx: Float, vy: Float): Boolean {
                val start = e1 ?: return false
                val dx = e2.x - start.x
                if (abs(dx) < SWIPE_DP * resources.displayMetrics.density || abs(dx) < abs(e2.y - start.y)) return false
                show(if (dx < 0) index + 1 else index - 1)
                return true
            }
        })
        b.image.setOnTouchListener { _, e -> gestures.onTouchEvent(e) }
        // what the taps and swipes do, for a screen reader
        ViewCompat.addAccessibilityAction(b.image, getString(R.string.photo_next)) { _, _ -> show(index + 1); true }
        ViewCompat.addAccessibilityAction(b.image, getString(R.string.photo_previous)) { _, _ -> show(index - 1); true }
        ViewCompat.replaceAccessibilityAction(b.image, AccessibilityActionCompat.ACTION_CLICK, getString(R.string.photo_close)) { _, _ -> finish(); true }

        // the chip stays clear of the bars and the cutout even while they are hidden, so it does not jump when they show
        val margin = (b.counter.layoutParams as ViewGroup.MarginLayoutParams).bottomMargin
        ViewCompat.setOnApplyWindowInsetsListener(b.root) { _, insets ->
            val bars = insets.getInsetsIgnoringVisibility(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout())
            b.counter.updateLayoutParams<ViewGroup.MarginLayoutParams> {
                bottomMargin = margin + bars.bottom
                leftMargin = bars.left
                rightMargin = bars.right
            }
            insets
        }

        val app = applicationContext
        val screen = Photos.displayDegrees(this)
        val all = photos
        decoder.execute {
            val turns = Photos.orientation(app, dir, all, screen)
            runOnUiThread {
                if (isFinishing || isDestroyed) return@runOnUiThread
                orientation = turns
                show(index)
            }
        }
        label(index)
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        outState.putInt(EXTRA_INDEX, index)
    }

    override fun onDestroy() {
        super.onDestroy()
        decoder.shutdownNow()
    }

    /** The photo is the whole screen: the bars come back with a swipe from an edge, for a moment. */
    private fun hideBars() {
        WindowCompat.getInsetsController(window, window.decorView).apply {
            systemBarsBehavior = WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
            hide(WindowInsetsCompat.Type.systemBars())
        }
    }

    private fun label(i: Int) {
        val name = photos[i].name
        b.counter.text = getString(R.string.photo_chip, Photos.counter(i, photos.size), name)
        b.image.contentDescription = getString(R.string.photo_description, i + 1, photos.size, name)
    }

    private fun show(i: Int) {
        val turns = orientation ?: return
        if (i !in photos.indices) return
        index = i
        label(i)
        val file = photos[i]
        val px = maxOf(resources.displayMetrics.widthPixels, resources.displayMetrics.heightPixels)
        decoder.execute {
            val bmp = Photos.decode(file, px, turns.degrees(file))
            runOnUiThread { if (index == i && !isDestroyed) b.image.setImageBitmap(bmp) }
        }
    }

    companion object {
        const val EXTRA_DIR = "dir"
        const val EXTRA_INDEX = "index"
        /** A swipe shorter than this is a tap that slipped. */
        private const val SWIPE_DP = 48f
    }
}
