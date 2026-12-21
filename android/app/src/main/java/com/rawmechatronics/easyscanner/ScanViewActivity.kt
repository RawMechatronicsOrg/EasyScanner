package com.rawmechatronics.easyscanner

import android.content.Intent
import android.content.res.Configuration
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Bundle
import android.text.SpannableString
import android.text.Spanned
import android.text.format.DateUtils
import android.text.style.AbsoluteSizeSpan
import android.text.style.ForegroundColorSpan
import android.text.style.TypefaceSpan
import android.view.LayoutInflater
import android.view.Menu
import android.view.MenuItem
import android.view.View
import android.view.ViewGroup
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.content.res.ResourcesCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.updateLayoutParams
import androidx.core.view.updatePadding
import androidx.recyclerview.widget.GridLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.rawmechatronics.easyscanner.databinding.ActivityScanViewBinding
import com.rawmechatronics.easyscanner.databinding.ItemPhotoBinding
import java.io.File
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/**
 * One scan: its point cloud (drag to orbit, pinch to zoom), coloured by height
 * or in its own colours, and the session's photos — beside the cloud in
 * landscape (layout-land), under it in portrait. The action bar carries the
 * date, a mono meta line and the scan's actions: share the PLY, copy to Download.
 */
class ScanViewActivity : AppCompatActivity() {
    private lateinit var b: ActivityScanViewBinding
    private val io: ExecutorService = Executors.newSingleThreadExecutor()
    private val decoder: ExecutorService = Executors.newFixedThreadPool(2)
    private var dir: File? = null
    private var cloudFile: File? = null
    /** What the library knows of this scan; null until the IO thread has looked. */
    private var item: ScanLibrary.Item? = null
    private var index: Map<String, Uri> = emptyMap()
    private var photos: List<File> = emptyList()
    private var orientation: Photos.Orientation? = null
    private var colouring = CloudView.Colouring.HEIGHT
    private val adapter = Cells()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        b = ActivityScanViewBinding.inflate(layoutInflater)
        setContentView(b.root)
        supportActionBar?.setDisplayHomeAsUpEnabled(true)
        title = (intent.getStringExtra(EXTRA_NAME) ?: getString(R.string.library)).uppercase(Locale.getDefault())
        dir = intent.getStringExtra(EXTRA_DIR)?.let(::File)
        cloudFile = intent.getStringExtra(EXTRA_CLOUD)?.let(::File)
        colouring = savedInstanceState?.getString(STATE_COLOURING)?.let { runCatching { CloudView.Colouring.valueOf(it) }.getOrNull() }
            ?: CloudView.Colouring.HEIGHT

        setUpInsets()
        setUpColouring()
        loadCloud()

        val grid = GridLayoutManager(this, 3)
        b.photos.layoutManager = grid
        b.photos.adapter = adapter
        b.photos.addOnLayoutChangeListener { v, l, _, r, _, ol, _, or, _ ->
            if (r - l != or - ol) {
                val n = ScanGrid.photoColumns((r - l) / resources.displayMetrics.density)
                if (n != grid.spanCount) v.post { grid.spanCount = n }
            }
        }
        b.photosPane.visibility = View.GONE
        b.divider.visibility = View.GONE

        // where the session stands with the host, and a button to send it (again)
        uploadDir = dir
        b.uploadButton.setOnClickListener {
            val d = uploadDir ?: return@setOnClickListener
            if (!Uploads.request(this, d)) Toast.makeText(this, R.string.upload_no_host, Toast.LENGTH_LONG).show()
        }
        renderUpload()

        refresh(firstTime = true)
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        outState.putString(STATE_COLOURING, colouring.name)
    }

    private var uploadDir: File? = null
    private val uploadsChanged: () -> Unit = { renderUpload() }

    private var uploadRendering = 0

    /** The upload line: shown for a session a host could take (it has photographs), or one that was already taken up. */
    private fun renderUpload() {
        val dir = uploadDir
        val app = applicationContext
        val turn = ++uploadRendering
        // the state is a file: read off the main thread
        Thread {
            val state = dir?.let(UploadState::read)
            val text = dir?.let { Uploads.label(app, it) }
            val sendable = dir != null && File(dir, "session.json").isFile
            runOnUiThread {
                if (isFinishing || isDestroyed || turn != uploadRendering) return@runOnUiThread
                b.uploadRow.visibility = if (text != null || (sendable && state == null)) View.VISIBLE else View.GONE
                b.uploadInfo.text = text ?: getString(R.string.upload_no_host)
                b.uploadButton.setText(
                    when (state?.phase) {
                        null -> R.string.act_upload
                        UploadState.Phase.DONE -> R.string.act_upload_again
                        else -> R.string.act_upload_retry
                    }
                )
                // Nothing to press while it is really on its way: being recorded here, or the uploader
                // at it this moment. What a state file says of a run that died is not "on its way".
                val busy = dir != null && (OpenSessions.isOpen(dir.name) || (Uploads.running && state?.phase == UploadState.Phase.UPLOADING))
                b.uploadButton.isEnabled = sendable && !busy
            }
        }.start()
    }

    override fun onPause() {
        super.onPause()
        Uploads.removeListener(uploadsChanged)
        b.cloud.onPause()
    }

    override fun onResume() {
        super.onResume()
        Uploads.addListener(uploadsChanged)
        renderUpload()
        b.cloud.onResume()
    }

    override fun onDestroy() {
        super.onDestroy()
        io.shutdown()
        decoder.shutdownNow()
    }

    override fun onSupportNavigateUp(): Boolean {
        finish()
        return true
    }

    override fun onCreateOptionsMenu(menu: Menu): Boolean {
        menuInflater.inflate(R.menu.scan_view, menu)
        return true
    }

    override fun onPrepareOptionsMenu(menu: Menu): Boolean {
        val scan = item
        menu.findItem(R.id.share).isEnabled = scan?.cloud != null
        menu.findItem(R.id.copy).apply {
            isEnabled = scan != null
            setIcon(if (scan?.copied == true) R.drawable.ic_rwm_check else R.drawable.ic_rwm_download)
            setTitle(if (scan?.copied == true) R.string.library_act_copied else R.string.library_act_copy)
        }
        return super.onPrepareOptionsMenu(menu)
    }

    override fun onOptionsItemSelected(menuItem: MenuItem): Boolean {
        val scan = item ?: return super.onOptionsItemSelected(menuItem)
        return when (menuItem.itemId) {
            R.id.share -> { ScanShare.shareWithNotes(this, io, scan, index) { refresh() }; true }
            R.id.copy -> { ScanShare.copyWithNotes(this, io, scan) { refresh() }; true }
            else -> super.onOptionsItemSelected(menuItem)
        }
    }

    private fun alive() = !isFinishing && !isDestroyed

    /**
     * Edge to edge: the bars' insets pad the sides and the top (AppCompat
     * counts its action bar into the top); at the bottom the photo grid
     * scrolls on under the navigation bar, and whatever sits at the cloud's
     * foot is lifted clear of it when the cloud reaches the bottom edge
     * (landscape, or a scan without photos).
     */
    private fun setUpInsets() {
        val gridPad = b.photos.paddingBottom
        val toolsMargin = (b.cloudTools.layoutParams as ViewGroup.MarginLayoutParams).bottomMargin
        ViewCompat.setOnApplyWindowInsetsListener(b.root) { v, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout())
            v.updatePadding(left = bars.left, top = bars.top, right = bars.right)
            b.photos.updatePadding(bottom = gridPad + bars.bottom)
            val cloudAtBottom = resources.configuration.orientation == Configuration.ORIENTATION_LANDSCAPE || b.photosPane.visibility != View.VISIBLE
            b.cloudTools.updateLayoutParams<ViewGroup.MarginLayoutParams> { bottomMargin = toolsMargin + if (cloudAtBottom) bars.bottom else 0 }
            insets
        }
    }

    private fun setUpColouring() {
        b.colouring.check(if (colouring == CloudView.Colouring.HEIGHT) R.id.byHeight else R.id.byOwn)
        b.cloud.colouring = colouring
        b.legend.visibility = if (colouring == CloudView.Colouring.HEIGHT) View.VISIBLE else View.GONE
        b.legendRamp.background = GradientDrawable(GradientDrawable.Orientation.LEFT_RIGHT, HeightRamp.legend()).apply {
            cornerRadius = 3 * resources.displayMetrics.density
        }
        b.colouring.addOnButtonCheckedListener { _, id, checked ->
            if (!checked) return@addOnButtonCheckedListener
            colouring = if (id == R.id.byHeight) CloudView.Colouring.HEIGHT else CloudView.Colouring.OWN
            b.cloud.colouring = colouring
            b.legend.visibility = if (colouring == CloudView.Colouring.HEIGHT) View.VISIBLE else View.GONE
        }
    }

    /** The cloud and its height colours, both made on a thread of their own: a 1.5 M point cloud takes a moment. */
    private fun loadCloud() {
        val cloud = cloudFile
        if (cloud == null) {
            b.cloudInfo.setText(R.string.cloud_none)
            return
        }
        b.cloudInfo.setText(R.string.cloud_loading)
        Thread {
            val result = runCatching {
                val c = PlyCloud.read(cloud, MAX_POINTS)
                val range = HeightRamp.range(c.xyz)
                Triple(c, range, HeightRamp.colours(c.xyz, range))
            }
            runOnUiThread {
                if (!alive()) return@runOnUiThread
                result.onSuccess { (c, range, heights) ->
                    b.cloud.show(c, heights)
                    val hint = getString(R.string.viewer_hint)
                    b.cloudInfo.text = if (c.count < c.total) getString(R.string.cloud_points_thinned, c.total, c.count) + "\n" + hint else hint
                    b.legendRange.text = getString(R.string.viewer_legend, range.lo, range.hi)
                    // a cloud without colours of its own has nothing to switch to
                    b.byOwn.visibility = if (c.hasColour) View.VISIBLE else View.GONE
                    if (!c.hasColour && colouring == CloudView.Colouring.OWN) b.colouring.check(R.id.byHeight)
                    b.cloudTools.visibility = View.VISIBLE
                }.onFailure { e -> b.cloudInfo.text = getString(R.string.cloud_failed, e.message ?: e.javaClass.simpleName) }
            }
        }.start()
    }

    /**
     * What the library knows of the scan (copied or not, points, photos) and
     * our entries in Download, on the IO thread; the first time also the
     * photos and the way each one stands upright on this screen.
     */
    private fun refresh(firstTime: Boolean = false) {
        val d = dir
        val c = cloudFile
        val app = applicationContext
        val screen = Photos.displayDegrees(this)
        io.execute {
            val idx = ScanShare.downloads(app)
            val found = d?.let { ScanLibrary.session(it) } ?: c?.let { ScanLibrary.export(it, it.name in ScanShare.exportNames(idx)) }
            val shots = if (firstTime) d?.let(ScanLibrary::photos) ?: emptyList() else null
            val turns = if (shots != null && d != null && shots.isNotEmpty()) Photos.orientation(app, d, shots, screen) else null
            runOnUiThread {
                if (!alive()) return@runOnUiThread
                index = idx
                item = found
                found?.let(::showHeader)
                invalidateOptionsMenu()
                if (shots != null) showPhotos(shots, turns)
            }
        }
    }

    /** The date as the title, "308,590 PTS · 27 PHOTOS · 4 DAYS AGO" in mono under it. */
    private fun showHeader(scan: ScanLibrary.Item) {
        title = DateUtils.formatDateTime(
            this, scan.captured,
            DateUtils.FORMAT_SHOW_DATE or DateUtils.FORMAT_SHOW_TIME or DateUtils.FORMAT_SHOW_YEAR or DateUtils.FORMAT_ABBREV_MONTH,
        ).uppercase(Locale.getDefault())
        val meta = listOfNotNull(
            when {
                scan.cloud == null -> getString(R.string.library_meta_no_cloud)
                scan.points != null -> getString(R.string.library_meta_points, scan.points)
                else -> getString(R.string.library_cloud)
            },
            if (scan.photos.isNotEmpty()) resources.getQuantityString(R.plurals.photos, scan.photos.size, scan.photos.size) else null,
            DateUtils.getRelativeTimeSpanString(scan.captured, System.currentTimeMillis(), DateUtils.MINUTE_IN_MILLIS).toString(),
        ).joinToString(getString(R.string.library_meta_sep)).uppercase(Locale.getDefault())
        // the action bar's subtitle takes no text appearance of ours: the mono face, size and tone go in as spans
        supportActionBar?.subtitle = SpannableString(meta).apply {
            ResourcesCompat.getFont(this@ScanViewActivity, R.font.geist_mono)?.let { setSpan(TypefaceSpan(it), 0, length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE) }
            setSpan(ForegroundColorSpan(ContextCompat.getColor(this@ScanViewActivity, R.color.rwm_fg_secondary)), 0, length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
            setSpan(AbsoluteSizeSpan(11, true), 0, length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        }
    }

    private fun showPhotos(shots: List<File>, turns: Photos.Orientation?) {
        photos = shots
        orientation = turns
        val any = shots.isNotEmpty()
        // without photos the cloud's weighted frame takes the whole screen
        b.photosPane.visibility = if (any) View.VISIBLE else View.GONE
        b.divider.visibility = if (any) View.VISIBLE else View.GONE
        b.photosTitle.text = getString(R.string.viewer_photos) + getString(R.string.library_meta_sep) + shots.size
        adapter.notifyDataSetChanged()
        ViewCompat.requestApplyInsets(b.root)   // the cloud's foot may have reached the bottom edge
    }

    private fun openPhoto(position: Int) {
        val d = dir ?: return
        startActivity(Intent(this, PhotoActivity::class.java).apply {
            putExtra(PhotoActivity.EXTRA_DIR, d.absolutePath)
            putExtra(PhotoActivity.EXTRA_INDEX, position)
        })
    }

    private inner class Cells : RecyclerView.Adapter<Cell>() {
        override fun getItemCount() = photos.size
        override fun onCreateViewHolder(parent: ViewGroup, viewType: Int) = Cell(ItemPhotoBinding.inflate(LayoutInflater.from(parent.context), parent, false))
        override fun onBindViewHolder(holder: Cell, position: Int) = holder.bind(position)
    }

    private inner class Cell(private val v: ItemPhotoBinding) : RecyclerView.ViewHolder(v.root) {
        fun bind(position: Int) {
            val file = photos[position]
            val turn = orientation?.degrees(file) ?: 0
            v.image.contentDescription = getString(R.string.photo_description, position + 1, photos.size, file.name)
            v.image.setOnClickListener { openPhoto(position) }
            val key = "grid|${file.absolutePath}|$THUMB_PX|$turn"
            v.image.tag = key
            val cached = Photos.thumbs.get(key)
            v.image.setImageBitmap(cached)
            if (cached != null) return
            val target = v.image
            decoder.execute {
                val bmp = Photos.decode(file, THUMB_PX, turn) ?: return@execute
                Photos.thumbs.put(key, bmp)
                target.post { if (target.tag == key) target.setImageBitmap(bmp) }
            }
        }
    }

    companion object {
        const val EXTRA_NAME = "name"
        const val EXTRA_DIR = "dir"
        const val EXTRA_CLOUD = "cloud"
        /** Enough for a phone screen; bigger clouds are thinned by a stride. */
        const val MAX_POINTS = 1_500_000
        const val THUMB_PX = 320
        private const val STATE_COLOURING = "colouring"
    }
}
