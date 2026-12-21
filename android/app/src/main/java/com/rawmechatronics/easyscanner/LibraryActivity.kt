package com.rawmechatronics.easyscanner

import android.content.Intent
import android.content.res.ColorStateList
import android.content.res.Configuration
import android.net.Uri
import android.os.Bundle
import android.text.format.DateUtils
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.accessibility.AccessibilityNodeInfoCompat.AccessibilityActionCompat
import androidx.core.view.updatePadding
import androidx.core.widget.TextViewCompat
import androidx.recyclerview.widget.DiffUtil
import androidx.recyclerview.widget.GridLayoutManager
import androidx.recyclerview.widget.ListAdapter
import androidx.recyclerview.widget.RecyclerView
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import com.rawmechatronics.easyscanner.databinding.ActivityLibraryBinding
import com.rawmechatronics.easyscanner.databinding.ItemScanCardBinding
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/**
 * The scans on this phone as RWM cards, newest first, in as many columns as
 * the window fits ([ScanGrid.cardColumns]): a tap opens the cloud and the
 * photos; each card shares its PLY, copies the scan to Download or deletes it.
 * Listing, copying and deleting run on one IO thread, thumbnails on two
 * decoder threads; nothing touches the disk on the main thread.
 */
class LibraryActivity : AppCompatActivity() {
    private lateinit var b: ActivityLibraryBinding
    private val io: ExecutorService = Executors.newSingleThreadExecutor()
    private val decoder: ExecutorService = Executors.newFixedThreadPool(2)
    /** Our entries in Download/EasyScanner as of the last listing (see [ScanShare.downloads]). */
    private var index: Map<String, Uri> = emptyMap()
    private var displayDegrees = 0
    private val adapter = Cards()
    /** What is said about each session's upload, by its directory; read from its state file off the main thread. */
    private var labels: Map<String, String?> = emptyMap()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        b = ActivityLibraryBinding.inflate(layoutInflater)
        setContentView(b.root)
        supportActionBar?.setDisplayHomeAsUpEnabled(true)
        // the theme's title appearance carries no all-caps when the action bar applies it
        title = getString(R.string.library).uppercase(Locale.getDefault())
        displayDegrees = Photos.displayDegrees(this)

        // a first guess from the window; the list's own width (less the bars and the cutout) settles it
        // on its first layout, which comes before the scans are listed
        val landscape = resources.configuration.orientation == Configuration.ORIENTATION_LANDSCAPE
        val grid = GridLayoutManager(this, ScanGrid.cardColumns(resources.configuration.screenWidthDp.toFloat(), landscape))
        b.list.layoutManager = grid
        b.list.adapter = adapter
        b.list.addOnLayoutChangeListener { v, l, _, r, _, ol, _, or, _ ->
            if (r - l == or - ol) return@addOnLayoutChangeListener
            val n = ScanGrid.cardColumns((r - l - v.paddingLeft - v.paddingRight) / resources.displayMetrics.density, landscape)
            if (n != grid.spanCount) v.post { grid.spanCount = n }
        }
        b.emptyAction.setOnClickListener { finish() }

        // edge to edge: the grid scrolls on under the navigation bar, its last row clear of it
        val pad = b.list.paddingBottom
        ViewCompat.setOnApplyWindowInsetsListener(b.root) { v, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout())
            v.updatePadding(left = bars.left, top = bars.top, right = bars.right)
            b.list.updatePadding(bottom = pad + bars.bottom)
            b.empty.updatePadding(bottom = bars.bottom)
            insets
        }
    }

    /**
     * An upload moved on: the lines on the cards are read again. Not on [io], where a copy to
     * Download may be under way: a state file is read in a moment.
     */
    private var labelsTurn = 0
    private val uploadsChanged: () -> Unit = {
        val shown = adapter.currentList
        val app = applicationContext
        val turn = ++labelsTurn
        Thread {
            val read = uploadLabels(app, shown)
            runOnUiThread {
                // a read that was overtaken by a later one says nothing any more
                if (!alive() || shown !== adapter.currentList || turn != labelsTurn) return@runOnUiThread
                if (read != labels) {
                    labels = read
                    adapter.notifyItemRangeChanged(0, adapter.itemCount)
                }
            }
        }.start()
    }

    private fun uploadLabels(app: android.content.Context, of: List<ScanLibrary.Item>): Map<String, String?> =
        of.mapNotNull { it.dir }.associate { it.absolutePath to Uploads.label(app, it) }

    override fun onPause() {
        super.onPause()
        Uploads.removeListener(uploadsChanged)
    }

    override fun onResume() {
        super.onResume()
        Uploads.addListener(uploadsChanged)
        reload()   // a scan copied or shared from the viewer comes back changed
    }

    override fun onDestroy() {
        super.onDestroy()
        io.shutdown()          // a copy or a delete under way finishes
        decoder.shutdownNow()  // thumbnails nobody will see do not
    }

    override fun onSupportNavigateUp(): Boolean {
        finish()
        return true
    }

    private fun alive() = !isFinishing && !isDestroyed

    private fun reload() {
        val files = getExternalFilesDir(null) ?: return
        val app = applicationContext
        io.execute {
            val idx = ScanShare.downloads(app)
            val found = ScanLibrary.list(files, ScanShare.exportNames(idx))
            val read = uploadLabels(app, found)
            runOnUiThread {
                if (!alive()) return@runOnUiThread
                index = idx
                labelsTurn++
                if (read != labels) {
                    labels = read
                    adapter.submitList(found) { adapter.notifyItemRangeChanged(0, adapter.itemCount) }
                } else adapter.submitList(found)
                b.empty.visibility = if (found.isEmpty()) View.VISIBLE else View.GONE
                b.list.visibility = if (found.isEmpty()) View.GONE else View.VISIBLE
            }
        }
    }

    private fun open(item: ScanLibrary.Item) {
        startActivity(Intent(this, ScanViewActivity::class.java).apply {
            putExtra(ScanViewActivity.EXTRA_NAME, item.name)
            item.dir?.let { putExtra(ScanViewActivity.EXTRA_DIR, it.absolutePath) }
            item.cloud?.let { putExtra(ScanViewActivity.EXTRA_CLOUD, it.absolutePath) }
        })
    }

    private fun confirmDelete(item: ScanLibrary.Item) {
        // the scan screen still has it open (paused): the core writes into it, the uploader waits on it
        if (item.dir?.name?.let(OpenSessions::isOpen) == true) {
            Toast.makeText(this, R.string.node_scan_open, Toast.LENGTH_LONG).show()
            return
        }
        val what = if (item.isSession) {
            val photos = if (item.photos.isEmpty()) getString(R.string.scan_no_photos)
                else resources.getQuantityString(R.plurals.photos, item.photos.size, item.photos.size)
            getString(R.string.library_delete_what_session, photos)
        } else getString(R.string.library_delete_what_export)
        val body = getString(if (item.copied) R.string.library_delete_copied else R.string.library_delete_phone_only, item.name, what)
        MaterialAlertDialogBuilder(this)
            .setTitle(R.string.library_delete_title)
            .setMessage(body)
            .setPositiveButton(R.string.library_act_delete) { _, _ -> delete(item) }
            .setNegativeButton(android.R.string.cancel, null)
            .show()
    }

    /** The session folder or the export file, for good; its copy in Download is the user's and stays. */
    private fun delete(item: ScanLibrary.Item) {
        val root = item.root ?: return
        val app = applicationContext
        val session = item.dir
        session?.let { OpenSessions.discarding(it) }
        io.execute {
            val ok = root.deleteRecursively()
            session?.let { OpenSessions.forgotten(it) }
            runOnUiThread {
                val note = getString(if (ok) R.string.library_deleted else R.string.library_delete_failed, item.name)
                Toast.makeText(app, note, Toast.LENGTH_LONG).show()
                if (alive()) reload()
            }
        }
    }

    private inner class Cards : ListAdapter<ScanLibrary.Item, Card>(SAME) {
        override fun onCreateViewHolder(parent: ViewGroup, viewType: Int) =
            Card(ItemScanCardBinding.inflate(LayoutInflater.from(parent.context), parent, false))

        override fun onBindViewHolder(holder: Card, position: Int) = holder.bind(getItem(position))
    }

    private inner class Card(private val v: ItemScanCardBinding) : RecyclerView.ViewHolder(v.root) {
        init {
            v.media.background = DraftingGround(v.root.context)
        }

        fun bind(item: ScanLibrary.Item) {
            val ctx = v.root.context
            val sep = getString(R.string.library_meta_sep)
            val date = DateUtils.formatDateTime(
                ctx, item.captured,
                DateUtils.FORMAT_SHOW_DATE or DateUtils.FORMAT_SHOW_TIME or DateUtils.FORMAT_SHOW_YEAR or DateUtils.FORMAT_ABBREV_MONTH,
            )
            v.tag.setText(if (item.isSession) R.string.library_kind_session else R.string.library_kind_export)
            v.status.setText(if (item.copied) R.string.library_in_download else R.string.library_phone_only)
            TextViewCompat.setCompoundDrawableTintList(
                v.status, ColorStateList.valueOf(ContextCompat.getColor(ctx, if (item.copied) R.color.rwm_success else R.color.rwm_fg_muted)),
            )
            v.kicker.text = item.name
            v.title.text = date
            v.meta.text = listOfNotNull(
                when {
                    item.cloud == null -> getString(R.string.library_meta_no_cloud)
                    item.points != null -> getString(R.string.library_meta_points, item.points)
                    else -> getString(R.string.library_cloud)
                },
                if (item.photos.isNotEmpty()) resources.getQuantityString(R.plurals.photos, item.photos.size, item.photos.size) else null,
                if (item.sweep) getString(R.string.library_sweep) else null,
                item.dir?.let { labels[it.absolutePath] },
            ).joinToString(sep)
            v.age.text = DateUtils.getRelativeTimeSpanString(item.captured, System.currentTimeMillis(), DateUtils.MINUTE_IN_MILLIS)
            // read out as its texts; a double tap "opens"
            ViewCompat.replaceAccessibilityAction(v.card, AccessibilityActionCompat.ACTION_CLICK, getString(R.string.library_open), null)

            v.card.setOnClickListener { open(item) }
            v.share.isEnabled = item.cloud != null
            v.share.setOnClickListener { ScanShare.shareWithNotes(this@LibraryActivity, io, item, index) { reload() } }
            v.copy.setIconResource(if (item.copied) R.drawable.ic_rwm_check else R.drawable.ic_rwm_download)
            val copyLabel = getString(if (item.copied) R.string.library_act_copied else R.string.library_act_copy)
            v.copy.contentDescription = copyLabel
            v.copy.tooltipText = copyLabel
            v.copy.setOnClickListener { ScanShare.copyWithNotes(this@LibraryActivity, io, item) { reload() } }
            v.delete.setOnClickListener { confirmDelete(item) }

            showThumb(item)
        }

        /** The first photo, upright for this screen ([Photos.orientation]), from the shared cache or decoded off the main thread. */
        private fun showThumb(item: ScanLibrary.Item) {
            val first = item.photos.firstOrNull()
            val dir = item.dir
            v.noPhotos.visibility = if (first == null) View.VISIBLE else View.GONE
            if (first == null || dir == null) {
                v.thumb.tag = null
                v.thumb.setImageDrawable(null)
                return
            }
            val key = "card|${first.absolutePath}|$CARD_PX|$displayDegrees"
            v.thumb.tag = key
            val cached = Photos.thumbs.get(key)
            v.thumb.setImageBitmap(cached)
            if (cached != null) return
            val app = applicationContext
            val screen = displayDegrees
            val target = v.thumb
            decoder.execute {
                val turn = Photos.orientation(app, dir, listOf(first), screen).degrees(first)
                val bmp = Photos.decode(first, CARD_PX, turn) ?: return@execute
                Photos.thumbs.put(key, bmp)
                target.post { if (target.tag == key) target.setImageBitmap(bmp) }
            }
        }
    }

    private companion object {
        /** A card's media is up to ~420 dp wide on a 2-column portrait tablet, ~260 dp on a phone: 640 px covers both at 2.5x. */
        const val CARD_PX = 640

        val SAME = object : DiffUtil.ItemCallback<ScanLibrary.Item>() {
            override fun areItemsTheSame(a: ScanLibrary.Item, b: ScanLibrary.Item) = a.root == b.root
            override fun areContentsTheSame(a: ScanLibrary.Item, b: ScanLibrary.Item) = a == b
        }
    }
}
