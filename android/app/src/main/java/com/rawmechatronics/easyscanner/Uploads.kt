package com.rawmechatronics.easyscanner

import android.app.job.JobInfo
import android.app.job.JobParameters
import android.app.job.JobScheduler
import android.app.job.JobService
import android.content.ComponentName
import android.content.Context
import android.net.Network
import android.net.NetworkCapabilities
import android.net.NetworkRequest
import android.os.Handler
import android.os.Looper
import android.os.Process
import androidx.preference.PreferenceManager
import com.rawmechatronics.easyscanner.UploadState.Phase
import java.io.File
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.CopyOnWriteArraySet

/**
 * Sending scan sessions to a host in the background. The phone's storage
 * comes first: a scan is saved exactly as before, and this only reads what
 * was saved. Nothing here is on the scan's threads.
 *
 * The work is a `JobScheduler` job ([UploadJobService]), the platform's own:
 * it runs with the app closed, waits for the network the settings ask for,
 * and comes back with a growing delay after a failure. Each run is one or
 * more passes of [UploadQueue], which starts from what the host says it
 * holds — so a run that is cut off (Android stops a job after some minutes,
 * the network drops, the process dies) loses nothing and repeats nothing.
 * The job is not kept across a restart of the phone (that would need another
 * permission); the next start of the app picks the uploads up again.
 */
object Uploads {
    private const val JOB_ID = 7101
    private const val KEY_ADDRESS = "host_address"
    private const val KEY_TOKEN = "host_token"
    private const val KEY_WIFI_ONLY = "host_wifi_only"
    private const val KEY_SINCE_URL = "host_since_url"
    private const val KEY_SINCE_MS = "host_since_ms"

    /** Sessions being recorded in this process, by directory name: sent as they grow, not sealed. */
    private val open = ConcurrentHashMap.newKeySet<String>()
    /** Sessions being deleted: not the uploader's any more, though their files are still there. */
    private val discarded = ConcurrentHashMap.newKeySet<String>()
    /** The phone is the Orbiter server's camera: nothing is uploaded meanwhile. */
    @Volatile var paused = false
    @Volatile internal var running = false
    /** Something changed while a job was running: it makes another pass before it ends. */
    @Volatile internal var dirty = false
    private val listeners = CopyOnWriteArraySet<() -> Unit>()
    private val main = Handler(Looper.getMainLooper())

    class Settings(
        /** The host's base URL, or null when none is set (or what is set is not an address). */
        val host: String?,
        val token: String,
        val wifiOnly: Boolean,
        /** Sessions recorded from this moment on go to the host by themselves; older ones when asked for. */
        val sinceMs: Long,
    )

    fun settings(context: Context): Settings {
        val p = PreferenceManager.getDefaultSharedPreferences(context)
        val host = HostAddress.baseUrl(p.getString(KEY_ADDRESS, "").orEmpty())
        // a host that is new, or another than before: "by themselves" starts now
        if (host != null && host != p.getString(KEY_SINCE_URL, null)) {
            p.edit().putString(KEY_SINCE_URL, host).putLong(KEY_SINCE_MS, System.currentTimeMillis()).apply()
        }
        return Settings(host, p.getString(KEY_TOKEN, "").orEmpty().trim(), p.getBoolean(KEY_WIFI_ONLY, true), p.getLong(KEY_SINCE_MS, System.currentTimeMillis()))
    }

    /** A scan session was opened in [dir]: it is followed, and sealed only after [closed]. */
    fun opened(dir: File) {
        open += dir.name
    }

    /** The core has closed the session and written its last files. */
    fun closed(context: Context, dir: File) {
        open -= dir.name
        kick(context)
    }

    /** The session is being thrown away: its files are going, and nothing more of it is sent. */
    fun discarding(dir: File) {
        discarded += dir.name
    }

    /** The session came to nothing: never opened, or discarded and gone. */
    fun forgotten(dir: File) {
        open -= dir.name
        discarded -= dir.name
    }

    fun isOpen(name: String) = name in open

    /** A scan session of the app's own is open. */
    fun anyOpen() = open.isNotEmpty()

    /**
     * Something may be there to send: a photograph, a cloud, a closed session,
     * the app starting. Cheap, safe to call often, and it never throws — the
     * scan calls it. A job that is already waiting (for the network, or out
     * its delay after a failure) is left to wait unless [now]: a changed
     * setting or a request by hand starts afresh.
     */
    fun kick(context: Context, now: Boolean = false) {
        try {
            schedule(context, now)
        } catch (e: RuntimeException) {
            // the scheduler is not there (the system is shutting down): the next kick tries again
        }
    }

    private fun schedule(context: Context, now: Boolean) {
        if (paused) return
        val st = settings(context)
        if (st.host == null) return
        if (running) {
            dirty = true
            return
        }
        val scheduler = context.getSystemService(JobScheduler::class.java)
        if (!now && scheduler.getPendingJob(JOB_ID) != null) return
        // any network the host can be reached on, or Wi-Fi only; one without internet counts — the host may be on the LAN
        val network = NetworkRequest.Builder().removeCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET)
        if (st.wifiOnly) network.addTransportType(NetworkCapabilities.TRANSPORT_WIFI)
        val job = JobInfo.Builder(JOB_ID, ComponentName(context, UploadJobService::class.java))
            .setRequiredNetwork(network.build())
            .setBackoffCriteria(30_000L, JobInfo.BACKOFF_POLICY_EXPONENTIAL)
            .build()
        scheduler.schedule(job)
    }

    /** Asks for [dir] to be sent — a retry, or a session from before the host was set. False when no host is set. */
    fun request(context: Context, dir: File): Boolean {
        val host = settings(context).host ?: return false
        try {
            UploadQueue.request(dir, host)
        } catch (e: java.io.IOException) {
            // the session is gone, or the storage is: nothing to ask for
            return true
        }
        changed()
        kick(context, now = true)
        return true
    }

    /** Called on the main thread whenever a session's upload state was written. */
    fun addListener(listener: () -> Unit) {
        listeners += listener
    }

    fun removeListener(listener: () -> Unit) {
        listeners -= listener
    }

    private fun changed() {
        main.post { for (l in listeners) l() }
    }

    /** One pass over the sessions, over [network]. Returns whether to come back later. */
    internal fun pass(context: Context, network: Network?, stop: () -> Boolean): Boolean {
        val st = settings(context)
        val host = st.host ?: return false
        val root = File(context.getExternalFilesDir(null) ?: return false, "sessions")
        val client = HostClient(host, st.token, open = { url -> network?.openConnection(url) ?: url.openConnection() })
        if (paused) return false
        return UploadQueue(root, host, client, st.sinceMs, ::isOpen) { it in discarded }
            .run({ stop() || paused }) { changed() }.retryLater
    }

    /** What the gallery says about a session's upload, or null when there is nothing to say (no host, nothing to send). */
    fun label(context: Context, dir: File): String? {
        val state = UploadState.read(dir)
        if (state == null) {
            val uploadable = File(dir, "session.json").isFile
            return if (uploadable && settings(context).host != null) context.getString(R.string.upload_none) else null
        }
        return when (state.phase) {
            Phase.QUEUED -> context.getString(R.string.upload_queued)
            Phase.UPLOADING -> context.getString(R.string.upload_progress, state.sent, state.total)
            Phase.OPEN -> context.getString(R.string.upload_open, state.sent)
            Phase.WAITING -> context.getString(R.string.upload_waiting, state.sent, state.total, state.reason)
            Phase.DONE -> context.getString(R.string.upload_done, state.total)
            Phase.FAILED -> context.getString(R.string.upload_failed, state.reason)
        }
    }
}

/** The job that runs the upload passes; see [Uploads]. */
class UploadJobService : JobService() {
    @Volatile private var stop = false

    override fun onStartJob(params: JobParameters): Boolean {
        stop = false
        Uploads.running = true
        Thread({
            // below everything the scan does
            Process.setThreadPriority(Process.THREAD_PRIORITY_BACKGROUND)
            var again: Boolean
            do {
                Uploads.dirty = false
                again = try {
                    Uploads.pass(applicationContext, params.network) { stop }
                } catch (e: RuntimeException) {
                    // never take the app down for an upload; come back later
                    true
                }
                // something new arrived meanwhile: another pass now — unless the host is the trouble
            } while (Uploads.dirty && !stop && !again)
            Uploads.running = false
            jobFinished(params, again)
            // a kick that fell between the last look and the end
            if (Uploads.dirty && !again) Uploads.kick(applicationContext)
        }, "upload").start()
        return true
    }

    /** Android takes the job away (its time is up, the network went): stop between two files; it is rescheduled. */
    override fun onStopJob(params: JobParameters): Boolean {
        stop = true
        return true
    }
}
