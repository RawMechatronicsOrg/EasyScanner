package com.rawmechatronics.easyscanner

import android.Manifest
import android.app.Activity
import android.app.Application
import android.content.ContentProvider
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.database.Cursor
import android.hardware.camera2.CameraManager
import android.net.Uri
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.util.Base64
import android.util.Log
import androidx.core.content.ContextCompat
import androidx.core.content.edit
import androidx.preference.PreferenceManager
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

/** A screen a PC can read and press ([RemoteControl]). Every call is on the main thread. */
interface RemoteScreen {
    /** What the screen shows: its step, its texts, the actions it has now, the newest frame's numbers. */
    fun remoteState(): JSONObject

    /** Runs [action], one of the actions of [remoteState], as a tap on its button does; null, or why it did not. */
    fun remoteAct(action: String): String?

    /** The settings changed from outside: taken up as after a visit to the Settings screen. */
    fun remoteSettingsChanged()
}

/**
 * Everything a person can do on the phone's screens, for a PC the phone is
 * attached to with adb (`docs/REMOTE.md`; `android/tools/phone.py` speaks
 * it): the hosted mode on and off, the settings, the guided scan's buttons
 * and read-out, the scans kept on the phone.
 *
 * It is a content provider because adb can call one and get its answer
 * (`adb shell content call`), and it opens no port: only adb's shell, which
 * the phone's owner has allowed by its key, holds the DUMP permission that the
 * manifest asks of the caller and [call] checks again. The hosted mode's HTTP
 * and the stream stay as they are, on the Wi-Fi and only while the mode is on.
 *
 * A call's method is what to do, its argument a JSON object (as such, or in
 * base64 after `b64:`, which needs no quoting in a shell). The answer is one
 * string, base64 of `{"ok": …}` or `{"error": "<text for a person>"}`.
 */
class RemoteControl : ContentProvider() {
    /** A request that cannot be done, and why. */
    private class Refused(why: String) : Exception(why)

    private val main = Handler(Looper.getMainLooper())

    override fun onCreate(): Boolean {
        (context?.applicationContext as? Application)?.registerActivityLifecycleCallbacks(Screens)
        return true
    }

    override fun call(method: String, arg: String?, extras: Bundle?): Bundle {
        val ctx = context!!
        // the platform does not check a call's permission beyond access to the provider: checked here
        ctx.enforceCallingPermission(Manifest.permission.DUMP, "the remote control answers adb only")
        val answer = try {
            JSONObject().put("ok", run(ctx.applicationContext, method, parse(arg)))
        } catch (e: Refused) {
            JSONObject().put("error", e.message)
        } catch (e: Exception) {
            Log.w(TAG, "remote $method", e)
            JSONObject().put("error", "$method failed: ${e.message ?: e.javaClass.simpleName}")
        }
        return Bundle().apply { putString("b64", Base64.encodeToString(answer.toString().toByteArray(), Base64.NO_WRAP)) }
    }

    private fun parse(arg: String?): JSONObject {
        val text = if (arg?.startsWith(B64) == true) String(Base64.decode(arg.removePrefix(B64), Base64.DEFAULT)) else arg.orEmpty()
        return if (text.isBlank()) JSONObject() else JSONObject(text)
    }

    private fun run(ctx: Context, method: String, a: JSONObject): Any = when (method) {
        "state" -> onMain { state(ctx) }
        "settings" -> settings(ctx)
        "set" -> set(ctx, a)
        "board" -> board(ctx, a)
        // the engine's configuration of the app's settings, for an engine on the PC; its camera is the stream's
        "engine_config" -> JSONObject(AppSettings.load(ctx).nativeConfig(null)).apply { remove("camera") }
        "hosted" -> onMain { hosted(ctx, a) }
        "layer" -> onMain { layer(a.optString("look")) }
        "open" -> onMain { open(a.optString("screen")) }
        "act" -> onMain { act(a.optString("action")) }
        "scans" -> scans(ctx)
        "delete_scan" -> deleteScan(ctx, a.optString("name"))
        else -> throw Refused("no method $method")
    }

    /** Runs [block] on the main thread and waits for it: the screens and the hosted service live there. */
    private fun <T> onMain(block: () -> T): T {
        var out: Result<T>? = null
        val done = CountDownLatch(1)
        main.post {
            out = runCatching(block)
            done.countDown()
        }
        if (!done.await(MAIN_WAIT_MS, TimeUnit.MILLISECONDS)) throw Refused("the app's main thread does not answer")
        return out!!.getOrThrow()
    }

    // ── what the phone is doing ─────────────────────────────────────────────

    private fun state(ctx: Context): JSONObject {
        val service = HostedService.instance
        val st = AppSettings.load(ctx)
        return JSONObject()
            .put("app_version", installedVersion(ctx))
            .put("phone_number", st.phoneNumber ?: JSONObject.NULL)
            .put("front", Screens.front?.javaClass?.simpleName ?: JSONObject.NULL)
            .put("permissions", JSONObject().put("camera", granted(ctx, Manifest.permission.CAMERA)))
            .put("hosted", JSONObject()
                .put("on", service != null)
                .put("url", service?.address?.let { "http://$it:${service.port}" } ?: JSONObject.NULL)
                .put("stream_port", service?.streamPort ?: JSONObject.NULL)
                .put("problem", service?.problem ?: JSONObject.NULL)
                .put("camera", service?.camera?.state()?.state ?: JSONObject.NULL))
            .put("cameras", cameras(ctx))
            .put("scan", Screens.scan?.remoteState() ?: JSONObject.NULL)
    }

    /** The back cameras, and which of them the hosted mode gives a PC. */
    private fun cameras(ctx: Context): JSONArray {
        val lenses = HostedCameras.lenses(ctx.getSystemService(CameraManager::class.java))
        val chosen = HostedLens.choose(PreferenceManager.getDefaultSharedPreferences(ctx).getString(HostedCameras.PREF, null), lenses)?.id
        return JSONArray(lenses.map { l ->
            JSONObject().put("id", l.id).put("lens", l.kind).put("hosted", l.id == chosen)
                .put("still_size", l.stillSize?.let { JSONArray(listOf(it.first, it.second)) } ?: JSONObject.NULL)
                .put("focus_fixed", l.focusFixed).put("manual_sensor", l.manualSensor).put("exposure_by_trial", l.byTrial)
        })
    }

    private fun granted(ctx: Context, permission: String) =
        ContextCompat.checkSelfPermission(ctx, permission) == PackageManager.PERMISSION_GRANTED

    // ── the hosted mode and the screens ─────────────────────────────────────

    /** The hosted mode on (`camera`: which of the phone's cameras the PC gets) or off, as its screen's button does it. */
    private fun hosted(ctx: Context, a: JSONObject): JSONObject {
        if (!a.optBoolean("on", true)) {
            HostedService.stop(ctx)
            return JSONObject().put("on", false)
        }
        val camera = a.optString("camera").ifEmpty { null }
        if (camera != null) {
            val ids = HostedCameras.lenses(ctx.getSystemService(CameraManager::class.java)).map { it.id }
            if (camera !in ids) throw Refused("no camera $camera: this phone has ${ids.joinToString(", ")}")
            // the PC is told of one camera for as long as the mode is on
            val now = HostedService.instance?.camera?.state()?.cameraId
            if (now != null && now != camera) throw Refused("hosted mode is on with camera $now: turn it off first")
            PreferenceManager.getDefaultSharedPreferences(ctx).edit { putString(HostedCameras.PREF, camera) }
        }
        if (!HostedService.active) {
            if (OpenSessions.anyOpen()) throw Refused("a scan is still open on the phone: finish or discard it first")
            if (!granted(ctx, Manifest.permission.CAMERA)) throw Refused("the app may not use the camera yet: allow it on the phone, or phone.py grant")
            // the system lets a service take the camera only while the app is on screen
            val front = front()
            if (front !is HostedActivity) front.startActivity(Intent(front, HostedActivity::class.java))
            HostedService.start(front)
        }
        return JSONObject().put("on", true)
    }

    /** What is scanned laid over the picture, as the hosted screen's button does it: `model`, `tint` or `off`. */
    private fun layer(look: String): JSONObject {
        val screen = Screens.front as? HostedActivity ?: throw Refused("the hosted screen is not in front: open it first")
        screen.remoteLayer(look)?.let { throw Refused(it) }
        return JSONObject().put("look", look)
    }

    private fun front(): Activity = Screens.front ?: throw Refused("the app is not on the phone's screen: bring it to the front first")

    private fun open(screen: String): JSONObject {
        val front = front()
        val to = when (screen) {
            "scan" -> if (HostedService.active) throw Refused("hosted mode is on: turn it off first") else MainActivity::class.java
            "hosted" -> HostedActivity::class.java
            "settings" -> SettingsActivity::class.java
            "library" -> LibraryActivity::class.java
            else -> throw Refused("no screen $screen: scan, hosted, settings or library")
        }
        if (front.javaClass != to) {
            // the scan screen is the one the others were opened from: gone back to, not opened again
            front.startActivity(Intent(front, to).addFlags(Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP))
        }
        return JSONObject().put("screen", screen)
    }

    private fun act(action: String): JSONObject {
        val screen = Screens.front as? RemoteScreen ?: throw Refused("the scan screen is not in front: open it first")
        screen.remoteAct(action)?.let { throw Refused(it) }
        return screen.remoteState()
    }

    // ── settings ────────────────────────────────────────────────────────────

    private fun settings(ctx: Context): JSONObject {
        val stored = PreferenceManager.getDefaultSharedPreferences(ctx).all
        return JSONObject().apply {
            for (r in SettingRules.of(ctx).values) put(r.key, r.describe(stored[r.key]))
        }
    }

    /** `{key: value, …}`: every one is checked before any is stored. */
    private fun set(ctx: Context, a: JSONObject): JSONObject {
        val rules = SettingRules.of(ctx)
        val new = LinkedHashMap<String, Any>()
        for (k in a.keys()) {
            val r = rules[k] ?: throw Refused("no setting $k")
            new[k] = try {
                r.read(a.get(k))
            } catch (e: IllegalArgumentException) {
                throw Refused("$k: ${e.message}")
            }
        }
        val camera = new["camera_id"] as String?
        if (!camera.isNullOrEmpty()) {
            val ids = CameraInfo.backCameraIds(ctx.getSystemService(CameraManager::class.java))
            if (camera !in ids) throw Refused("camera_id: this phone has ${ids.joinToString(", ")}")
        }
        PreferenceManager.getDefaultSharedPreferences(ctx).edit {
            for ((k, v) in new) when (v) {
                is Boolean -> putBoolean(k, v)
                is Int -> putInt(k, v)
                else -> putString(k, v as String)
            }
        }
        onMain { Screens.scan?.remoteSettingsChanged() }
        return JSONObject(new as Map<*, *>)
    }

    /** A printed board by its paper size, as the Board step's list has them. */
    private fun board(ctx: Context, a: JSONObject): JSONObject {
        val paper = a.optString("paper")
        val p = AppSettings.BOARD_PRESETS.firstOrNull { it.paper.equals(paper, ignoreCase = true) }
            ?: throw Refused("no board $paper: ${AppSettings.BOARD_PRESETS.joinToString(", ") { it.paper }}, or set board_squares_x and the others")
        AppSettings.saveBoard(ctx, p.board)
        onMain { Screens.scan?.remoteSettingsChanged() }
        return JSONObject().put("board", p.label)
    }

    // ── the scans on the phone ──────────────────────────────────────────────

    private fun library(ctx: Context) = ScanLibrary.list(ctx.getExternalFilesDir(null) ?: throw Refused("the phone's storage is not there"))

    private fun scans(ctx: Context) = JSONArray(library(ctx).map { i ->
        val raw = i.dir?.let(CaptureFiles::of).orEmpty()
        JSONObject().put("name", i.name).put("captured_ms", i.captured).put("session", i.isSession)
            .put("points", i.points ?: JSONObject.NULL).put("photos", i.photos.size).put("copied", i.copied)
            .put("open", i.dir?.name?.let(OpenSessions::isOpen) == true)
            .put("path", i.root?.absolutePath ?: JSONObject.NULL)
            .put("raw", JSONArray(raw.map(File::getAbsolutePath)))
            .put("bytes", (listOfNotNull(i.root) + raw).sumOf { f -> f.walkTopDown().filter(File::isFile).sumOf(File::length) })
    })

    private fun deleteScan(ctx: Context, name: String): JSONObject {
        val item = library(ctx).firstOrNull { it.name == name } ?: throw Refused("no scan $name on the phone")
        if (item.dir?.name?.let(OpenSessions::isOpen) == true) throw Refused("scan $name is still open: finish or discard it first")
        if (!ScanLibrary.delete(item)) throw Refused("scan $name could not be deleted whole")
        return JSONObject().put("deleted", name)
    }

    // the provider has no rows and no files: only call
    override fun query(uri: Uri, projection: Array<out String>?, selection: String?, selectionArgs: Array<out String>?, sortOrder: String?): Cursor? = null
    override fun getType(uri: Uri): String? = null
    override fun insert(uri: Uri, values: ContentValues?): Uri? = null
    override fun delete(uri: Uri, selection: String?, selectionArgs: Array<out String>?) = 0
    override fun update(uri: Uri, values: ContentValues?, selection: String?, selectionArgs: Array<out String>?) = 0

    /** Which of the app's screens is in front, and the scan screen while there is one; on the main thread. */
    private object Screens : Application.ActivityLifecycleCallbacks {
        var front: Activity? = null
            private set
        var scan: RemoteScreen? = null
            private set

        override fun onActivityCreated(activity: Activity, savedInstanceState: Bundle?) {
            if (activity is RemoteScreen) scan = activity
        }

        override fun onActivityResumed(activity: Activity) {
            front = activity
        }

        override fun onActivityPaused(activity: Activity) {
            if (front === activity) front = null
        }

        override fun onActivityDestroyed(activity: Activity) {
            if (scan === activity) scan = null
        }

        override fun onActivityStarted(activity: Activity) {}
        override fun onActivityStopped(activity: Activity) {}
        override fun onActivitySaveInstanceState(activity: Activity, outState: Bundle) {}
    }

    private companion object {
        const val TAG = "EasyScanner"
        const val B64 = "b64:"
        const val MAIN_WAIT_MS = 10_000L
    }
}
