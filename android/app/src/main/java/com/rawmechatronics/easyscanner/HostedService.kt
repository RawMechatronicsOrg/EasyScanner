package com.rawmechatronics.easyscanner

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.net.ConnectivityManager
import android.net.LinkProperties
import android.net.Network
import android.net.NetworkCapabilities
import android.net.NetworkRequest
import android.net.wifi.WifiManager
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.PowerManager
import android.util.Log
import androidx.core.app.NotificationCompat
import androidx.core.content.ContextCompat
import androidx.preference.PreferenceManager
import java.io.File
import java.io.IOException
import java.net.Inet4Address
import java.net.InetAddress

/**
 * The hosted mode: while this service runs, a PC controls the phone over
 * `easyscanner.hosted` ([HostedApi]) — it locks the camera and asks for
 * stills, film and the motion sensors. A foreground service with a visible
 * notification, because it holds the camera and listens on the network for
 * as long as it is on, also with the screen elsewhere.
 *
 * It listens on the Wi-Fi interface's own address and nowhere else, and only
 * while the mode is on. The PC's client sends no credentials, so there is
 * no token: who can reach the phone on that network can use its camera. The
 * app's own scan stands still while it runs ([active]).
 */
class HostedService : Service() {
    /** What the screen shows; read on the main thread. */
    @Volatile var address: String? = null
        private set
    @Volatile var port = HostedApi.DEFAULT_PORT
        private set
    /** The port a stream's host connects to: never [port]. */
    @Volatile var streamPort = HostedApi.DEFAULT_STREAM_PORT
        private set
    /** Why the node is not listening, when it is not. */
    @Volatile var problem: String? = null
        private set
    @Volatile var camera: HostedCamera2? = null
        private set
    /** The mode's hold on the camera ([SensorHead.lease]) from its open to its close; on the main thread. */
    private var hold: CameraLease.Hold? = null

    private var node: HostedApi? = null

    /** What the screen shows of a live stream while one is open ([HostedStreamer]); null while the node is not up. */
    val streamScreen: StreamScreen? get() = node?.streamScreen
    private var server: HostedHttpServer? = null
    private var wake: PowerManager.WakeLock? = null
    private var wifiLock: WifiManager.WifiLock? = null
    private val main = Handler(Looper.getMainLooper())
    private lateinit var connectivity: ConnectivityManager
    private var started = false

    /** The Wi-Fi networks that are up and their addresses; on the main thread. */
    private val links = LinkedHashMap<Network, InetAddress?>()
    /** The one of them the listener is on; a recording's clock exchanges go over it too. */
    @Volatile private var bound: Network? = null

    private val wifiCallback = object : ConnectivityManager.NetworkCallback() {
        override fun onLinkPropertiesChanged(network: Network, link: LinkProperties) {
            val ip = ipv4(link)
            main.post {
                links[network] = ip
                choose()
            }
        }

        override fun onLost(network: Network) {
            main.post {
                links.remove(network)
                choose()
            }
        }
    }

    /**
     * The listener stays on the network it is on for as long as that one has
     * an address, and moves to another Wi-Fi network only when it has not: a
     * phone that changes access points has the new network before it loses
     * the old one, and the loss of the old one must not stop the listener.
     */
    private fun choose() {
        val next = bound?.takeIf { links[it] != null } ?: links.entries.firstOrNull { it.value != null }?.key
        bound = next
        listenOn(next?.let { links[it] })
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) {
            stopSelf()
            return START_NOT_STICKY
        }
        if (started) return START_NOT_STICKY
        started = true
        try {
            val notice = notification(getString(R.string.node_starting))
            // the camera type exists from Android 11 on; Android 10 knows no type for it
            if (Build.VERSION.SDK_INT >= 30) startForeground(NOTIFICATION_ID, notice, ServiceInfo.FOREGROUND_SERVICE_TYPE_CAMERA)
            else startForeground(NOTIFICATION_ID, notice)
        } catch (e: RuntimeException) {
            // no camera permission, or started from the background: the mode cannot run
            problem = e.message
            stopSelf()
            return START_NOT_STICKY
        }
        instance = this

        val prefs = PreferenceManager.getDefaultSharedPreferences(this)
        port = prefs.getString("node_port", null)?.trim()?.toIntOrNull()?.takeIf { it in 1024..65535 } ?: HostedApi.DEFAULT_PORT
        streamPort = (prefs.getString("node_stream_port", null)?.trim()?.toIntOrNull()?.takeIf { it in 1024..65535 } ?: HostedApi.DEFAULT_STREAM_PORT)
            // never the hosted port: the next one when it is
            .let { if (it != port) it else if (it < 65535) it + 1 else it - 1 }
        // the camera chosen on the mode's screen, else the main rear one — not the one the app's own scans use
        val id = try {
            HostedCameras.chosen(this)?.id
        } catch (e: Exception) {
            null
        }
        if (id == null) {
            problem = getString(R.string.no_camera)
        } else {
            // a camera the system will not describe (switched off by a policy) is said, not crashed on
            val cam = try {
                HostedCamera2(this, id)
            } catch (e: Exception) {
                problem = getString(R.string.node_camera_failed, e.message ?: e.javaClass.simpleName)
                null
            }
            if (cam != null) {
                camera = cam
                // "0.3.1+installed.20261119T1930Z": the install time tells debug builds apart
                val version = installedVersion(this)
                node = HostedApi(
                    cam, File(cacheDir, "node-shots"), version,
                    // the recordings are large, and kept until the PC has fetched them: not in the cache
                    recordings = File(getExternalFilesDir(null) ?: filesDir, "node-recordings"),
                    // the clock reference is on the Wi-Fi, which may have no internet: the exchanges go there, not to mobile data
                    clockClient = { url -> ClockClient(url, open = { u -> bound?.openConnection(u) ?: u.openConnection() }, resolve = { h -> bound?.getAllByName(h) ?: java.net.InetAddress.getAllByName(h) }) },
                    streamPort = streamPort,
                    // a stream's host connects where the node's requests come in: the Wi-Fi address and nowhere else
                    streamSocket = { p ->
                        val at = address ?: throw IOException("the phone has no Wi-Fi address")
                        java.net.ServerSocket(p, 1, InetAddress.getByName(at))
                    },
                    appScanOpen = OpenSessions::anyOpen,
                    calibrationDir = filesDir,
                    deviceInfo = { HostedApi.buildInfo().put("phone_number", AppSettings.phoneNumber(this) ?: org.json.JSONObject.NULL) },
                )
                takeCamera(cam)
            }
        }

        wake = getSystemService(PowerManager::class.java).newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "easyscanner:capture-node")
            // released when the mode stops; the limit is for a service that dies without getting there
            .apply { acquire(WAKE_LIMIT_MS) }
        wifiLock = applicationContext.getSystemService(WifiManager::class.java)
            .createWifiLock(WifiManager.WIFI_MODE_FULL_LOW_LATENCY, "easyscanner:capture-node").apply { acquire() }

        connectivity = getSystemService(ConnectivityManager::class.java)
        val wifi = NetworkRequest.Builder().addTransportType(NetworkCapabilities.TRANSPORT_WIFI)
            .removeCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET).build()
        connectivity.registerNetworkCallback(wifi, wifiCallback)
        if (address == null && problem == null) problem = getString(R.string.node_no_wifi)
        return START_NOT_STICKY
    }

    /**
     * Opens [cam] once the camera is this mode's ([SensorHead.lease]): the
     * scan screen that has it is asked to close it, and the open waits until
     * it has, so the two never have the camera open at once (R7). Meanwhile
     * the camera says `opening`.
     */
    private fun takeCamera(cam: HostedCamera2) {
        Thread({
            // hosted mode gives the camera up only when it stops: another's asking changes nothing
            val h = SensorHead.lease.acquire(HOSTED_MODE) {}
            main.post {
                h.late?.let { Log.w(TAG, it) }
                if (camera !== cam) {
                    // stopped while it waited: the camera was never opened
                    h.release()
                } else {
                    hold = h
                    cam.open()
                }
            }
        }, "node-camera-lease").start()
    }

    /** (Re)starts the listener on [ip], the Wi-Fi interface's address; with null it stops listening. */
    private fun listenOn(ip: InetAddress?) {
        val n = node ?: return
        if (ip?.hostAddress == address && server != null) return
        server?.close()
        server = null
        // a stream listens on the address it opened on: another address ends it, and the PC opens one there; with none
        // for a while (a short Wi-Fi drop) it waits for its host, and gives up after 60 s as any stream without one does
        ip?.hostAddress?.let { next -> Thread({ runCatching { n.addressChanged(next) } }, "node-stream-address").start() }
        address = null
        if (ip == null) {
            problem = getString(R.string.node_no_wifi)
        } else {
            try {
                server = HostedHttpServer(ip, port) { n.handle(it) }
                address = ip.hostAddress
                problem = null
            } catch (e: IOException) {
                problem = getString(R.string.node_port_busy, port, e.message ?: "")
            }
        }
        getSystemService(NotificationManager::class.java).notify(NOTIFICATION_ID, notification(statusLine()))
    }

    private fun ipv4(link: LinkProperties): InetAddress? =
        link.linkAddresses.map { it.address }.firstOrNull { it is Inet4Address && !it.isLoopbackAddress }

    fun statusLine(): String = address?.let { getString(R.string.node_serving, "http://$it:$port") } ?: (problem ?: getString(R.string.node_starting))

    private fun notification(text: String): Notification {
        val manager = getSystemService(NotificationManager::class.java)
        manager.createNotificationChannel(NotificationChannel(CHANNEL, getString(R.string.node_title), NotificationManager.IMPORTANCE_LOW))
        val open = PendingIntent.getActivity(
            this, 0, Intent(this, HostedActivity::class.java), PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        val stop = PendingIntent.getService(
            this, 1, Intent(this, HostedService::class.java).setAction(ACTION_STOP), PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        return NotificationCompat.Builder(this, CHANNEL)
            .setSmallIcon(android.R.drawable.ic_menu_camera)
            .setContentTitle(getString(R.string.node_title))
            .setContentText(text)
            .setStyle(NotificationCompat.BigTextStyle().bigText(text))
            .setOngoing(true)
            .setContentIntent(open)
            .addAction(0, getString(R.string.node_stop), stop)
            .build()
    }

    override fun onDestroy() {
        if (instance === this) instance = null
        if (started) {
            try {
                connectivity.unregisterNetworkCallback(wifiCallback)
            } catch (_: RuntimeException) {
            }
        }
        // the listener first: no request reaches a camera that is closing
        server?.close()
        server = null
        node?.close()
        node = null
        // the camera passes on once its device is closed, a late open's too; a close that never ends is
        // capped by the lease itself: the next holder takes the camera after CameraLease.WAIT_MS
        val h = hold
        hold = null
        camera?.close { h?.release() }
        camera = null
        address = null
        wake?.let { if (it.isHeld) it.release() }
        wifiLock?.let { if (it.isHeld) it.release() }
        super.onDestroy()
    }

    companion object {
        /** The notification channel's id; the phone keeps a channel by its id, so it stays as earlier versions made it. */
        private const val CHANNEL = "capture_node"
        private const val NOTIFICATION_ID = 7201
        private const val ACTION_STOP = "com.rawmechatronics.easyscanner.NODE_STOP"
        private const val WAKE_LIMIT_MS = 12 * 60 * 60 * 1000L
        private const val TAG = "EasyScanner"
        /** Who this mode is to the camera's lease. */
        private const val HOSTED_MODE = "hosted mode"

        /** The running service, or null: the mode is on exactly while this is set. */
        @Volatile var instance: HostedService? = null
            private set

        /** A PC controls the phone right now: the app's own camera use stands still. */
        val active get() = instance != null

        fun start(context: Context) = ContextCompat.startForegroundService(context, Intent(context, HostedService::class.java))

        fun stop(context: Context) {
            context.stopService(Intent(context, HostedService::class.java))
        }
    }
}
