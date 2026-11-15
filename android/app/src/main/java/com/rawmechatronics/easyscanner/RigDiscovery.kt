package com.rawmechatronics.easyscanner

import android.content.Context
import android.net.nsd.NsdManager
import android.net.nsd.NsdServiceInfo
import android.net.wifi.WifiManager
import android.os.Build
import android.os.Handler
import android.os.Looper
import java.net.Inet4Address

/** A rig that answered the mDNS search. */
data class FoundRig(val name: String, val host: String, val port: Int) {
    /** As it goes into [RigAddress.baseUrl]. */
    val address get() = if (port == 80) host else "$host:$port"
}

/**
 * Searches the local network for rigs: the firmware advertises the service
 * `_orbiter._tcp` by mDNS (`start_mdns` in Orbiter's `orbiter_main.c`), and the
 * platform's [NsdManager] finds it. [onChange] gets the rigs in view, on the
 * main thread, whenever the list changes; [onError] the reason a search could
 * not start.
 *
 * Services are resolved one at a time: older Android versions refuse a
 * second resolve while one is running.
 */
class RigDiscovery(
    context: Context,
    private val onChange: (List<FoundRig>) -> Unit,
    private val onError: (String) -> Unit,
) {
    private val nsd = context.getSystemService(NsdManager::class.java)
    // Android 12 and older deliver mDNS answers to NsdManager only under a multicast lock
    private val multicast = context.applicationContext.getSystemService(WifiManager::class.java)
        .createMulticastLock("easyscanner-rig").apply { setReferenceCounted(false) }
    private val main = Handler(Looper.getMainLooper())

    private val found = LinkedHashMap<String, FoundRig>()
    private val unresolved = ArrayDeque<NsdServiceInfo>()
    private var resolving = false
    private val retries = HashMap<String, Int>()
    private var search: NsdManager.DiscoveryListener? = null

    fun start() {
        if (search != null) return
        found.clear()
        unresolved.clear()
        retries.clear()
        resolving = false
        val listener = object : NsdManager.DiscoveryListener {
            // NsdManager calls back on its own thread; a callback of a search that was stopped is dropped
            private fun onMain(block: () -> Unit) {
                main.post { if (search === this) block() }
            }

            override fun onDiscoveryStarted(serviceType: String) {}
            override fun onDiscoveryStopped(serviceType: String) {}
            override fun onStopDiscoveryFailed(serviceType: String, errorCode: Int) {}

            override fun onStartDiscoveryFailed(serviceType: String, errorCode: Int) = onMain {
                search = null
                multicast.release()
                onError("NSD error $errorCode")
            }

            override fun onServiceFound(info: NsdServiceInfo) = onMain {
                unresolved.addLast(info)
                resolveNext()
            }

            override fun onServiceLost(info: NsdServiceInfo) = onMain {
                unresolved.removeAll { it.serviceName == info.serviceName }
                if (found.remove(info.serviceName) != null) onChange(found.values.toList())
            }
        }
        search = listener
        multicast.acquire()
        try {
            nsd.discoverServices(SERVICE_TYPE, NsdManager.PROTOCOL_DNS_SD, listener)
        } catch (e: RuntimeException) {
            search = null
            multicast.release()
            onError(e.message ?: e.javaClass.simpleName)
        }
    }

    fun stop() {
        val listener = search ?: return
        search = null
        try {
            nsd.stopServiceDiscovery(listener)
        } catch (_: IllegalArgumentException) {
            // the listener was never registered: the search failed to start
        }
        multicast.release()
    }

    private fun resolveNext() {
        if (resolving) return
        val info = unresolved.removeFirstOrNull() ?: return
        val owner = search
        resolving = true
        // resolveService: deprecated since API 34 for a callback that keeps watching the
        // service; one answer is all a search needs, and it exists on every API level.
        @Suppress("DEPRECATION")
        nsd.resolveService(info, object : NsdManager.ResolveListener {
            override fun onResolveFailed(failed: NsdServiceInfo, errorCode: Int) = done(null, errorCode)
            override fun onServiceResolved(resolved: NsdServiceInfo) = done(resolved, 0)

            private fun done(resolved: NsdServiceInfo?, errorCode: Int) {
                main.post {
                    if (search !== owner) return@post
                    resolving = false
                    val host = resolved?.let { ipv4(it) }
                    if (resolved != null && host != null) {
                        retries.remove(info.serviceName)
                        found[resolved.serviceName] = FoundRig(resolved.serviceName, host, resolved.port)
                        onChange(found.values.toList())
                    }
                    // A resolve of the search before this one may still be running (screen off
                    // and on): the system then refuses a second. The service is not announced
                    // again, so it is tried again here, a few times.
                    val again = errorCode == NsdManager.FAILURE_ALREADY_ACTIVE &&
                        (retries.merge(info.serviceName, 1, Int::plus) ?: 1) <= RESOLVE_RETRIES
                    if (again) {
                        // back in the queue only when its wait is over, so nothing resolves it sooner
                        main.postDelayed({
                            if (search === owner) {
                                unresolved.addLast(info)
                                resolveNext()
                            }
                        }, RESOLVE_RETRY_MS)
                    }
                    resolveNext()
                }
            }
        })
    }

    /** The rig's IPv4 address: what its firmware has, and what [RigAddress] takes. */
    @Suppress("DEPRECATION")
    private fun ipv4(info: NsdServiceInfo): String? {
        val all = if (Build.VERSION.SDK_INT >= 34) info.hostAddresses else listOfNotNull(info.host)
        return all.firstOrNull { it is Inet4Address }?.hostAddress
    }

    companion object {
        const val SERVICE_TYPE = "_orbiter._tcp"
        private const val RESOLVE_RETRIES = 5
        private const val RESOLVE_RETRY_MS = 1000L
    }
}
