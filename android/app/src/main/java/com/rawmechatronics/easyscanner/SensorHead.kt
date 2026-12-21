package com.rawmechatronics.easyscanner

import android.content.Context
import android.hardware.SensorManager
import android.hardware.camera2.CameraManager
import android.os.Handler
import android.os.Looper
import java.util.concurrent.atomic.AtomicBoolean

/**
 * The phone's sensors, once per process (`docs/SENSOR_HEAD.md`, "What
 * SensorHead owns"): the [lease] on the camera devices, the [clock] and the
 * one [imu] source, which the scan screen and hosted mode each read through
 * a cursor of their own. The camera drivers stay with the scan screen and
 * hosted mode; each takes the camera through the lease.
 */
object SensorHead {
    /** The phone's clocks. */
    val clock: SensorClock get() = SensorClock.phone

    /** Who holds the camera: the scan screen or hosted mode, one at a time. */
    val lease = CameraLease()

    private var imuSource: ImuSource? = null

    /**
     * The gyroscope and accelerometer, one source for the process (R6): the
     * app's own scan reads it as it is ([ImuSource.start], [ImuSource.drain];
     * a screen that goes stops it and leaves it for the next), and hosted
     * mode's recordings and streams each through a cursor of its own
     * ([ImuSource.cursor]), so no consumer takes samples from another.
     */
    @Synchronized
    fun imu(context: Context): ImuSource =
        imuSource ?: ImuSource.of(context.applicationContext.getSystemService(SensorManager::class.java)).also { imuSource = it }

    /**
     * Gives [hold] back once camera [id] is free in the camera service, its
     * close having been asked before this: the availability callback says
     * so, at once for a camera nobody has open. After [CLOSE_WAIT_MS] it is
     * given back anyway (another app took the camera meanwhile, which the
     * next holder hears from the camera itself).
     */
    fun releaseWhenClosed(context: Context, hold: CameraLease.Hold, id: String?) {
        if (id == null) {
            hold.release()
            return
        }
        val mgr = context.applicationContext.getSystemService(CameraManager::class.java)
        val main = Handler(Looper.getMainLooper())
        val done = AtomicBoolean(false)
        val callback = object : CameraManager.AvailabilityCallback() {
            override fun onCameraAvailable(cameraId: String) {
                if (cameraId == id) finish()
            }

            fun finish() {
                if (!done.compareAndSet(false, true)) return
                mgr.unregisterAvailabilityCallback(this)
                hold.release()
            }
        }
        mgr.registerAvailabilityCallback(callback, main)
        main.postDelayed({ callback.finish() }, CLOSE_WAIT_MS)
    }

    /** How long [releaseWhenClosed] waits for the camera to be free: less than the lease's wait, so a holder that closed is never late. */
    const val CLOSE_WAIT_MS = 2000L
}
