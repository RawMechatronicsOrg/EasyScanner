package com.rawmechatronics.easyscanner

import android.content.Context
import android.hardware.SensorManager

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
}
