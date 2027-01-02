package com.rawmechatronics.highspeedprobe

import android.app.Activity
import android.graphics.SurfaceTexture
import android.os.Bundle
import android.view.Surface
import android.view.SurfaceHolder
import android.view.SurfaceView
import android.view.TextureView
import android.view.WindowManager

/**
 * One run of the camera, as the intent's extras ask ([Ask]), then the app
 * closes itself. No buttons: the PC starts it over adb and fetches the files.
 */
class ProbeActivity : Activity(), SurfaceHolder.Callback, TextureView.SurfaceTextureListener {
    private lateinit var ask: Ask
    private var probe: Probe? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // of this window alone: the phone's own screen settings stay
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        setShowWhenLocked(true)
        setTurnScreenOn(true)
        ask = Ask.of(intent)
        if (ask.into == "texture") {
            setContentView(TextureView(this).also { it.surfaceTextureListener = this })
        } else {
            val view = SurfaceView(this)
            view.holder.setFixedSize(ask.width, ask.height)
            view.holder.addCallback(this)
            setContentView(view)
        }
    }

    // called once the app is on the screen: only such a one is given the camera
    private fun begin(screen: Surface) {
        if (probe == null) probe = Probe(this, ask, screen) { runOnUiThread { finishAndRemoveTask() } }.also { it.start() }
    }

    override fun surfaceCreated(holder: SurfaceHolder) = Unit

    override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {
        if (width == ask.width && height == ask.height) begin(holder.surface)
    }

    override fun surfaceDestroyed(holder: SurfaceHolder) = Unit

    override fun onSurfaceTextureAvailable(texture: SurfaceTexture, width: Int, height: Int) {
        texture.setDefaultBufferSize(ask.width, ask.height)
        begin(Surface(texture))
    }

    override fun onSurfaceTextureSizeChanged(texture: SurfaceTexture, width: Int, height: Int) = Unit

    override fun onSurfaceTextureDestroyed(texture: SurfaceTexture) = true

    override fun onSurfaceTextureUpdated(texture: SurfaceTexture) = Unit

    override fun onStop() {
        super.onStop()
        probe?.end("the app left the screen")
    }
}
