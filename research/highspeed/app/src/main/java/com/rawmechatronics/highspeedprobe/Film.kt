package com.rawmechatronics.highspeedprobe

import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.media.MediaMuxer
import android.os.Handler
import android.os.HandlerThread
import android.view.Surface
import org.json.JSONObject
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

/** The camera's pictures into an H.264 file, each frame's time as the encoder had it into [log]. */
class Film(file: File, ask: Ask, private val log: (JSONObject) -> Unit) {
    private val thread = HandlerThread("film").apply { start() }
    private val muxer = MediaMuxer(file.path, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
    private val codec = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
    private val over = CountDownLatch(1)
    private var track = -1
    private var firstUs = -1L
    val surface: Surface

    init {
        val f = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, ask.width, ask.height)
        f.setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface)
        f.setInteger(MediaFormat.KEY_FRAME_RATE, ask.fps)
        f.setInteger(MediaFormat.KEY_OPERATING_RATE, ask.fps)
        f.setInteger(MediaFormat.KEY_PRIORITY, 0)
        f.setInteger(MediaFormat.KEY_BIT_RATE, ask.bitRate)
        f.setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, ask.keyFrameS)
        f.setInteger(MediaFormat.KEY_MAX_B_FRAMES, 0)
        codec.setCallback(object : MediaCodec.Callback() {
            override fun onInputBufferAvailable(c: MediaCodec, index: Int) = Unit

            override fun onOutputFormatChanged(c: MediaCodec, format: MediaFormat) {
                track = muxer.addTrack(format)
                muxer.start()
            }

            override fun onOutputBufferAvailable(c: MediaCodec, index: Int, info: MediaCodec.BufferInfo) {
                val config = info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG != 0
                if (info.size > 0 && !config && track >= 0) {
                    log(JSONObject().put("k", "encoded").put("pts_us", info.presentationTimeUs))
                    if (firstUs < 0) firstUs = info.presentationTimeUs
                    info.presentationTimeUs -= firstUs
                    muxer.writeSampleData(track, c.getOutputBuffer(index)!!, info)
                }
                c.releaseOutputBuffer(index, false)
                if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) over.countDown()
            }

            override fun onError(c: MediaCodec, e: MediaCodec.CodecException) {
                log(JSONObject().put("k", "encoder_error").put("why", e.toString()))
                over.countDown()
            }
        }, Handler(thread.looper))
        codec.configure(f, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
        surface = codec.createInputSurface()
        codec.start()
    }

    /** After the camera's session is closed. Whether the file has pictures. */
    fun close(): Boolean {
        codec.signalEndOfInputStream()
        over.await(3, TimeUnit.SECONDS)
        codec.stop()
        codec.release()
        surface.release()
        thread.quitSafely()
        if (track >= 0) muxer.stop()
        muxer.release()
        return track >= 0
    }
}
