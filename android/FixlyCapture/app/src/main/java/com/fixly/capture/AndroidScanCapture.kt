package com.fixly.capture

import android.content.Context
import com.google.ar.core.Camera
import com.google.ar.core.Config
import com.google.ar.core.Frame
import com.google.ar.core.Session

data class AndroidScanCapabilities(
    val rgbAvailable: Boolean = true,
    val depthAvailable: Boolean,
)

data class AndroidScanFrameMetadata(
    val timestampNanos: Long,
    val focalLengthPixels: FloatArray,
    val principalPointPixels: FloatArray,
    val poseMatrix: FloatArray,
    val hasDepth: Boolean,
)

/**
 * ARCore capability and metadata layer for an Android host app.
 * The host app must request camera permission, capture RGB frames, obtain user consent, and
 * upload the frames plus this metadata to the backend. It must never label RGB-only data as depth.
 */
class AndroidScanCapture(context: Context) : AutoCloseable {
    private val session = Session(context)
    val capabilities = AndroidScanCapabilities(
        depthAvailable = session.isDepthModeSupported(Config.DepthMode.AUTOMATIC),
    )

    fun start() {
        val config = Config(session)
        if (capabilities.depthAvailable) config.depthMode = Config.DepthMode.AUTOMATIC
        session.configure(config)
        session.resume()
    }

    fun metadata(frame: Frame): AndroidScanFrameMetadata {
        val camera: Camera = frame.camera
        val intrinsics = camera.imageIntrinsics
        return AndroidScanFrameMetadata(
            timestampNanos = frame.timestamp,
            focalLengthPixels = intrinsics.focalLength,
            principalPointPixels = intrinsics.principalPoint,
            poseMatrix = FloatArray(16).also { camera.pose.toMatrix(it, 0) },
            hasDepth = capabilities.depthAvailable,
        )
    }

    override fun close() {
        session.close()
    }
}
