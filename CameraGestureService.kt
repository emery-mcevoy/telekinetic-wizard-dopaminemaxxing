package com.emery.reelsgesture

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Intent
import android.content.pm.ServiceInfo
import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.Build
import android.os.IBinder
import android.os.SystemClock
import android.util.Size
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.app.NotificationCompat
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.LifecycleRegistry
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.framework.image.MPImage
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.gesturerecognizer.GestureRecognizer
import com.google.mediapipe.tasks.vision.gesturerecognizer.GestureRecognizerResult
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors
import kotlin.math.max

class CameraGestureService : Service(), LifecycleOwner {

    companion object {
        const val ACTION_STOP = "com.emery.reelsgesture.STOP"
        private const val CHANNEL_ID = "reels_gesture_cam"
        private const val NOTIF_ID = 4102

        @Volatile
        var activeInstance: CameraGestureService? = null
            private set

        val isRunning: Boolean
            get() = activeInstance != null
    }

    private val lifecycleRegistry = LifecycleRegistry(this)
    override val lifecycle: Lifecycle
        get() = lifecycleRegistry

    private val cameraExecutor = Executors.newSingleThreadExecutor()
    private var cameraProvider: ProcessCameraProvider? = null
    private var previewUseCase: Preview? = null
    private var analysisUseCase: ImageAnalysis? = null

    private var recognizer: GestureRecognizer? = null
    private var activeDelegateName = "GPU"
    private var lastSubmittedTs = 0L
    private val frameStartMap = ConcurrentHashMap<Long, Long>()

    @Volatile private var uiCallback: ((TelemetryFrame) -> Unit)? = null
    @Volatile private var surfaceProvider: Preview.SurfaceProvider? = null

    private val gestureEngine = GestureEngine { action, _ ->
        if (action != ReelsAction.NONE) {
            ReelsAccessibilityService.instance?.executeAction(action)
        }
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        activeInstance = this
        lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_CREATE)
        lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_START)
        lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_RESUME)

        startForegroundWithCameraType()
        cameraExecutor.execute { initMediaPipeRecognizer() }
        startCameraPipeline()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) {
            stopSelf()
            return START_NOT_STICKY
        }
        return START_STICKY
    }

    override fun onDestroy() {
        if (activeInstance === this) activeInstance = null
        uiCallback = null
        surfaceProvider = null
        cameraProvider?.unbindAll()
        lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_PAUSE)
        lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_STOP)
        lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_DESTROY)

        cameraExecutor.execute {
            recognizer?.close()
            recognizer = null
        }
        cameraExecutor.shutdown()
        super.onDestroy()
    }

    fun attachForegroundUi(
        provider: Preview.SurfaceProvider,
        onTelemetry: (TelemetryFrame) -> Unit
    ) {
        surfaceProvider = provider
        uiCallback = onTelemetry
        ContextCompat.getMainExecutor(this).execute {
            bindCameraUseCases()
        }
    }

    fun detachForegroundUi() {
        uiCallback = null
        surfaceProvider = null
        val cp = cameraProvider ?: return
        val prev = previewUseCase ?: return
        ContextCompat.getMainExecutor(this).execute {
            try {
                cp.unbind(prev)
                previewUseCase = null
            } catch (_: Throwable) {}
        }
    }

    private fun initMediaPipeRecognizer() {
        recognizer?.close()
        recognizer = try {
            activeDelegateName = "GPU"
            buildRecognizer(Delegate.GPU)
        } catch (_: Throwable) {
            activeDelegateName = "CPU"
            buildRecognizer(Delegate.CPU)
        }
    }

    private fun buildRecognizer(delegate: Delegate): GestureRecognizer {
        val base = BaseOptions.builder()
            .setModelAssetPath("gesture_recognizer.task")
            .setDelegate(delegate)
            .build()

        val options = GestureRecognizer.GestureRecognizerOptions.builder()
            .setBaseOptions(base)
            .setRunningMode(RunningMode.LIVE_STREAM)
            .setNumHands(4)
            .setMinHandDetectionConfidence(0.45f)
            .setMinHandPresenceConfidence(0.45f)
            .setMinTrackingConfidence(0.45f)
            .setResultListener { result: GestureRecognizerResult, input: MPImage ->
                onMediaPipeResult(result, input.width, input.height)
            }
            .build()

        return GestureRecognizer.createFromOptions(this, options)
    }

    private fun startCameraPipeline() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            cameraProvider = future.get()
            bindCameraUseCases()
        }, ContextCompat.getMainExecutor(this))
    }

    private fun bindCameraUseCases() {
        val cp = cameraProvider ?: return
        cp.unbindAll()

        @Suppress("DEPRECATION")
        val analysis = ImageAnalysis.Builder()
            .setTargetResolution(Size(480, 640))
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
            .build()
            .also { it.setAnalyzer(cameraExecutor, ::analyzeFrame) }
        analysisUseCase = analysis

        val sp = surfaceProvider
        if (sp != null) {
            val prev = Preview.Builder().build().also { it.setSurfaceProvider(sp) }
            previewUseCase = prev
            cp.bindToLifecycle(this, CameraSelector.DEFAULT_FRONT_CAMERA, prev, analysis)
        } else {
            previewUseCase = null
            cp.bindToLifecycle(this, CameraSelector.DEFAULT_FRONT_CAMERA, analysis)
        }
    }

    private val rotMatrix = Matrix()

    private fun analyzeFrame(imageProxy: ImageProxy) {
        val rec = recognizer
        if (rec == null) {
            imageProxy.close()
            return
        }
        try {
            val rawBitmap = imageProxy.toBitmap()
            val rot = imageProxy.imageInfo.rotationDegrees
            val uprightBitmap = if (rot != 0) {
                rotMatrix.reset()
                rotMatrix.postRotate(rot.toFloat())
                Bitmap.createBitmap(rawBitmap, 0, 0, rawBitmap.width, rawBitmap.height, rotMatrix, false)
            } else {
                rawBitmap
            }

            val mpImage = BitmapImageBuilder(uprightBitmap).build()
            val nowUptime = max(SystemClock.uptimeMillis(), lastSubmittedTs + 1L)
            lastSubmittedTs = nowUptime
            frameStartMap[nowUptime] = SystemClock.elapsedRealtime()
            if (frameStartMap.size > 24) frameStartMap.clear()

            rec.recognizeAsync(mpImage, nowUptime)
        } catch (_: Throwable) {
        } finally {
            imageProxy.close()
        }
    }

    private fun onMediaPipeResult(result: GestureRecognizerResult, w: Int, h: Int) {
        val nowElapsed = SystemClock.elapsedRealtime()
        val startElapsed = frameStartMap.remove(result.timestampMs()) ?: nowElapsed
        val infMs = max(1L, nowElapsed - startElapsed)
        val listener = uiCallback

        val frame = gestureEngine.process(
            result = result,
            nowMs = nowElapsed,
            inferenceMs = infMs,
            delegateName = activeDelegateName,
            frameW = w,
            frameH = h,
            computeFullTelemetry = (listener != null)
        )
        listener?.invoke(frame)
    }

    private fun startForegroundWithCameraType() {
        val nm = getSystemService(NotificationManager::class.java)
        val ch = NotificationChannel(
            CHANNEL_ID,
            "Reels Gesture Camera Engine",
            NotificationManager.IMPORTANCE_LOW
        ).apply { setShowBadge(false) }
        nm.createNotificationChannel(ch)

        val openIntent = PendingIntent.getActivity(
            this, 0, Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        val stopIntent = PendingIntent.getService(
            this, 1, Intent(this, CameraGestureService::class.java).apply { action = ACTION_STOP },
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )

        val notif: Notification = NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_menu_camera)
            .setContentTitle("Reels Gesture AI Active")
            .setContentText("Zero-UI stealth tracking ready for Instagram Reels")
            .setOngoing(true)
            .setSilent(true)
            .setContentIntent(openIntent)
            .addAction(android.R.drawable.ic_media_pause, "Stop", stopIntent)
            .build()

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            startForeground(NOTIF_ID, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_CAMERA)
        } else {
            startForeground(NOTIF_ID, notif)
        }
    }
}
