package com.emery.reelsgesture

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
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
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarkerResult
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

    private var handRecognizer: GestureRecognizer? = null
    private var faceLandmarker: FaceLandmarker? = null
    private var handDelegateName = "GPU"
    private var faceDelegateName = "GPU"

    @Volatile var currentMode: ControlMode = ControlMode.HAND
        private set

    private var lastSubmittedTs = 0L
    private val frameStartMap = ConcurrentHashMap<Long, Long>()

    @Volatile private var uiCallback: ((TelemetryFrame) -> Unit)? = null
    @Volatile private var surfaceProvider: Preview.SurfaceProvider? = null

    private val handEngine = GestureEngine(
        getCurrentSheetState = {
            ReelsAccessibilityService.instance?.currentSheetState ?: SheetState.NONE
        },
        onPrewarmSheetCheck = {
            ReelsAccessibilityService.instance?.prefetchSheetStateVisually()
        },
        onPrewarmSaveCheck = {
            ReelsAccessibilityService.instance?.prefetchSaveSymbolState()
        },
        onReelsAction = { action, _ ->
            if (action != ReelsAction.NONE) {
                ReelsAccessibilityService.instance?.executeAction(action)
            }
        }
    )

    private val faceEngine = FaceGestureEngine(
        getLongBlinkMs = {
            getSharedPreferences(ReelsAccessibilityService.PREFS, Context.MODE_PRIVATE)
                .getInt(ReelsAccessibilityService.KEY_LONG_BLINK_MS, 500).toLong()
        },
        getBlinkDeltaThreshold = {
            getSharedPreferences(ReelsAccessibilityService.PREFS, Context.MODE_PRIVATE)
                .getInt(ReelsAccessibilityService.KEY_BLINK_DELTA, 11) / 100f
        },
        getLipBlockThreshold = {
            getSharedPreferences(ReelsAccessibilityService.PREFS, Context.MODE_PRIVATE)
                .getInt(ReelsAccessibilityService.KEY_LIP_BLOCK, 34) / 100f
        },
        getCurrentSheetState = {
            ReelsAccessibilityService.instance?.currentSheetState ?: SheetState.NONE
        },
        onPrewarmSheetCheck = {
            ReelsAccessibilityService.instance?.prefetchSheetStateVisually()
        },
        onPrewarmSaveCheck = {
            ReelsAccessibilityService.instance?.prefetchSaveSymbolState()
        },
        onReelsAction = { action, _ ->
            if (action != ReelsAction.NONE) {
                ReelsAccessibilityService.instance?.executeAction(action)
            }
        }
    )

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        activeInstance = this
        val savedMode = getSharedPreferences(ReelsAccessibilityService.PREFS, Context.MODE_PRIVATE)
            .getString(ReelsAccessibilityService.KEY_CONTROL_MODE, "HAND")
        currentMode = if (savedMode == "FACE") ControlMode.FACE else ControlMode.HAND

        lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_CREATE)
        lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_START)
        lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_RESUME)

        startForegroundWithCameraType()
        cameraExecutor.execute { initActiveModel() }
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
            handRecognizer?.close()
            handRecognizer = null
            faceLandmarker?.close()
            faceLandmarker = null
        }
        cameraExecutor.shutdown()
        super.onDestroy()
    }

    fun setControlMode(mode: ControlMode) {
        if (currentMode == mode) return
        currentMode = mode
        getSharedPreferences(ReelsAccessibilityService.PREFS, Context.MODE_PRIVATE)
            .edit()
            .putString(ReelsAccessibilityService.KEY_CONTROL_MODE, mode.name)
            .apply()
        faceEngine.resetState()
        cameraExecutor.execute { initActiveModel() }
        updateNotificationText()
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

    private fun initActiveModel() {
        if (currentMode == ControlMode.HAND) {
            if (handRecognizer == null) {
                handRecognizer = try {
                    handDelegateName = "GPU"
                    buildHandRecognizer(Delegate.GPU)
                } catch (_: Throwable) {
                    handDelegateName = "CPU"
                    buildHandRecognizer(Delegate.CPU)
                }
            }
        } else {
            if (faceLandmarker == null) {
                faceLandmarker = try {
                    faceDelegateName = "GPU"
                    buildFaceLandmarker(Delegate.GPU)
                } catch (_: Throwable) {
                    faceDelegateName = "CPU"
                    buildFaceLandmarker(Delegate.CPU)
                }
            }
        }
    }

    private fun buildHandRecognizer(delegate: Delegate): GestureRecognizer {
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
                onHandResult(result, input.width, input.height)
            }
            .build()

        return GestureRecognizer.createFromOptions(this, options)
    }

    private fun buildFaceLandmarker(delegate: Delegate): FaceLandmarker {
        val base = BaseOptions.builder()
            .setModelAssetPath("face_landmarker.task")
            .setDelegate(delegate)
            .build()

        val options = FaceLandmarker.FaceLandmarkerOptions.builder()
            .setBaseOptions(base)
            .setRunningMode(RunningMode.LIVE_STREAM)
            .setNumFaces(3)
            .setOutputFaceBlendshapes(true)
            .setMinFaceDetectionConfidence(0.45f)
            .setMinFacePresenceConfidence(0.45f)
            .setMinTrackingConfidence(0.45f)
            .setResultListener { result: FaceLandmarkerResult, input: MPImage ->
                onFaceResult(result, input.width, input.height)
            }
            .build()

        return FaceLandmarker.createFromOptions(this, options)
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
        val mode = currentMode
        val handRec = handRecognizer
        val faceRec = faceLandmarker
        if ((mode == ControlMode.HAND && handRec == null) ||
            (mode == ControlMode.FACE && faceRec == null)
        ) {
            initActiveModel()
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

            if (mode == ControlMode.HAND) {
                handRec?.recognizeAsync(mpImage, nowUptime)
            } else {
                faceRec?.detectAsync(mpImage, nowUptime)
            }
        } catch (_: Throwable) {
        } finally {
            imageProxy.close()
        }
    }

    private fun onHandResult(result: GestureRecognizerResult, w: Int, h: Int) {
        if (currentMode != ControlMode.HAND) return
        val nowElapsed = SystemClock.elapsedRealtime()
        val startElapsed = frameStartMap.remove(result.timestampMs()) ?: nowElapsed
        val infMs = max(1L, nowElapsed - startElapsed)
        val listener = uiCallback

        val frame = handEngine.process(
            result = result,
            nowMs = nowElapsed,
            inferenceMs = infMs,
            delegateName = handDelegateName,
            frameW = w,
            frameH = h,
            computeFullTelemetry = (listener != null)
        )
        listener?.invoke(frame)
    }

    private fun onFaceResult(result: FaceLandmarkerResult, w: Int, h: Int) {
        if (currentMode != ControlMode.FACE) return
        val nowElapsed = SystemClock.elapsedRealtime()
        val startElapsed = frameStartMap.remove(result.timestampMs()) ?: nowElapsed
        val infMs = max(1L, nowElapsed - startElapsed)
        val listener = uiCallback

        val frame = faceEngine.process(
            result = result,
            nowMs = nowElapsed,
            inferenceMs = infMs,
            delegateName = faceDelegateName,
            frameW = w,
            frameH = h,
            computeFullTelemetry = (listener != null)
        )
        listener?.invoke(frame)
    }

    private fun buildNotification(): Notification {
        val openIntent = PendingIntent.getActivity(
            this, 0, Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        val stopIntent = PendingIntent.getService(
            this, 1, Intent(this, CameraGestureService::class.java).apply { action = ACTION_STOP },
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )

        val modeLabel = if (currentMode == ControlMode.FACE) "Facial Controls" else "Hand Controls"
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_menu_camera)
            .setContentTitle("Reels Gesture AI v6 ($modeLabel)")
            .setContentText("Zero-UI stealth tracking active for Instagram Reels")
            .setOngoing(true)
            .setSilent(true)
            .setContentIntent(openIntent)
            .addAction(android.R.drawable.ic_media_pause, "Stop", stopIntent)
            .build()
    }

    private fun updateNotificationText() {
        val nm = getSystemService(NotificationManager::class.java)
        nm.notify(NOTIF_ID, buildNotification())
    }

    private fun startForegroundWithCameraType() {
        val nm = getSystemService(NotificationManager::class.java)
        val ch = NotificationChannel(
            CHANNEL_ID,
            "Reels Gesture Camera Engine",
            NotificationManager.IMPORTANCE_LOW
        ).apply { setShowBadge(false) }
        nm.createNotificationChannel(ch)

        val notif = buildNotification()
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            startForeground(NOTIF_ID, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_CAMERA)
        } else {
            startForeground(NOTIF_ID, notif)
        }
    }
}
