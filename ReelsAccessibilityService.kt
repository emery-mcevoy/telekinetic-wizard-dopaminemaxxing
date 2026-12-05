package com.emery.reelsgesture

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.GestureDescription
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Path
import android.graphics.Rect
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.view.Display
import android.view.WindowManager
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.max
import kotlin.math.min

class ReelsAccessibilityService : AccessibilityService() {

    companion object {
        @Volatile
        var instance: ReelsAccessibilityService? = null
            private set

        const val PREFS = "reels_gesture_prefs"
        const val KEY_CONTROL_MODE = "control_mode" // "HAND" or "FACE"
        const val KEY_LIKE_Y = "like_y_pct"         // default 45.8f
        const val KEY_COMMENT_Y = "comment_y_pct"   // default 54.2f
        const val KEY_SAVE_Y = "save_y_pct"         // default 79.2f
        const val KEY_RETURN_DELAY = "ret_delay"    // default 210ms
        const val KEY_DBL_BLINK_MS = "dbl_blink_ms" // default 230ms
        const val KEY_LIP_BLOCK = "lip_block_pct"   // default 30 (0.30f)
        const val KEY_IG_ONLY = "ig_only"           // default true
    }

    private val mainHandler = Handler(Looper.getMainLooper())
    private val screenshotExecutor = Executors.newSingleThreadExecutor()

    @Volatile private var foregroundPkg: String = ""
    @Volatile var commentsOpenState: Boolean = false
        private set

    // Prewarmed Save-symbol solid-white interior cache (populated when Look-Left or Open-Palm arms)
    @Volatile private var cachedSaveSolidWhite: Boolean? = null
    @Volatile private var cachedSaveCheckedAtMs: Long = 0L
    private val screenshotInFlight = AtomicBoolean(false)

    override fun onServiceConnected() {
        super.onServiceConnected()
        instance = this
    }

    override fun onAccessibilityEvent(event: AccessibilityEvent?) {
        val pkg = event?.packageName?.toString() ?: return
        if (event.eventType == AccessibilityEvent.TYPE_WINDOW_STATE_CHANGED &&
            pkg != "com.android.systemui"
        ) {
            foregroundPkg = pkg
        }
    }

    override fun onInterrupt() {}

    override fun onDestroy() {
        if (instance === this) instance = null
        screenshotExecutor.shutdown()
        super.onDestroy()
    }

    fun isCommentsOpenLive(): Boolean {
        val (w, h) = getScreenSize()
        if (w <= 0 || h <= 0) return commentsOpenState
        val root = rootInActiveWindow ?: return commentsOpenState
        return try {
            val detected = detectCommentsOpenFromTree(root, w, h)
            if (detected != null) {
                commentsOpenState = detected
                detected
            } else {
                commentsOpenState
            }
        } catch (_: Throwable) {
            commentsOpenState
        }
    }

    private fun detectCommentsOpenFromTree(root: AccessibilityNodeInfo, w: Int, h: Int): Boolean? {
        if (root.packageName?.toString() != "com.instagram.android") return null

        // When Comments sheet is open, Instagram displays the comment composer input at bottom
        // ("What do you think of this?" / "Add a comment...") and hides the right-rail Like button.
        val composerIds = arrayOf(
            "com.instagram.android:id/layout_comment_thread_edittext",
            "com.instagram.android:id/comment_composer_edit_text",
            "com.instagram.android:id/layout_comment_thread_parent"
        )
        for (id in composerIds) {
            val nodes = root.findAccessibilityNodeInfosByViewId(id)
            if (nodes != null && nodes.any { it.isVisibleToUser }) {
                return true
            }
        }

        val hintMatches = root.findAccessibilityNodeInfosByText("What do you think")
        if (hintMatches != null && hintMatches.any { it.isVisibleToUser }) {
            return true
        }

        val likeNodes = root.findAccessibilityNodeInfosByViewId("com.instagram.android:id/like_button")
        if (likeNodes != null && likeNodes.any { isValidRailNode(it, w, h) }) {
            return false
        }
        return null
    }

    /**
     * Prewarms screenshot inspection of the Save bookmark icon while the user's eyes look left
     * (or palm opens), so when Look-Right triggers ~150-400ms later there is 0ms screenshot wait.
     */
    fun prefetchSaveSymbolState() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) return
        val now = SystemClock.elapsedRealtime()
        if (now - cachedSaveCheckedAtMs < 750L || screenshotInFlight.get()) return

        val (w, h) = getScreenSize()
        if (w <= 0 || h <= 0) return
        val prefs = getSharedPreferences(PREFS, Context.MODE_PRIVATE)
        val saveYPct = prefs.getFloat(KEY_SAVE_Y, 79.2f) / 100f
        val saveRect = findSaveButtonRect(w, h, saveYPct)

        if (!screenshotInFlight.compareAndSet(false, true)) return
        try {
            takeScreenshot(
                Display.DEFAULT_DISPLAY,
                screenshotExecutor,
                object : TakeScreenshotCallback {
                    override fun onSuccess(screenshot: ScreenshotResult) {
                        try {
                            val isSolidWhite = inspectSaveRectSolidWhite(screenshot, saveRect)
                            cachedSaveSolidWhite = isSolidWhite
                            cachedSaveCheckedAtMs = SystemClock.elapsedRealtime()
                        } catch (_: Throwable) {
                        } finally {
                            try { screenshot.hardwareBuffer.close() } catch (_: Throwable) {}
                            screenshotInFlight.set(false)
                        }
                    }

                    override fun onFailure(errorCode: Int) {
                        screenshotInFlight.set(false)
                    }
                }
            )
        } catch (_: Throwable) {
            screenshotInFlight.set(false)
        }
    }

    fun executeAction(action: ReelsAction) {
        if (action == ReelsAction.NONE) return

        val prefs = getSharedPreferences(PREFS, Context.MODE_PRIVATE)
        val igOnly = prefs.getBoolean(KEY_IG_ONLY, true)
        val activePkg = rootInActiveWindow?.packageName?.toString() ?: foregroundPkg
        if (igOnly && activePkg != "com.instagram.android") return

        val (w, h) = getScreenSize()
        if (w <= 0 || h <= 0) return

        when (action) {
            ReelsAction.SCROLL_OLD_UP -> {
                commentsOpenState = false
                cachedSaveSolidWhite = null
                dispatchSwipe(w * 0.50f, h * 0.25f, w * 0.50f, h * 0.78f, 55L)
            }
            ReelsAction.SCROLL_NEW_DOWN -> {
                commentsOpenState = false
                cachedSaveSolidWhite = null
                dispatchSwipe(w * 0.50f, h * 0.76f, w * 0.50f, h * 0.24f, 55L)
            }
            ReelsAction.BLINK_SCROLL_DOWN -> {
                if (isCommentsOpenLive()) {
                    // Scroll DOWN through comments across ~25% of user display
                    dispatchSwipe(w * 0.50f, h * 0.78f, w * 0.50f, h * 0.53f, 140L)
                } else {
                    cachedSaveSolidWhite = null
                    dispatchSwipe(w * 0.50f, h * 0.76f, w * 0.50f, h * 0.24f, 55L)
                }
            }
            ReelsAction.BLINK_SCROLL_UP -> {
                if (isCommentsOpenLive()) {
                    // Scroll UP through comments across ~25% of user display
                    dispatchSwipe(w * 0.50f, h * 0.53f, w * 0.50f, h * 0.78f, 140L)
                } else {
                    cachedSaveSolidWhite = null
                    dispatchSwipe(w * 0.50f, h * 0.25f, w * 0.50f, h * 0.78f, 55L)
                }
            }
            ReelsAction.LIKE_REEL -> {
                val likeYPct = prefs.getFloat(KEY_LIKE_Y, 45.8f) / 100f
                val target = findRightRailButton(w, h, "like_button", "Like")
                val x = target?.first ?: (w * 0.920f)
                val y = target?.second ?: (h * likeYPct)
                dispatchTap(x, y, 26L)
            }
            ReelsAction.TOGGLE_PLAY_PAUSE -> {
                dispatchTap(w * 0.500f, h * 0.470f, 26L)
            }
            ReelsAction.TOGGLE_2X_SPEED -> {
                val likeYPct = prefs.getFloat(KEY_LIKE_Y, 45.8f) / 100f
                val likeTarget = findRightRailButton(w, h, "like_button", "Like")
                val likeY = likeTarget?.second ?: (h * likeYPct)
                // Far right edge in the open space above the Like button
                val holdX = w * 0.945f
                val holdY = max(h * 0.18f, likeY - h * 0.13f)
                val slideEndY = min(likeY - h * 0.02f, holdY + h * 0.10f)
                dispatchHoldThenSlideDown(holdX, holdY, slideEndY)
            }
            ReelsAction.TOGGLE_COMMENTS -> {
                val currentlyOpen = isCommentsOpenLive()
                if (currentlyOpen) {
                    // Close Comments using the same higher-up tap that closes the Save menu
                    commentsOpenState = false
                    dispatchTap(w * 0.500f, h * 0.250f, 28L)
                } else {
                    val commentYPct = prefs.getFloat(KEY_COMMENT_Y, 54.2f) / 100f
                    val target = findRightRailButton(w, h, "comment_button", "Comment")
                    val cx = target?.first ?: (w * 0.920f)
                    val cy = target?.second ?: (h * commentYPct)
                    commentsOpenState = true
                    dispatchTap(cx, cy, 28L)
                }
            }
            ReelsAction.SAVE_AND_RETURN -> {
                executeSmartSaveOrUnsave(w, h, prefs)
            }
            ReelsAction.NONE -> Unit
        }
    }

    private fun executeSmartSaveOrUnsave(
        w: Int,
        h: Int,
        prefs: android.content.SharedPreferences
    ) {
        val saveYPct = prefs.getFloat(KEY_SAVE_Y, 79.2f) / 100f
        val returnDelay = prefs.getInt(KEY_RETURN_DELAY, 210).toLong()
        val saveRect = findSaveButtonRect(w, h, saveYPct)
        val saveX = saveRect.exactCenterX()
        val saveY = saveRect.exactCenterY()

        val now = SystemClock.elapsedRealtime()
        val freshCached = cachedSaveSolidWhite?.takeIf { now - cachedSaveCheckedAtMs <= 900L }

        if (freshCached != null) {
            cachedSaveSolidWhite = null
            performSaveTapWithKnownState(saveX, saveY, w, h, returnDelay, isAlreadySaved = freshCached)
            return
        }

        // Live screenshot pixel check on API 30+:
        // Tap Save AFTER checking (or fallback cleanly within 75ms if rate-limited)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R && screenshotInFlight.compareAndSet(false, true)) {
            val handled = AtomicBoolean(false)
            val fallbackRunnable = Runnable {
                if (handled.compareAndSet(false, true)) {
                    screenshotInFlight.set(false)
                    val nodeFallbackSaved = isSaveNodeMarkedSaved(w, h)
                    performSaveTapWithKnownState(saveX, saveY, w, h, returnDelay, isAlreadySaved = nodeFallbackSaved)
                }
            }
            mainHandler.postDelayed(fallbackRunnable, 75L)

            try {
                takeScreenshot(
                    Display.DEFAULT_DISPLAY,
                    screenshotExecutor,
                    object : TakeScreenshotCallback {
                        override fun onSuccess(screenshot: ScreenshotResult) {
                            var solidWhite = false
                            try {
                                solidWhite = inspectSaveRectSolidWhite(screenshot, saveRect)
                            } catch (_: Throwable) {
                                solidWhite = isSaveNodeMarkedSaved(w, h)
                            } finally {
                                try { screenshot.hardwareBuffer.close() } catch (_: Throwable) {}
                                screenshotInFlight.set(false)
                            }
                            if (handled.compareAndSet(false, true)) {
                                mainHandler.removeCallbacks(fallbackRunnable)
                                val finalState = solidWhite
                                mainHandler.post {
                                    performSaveTapWithKnownState(saveX, saveY, w, h, returnDelay, isAlreadySaved = finalState)
                                }
                            }
                        }

                        override fun onFailure(errorCode: Int) {
                            screenshotInFlight.set(false)
                            if (handled.compareAndSet(false, true)) {
                                mainHandler.removeCallbacks(fallbackRunnable)
                                val nodeSaved = isSaveNodeMarkedSaved(w, h)
                                mainHandler.post {
                                    performSaveTapWithKnownState(saveX, saveY, w, h, returnDelay, isAlreadySaved = nodeSaved)
                                }
                            }
                        }
                    }
                )
            } catch (_: Throwable) {
                screenshotInFlight.set(false)
                if (handled.compareAndSet(false, true)) {
                    mainHandler.removeCallbacks(fallbackRunnable)
                    performSaveTapWithKnownState(saveX, saveY, w, h, returnDelay, isAlreadySaved = isSaveNodeMarkedSaved(w, h))
                }
            }
        } else {
            val nodeSaved = isSaveNodeMarkedSaved(w, h)
            performSaveTapWithKnownState(saveX, saveY, w, h, returnDelay, isAlreadySaved = nodeSaved)
        }
    }

    private fun performSaveTapWithKnownState(
        saveX: Float,
        saveY: Float,
        w: Int,
        h: Int,
        returnDelay: Long,
        isAlreadySaved: Boolean
    ) {
        // Always tap the Save bookmark button once
        dispatchTap(saveX, saveY, 26L)

        // If UNSAVING (interior was solid white), omit the second return tap!
        // If SAVING (interior had color or non-white video pixels), tap upper Reel preview to dismiss Save sheet.
        if (!isAlreadySaved) {
            mainHandler.postDelayed({
                dispatchTap(w * 0.500f, h * 0.250f, 26L)
            }, returnDelay)
        }
    }

    /**
     * Inspects the Save bookmark glyph pixels inside [saveRect] to determine whether the symbol's
     * interior is SOLID WHITE (already saved -> unsaving) vs has ANY COLOR or non-white video background.
     */
    private fun inspectSaveRectSolidWhite(screenshot: ScreenshotResult, saveRect: Rect): Boolean {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) return false
        val hwBuffer = screenshot.hardwareBuffer
        val hwBmp = Bitmap.wrapHardwareBuffer(hwBuffer, screenshot.colorSpace) ?: return false
        val swBmp = hwBmp.copy(Bitmap.Config.ARGB_8888, false)
        hwBmp.recycle()
        if (swBmp == null) return false

        try {
            val bw = swBmp.width
            val bh = swBmp.height
            val cx = saveRect.centerX().coerceIn(20, bw - 21)
            val cy = saveRect.centerY().coerceIn(20, bh - 21)
            val halfSpan = max(18, min(42, (min(saveRect.width(), saveRect.height()) * 0.42f).toInt()))

            val x0 = (cx - halfSpan).coerceAtLeast(0)
            val x1 = (cx + halfSpan).coerceAtMost(bw - 1)
            val y0 = (cy - halfSpan).coerceAtLeast(0)
            val y1 = (cy + halfSpan).coerceAtMost(bh - 1)

            fun isPureWhite(px: Int): Boolean {
                val r = Color.red(px)
                val g = Color.green(px)
                val b = Color.blue(px)
                val maxC = max(r, max(g, b))
                val minC = min(r, min(g, b))
                return minC >= 232 && (maxC - minC) <= 16
            }

            // Locate white vertical stroke bounds of the bookmark icon near mid-height
            var glyphLeft = -1
            var glyphRight = -1
            val scanYStart = (cy - halfSpan / 3).coerceIn(y0, y1)
            val scanYEnd = (cy + halfSpan / 4).coerceIn(y0, y1)

            for (x in x0..x1) {
                var whiteHits = 0
                for (y in scanYStart..scanYEnd step 2) {
                    if (isPureWhite(swBmp.getPixel(x, y))) whiteHits++
                }
                if (whiteHits >= 3) {
                    if (glyphLeft == -1) glyphLeft = x
                    glyphRight = x
                }
            }

            // Sample strictly inside the interior core of the bookmark (above the bottom V-notch)
            val innerX0: Int
            val innerX1: Int
            val innerY0: Int
            val innerY1: Int

            val glyphW = glyphRight - glyphLeft
            if (glyphLeft != -1 && glyphW >= 10) {
                val padX = max(3, (glyphW * 0.28f).toInt())
                innerX0 = (glyphLeft + padX).coerceAtMost(cx)
                innerX1 = (glyphRight - padX).coerceAtLeast(cx)
                innerY0 = (cy - (glyphW * 0.28f).toInt()).coerceIn(y0, y1)
                innerY1 = (cy + (glyphW * 0.08f).toInt()).coerceIn(innerY0, y1)
            } else {
                val r = max(4, halfSpan / 5)
                innerX0 = cx - r
                innerX1 = cx + r
                innerY0 = cy - r
                innerY1 = cy
            }

            var totalSamples = 0
            var solidWhiteSamples = 0
            var coloredSamples = 0

            for (y in innerY0..innerY1) {
                for (x in innerX0..innerX1) {
                    val px = swBmp.getPixel(x, y)
                    val r = Color.red(px)
                    val g = Color.green(px)
                    val b = Color.blue(px)
                    val maxC = max(r, max(g, b))
                    val minC = min(r, min(g, b))
                    val chroma = maxC - minC

                    totalSamples++
                    if (chroma > 18) coloredSamples++
                    if (minC >= 232 && chroma <= 16) solidWhiteSamples++
                }
            }

            if (totalSamples == 0) return false
            val whiteRatio = solidWhiteSamples.toFloat() / totalSamples.toFloat()
            val colorRatio = coloredSamples.toFloat() / totalSamples.toFloat()

            // Solid white interior = high pure-white ratio and negligible interior color
            return whiteRatio >= 0.78f && colorRatio <= 0.08f
        } finally {
            swBmp.recycle()
        }
    }

    private fun findSaveButtonRect(w: Int, h: Int, fallbackYPct: Float): Rect {
        val root = rootInActiveWindow
        if (root != null) {
            try {
                val byId = root.findAccessibilityNodeInfosByViewId("com.instagram.android:id/save_button")
                val node = byId?.firstOrNull { isValidRailNode(it, w, h) }
                    ?: root.findAccessibilityNodeInfosByText("Save")?.firstOrNull { n ->
                        val cd = n.contentDescription?.toString() ?: ""
                        (cd.contains("Save", true) || cd.contains("Saved", true)) && isValidRailNode(n, w, h)
                    }
                if (node != null) {
                    val r = Rect()
                    node.getBoundsInScreen(r)
                    if (r.width() > 10 && r.height() > 10) return r
                }
            } catch (_: Throwable) {}
        }
        val cx = (w * 0.920f).toInt()
        val cy = (h * fallbackYPct).toInt()
        val half = (w * 0.055f).toInt()
        return Rect(cx - half, cy - half, cx + half, cy + half)
    }

    private fun isSaveNodeMarkedSaved(w: Int, h: Int): Boolean {
        val root = rootInActiveWindow ?: return false
        return try {
            val byId = root.findAccessibilityNodeInfosByViewId("com.instagram.android:id/save_button")
            val node = byId?.firstOrNull { isValidRailNode(it, w, h) } ?: return false
            val cd = node.contentDescription?.toString() ?: ""
            node.isSelected || cd.contains("Remove", ignoreCase = true) || cd.contains("Unsave", ignoreCase = true)
        } catch (_: Throwable) {
            false
        }
    }

    /**
     * 0.4-second hold on the far right (above the Like button) concluded by a continuous
     * downward slide without letting go of the screen in between.
     */
    private fun dispatchHoldThenSlideDown(x: Float, startY: Float, endY: Float) {
        val holdEndY = startY + 1f
        val holdPath = Path().apply {
            moveTo(x, startY)
            lineTo(x, holdEndY)
        }
        val holdStroke = GestureDescription.StrokeDescription(holdPath, 0L, 415L, true)
        val holdGesture = GestureDescription.Builder().addStroke(holdStroke).build()

        dispatchGesture(
            holdGesture,
            object : GestureResultCallback() {
                override fun onCompleted(gestureDescription: GestureDescription?) {
                    val slidePath = Path().apply {
                        moveTo(x, holdEndY)
                        lineTo(x, endY)
                    }
                    val slideStroke = holdStroke.continueStroke(slidePath, 0L, 165L, false)
                    dispatchGesture(
                        GestureDescription.Builder().addStroke(slideStroke).build(),
                        null,
                        null
                    )
                }
            },
            mainHandler
        )
    }

    private fun findRightRailButton(w: Int, h: Int, idHint: String, descHint: String): Pair<Float, Float>? {
        val root = rootInActiveWindow ?: return null
        return try {
            val byId = root.findAccessibilityNodeInfosByViewId("com.instagram.android:id/$idHint")
            val candidate = byId?.firstOrNull { isValidRailNode(it, w, h) }
                ?: root.findAccessibilityNodeInfosByText(descHint)?.firstOrNull { node ->
                    val cd = node.contentDescription?.toString() ?: ""
                    cd.contains(descHint, ignoreCase = true) && isValidRailNode(node, w, h)
                }
            if (candidate != null) {
                val r = Rect()
                candidate.getBoundsInScreen(r)
                Pair(r.exactCenterX(), r.exactCenterY())
            } else null
        } catch (_: Throwable) {
            null
        }
    }

    private fun isValidRailNode(node: AccessibilityNodeInfo, w: Int, h: Int): Boolean {
        if (!node.isVisibleToUser) return false
        val r = Rect()
        node.getBoundsInScreen(r)
        return r.width() > 10 &&
            r.centerX() > (w * 0.75f).toInt() &&
            r.centerY() in (h * 0.30f).toInt()..(h * 0.90f).toInt()
    }

    private fun dispatchTap(x: Float, y: Float, durationMs: Long) {
        val path = Path().apply { moveTo(x, y) }
        val stroke = GestureDescription.StrokeDescription(path, 0L, durationMs)
        dispatchGesture(GestureDescription.Builder().addStroke(stroke).build(), null, null)
    }

    private fun dispatchSwipe(x1: Float, y1: Float, x2: Float, y2: Float, durationMs: Long) {
        val path = Path().apply {
            moveTo(x1, y1)
            lineTo(x2, y2)
        }
        val stroke = GestureDescription.StrokeDescription(path, 0L, durationMs)
        dispatchGesture(GestureDescription.Builder().addStroke(stroke).build(), null, null)
    }

    private fun getScreenSize(): Pair<Int, Int> {
        val wm = getSystemService(Context.WINDOW_SERVICE) as WindowManager
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val b = wm.maximumWindowMetrics.bounds
            Pair(b.width(), b.height())
        } else {
            @Suppress("DEPRECATION")
            val dm = android.util.DisplayMetrics()
            @Suppress("DEPRECATION")
            wm.defaultDisplay.getRealMetrics(dm)
            Pair(dm.widthPixels, dm.heightPixels)
        }
    }
}
