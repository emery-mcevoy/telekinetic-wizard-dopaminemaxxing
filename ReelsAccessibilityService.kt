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
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

class ReelsAccessibilityService : AccessibilityService() {

    companion object {
        @Volatile
        var instance: ReelsAccessibilityService? = null
            private set

        const val PREFS = "reels_gesture_prefs"
        const val KEY_CONTROL_MODE = "control_mode"
        const val KEY_LIKE_Y = "like_y_v3_pct"             // default: 42.0%
        const val KEY_COMMENT_Y = "comment_y_v3_pct"       // default: 50.0%
        const val KEY_SEND_Y = "send_y_v3_pct"             // default: 66.5%
        const val KEY_SAVE_Y = "save_y_v3_pct"             // default: 74.5%
        const val KEY_RETURN_DELAY = "ret_delay"           // default: 210ms
        const val KEY_BLINK_DELTA = "blink_delta_v6_pct"   // very sensitive default: 11%
        const val KEY_LONG_BLINK_MS = "long_blink_v6_ms"   // default: 500ms
        const val KEY_LIP_BLOCK = "lip_block_v4_pct"       // default: 34%
        const val KEY_COMMENT_SPAN = "comment_span_v4_pct" // default: 9%
        const val KEY_IG_ONLY = "ig_only"                  // default: true

        private val SEND_GRID_SLOTS = arrayOf(
            0.165f to 0.525f, // #1 Row 1, Col 1
            0.500f to 0.525f, // #2 Row 1, Col 2
            0.832f to 0.525f, // #3 Row 1, Col 3
            0.165f to 0.685f, // #4 Row 2, Col 1
            0.500f to 0.685f, // #5 Row 2, Col 2
            0.832f to 0.685f  // #6 Row 2, Col 3
        )
    }

    private val mainHandler = Handler(Looper.getMainLooper())
    private val screenshotExecutor = Executors.newSingleThreadExecutor()

    @Volatile private var foregroundPkg: String = ""
    @Volatile var currentSheetState: SheetState = SheetState.NONE
        private set

    @Volatile private var sendSelectedIndex: Int = -1
    private var lastEventTreeCheckMs = 0L

    @Volatile private var cachedSaveSolidWhite: Boolean? = null
    @Volatile private var cachedSaveCheckedAtMs: Long = 0L
    @Volatile private var cachedVisualSheet: SheetState? = null
    @Volatile private var cachedVisualSheetAtMs: Long = 0L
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
        if (pkg == "com.instagram.android") {
            val now = SystemClock.elapsedRealtime()
            if (event.eventType == AccessibilityEvent.TYPE_WINDOW_STATE_CHANGED ||
                now - lastEventTreeCheckMs >= 200L
            ) {
                lastEventTreeCheckMs = now
                val (w, h) = getScreenSize()
                if (w > 0 && h > 0) {
                    rootInActiveWindow?.let { root ->
                        detectSheetFromTree(root, w, h)?.let { treeState ->
                            updateSheetState(treeState)
                        }
                    }
                }
            }
        }
    }

    override fun onInterrupt() {}

    override fun onDestroy() {
        if (instance === this) instance = null
        screenshotExecutor.shutdown()
        super.onDestroy()
    }

    private fun updateSheetState(next: SheetState) {
        if (currentSheetState == SheetState.SEND && next != SheetState.SEND) {
            sendSelectedIndex = -1
        }
        currentSheetState = next
    }

    fun getLiveSheetState(): SheetState {
        val now = SystemClock.elapsedRealtime()
        cachedVisualSheet?.takeIf { now - cachedVisualSheetAtMs <= 800L }?.let { vis ->
            updateSheetState(vis)
            return vis
        }
        val (w, h) = getScreenSize()
        if (w > 0 && h > 0) {
            rootInActiveWindow?.let { root ->
                detectSheetFromTree(root, w, h)?.let { treeState ->
                    updateSheetState(treeState)
                    return treeState
                }
            }
        }
        return currentSheetState
    }

    private fun detectSheetFromTree(root: AccessibilityNodeInfo, w: Int, h: Int): SheetState? {
        if (root.packageName?.toString() != "com.instagram.android") return null
        return try {
            val commentIds = arrayOf(
                "com.instagram.android:id/layout_comment_thread_edittext",
                "com.instagram.android:id/comment_composer_edit_text",
                "com.instagram.android:id/layout_comment_thread_parent"
            )
            for (id in commentIds) {
                val nodes = root.findAccessibilityNodeInfosByViewId(id)
                if (nodes != null && nodes.any { it.isVisibleToUser }) return SheetState.COMMENTS
            }
            for (phrase in arrayOf("Join the conversation", "Add a comment", "What do you think")) {
                val matches = root.findAccessibilityNodeInfosByText(phrase)
                if (matches != null && matches.any { it.isVisibleToUser }) return SheetState.COMMENTS
            }

            for (phrase in arrayOf("Write a message", "Copy link")) {
                val matches = root.findAccessibilityNodeInfosByText(phrase)
                if (matches != null && matches.any { it.isVisibleToUser }) return SheetState.SEND
            }
            val sendBtnNodes = root.findAccessibilityNodeInfosByText("Send")
            if (sendBtnNodes != null && sendBtnNodes.any { node ->
                    if (!node.isVisibleToUser) false
                    else {
                        val r = Rect()
                        node.getBoundsInScreen(r)
                        r.centerY() > (h * 0.80f).toInt() && abs(r.centerX() - w / 2) < (w * 0.15f).toInt()
                    }
                }
            ) {
                return SheetState.SEND
            }

            val saveNodes = root.findAccessibilityNodeInfosByViewId("com.instagram.android:id/save_button")
            if (saveNodes != null && saveNodes.any { node ->
                    if (!node.isVisibleToUser) false
                    else {
                        val r = Rect()
                        node.getBoundsInScreen(r)
                        r.width() > 10 && r.centerX() > (w * 0.78f).toInt() && r.centerY() > (h * 0.64f).toInt()
                    }
                }
            ) {
                return SheetState.NONE
            }
            null
        } catch (_: Throwable) {
            null
        }
    }

    fun prefetchSheetStateVisually() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) return
        val now = SystemClock.elapsedRealtime()
        if (now - cachedVisualSheetAtMs < 500L || screenshotInFlight.get()) return
        if (!screenshotInFlight.compareAndSet(false, true)) return

        try {
            takeScreenshot(
                Display.DEFAULT_DISPLAY,
                screenshotExecutor,
                object : TakeScreenshotCallback {
                    override fun onSuccess(screenshot: ScreenshotResult) {
                        try {
                            val detected = inspectBottomSheetPillBar(screenshot)
                            if (detected != null) {
                                cachedVisualSheet = detected
                                cachedVisualSheetAtMs = SystemClock.elapsedRealtime()
                                updateSheetState(detected)
                            }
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

    private fun resolveSheetThenRun(onResolved: (SheetState) -> Unit) {
        val now = SystemClock.elapsedRealtime()
        cachedVisualSheet?.takeIf { now - cachedVisualSheetAtMs <= 750L }?.let { vis ->
            updateSheetState(vis)
            onResolved(vis)
            return
        }

        val (w, h) = getScreenSize()
        if (w > 0 && h > 0) {
            rootInActiveWindow?.let { root ->
                detectSheetFromTree(root, w, h)?.let { treeState ->
                    updateSheetState(treeState)
                    onResolved(treeState)
                    return
                }
            }
        }

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R && screenshotInFlight.compareAndSet(false, true)) {
            val handled = AtomicBoolean(false)
            val fallback = Runnable {
                if (handled.compareAndSet(false, true)) {
                    screenshotInFlight.set(false)
                    onResolved(currentSheetState)
                }
            }
            mainHandler.postDelayed(fallback, 85L)

            try {
                takeScreenshot(
                    Display.DEFAULT_DISPLAY,
                    screenshotExecutor,
                    object : TakeScreenshotCallback {
                        override fun onSuccess(screenshot: ScreenshotResult) {
                            var detected: SheetState? = null
                            try {
                                detected = inspectBottomSheetPillBar(screenshot)
                            } catch (_: Throwable) {
                            } finally {
                                try { screenshot.hardwareBuffer.close() } catch (_: Throwable) {}
                                screenshotInFlight.set(false)
                            }
                            if (handled.compareAndSet(false, true)) {
                                mainHandler.removeCallbacks(fallback)
                                val finalState = detected ?: currentSheetState
                                cachedVisualSheet = finalState
                                cachedVisualSheetAtMs = SystemClock.elapsedRealtime()
                                updateSheetState(finalState)
                                mainHandler.post { onResolved(finalState) }
                            }
                        }

                        override fun onFailure(errorCode: Int) {
                            screenshotInFlight.set(false)
                            if (handled.compareAndSet(false, true)) {
                                mainHandler.removeCallbacks(fallback)
                                mainHandler.post { onResolved(currentSheetState) }
                            }
                        }
                    }
                )
            } catch (_: Throwable) {
                screenshotInFlight.set(false)
                if (handled.compareAndSet(false, true)) {
                    mainHandler.removeCallbacks(fallback)
                    onResolved(currentSheetState)
                }
            }
        } else {
            onResolved(currentSheetState)
        }
    }

    private fun inspectBottomSheetPillBar(screenshot: ScreenshotResult): SheetState? {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) return null
        val hwBmp = Bitmap.wrapHardwareBuffer(screenshot.hardwareBuffer, screenshot.colorSpace) ?: return null
        val swBmp = hwBmp.copy(Bitmap.Config.ARGB_8888, false)
        hwBmp.recycle()
        if (swBmp == null) return null

        try {
            val bw = swBmp.width
            val bh = swBmp.height
            val cx = bw / 2

            fun isNeutralGray(px: Int, lo: Int, hi: Int, maxChroma: Int): Boolean {
                val r = Color.red(px)
                val g = Color.green(px)
                val b = Color.blue(px)
                val mx = max(r, max(g, b))
                val mn = min(r, min(g, b))
                return mn >= lo && mx <= hi && (mx - mn) <= maxChroma
            }

            var pillY = -1
            val yStart = (bh * 0.10f).toInt()
            val yEnd = (bh * 0.58f).toInt()

            for (y in yStart..yEnd step 2) {
                if (!isNeutralGray(swBmp.getPixel(cx, y), 125, 222, 22)) continue

                var leftX = cx
                val minLeft = (bw * 0.35f).toInt()
                while (leftX > minLeft && isNeutralGray(swBmp.getPixel(leftX, y), 115, 225, 24)) {
                    leftX -= 2
                }
                var rightX = cx
                val maxRight = (bw * 0.65f).toInt()
                while (rightX < maxRight && isNeutralGray(swBmp.getPixel(rightX, y), 115, 225, 24)) {
                    rightX += 2
                }

                val pillWidthFrac = (rightX - leftX).toFloat() / bw.toFloat()
                if (pillWidthFrac !in 0.055f..0.165f) continue
                val centerFrac = ((leftX + rightX) * 0.5f) / bw.toFloat()
                if (abs(centerFrac - 0.50f) > 0.045f) continue

                val flankXs = intArrayOf(
                    (bw * 0.20f).toInt(),
                    (bw * 0.32f).toInt(),
                    (bw * 0.68f).toInt(),
                    (bw * 0.80f).toInt()
                )
                var flankDark = 0
                for (fx in flankXs) {
                    if (isNeutralGray(swBmp.getPixel(fx, y), 15, 43, 16)) flankDark++
                }
                val belowY = min(bh - 1, y + max(4, (bh * 0.008f).toInt()))
                val belowDark = isNeutralGray(swBmp.getPixel(cx, belowY), 15, 43, 16)

                var bodyDark = 0
                for (byF in floatArrayOf(0.58f, 0.75f)) {
                    val by = (bh * byF).toInt().coerceIn(0, bh - 1)
                    if (isNeutralGray(swBmp.getPixel((bw * 0.06f).toInt(), by), 14, 45, 18)) bodyDark++
                    if (isNeutralGray(swBmp.getPixel((bw * 0.94f).toInt(), by), 14, 45, 18)) bodyDark++
                }

                if (flankDark >= 3 && belowDark && bodyDark >= 3) {
                    pillY = y
                    break
                }
            }

            if (pillY == -1) return SheetState.NONE

            var searchHits = 0
            for (dyF in floatArrayOf(0.024f, 0.032f, 0.040f)) {
                val sy = min(bh - 1, pillY + (bh * dyF).toInt())
                for (sxF in floatArrayOf(0.25f, 0.40f, 0.55f, 0.70f)) {
                    val sx = (bw * sxF).toInt()
                    if (isNeutralGray(swBmp.getPixel(sx, sy), 36, 62, 16)) searchHits++
                }
            }
            return if (searchHits >= 6) SheetState.SEND else SheetState.COMMENTS
        } finally {
            swBmp.recycle()
        }
    }

    fun prefetchSaveSymbolState() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) return
        val now = SystemClock.elapsedRealtime()
        if (now - cachedSaveCheckedAtMs < 750L || screenshotInFlight.get()) return

        val (w, h) = getScreenSize()
        if (w <= 0 || h <= 0) return
        val prefs = getSharedPreferences(PREFS, Context.MODE_PRIVATE)
        val saveYPct = prefs.getFloat(KEY_SAVE_Y, 74.5f) / 100f
        val saveRect = findSaveButtonRect(w, h, saveYPct)

        if (!screenshotInFlight.compareAndSet(false, true)) return
        try {
            takeScreenshot(
                Display.DEFAULT_DISPLAY,
                screenshotExecutor,
                object : TakeScreenshotCallback {
                    override fun onSuccess(screenshot: ScreenshotResult) {
                        try {
                            cachedSaveSolidWhite = inspectSaveRectSolidWhite(screenshot, saveRect)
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

    private fun closeCommentsToReel(w: Int, h: Int) {
        updateSheetState(SheetState.NONE)
        cachedVisualSheet = SheetState.NONE
        cachedVisualSheetAtMs = SystemClock.elapsedRealtime()
        dispatchTap(w * 0.500f, h * 0.220f, 30L)
    }

    private fun executeGentleLowerCommentScrollDown(w: Int, h: Int, prefs: android.content.SharedPreferences) {
        val spanFrac = (prefs.getInt(KEY_COMMENT_SPAN, 9).coerceIn(4, 20)) / 100f
        val startY = h * 0.81f
        val endY = h * (0.81f - spanFrac)
        dispatchStartToStopScroll(w * 0.50f, startY, endY)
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
            ReelsAction.SCROLL_NEW_DOWN,
            ReelsAction.BLINK_SCROLL_DOWN -> {
                val sheet = getLiveSheetState()
                when (sheet) {
                    SheetState.SEND -> executeSendListStep(w, h, step = 1)
                    SheetState.COMMENTS -> executeGentleLowerCommentScrollDown(w, h, prefs)
                    SheetState.NONE -> {
                        cachedSaveSolidWhite = null
                        dispatchSwipe(w * 0.50f, h * 0.76f, w * 0.50f, h * 0.24f, 55L)
                    }
                }
            }

            ReelsAction.SCROLL_OLD_UP,
            ReelsAction.BLINK_SCROLL_UP -> {
                val sheet = getLiveSheetState()
                when (sheet) {
                    SheetState.SEND -> executeSendListStep(w, h, step = -1)
                    SheetState.COMMENTS -> closeCommentsToReel(w, h)
                    SheetState.NONE -> {
                        cachedSaveSolidWhite = null
                        dispatchSwipe(w * 0.50f, h * 0.25f, w * 0.50f, h * 0.78f, 55L)
                    }
                }
            }

            ReelsAction.LIKE_REEL -> {
                val likeYPct = prefs.getFloat(KEY_LIKE_Y, 42.0f) / 100f
                val target = findRightRailButton(w, h, "like_button", "Like")
                val x = target?.first ?: (w * 0.921f)
                val y = target?.second ?: (h * likeYPct)
                dispatchTap(x, y, 26L)
            }

            ReelsAction.TOGGLE_PLAY_PAUSE -> {
                dispatchTap(w * 0.500f, h * 0.470f, 26L)
            }

            ReelsAction.TOGGLE_2X_SPEED -> {
                val likeYPct = prefs.getFloat(KEY_LIKE_Y, 42.0f) / 100f
                val likeTarget = findRightRailButton(w, h, "like_button", "Like")
                val likeY = likeTarget?.second ?: (h * likeYPct)
                val holdX = w * 0.945f
                // Brought down 15px from previous hold location, safely above the Like button!
                val baseHoldY = max(h * 0.16f, likeY - h * 0.12f) + 15f
                val holdY = min(likeY - 45f, baseHoldY)
                val slideEndY = min(likeY - 12f, holdY + h * 0.095f)
                // 1.5-second hold before sliding down without letting go!
                dispatchHoldThenSlideDown(holdX, holdY, slideEndY, holdDurationMs = 1515L)
            }

            ReelsAction.TOGGLE_COMMENTS -> {
                resolveSheetThenRun { sheet ->
                    if (sheet == SheetState.COMMENTS) {
                        closeCommentsToReel(w, h)
                    } else {
                        val commentYPct = prefs.getFloat(KEY_COMMENT_Y, 50.0f) / 100f
                        val target = findRightRailButton(w, h, "comment_button", "Comment")
                        val cx = target?.first ?: (w * 0.921f)
                        val cy = target?.second ?: (h * commentYPct)
                        updateSheetState(SheetState.COMMENTS)
                        cachedVisualSheet = SheetState.COMMENTS
                        cachedVisualSheetAtMs = SystemClock.elapsedRealtime()
                        dispatchTap(cx, cy, 30L)
                    }
                }
            }

            ReelsAction.TOGGLE_SEND_LIST -> {
                resolveSheetThenRun { sheet ->
                    if (sheet == SheetState.SEND) {
                        updateSheetState(SheetState.NONE)
                        cachedVisualSheet = SheetState.NONE
                        cachedVisualSheetAtMs = SystemClock.elapsedRealtime()
                        dispatchTap(w * 0.500f, h * 0.200f, 30L)
                    } else {
                        val sendYPct = prefs.getFloat(KEY_SEND_Y, 66.5f) / 100f
                        val target = findRightRailButton(w, h, "direct_share_button", "Send")
                            ?: findRightRailButton(w, h, "share_button", "Share")
                        val sx = target?.first ?: (w * 0.921f)
                        val sy = target?.second ?: (h * sendYPct)
                        sendSelectedIndex = -1
                        updateSheetState(SheetState.SEND)
                        cachedVisualSheet = SheetState.SEND
                        cachedVisualSheetAtMs = SystemClock.elapsedRealtime()
                        dispatchTap(sx, sy, 30L)
                    }
                }
            }

            ReelsAction.SEND_SELECT_NEXT -> {
                executeSendListStep(w, h, step = 1)
            }

            ReelsAction.SEND_SELECT_PREV -> {
                executeSendListStep(w, h, step = -1)
            }

            ReelsAction.SEND_CONFIRM -> {
                executeSendConfirm(w, h)
            }

            ReelsAction.SAVE_AND_RETURN -> {
                executeSmartSaveOrUnsave(w, h, prefs)
            }

            ReelsAction.NONE -> Unit
        }
    }

    private fun executeSendListStep(w: Int, h: Int, step: Int) {
        val slots = SEND_GRID_SLOTS
        val prevIdx = sendSelectedIndex
        if (prevIdx < 0) {
            sendSelectedIndex = 0
            val (fx, fy) = slots[0]
            dispatchTap(w * fx, h * fy, 30L)
        } else {
            val curIdx = prevIdx.coerceIn(0, slots.size - 1)
            val nextIdx = (curIdx + step + slots.size) % slots.size
            sendSelectedIndex = nextIdx
            val (curX, curY) = slots[curIdx]
            val (nextX, nextY) = slots[nextIdx]

            dispatchTap(w * curX, h * curY, 28L)
            mainHandler.postDelayed({
                dispatchTap(w * nextX, h * nextY, 28L)
            }, 115L)
        }
    }

    private fun executeSendConfirm(w: Int, h: Int) {
        if (currentSheetState != SheetState.SEND && getLiveSheetState() != SheetState.SEND) return

        var sendX = w * 0.500f
        var sendY = h * 0.889f
        var hasVisibleSendButton = (sendSelectedIndex >= 0)

        rootInActiveWindow?.let { root ->
            try {
                val nodes = root.findAccessibilityNodeInfosByText("Send")
                val btn = nodes?.firstOrNull { node ->
                    if (!node.isVisibleToUser) false
                    else {
                        val r = Rect()
                        node.getBoundsInScreen(r)
                        r.centerY() > (h * 0.80f).toInt() && abs(r.centerX() - w / 2) < (w * 0.18f).toInt()
                    }
                }
                if (btn != null) {
                    val r = Rect()
                    btn.getBoundsInScreen(r)
                    sendX = r.exactCenterX()
                    sendY = r.exactCenterY()
                    hasVisibleSendButton = true
                }
            } catch (_: Throwable) {}
        }

        if (!hasVisibleSendButton) return

        updateSheetState(SheetState.NONE)
        cachedVisualSheet = SheetState.NONE
        cachedVisualSheetAtMs = SystemClock.elapsedRealtime()
        dispatchTap(sendX, sendY, 32L)
    }

    private fun dispatchStartToStopScroll(x: Float, startY: Float, endY: Float) {
        val midY = startY + (endY - startY) * 0.72f
        val glidePath = Path().apply {
            moveTo(x, startY)
            lineTo(x, midY)
            lineTo(x, endY)
        }
        val glideStroke = GestureDescription.StrokeDescription(glidePath, 0L, 205L, true)
        dispatchGesture(
            GestureDescription.Builder().addStroke(glideStroke).build(),
            object : GestureResultCallback() {
                override fun onCompleted(gestureDescription: GestureDescription?) {
                    val brakePath = Path().apply {
                        moveTo(x, endY)
                        lineTo(x, endY)
                    }
                    val brakeStroke = glideStroke.continueStroke(brakePath, 0L, 140L, false)
                    dispatchGesture(
                        GestureDescription.Builder().addStroke(brakeStroke).build(),
                        null,
                        null
                    )
                }
            },
            mainHandler
        )
    }

    private fun executeSmartSaveOrUnsave(
        w: Int,
        h: Int,
        prefs: android.content.SharedPreferences
    ) {
        val saveYPct = prefs.getFloat(KEY_SAVE_Y, 74.5f) / 100f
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
        dispatchTap(saveX, saveY, 26L)
        if (!isAlreadySaved) {
            mainHandler.postDelayed({
                dispatchTap(w * 0.500f, h * 0.220f, 26L)
            }, returnDelay)
        }
    }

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
        val cx = (w * 0.921f).toInt()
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

    private fun dispatchHoldThenSlideDown(x: Float, startY: Float, endY: Float, holdDurationMs: Long) {
        val holdEndY = startY + 1f
        val holdPath = Path().apply {
            moveTo(x, startY)
            lineTo(x, holdEndY)
        }
        val holdStroke = GestureDescription.StrokeDescription(holdPath, 0L, holdDurationMs, true)
        val holdGesture = GestureDescription.Builder().addStroke(holdStroke).build()

        dispatchGesture(
            holdGesture,
            object : GestureResultCallback() {
                override fun onCompleted(gestureDescription: GestureDescription?) {
                    val slidePath = Path().apply {
                        moveTo(x, holdEndY)
                        lineTo(x, endY)
                    }
                    val slideStroke = holdStroke.continueStroke(slidePath, 0L, 175L, false)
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
