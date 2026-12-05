package com.emery.reelsgesture

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.GestureDescription
import android.content.Context
import android.graphics.Path
import android.graphics.Rect
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.view.WindowManager
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo

class ReelsAccessibilityService : AccessibilityService() {

    companion object {
        @Volatile
        var instance: ReelsAccessibilityService? = null
            private set

        const val PREFS = "reels_gesture_prefs"
        const val KEY_LIKE_Y = "like_y_pct"       // default 46.5%
        const val KEY_SAVE_Y = "save_y_pct"       // default 78.0%
        const val KEY_RETURN_DELAY = "ret_delay"  // default 210ms
        const val KEY_IG_ONLY = "ig_only"         // default true
    }

    private val mainHandler = Handler(Looper.getMainLooper())
    @Volatile private var foregroundPkg: String = ""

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
        super.onDestroy()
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
                // Flick Down -> Swipe finger DOWN so Reel scrolls UP to previous/old reel
                dispatchSwipe(w * 0.50f, h * 0.25f, w * 0.50f, h * 0.78f, 55L)
            }
            ReelsAction.SCROLL_NEW_DOWN -> {
                // Flick Up -> Swipe finger UP so Reel scrolls DOWN to next/new reel
                dispatchSwipe(w * 0.50f, h * 0.76f, w * 0.50f, h * 0.24f, 55L)
            }
            ReelsAction.LIKE_REEL -> {
                val likeYPct = prefs.getFloat(KEY_LIKE_Y, 46.5f) / 100f
                val target = findRightRailButton(w, h, "like_button", "Like")
                val x = target?.first ?: (w * 0.920f)
                val y = target?.second ?: (h * likeYPct)
                dispatchTap(x, y, 26L)
            }
            ReelsAction.TOGGLE_PLAY_PAUSE -> {
                dispatchTap(w * 0.500f, h * 0.470f, 26L)
            }
            ReelsAction.SAVE_AND_RETURN -> {
                val saveYPct = prefs.getFloat(KEY_SAVE_Y, 78.0f) / 100f
                val returnDelay = prefs.getInt(KEY_RETURN_DELAY, 210).toLong()
                val target = findRightRailButton(w, h, "save_button", "Save")
                val saveX = target?.first ?: (w * 0.920f)
                val saveY = target?.second ?: (h * saveYPct)

                dispatchTap(saveX, saveY, 26L)
                mainHandler.postDelayed({
                    // Tap upper Reel preview above "Add to collection" sheet to return cleanly
                    dispatchTap(w * 0.500f, h * 0.280f, 26L)
                }, returnDelay)
            }
            ReelsAction.NONE -> Unit
        }
    }

    private fun findRightRailButton(w: Int, h: Int, idHint: String, descHint: String): Pair<Float, Float>? {
        val root = rootInActiveWindow ?: return null
        return try {
            val byId = root.findAccessibilityNodeInfosByViewId("com.instagram.android:id/$idHint")
            val candidate = byId.firstOrNull { isValidRailNode(it, w, h) }
                ?: root.findAccessibilityNodeInfosByText(descHint).firstOrNull { node ->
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
            r.centerY() in (h * 0.32f).toInt()..(h * 0.88f).toInt()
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
