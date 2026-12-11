package com.emery.reelsgesture

import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.drawable.GradientDrawable
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.provider.Settings
import android.view.Gravity
import android.view.View
import android.widget.Button
import android.widget.FrameLayout
import android.widget.HorizontalScrollView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.SeekBar
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.view.PreviewView
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat

class MainActivity : AppCompatActivity() {

    private lateinit var previewView: PreviewView
    private lateinit var overlayView: BoneTelemetryView
    private lateinit var btnEngine: Button
    private lateinit var btnControlMode: Button
    private lateinit var btnA11y: Button
    private lateinit var statusChip: TextView
    private lateinit var tuneDrawer: ScrollView

    private val uiHandler = Handler(Looper.getMainLooper())
    private var uiAttached = false

    private val attachPoller = object : Runnable {
        override fun run() {
            val svc = CameraGestureService.activeInstance
            if (svc != null && !uiAttached) {
                uiAttached = true
                svc.attachForegroundUi(previewView.surfaceProvider) { frame ->
                    overlayView.updateFrame(frame)
                    runOnUiThread {
                        statusChip.text = if (frame.mode == ControlMode.HAND) {
                            "v6 HANDS:${frame.hands.size} · ${frame.inferenceMs}ms"
                        } else {
                            "v6 FACES:${frame.face?.faceCount ?: 0} · ${frame.inferenceMs}ms"
                        }
                    }
                }
                refreshButtons()
            } else if (svc == null && CameraGestureService.isRunning) {
                uiHandler.postDelayed(this, 120L)
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val dp = resources.displayMetrics.density

        val root = FrameLayout(this).apply { setBackgroundColor(Color.rgb(8, 12, 22)) }
        previewView = PreviewView(this).apply {
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
            scaleType = PreviewView.ScaleType.FILL_CENTER
        }
        overlayView = BoneTelemetryView(this)

        root.addView(previewView, FrameLayout.LayoutParams(-1, -1))
        root.addView(overlayView, FrameLayout.LayoutParams(-1, -1))

        val topScroll = HorizontalScrollView(this).apply {
            isHorizontalScrollBarEnabled = false
            background = pillBg(Color.argb(205, 15, 23, 42))
        }

        val topBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding((10 * dp).toInt(), (10 * dp).toInt(), (10 * dp).toInt(), (8 * dp).toInt())
        }

        btnEngine = makeSmallButton("START") { toggleEngine() }
        btnControlMode = makeSmallButton("MODE: HAND") { toggleControlMode() }
        btnA11y = makeSmallButton("A11Y") {
            startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
        }
        val btnIds = makeSmallButton("IDs:ON") { btn ->
            overlayView.showJointIds = !overlayView.showJointIds
            (btn as Button).text = if (overlayView.showJointIds) "IDs:ON" else "IDs:OFF"
        }
        val btnHudSize = makeSmallButton("FULL") { btn ->
            overlayView.compactTelemetry = !overlayView.compactTelemetry
            (btn as Button).text = if (overlayView.compactTelemetry) "COMPACT" else "FULL"
        }
        val btnTune = makeSmallButton("TUNE") {
            tuneDrawer.visibility = if (tuneDrawer.visibility == View.VISIBLE) View.GONE else View.VISIBLE
        }

        statusChip = TextView(this).apply {
            text = "v6 IDLE"
            textSize = 10.5f
            setTextColor(Color.rgb(148, 163, 184))
            setPadding((6 * dp).toInt(), 0, (6 * dp).toInt(), 0)
        }

        topBar.addView(btnEngine)
        topBar.addView(btnControlMode)
        topBar.addView(btnA11y)
        topBar.addView(btnIds)
        topBar.addView(btnHudSize)
        topBar.addView(btnTune)
        topBar.addView(statusChip)
        topScroll.addView(topBar)

        root.addView(topScroll, FrameLayout.LayoutParams(-1, -2, Gravity.TOP))

        tuneDrawer = buildTuneDrawer(dp)
        root.addView(
            tuneDrawer,
            FrameLayout.LayoutParams((315 * dp).toInt(), (360 * dp).toInt(), Gravity.BOTTOM or Gravity.END).apply {
                setMargins((12 * dp).toInt(), 0, (12 * dp).toInt(), (16 * dp).toInt())
            }
        )

        setContentView(root)
        refreshButtons()
        ensurePermissionsAndStart()
    }

    override fun onStart() {
        super.onStart()
        tryAttachPreview()
        refreshButtons()
    }

    override fun onResume() {
        super.onResume()
        tryAttachPreview()
        refreshButtons()
    }

    override fun onStop() {
        uiHandler.removeCallbacks(attachPoller)
        uiAttached = false
        CameraGestureService.activeInstance?.detachForegroundUi()
        super.onStop()
    }

    private fun getSavedControlMode(): ControlMode {
        val svcMode = CameraGestureService.activeInstance?.currentMode
        if (svcMode != null) return svcMode
        val raw = getSharedPreferences(ReelsAccessibilityService.PREFS, Context.MODE_PRIVATE)
            .getString(ReelsAccessibilityService.KEY_CONTROL_MODE, "HAND")
        return if (raw == "FACE") ControlMode.FACE else ControlMode.HAND
    }

    private fun toggleControlMode() {
        val next = if (getSavedControlMode() == ControlMode.HAND) ControlMode.FACE else ControlMode.HAND
        getSharedPreferences(ReelsAccessibilityService.PREFS, Context.MODE_PRIVATE)
            .edit()
            .putString(ReelsAccessibilityService.KEY_CONTROL_MODE, next.name)
            .apply()
        CameraGestureService.activeInstance?.setControlMode(next)
        refreshButtons()
    }

    private fun tryAttachPreview() {
        val svc = CameraGestureService.activeInstance
        if (svc != null && !uiAttached) {
            uiAttached = true
            svc.attachForegroundUi(previewView.surfaceProvider) { frame ->
                overlayView.updateFrame(frame)
                runOnUiThread {
                    statusChip.text = if (frame.mode == ControlMode.HAND) {
                        "v6 HANDS:${frame.hands.size} · ${frame.inferenceMs}ms"
                    } else {
                        "v6 FACES:${frame.face?.faceCount ?: 0} · ${frame.inferenceMs}ms"
                    }
                }
            }
        } else {
            uiHandler.postDelayed(attachPoller, 120L)
        }
    }

    private fun ensurePermissionsAndStart() {
        val perms = mutableListOf(Manifest.permission.CAMERA)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            perms.add(Manifest.permission.POST_NOTIFICATIONS)
        }
        val missing = perms.filter {
            ContextCompat.checkSelfPermission(this, it) != PackageManager.PERMISSION_GRANTED
        }
        if (missing.isNotEmpty()) {
            ActivityCompat.requestPermissions(this, missing.toTypedArray(), 101)
        } else {
            startEngine()
        }
    }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startEngine()
        }
    }

    private fun toggleEngine() {
        if (CameraGestureService.isRunning) {
            uiHandler.removeCallbacks(attachPoller)
            uiAttached = false
            CameraGestureService.activeInstance?.detachForegroundUi()
            stopService(Intent(this, CameraGestureService::class.java))
            statusChip.text = "v6 STOPPED"
        } else {
            ensurePermissionsAndStart()
        }
        uiHandler.postDelayed({ refreshButtons() }, 150L)
    }

    private fun startEngine() {
        val intent = Intent(this, CameraGestureService::class.java)
        ContextCompat.startForegroundService(this, intent)
        uiHandler.postDelayed(attachPoller, 120L)
        uiHandler.postDelayed({ refreshButtons() }, 200L)
    }

    private fun refreshButtons() {
        val running = CameraGestureService.isRunning
        btnEngine.text = if (running) "STOP" else "START"
        btnEngine.background = pillBg(if (running) Color.rgb(220, 38, 38) else Color.rgb(16, 185, 129))

        val mode = getSavedControlMode()
        btnControlMode.text = if (mode == ControlMode.FACE) "MODE: FACE" else "MODE: HAND"
        btnControlMode.background = pillBg(
            if (mode == ControlMode.FACE) Color.rgb(124, 58, 237) else Color.rgb(14, 116, 144)
        )

        val a11yReady = ReelsAccessibilityService.instance != null
        btnA11y.text = if (a11yReady) "A11Y:ON" else "ENABLE A11Y"
        btnA11y.background = pillBg(if (a11yReady) Color.rgb(37, 99, 235) else Color.rgb(217, 119, 6))
    }

    private fun buildTuneDrawer(dp: Float): ScrollView {
        val prefs = getSharedPreferences(ReelsAccessibilityService.PREFS, Context.MODE_PRIVATE)
        val scroll = ScrollView(this).apply {
            visibility = View.GONE
            background = pillBg(Color.argb(238, 15, 23, 42))
        }
        val box = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            val p = (12 * dp).toInt()
            setPadding(p, p, p, p)
        }

        fun addSlider(title: String, minVal: Int, maxVal: Int, curVal: Int, onChange: (Int) -> Unit) {
            val label = TextView(this).apply {
                text = "$title: $curVal"
                textSize = 11f
                setTextColor(Color.WHITE)
            }
            val sb = SeekBar(this).apply {
                max = maxVal - minVal
                progress = (curVal - minVal).coerceIn(0, maxVal - minVal)
                setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                    override fun onProgressChanged(s: SeekBar?, v: Int, fromUser: Boolean) {
                        val actual = minVal + v
                        label.text = "$title: $actual"
                        onChange(actual)
                    }
                    override fun onStartTrackingTouch(s: SeekBar?) {}
                    override fun onStopTrackingTouch(s: SeekBar?) {}
                })
            }
            box.addView(label)
            box.addView(sb)
        }

        addSlider("Blink Trigger Delta % (lower=more sens)", 5, 28, prefs.getInt(ReelsAccessibilityService.KEY_BLINK_DELTA, 11)) {
            prefs.edit().putInt(ReelsAccessibilityService.KEY_BLINK_DELTA, it).apply()
        }
        addSlider("Long Blink Up (ms)", 500, 900, prefs.getInt(ReelsAccessibilityService.KEY_LONG_BLINK_MS, 500)) {
            prefs.edit().putInt(ReelsAccessibilityService.KEY_LONG_BLINK_MS, it).apply()
        }
        addSlider("Mouth-Up Blink Guard %", 18, 65, prefs.getInt(ReelsAccessibilityService.KEY_LIP_BLOCK, 34)) {
            prefs.edit().putInt(ReelsAccessibilityService.KEY_LIP_BLOCK, it).apply()
        }
        addSlider("Comment Scroll Span %", 5, 18, prefs.getInt(ReelsAccessibilityService.KEY_COMMENT_SPAN, 9)) {
            prefs.edit().putInt(ReelsAccessibilityService.KEY_COMMENT_SPAN, it).apply()
        }
        addSlider("Like Button Y%", 35, 60, prefs.getFloat(ReelsAccessibilityService.KEY_LIKE_Y, 42.0f).toInt()) {
            prefs.edit().putFloat(ReelsAccessibilityService.KEY_LIKE_Y, it.toFloat()).apply()
        }
        addSlider("Comment Button Y%", 42, 65, prefs.getFloat(ReelsAccessibilityService.KEY_COMMENT_Y, 50.0f).toInt()) {
            prefs.edit().putFloat(ReelsAccessibilityService.KEY_COMMENT_Y, it.toFloat()).apply()
        }
        addSlider("Send Arrow Y%", 55, 76, prefs.getFloat(ReelsAccessibilityService.KEY_SEND_Y, 66.5f).toInt()) {
            prefs.edit().putFloat(ReelsAccessibilityService.KEY_SEND_Y, it.toFloat()).apply()
        }
        addSlider("Save Button Y%", 65, 86, prefs.getFloat(ReelsAccessibilityService.KEY_SAVE_Y, 74.5f).toInt()) {
            prefs.edit().putFloat(ReelsAccessibilityService.KEY_SAVE_Y, it.toFloat()).apply()
        }
        addSlider("Save->Return Delay (ms)", 140, 360, prefs.getInt(ReelsAccessibilityService.KEY_RETURN_DELAY, 210)) {
            prefs.edit().putInt(ReelsAccessibilityService.KEY_RETURN_DELAY, it).apply()
        }

        val igOnlyBtn = makeSmallButton(
            if (prefs.getBoolean(ReelsAccessibilityService.KEY_IG_ONLY, true)) "TARGET: INSTAGRAM ONLY" else "TARGET: ANY APP"
        ) { btn ->
            val next = !prefs.getBoolean(ReelsAccessibilityService.KEY_IG_ONLY, true)
            prefs.edit().putBoolean(ReelsAccessibilityService.KEY_IG_ONLY, next).apply()
            (btn as Button).text = if (next) "TARGET: INSTAGRAM ONLY" else "TARGET: ANY APP"
        }
        box.addView(igOnlyBtn)
        scroll.addView(box)
        return scroll
    }

    private fun makeSmallButton(label: String, onClick: (View) -> Unit): Button {
        val dp = resources.displayMetrics.density
        return Button(this).apply {
            text = label
            textSize = 10f
            isAllCaps = false
            minWidth = 0
            minimumWidth = 0
            minHeight = 0
            minimumHeight = 0
            setTextColor(Color.WHITE)
            background = pillBg(Color.rgb(30, 41, 59))
            setPadding((9 * dp).toInt(), (6 * dp).toInt(), (9 * dp).toInt(), (6 * dp).toInt())
            layoutParams = LinearLayout.LayoutParams(-2, -2).apply {
                rightMargin = (5 * dp).toInt()
            }
            setOnClickListener { v -> onClick(v) }
        }
    }

    private fun pillBg(color: Int) = GradientDrawable().apply {
        setColor(color)
        cornerRadius = 8f * resources.displayMetrics.density
    }
}
