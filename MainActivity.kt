package com.emery.reelsgesture

import android.Manifest
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.drawable.GradientDrawable
import android.os.Build
import android.os.Bundle
import android.os.IBinder
import android.provider.Settings
import android.view.Gravity
import android.view.View
import android.widget.Button
import android.widget.FrameLayout
import android.widget.LinearLayout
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
    private lateinit var btnA11y: Button
    private lateinit var statusChip: TextView
    private lateinit var tuneDrawer: LinearLayout

    private var gestureService: CameraGestureService? = null
    private var bound = false

    private val conn = object : ServiceConnection {
        override fun onServiceConnected(name: ComponentName?, binder: IBinder?) {
            val svc = (binder as? CameraGestureService.LocalBinder)?.getService() ?: return
            gestureService = svc
            bound = true
            svc.attachForegroundUi(previewView.surfaceProvider) { frame ->
                overlayView.updateFrame(frame)
                runOnUiThread {
                    statusChip.text = "HANDS: ${frame.hands.size}/4 · ${frame.inferenceMs}ms"
                }
            }
            refreshButtons()
        }

        override fun onServiceDisconnected(name: ComponentName?) {
            gestureService = null
            bound = false
            refreshButtons()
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

        // Top Control Strip
        val topBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding((10 * dp).toInt(), (10 * dp).toInt(), (10 * dp).toInt(), (8 * dp).toInt())
            background = pillBg(Color.argb(200, 15, 23, 42))
        }

        btnEngine = makeSmallButton("START") { toggleEngine() }
        btnA11y = makeSmallButton("A11Y") {
            startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
        }
        val btnIds = makeSmallButton("IDs:ON") {
            overlayView.showJointIds = !overlayView.showJointIds
            (it as Button).text = if (overlayView.showJointIds) "IDs:ON" else "IDs:OFF"
        }
        val btnMode = makeSmallButton("FULL") {
            overlayView.compactTelemetry = !overlayView.compactTelemetry
            (it as Button).text = if (overlayView.compactTelemetry) "COMPACT" else "FULL"
        }
        val btnTune = makeSmallButton("TUNE") {
            tuneDrawer.visibility = if (tuneDrawer.visibility == View.VISIBLE) View.GONE else View.VISIBLE
        }

        statusChip = TextView(this).apply {
            text = "IDLE"
            textSize = 10.5f
            setTextColor(Color.rgb(148, 163, 184))
            setPadding((8 * dp).toInt(), 0, (4 * dp).toInt(), 0)
        }

        topBar.addView(btnEngine)
        topBar.addView(btnA11y)
        topBar.addView(btnIds)
        topBar.addView(btnMode)
        topBar.addView(btnTune)
        topBar.addView(statusChip)

        root.addView(
            topBar,
            FrameLayout.LayoutParams(-1, -2, Gravity.TOP)
        )

        // Calibration Drawer (Bottom-Right)
        tuneDrawer = buildTuneDrawer(dp)
        root.addView(
            tuneDrawer,
            FrameLayout.LayoutParams((300 * dp).toInt(), -2, Gravity.BOTTOM or Gravity.END).apply {
                setMargins((12 * dp).toInt(), 0, (12 * dp).toInt(), (16 * dp).toInt())
            }
        )

        setContentView(root)
        ensurePermissionsAndStart()
    }

    override fun onStart() {
        super.onStart()
        refreshButtons()
        if (CameraGestureService.isRunning) {
            bindService(Intent(this, CameraGestureService::class.java), conn, 0)
        }
    }

    override fun onResume() {
        super.onResume()
        refreshButtons()
    }

    override fun onStop() {
        // Detach preview & overlay immediately so Instagram has ZERO background UI/overhead
        gestureService?.detachForegroundUi()
        if (bound) {
            unbindService(conn)
            bound = false
        }
        super.onStop()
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
            startAndBindEngine()
        }
    }

    override fun onRequestPermissionsResult(reqCode: Int, perms: Array<out String>, res: IntArray) {
        super.onRequestPermissionsResult(reqCode, perms, res)
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startAndBindEngine()
        }
    }

    private fun toggleEngine() {
        if (CameraGestureService.isRunning) {
            gestureService?.detachForegroundUi()
            if (bound) { unbindService(conn); bound = false }
            stopService(Intent(this, CameraGestureService::class.java))
            statusChip.text = "STOPPED"
        } else {
            ensurePermissionsAndStart()
        }
        refreshButtons()
    }

    private fun startAndBindEngine() {
        val intent = Intent(this, CameraGestureService::class.java)
        ContextCompat.startForegroundService(this, intent)
        bindService(intent, conn, Context.BIND_AUTO_CREATE)
        refreshButtons()
    }

    private fun refreshButtons() {
        val running = CameraGestureService.isRunning
        btnEngine.text = if (running) "STOP" else "START"
        btnEngine.background = pillBg(if (running) Color.rgb(220, 38, 38) else Color.rgb(16, 185, 129))

        val a11yReady = ReelsAccessibilityService.instance != null
        btnA11y.text = if (a11yReady) "A11Y:ON" else "ENABLE A11Y"
        btnA11y.background = pillBg(if (a11yReady) Color.rgb(37, 99, 235) else Color.rgb(217, 119, 6))
    }

    private fun buildTuneDrawer(dp: Float): LinearLayout {
        val prefs = getSharedPreferences(ReelsAccessibilityService.PREFS, Context.MODE_PRIVATE)
        val box = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            visibility = View.GONE
            val p = (12 * dp).toInt()
            setPadding(p, p, p, p)
            background = pillBg(Color.argb(235, 15, 23, 42))
        }

        fun addSlider(title: String, minVal: Int, maxVal: Int, curVal: Int, onChange: (Int) -> Unit) {
            val label = TextView(this).apply {
                text = "$title: $curVal"
                textSize = 11f
                setTextColor(Color.WHITE)
            }
            val sb = SeekBar(this).apply {
                max = maxVal - minVal
                progress = curVal - minVal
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

        addSlider("Like Button Y%", 35, 65, prefs.getFloat(ReelsAccessibilityService.KEY_LIKE_Y, 46.5f).toInt()) {
            prefs.edit().putFloat(ReelsAccessibilityService.KEY_LIKE_Y, it.toFloat()).apply()
        }
        addSlider("Save Button Y%", 65, 88, prefs.getFloat(ReelsAccessibilityService.KEY_SAVE_Y, 78.0f).toInt()) {
            prefs.edit().putFloat(ReelsAccessibilityService.KEY_SAVE_Y, it.toFloat()).apply()
        }
        addSlider("Save->Return Delay (ms)", 140, 360, prefs.getInt(ReelsAccessibilityService.KEY_RETURN_DELAY, 210)) {
            prefs.edit().putInt(ReelsAccessibilityService.KEY_RETURN_DELAY, it).apply()
        }

        val igOnlyBtn = makeSmallButton(
            if (prefs.getBoolean(ReelsAccessibilityService.KEY_IG_ONLY, true)) "TARGET: INSTAGRAM ONLY" else "TARGET: ANY APP"
        ) {
            val next = !prefs.getBoolean(ReelsAccessibilityService.KEY_IG_ONLY, true)
            prefs.edit().putBoolean(ReelsAccessibilityService.KEY_IG_ONLY, next).apply()
            (it as Button).text = if (next) "TARGET: INSTAGRAM ONLY" else "TARGET: ANY APP"
        }
        box.addView(igOnlyBtn)
        return box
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
            setOnClickListener(onClick)
        }
    }

    private fun pillBg(color: Int) = GradientDrawable().apply {
        setColor(color)
        cornerRadius = 8f * resources.displayMetrics.density
    }
}
