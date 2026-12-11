package com.emery.reelsgesture

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.Typeface
import android.os.SystemClock
import android.view.View
import kotlin.math.max

class BoneTelemetryView(context: Context) : View(context) {

    companion object {
        private val HAND_CONNECTIONS = arrayOf(
            0 to 1, 1 to 2, 2 to 3, 3 to 4,
            0 to 5, 5 to 6, 6 to 7, 7 to 8,
            5 to 9, 9 to 10, 10 to 11, 11 to 12,
            9 to 13, 13 to 14, 14 to 15, 15 to 16,
            13 to 17, 17 to 18, 18 to 19, 19 to 20, 0 to 17
        )
        private val LANDMARK_NAMES = arrayOf(
            "0 WRIST", "1 THM_CMC", "2 THM_MCP", "3 THM_IP", "4 THM_TIP",
            "5 IDX_MCP", "6 IDX_PIP", "7 IDX_DIP", "8 IDX_TIP",
            "9 MID_MCP", "10 MID_PIP", "11 MID_DIP", "12 MID_TIP",
            "13 RNG_MCP", "14 RNG_PIP", "15 RNG_DIP", "16 RNG_TIP",
            "17 PNK_MCP", "18 PNK_PIP", "19 PNK_DIP", "20 PNK_TIP"
        )
        private val FINGER_LABELS = arrayOf("THM", "IDX", "MID", "RNG", "PNK")
    }

    var showJointIds = true
    var compactTelemetry = false
    private var currentFrame: TelemetryFrame? = null

    private val dp = resources.displayMetrics.density
    private val bonePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }
    private val jointPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private val panelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.argb(216, 11, 17, 30) }
    private val borderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.2f * dp
        color = Color.argb(95, 56, 189, 248)
    }
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        typeface = Typeface.MONOSPACE
        color = Color.WHITE
    }
    private val toastBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.argb(238, 12, 24, 44) }
    private val rect = RectF()
    private val facePath = Path()

    fun updateFrame(frame: TelemetryFrame) {
        currentFrame = frame
        postInvalidateOnAnimation()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val frame = currentFrame ?: return
        val vw = width.toFloat()
        val vh = height.toFloat()
        if (vw <= 0f || vh <= 0f) return

        val srcW = max(1, frame.frameWidth).toFloat()
        val srcH = max(1, frame.frameHeight).toFloat()
        val scale = max(vw / srcW, vh / srcH)
        val scaledW = srcW * scale
        val scaledH = srcH * scale
        val offsetX = (vw - scaledW) * 0.5f
        val offsetY = (vh - scaledH) * 0.5f

        fun mapX(nx: Float) = offsetX + (1f - nx) * scaledW
        fun mapY(ny: Float) = offsetY + ny * scaledH

        if (frame.mode == ControlMode.HAND) {
            drawHandSkeletons(canvas, frame, ::mapX, ::mapY)
            if (frame.hands.size == 1) {
                drawSingleHandTelemetry(canvas, frame.hands[0], frame)
            }
        } else {
            frame.face?.let { faceTelem ->
                drawFaceMeshes(canvas, faceTelem, ::mapX, ::mapY)
                if (faceTelem.faceCount >= 1) {
                    drawFaceTelemetry(canvas, faceTelem, frame)
                }
            }
        }

        frame.activeAlert?.let { alert ->
            val age = SystemClock.elapsedRealtime() - alert.timestampMs
            if (age in 0L..1250L) {
                drawAlertToast(canvas, vw, alert, 1f - (age / 1250f))
                postInvalidateDelayed(30L)
            }
        }
    }

    private fun drawHandSkeletons(
        canvas: Canvas,
        frame: TelemetryFrame,
        mapX: (Float) -> Float,
        mapY: (Float) -> Float
    ) {
        frame.hands.forEachIndexed { idx, hand ->
            val primaryColor = if (idx == 0) Color.rgb(56, 189, 248) else Color.rgb(52, 211, 153)
            val lms = hand.normLandmarks

            bonePaint.color = Color.argb(90, Color.red(primaryColor), Color.green(primaryColor), Color.blue(primaryColor))
            bonePaint.strokeWidth = 7f * dp
            for ((a, b) in HAND_CONNECTIONS) {
                canvas.drawLine(mapX(lms[a].x), mapY(lms[a].y), mapX(lms[b].x), mapY(lms[b].y), bonePaint)
            }

            bonePaint.color = primaryColor
            bonePaint.strokeWidth = 2.6f * dp
            for ((a, b) in HAND_CONNECTIONS) {
                canvas.drawLine(mapX(lms[a].x), mapY(lms[a].y), mapX(lms[b].x), mapY(lms[b].y), bonePaint)
            }

            textPaint.textSize = 9.5f * dp
            for (j in lms.indices) {
                val px = mapX(lms[j].x)
                val py = mapY(lms[j].y)
                val isTip = (j == 4 || j == 8 || j == 12 || j == 16 || j == 20)
                jointPaint.color = if (isTip) Color.rgb(250, 204, 21) else Color.WHITE
                canvas.drawCircle(px, py, (if (isTip) 5.2f else 3.6f) * dp, jointPaint)

                if (showJointIds) {
                    textPaint.color = Color.rgb(226, 232, 240)
                    canvas.drawText(j.toString(), px + 6f * dp, py - 4f * dp, textPaint)
                }
            }
        }
    }

    private fun drawFaceMeshes(
        canvas: Canvas,
        face: FaceTelemetry,
        mapX: (Float) -> Float,
        mapY: (Float) -> Float
    ) {
        for (mesh in face.meshes) {
            val pts = mesh.keyPoints
            if (pts.size < 60) continue

            val color = if (mesh.isPilot) {
                if (face.blinkBlocked) Color.rgb(251, 191, 36) else Color.rgb(56, 189, 248)
            } else {
                Color.argb(110, 148, 163, 184)
            }

            facePath.reset()
            for (i in 0..35) {
                val x = mapX(pts[i].x)
                val y = mapY(pts[i].y)
                if (i == 0) facePath.moveTo(x, y) else facePath.lineTo(x, y)
            }
            facePath.close()
            bonePaint.color = color
            bonePaint.strokeWidth = (if (mesh.isPilot) 2.2f else 1.2f) * dp
            canvas.drawPath(facePath, bonePaint)

            for (i in 36 until pts.size) {
                val px = mapX(pts[i].x)
                val py = mapY(pts[i].y)
                jointPaint.color = if (i >= 62 && face.blinkBlocked) {
                    Color.rgb(251, 191, 36)
                } else if (mesh.isPilot) {
                    Color.rgb(52, 211, 153)
                } else {
                    Color.argb(120, 203, 213, 225)
                }
                canvas.drawCircle(px, py, (if (mesh.isPilot) 2.8f else 1.8f) * dp, jointPaint)
            }

            if (mesh.isPilot) {
                val topPt = pts[0]
                textPaint.textSize = 10.5f * dp
                textPaint.color = if (face.blinkBlocked) Color.rgb(251, 191, 36) else Color.rgb(52, 211, 153)
                val tag = if (face.blinkBlocked) "PILOT FACE [BLINKS BLOCKED]" else "PILOT FACE"
                canvas.drawText(tag, mapX(topPt.x) - 55f * dp, mapY(topPt.y) - 10f * dp, textPaint)
            }
        }
    }

    private fun drawFaceTelemetry(canvas: Canvas, f: FaceTelemetry, frame: TelemetryFrame) {
        val left = 10f * dp
        val top = 62f * dp
        val boxW = minOf(width - 20f * dp, 348f * dp)
        val boxH = if (compactTelemetry) 156f * dp else 262f * dp

        rect.set(left, top, left + boxW, top + boxH)
        canvas.drawRoundRect(rect, 12f * dp, 12f * dp, panelPaint)
        canvas.drawRoundRect(rect, 12f * dp, 12f * dp, borderPaint)

        var y = top + 18f * dp
        val x = left + 11f * dp

        textPaint.textSize = 11f * dp
        textPaint.color = Color.rgb(56, 189, 248)
        canvas.drawText(
            "FACIAL CONTROLS v6  [${frame.delegateName} ${frame.inferenceMs}ms]",
            x, y, textPaint
        )

        y += 18f * dp
        textPaint.textSize = 10.5f * dp
        if (f.blinkBlocked) {
            textPaint.color = Color.rgb(251, 191, 36)
            canvas.drawText("BLINK GUARD: BLOCKED (MOUTH UP %.2f)".format(f.lipsUpScore), x, y, textPaint)
        } else {
            textPaint.color = Color.rgb(74, 222, 128)
            canvas.drawText("BLINK GUARD: READY   (MOUTH UP %.2f)".format(f.lipsUpScore), x, y, textPaint)
        }

        y += 16f * dp
        textPaint.textSize = 9.8f * dp
        textPaint.color = Color.rgb(226, 232, 240)
        canvas.drawText(
            "BLINK L/R: %.2f/%.2f   CLOSED: %dms".format(
                f.blinkLeft, f.blinkRight, f.longBlinkHeldMs
            ),
            x, y, textPaint
        )

        y += 16f * dp
        val gazeState = if (f.lookLeftArmed) "ARMED (LOOK RIGHT->SAVE)" else "%+.2f".format(f.gazeX)
        textPaint.color = if (f.lookLeftArmed) Color.rgb(250, 204, 21) else Color.rgb(226, 232, 240)
        canvas.drawText(
            "GAZE X: $gazeState   BROW L/R: %.2f/%.2f".format(f.browLeftLift, f.browRightLift),
            x, y, textPaint
        )

        y += 16f * dp
        textPaint.color = Color.rgb(226, 232, 240)
        canvas.drawText(
            "SMILE: %.2f (%dms)   SHEET: %s".format(
                f.smileScore, f.smileHoldMs, f.sheetState.name
            ),
            x, y, textPaint
        )

        if (compactTelemetry) return

        y += 20f * dp
        textPaint.textSize = 8.8f * dp
        textPaint.color = Color.rgb(148, 163, 184)
        canvas.drawText("Blink: Down (Mid-Blink) | Long Blink 0.5s: Up", x, y, textPaint)
        y += 13f * dp
        canvas.drawText("1 Brow: Send List (Blink Next, 1s Smile Send)", x, y, textPaint)
        y += 13f * dp
        canvas.drawText("2 Brows: 2x Speed (1.5s) | Look L->R: Save/Unsave", x, y, textPaint)
        y += 13f * dp
        canvas.drawText("Nod: Like | Shake: Comments | Mouth Up: Guard", x, y, textPaint)
    }

    private fun drawSingleHandTelemetry(canvas: Canvas, h: HandTelemetry, frame: TelemetryFrame) {
        val left = 10f * dp
        val top = 62f * dp
        val boxW = minOf(width - 20f * dp, 348f * dp)
        val boxH = if (compactTelemetry) 188f * dp else minOf(height - top - 14f * dp, 504f * dp)

        rect.set(left, top, left + boxW, top + boxH)
        canvas.drawRoundRect(rect, 12f * dp, 12f * dp, panelPaint)
        canvas.drawRoundRect(rect, 12f * dp, 12f * dp, borderPaint)

        var y = top + 18f * dp
        val x = left + 11f * dp

        textPaint.textSize = 11f * dp
        textPaint.color = Color.rgb(56, 189, 248)
        canvas.drawText(
            "HAND TELEMETRY v6  [${frame.delegateName} ${frame.inferenceMs}ms]",
            x, y, textPaint
        )

        y += 18f * dp
        textPaint.textSize = 11f * dp
        textPaint.color = Color.rgb(74, 222, 128)
        canvas.drawText(
            "GESTURE: ${h.categoryName} (${(h.categoryScore * 100f).toInt()}%)  |  ${h.handedness} (${(h.handednessScore * 100f).toInt()}%)",
            x, y, textPaint
        )

        y += 15f * dp
        textPaint.textSize = 9.8f * dp
        textPaint.color = Color.rgb(250, 204, 21)
        canvas.drawText("ACTIVE: ${h.activeHoldLabel}", x, y, textPaint)

        val w0 = h.normLandmarks[0]
        y += 15f * dp
        textPaint.textSize = 9.8f * dp
        textPaint.color = Color.rgb(226, 232, 240)
        canvas.drawText(
            "WRIST: %.3f, %.3f, %+.3f   BBOX: %.2fx%.2f".format(w0.x, w0.y, w0.z, h.bboxW, h.bboxH),
            x, y, textPaint
        )

        y += 15f * dp
        val pinchTag = if (h.isPinching) "PINCHING" else "NO PINCH"
        canvas.drawText(
            "PINCH: %.3f / %.1fcm [%s]  ROLL: %.1f deg  SPREAD: %.1fcm".format(
                h.pinch2D, h.pinch3DCm, pinchTag, h.palmRollDeg, h.spreadCm
            ),
            x, y, textPaint
        )

        y += 18f * dp
        val pillW = (boxW - 28f * dp) / 5f
        for (f in 0..4) {
            val ext = h.fingerExtended[f]
            val px = x + f * pillW
            rect.set(px, y - 10f * dp, px + pillW - 4f * dp, y + 10f * dp)
            jointPaint.color = if (ext) Color.argb(85, 16, 185, 129) else Color.argb(80, 51, 65, 85)
            canvas.drawRoundRect(rect, 5f * dp, 5f * dp, jointPaint)
            textPaint.textSize = 9.2f * dp
            textPaint.color = if (ext) Color.rgb(110, 231, 183) else Color.rgb(148, 163, 184)
            canvas.drawText("${FINGER_LABELS[f]}:${if (ext) "EXT" else "CRL"}", px + 4f * dp, y + 3f * dp, textPaint)
        }

        if (compactTelemetry) return

        y += 22f * dp
        textPaint.textSize = 9.5f * dp
        textPaint.color = Color.rgb(148, 163, 184)
        canvas.drawText("NODE       NORM (x, y, z)         WORLD (m)", x, y, textPaint)

        y += 13f * dp
        textPaint.textSize = 8.8f * dp
        val lineStep = 13.0f * dp
        for (i in 0 until 21) {
            if (y > top + boxH - 6f * dp) break
            val n = h.normLandmarks[i]
            val w = h.worldLandmarks[i]
            textPaint.color = if (i % 4 == 0 && i > 0) Color.rgb(250, 204, 21) else Color.rgb(203, 213, 225)
            canvas.drawText(
                "%-10s %.2f,%.2f,%+.2f   %+.3f,%+.3f,%+.3f".format(
                    LANDMARK_NAMES[i], n.x, n.y, n.z, w.x, w.y, w.z
                ),
                x, y, textPaint
            )
            y += lineStep
        }
    }

    private fun drawAlertToast(canvas: Canvas, vw: Float, alert: GestureAlert, lifeRatio: Float) {
        val tw = minOf(vw - 24f * dp, 355f * dp)
        val left = (vw - tw) * 0.5f
        val top = height - 122f * dp
        rect.set(left, top, left + tw, top + 54f * dp)
        canvas.drawRoundRect(rect, 14f * dp, 14f * dp, toastBgPaint)
        borderPaint.color = Color.rgb(250, 204, 21)
        canvas.drawRoundRect(rect, 14f * dp, 14f * dp, borderPaint)
        borderPaint.color = Color.argb(95, 56, 189, 248)

        textPaint.textSize = 11f * dp
        textPaint.color = Color.rgb(250, 204, 21)
        canvas.drawText("#${alert.count} [${alert.sourceTag}] ${alert.label}", left + 12f * dp, top + 24f * dp, textPaint)

        rect.set(left + 12f * dp, top + 36f * dp, left + 12f * dp + (tw - 24f * dp) * lifeRatio, top + 41f * dp)
        jointPaint.color = Color.rgb(56, 189, 248)
        canvas.drawRoundRect(rect, 3f * dp, 3f * dp, jointPaint)
    }
}
