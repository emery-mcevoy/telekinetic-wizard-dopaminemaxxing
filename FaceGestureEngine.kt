package com.emery.reelsgesture

import com.google.mediapipe.tasks.components.containers.Category
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarkerResult
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

class FaceGestureEngine(
    private val getDoubleBlinkWindowMs: () -> Long,
    private val getLipBlockThreshold: () -> Float,
    private val isCommentsCurrentlyOpen: () -> Boolean,
    private val onPrewarmSaveCheck: () -> Unit,
    private val onReelsAction: (ReelsAction, GestureAlert) -> Unit
) {

    companion object {
        // Key contour landmark indices for lightweight foreground mesh visualization
        val KEY_MESH_INDICES = intArrayOf(
            // Face oval (16 points)
            10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378,
            400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
            // Left & Right Eyes (8 points each)
            33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380,
            // Eyebrows (10 points)
            70, 63, 105, 66, 107, 336, 296, 334, 293, 300,
            // Nose & Lips (12 points)
            168, 6, 1, 2, 61, 39, 0, 269, 291, 405, 17, 181, 13, 14
        )
    }

    private data class FaceSample(
        val t: Long,
        val yaw: Float,
        val pitch: Float,
        val gazeX: Float,
        val browLift: Float,
        val lipsUp: Float
    )

    private val samples = ArrayDeque<FaceSample>(48)
    private var totalCount = 0
    @Volatile var latestAlert: GestureAlert? = null

    // Rolling neutral baselines (updated gently when face is calm)
    private var neutralYaw = 0f
    private var neutralPitch = 0f
    private var neutralBrow = 0.08f
    private var neutralNoseLipRatio = 0.22f
    private var baselineInitialized = false

    // 1. Lip-shrug blink blocker state
    private var blinkBlockedUntil = 0L

    // 2. Blink & quick double-blink state
    private var eyesCurrentlyClosed = false
    private var eyeClosedSince = 0L
    private var pendingSingleBlinkOpenAt = 0L
    private var blinkCooldownUntil = 0L

    // 3. Eye-gaze Look Left -> Look Right (Save / Unsave)
    private var lookLeftArmedAt = 0L
    private var saveCooldownUntil = 0L
    private var lastSavePrewarmAt = 0L

    // 4. Lift Eyebrows -> Toggle 2x speed
    private var browLatched = false
    private var lastBrowHighAt = 0L
    private var browCooldownUntil = 0L

    // 5. Nod (Up or Down) -> Like
    private var nodCooldownUntil = 0L

    // 6. Shake Head (Left AND Right) -> Open / Close Comments
    private var shakeLeftPeakAt = 0L
    private var shakeRightPeakAt = 0L
    private var shakeCooldownUntil = 0L

    fun resetState() {
        samples.clear()
        baselineInitialized = false
        eyesCurrentlyClosed = false
        pendingSingleBlinkOpenAt = 0L
        lookLeftArmedAt = 0L
        shakeLeftPeakAt = 0L
        shakeRightPeakAt = 0L
    }

    fun process(
        result: FaceLandmarkerResult,
        nowMs: Long,
        inferenceMs: Long,
        delegateName: String,
        frameW: Int,
        frameH: Int,
        computeFullTelemetry: Boolean
    ): TelemetryFrame {
        val faces = result.faceLandmarks()
        val blendLists: List<List<Category>> = if (result.faceBlendshapes().isPresent) {
            result.faceBlendshapes().get()
        } else {
            emptyList()
        }

        if (faces.isEmpty()) {
            // Fire pending single blink if window elapsed right as face briefly left frame
            checkPendingSingleBlinkTimeout(nowMs, false)
            val alert = latestAlert?.takeIf { nowMs - it.timestampMs <= 1250L }
            return TelemetryFrame(
                mode = ControlMode.FACE,
                hands = emptyList(),
                face = if (computeFullTelemetry) FaceTelemetry(
                    faceCount = 0,
                    pilotAreaPct = 0f,
                    blinkLeft = 0f,
                    blinkRight = 0f,
                    lipsUpScore = 0f,
                    blinkBlocked = nowMs < blinkBlockedUntil,
                    gazeX = 0f,
                    lookLeftArmed = false,
                    browLift = 0f,
                    headYaw = 0f,
                    headPitch = 0f,
                    commentsOpen = isCommentsCurrentlyOpen(),
                    meshes = emptyList()
                ) else null,
                inferenceMs = inferenceMs,
                delegateName = delegateName,
                frameWidth = frameW,
                frameHeight = frameH,
                activeAlert = alert
            )
        }

        // Find the LARGEST face in camera frame to pilot all controls
        var pilotIdx = 0
        var maxArea = -1f
        val areas = FloatArray(faces.size)

        for (i in faces.indices) {
            val lms = faces[i]
            if (lms.size < 468) continue
            var minX = 1f; var maxX = 0f; var minY = 1f; var maxY = 0f
            // Sample bounding landmarks swiftly
            for (k in KEY_MESH_INDICES) {
                if (k < lms.size) {
                    val p = lms[k]
                    minX = min(minX, p.x()); maxX = max(maxX, p.x())
                    minY = min(minY, p.y()); maxY = max(maxY, p.y())
                }
            }
            val area = max(0f, maxX - minX) * max(0f, maxY - minY)
            areas[i] = area
            if (area > maxArea) {
                maxArea = area
                pilotIdx = i
            }
        }

        val lms = faces[pilotIdx]
        if (lms.size < 468) {
            return TelemetryFrame(
                mode = ControlMode.FACE,
                hands = emptyList(),
                face = null,
                inferenceMs = inferenceMs,
                delegateName = delegateName,
                frameWidth = frameW,
                frameHeight = frameH,
                activeAlert = latestAlert?.takeIf { nowMs - it.timestampMs <= 1250L }
            )
        }

        val blends = blendLists.getOrNull(pilotIdx) ?: emptyList()
        val blendMap = HashMap<String, Float>(blends.size * 2)
        for (c in blends) {
            blendMap[c.categoryName()] = c.score()
        }
        fun b(name: String): Float = blendMap[name] ?: 0f

        // --- Extract Core Facial Signals ---
        // 1. Skull geometry (expression-invariant head Yaw & Pitch)
        val leftCheek = lms[234]   // subject's right / raw image left
        val rightCheek = lms[454]  // subject's left / raw image right
        val noseTip = lms[1]
        val glabella = lms[168]
        val noseBase = lms[2]
        val upperLipTop = lms[0]

        val cheekSpan = max(0.05f, hypot(rightCheek.x() - leftCheek.x(), rightCheek.y() - leftCheek.y()))
        val midCheekX = (leftCheek.x() + rightCheek.x()) * 0.5f
        val midCheekY = (leftCheek.y() + rightCheek.y()) * 0.5f

        // Viewer-perspective Head Yaw:
        // On mirrored selfie view (screenX = 1 - rawX):
        // Turning head to USER'S LEFT -> nose moves toward larger rawX -> (midCheekX - noseTip.x) is NEGATIVE (< 0)
        // Turning head to USER'S RIGHT -> nose moves toward smaller rawX -> (midCheekX - noseTip.x) is POSITIVE (> 0)
        val rawYaw = (midCheekX - noseTip.x()) / cheekSpan
        // Pitch: nodding DOWN increases noseTip.y relative to midCheekY (> 0); nodding UP decreases (< 0)
        val rawPitch = (noseTip.y() - midCheekY) / cheekSpan

        val noseBridgeLen = max(0.025f, hypot(noseBase.x() - glabella.x(), noseBase.y() - glabella.y()))
        val curNoseLipRatio = hypot(upperLipTop.x() - noseBase.x(), upperLipTop.y() - noseBase.y()) / noseBridgeLen

        // 2. Lips pushed upward (chin / mentalis shrug -> Block Blinks)
        val jawOpen = b("jawOpen")
        val shrugLower = b("mouthShrugLower")
        val shrugUpper = b("mouthShrugUpper")
        val pucker = b("mouthPucker")
        val geomLipPush = if (baselineInitialized && jawOpen < 0.18f) {
            max(0f, (neutralNoseLipRatio - curNoseLipRatio) * 3.2f)
        } else 0f
        val lipsUpScore = if (jawOpen > 0.25f) {
            0f
        } else {
            max(shrugLower, max(shrugUpper * 0.92f, geomLipPush))
        }

        val lipThresh = getLipBlockThreshold()
        if (lipsUpScore >= lipThresh && pucker < 0.78f) {
            blinkBlockedUntil = nowMs + 150L
        }
        val blinkBlocked = nowMs < blinkBlockedUntil
        if (blinkBlocked) {
            // Immediately cancel any pending blink while chin/lips are pushed upward
            pendingSingleBlinkOpenAt = 0L
            eyesCurrentlyClosed = false
        }

        // 3. Eye Blink scores (blendshapes + EAR backup)
        val blinkL = b("eyeBlinkLeft")
        val blinkR = b("eyeBlinkRight")
        val avgBlink = (blinkL + blinkR) * 0.5f
        val minBlink = min(blinkL, blinkR)

        // 4. Viewer-perspective Horizontal Eye Gaze:
        // Looking to USER'S LEFT: anatomical left eye looks OUT (eyeLookOutLeft), right eye looks IN (eyeLookInRight) -> gazeX < 0
        // Looking to USER'S RIGHT: anatomical right eye looks OUT (eyeLookOutRight), left eye looks IN (eyeLookInLeft) -> gazeX > 0
        val lookUserLeft = (b("eyeLookOutLeft") + b("eyeLookInRight")) * 0.5f
        val lookUserRight = (b("eyeLookOutRight") + b("eyeLookInLeft")) * 0.5f
        var gazeX = lookUserRight - lookUserLeft

        // Reinforce with 3D Iris landmarks (468 & 473) if available (lms.size >= 478)
        if (lms.size >= 478) {
            val rEyeOuter = lms[33]; val rEyeInner = lms[133]; val rIris = lms[468]
            val lEyeInner = lms[362]; val lEyeOuter = lms[263]; val lIris = lms[473]
            val rWidth = max(0.008f, abs(rEyeInner.x() - rEyeOuter.x()))
            val lWidth = max(0.008f, abs(lEyeOuter.x() - lEyeInner.x()))
            val rCenter = (rEyeOuter.x() + rEyeInner.x()) * 0.5f
            val lCenter = (lEyeInner.x() + lEyeOuter.x()) * 0.5f
            // Smaller rawX = user's RIGHT (+); larger rawX = user's LEFT (-)
            val irisOffsetRight = (((rCenter - rIris.x()) / rWidth) + ((lCenter - lIris.x()) / lWidth)) * 0.9f
            gazeX = gazeX * 0.72f + irisOffsetRight * 0.28f
        }

        // 5. Eyebrow Lift
        val browLift = max(b("browInnerUp"), (b("browOuterUpLeft") + b("browOuterUpRight")) * 0.5f)

        // Initialize or gently adapt neutral pose baselines when face is still
        if (!baselineInitialized) {
            neutralYaw = rawYaw
            neutralPitch = rawPitch
            neutralBrow = min(0.18f, browLift)
            neutralNoseLipRatio = curNoseLipRatio
            baselineInitialized = true
        }

        if (samples.isNotEmpty() && nowMs - samples.last().t > 450L) {
            samples.clear()
        }

        val prevSample = samples.lastOrNull { nowMs - it.t in 30L..140L }
        val dtPrevSec = if (prevSample != null) (nowMs - prevSample.t) / 1000f else 0.033f
        val yawVel = if (prevSample != null) (rawYaw - prevSample.yaw) / dtPrevSec else 0f
        val pitchVel = if (prevSample != null) (rawPitch - prevSample.pitch) / dtPrevSec else 0f

        if (abs(yawVel) < 0.22f && abs(pitchVel) < 0.22f) {
            neutralYaw = neutralYaw * 0.96f + rawYaw * 0.04f
            neutralPitch = neutralPitch * 0.96f + rawPitch * 0.04f
            if (browLift < 0.28f) {
                neutralBrow = neutralBrow * 0.97f + browLift * 0.03f
            }
            if (lipsUpScore < 0.16f && jawOpen < 0.12f) {
                neutralNoseLipRatio = neutralNoseLipRatio * 0.98f + curNoseLipRatio * 0.02f
            }
        }

        val relYaw = rawYaw - neutralYaw
        val relPitch = rawPitch - neutralPitch

        val curSample = FaceSample(
            t = nowMs,
            yaw = rawYaw,
            pitch = rawPitch,
            gazeX = gazeX,
            browLift = browLift,
            lipsUp = lipsUpScore
        )
        samples.addLast(curSample)
        while (samples.size > 45 || (samples.isNotEmpty() && nowMs - samples.first().t > 950L)) {
            samples.removeFirst()
        }

        // --- Evaluate All Facial Gestures ---
        evaluateFacialGestures(
            now = nowMs,
            avgBlink = avgBlink,
            minBlink = minBlink,
            blinkBlocked = blinkBlocked,
            gazeX = gazeX,
            browLift = browLift,
            relYaw = relYaw,
            relPitch = relPitch,
            yawVel = yawVel,
            pitchVel = pitchVel
        )

        val faceTelem = if (computeFullTelemetry) {
            val meshSummaries = ArrayList<FaceMeshSummary>(faces.size)
            for (i in faces.indices) {
                val fl = faces[i]
                val pts = ArrayList<Vec3>(KEY_MESH_INDICES.size)
                for (idx in KEY_MESH_INDICES) {
                    if (idx < fl.size) {
                        val p = fl[idx]
                        pts.add(Vec3(p.x(), p.y(), p.z()))
                    }
                }
                meshSummaries.add(
                    FaceMeshSummary(
                        isPilot = (i == pilotIdx),
                        bboxArea = areas[i],
                        keyPoints = pts
                    )
                )
            }
            FaceTelemetry(
                faceCount = faces.size,
                pilotAreaPct = maxArea * 100f,
                blinkLeft = blinkL,
                blinkRight = blinkR,
                lipsUpScore = lipsUpScore,
                blinkBlocked = blinkBlocked,
                gazeX = gazeX,
                lookLeftArmed = (lookLeftArmedAt > 0L && nowMs - lookLeftArmedAt <= 850L),
                browLift = browLift,
                headYaw = relYaw,
                headPitch = relPitch,
                commentsOpen = isCommentsCurrentlyOpen(),
                meshes = meshSummaries
            )
        } else null

        val alert = latestAlert?.takeIf { nowMs - it.timestampMs <= 1250L }
        return TelemetryFrame(
            mode = ControlMode.FACE,
            hands = emptyList(),
            face = faceTelem,
            inferenceMs = inferenceMs,
            delegateName = delegateName,
            frameWidth = frameW,
            frameHeight = frameH,
            activeAlert = alert
        )
    }

    private fun checkPendingSingleBlinkTimeout(now: Long, blinkBlocked: Boolean): Boolean {
        if (pendingSingleBlinkOpenAt <= 0L) return false
        if (blinkBlocked) {
            pendingSingleBlinkOpenAt = 0L
            return false
        }
        val dblWindow = getDoubleBlinkWindowMs()
        if (now - pendingSingleBlinkOpenAt >= dblWindow) {
            pendingSingleBlinkOpenAt = 0L
            blinkCooldownUntil = now + 220L
            val inComments = isCommentsCurrentlyOpen()
            val label = if (inComments) "BLINK · COMMENTS DOWN 25%" else "BLINK · NEW REEL (DOWN)"
            emit(label, "FACE", ReelsAction.BLINK_SCROLL_DOWN, now)
            return true
        }
        return false
    }

    private fun evaluateFacialGestures(
        now: Long,
        avgBlink: Float,
        minBlink: Float,
        blinkBlocked: Boolean,
        gazeX: Float,
        browLift: Float,
        relYaw: Float,
        relPitch: Float,
        yawVel: Float,
        pitchVel: Float
    ) {
        val headMovingFast = abs(yawVel) > 0.55f || abs(pitchVel) > 0.55f

        // A. SHAKE HEAD (Left AND Right) -> Open / Close Comment Section
        if (abs(relPitch) < 0.11f && now >= shakeCooldownUntil) {
            if (relYaw < -0.115f && yawVel < -0.25f) {
                shakeLeftPeakAt = now
            }
            if (relYaw > 0.115f && yawVel > 0.25f) {
                shakeRightPeakAt = now
            }
            if (shakeLeftPeakAt > 0L && shakeRightPeakAt > 0L) {
                val gap = abs(shakeLeftPeakAt - shakeRightPeakAt)
                if (gap in 55L..760L && now - max(shakeLeftPeakAt, shakeRightPeakAt) <= 120L) {
                    shakeLeftPeakAt = 0L
                    shakeRightPeakAt = 0L
                    lookLeftArmedAt = 0L
                    pendingSingleBlinkOpenAt = 0L
                    shakeCooldownUntil = now + 800L
                    val closing = isCommentsCurrentlyOpen()
                    emit(
                        if (closing) "HEAD SHAKE · CLOSE COMMENTS" else "HEAD SHAKE · OPEN COMMENTS",
                        "FACE",
                        ReelsAction.TOGGLE_COMMENTS,
                        now
                    )
                    return
                }
            }
        }
        if (shakeLeftPeakAt > 0L && now - shakeLeftPeakAt > 780L) shakeLeftPeakAt = 0L
        if (shakeRightPeakAt > 0L && now - shakeRightPeakAt > 780L) shakeRightPeakAt = 0L

        // B. NOD (Up or Down) -> Press Like Button
        if (now >= nodCooldownUntil && abs(relYaw) < 0.11f && abs(yawVel) < 0.45f) {
            val refPitchSample = samples.firstOrNull { now - it.t in 45L..175L }
            if (refPitchSample != null) {
                val dt = (now - refPitchSample.t) / 1000f
                val dPitch = curPitchFromSample(samples.last()) - refPitchSample.pitch
                val vPitch = dPitch / dt
                val dYaw = abs(samples.last().yaw - refPitchSample.yaw)

                if (abs(dPitch) > 0.082f && abs(vPitch) > 0.72f && dYaw < abs(dPitch) * 0.70f) {
                    nodCooldownUntil = now + 680L
                    pendingSingleBlinkOpenAt = 0L
                    val dir = if (dPitch > 0f) "DOWN" else "UP"
                    emit("NOD $dir · LIKE REEL", "FACE", ReelsAction.LIKE_REEL, now)
                    return
                }
            }
        }

        // C. LOOK LEFT, THEN LOOK RIGHT (Steady Head Eye Gaze) -> Save & Return (or Unsave)
        val headSteadyForGaze = abs(relYaw) < 0.105f && abs(yawVel) < 0.40f && abs(pitchVel) < 0.42f
        if (headSteadyForGaze && avgBlink < 0.40f && now >= saveCooldownUntil) {
            if (gazeX < -0.31f) {
                lookLeftArmedAt = now
                if (now - lastSavePrewarmAt > 850L) {
                    lastSavePrewarmAt = now
                    onPrewarmSaveCheck()
                }
            } else if (lookLeftArmedAt > 0L && now - lookLeftArmedAt in 60L..850L && gazeX > 0.31f) {
                lookLeftArmedAt = 0L
                saveCooldownUntil = now + 850L
                emit("LOOK L->R · SAVE / UNSAVE", "FACE", ReelsAction.SAVE_AND_RETURN, now)
                return
            }
        }
        if (lookLeftArmedAt > 0L && now - lookLeftArmedAt > 850L) {
            lookLeftArmedAt = 0L
        }

        // D. LIFT EYEBROWS -> Toggle 2x Speed (0.4s far-right hold + slide down)
        val browDelta = browLift - neutralBrow
        if (!headMovingFast && browLift >= 0.48f && browDelta >= 0.22f && avgBlink < 0.38f) {
            lastBrowHighAt = now
            if (!browLatched && now >= browCooldownUntil) {
                browLatched = true
                browCooldownUntil = now + 950L
                emit("BROW LIFT · 2X SPEED", "FACE", ReelsAction.TOGGLE_2X_SPEED, now)
                return
            }
        } else if (browLatched && now - lastBrowHighAt > 200L && browLift < 0.32f) {
            browLatched = false
        }

        // E. BLINK ONCE / BLINK TWICE QUICKLY (Ignored when Lips-Up Blink Block is active!)
        if (!blinkBlocked && !headMovingFast && now >= blinkCooldownUntil) {
            val closingThreshold = 0.48f
            val openingThreshold = 0.28f

            if (!eyesCurrentlyClosed && avgBlink >= closingThreshold && minBlink >= 0.38f && browLift < 0.55f) {
                // Eyes just closed!
                // Check if we were waiting on Blink #1 -> Instant Double-Blink trigger on closing edge of Blink #2!
                val dblWindow = getDoubleBlinkWindowMs()
                if (pendingSingleBlinkOpenAt > 0L && now - pendingSingleBlinkOpenAt in 25L..(dblWindow + 35L)) {
                    pendingSingleBlinkOpenAt = 0L
                    eyesCurrentlyClosed = true
                    eyeClosedSince = -1L // mark consumed as double blink
                    blinkCooldownUntil = now + 380L
                    val inComments = isCommentsCurrentlyOpen()
                    val label = if (inComments) "2X BLINK · COMMENTS UP 25%" else "2X BLINK · OLD REEL (UP)"
                    emit(label, "FACE", ReelsAction.BLINK_SCROLL_UP, now)
                    return
                } else {
                    eyesCurrentlyClosed = true
                    eyeClosedSince = now
                }
            } else if (eyesCurrentlyClosed && avgBlink <= openingThreshold) {
                // Eyes re-opened!
                val closedDur = if (eyeClosedSince > 0L) now - eyeClosedSince else -1L
                eyesCurrentlyClosed = false
                eyeClosedSince = 0L
                // Valid intentional blink duration (40ms..430ms); start double-blink watch window
                if (closedDur in 40L..430L) {
                    pendingSingleBlinkOpenAt = now
                }
            }
        }

        // Check if a pending single blink matured without a second blink arriving
        checkPendingSingleBlinkTimeout(now, blinkBlocked)
    }

    private fun curPitchFromSample(s: FaceSample): Float = s.pitch

    private fun emit(label: String, source: String, action: ReelsAction, now: Long) {
        totalCount += 1
        val alert = GestureAlert(label, source, action, totalCount, now)
        latestAlert = alert
        onReelsAction(action, alert)
    }
}
